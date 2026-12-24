# SPDX-License-Identifier: Apache-2.0
"""Direct unit tests for the paged MLA Metal decode kernel (RFC #360)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.metal import metal_mla_paged_attention

_KV_LORA_RANK = 512
_QK_ROPE_HEAD_DIM = 64
_LATENT_DIM = _KV_LORA_RANK + _QK_ROPE_HEAD_DIM


def _tolerance(dtype: mx.Dtype) -> tuple[float, float]:
    return (1e-2, 2e-2) if dtype == mx.bfloat16 else (1e-3, 1e-3)


def _make_inputs(
    *,
    num_seqs: int,
    num_heads: int,
    ctx_len: int,
    block_size: int,
    dtype: mx.Dtype,
    seed: int = 0,
    poison_tail: bool = False,
):
    mx.random.seed(seed)
    n_blocks = max(1, (ctx_len + block_size - 1) // block_size)
    num_blocks = n_blocks * num_seqs

    q_nope = mx.random.normal((num_seqs, num_heads, _KV_LORA_RANK)).astype(dtype)
    q_pe = mx.random.normal((num_seqs, num_heads, _QK_ROPE_HEAD_DIM)).astype(dtype)
    latent_cache = mx.random.normal((num_blocks, block_size, _LATENT_DIM)).astype(dtype)
    block_tables_np = np.arange(num_blocks, dtype=np.int32).reshape(num_seqs, n_blocks)

    if poison_tail and ctx_len % block_size != 0:
        ca_np = np.array(latent_cache.astype(mx.float32))
        for i in range(num_seqs):
            ca_np[int(block_tables_np[i, -1]), ctx_len % block_size :, :] = np.nan
        latent_cache = mx.array(ca_np).astype(dtype)

    return (
        q_nope,
        q_pe,
        latent_cache,
        mx.array(block_tables_np),
        mx.array([ctx_len] * num_seqs, dtype=mx.uint32),
        block_tables_np,
    )


def _expected_output(
    q_nope: mx.array,
    q_pe: mx.array,
    latent_cache: mx.array,
    block_tables: np.ndarray | list[list[int]],
    ctx_lens: list[int],
    scale: float,
) -> mx.array:
    """Dense FP32 absorbed-MLA reference across paged (possibly strided) blocks."""
    num_seqs, num_heads, _ = q_nope.shape
    block_size = latent_cache.shape[1]
    outs = []
    for i, ctx_len in enumerate(ctx_lens):
        if ctx_len <= 0:
            outs.append(mx.zeros((1, num_heads, _KV_LORA_RANK), dtype=mx.float32))
            continue
        n_blocks = (ctx_len + block_size - 1) // block_size
        gathered = mx.concatenate(
            [latent_cache[int(block_tables[i][b])] for b in range(n_blocks)], axis=0
        )[:ctx_len].astype(mx.float32)
        kv_norm = gathered[:, :_KV_LORA_RANK][None]
        k_pe = gathered[:, _KV_LORA_RANK:][None]
        scores = scale * (
            mx.einsum("qhd,qtd->qht", q_nope[i : i + 1].astype(mx.float32), kv_norm)
            + mx.einsum("qhd,qtd->qht", q_pe[i : i + 1].astype(mx.float32), k_pe)
        )
        outs.append(mx.einsum("qht,qtd->qhd", mx.softmax(scores, axis=-1), kv_norm))
    return mx.concatenate(outs, axis=0)


def _assert_close(out: mx.array, expected: mx.array, dtype: mx.Dtype) -> None:
    got = out.astype(mx.float32)
    mx.eval(got, expected)
    assert mx.isfinite(got).all().item()
    rtol, atol = _tolerance(dtype)
    assert mx.allclose(got, expected, rtol=rtol, atol=atol).item(), (
        f"dtype={dtype} max_abs_diff={mx.max(mx.abs(got - expected)).item():.5f}"
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("ctx_kind", ["single", "full", "partial_tail", "multi_block"])
def test_paged_decode_matches_reference(
    dtype: mx.Dtype, block_size: int, ctx_kind: str
) -> None:
    """Single-token, full-block, partial-tail (NaN-poisoned slack), and multi-block."""
    ctx_len = {
        "single": 1,
        "full": block_size,
        "partial_tail": block_size + 1,
        "multi_block": block_size * 8,
    }[ctx_kind]
    q_nope, q_pe, cache, bt, cl, bt_np = _make_inputs(
        num_seqs=2,
        num_heads=4,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
        poison_tail=True,
    )
    out = metal_mla_paged_attention(
        q_nope, q_pe, cache, bt, cl, scale=0.125, max_seq_len=ctx_len
    )
    expected = _expected_output(q_nope, q_pe, cache, bt_np, [ctx_len, ctx_len], 0.125)
    _assert_close(out, expected, dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("num_heads", [17, 20, 64])
def test_head_tiling_matches_reference(dtype: mx.Dtype, num_heads: int) -> None:
    """Head tiling serves odd (17), non-power-of-two (20), and multi-tile (64) H."""
    ctx_len = 128
    q_nope, q_pe, cache, bt, cl, bt_np = _make_inputs(
        num_seqs=2, num_heads=num_heads, ctx_len=ctx_len, block_size=16, dtype=dtype
    )
    expected = _expected_output(q_nope, q_pe, cache, bt_np, [ctx_len, ctx_len], 0.125)
    for splits in (1, 4):
        out = metal_mla_paged_attention(
            q_nope,
            q_pe,
            cache,
            bt,
            cl,
            scale=0.125,
            max_seq_len=ctx_len,
            total_ctx_tokens=2 * ctx_len,
            num_kv_splits=splits,
        )
        _assert_close(out, expected, dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_split_kv_long_context_and_parity(dtype: mx.Dtype) -> None:
    """Long context (4096) and forced multi-split vs single-split parity."""
    q_nope, q_pe, cache, bt, cl, bt_np = _make_inputs(
        num_seqs=1, num_heads=2, ctx_len=4096, block_size=32, dtype=dtype, seed=3
    )
    out = metal_mla_paged_attention(
        q_nope, q_pe, cache, bt, cl, scale=0.125, max_seq_len=4096
    )
    _assert_close(
        out, _expected_output(q_nope, q_pe, cache, bt_np, [4096], 0.125), dtype
    )

    # Unaligned context with NaN-poisoned tail: S=1, auto S, and forced S=4 agree.
    q_nope, q_pe, cache, bt, cl, bt_np = _make_inputs(
        num_seqs=1,
        num_heads=20,
        ctx_len=257,
        block_size=16,
        dtype=dtype,
        seed=7,
        poison_tail=True,
    )
    expected = _expected_output(q_nope, q_pe, cache, bt_np, [257], 0.125)
    for splits in (1, 0, 4):
        out = metal_mla_paged_attention(
            q_nope,
            q_pe,
            cache,
            bt,
            cl,
            scale=0.125,
            max_seq_len=257,
            total_ctx_tokens=257,
            num_kv_splits=splits,
        )
        _assert_close(out, expected, dtype)


@pytest.mark.parametrize(
    ("ctx_dtype", "zero_val"),
    [(mx.uint32, 0), (mx.int32, -1)],
    ids=["uint32-zero", "int32-negative"],
)
def test_ragged_mixed_ctx_batch(ctx_dtype: mx.Dtype, zero_val: int) -> None:
    """Ragged [0/-1, 1, 200, 1024] exercises zero/neg clamp, bounds, and inactive splits."""
    block_size, dtype = 32, mx.float16
    ctx_lens = [zero_val, 1, 200, 1024]
    max_ctx = max(ctx_lens)
    n_blocks = (max_ctx + block_size - 1) // block_size
    num_seqs, num_heads = len(ctx_lens), 4

    mx.random.seed(13)
    num_blocks = n_blocks * num_seqs
    q_nope = mx.random.normal((num_seqs, num_heads, _KV_LORA_RANK)).astype(dtype)
    q_pe = mx.random.normal((num_seqs, num_heads, _QK_ROPE_HEAD_DIM)).astype(dtype)
    cache = mx.random.normal((num_blocks, block_size, _LATENT_DIM)).astype(dtype)
    bt_np = np.arange(num_blocks - 1, -1, -1, dtype=np.int32).reshape(
        num_seqs, n_blocks
    )
    bt = mx.array(bt_np)
    cl = mx.array(ctx_lens, dtype=ctx_dtype)
    expected = _expected_output(q_nope, q_pe, cache, bt_np, ctx_lens, 0.125)
    for splits in (1, 0, 4):
        out = metal_mla_paged_attention(
            q_nope,
            q_pe,
            cache,
            bt,
            cl,
            scale=0.125,
            max_seq_len=max_ctx,
            total_ctx_tokens=sum(max(c, 0) for c in ctx_lens),
            num_kv_splits=splits,
        )
        _assert_close(out, expected, dtype)
        np.testing.assert_array_equal(np.array(out[0].astype(mx.float32)), 0.0)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_packed_verification_reads_only_the_visible_prefix(dtype: mx.Dtype) -> None:
    """Shared pages, an uneven window crossing a split, and distinct suffixes."""
    qn, qp, cache, _, _, _ = _make_inputs(
        num_seqs=5, num_heads=20, ctx_len=67, block_size=16, dtype=dtype
    )
    tables = mx.array([[4, 2, 7, 5, 1], [4, 3, 0, 0, 0]], dtype=mx.int32)
    lens = [64, 65, 66, 67, 19]
    expanded = tables[mx.array([0, 0, 0, 0, 1])]
    expected = _expected_output(qn, qp, cache, expanded.tolist(), lens, 0.0625)
    for splits in (1, 0, 3):
        kw = {
            "scale": 0.0625,
            "max_seq_len": 67,
            "total_ctx_tokens": sum(lens),
            "num_kv_splits": splits,
            "head_major_out": True,
        }
        packed = metal_mla_paged_attention(
            qn,
            qp,
            cache,
            tables,
            mx.array([67, 19]),
            cu_seqlens_q=mx.array([0, -1, 4, -1, 5])[::2],
            **kw,
        )
        single = metal_mla_paged_attention(
            qn, qp, cache, expanded, mx.array(lens), **kw
        )
        assert mx.array_equal(packed, single).item()
        _assert_close(packed.transpose(1, 0, 2), expected, dtype)


def test_zero_copy_strided_q_and_head_major_out() -> None:
    """Strided Q views + head_major_out=True match contiguous Q bitwise (S=1 & S=4)."""
    _, _, cache, bt, cl, _ = _make_inputs(
        num_seqs=3, num_heads=17, ctx_len=300, block_size=16, dtype=mx.bfloat16, seed=5
    )
    qn_view = (
        mx.random.normal((1, 17, 3, _KV_LORA_RANK))
        .astype(mx.bfloat16)
        .squeeze(0)
        .transpose(1, 0, 2)
    )
    qp_view = (
        mx.random.normal((1, 17, 3, _QK_ROPE_HEAD_DIM))
        .astype(mx.bfloat16)
        .squeeze(0)
        .transpose(1, 0, 2)
    )
    for splits in (1, 4):
        kw = {
            "latent_cache": cache,
            "block_tables": bt,
            "context_lens": cl,
            "scale": 0.06,
            "max_seq_len": 300,
            "total_ctx_tokens": 900,
            "num_kv_splits": splits,
        }
        ref = metal_mla_paged_attention(
            mx.contiguous(qn_view), mx.contiguous(qp_view), **kw
        )
        got = metal_mla_paged_attention(qn_view, qp_view, head_major_out=True, **kw)
        mx.eval(ref, got)
        assert got.shape == (17, 3, _KV_LORA_RANK)
        np.testing.assert_array_equal(
            np.array(got.transpose(1, 0, 2).view(mx.uint16)),
            np.array(ref.view(mx.uint16)),
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("bs", [8, 16, 48, 1024])
def test_strided_padded_cache_matches_reference(dtype: mx.Dtype, bs: int) -> None:
    """Misaligned strided cache pages with NaN slack match FP32 reference."""
    nb = 4
    s_tok = _LATENT_DIM + 3  # odd stride exercises scalar misaligned load path
    s_page = (bs + 1) * s_tok
    rng = np.random.default_rng(31)
    raw_np = np.full((1 + nb * s_page + 5,), np.nan, dtype=np.float32)
    for b_i in range(nb):
        for t_i in range(bs):
            base = 1 + b_i * s_page + t_i * s_tok
            raw_np[base : base + _LATENT_DIM] = rng.normal(0, 0.25, _LATENT_DIM)
    cache = mx.as_strided(
        mx.array(raw_np).astype(dtype)[1:],
        shape=(nb, bs, _LATENT_DIM),
        strides=(s_page, s_tok, 1),
    )
    q_nope = mx.array(rng.normal(0, 0.25, (2, 20, _KV_LORA_RANK))).astype(dtype)
    q_pe = mx.array(rng.normal(0, 0.25, (2, 20, _QK_ROPE_HEAD_DIM))).astype(dtype)
    bt_list, ctxs = [[3, 1, 0], [2, 0, 0]], [2 * bs + 3, bs]
    expected = _expected_output(q_nope, q_pe, cache, bt_list, ctxs, 0.06)
    for splits in (1, 4):
        out = metal_mla_paged_attention(
            q_nope,
            q_pe,
            cache,
            mx.array(bt_list, dtype=mx.int32),
            mx.array(ctxs, dtype=mx.uint32),
            scale=0.06,
            max_seq_len=max(ctxs),
            total_ctx_tokens=sum(ctxs),
            num_kv_splits=splits,
        )
        _assert_close(out, expected, dtype)


def test_empty_batch_and_zero_max_seq_len() -> None:
    """Empty batches and max_seq_len == 0 return exact zero outputs safely."""
    cache = mx.zeros((0, 16, _LATENT_DIM), dtype=mx.float16)
    for num_seqs, head_major in [(0, False), (0, True), (2, False), (2, True)]:
        out = metal_mla_paged_attention(
            mx.ones((num_seqs, 4, _KV_LORA_RANK), dtype=mx.float16),
            mx.ones((num_seqs, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16),
            cache,
            mx.zeros((num_seqs, 0), dtype=mx.int32),
            mx.zeros((num_seqs,), dtype=mx.uint32),
            scale=0.125,
            max_seq_len=0,
            head_major_out=head_major,
        )
        mx.eval(out)
        expected_shape = (
            (4, num_seqs, _KV_LORA_RANK) if head_major else (num_seqs, 4, _KV_LORA_RANK)
        )
        assert out.shape == expected_shape
        np.testing.assert_array_equal(np.array(out.astype(mx.float32)), 0.0)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda kw: kw.update(q_nope=kw["q_nope"][None]), "unexpected tensor rank"),
        (
            lambda kw: kw.update(
                q_nope=kw["q_nope"].astype(mx.float32),
                q_pe=kw["q_pe"].astype(mx.float32),
                latent_cache=kw["latent_cache"].astype(mx.float32),
            ),
            "must be fp16 or bf16",
        ),
        (
            lambda kw: kw.update(latent_cache=kw["latent_cache"].astype(mx.bfloat16)),
            "must share the same dtype",
        ),
        (
            lambda kw: kw.update(
                q_nope=mx.zeros((2, 4, 16), dtype=mx.float16),
                q_pe=mx.zeros((2, 4, 4), dtype=mx.float16),
                latent_cache=mx.zeros((2, 16, 20), dtype=mx.float16),
            ),
            "no instantiation",
        ),
        (
            lambda kw: kw.update(
                q_nope=mx.zeros((4, 4, _KV_LORA_RANK), dtype=mx.float16),
                q_pe=mx.zeros((4, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16),
            ),
            "one block table",
        ),
        (
            lambda kw: kw.update(block_tables=kw["block_tables"].astype(mx.int64)),
            "metadata buffers",
        ),
        (
            lambda kw: kw.update(
                q_nope=mx.zeros((2, _KV_LORA_RANK, 4), dtype=mx.float16).transpose(
                    0, 2, 1
                )
            ),
            "stride\\(-1\\) == 1",
        ),
        (
            lambda kw: kw.update(
                latent_cache=mx.as_strided(
                    mx.zeros((2 * 16 * _LATENT_DIM,), dtype=mx.float16),
                    shape=(2, 16, _LATENT_DIM),
                    strides=(8 * _LATENT_DIM, _LATENT_DIM, 1),
                )
            ),
            "overlaps adjacent blocks",
        ),
        (
            lambda kw: kw.update(latent_cache=kw["latent_cache"][:, :12]),
            "whole number of KV tiles",
        ),
        (
            lambda kw: kw.update(
                block_tables=kw["block_tables"][:1],
                context_lens=kw["context_lens"][:1],
                cu_seqlens_q=mx.array([0, 3]),
            ),
            "span all queries",
        ),
        (lambda kw: kw.update(max_seq_len=-1), "max_seq_len"),
        (lambda kw: kw.update(max_seq_len=33), "exceeds block_tables capacity"),
        (lambda kw: kw.update(num_kv_splits=-1), "num_kv_splits"),
        (lambda kw: kw.update(num_kv_splits=20000), "128 MiB"),
    ],
    ids=[
        "bad-rank",
        "unsupported-fp32",
        "mixed-dtype",
        "unsupported-spec",
        "batch-size-mismatch",
        "bad-metadata-dtype",
        "bad-q-stride",
        "overlapping-cache-pages",
        "tile-crosses-page",
        "bad-window-end",
        "negative-max-seq-len",
        "block-tables-too-narrow",
        "negative-splits",
        "over-cap-splits",
    ],
)
def test_rejects_invalid_inputs(mutate, match: str) -> None:
    """Essential boundary validation: rank, dtype, spec, shape, stride, capacity."""
    q_nope, q_pe, cache, bt, cl, _ = _make_inputs(
        num_seqs=2, num_heads=4, ctx_len=4, block_size=16, dtype=mx.float16
    )
    kw = {
        "q_nope": q_nope,
        "q_pe": q_pe,
        "latent_cache": cache,
        "block_tables": bt,
        "context_lens": cl,
        "scale": 0.125,
        "max_seq_len": 4,
    }
    mutate(kw)
    with pytest.raises(RuntimeError, match=match):
        mx.eval(metal_mla_paged_attention(**kw))
