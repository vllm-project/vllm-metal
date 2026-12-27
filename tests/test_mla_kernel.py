# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.metal import get_ops, metal_mla_paged_attention

_KV_LORA_RANK = 512
_QK_ROPE_HEAD_DIM = 64
_LATENT_DIM = _KV_LORA_RANK + _QK_ROPE_HEAD_DIM


def _plan(lengths, heads, splits=0, cu_seqlens_q=None):
    if cu_seqlens_q is None:
        cu_seqlens_q = list(range(len(lengths) + 1))
    return get_ops().mla_decode_plan(lengths, cu_seqlens_q, heads, splits)


def _tolerance(dtype: mx.Dtype) -> tuple[float, float]:
    return (1e-2, 2e-2) if dtype == mx.bfloat16 else (1e-3, 1e-3)


def _make_inputs(
    *,
    num_seqs: int,
    num_heads: int,
    ctx_len: int,
    block_size: int,
    dtype: mx.Dtype,
    poison_tail: bool = False,
):
    mx.random.seed(0)
    n_blocks = max(1, (ctx_len + block_size - 1) // block_size)
    num_blocks = n_blocks * num_seqs

    q_nope = mx.random.normal((num_seqs, num_heads, _KV_LORA_RANK)).astype(dtype)
    q_pe = mx.random.normal((num_seqs, num_heads, _QK_ROPE_HEAD_DIM)).astype(dtype)
    latent_cache = mx.random.normal((num_blocks, block_size, _LATENT_DIM)).astype(dtype)
    tables = mx.arange(num_blocks).reshape(num_seqs, n_blocks)
    if poison_tail and ctx_len % block_size:
        latent_cache[tables[:, -1], ctx_len % block_size :] = mx.nan
    return q_nope, q_pe, latent_cache, tables


def _expected_output(
    q_nope: mx.array,
    q_pe: mx.array,
    latent_cache: mx.array,
    block_tables: np.ndarray | list[list[int]],
    ctx_lens: list[int],
    scale: float,
) -> mx.array:
    """Dense FP32 absorbed-MLA reference across paged (possibly strided) blocks."""
    num_heads = q_nope.shape[1]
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


@pytest.mark.parametrize(
    ("dtype", "block_size", "length", "heads", "splits"),
    [
        (mx.float16, 16, 1, 4, 0),
        (mx.bfloat16, 32, 32, 64, 1),
        (mx.float16, 16, 17, 17, 1),
        (mx.float16, 16, 257, 20, 0),
        (mx.bfloat16, 32, 4096, 2, 37),
    ],
)
def test_paged_decode_matches_reference(dtype, block_size, length, heads, splits):
    qn, qp, cache, tables = _make_inputs(
        num_seqs=2,
        num_heads=heads,
        ctx_len=length,
        block_size=block_size,
        dtype=dtype,
        poison_tail=True,
    )
    lengths = [length, length]
    plan = _plan(lengths, heads, splits)
    out = metal_mla_paged_attention(qn, qp, cache, tables, plan, scale=0.125)
    expected = _expected_output(qn, qp, cache, tables.tolist(), lengths, 0.125)
    _assert_close(out, expected, dtype)


@pytest.mark.parametrize("splits", [1, 4])
def test_ragged_batch_zeroes_empty_rows(splits: int) -> None:
    lengths = [-1, 0, 1, 200, 1024]
    qn, qp, cache, tables = _make_inputs(
        num_seqs=len(lengths),
        num_heads=4,
        ctx_len=max(lengths),
        block_size=32,
        dtype=mx.float16,
    )
    tables = tables[:, ::-1]
    plan = _plan(lengths, 4, splits)
    out = metal_mla_paged_attention(qn, qp, cache, tables, plan, scale=0.125)
    expected = _expected_output(qn, qp, cache, tables.tolist(), lengths, 0.125)
    _assert_close(out, expected, mx.float16)
    np.testing.assert_array_equal(np.array(out[:2]), 0.0)


@pytest.mark.parametrize(("splits", "slots"), [(1, 0), (3, 12)])
def test_packed_verification_reads_only_the_visible_prefix(splits: int, slots: int):
    qn, qp, cache, _ = _make_inputs(
        num_seqs=5, num_heads=20, ctx_len=67, block_size=16, dtype=mx.float16
    )
    tables = mx.array([[4, 2, 7, 5, 1], [4, 3, 0, 0, 0]], dtype=mx.int32)
    lengths = [64, 65, 66, 67, 19]
    expanded = tables[mx.array([0, 0, 0, 0, 1])]
    expected = _expected_output(qn, qp, cache, expanded.tolist(), lengths, 0.0625)
    plan = _plan([67, 19], 20, splits, [0, 4, 5])
    out = metal_mla_paged_attention(qn, qp, cache, tables, plan, scale=0.0625)
    _assert_close(out, expected, mx.float16)
    assert plan.scratch_slots == slots
    per_token = metal_mla_paged_attention(
        qn, qp, cache, expanded, _plan(lengths, 20, splits), scale=0.0625
    )
    assert mx.array_equal(out, per_token).item()


def test_ragged_split_budget_charges_only_live_partials() -> None:
    # A rectangular 64 x 64 allocation would exceed the 128 MiB cap.
    assert _plan([8192] + [16] * 63, 20, 64).scratch_slots == 127


@pytest.mark.parametrize("splits", [1, 4])
def test_strided_queries_and_head_major_output(splits: int) -> None:
    qn, qp, cache, tables = _make_inputs(
        num_seqs=3, num_heads=17, ctx_len=300, block_size=16, dtype=mx.bfloat16
    )
    qn = qn.reshape(17, 3, -1).transpose(1, 0, 2)
    qp = qp.reshape(17, 3, -1).transpose(1, 0, 2)
    lengths = [300] * 3
    plan = _plan(lengths, 17, splits)
    out = metal_mla_paged_attention(
        qn, qp, cache, tables, plan, scale=0.06, head_major_out=True
    )
    expected = _expected_output(qn, qp, cache, tables.tolist(), lengths, 0.06)
    _assert_close(out.transpose(1, 0, 2), expected, mx.bfloat16)
    contiguous = metal_mla_paged_attention(
        mx.contiguous(qn), mx.contiguous(qp), cache, tables, plan, scale=0.06
    )
    assert mx.array_equal(out.transpose(1, 0, 2), contiguous).item()


@pytest.mark.parametrize(
    ("bs", "dtype"), [(8, mx.float16), (48, mx.bfloat16), (1024, mx.float16)]
)
def test_strided_padded_cache_matches_reference(bs: int, dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(31)
    raw = np.full((4, bs + 1, _LATENT_DIM + 3), np.nan, dtype=np.float32)
    raw[:, :bs, 1 : 1 + _LATENT_DIM] = rng.normal(0, 0.25, (4, bs, _LATENT_DIM))
    cache = mx.array(raw).astype(dtype)[:, :bs, 1 : 1 + _LATENT_DIM]
    qn = mx.array(rng.normal(0, 0.25, (2, 20, _KV_LORA_RANK))).astype(dtype)
    qp = mx.array(rng.normal(0, 0.25, (2, 20, _QK_ROPE_HEAD_DIM))).astype(dtype)
    tables, lengths = [[3, 1, 0], [2, 0, 0]], [2 * bs + 3, bs]
    expected = _expected_output(qn, qp, cache, tables, lengths, 0.06)
    out = metal_mla_paged_attention(
        qn, qp, cache, mx.array(tables), _plan(lengths, 20), scale=0.06
    )
    _assert_close(out, expected, dtype)


def test_empty_batch_and_zero_max_seq_len() -> None:
    cache = mx.zeros((0, 16, _LATENT_DIM), dtype=mx.float16)
    for num_seqs, head_major in [(0, False), (2, True)]:
        out = metal_mla_paged_attention(
            mx.ones((num_seqs, 4, _KV_LORA_RANK), dtype=mx.float16),
            mx.ones((num_seqs, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16),
            cache,
            mx.zeros((num_seqs, 0), dtype=mx.int32),
            _plan([0] * num_seqs, 4),
            scale=0.125,
            head_major_out=head_major,
        )
        mx.eval(out)
        expected_shape = (
            (4, num_seqs, _KV_LORA_RANK) if head_major else (num_seqs, 4, _KV_LORA_RANK)
        )
        assert out.shape == expected_shape
        np.testing.assert_array_equal(np.array(out.astype(mx.float32)), 0.0)


@pytest.mark.parametrize(
    ("length", "heads", "splits", "offsets", "match"),
    [
        (4, 4, -1, [0, 1], "num_kv_splits"),
        (4, 4, 0, [0, 5], "query length"),
        (4, 4, 0, [1, 2], "cu_seqlens_q"),
        (4, 4, 0, [0, 0], "query length"),
        (8192, 512, 256, [0, 1], "128 MiB"),
    ],
)
def test_rejects_invalid_plan(length, heads, splits, offsets, match):
    with pytest.raises(RuntimeError, match=match):
        _plan([length], heads, splits, offsets)


@pytest.mark.parametrize(
    ("field", "invalid", "match"),
    [
        ("q_nope", lambda q: q[None], "unexpected tensor rank"),
        ("latent_cache", lambda c: c.astype(mx.bfloat16), "must share the same dtype"),
        ("block_tables", lambda t: t[:1], "one block table"),
        ("block_tables", lambda t: t.astype(mx.int64), "metadata buffers"),
        ("q_nope", lambda q: q.reshape(2, -1, 4).transpose(0, 2, 1), "stride"),
        (
            "latent_cache",
            lambda c: mx.as_strided(c, c.shape, (8 * _LATENT_DIM, _LATENT_DIM, 1)),
            "overlaps adjacent blocks",
        ),
        ("latent_cache", lambda c: c[:, :12], "whole number of KV tiles"),
        ("plan", lambda _: _plan([33, 4], 4), "exceeds block_tables capacity"),
    ],
)
def test_rejects_invalid_inputs(field, invalid, match):
    qn, qp, cache, tables = _make_inputs(
        num_seqs=2, num_heads=4, ctx_len=4, block_size=16, dtype=mx.float16
    )
    kw = {
        "q_nope": qn,
        "q_pe": qp,
        "latent_cache": cache,
        "block_tables": tables,
        "plan": _plan([4, 4], 4),
    }
    kw[field] = invalid(kw[field])
    with pytest.raises(RuntimeError, match=match):
        mx.eval(metal_mla_paged_attention(**kw, scale=0.125))


@pytest.mark.parametrize(
    ("dtype", "rank", "match"),
    [(mx.float32, 512, "must be fp16 or bf16"), (mx.float16, 16, "no instantiation")],
)
def test_rejects_unsupported_kernel_shapes(dtype, rank, match):
    with pytest.raises(RuntimeError, match=match):
        metal_mla_paged_attention(
            mx.zeros((1, 4, rank), dtype=dtype),
            mx.zeros((1, 4, 64), dtype=dtype),
            mx.zeros((1, 16, rank + 64), dtype=dtype),
            mx.array([[0]]),
            _plan([4], 4),
            scale=0.125,
        )
