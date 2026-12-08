# SPDX-License-Identifier: Apache-2.0
"""Direct unit tests for the head-tiled MLA Metal decode kernel (RFC #360).

Covers single-pass direct-output (S == 1) and analytical Split-KV + FP32
log2-LSE Stage 2 reduction (S > 1) over arbitrary context lengths, head counts,
strided/misaligned caches, zero-copy Q/O layouts, and boundary guards.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.metal import metal_mla_paged_attention

# Production shapes — only kv_lora_rank=512, qk_rope_head_dim=64 are
# instantiated in mla.metal.
_KV_LORA_RANK = 512
_QK_ROPE_HEAD_DIM = 64
_LATENT_DIM = _KV_LORA_RANK + _QK_ROPE_HEAD_DIM


def _tolerance(dtype: mx.Dtype) -> tuple[float, float]:
    """Per-dtype (rtol, atol).

    bf16 has 7 mantissa bits — 1 ULP near magnitude 1.0 is ~7.8e-3, so a
    512-dim dot product accumulated through fp32 then cast back to bf16
    routinely shows 1–2 ULP drift vs an einsum-ordered reference. fp16
    has 10 mantissa bits and is much tighter.
    """
    if dtype == mx.bfloat16:
        return 1e-2, 2e-2
    return 1e-3, 1e-3


def _absorbed_mla_dense_reference(
    q_nope: mx.array,  # [num_q, num_heads, kv_lora_rank], fp32
    q_pe: mx.array,  # [num_q, num_heads, qk_rope_head_dim], fp32
    kv_norm: mx.array,  # [num_q, ctx_len, kv_lora_rank], fp32
    k_pe: mx.array,  # [num_q, ctx_len, qk_rope_head_dim], fp32
    scale: float,
) -> mx.array:
    """Pure-MLX absorbed-MLA single attention step.

    All inputs are expected fp32. Returns fp32 output of shape
    [num_q, num_heads, kv_lora_rank].
    """
    nope_scores = mx.einsum("qhd,qtd->qht", q_nope, kv_norm)
    pe_scores = mx.einsum("qhd,qtd->qht", q_pe, k_pe)
    scores = scale * (nope_scores + pe_scores)
    weights = mx.softmax(scores, axis=-1)
    out = mx.einsum("qht,qtd->qhd", weights, kv_norm)
    return out


def _make_inputs(
    *,
    num_seqs: int,
    num_heads: int,
    ctx_len: int,
    block_size: int,
    dtype: mx.Dtype,
    seed: int = 0,
):
    """Build a decode input set that fits ``ctx_len`` worth of valid
    context per sequence. Each sequence is allocated
    ``ceil(ctx_len / block_size)`` blocks; out-of-context slots in the
    last block hold garbage that the kernel must ignore via the ctx_len
    bound. Block tables are contiguous per-seq for simplicity."""
    mx.random.seed(seed)

    n_blocks_per_seq = max(1, (ctx_len + block_size - 1) // block_size)
    num_blocks = n_blocks_per_seq * num_seqs

    q_nope = mx.random.normal(shape=(num_seqs, num_heads, _KV_LORA_RANK)).astype(dtype)
    q_pe = mx.random.normal(shape=(num_seqs, num_heads, _QK_ROPE_HEAD_DIM)).astype(
        dtype
    )
    latent_cache = mx.random.normal(shape=(num_blocks, block_size, _LATENT_DIM)).astype(
        dtype
    )

    block_tables_np = np.arange(num_blocks, dtype=np.int32).reshape(
        num_seqs, n_blocks_per_seq
    )
    block_tables = mx.array(block_tables_np)
    context_lens = mx.array([ctx_len] * num_seqs, dtype=mx.uint32)

    return (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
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
    """Single FP32 dense reference per request across paged (possibly strided) blocks."""
    num_seqs, num_heads, _ = q_nope.shape
    block_size = latent_cache.shape[1]

    outs = []
    for i in range(num_seqs):
        ctx_len = ctx_lens[i]
        if ctx_len <= 0:
            outs.append(mx.zeros((1, num_heads, _KV_LORA_RANK), dtype=mx.float32))
            continue
        n_blocks = (ctx_len + block_size - 1) // block_size
        # Concatenate all valid blocks then slice down to ctx_len.
        gathered = mx.concatenate(
            [latent_cache[int(block_tables[i][b]), :, :] for b in range(n_blocks)],
            axis=0,
        )[:ctx_len, :].astype(mx.float32)
        kv_norm = gathered[:, :_KV_LORA_RANK].reshape(1, ctx_len, _KV_LORA_RANK)
        k_pe = gathered[:, _KV_LORA_RANK:].reshape(1, ctx_len, _QK_ROPE_HEAD_DIM)
        out_i = _absorbed_mla_dense_reference(
            q_nope[i : i + 1, :, :].astype(mx.float32),
            q_pe[i : i + 1, :, :].astype(mx.float32),
            kv_norm,
            k_pe,
            scale,
        )
        outs.append(out_i)
    return mx.concatenate(outs, axis=0)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
def test_decode_single_block(dtype: mx.Dtype, block_size: int) -> None:
    """ctx_len strictly less than block_size — out-of-context tail slots must
    not contribute to the softmax."""
    ctx_len = max(1, block_size // 2)  # 8 or 16
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=2,
        num_heads=4,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=ctx_len,
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len, ctx_len],
        scale=0.125,
    )

    rtol, atol = _tolerance(dtype)
    diff = mx.abs(out.astype(mx.float32) - expected)
    max_abs = mx.max(diff).item()
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item(), (
        f"single-block mismatch (dtype={dtype}, block_size={block_size}, "
        f"ctx_len={ctx_len}): max_abs_diff={max_abs:.5f}"
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
def test_decode_full_block(dtype: mx.Dtype, block_size: int) -> None:
    """ctx_len == block_size — every slot in the block is valid context.
    Catches off-by-one errors in the ctx_len boundary check."""
    ctx_len = block_size
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=3,
        num_heads=4,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=ctx_len,
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len] * 3,
        scale=0.125,
    )

    rtol, atol = _tolerance(dtype)
    diff = mx.abs(out.astype(mx.float32) - expected)
    max_abs = mx.max(diff).item()
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item(), (
        f"full-block mismatch (dtype={dtype}, block_size={block_size}): "
        f"max_abs_diff={max_abs:.5f}"
    )


def test_decode_single_token_context(dtype: mx.Dtype = mx.float16) -> None:
    """ctx_len = 1 — degenerate case. softmax of a single score is
    always 1.0, output should equal kv_norm[0, :]. Catches obviously-wrong
    softmax / accumulation bugs."""
    block_size = 16
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=1,
        num_heads=2,
        ctx_len=1,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=1,
    )

    # Expected: out[0, h, :] = kv_norm[block_idx, 0, :KV_LORA_RANK] for all h
    expected_row = latent_cache[
        int(block_tables_np[0, 0]), 0, :_KV_LORA_RANK
    ]  # [KV_LORA_RANK]
    expected = mx.broadcast_to(
        expected_row.reshape(1, 1, _KV_LORA_RANK), out.shape
    ).astype(dtype)

    rtol, atol = _tolerance(dtype)
    assert mx.allclose(
        out.astype(mx.float32), expected.astype(mx.float32), rtol=rtol, atol=atol
    ).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
def test_decode_two_blocks_with_partial_tail(dtype: mx.Dtype, block_size: int) -> None:
    """ctx_len = block_size + 1 — exercises multi-block paging with a
    1-token partial last block and tail masking."""
    ctx_len = block_size + 1
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=2,
        num_heads=4,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=ctx_len,
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len, ctx_len],
        scale=0.125,
    )
    rtol, atol = _tolerance(dtype)
    diff = mx.abs(out.astype(mx.float32) - expected)
    max_abs = mx.max(diff).item()
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item(), (
        f"two-block mismatch (dtype={dtype}, block_size={block_size}, "
        f"ctx_len={ctx_len}): max_abs_diff={max_abs:.5f}"
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
def test_decode_multi_block_split_kv(dtype: mx.Dtype, block_size: int) -> None:
    """ctx_len = 8 * block_size — spans multiple pages and triggers analytical
    Split-KV + Stage 2 LSE reduction for single-request decode."""
    ctx_len = block_size * 8
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=1,
        num_heads=4,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=ctx_len,
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len],
        scale=0.125,
    )
    rtol, atol = _tolerance(dtype)
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_decode_long_context_split_kv(dtype: mx.Dtype) -> None:
    """ctx_len = 4096 — exercises Split-KV Stage 2 reduction and online softmax
    accumulator stability over 128 pages."""
    block_size = 32
    ctx_len = 4096
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=1,
        num_heads=2,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=ctx_len,
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len],
        scale=0.125,
    )
    rtol, atol = _tolerance(dtype)
    diff = mx.abs(out.astype(mx.float32) - expected)
    max_abs = mx.max(diff).item()
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item(), (
        f"long-context mismatch (dtype={dtype}, ctx_len={ctx_len}): "
        f"max_abs_diff={max_abs:.5f}"
    )


def test_decode_mixed_ctx_batch() -> None:
    """Batch with three ragged sequences [1, 200, 1024] — exercises per-seq
    context_lens bounds and Split-KV Stage 2 with inactive trailing splits."""
    block_size = 32
    ctx_lens = [1, 200, 1024]  # single-block, multi-block, split-KV
    max_ctx = max(ctx_lens)
    n_blocks_per_seq = (max_ctx + block_size - 1) // block_size
    num_seqs = len(ctx_lens)
    num_heads = 4
    dtype = mx.float16

    mx.random.seed(13)
    num_blocks = n_blocks_per_seq * num_seqs
    q_nope = mx.random.normal(shape=(num_seqs, num_heads, _KV_LORA_RANK)).astype(dtype)
    q_pe = mx.random.normal(shape=(num_seqs, num_heads, _QK_ROPE_HEAD_DIM)).astype(
        dtype
    )
    latent_cache = mx.random.normal(shape=(num_blocks, block_size, _LATENT_DIM)).astype(
        dtype
    )
    block_tables_np = np.arange(num_blocks, dtype=np.int32).reshape(
        num_seqs, n_blocks_per_seq
    )
    block_tables = mx.array(block_tables_np)
    context_lens = mx.array(ctx_lens, dtype=mx.uint32)

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=latent_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        scale=0.125,
        max_seq_len=max_ctx,
        total_ctx_tokens=sum(ctx_lens),
    )

    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=ctx_lens,
        scale=0.125,
    )
    rtol, atol = _tolerance(dtype)
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item()


def test_unsupported_kv_lora_rank_raises() -> None:
    """Only kv_lora_rank=512 is instantiated. Anything else must raise at
    dispatch time, not silently dispatch a wrong kernel."""
    q_nope = mx.zeros((1, 2, 16), dtype=mx.float16)
    q_pe = mx.zeros((1, 2, 4), dtype=mx.float16)
    latent_cache = mx.zeros((1, 16, 20), dtype=mx.float16)
    block_tables = mx.zeros((1, 1), dtype=mx.int32)
    context_lens = mx.array([1], dtype=mx.uint32)

    with pytest.raises(RuntimeError, match="no instantiation for kv_lora_rank=16"):
        out = metal_mla_paged_attention(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=latent_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            scale=0.125,
            max_seq_len=1,
        )
        mx.eval(out)


# ---------------------------------------------------------------------------
# Head-tiled MMA + analytical Split-KV coverage (including odd H,
# strided/misaligned caches, zero-copy Q/O, planner invariants, and OOB guards)
# ---------------------------------------------------------------------------


def _call_mla_for_test(
    *,
    q_nope: mx.array,
    q_pe: mx.array,
    latent_cache: mx.array,
    block_tables: mx.array,
    context_lens: mx.array,
    scale: float,
    max_seq_len: int,
    total_ctx_tokens: int = 0,
    head_major_out: bool = False,
    num_kv_splits: int = 0,
) -> mx.array:
    from vllm_metal.metal import get_ops

    return get_ops()._mla_paged_attention_for_test(
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        latent_cache.shape[1],
        scale,
        max_seq_len,
        total_ctx_tokens=total_ctx_tokens,
        head_major_out=head_major_out,
        num_kv_splits=num_kv_splits,
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("num_heads", [1, 17, 20, 128])
def test_head_tiled_matches_dense(
    dtype: mx.Dtype, block_size: int, num_heads: int
) -> None:
    """Single kernel geometry serves all head counts H >= 1 (including odd H)."""
    ctx_len = 384
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=2,
        num_heads=num_heads,
        ctx_len=ctx_len,
        block_size=block_size,
        dtype=dtype,
    )
    expected = _expected_output(
        q_nope,
        q_pe,
        latent_cache,
        block_tables_np,
        ctx_lens=[ctx_len, ctx_len],
        scale=0.125,
    )
    rtol, atol = _tolerance(dtype)
    for splits in (1, 0, 4):
        out = _call_mla_for_test(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=latent_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            scale=0.125,
            max_seq_len=ctx_len,
            total_ctx_tokens=2 * ctx_len,
            num_kv_splits=splits,
        )
        assert mx.allclose(
            out.astype(mx.float32), expected, rtol=rtol, atol=atol
        ).item(), f"dtype={dtype}, bs={block_size}, H={num_heads}, splits={splits}"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("ctx_len", [257, 1025])
def test_split_kv_matches_single_split(dtype: mx.Dtype, ctx_len: int) -> None:
    """Auto-split and forced multi-split Stage 2 merges match S=1 and FP32 ref."""
    (
        q_nope,
        q_pe,
        latent_cache,
        block_tables,
        context_lens,
        block_tables_np,
    ) = _make_inputs(
        num_seqs=1, num_heads=20, ctx_len=ctx_len, block_size=16, dtype=dtype, seed=7
    )
    # Poison out-of-context slack in the last block with NaN.
    ca_np = np.array(latent_cache.astype(mx.float32))
    ca_np[int(block_tables_np[0, -1]), ctx_len % 16 :, :] = np.nan
    latent_cache = mx.array(ca_np).astype(dtype)
    ref = np.array(
        _expected_output(q_nope, q_pe, latent_cache, block_tables_np, [ctx_len], 0.125)
    )
    rtol, atol = _tolerance(dtype)
    outs = [
        _call_mla_for_test(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=latent_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            scale=0.125,
            max_seq_len=ctx_len,
            total_ctx_tokens=ctx_len,
            num_kv_splits=splits,
        )
        for splits in (1, 0, 4)
    ]
    mx.eval(*outs)
    for out in outs:
        arr = np.array(out.astype(mx.float32))
        assert not np.isnan(arr).any()
        np.testing.assert_allclose(arr, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("ctx_len", "num_heads", "dtype"),
    [
        (0, 20, mx.bfloat16),
        (1, 1, mx.bfloat16),
        (7, 17, mx.bfloat16),
        (16, 17, mx.float16),
        (17, 20, mx.bfloat16),
        (257, 20, mx.bfloat16),
        (8193, 20, mx.bfloat16),
    ],
)
def test_adversarial_lengths_and_poisoned_tail(
    ctx_len: int, num_heads: int, dtype: mx.Dtype
) -> None:
    """Zero/odd lengths and NaN-poisoned out-of-bounds slots yield finite exact results."""
    bs = 16
    nb = max(1, (ctx_len + bs - 1) // bs)
    rng = np.random.default_rng(42 + ctx_len)
    q_nope = mx.array(rng.normal(0, 0.25, (1, num_heads, _KV_LORA_RANK))).astype(dtype)
    q_pe = mx.array(rng.normal(0, 0.25, (1, num_heads, _QK_ROPE_HEAD_DIM))).astype(
        dtype
    )
    bt_list = [list(reversed(range(nb)))]
    ca_np = rng.normal(0, 0.25, (nb, bs, _LATENT_DIM)).astype(np.float32)
    tail = ctx_len % bs
    if ctx_len == 0:
        ca_np[:] = np.nan
    elif tail != 0:
        ca_np[bt_list[0][-1], tail:, :] = np.nan
    cache = mx.array(ca_np).astype(dtype)
    bt = mx.array(bt_list, dtype=mx.int32)
    cl = mx.array([ctx_len], dtype=mx.uint32)
    ref = np.array(_expected_output(q_nope, q_pe, cache, bt_list, [ctx_len], 0.06))
    rtol, atol = _tolerance(dtype)
    for splits in (1, 0, 4):
        out = _call_mla_for_test(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=cache,
            block_tables=bt,
            context_lens=cl,
            scale=0.06,
            max_seq_len=ctx_len,
            total_ctx_tokens=ctx_len,
            num_kv_splits=splits,
        )
        mx.eval(out)
        arr = np.array(out.astype(mx.float32))
        assert np.isfinite(arr).all()
        if ctx_len == 0:
            np.testing.assert_array_equal(arr, 0.0)
        else:
            np.testing.assert_allclose(arr, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("splits", [1, 4])
def test_strided_misaligned_cache_with_nan_padding(
    dtype: mx.Dtype, splits: int
) -> None:
    """2-byte misaligned strided cache with odd strides and NaN padding."""
    bs, nb = 16, 4
    s_tok = _LATENT_DIM + 3  # odd stride -> misaligned scalar fallback path
    s_page = (bs + 1) * s_tok
    rng = np.random.default_rng(31)
    raw_np = np.full((1 + nb * s_page + 5,), np.nan, dtype=np.float32)
    for b_i in range(nb):
        for t_i in range(bs):
            base = 1 + b_i * s_page + t_i * s_tok
            raw_np[base : base + _LATENT_DIM] = rng.normal(0, 0.25, _LATENT_DIM)
    raw = mx.array(raw_np).astype(dtype)
    cache = mx.as_strided(
        raw[1:], shape=(nb, bs, _LATENT_DIM), strides=(s_page, s_tok, 1)
    )
    q_nope = mx.array(rng.normal(0, 0.25, (2, 20, _KV_LORA_RANK))).astype(dtype)
    q_pe = mx.array(rng.normal(0, 0.25, (2, 20, _QK_ROPE_HEAD_DIM))).astype(dtype)
    bt_list = [[3, 1, 0], [2, 0, 0]]
    ctxs = [35, 16]
    out = _call_mla_for_test(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=cache,
        block_tables=mx.array(bt_list, dtype=mx.int32),
        context_lens=mx.array(ctxs, dtype=mx.uint32),
        scale=0.06,
        max_seq_len=max(ctxs),
        total_ctx_tokens=sum(ctxs),
        num_kv_splits=splits,
    )
    mx.eval(out)
    arr = np.array(out.astype(mx.float32))
    assert np.isfinite(arr).all()
    ref = np.array(_expected_output(q_nope, q_pe, cache, bt_list, ctxs, 0.06))
    rtol, atol = _tolerance(dtype)
    np.testing.assert_allclose(arr, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("splits", [1, 4])
def test_zero_copy_strided_q_and_head_major_out(splits: int) -> None:
    """squeeze(0).transpose(1,0,2) Q and head_major_out=True match contiguous."""
    _, _, cache, bt, cl, _ = _make_inputs(
        num_seqs=3, num_heads=17, ctx_len=300, block_size=16, dtype=mx.bfloat16, seed=5
    )
    qn_hm = mx.random.normal((1, 17, 3, _KV_LORA_RANK)).astype(mx.bfloat16)
    qp_hm = mx.random.normal((1, 17, 3, _QK_ROPE_HEAD_DIM)).astype(mx.bfloat16)
    qn_view = qn_hm.squeeze(0).transpose(1, 0, 2)
    qp_view = qp_hm.squeeze(0).transpose(1, 0, 2)
    kw = {
        "latent_cache": cache,
        "block_tables": bt,
        "context_lens": cl,
        "scale": 0.06,
        "max_seq_len": 300,
        "total_ctx_tokens": 900,
        "num_kv_splits": splits,
    }
    ref = _call_mla_for_test(
        q_nope=mx.contiguous(qn_view), q_pe=mx.contiguous(qp_view), **kw
    )
    got_hm = _call_mla_for_test(q_nope=qn_view, q_pe=qp_view, head_major_out=True, **kw)
    mx.eval(ref, got_hm)
    assert got_hm.shape == (17, 3, _KV_LORA_RANK)
    np.testing.assert_array_equal(
        np.array(got_hm.transpose(1, 0, 2).view(mx.uint16)),
        np.array(ref.view(mx.uint16)),
    )


def test_public_api_hides_num_kv_splits_override() -> None:
    """Split-count override stays isolated to _mla_paged_attention_for_test
    and max_seq_len is mandatory on the public entry points."""
    import inspect

    from vllm_metal.metal import get_ops

    sig = inspect.signature(metal_mla_paged_attention)
    assert "num_kv_splits" not in sig.parameters
    assert "cu_seqlens_q" not in sig.parameters
    assert sig.parameters["max_seq_len"].default is inspect.Parameter.empty

    q_nope, q_pe, cache, bt, cl, _ = _make_inputs(
        num_seqs=1, num_heads=4, ctx_len=16, block_size=16, dtype=mx.float16
    )
    with pytest.raises(TypeError):
        get_ops().mla_paged_attention_primitive(
            q_nope, q_pe, cache, bt, cl, 16, 0.125, 16, num_kv_splits=2
        )
    with pytest.raises(TypeError):
        get_ops().mla_paged_attention_primitive(q_nope, q_pe, cache, bt, cl, 16, 0.125)


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("raw_len", [32, 2**31, 2**32 - 1])
def test_uint32_context_len_clamps_without_sign_wrap(splits: int, raw_len: int) -> None:
    """GPU Stage 1 and Stage 2 clamp uint32 context_lens strictly unsigned
    against max_seq_len so values >= 2^31 never sign-wrap to 0."""
    q_nope, q_pe, cache, bt, _, bt_np = _make_inputs(
        num_seqs=1, num_heads=4, ctx_len=16, block_size=16, dtype=mx.float16, seed=19
    )
    over_cl = mx.array([raw_len], dtype=mx.uint32)
    out = _call_mla_for_test(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=cache,
        block_tables=bt,
        context_lens=over_cl,
        scale=0.125,
        max_seq_len=16,
        num_kv_splits=splits,
    )
    expected = _expected_output(q_nope, q_pe, cache, bt_np, [16], scale=0.125)
    mx.eval(out, expected)
    rtol, atol = _tolerance(mx.float16)
    assert mx.allclose(out.astype(mx.float32), expected, rtol=rtol, atol=atol).item()

    # Explicit max_seq_len=0 clamps any uint32 length to 0 and returns zeros.
    zero_out = _call_mla_for_test(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=cache,
        block_tables=bt,
        context_lens=over_cl,
        scale=0.125,
        max_seq_len=0,
        num_kv_splits=splits,
    )
    mx.eval(zero_out)
    np.testing.assert_array_equal(np.array(zero_out.astype(mx.float32)), 0.0)


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("neg_len", [-1, -17])
def test_negative_int32_context_len_returns_zeros(splits: int, neg_len: int) -> None:
    """Signed int32 negative context_lens normalize lazily to 0 on host and
    return exact zeros for both S=1 and forced Split-KV."""
    q_nope, q_pe, cache, bt, _, _ = _make_inputs(
        num_seqs=1, num_heads=4, ctx_len=16, block_size=16, dtype=mx.float16, seed=23
    )
    out = _call_mla_for_test(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=cache,
        block_tables=bt,
        context_lens=mx.array([neg_len], dtype=mx.int32),
        scale=0.125,
        max_seq_len=16,
        num_kv_splits=splits,
    )
    mx.eval(out)
    np.testing.assert_array_equal(np.array(out.astype(mx.float32)), 0.0)


def test_mla_split_planner_invariants() -> None:
    """Analytical Split-KV planner enforces shmem occupancy estimate,
    direct S=1 for L <= 32, ragged B_eff scaling, 128 MiB scratch cap,
    split tightening, and monotonic scaling across 10c/32c/40c/80c chips."""
    from vllm_metal.metal import get_ops

    plan = get_ops()._mla_plan_num_kv_splits_for_test
    max_shm = 32768
    # Occupancy estimate caps TGs/core by max_shmem // static_shmem:
    # 8x8x4 (4 SGs, 10368 B): min(16//4, 32768//10368) = 3 -> slots = 96 -> S = 32
    assert plan(32, 4, 10368, max_shm, 8192, 8192, 3, 1, 20)[0] == 32
    # 8x16x8 (8 SGs, 22784 B): min(16//8, 32768//22784) = 1 -> slots = 32 -> S = 10
    assert plan(32, 8, 22784, max_shm, 8192, 8192, 3, 1, 20)[0] == 10
    # 16x8x4 (8 SGs, 11392 B): min(16//8, 32768//11392) = 2 -> slots = 64 -> S = 32
    assert plan(32, 8, 11392, max_shm, 8192, 8192, 2, 1, 20)[0] == 32

    # Short contexts (<= kMinSplitLen=32) stay single-pass direct write.
    assert plan(32, 8, 11392, max_shm, 32, 32, 2, 1, 20)[0] == 1
    assert plan(32, 8, 11392, max_shm, 64, 64, 2, 1, 20)[0] == 2
    assert plan(32, 8, 11392, max_shm, 512, 512, 2, 1, 20)[0] == 16
    # Override=1 forces batch-invariant single-split path.
    assert plan(32, 8, 11392, max_shm, 8192, 8192, 2, 1, 20, 512, 1)[0] == 1

    # Saturated grids stay S=1 (no wave-tail over-splitting to S=3).
    for cores in (10, 32, 40, 80):
        assert plan(cores, 8, 11392, max_shm, 2048, 16 * 2048, 8, 16, 128)[0] == 1

    # Cross-chip scaling for 16x8x4 (M5 10c, M1 Max 32c, M4/M5 Max 40c, M3 Ultra 80c).
    s_by_chip = [
        plan(cores, 8, 11392, max_shm, 8192, 8192, 2, 1, 20)[0]
        for cores in (10, 32, 40, 80)
    ]
    assert s_by_chip == [10, 32, 40, 74]

    # Ragged straggler splits along the long request despite B=16.
    s_rag, per_rag = plan(32, 8, 11392, max_shm, 16384, 15 * 64 + 16384, 2, 16, 20)
    assert s_rag == 30 and per_rag == 560

    # 128 MiB scratch cap bounds huge ragged batches (63x64 + 1x65536, H=128).
    s_cap, _ = plan(80, 8, 11392, max_shm, 65536, 63 * 64 + 65536, 8, 64, 128)
    assert s_cap * 64 * 128 * (512 * 4 + 4) <= (128 << 20)

    # Split tightening leaves zero empty trailing splits for max_seq_len.
    for cores in (10, 32, 40, 80):
        for seq_len in (128, 1024, 2048, 8192, 32768):
            s, per = plan(cores, 8, 11392, max_shm, seq_len, seq_len, 2, 1, 20)
            if s > 1:
                assert per % 16 == 0
                assert (s - 1) * per < seq_len <= s * per


def test_mla_empty_batch_validates_dtype_and_spec() -> None:
    """Empty batches (num_seqs == 0) must still validate dtype and kernel spec."""
    q_nope = mx.zeros((0, 4, _KV_LORA_RANK), dtype=mx.float16)
    q_pe = mx.zeros((0, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16)
    cache = mx.zeros((1, 16, _LATENT_DIM), dtype=mx.float16)
    bt = mx.zeros((0, 0), dtype=mx.int32)
    cl = mx.zeros((0,), dtype=mx.uint32)

    out = metal_mla_paged_attention(
        q_nope=q_nope,
        q_pe=q_pe,
        latent_cache=cache,
        block_tables=bt,
        context_lens=cl,
        scale=0.125,
        max_seq_len=0,
    )
    mx.eval(out)
    assert out.shape == (0, 4, _KV_LORA_RANK)

    with pytest.raises(RuntimeError, match="must be fp16 or bf16"):
        mx.eval(
            metal_mla_paged_attention(
                q_nope=q_nope.astype(mx.float32),
                q_pe=q_pe.astype(mx.float32),
                latent_cache=cache.astype(mx.float32),
                block_tables=bt,
                context_lens=cl,
                scale=0.125,
                max_seq_len=0,
            )
        )

    with pytest.raises(RuntimeError, match="no instantiation"):
        mx.eval(
            metal_mla_paged_attention(
                q_nope=q_nope,
                q_pe=q_pe,
                latent_cache=mx.zeros((1, 64, _LATENT_DIM), dtype=mx.float16),
                block_tables=bt,
                context_lens=cl,
                scale=0.125,
                max_seq_len=0,
            )
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("head_major_out", [False, True])
@pytest.mark.parametrize("empty_cache", [True, False])
@pytest.mark.parametrize("splits", [0, 1, 4])
def test_mla_zero_max_seq_len_empty_backing_returns_zeros(
    dtype: mx.Dtype,
    head_major_out: bool,
    empty_cache: bool,
    splits: int,
) -> None:
    """B > 0 with max_seq_len == 0 and 0-byte block_tables / latent_cache must
    zero-fill output on GPU without binding null Metal buffers (safe under
    MTL_DEBUG_LAYER=1), while still enforcing input and scratch validations."""
    num_seqs, num_heads, block_size = 2, 3, 16
    q_nope = mx.ones((num_seqs, num_heads, _KV_LORA_RANK), dtype=dtype)
    q_pe = mx.ones((num_seqs, num_heads, _QK_ROPE_HEAD_DIM), dtype=dtype)
    cache = mx.zeros((0 if empty_cache else 2, block_size, _LATENT_DIM), dtype=dtype)
    bt = mx.zeros((num_seqs, 0), dtype=mx.int32)
    cl = mx.zeros((num_seqs,), dtype=mx.uint32)

    if splits == 0:
        out = metal_mla_paged_attention(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=cache,
            block_tables=bt,
            context_lens=cl,
            scale=0.125,
            max_seq_len=0,
            head_major_out=head_major_out,
        )
    else:
        out = _call_mla_for_test(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=cache,
            block_tables=bt,
            context_lens=cl,
            scale=0.125,
            max_seq_len=0,
            head_major_out=head_major_out,
            num_kv_splits=splits,
        )
    mx.eval(out)
    expected_shape = (
        (num_heads, num_seqs, _KV_LORA_RANK)
        if head_major_out
        else (num_seqs, num_heads, _KV_LORA_RANK)
    )
    assert out.shape == expected_shape
    assert out.dtype == dtype
    np.testing.assert_array_equal(np.array(out.astype(mx.float32)), 0.0)


def test_mla_zero_max_seq_len_preserves_validations() -> None:
    """Empty-context short-circuit must still reject bad dtypes, specs,
    strided queries, and forced split overrides exceeding the 128 MiB cap."""
    q_nope = mx.zeros((2, 4, _KV_LORA_RANK), dtype=mx.float16)
    q_pe = mx.zeros((2, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16)
    empty_cache = mx.zeros((0, 16, _LATENT_DIM), dtype=mx.float16)
    empty_bt = mx.zeros((2, 0), dtype=mx.int32)
    cl = mx.zeros((2,), dtype=mx.uint32)

    bad_q = mx.as_strided(
        mx.ones((1,), dtype=mx.float16),
        shape=(2, 4, _KV_LORA_RANK),
        strides=(0, 0, 1),
    )
    with pytest.raises(RuntimeError, match="backing span exceeds buffer size"):
        mx.eval(
            metal_mla_paged_attention(
                bad_q, q_pe, empty_cache, empty_bt, cl, 0.125, max_seq_len=0
            )
        )

    with pytest.raises(RuntimeError, match="128 MiB"):
        mx.eval(
            _call_mla_for_test(
                q_nope=q_nope,
                q_pe=q_pe,
                latent_cache=empty_cache,
                block_tables=empty_bt,
                context_lens=cl,
                scale=0.125,
                max_seq_len=0,
                num_kv_splits=10000,
            )
        )


# ---------------------------------------------------------------------------
# Mixed-dtype rejection: every MLA dispatcher picks one Metal specialization
# from q_nope.dtype() but the kernel template binds the same `T` to all
# fp16/bf16 buffers (q_nope, q_pe, latent_cache, out, tmp_out). If they
# disagree the shader silently reinterprets bytes — e.g. a bf16 cache read
# as fp16 — and produces corrupt attention. Validate that we reject up
# front instead.
# ---------------------------------------------------------------------------


def _mixed_dtype_inputs(dtype_q: mx.Dtype, dtype_kv: mx.Dtype):
    """Build a minimal valid input set with mismatched query / cache dtypes.
    Production shapes (kv_lora_rank=512) so the dispatcher gets past the
    shape check and reaches dtype validation."""
    block_size = 16
    num_seqs = 1
    num_heads = 4
    q_nope = mx.zeros((num_seqs, num_heads, _KV_LORA_RANK), dtype=dtype_q)
    q_pe = mx.zeros((num_seqs, num_heads, _QK_ROPE_HEAD_DIM), dtype=dtype_q)
    latent_cache = mx.zeros((1, block_size, _LATENT_DIM), dtype=dtype_kv)
    block_tables = mx.zeros((num_seqs, 1), dtype=mx.int32)
    context_lens = mx.array([1], dtype=mx.uint32)
    return q_nope, q_pe, latent_cache, block_tables, context_lens


def test_mla_rejects_mixed_dtypes_single_pass() -> None:
    """fp16 queries vs bf16 latent cache must raise, not silently corrupt."""
    q_nope, q_pe, latent_cache, btab, ctx_lens = _mixed_dtype_inputs(
        dtype_q=mx.float16, dtype_kv=mx.bfloat16
    )
    with pytest.raises(RuntimeError, match="must share the same dtype"):
        out = metal_mla_paged_attention(
            q_nope=q_nope,
            q_pe=q_pe,
            latent_cache=latent_cache,
            block_tables=btab,
            context_lens=ctx_lens,
            scale=0.125,
            max_seq_len=1,
        )
        mx.eval(out)


def test_mla_non_contiguous_queries_match_contiguous() -> None:
    """Head-major views from transpose().reshape() must match contiguous token-major Q."""
    _, _, latent_cache, block_tables, context_lens, _ = _make_inputs(
        num_seqs=4, num_heads=4, ctx_len=12, block_size=16, dtype=mx.float16
    )
    q_nope_view = (
        mx.random.normal((1, 4, 4, _KV_LORA_RANK))
        .astype(mx.float16)
        .transpose(0, 2, 1, 3)
        .reshape(4, 4, _KV_LORA_RANK)
    )
    q_pe_view = (
        mx.random.normal((1, 4, 4, _QK_ROPE_HEAD_DIM))
        .astype(mx.float16)
        .transpose(0, 2, 1, 3)
        .reshape(4, 4, _QK_ROPE_HEAD_DIM)
    )
    mx.eval(q_nope_view, q_pe_view)
    common = {
        "latent_cache": latent_cache,
        "block_tables": block_tables,
        "context_lens": context_lens,
        "scale": 0.125,
        "max_seq_len": 12,
    }
    expected = metal_mla_paged_attention(
        q_nope=mx.contiguous(q_nope_view), q_pe=mx.contiguous(q_pe_view), **common
    )
    actual = metal_mla_paged_attention(q_nope=q_nope_view, q_pe=q_pe_view, **common)
    mx.eval(expected, actual)
    np.testing.assert_array_equal(np.array(actual), np.array(expected))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda kw: kw.update(
                latent_cache=mx.zeros((2, _LATENT_DIM, 16), dtype=mx.float16).transpose(
                    0, 2, 1
                )
            ),
            "stride\\(2\\) == 1",
        ),
        (
            lambda kw: kw.update(
                latent_cache=mx.as_strided(
                    mx.zeros((2 * 16 * _LATENT_DIM,), dtype=mx.float16),
                    shape=(2, 16, _LATENT_DIM),
                    strides=(16 * _LATENT_DIM, _LATENT_DIM - 1, 1),
                )
            ),
            "token stride",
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
            lambda kw: kw.update(
                q_nope=mx.zeros((2, _KV_LORA_RANK, 4), dtype=mx.float16).transpose(
                    0, 2, 1
                )
            ),
            "stride\\(-1\\) == 1",
        ),
        (
            lambda kw: kw.update(
                q_nope=mx.as_strided(
                    mx.ones((1,), dtype=mx.float16),
                    shape=(2, 4, _KV_LORA_RANK),
                    strides=(_KV_LORA_RANK, _KV_LORA_RANK, 1),
                )
            ),
            "strided q_nope backing span exceeds buffer size",
        ),
        (
            lambda kw: kw.update(
                q_pe=mx.as_strided(
                    mx.ones((1,), dtype=mx.float16),
                    shape=(2, 4, _QK_ROPE_HEAD_DIM),
                    strides=(0, 0, 1),
                )
            ),
            "strided q_pe backing span exceeds buffer size",
        ),
        (
            lambda kw: kw.update(q_nope=kw["q_nope"][None]),
            "unexpected tensor rank",
        ),
        (
            lambda kw: kw.update(
                q_nope=mx.zeros((4, 4, _KV_LORA_RANK), dtype=mx.float16),
                q_pe=mx.zeros((4, 4, _QK_ROPE_HEAD_DIM), dtype=mx.float16),
            ),
            "q_len == 1",
        ),
        (
            lambda kw: kw.update(block_tables=kw["block_tables"].astype(mx.int64)),
            "metadata buffers",
        ),
        (
            lambda kw: kw.update(
                q_nope=kw["q_nope"].astype(mx.float32),
                q_pe=kw["q_pe"].astype(mx.float32),
                latent_cache=kw["latent_cache"].astype(mx.float32),
            ),
            "must be fp16 or bf16",
        ),
        (
            lambda kw: kw.update(max_seq_len=-1),
            "max_seq_len must be >= 0",
        ),
        (
            lambda kw: kw.update(max_seq_len=33),  # block_tables has 1 block * 16 = 16
            "exceeds block_tables capacity",
        ),
        (
            lambda kw: kw.update(
                latent_cache=mx.zeros((0, 16, _LATENT_DIM), dtype=mx.float16),
                max_seq_len=4,
            ),
            "latent_cache must have at least one block",
        ),
    ],
    ids=[
        "bad-cache-inner-stride",
        "overlapping-token-stride",
        "overlapping-page-stride",
        "bad-q-inner-stride",
        "oob-strided-q-nope",
        "oob-strided-q-pe",
        "bad-rank",
        "batch-size-mismatch",
        "bad-metadata-dtype",
        "unsupported-fp32",
        "negative-max-seq-len",
        "block-tables-too-narrow",
        "empty-cache-positive-max-seq-len",
    ],
)
def test_mla_rejects_invalid_inputs(mutate, match: str) -> None:
    """Reject invalid inner/overlapping strides, OOB strided Q, rank, dtype, and bounds."""
    q_nope, q_pe, latent_cache, block_tables, context_lens, _ = _make_inputs(
        num_seqs=2, num_heads=4, ctx_len=4, block_size=16, dtype=mx.float16
    )
    kw = {
        "q_nope": q_nope,
        "q_pe": q_pe,
        "latent_cache": latent_cache,
        "block_tables": block_tables,
        "context_lens": context_lens,
        "scale": 0.125,
        "max_seq_len": 4,
    }
    mutate(kw)
    with pytest.raises(RuntimeError, match=match):
        mx.eval(metal_mla_paged_attention(**kw))


def test_mla_for_test_rejects_invalid_splits() -> None:
    """Private _mla_paged_attention_for_test rejects negative and over-cap splits."""
    q_nope, q_pe, latent_cache, block_tables, context_lens, _ = _make_inputs(
        num_seqs=1, num_heads=4, ctx_len=16, block_size=16, dtype=mx.float16
    )
    with pytest.raises(RuntimeError, match="num_kv_splits must be >= 0"):
        mx.eval(
            _call_mla_for_test(
                q_nope=q_nope,
                q_pe=q_pe,
                latent_cache=latent_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                scale=0.125,
                max_seq_len=16,
                num_kv_splits=-1,
            )
        )
    with pytest.raises(RuntimeError, match="exceeds 128 MiB cap"):
        mx.eval(
            _call_mla_for_test(
                q_nope=q_nope,
                q_pe=q_pe,
                latent_cache=latent_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                scale=0.125,
                max_seq_len=16,
                num_kv_splits=20000,
            )
        )
