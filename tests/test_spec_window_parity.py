# SPDX-License-Identifier: Apache-2.0
"""Spec-decode window-mode paged attention parity (issue #465).

A K+1-token speculative-verification window can be dispatched two ways through
``paged_attention_primitive``:

- expanded: K+1 one-token ``cu_seqlens`` segments (``window_seqlen_q=1``), the
  per-token decode path spec verification used before window mode;
- windowed: one K+1-token segment (``window_seqlen_q=K+1``), where a threadgroup
  owns the window's rows and shares each KV read across them.

The window gate keys the split-KV partition decision on the split-equivalent
grid (``num_heads * total_q_tokens``), the same grid the expanded path uses, so
the two dispatch the same kernel family and are BITWISE identical on any GPU
core count -- the shape band that otherwise diverged on 16-core parts is covered
here (32q/8kv, single-sequence windows).  Both are also checked against the
pure-MLX reference.

Deterministic, no model load: runs in CI (``pytest -m "not slow" tests/``)
against the source-built kernel.  Coverage spans what the dispatch gate can
route into window mode: dtypes fp16/bf16/fp32 and TurboQuant, both GQA head
counts plus every admitted head size (64..256, incl. non-multiples of 32), the
kernel block sizes {8, 16, 32}, windows 2..12 (odd tails and past the old
8-row cap), sliding window, mixed decode+window batches, both split-KV kernel
families forced deterministically, the masked-±inf V skip, and the
window-hint contract fail-fasts.

Run with:
    python -m pytest tests/test_spec_window_parity.py -v
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from tools.attention_bench_utils import attention_tolerances, ref_paged_attn
from vllm_metal.attention.caches.turboquant import (
    get_v_centroids,
    turbo_quant_encode,
)
from vllm_metal.metal import get_ops

HEAD_SIZE = 128
BLOCK_SIZE = 16
V_BITS = 3


def _cache(
    num_blocks: int,
    num_kv_heads: int,
    dtype: mx.Dtype,
    head_size: int = HEAD_SIZE,
    block_size: int = BLOCK_SIZE,
) -> mx.array:
    return mx.random.normal(
        shape=(num_blocks, block_size, num_kv_heads, head_size)
    ).astype(dtype)


def _run(
    query: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    num_kv_heads: int,
    tables: list[list[int]],
    seq_lens: list[int],
    cu_seqlens: list[int] | mx.array,
    max_kv: int,
    window_seqlen_q: int,
    sliding_window: int,
    head_size: int = HEAD_SIZE,
    block_size: int = BLOCK_SIZE,
    **kwargs: object,
) -> mx.array:
    out = get_ops().paged_attention_primitive(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        head_size**-0.5,
        0.0,
        mx.array(tables, dtype=mx.int32),
        mx.array(seq_lens, dtype=mx.int32),
        mx.array(cu_seqlens, dtype=mx.int32),
        block_size,
        max_kv,
        sliding_window,
        window_seqlen_q=window_seqlen_q,
        **kwargs,
    )
    mx.eval(out)
    return out


def _expanded_and_windowed(
    num_q_heads: int,
    num_kv_heads: int,
    dtype: mx.Dtype,
    ctx: int | list[int],
    windows: list[int],
    sliding_window: int,
    seed: int,
    head_size: int = HEAD_SIZE,
    block_size: int = BLOCK_SIZE,
    *,
    compact: bool = False,
    score_terms: bool = False,
) -> tuple[mx.array, mx.array, list[int]]:
    """Run the same query/cache expanded vs windowed; return (expanded, windowed,
    per-sequence total lengths)."""
    mx.random.seed(seed)
    ops = get_ops()
    prefixes = [ctx] * len(windows) if isinstance(ctx, int) else ctx
    total_q = sum(windows)
    lens = [p + w for p, w in zip(prefixes, windows, strict=True)]
    max_kv = max(lens)
    blocks_per_seq = (max_kv + block_size - 1) // block_size
    key_cache = _cache(
        blocks_per_seq * len(windows), num_kv_heads, dtype, head_size, block_size
    )
    value_cache = _cache(
        blocks_per_seq * len(windows), num_kv_heads, dtype, head_size, block_size
    )
    query = mx.random.normal(shape=(total_q, num_q_heads, head_size)).astype(dtype)
    extra: dict[str, object] = {}
    if score_terms:
        extra["sinks"] = mx.random.normal((total_q, num_q_heads)).astype(mx.float32)
        extra["relative_bias"] = mx.random.normal((total_q, num_q_heads, 64)).astype(
            dtype
        )
    mx.eval(key_cache, value_cache, query, *extra.values())
    tables = [
        list(range(s * blocks_per_seq, (s + 1) * blocks_per_seq))
        for s in range(len(windows))
    ]

    exp_tables, exp_seq, exp_cu = [], [], [0]
    for s, (p, w) in enumerate(zip(prefixes, windows, strict=True)):
        for j in range(w):
            exp_tables.append(tables[s])
            exp_seq.append(p + j + 1)
            exp_cu.append(exp_cu[-1] + 1)
    exp_extra = dict(extra)
    win_extra = dict(extra)
    if compact:
        row_plan = ops.gqa_decode_length_plan(exp_seq)
        exp_extra.update(
            num_decode_requests=total_q,
            num_decode_tokens=total_q,
            max_decode_context_len=max_kv,
            gqa_length_plan=row_plan,
        )
        win_extra["gqa_length_plan"] = row_plan
    expanded = _run(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        exp_tables,
        exp_seq,
        exp_cu,
        max_kv,
        1,
        sliding_window,
        head_size,
        block_size,
        **exp_extra,
    )

    win_cu = [0]
    for w in windows:
        win_cu.append(win_cu[-1] + w)
    windowed = _run(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        tables,
        lens,
        win_cu,
        max_kv,
        max(windows),
        sliding_window,
        head_size,
        block_size,
        **win_extra,
    )
    return expanded, windowed, lens


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads",
    [(16, 8), (32, 8)],  # 0.6B and 8B GQA; 32q/8kv is the split-KV band
)
@pytest.mark.parametrize("ctx", [512, 8192])
@pytest.mark.parametrize("window", [2, 4, 5, 6, 8])  # K+1 for K in 1..7
def test_windowed_matches_expanded(
    dtype: mx.Dtype, num_q_heads: int, num_kv_heads: int, ctx: int, window: int
) -> None:
    """Windowed GQA dispatch is bitwise identical to the GQA expanded path
    (correctness vs the reference is covered by test_windowed_matches_reference)."""
    expanded, windowed, _ = _expanded_and_windowed(
        num_q_heads, num_kv_heads, dtype, ctx, [window], sliding_window=-1, seed=0
    )
    assert mx.array_equal(expanded, windowed), (
        f"window vs expanded not bitwise: {num_q_heads}q/{num_kv_heads}kv "
        f"{dtype} ctx={ctx} window={window}"
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(16, 8), (32, 8)])
@pytest.mark.parametrize("ctx", [512, 8192])
def test_windowed_matches_reference(
    dtype: mx.Dtype, num_q_heads: int, num_kv_heads: int, ctx: int
) -> None:
    """Windowed output matches the pure-MLX gather-then-SDPA reference."""
    mx.random.seed(1)
    window = 6
    lens = [ctx + window]
    max_kv = lens[0]
    blocks = (max_kv + BLOCK_SIZE - 1) // BLOCK_SIZE
    key_cache = _cache(blocks, num_kv_heads, dtype)
    value_cache = _cache(blocks, num_kv_heads, dtype)
    query = mx.random.normal(shape=(window, num_q_heads, HEAD_SIZE)).astype(dtype)
    mx.eval(key_cache, value_cache, query)
    table = [list(range(blocks))]
    windowed = _run(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        table,
        lens,
        [0, window],
        max_kv,
        window,
        -1,
    )
    ref = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=[window],
        kv_lens=lens,
        block_tables=np.array(table),
        scale=HEAD_SIZE**-0.5,
    )
    mx.eval(ref)
    atol, rtol = attention_tolerances(dtype)
    np.testing.assert_allclose(
        np.array(windowed.astype(mx.float32)),
        np.array(ref.astype(mx.float32)),
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.parametrize("head_size", [64, 80, 96, 112, 192, 256])
def test_windowed_matches_expanded_head_sizes(head_size: int) -> None:
    """Bitwise parity for every head size the dispatch gate admits (<= 256),
    including non-multiple-of-32 head sizes."""
    expanded, windowed, _ = _expanded_and_windowed(
        16, 8, mx.float16, 512, [6], sliding_window=-1, seed=5, head_size=head_size
    )
    assert mx.array_equal(expanded, windowed), f"head_size={head_size}"


@pytest.mark.parametrize("block_size", [8, 32])
def test_windowed_matches_expanded_block_sizes(block_size: int) -> None:
    """Bitwise parity for the other kernel-instantiated block sizes."""
    expanded, windowed, _ = _expanded_and_windowed(
        16, 8, mx.float16, 512, [6], sliding_window=-1, seed=6, block_size=block_size
    )
    assert mx.array_equal(expanded, windowed), f"block_size={block_size}"


def test_windowed_matches_expanded_large_window() -> None:
    """Windows past the old 8-row cap still take GQA window mode and stay
    bitwise identical."""
    for window in (12, 16):
        expanded, windowed, _ = _expanded_and_windowed(
            16, 8, mx.float16, 2048, [window], sliding_window=-1, seed=7
        )
        assert mx.array_equal(expanded, windowed), f"window={window}"


def test_windowed_matches_expanded_zero_context_window() -> None:
    """A merged window over an empty prefix stays bitwise identical."""
    for window in (2, 4, 16):
        expanded, windowed, _ = _expanded_and_windowed(
            16, 8, mx.float16, 0, [window], sliding_window=-1, seed=9
        )
        assert mx.array_equal(expanded, windowed), f"window={window}"


def test_windowed_single_partition_family() -> None:
    """Force the single-pass direct-output family on every machine: total KV
    fits one 128-token partition."""
    ops = get_ops()
    prev = ops._set_paged_dispatch_diagnostics(True)
    try:
        ctx, window = 100, 6
        expanded, windowed, _ = _expanded_and_windowed(
            16, 8, mx.float16, ctx, [window], sliding_window=-1, seed=8
        )
        assert ops.last_paged_dispatch() == "gqa_window"
        assert ops.last_gqa_num_partitions() == 1
        assert mx.array_equal(expanded, windowed)
    finally:
        ops._set_paged_dispatch_diagnostics(prev)


def test_windowed_forced_split_family() -> None:
    """Force the partitioned split-KV family on every machine."""
    ops = get_ops()
    prev = ops._set_paged_dispatch_diagnostics(True)
    try:
        num_q_heads, window = 8, 6
        expanded, windowed, _ = _expanded_and_windowed(
            num_q_heads, 8, mx.float16, 2048, [window], sliding_window=-1, seed=9
        )
        assert ops.last_paged_dispatch() == "gqa_window"
        assert ops.last_gqa_num_partitions() > 1
        assert mx.array_equal(expanded, windowed)
    finally:
        ops._set_paged_dispatch_diagnostics(prev)


@pytest.mark.parametrize(
    "cu,total_q,hint,match",
    [
        (
            [0, 6],
            6,
            2,
            r"window_seqlen_q=2 does not match the longest cu_seqlens_q segment \(6\)",
        ),
        (
            [0, 1, 6],
            6,
            3,
            r"window_seqlen_q=3 does not match the longest cu_seqlens_q segment \(5\)",
        ),
        (
            [0, 4],
            4,
            6,
            r"window_seqlen_q=6 does not match the longest cu_seqlens_q segment \(4\)",
        ),
        (
            [0, 4],
            6,
            6,
            r"must start at 0 and end at the query row count \(6\), got 1 segment",
        ),
        (
            [1, 7],
            7,
            6,
            r"must start at 0 and end at the query row count \(7\), got 1 segment",
        ),
        (
            [0],
            6,
            6,
            r"must start at 0 and end at the query row count \(6\), got 0 segment",
        ),
        ([0], 6, 1, r"nonempty query needs at least one segment"),
        (
            [0, 0, 6],
            6,
            6,
            r"segment 0 is empty \(0 -> 0\); every window-mode segment needs at least one query row",
        ),
        (
            [0, 6],
            6,
            0,
            r"window_seqlen_q must be >= 1 \(1 = per-token decode\), got 0",
        ),
        (
            [0, 6],
            6,
            -1,
            r"window_seqlen_q must be >= 1 \(1 = per-token decode\), got -1",
        ),
    ],
    ids=[
        "understated",
        "understated-average-blind",
        "overstated",
        "cu-end-mismatch",
        "cu-start-nonzero",
        "cu-no-segments",
        "cu-no-segments-without-window",
        "empty-segment",
        "hint-zero",
        "hint-negative",
    ],
)
def test_window_hint_contract_rejected(
    cu: list[int], total_q: int, hint: int, match: str
) -> None:
    """window_seqlen_q must equal the longest segment of a structurally valid
    cu_seqlens_q.  An understated hint leaves window rows unwritten — including
    the mixed-length batch a per-batch average check cannot see (segments
    [1, 5] with hint 3 satisfy total <= num_seqs * hint yet drop the fifth
    row) — so the primitive rejects the whole contract-violation family."""
    mx.random.seed(10)
    key_cache = _cache(4, 8, mx.float16)
    value_cache = _cache(4, 8, mx.float16)
    query = mx.random.normal(shape=(total_q, 16, HEAD_SIZE)).astype(mx.float16)
    mx.eval(key_cache, value_cache, query)
    num_segments = len(cu) - 1
    with pytest.raises(ValueError, match=match):
        _run(
            query,
            key_cache,
            value_cache,
            8,
            [list(range(4))] * num_segments,
            [56] * num_segments,
            cu,
            56,
            hint,
            -1,
        )


def test_window_hint_evaluates_lazy_loaded_metadata(tmp_path) -> None:
    """NPZ-backed cumulative lengths can be validated before attention runs."""
    mx.random.seed(16)
    query = mx.random.normal((4, 16, HEAD_SIZE)).astype(mx.float16)
    args = (
        query,
        _cache(4, 8, mx.float16),
        _cache(4, 8, mx.float16),
        8,
        [[0, 1, 2, 3]],
        [54],
    )
    kwargs = {"max_kv": 54, "window_seqlen_q": 4, "sliding_window": -1}
    expected = _run(*args, [0, 4], **kwargs)

    path = tmp_path / "metadata.npz"
    mx.savez(str(path), cu=mx.array([0, 4], dtype=mx.int32))
    loaded_cu = mx.load(str(path))["cu"]
    actual = _run(*args, loaded_cu, **kwargs)
    assert mx.array_equal(actual, expected)


def test_window_hint_rejects_non_int32_cu() -> None:
    """Window-mode validation reads cu_seqlens_q host-side as int32; any
    other dtype is rejected before the bytes could be reinterpreted."""
    mx.random.seed(13)
    window = 4
    key_cache = _cache(4, 8, mx.float16)
    value_cache = _cache(4, 8, mx.float16)
    query = mx.random.normal(shape=(window, 16, HEAD_SIZE)).astype(mx.float16)
    mx.eval(key_cache, value_cache, query)
    with pytest.raises(
        ValueError, match="cu_seqlens_q must be int32 for window-mode validation"
    ):
        get_ops().paged_attention_primitive(
            query,
            key_cache,
            value_cache,
            8,
            HEAD_SIZE**-0.5,
            0.0,
            mx.array([list(range(4))], dtype=mx.int32),
            mx.array([50 + window], dtype=mx.int32),
            mx.array([0, window], dtype=mx.int64),
            BLOCK_SIZE,
            50 + window,
            -1,
            window_seqlen_q=window,
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "ctx,windows,compact",
    [
        (50, [4], False),
        (2048, [4, 2], False),
        ([4096, 96], [4, 2], True),
    ],
    ids=["single-pass", "split-kv", "compact-skewed"],
)
def test_wide_head_window_routes_to_varlen_gqa_decode(
    dtype: mx.Dtype, ctx: int | list[int], windows: list[int], compact: bool
) -> None:
    """Heads past PA_WINDOW_MAX_HEAD_SIZE (512) route merged verification
    windows to 1-row varlen GqaDecode, matching expanded decode bit for bit."""
    ops = get_ops()
    prev = ops._set_paged_dispatch_diagnostics(True)
    try:
        expanded, windowed, _ = _expanded_and_windowed(
            16,
            8,
            dtype,
            ctx,
            windows,
            sliding_window=-1,
            seed=12,
            head_size=512,
            compact=compact,
        )
        assert ops.last_paged_dispatch() == "gqa_decode"
    finally:
        ops._set_paged_dispatch_diagnostics(prev)
    assert mx.array_equal(expanded, windowed)


def test_windowed_skips_masked_inf_v() -> None:
    """A ±inf V value at a position only later window rows may attend must not
    leak into earlier rows: the w == 0 skip keeps their accumulation sequence
    identical to the expanded dispatch (0 * inf would otherwise inject NaN)."""
    mx.random.seed(11)
    ctx, window = 48, 4
    total_len = ctx + window
    blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    key_cache = _cache(blocks, 8, mx.float16)
    value_cache = _cache(blocks, 8, mx.float16)
    poison_pos = ctx + 2  # visible only to window rows 2 and 3
    value_cache[poison_pos // BLOCK_SIZE, poison_pos % BLOCK_SIZE, :, :] = float("inf")
    query = mx.random.normal(shape=(window, 16, HEAD_SIZE)).astype(mx.float16)
    mx.eval(key_cache, value_cache, query)
    table = list(range(blocks))

    expanded = _run(
        query,
        key_cache,
        value_cache,
        8,
        [table] * window,
        [ctx + j + 1 for j in range(window)],
        list(range(window + 1)),
        total_len,
        1,
        -1,
    )
    windowed = _run(
        query,
        key_cache,
        value_cache,
        8,
        [table],
        [total_len],
        [0, window],
        total_len,
        window,
        -1,
    )
    # Rows 0-1 never see the poisoned position: bitwise parity must hold and
    # the outputs must stay finite.  Rows 2-3 legitimately read the inf in
    # both dispatches, so they are excluded (NaN compares unequal to itself).
    assert mx.array_equal(expanded[:2], windowed[:2])
    assert bool(mx.all(mx.isfinite(windowed[:2].astype(mx.float32))))


@pytest.mark.parametrize("sliding_window", [512])
@pytest.mark.parametrize("window", [2, 6])
def test_windowed_matches_expanded_sliding_window(
    sliding_window: int, window: int
) -> None:
    """Bitwise parity holds with a sliding window (Gemma-style)."""
    expanded, windowed, _ = _expanded_and_windowed(
        16, 8, mx.float16, 8192, [window], sliding_window, seed=2
    )
    assert mx.array_equal(expanded, windowed)


def test_windowed_matches_expanded_mixed_batch() -> None:
    """A batch mixing a plain decode and two different-length verify windows
    stays bitwise identical across dispatch."""
    expanded, windowed, _ = _expanded_and_windowed(
        16, 8, mx.float16, 8192, [1, 4, 6], sliding_window=-1, seed=3
    )
    assert mx.array_equal(expanded, windowed)


def test_windowed_compact_scratch_matches_expanded_skewed_batch() -> None:
    """Skewed multi-request verification windows pack compact per-row Split-KV
    scratch and reject per-sequence length plans."""
    ops = get_ops()
    prev = ops._set_paged_dispatch_diagnostics(True)
    try:
        expanded, windowed, lens = _expanded_and_windowed(
            32,
            8,
            mx.bfloat16,
            [8192, 120, 255, 64],
            [4, 1, 5, 2],
            sliding_window=-1,
            seed=21,
            compact=True,
        )
        assert ops.last_paged_dispatch() == "gqa_window"
        assert ops.last_gqa_num_partitions() > 1
    finally:
        ops._set_paged_dispatch_diagnostics(prev)
    assert mx.array_equal(expanded, windowed)

    with pytest.raises(ValueError, match="gqa_length_plan"):
        _run(
            mx.zeros((4, 16, HEAD_SIZE), mx.float16),
            _cache(4, 8, mx.float16),
            _cache(4, 8, mx.float16),
            8,
            [[0, 1], [2, 3]],
            [32, 32],
            [0, 2, 4],
            32,
            2,
            -1,
            gqa_length_plan=ops.gqa_decode_length_plan(lens[:2]),
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("ctx", [100, 2048], ids=["single-pass", "split-kv"])
@pytest.mark.parametrize("sliding_window", [-1, 256])
def test_windowed_relative_bias_and_query_sinks_matches_expanded(
    dtype: mx.Dtype, ctx: int, sliding_window: int
) -> None:
    """2-D query sinks + 3-D relative bias route to GqaWindow and match
    expanded GqaDecode bit-for-bit across 1-pass and 2-pass."""
    ops = get_ops()
    prev = ops._set_paged_dispatch_diagnostics(True)
    try:
        expanded, windowed, _ = _expanded_and_windowed(
            8,
            2,
            dtype,
            ctx,
            [5, 3],
            sliding_window,
            seed=27,
            score_terms=True,
        )
        assert ops.last_paged_dispatch() == "gqa_window"
    finally:
        ops._set_paged_dispatch_diagnostics(prev)
    assert mx.array_equal(expanded, windowed)


@pytest.mark.parametrize("quant", ["q8_0", "q4_0"])
@pytest.mark.parametrize("head_size", [HEAD_SIZE, 512])
@pytest.mark.parametrize(
    "prefixes,windows,compact",
    [
        ([8192], [4], False),
        ([8192], [6], False),
        ([4096, 96], [4, 2], True),
    ],
    ids=["w4", "w6", "compact-skewed"],
)
def test_windowed_matches_expanded_turboquant(
    quant: str, head_size: int, prefixes: list[int], windows: list[int], compact: bool
) -> None:
    """Bitwise parity holds for TurboQuant K/V caches across head sizes and
    skewed compact Split-KV verification windows."""
    mx.random.seed(4)
    ops = get_ops()
    num_kv_heads, num_q_heads = 8, 16
    lens = [p + w for p, w in zip(prefixes, windows, strict=True)]
    total_q = sum(windows)
    max_len = max(lens)
    blocks_per_seq = (max_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    nblocks = blocks_per_seq * len(windows)
    kv_len = nblocks * BLOCK_SIZE
    k = mx.random.normal(shape=(kv_len, num_kv_heads, head_size)).astype(mx.float16)
    v = mx.random.normal(shape=(kv_len, num_kv_heads, head_size)).astype(mx.float16)
    query = mx.random.normal(shape=(total_q, num_q_heads, head_size)).astype(mx.float16)
    mx.eval(k, v, query)
    (k_packed, k_scale, k_zero), (v_packed, v_scale) = turbo_quant_encode(k, v, quant)
    sg = k_scale.shape[-1]
    kc = k_packed.reshape(nblocks, BLOCK_SIZE, num_kv_heads, -1)
    vc = v_packed.reshape(nblocks, BLOCK_SIZE, num_kv_heads, -1)
    ks = k_scale.reshape(nblocks, BLOCK_SIZE, num_kv_heads, sg)
    vs = v_scale.reshape(nblocks, BLOCK_SIZE, num_kv_heads, sg)
    kz = k_zero.reshape(nblocks, BLOCK_SIZE, num_kv_heads, sg)
    mx.eval(kc, vc, ks, vs, kz)
    tables = [
        list(range(s * blocks_per_seq, (s + 1) * blocks_per_seq))
        for s in range(len(windows))
    ]

    def run_tq(bt, seq_lens, cu, wq, **extra):
        out = ops.turboquant_paged_attention_primitive(
            query,
            kc,
            vc,
            num_kv_heads,
            head_size**-0.5,
            0.0,
            mx.array(bt, dtype=mx.int32),
            mx.array(seq_lens, dtype=mx.int32),
            mx.array(cu, dtype=mx.int32),
            BLOCK_SIZE,
            max_len,
            -1,
            ks,
            vs,
            kz,
            get_v_centroids(V_BITS),
            quant,
            v_bits=V_BITS,
            window_seqlen_q=wq,
            **extra,
        )
        mx.eval(out)
        return out

    exp_tables, exp_seq, exp_cu = [], [], [0]
    for s, (p, w) in enumerate(zip(prefixes, windows, strict=True)):
        for j in range(w):
            exp_tables.append(tables[s])
            exp_seq.append(p + j + 1)
            exp_cu.append(exp_cu[-1] + 1)
    win_cu = [0]
    for w in windows:
        win_cu.append(win_cu[-1] + w)
    exp_extra: dict[str, object] = {}
    win_extra: dict[str, object] = {}
    if compact:
        row_plan = ops.gqa_decode_length_plan(exp_seq)
        exp_extra.update(
            num_decode_requests=total_q,
            num_decode_tokens=total_q,
            max_decode_context_len=max_len,
            gqa_length_plan=row_plan,
        )
        win_extra["gqa_length_plan"] = row_plan

    expanded = run_tq(exp_tables, exp_seq, exp_cu, 1, **exp_extra)
    windowed = run_tq(tables, lens, win_cu, max(windows), **win_extra)
    assert mx.array_equal(expanded, windowed)
