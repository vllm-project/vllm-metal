# SPDX-License-Identifier: Apache-2.0
"""End-to-end test for materialized-MLA prefill. Absorbed-MLA prefill is routed
through materialized full K/V + standard MHA (MLX SDPA), which must match the
absorbed kv_lora-space path (the absorption identity). On by default for
absorbed models; no custom kernel; works on any GPU."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vllm_metal.attention import context as pac
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.impls.mla import (
    MLAPagedAttentionWrapper,
    materialized_min_new_tokens_with_past,
)

MultiLinear = pytest.importorskip("mlx_lm.models.mla").MultiLinear

# GLM-4.7-Flash dims (small num_heads / hidden for a fast test).
_H, _NOPE, _ROPE, _KVL, _VD, _HID, _BLK = 4, 128, 64, 512, 128, 256, 16


class _AbsorbedInner(nn.Module):
    """Absorbed-MLA stub shaped like glm4_moe_lite (MultiLinear embed_q/unembed_out)."""

    def __init__(self) -> None:
        super().__init__()
        self.q_lora_rank = None
        self.num_heads = _H
        self.q_head_dim = _NOPE + _ROPE
        self.qk_nope_head_dim = _NOPE
        self.qk_rope_head_dim = _ROPE
        self.kv_lora_rank = _KVL
        self.v_head_dim = _VD
        self.scale = (_NOPE + _ROPE) ** -0.5
        self.q_proj = nn.Linear(_HID, _H * (_NOPE + _ROPE), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(_HID, _KVL + _ROPE, bias=False)
        self.kv_a_layernorm = nn.LayerNorm(_KVL)
        self.embed_q = MultiLinear(_NOPE, _KVL, _H)
        self.unembed_out = MultiLinear(_KVL, _VD, _H)
        self.o_proj = nn.Linear(_H * _VD, _HID, bias=False)

    def rope(self, x: mx.array, offset: int = 0) -> mx.array:
        return x


@pytest.fixture(autouse=True)
def _clear_ctx():
    pac.clear_context()
    yield
    pac.clear_context()


def _make(quantize: bool = False, num_blocks: int = 8):
    mx.random.seed(0)
    inner = _AbsorbedInner()
    inner.apply(lambda p: p.astype(mx.float16))
    if quantize:
        # GLM-4.7-Flash-4bit ships embed_q/unembed_out as QuantizedMultiLinear,
        # whose quantized_matmul broadcasts the per-head weights differently from
        # the dense `x @ weight` — guards the 4bit materialization shape path.
        inner.embed_q = inner.embed_q.to_quantized(64, 4)
        inner.unembed_out = inner.unembed_out.to_quantized(64, 4)
    cache = MLAPagedLatentCache(
        num_layers=1,
        latent_dim=_KVL + _ROPE,
        num_blocks=num_blocks,
        block_size=_BLK,
        dtype=mx.float16,
    )
    return (
        inner,
        cache,
        MLAPagedAttentionWrapper(inner, layer_idx=0, latent_cache=cache),
    )


@pytest.mark.parametrize(
    ("quantize", "atol"),
    [(False, 2e-2), (True, 6e-2)],
    ids=["dense", "quantized-4bit"],
)
def test_materialized_prefill_matches_absorbed_loop(
    quantize: bool, atol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner, cache, wrapper = _make(quantize=quantize)
    lens = [16, 48]  # 2 prefill requests, past=0, block-aligned
    total = sum(lens)
    cu = [0] + [int(c) for c in np.cumsum(lens)]
    ctx = pac.PagedAttentionContext(
        slot_mapping=list(range(total)),
        block_tables=[[0], [1, 2, 3]],
        context_lens=list(lens),
        cu_seqlens=cu,
        offsets=[0, 0],
    )
    x = mx.random.normal((1, total, _HID)).astype(mx.float16)

    def run() -> mx.array:
        cache.latent_caches[0] = mx.zeros_like(cache.latent_caches[0])
        pac.set_context(ctx)
        out = wrapper(x, mask=None, cache=None)
        mx.eval(out)
        pac.clear_context()
        return out

    # Reference: force the gate off → absorbed kv_lora-space (512-wide MQA) loop.
    monkeypatch.setattr(
        MLAPagedAttentionWrapper, "_materialized_segments", lambda *a, **k: None
    )
    ref = run()
    monkeypatch.undo()  # restore the real gate → materialized path (on by default)
    mat = run()

    assert mat.shape == (1, total, _HID)
    np.testing.assert_allclose(np.array(mat), np.array(ref), atol=atol, rtol=1e-2)


def _ctx(context_lens: list[int], cu_seqlens: list[int]) -> pac.PagedAttentionContext:
    return pac.PagedAttentionContext(
        slot_mapping=list(range(cu_seqlens[-1])),
        block_tables=[[i] for i in range(len(context_lens))],
        context_lens=context_lens,
        cu_seqlens=cu_seqlens,
        offsets=[
            c - (e - s)
            for c, s, e in zip(
                context_lens, cu_seqlens[:-1], cu_seqlens[1:], strict=True
            )
        ],
    )


def test_materialized_segments_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Segments route independently: pure prefill and continuation chunks with
    >= ``_materialized_min_new_with_past`` new tokens materialize; small
    chunks with cached context and decode-shaped rows stay absorbed. With no
    routed multi-token segment the batch keeps the absorbed/kernel paths."""
    inner, _, wrapper = _make()
    route = wrapper._materialized_segments
    # Fixture attention dims (nope/rope/v = 128/64/128, kv_lora 512) are the
    # DeepSeek-V2/V3 family's → threshold 256.
    assert wrapper._materialized_min_new_with_past == 256
    # pure prefill (past=0): ctx_len == num_new → routed even when small
    assert route(inner, _ctx([2], [0, 2])) == [True]
    # chunked prefill below the new-token threshold → nothing routed
    for num_new in (2, 255):
        assert route(inner, _ctx([4 + num_new], [0, num_new])) is None
    # chunked prefill at the threshold: past>0, num_new==256 → routed
    assert route(inner, _ctx([4 + 256], [0, 256])) == [True]
    # decode row packed ahead of a prefill: only the prefill is routed
    assert route(inner, _ctx([4, 2], [0, 1, 3])) == [False, True]
    # decode rows + small continuation + large continuation + fresh prefill
    assert route(inner, _ctx([9, 7, 4 + 8, 4 + 512, 16], [0, 1, 2, 10, 522, 538])) == [
        False,
        False,
        False,
        True,
        True,
    ]
    # pure decode → nothing routed
    assert route(inner, _ctx([4, 5], [0, 1, 2])) is None
    # decode rows never route, even with the threshold at 1
    monkeypatch.setattr(wrapper, "_materialized_min_new_with_past", 1)
    assert route(inner, _ctx([4, 3], [0, 1, 3])) == [False, True]


@pytest.mark.parametrize(
    ("quantize", "atol"),
    [(False, 2e-2), (True, 6e-2)],
    ids=["dense", "quantized-4bit"],
)
def test_chunked_prefill_matches_absorbed_loop(
    quantize: bool, atol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed batch: one fresh prefill plus two continuation chunks (past
    non-block-aligned and block-aligned). Materialized output must match the
    absorbed kv_lora-space loop."""
    inner, cache, wrapper = _make(quantize=quantize, num_blocks=12)
    # The continuation chunks below are smaller than the dims-derived
    # threshold; drop it so they exercise the materialized path.
    monkeypatch.setattr(wrapper, "_materialized_min_new_with_past", 1)

    def slots(block_ids: list[int], start: int, num: int) -> list[int]:
        return [
            block_ids[pos // _BLK] * _BLK + pos % _BLK
            for pos in range(start, start + num)
        ]

    # Phase 1: prefill request B (20 tokens → blocks 4,5) and request C
    # (32 tokens → blocks 6,7) to seed past context in the cache.
    ctx1 = pac.PagedAttentionContext(
        slot_mapping=slots([4, 5], 0, 20) + slots([6, 7], 0, 32),
        block_tables=[[4, 5], [6, 7]],
        context_lens=[20, 32],
        cu_seqlens=[0, 20, 52],
        offsets=[0, 0],
    )
    x1 = mx.random.normal((1, 52, _HID)).astype(mx.float16)

    # Phase 2: A fresh 16-token prefill (block 0); B continues past=20
    # (non-block-aligned: next slots land mid-block in block 5, then block 8);
    # C continues past=32 (block-aligned, one new token-block: block 9).
    ctx2 = pac.PagedAttentionContext(
        slot_mapping=(
            slots([0], 0, 16) + slots([4, 5, 8], 20, 24) + slots([6, 7, 9], 32, 8)
        ),
        block_tables=[[0], [4, 5, 8], [6, 7, 9]],
        context_lens=[16, 44, 40],
        cu_seqlens=[0, 16, 40, 48],
        offsets=[0, 20, 32],
    )
    x2 = mx.random.normal((1, 48, _HID)).astype(mx.float16)

    # Under the patched threshold every phase-2 segment is routed to the
    # materialized path, so the `mat` arm below really exercises it.
    assert wrapper._materialized_segments(inner, ctx2) == [True, True, True]

    def run() -> mx.array:
        # Identical cache for both arms: reset, then re-run phase 1.
        cache.latent_caches[0] = mx.zeros_like(cache.latent_caches[0])
        pac.set_context(ctx1)
        mx.eval(wrapper(x1, mask=None, cache=None))
        pac.clear_context()
        pac.set_context(ctx2)
        out = wrapper(x2, mask=None, cache=None)
        mx.eval(out)
        pac.clear_context()
        return out

    # Reference: force the gate off → absorbed kv_lora-space (512-wide MQA) loop.
    monkeypatch.setattr(
        MLAPagedAttentionWrapper, "_materialized_segments", lambda *a, **k: None
    )
    ref = run()
    monkeypatch.undo()  # restores gate AND threshold — re-patch the threshold
    monkeypatch.setattr(wrapper, "_materialized_min_new_with_past", 1)
    mat = run()

    assert mat.shape == (1, 48, _HID)
    np.testing.assert_allclose(np.array(mat), np.array(ref), atol=atol, rtol=1e-2)


@pytest.mark.parametrize(
    ("quantize", "atol"),
    [(False, 2e-2), (True, 6e-2)],
    ids=["dense", "quantized-4bit"],
)
def test_mixed_decode_prefill_batch_routes_per_segment(
    quantize: bool, atol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Continuous-batching shape: decode rows packed ahead of a fresh prefill,
    a large continuation and a small continuation. Only the prefill-shaped
    segments above the threshold materialize; decode rows and the small chunk
    take the absorbed attention, and the combined output matches the
    all-absorbed loop."""
    inner, cache, wrapper = _make(quantize=quantize, num_blocks=16)
    # Scaled-down threshold: the 24-token continuation clears it, the
    # 8-token one does not.
    monkeypatch.setattr(wrapper, "_materialized_min_new_with_past", 16)

    def slots(block_ids: list[int], start: int, num: int) -> list[int]:
        return [
            block_ids[pos // _BLK] * _BLK + pos % _BLK
            for pos in range(start, start + num)
        ]

    # Phase 1 seeds past context: D1 (5 tokens, block 10), D2 (17, blocks
    # 11,12), B (20, blocks 4,5), C (32, blocks 6,7).
    ctx1 = pac.PagedAttentionContext(
        slot_mapping=(
            slots([10], 0, 5)
            + slots([11, 12], 0, 17)
            + slots([4, 5], 0, 20)
            + slots([6, 7], 0, 32)
        ),
        block_tables=[[10], [11, 12], [4, 5], [6, 7]],
        context_lens=[5, 17, 20, 32],
        cu_seqlens=[0, 5, 22, 42, 74],
        offsets=[0, 0, 0, 0],
    )
    x1 = mx.random.normal((1, 74, _HID)).astype(mx.float16)

    # Phase 2 (decode first, then prefill — the runner's packed order):
    # D1, D2 decode one token each; A fresh 16-token prefill; B continues
    # past=20 with 24 new (routed); C continues past=32 with 8 new (absorbed).
    ctx2 = pac.PagedAttentionContext(
        slot_mapping=(
            slots([10], 5, 1)
            + slots([11, 12], 17, 1)
            + slots([0], 0, 16)
            + slots([4, 5, 8], 20, 24)
            + slots([6, 7, 9], 32, 8)
        ),
        block_tables=[[10], [11, 12], [0], [4, 5, 8], [6, 7, 9]],
        context_lens=[6, 18, 16, 44, 40],
        cu_seqlens=[0, 1, 2, 18, 42, 50],
        offsets=[5, 17, 0, 20, 32],
        num_decode_requests=2,
    )
    x2 = mx.random.normal((1, 50, _HID)).astype(mx.float16)
    assert wrapper._materialized_segments(inner, ctx2) == [
        False,
        False,
        True,
        True,
        False,
    ]

    absorbed_calls: list[int] = []
    real_absorbed = MLAPagedAttentionWrapper._absorbed_segment

    def spy(self, *args, **kwargs):
        absorbed_calls.append(args[-1])
        return real_absorbed(self, *args, **kwargs)

    def run() -> mx.array:
        cache.latent_caches[0] = mx.zeros_like(cache.latent_caches[0])
        pac.set_context(ctx1)
        mx.eval(wrapper(x1, mask=None, cache=None))
        pac.clear_context()
        absorbed_calls.clear()
        pac.set_context(ctx2)
        out = wrapper(x2, mask=None, cache=None)
        mx.eval(out)
        pac.clear_context()
        return out

    monkeypatch.setattr(MLAPagedAttentionWrapper, "_absorbed_segment", spy)
    mat = run()
    assert absorbed_calls == [4]  # only the small continuation

    # Exercise the general SDPA path for the reference.
    monkeypatch.setattr(cache, "has_strided_pages", False)
    monkeypatch.setattr(
        MLAPagedAttentionWrapper, "_materialized_segments", lambda *a, **k: None
    )
    ref = run()
    assert absorbed_calls == [0, 1, 2, 3, 4]

    assert mat.shape == (1, 50, _HID)
    np.testing.assert_allclose(np.array(mat), np.array(ref), atol=atol, rtol=1e-2)


@pytest.mark.parametrize(
    ("nope", "rope", "v", "expected"),
    [
        (128, 64, 128, 256),  # DeepSeek-V2 / V2-Lite / V3, Kimi-K2
        (192, 64, 256, 512),  # GLM-4.7-Flash
        (512, 64, 512, None),  # materialized attention wider than absorbed
    ],
    ids=["deepseek", "glm-4.7-flash", "never"],
)
def test_materialized_threshold_from_attention_dims(
    nope: int, rope: int, v: int, expected: int | None
) -> None:
    """The continuation threshold follows the attention dims: the FLOP
    break-even times the measured margin, rounded up to 64 tokens."""
    assert (
        materialized_min_new_tokens_with_past(
            kv_lora_rank=512, qk_nope_head_dim=nope, qk_rope_head_dim=rope, v_head_dim=v
        )
        == expected
    )


def test_threshold_none_blocks_only_cached_context_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no profitable threshold, continuation chunks stay absorbed while
    pure-prefill segments still materialize."""
    inner, _, wrapper = _make()
    monkeypatch.setattr(wrapper, "_materialized_min_new_with_past", None)
    assert wrapper._materialized_segments(inner, _ctx([4 + 1024], [0, 1024])) is None
    assert wrapper._materialized_segments(
        inner, _ctx([4 + 1024, 32], [0, 1024, 1056])
    ) == [False, True]


def test_shared_storage_matches_count_based_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill, then decode over dirty shared storage must match a zeroed cache."""
    from tests.stub_runner import initialize_mla_runtime
    from vllm_metal.attention.caches import storage as storage_mod

    allocate = storage_mod.allocate_kv_cache_lazily

    def allocate_dirty(*args, **kwargs):
        tensors = allocate(*args, **kwargs)
        for tensor in tensors.values():
            tensor.fill_(float("nan"))
        return tensors

    monkeypatch.setattr(storage_mod, "allocate_kv_cache_lazily", allocate_dirty)
    inner, _, count_based = _make(num_blocks=16)
    runtime = initialize_mla_runtime(
        16, num_layers=1, kv_lora_rank=_KVL, rope_dim=_ROPE, block_size=_BLK
    )
    shared = MLAPagedAttentionWrapper(inner, layer_idx=0, latent_cache=runtime._cache)

    pasts = [5, 17, 30, 9, 21, 12]
    tables = [[1 + 2 * i, 2 + 2 * i] for i in range(len(pasts))]

    def slots(block_ids: list[int], start: int, num: int) -> list[int]:
        return [
            block_ids[pos // _BLK] * _BLK + pos % _BLK
            for pos in range(start, start + num)
        ]

    prefill = pac.PagedAttentionContext(
        slot_mapping=[
            s for t, p in zip(tables, pasts, strict=True) for s in slots(t, 0, p)
        ],
        block_tables=tables,
        context_lens=pasts,
        cu_seqlens=[0] + [int(c) for c in np.cumsum(pasts)],
        offsets=[0] * len(pasts),
    )
    decode = pac.PagedAttentionContext(
        slot_mapping=[slots(t, p, 1)[0] for t, p in zip(tables, pasts, strict=True)],
        block_tables=tables,
        context_lens=[p + 1 for p in pasts],
        cu_seqlens=list(range(len(pasts) + 1)),
        offsets=pasts,
        num_decode_requests=len(pasts),
    )
    x1 = mx.random.normal((1, sum(pasts), _HID)).astype(mx.float16)
    x2 = mx.random.normal((1, len(pasts), _HID)).astype(mx.float16)

    def run(wrapper: MLAPagedAttentionWrapper) -> mx.array:
        pac.set_context(prefill)
        mx.eval(wrapper(x1, mask=None, cache=None))
        pac.set_context(decode)
        out = wrapper(x2, mask=None, cache=None)
        mx.eval(out)
        pac.clear_context()
        return out

    np.testing.assert_array_equal(np.array(run(shared)), np.array(run(count_based)))


@pytest.mark.parametrize("quantize", [False, True], ids=["dense", "quantized-4bit"])
def test_absorbed_attention_folds_query_heads(
    quantize: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The query heads share one latent K/V head, so SDPA gets one head with
    nheads * q_len query rows (a per-head layout rereads K and V per head) and
    the result matches the per-head layout, with a request axis and a causal
    mask."""
    import vllm_metal.attention.impls.mla as mla_mod

    inner, _, wrapper = _make(quantize=quantize)
    b, q_len, ctx = 3, 2, 24
    rq_nope = mx.random.normal((b, _H, q_len, _NOPE)).astype(mx.float16)
    rq_pe = mx.random.normal((b, _H, q_len, _ROPE)).astype(mx.float16)
    all_kv_norm = mx.random.normal((b, ctx, _KVL)).astype(mx.float16)
    k_pe = mx.random.normal((b, 1, ctx, _ROPE)).astype(mx.float16)
    rows = mx.arange(q_len).reshape(-1, 1)
    causal_mask = (mx.arange(ctx) <= ctx - q_len + rows).reshape(1, 1, q_len, ctx)

    queries: list[tuple[int, ...]] = []
    real_sdpa = mla_mod.scaled_dot_product_attention

    def sdpa_spy(q, k, v, **kwargs):
        queries.append(tuple(q.shape))
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(mla_mod, "scaled_dot_product_attention", sdpa_spy)
    out = wrapper._apply_absorbed_mla_attention(
        rq_nope=rq_nope,
        rq_pe=rq_pe,
        all_kv_norm=all_kv_norm,
        k_pe=k_pe,
        causal_mask=causal_mask,
    )
    assert queries == [(b, 1, _H * q_len, _KVL)]

    pe = mx.where(
        causal_mask,
        (rq_pe * inner.scale) @ k_pe.swapaxes(-1, -2),
        mx.finfo(mx.float16).min,
    )
    kv = all_kv_norm[:, None]
    ref = inner.unembed_out(
        mx.fast.scaled_dot_product_attention(
            inner.embed_q(rq_nope), kv, kv, scale=inner.scale, mask=pe
        )
    )
    assert out.shape == ref.shape == (b, _H, q_len, _VD)
    np.testing.assert_allclose(np.array(out), np.array(ref), atol=1e-2, rtol=1e-2)


def test_batched_decode_matches_single_request() -> None:
    """Batched MLA kernel decode must match decoding each request alone."""
    _, _, wrapper = _make(num_blocks=4)
    pasts = [3, 5]
    x_prefill = mx.random.normal((1, sum(pasts), _HID)).astype(mx.float16)
    x_decode = mx.random.normal((1, 2, _HID)).astype(mx.float16)

    pac.set_context(
        pac.PagedAttentionContext(
            slot_mapping=[*range(3), *range(_BLK, _BLK + 5)],
            block_tables=[[0], [1]],
            context_lens=pasts,
            cu_seqlens=[0, 3, 8],
            offsets=[0, 0],
        )
    )
    mx.eval(wrapper(x_prefill, mask=None, cache=None))

    pac.set_context(
        pac.PagedAttentionContext(
            slot_mapping=[3, _BLK + 5],
            block_tables=[[0], [1]],
            context_lens=[4, 6],
            cu_seqlens=[0, 1, 2],
            offsets=pasts,
            num_decode_requests=2,
        )
    )
    batched = wrapper(x_decode, mask=None, cache=None)
    mx.eval(batched)

    singles = []
    for i, past in enumerate(pasts):
        pac.set_context(
            pac.PagedAttentionContext(
                slot_mapping=[i * _BLK + past],
                block_tables=[[i]],
                context_lens=[past + 1],
                cu_seqlens=[0, 1],
                offsets=[past],
                num_decode_requests=1,
            )
        )
        singles.append(wrapper(x_decode[:, i : i + 1], mask=None, cache=None))

    mx.eval(*singles)
    np.testing.assert_allclose(
        np.array(batched),
        np.array(mx.concatenate(singles, axis=1)),
        rtol=2e-3,
        atol=2e-3,
    )


def _mixed_step_ctx(
    tables: list[list[int]],
    entries: list[tuple[int, int]],
    num_decode_requests: int = 0,
) -> pac.PagedAttentionContext:
    slots = [
        tbl[(p + k) // _BLK] * _BLK + (p + k) % _BLK
        for tbl, (p, q) in zip(tables, entries, strict=True)
        for k in range(q)
    ]
    return pac.PagedAttentionContext(
        slot_mapping=slots,
        num_decode_requests=num_decode_requests,
        num_decode_tokens=sum(q for _, q in entries[:num_decode_requests]),
        block_tables=tables,
        context_lens=[p + q for p, q in entries],
        cu_seqlens=[0] + [int(c) for c in np.cumsum([q for _, q in entries])],
        offsets=[p for p, _ in entries],
    )


@pytest.mark.parametrize(
    ("entries", "num_decode", "expected_batch"),
    [
        ([(0, 1), (0, 1)], 0, (2, 2)),
        ([(16, 1), (0, 1)], 1, (2, 2)),
        ([(16, 4), (16, 1)], 2, (2, 5)),
        ([(16, 4), (16, 1), (0, 8)], 2, (2, 5)),
        ([(16, 1), (0, 8), (16, 1), (0, 1)], 1, (2, 2)),
        ([(16, 1), (16, 3), (0, 1)], 1, (2, 2)),
    ],
    ids=["fresh", "decode-fresh", "verify", "verify-prefill", "prefix-hit", "chunk"],
)
def test_paged_batch_matches_sdpa(
    monkeypatch: pytest.MonkeyPatch, entries, num_decode, expected_batch
) -> None:
    """One table per request, including when verification packs several queries."""
    from vllm_metal import metal

    _, cache, wrapper = _make(quantize=True)
    tables = [[4, i] if past else [i] for i, (past, _) in enumerate(entries)]
    initial = mx.random.normal(cache.latent_caches[0].shape).astype(mx.float16)
    x = mx.random.normal((1, sum(q for _, q in entries), _HID)).astype(mx.float16)
    calls = []
    kernel = metal.metal_mla_paged_attention

    def record(**kwargs):
        calls.append((kwargs["block_tables"].shape[0], kwargs["q_nope"].shape[0]))
        return kernel(**kwargs)

    def run(enabled: bool) -> mx.array:
        cache.has_strided_pages = enabled
        cache.latent_caches[0] = mx.array(initial)
        pac.set_context(_mixed_step_ctx(tables, entries, num_decode))
        return wrapper(x)

    monkeypatch.setattr(metal, "metal_mla_paged_attention", record)
    ref = run(False)
    assert not calls
    got = run(True)
    assert calls == [expected_batch]
    np.testing.assert_allclose(np.array(got), np.array(ref), atol=2e-2, rtol=1e-2)
    np.testing.assert_array_equal(
        np.array(cache.latent_caches[0][4]), np.array(initial[4])
    )


def test_two_layers_share_one_kernel_conversion() -> None:
    inner, _, _ = _make()
    cache = MLAPagedLatentCache(2, _KVL + _ROPE, 3, _BLK, dtype=mx.float16)
    ctx = _mixed_step_ctx([[0], [1, 2]], [(4, 1), (17, 3)], 2)
    pac.set_context(ctx)
    x = mx.random.normal((1, 4, _HID)).astype(mx.float16)
    mx.eval(MLAPagedAttentionWrapper(inner, 0, cache)(x))
    assert ctx.mla_metadata is not None
    metadata = ctx.mla_metadata.kernel
    assert metadata is not None
    assert metadata.block_tables.tolist() == [[0, 0], [1, 2]]
    plan = metadata.plans[_H]
    mx.eval(MLAPagedAttentionWrapper(inner, 1, cache)(x))
    assert ctx.mla_metadata.kernel is metadata
    assert metadata.plans[_H] is plan


def test_quantized_mixed_batch_shared_padded_cache_matches_dense() -> None:
    from tests.stub_runner import initialize_hybrid_runtime, make_bailing_hybrid_plan
    from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

    inner, _, dense_wrapper = _make(quantize=True, num_blocks=12)
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=make_bailing_hybrid_plan(2, head_dim=128), dtype=mx.float16
    )
    initialize_hybrid_runtime(
        runtime, 12, block_size=_BLK, head_dim=_KVL + _ROPE, mla=True
    )
    assert not runtime.storage.tensors["layers.1.self_attn"].is_contiguous()
    assert runtime.kv_cache.has_strided_pages
    shared_wrapper = MLAPagedAttentionWrapper(inner, 0, runtime.kv_cache)

    step_specs = [
        ([[0, 1], [2]], [(0, 20), (0, 5)]),
        ([[0, 1], [3], [2], [4]], [(20, 1), (0, 16), (5, 1), (0, 1)]),
        ([[0, 1], [3, 5], [2], [4]], [(21, 1), (16, 1), (6, 1), (1, 1)]),
    ]
    try:
        for tables, entries in step_specs:
            x = mx.random.normal((1, sum(q for _, q in entries), _HID)).astype(
                mx.float16
            )
            pac.set_context(_mixed_step_ctx(tables, entries))
            ref = dense_wrapper(x)
            pac.set_context(_mixed_step_ctx(tables, entries))
            got = shared_wrapper(x)
            np.testing.assert_array_equal(np.array(got), np.array(ref))
    finally:
        runtime.release_kv_memory()
