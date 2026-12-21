# SPDX-License-Identifier: Apache-2.0
"""Packed NAX prefill on M5."""

import mlx.core as mx
import pytest

from tests.gqa_test_utils import (
    _assert_close,
    _mixed_call,
    _mixed_inputs,
    _run_primitive,
)
from vllm_metal.metal import get_ops


@pytest.mark.parametrize("kv_heads", [0, 3])
def test_paged_attention_rejects_invalid_head_groups(kv_heads):
    inputs = _mixed_inputs([16])
    inputs["num_kv_heads"] = kv_heads
    with pytest.raises(ValueError, match="positive multiple of KV heads"):
        get_ops().paged_attention_primitive(**inputs)


def test_paged_attention_rejects_non_vector_boundaries():
    inputs = _mixed_inputs([16])
    inputs["cu_seqlens_q"] = inputs["cu_seqlens_q"][None, :]
    with pytest.raises(ValueError, match="vector of query sequence boundaries"):
        get_ops().paged_attention_primitive(**inputs)


@pytest.mark.parametrize(
    ("query_tokens", "prefix", "geometry", "cache_block"),
    [
        (16, 4096, (24, 4, 256, 16), 784),
        (144, 4096, (24, 4, 256, 16), 784),
        (2048, 0, (16, 2, 256, 32), 1056),
    ],
)
def test_nax_translated_pages_match_compact_cache(
    nax_prefill, query_tokens, prefix, geometry, cache_block
):
    """Translated strided subpages must address the same keys as compact pages."""
    heads, kv_heads, head_size, page = geometry
    inputs = _mixed_inputs(
        [1],
        prefill_kv=prefix + query_tokens,
        geometry=geometry,
        cache_block=cache_block,
    )
    inputs.update(
        query=mx.random.normal((query_tokens, heads, head_size)).astype(mx.bfloat16),
        block_tables=inputs["block_tables"][-1:],
        seq_lens=inputs["seq_lens"][-1:],
        cu_seqlens_q=mx.array([0, query_tokens], mx.int32),
        num_decode_requests=0,
        num_decode_tokens=0,
        max_decode_context_len=0,
    )
    translated = _mixed_call(inputs)
    assert nax_prefill.last_paged_dispatch() == "nax_prefill"
    for key in ("key_cache", "value_cache"):
        inputs[key] = mx.contiguous(inputs[key]).reshape(-1, page, kv_heads, head_size)
    direct = _mixed_call(inputs)
    assert nax_prefill.last_paged_dispatch() == "nax_prefill"
    assert mx.array_equal(translated, direct).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("head_size", [256, 512])
def test_nax_paired_key_halves_match_fp32(nax_prefill, dtype, head_size):
    """Guarded last-tile key halves (1, 16, 17, 32 keys) match FP32 for 2/4-way teams."""
    out, ref = _run_primitive(
        [97, 112, 113, 128],
        dtype,
        interleaved=True,
        seed=17,
        query_lens=[13, 5, 7, 4],
        num_query_heads=10,
        num_kv_heads=2,
        head_size=head_size,
        block_size=8,
        sliding_window=64,
        softcap=30.0,
        sink_value=0.25,
    )
    assert nax_prefill.last_paged_dispatch() == "nax_prefill"
    _assert_close(out, ref, dtype)


def test_nax_distance_bias_preserves_constant_values(nax_prefill):
    """With no sink, attention over constant V must preserve that constant."""
    inputs = _mixed_inputs(
        [1], prefill_kv=256, geometry=(6, 2, 128, 16), dtype=mx.float16
    )
    # Each full 32-key tile has one maximum and 31 weights just below one.
    bias = mx.where(mx.arange(256) % 32 == 0, 0.0, -0.0001).astype(mx.float16)
    out = _mixed_call(
        inputs,
        query=mx.zeros_like(inputs["query"]),
        value_cache=mx.ones_like(inputs["value_cache"]),
        relative_bias=mx.broadcast_to(bias, (3, 6, 256)),
    )
    assert nax_prefill.last_paged_dispatch() == "mixed_nax_prefill_decode"
    assert mx.array_equal(out[1:], mx.ones_like(out[1:])).item()


@pytest.mark.parametrize(
    ("head_size", "cores", "expected"),
    [
        (64, 20, "mixed_prefill_decode"),
        (96, 20, "mixed_prefill_decode"),
        (96, 8, "mixed_nax_prefill_decode"),
        (96, 0, "mixed_prefill_decode"),
    ],
)
def test_softcap_with_score_terms(nax_prefill, head_size, cores, expected):
    """The same prefill suffix can fill a smaller GPU but underfill a larger one."""
    nax_prefill._override_detected_gpu_core_count_for_test(cores)
    try:
        out, ref = _run_primitive(
            [64, 257],
            mx.bfloat16,
            interleaved=True,
            seed=19,
            query_lens=[1, 128],
            num_decode_requests=1,
            num_decode_tokens=1,
            max_decode_context_len=64,
            num_query_heads=16,
            num_kv_heads=4,
            head_size=head_size,
            query_sinks=True,
            bias_extent=33,
            softcap=3.0,
        )
        assert nax_prefill.last_paged_dispatch() == expected
        _assert_close(out, ref, mx.bfloat16)
    finally:
        nax_prefill._override_detected_gpu_core_count_for_test(-1)


@pytest.mark.parametrize(
    ("head_size", "query_sinks", "extent", "decode"),
    [
        (128, True, 0, 0),
        (128, False, 33, 0),
        (128, True, 33, 1),
        (128, True, 7, 1),
        (256, True, 33, 0),
        (512, True, 33, 1),
    ],
)
def test_nax_score_terms(nax_prefill, head_size, query_sinks, extent, decode):
    """Bias uses logical distance, while sinks and bias rows use packed indices."""
    out, ref = _run_primitive(
        [129, 95, 130],
        mx.bfloat16,
        interleaved=True,
        seed=17,
        query_lens=[1, 33, 7],
        num_decode_requests=decode,
        num_decode_tokens=decode,
        max_decode_context_len=129 if decode else 0,
        num_query_heads=6,
        num_kv_heads=2,
        head_size=head_size,
        query_sinks=query_sinks,
        bias_extent=extent,
    )
    expected = "mixed_nax_prefill_decode" if decode else "nax_prefill"
    assert nax_prefill.last_paged_dispatch() == expected
    _assert_close(out, ref, mx.bfloat16)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("head_size", [64, 96, 128, 256, 512])
@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_nax_odd_gqa_matches_tiled_prefill(nax_prefill, dtype, head_size, block_size):
    """GQA=5 crosses both the 16-pair SIMD boundary and the 64-pair tile."""
    inputs = _mixed_inputs(
        [128], prefill_kv=512, geometry=(10, 2, head_size, block_size), dtype=dtype
    )
    inputs.update(
        query=(mx.random.normal((18, 10, head_size)) * 0.25).astype(dtype),
        cu_seqlens_q=mx.array([0, 1, 18], mx.int32),
        sinks=mx.random.normal((10,)) * 0.2,
    )
    mixed = _mixed_call(inputs)
    assert nax_prefill.last_paged_dispatch() == "mixed_nax_prefill_decode"
    whole = _mixed_call(
        inputs, num_decode_requests=0, num_decode_tokens=0, max_decode_context_len=0
    )
    assert nax_prefill.last_paged_dispatch() == "nax_prefill"
    assert mx.array_equal(mixed[1:], whole[1:]).item()

    nax_prefill.set_nax_enabled(False)
    try:
        tiled = _mixed_call(
            inputs, num_decode_requests=0, num_decode_tokens=0, max_decode_context_len=0
        )
        assert nax_prefill.last_paged_dispatch() == "tiled_prefill"
        _assert_close(whole, tiled, dtype)
    finally:
        nax_prefill.set_nax_enabled(True)
