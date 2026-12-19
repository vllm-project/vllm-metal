# SPDX-License-Identifier: Apache-2.0
"""M5 NAX unified packed prefill and Split-KV parity/routing tests."""

import mlx.core as mx
import numpy as np
import pytest

from tests.gqa_test_utils import _mixed_call, _mixed_inputs, _primitive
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
    ("query_tokens", "prefix", "geometry", "cache_block", "expect_split"),
    [
        pytest.param(16, 4096, (24, 4, 256, 16), 784, True, id="gqa6-split"),
        pytest.param(144, 4096, (24, 4, 256, 16), 784, True, id="gqa6-q144-split"),
        pytest.param(2048, 0, (16, 2, 256, 32), 1056, False, id="gqa8-cold-single"),
    ],
)
def test_nax_translated_pages_and_split_kv_match_single_pass(
    nax_prefill, query_tokens, prefix, geometry, cache_block, expect_split
):
    """Unified NAX preserves translated subpage attention in single-pass & Split-KV."""
    ops = nax_prefill
    ops._override_detected_gpu_core_count_for_test(40)
    try:
        inputs = _mixed_inputs(
            [1],
            prefill_kv=prefix + query_tokens,
            geometry=geometry,
            cache_block=cache_block,
        )
        inputs.update(
            query=mx.random.normal((query_tokens, geometry[0], geometry[2])).astype(
                mx.bfloat16
            ),
            block_tables=inputs["block_tables"][-1:],
            seq_lens=mx.array([prefix + query_tokens], mx.int32),
            cu_seqlens_q=mx.array([0, query_tokens], mx.int32),
            num_decode_requests=0,
            num_decode_tokens=0,
            max_decode_context_len=0,
        )
        head_size = inputs["query"].shape[2]
        kv_heads, page = inputs["num_kv_heads"], inputs["block_size"]
        assert inputs["key_cache"].shape[1] > page

        translated = _mixed_call(inputs)
        assert ops.last_paged_dispatch() == "nax_prefill"
        splits = ops.last_nax_split_kv()
        assert (splits > 1) == expect_split

        compact = inputs | {
            "key_cache": mx.contiguous(inputs["key_cache"]).reshape(
                -1, page, kv_heads, head_size
            ),
            "value_cache": mx.contiguous(inputs["value_cache"]).reshape(
                -1, page, kv_heads, head_size
            ),
        }
        direct = _mixed_call(compact)
        assert ops.last_paged_dispatch() == "nax_prefill"
        assert ops.last_nax_split_kv() == splits
        assert mx.array_equal(translated, direct)

        # Force single-pass (cores=0) and verify numerical parity against Split-KV.
        ops._override_detected_gpu_core_count_for_test(0)
        compact["query"] = mx.array(
            np.array(inputs["query"].astype(mx.float32)), mx.bfloat16
        )
        single_pass = _mixed_call(compact)
        assert ops.last_paged_dispatch() == "nax_prefill"
        assert ops.last_nax_split_kv() == 1
        assert mx.all(mx.isfinite(translated))
        assert mx.allclose(
            translated.astype(mx.float32),
            single_pass.astype(mx.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        ops._set_paged_dispatch_diagnostics(False)
        assert ops.last_nax_split_kv() == 0
        ops._set_paged_dispatch_diagnostics(True)
    finally:
        mx.synchronize()
        ops._override_detected_gpu_core_count_for_test(-1)


def test_all_nax_specializations_execute_single_and_split(nax_prefill):
    """Execute every compiled (dtype, head_size, block_size) in 1-pass and Split-KV."""
    ops = nax_prefill
    kv_len = 512
    q_len = 11  # non-multiple-of-16 tail
    seq_lens = mx.array([kv_len], mx.int32)
    cu = mx.array([0, q_len], mx.int32)
    try:
        for dtype in (mx.float16, mx.bfloat16):
            for hs in (64, 96, 128, 256, 512):
                for bs in (8, 16, 32):
                    num_blocks = (kv_len + bs - 1) // bs
                    bt = mx.arange(num_blocks, dtype=mx.int32)[None, :]
                    hq, hkv = 10, 2  # prime GQA=5
                    q = (mx.random.normal((q_len, hq, hs)) * 0.25).astype(dtype)
                    k = (mx.random.normal((num_blocks, bs, hkv, hs)) * 0.25).astype(
                        dtype
                    )
                    v = (mx.random.normal((num_blocks, bs, hkv, hs)) * 0.25).astype(
                        dtype
                    )
                    sinks = (mx.random.normal((hq,)) * 0.2).astype(mx.float32)

                    ops._override_detected_gpu_core_count_for_test(40)
                    out_split = ops.paged_attention_primitive(
                        q,
                        k,
                        v,
                        hkv,
                        hs**-0.5,
                        0.0,
                        bt,
                        seq_lens,
                        cu,
                        bs,
                        kv_len,
                        -1,
                        sinks=sinks,
                    )
                    mx.eval(out_split)
                    assert ops.last_paged_dispatch() == "nax_prefill"
                    assert ops.last_nax_split_kv() > 1

                    ops._override_detected_gpu_core_count_for_test(0)
                    q_ref = mx.array(np.array(q.astype(mx.float32)), dtype)
                    out_single = ops.paged_attention_primitive(
                        q_ref,
                        k,
                        v,
                        hkv,
                        hs**-0.5,
                        0.0,
                        bt,
                        seq_lens,
                        cu,
                        bs,
                        kv_len,
                        -1,
                        sinks=sinks,
                    )
                    mx.eval(out_single)
                    assert ops.last_paged_dispatch() == "nax_prefill"
                    assert ops.last_nax_split_kv() == 1
                    assert mx.all(mx.isfinite(out_split))
                    assert mx.allclose(
                        out_split.astype(mx.float32),
                        out_single.astype(mx.float32),
                        rtol=1e-2,
                        atol=1e-2,
                    )
    finally:
        mx.synchronize()
        ops._override_detected_gpu_core_count_for_test(-1)


@pytest.mark.parametrize(
    ("decode_kv", "prefill_q", "prefill_kv", "head_size", "cores", "expect_split"),
    [
        (4096, 16, 1024, 256, 40, True),
        (128, 16, 1024, 256, 40, True),
        (4096, 256, 256, 256, 0, False),
        (4096, 16, 1024, 512, 40, True),
    ],
    ids=[
        "mixed-split-kv",
        "mixed-short-decode-split-kv",
        "mixed-single-pass",
        "mixed-d512-split-kv",
    ],
)
def test_mixed_nax_preserves_row_ownership_for_single_and_split_kv(
    nax_prefill, decode_kv, prefill_q, prefill_kv, head_size, cores, expect_split
):
    """Mixed decode+NAX prefill preserves row ownership across 1-pass & Split-KV."""
    ops = nax_prefill
    ops._override_detected_gpu_core_count_for_test(cores)
    try:
        inputs = _mixed_inputs(
            [decode_kv],
            prefill_kv=prefill_kv,
            geometry=(8, 2, head_size, 16),
            dtype=mx.float16,
        )
        inputs.update(
            query=mx.random.normal((1 + prefill_q, 8, head_size)).astype(mx.float16),
            cu_seqlens_q=mx.array([0, 1, 1 + prefill_q], mx.int32),
            num_decode_tokens=1,
        )
        actual = _mixed_call(inputs)
        assert ops.last_paged_dispatch() == "mixed_nax_prefill_decode"
        assert (ops.last_nax_split_kv() > 1) == expect_split

        decode = _primitive(
            inputs["query"][:1],
            inputs["key_cache"],
            inputs["value_cache"],
            inputs["block_tables"][:1],
            inputs["seq_lens"][:1],
            inputs["block_size"],
            decode_kv,
            [decode_kv],
            gqa_disabled=True,
        )
        mx.eval(decode)
        whole = _mixed_call(
            inputs, num_decode_requests=0, num_decode_tokens=0, max_decode_context_len=0
        )
        assert ops.last_paged_dispatch() == "nax_prefill"
        assert mx.array_equal(actual[:1], decode).item()
        assert mx.allclose(
            actual[1:].astype(mx.float32),
            whole[1:].astype(mx.float32),
            rtol=1e-2,
            atol=1e-2,
        )
    finally:
        mx.synchronize()
        ops._override_detected_gpu_core_count_for_test(-1)
