# SPDX-License-Identifier: Apache-2.0
"""Paged loop visits must reproduce independent native request histories."""

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config
from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.attention.runtime.inkling2 import Inkling2Plan, Inkling2Runtime
from vllm_metal.v1.model_adapter import DefaultModelAdapter


def _should_keep_fp32(path: str) -> bool:
    return any(
        s in path
        for s in (
            ".query",
            "message_queries",
            "gate_weight",
            "e_score_correction_bias",
            "weight_scale_2",
        )
    )


@pytest.fixture
def models():
    mx.random.seed(42)
    config = TextConfig(
        model_type="inkling2_loop_text",
        hidden_size=128,
        num_hidden_layers=4,
        vocab_size=64,
        unpadded_vocab_size=60,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=8,
        local_layer_ids=[0, 1, 3],
        d_rel=4,
        rel_extent=8,
        log_scaling_n_floor=16,
        n_layers_per_attn_res_block=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
        loop_config={"core_start": 1, "core_end": 3, "num_passes": 3, "gate_rank": 8},
    )
    reference = LanguageModel(config)
    reference.load_weights(
        [
            (
                name,
                (mx.random.normal(value.shape) * 0.1).astype(
                    mx.float32 if _should_keep_fp32(name) else mx.bfloat16
                ),
            )
            for name, value in tree_flatten(reference.parameters())
        ]
    )
    reference.eval()
    paged = LanguageModel(config)
    paged.load_weights(tree_flatten(reference.parameters()))
    paged.eval()
    mx.eval(reference.parameters(), paged.parameters())
    plan = Inkling2Plan.from_config(config)
    runtime = Inkling2Runtime(plan, mx.bfloat16)
    specs = plan.cache_specs(8, torch.bfloat16)
    grouping = _grouping_config(8, 2048)
    groups = get_kv_cache_groups(grouping, specs)
    storage = get_kv_cache_config_from_groups(
        grouping,
        groups,
        2048 * max(s.page_size_bytes for s in specs.values()) * len(specs),
    )
    storage.kv_cache_layout = "LBNHC"
    runtime.initialize_from_config(storage)
    runtime.patch_model(paged)
    yield reference, paged, runtime
    clear_context()


def _tables_for_request(sizes, base: int, total_len: int):
    return [
        list(
            range(
                base + group * 128,
                base + group * 128 + (total_len + size - 1) // size,
            )
        )
        for group, size in enumerate(sizes)
    ]


def run_paged(model, runtime, requests, *, decode_count: int = 0):
    """Requests are (tokens, absolute offset, physical block base)."""
    decode = []
    prefill = []
    tokens = []
    sizes = runtime.kv_group_block_sizes()
    for idx, (ids, offset, base) in enumerate(requests):
        tables = _tables_for_request(sizes, base, offset + len(ids))
        if idx < decode_count:
            assert len(ids) == 1
            decode.append((tables, offset))
        else:
            prefill.append((tables, len(ids), offset))
        tokens.extend(ids)
    prepare_grouped(decode, prefill, sizes)
    try:
        logits = model(mx.array([tokens])).logits
        outputs = [logits]
        runtime.extend_forward_eval_outputs(outputs)
        mx.eval(outputs)
        return np.array(logits.astype(mx.float32))
    finally:
        clear_context()


def _assert_logits_close(actual: np.ndarray, expected: mx.array) -> None:
    np.testing.assert_allclose(
        actual, np.array(expected.astype(mx.float32)), atol=2e-2, rtol=2e-2
    )


def test_looped_packed_prefill_and_decode_preserve_request_histories(models):
    reference, paged, runtime = models
    caches = [reference.make_cache(), reference.make_cache()]
    prefixes = [[1, 2, 3, 4, 5, 6], [8, 9, 10]]
    expected = [
        reference(mx.array([ids]), cache=cache).logits
        for ids, cache in zip(prefixes, caches, strict=True)
    ]
    actual = run_paged(paged, runtime, [(prefixes[0], 0, 1), (prefixes[1], 0, 40)])
    _assert_logits_close(actual, mx.concatenate(expected, axis=1))

    offsets = [6, 3]
    for step in range(8):
        inputs = [[12 + step], [30 + step]]
        expected = [
            reference(mx.array([ids]), cache=cache).logits
            for ids, cache in zip(inputs, caches, strict=True)
        ]
        actual = run_paged(
            paged,
            runtime,
            [(inputs[0], offsets[0], 1), (inputs[1], offsets[1], 40)],
            decode_count=2,
        )
        _assert_logits_close(actual, mx.concatenate(expected, axis=1))
        offsets = [offset + 1 for offset in offsets]


def test_leading_one_token_requests_batch_ahead_of_prefill(models):
    """Batched one-token rows keep each history, including ones shorter than
    the convolution, when a multi-token request follows in the same forward."""
    reference, paged, runtime = models
    caches = [reference.make_cache() for _ in range(3)]
    prompts = [[5], [1, 2, 3, 4, 5, 6]]
    expected = [
        reference(mx.array([ids]), cache=cache).logits
        for ids, cache in zip(prompts, caches[:2], strict=True)
    ]
    actual = run_paged(paged, runtime, [(prompts[0], 0, 1), (prompts[1], 0, 40)])
    _assert_logits_close(actual, mx.concatenate(expected, axis=1))

    inputs = [[12], [30], [8, 9, 10, 11]]
    expected = [
        reference(mx.array([ids]), cache=cache).logits
        for ids, cache in zip(inputs, caches, strict=True)
    ]
    actual = run_paged(
        paged,
        runtime,
        [(inputs[0], 1, 1), (inputs[1], 6, 40), (inputs[2], 0, 80)],
        decode_count=2,
    )
    _assert_logits_close(actual, mx.concatenate(expected, axis=1))


def test_chunked_prefill_restarts_convolutions_from_cached_prefix(models):
    reference, paged, runtime = models
    ids = list(range(1, 22))
    expected = reference(mx.array([ids]), cache=reference.make_cache()).logits
    chunks = []
    for start, end in ((0, 4), (4, 7), (7, 13), (13, 21)):
        chunks.append(run_paged(paged, runtime, [(ids[start:end], start, 1)]))
    _assert_logits_close(np.concatenate(chunks, axis=1), expected)
    # A new request can resume an earlier cached boundary without depending
    # on the previous request's final convolution state.
    suffix = [45, 46, 47]
    expected = reference(
        mx.array([ids[:4] + suffix]), cache=reference.make_cache()
    ).logits[:, 4:]
    actual = run_paged(paged, runtime, [(suffix, 4, 1)])
    _assert_logits_close(actual, expected)


def test_selective_logits_keep_native_head_and_vocabulary(models):
    reference, _, _ = models
    adapter = DefaultModelAdapter()
    ids = mx.array([[1, 2, 3]])
    expected = reference(ids, cache=reference.make_cache()).logits[:, -1:]
    actual = adapter.target_forward(reference, ids, logits_indices=mx.array([2])).logits
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), atol=1e-7, rtol=1e-6
    )


def test_copied_prefix_preserves_every_visit_and_convolution_stream(models):
    reference, paged, runtime = models
    prefix = [1, 2, 3, 4, 5]
    run_paged(paged, runtime, [(prefix, 0, 1)])
    copies = [
        (1 + group * 128 + block, 40 + group * 128 + block)
        for group, size in enumerate(runtime.kv_group_block_sizes())
        for block in range((len(prefix) + size - 1) // size)
    ]
    runtime.copy_blocks(copies)
    mx.eval(runtime.storage.buffers)
    suffixes = [[12, 13], [30, 31]]
    actual = run_paged(paged, runtime, [(suffixes[0], 5, 1), (suffixes[1], 5, 40)])
    expected = [
        reference(mx.array([prefix + suffix]), cache=reference.make_cache()).logits[
            :, 5:
        ]
        for suffix in suffixes
    ]
    _assert_logits_close(actual, mx.concatenate(expected, axis=1))


def test_cache_specs_reject_unsupported_block_size_or_dtype():
    plan = Inkling2Plan((0,), (-1,), (4,), (2,), (128,), 128, 4)
    with pytest.raises(ValueError, match="native kernel block size"):
        plan.cache_specs(64, torch.bfloat16)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        plan.cache_specs(16, torch.float32)
    with pytest.raises(ValueError, match="Unsupported Inkling GQA geometry"):
        Inkling2Plan((0,), (-1,), (4,), (2,), (64,), 128, 4).cache_specs(
            16, torch.bfloat16
        )
    with pytest.raises(ValueError, match="Unsupported Inkling GQA geometry"):
        Inkling2Plan((0,), (-1,), (4,), (2,), (256,), 128, 4).cache_specs(
            8, torch.bfloat16
        )


def test_ragged_mixed_step_above_four_requests_matches_reference(models):
    """One paged_short_conv launch serves >4 decode rows plus distinct prefill lengths."""
    reference, paged, runtime = models
    caches = [reference.make_cache() for _ in range(7)]
    prefixes = [[1, 2], [3, 4, 5], [6], [7, 8, 9, 10], [11, 12]]
    for idx, (ids, cache) in enumerate(zip(prefixes, caches[:5], strict=True)):
        expected = reference(mx.array([ids]), cache=cache).logits
        actual = run_paged(paged, runtime, [(ids, 0, 1 + idx * 16)])
        _assert_logits_close(actual, expected)

    step_inputs = [
        ([20], 2, 1),
        ([21], 3, 17),
        ([22], 1, 33),
        ([23], 4, 49),
        ([24], 2, 65),
        ([25, 26, 27, 28, 29], 0, 81),
        ([30, 31, 32, 33, 34, 35, 36, 37, 38], 0, 97),
    ]
    expected_step = [
        reference(mx.array([ids]), cache=cache).logits
        for (ids, _, _), cache in zip(step_inputs, caches, strict=True)
    ]
    actual_step = run_paged(paged, runtime, step_inputs, decode_count=5)
    _assert_logits_close(actual_step, mx.concatenate(expected_step, axis=1))


def test_paged_short_conv_preserves_padded_pages_and_mixed_dtypes():
    """Verify bit-exact static/dynamic math, padded page strides, and untouched padding."""
    import math

    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.inkling2.language import (
        DynamicShortConvolution,
        ShortConvolution,
    )

    from vllm_metal.metal import get_ops

    ops = get_ops()
    mx.random.seed(7)
    channels, kernel_size = 128, 4
    backing = mx.full((4 * 6 * (channels + 16),), -7.0, dtype=mx.bfloat16)
    cache = ops.as_strided(
        backing,
        (4, 4, 1, channels),
        (6 * (channels + 16), channels + 16, channels, 1),
        0,
    )

    static = ShortConvolution(channels, kernel_size, 0)
    static.conv.weight = (mx.random.normal(static.conv.weight.shape) * 0.2).astype(
        mx.bfloat16
    )
    static.eval()
    x0 = mx.random.normal((1, 5, channels)).astype(mx.bfloat16)
    res0 = mx.random.normal((1, 5, channels)).astype(mx.float32)
    ref_cache = ArraysCache(1)
    ref0 = static(x0, cache=ref_cache, residual=res0, output_dtype=mx.float32)
    out0, cache = ops.paged_short_conv(
        x0[0],
        cache,
        static.conv.weight,
        mx.array([0, 5], dtype=mx.int32),
        mx.array([[-1, -1, -1]], dtype=mx.int32),
        mx.array([0, 1, 2, 3, 8], dtype=mx.int32),
        math.sqrt(kernel_size + 1),
        residual=res0[0],
        output_f32=True,
    )
    mx.eval(ref0, out0, cache)
    np.testing.assert_array_equal(np.array(out0), np.array(ref0[0]))

    x1 = mx.random.normal((1, 2, channels)).astype(mx.bfloat16)
    ref1 = static(x1, cache=ref_cache)
    out1, cache = ops.paged_short_conv(
        x1[0],
        cache,
        static.conv.weight,
        mx.array([0, 2], dtype=mx.int32),
        mx.array([[2, 3, 8]], dtype=mx.int32),
        mx.array([9, 10], dtype=mx.int32),
        math.sqrt(kernel_size + 1),
    )
    mx.eval(ref1, out1, cache)
    np.testing.assert_array_equal(
        np.array(out1.astype(mx.float32)), np.array(ref1[0].astype(mx.float32))
    )
    # Padded columns past `channels` and unused rows 4..5 in block 0 stay untouched.
    reshaped = backing.reshape(4, 6, channels + 16)
    assert float(mx.min(reshaped[:, :, channels:]).item()) == -7.0
    assert float(mx.max(reshaped[:, 4:, :]).item()) == -7.0

    cfg = TextConfig(
        model_type="inkling2_text",
        hidden_size=channels,
        sconv_kernel_size=kernel_size,
    )
    dyn = DynamicShortConvolution(cfg, channels, 4, 0)
    dyn.static_weight = (mx.random.normal(dyn.static_weight.shape) * 0.2).astype(
        mx.bfloat16
    )
    dyn.weight_proj.weight = (
        mx.random.normal(dyn.weight_proj.weight.shape) * 0.2
    ).astype(mx.bfloat16)
    dyn.eval()
    dyn_in = mx.random.normal((1, 3, channels)).astype(mx.bfloat16)
    dyn_cache = ArraysCache(1)
    dyn_cache[0] = mx.stack([cache[0, 2, 0], cache[0, 3, 0], cache[2, 0, 0]])[
        None
    ].astype(mx.float32)
    ref_dyn = dyn(x0[:, :3], dyn_in, cache=dyn_cache)
    out_dyn, _ = ops.paged_short_conv(
        x0[0, :3],
        cache,
        dyn.static_weight,
        mx.array([0, 3], dtype=mx.int32),
        mx.array([[2, 3, 8]], dtype=mx.int32),
        mx.array([-1, -1, -1], dtype=mx.int32),
        math.sqrt(2 * kernel_size + 1),
        dynamic_weight=dyn.weight_proj(dyn_in)[0],
        num_heads=4,
    )
    mx.eval(ref_dyn, out_dyn)
    np.testing.assert_array_equal(
        np.array(out_dyn.astype(mx.float32)), np.array(ref_dyn[0].astype(mx.float32))
    )


def test_paged_short_conv_rejects_invalid_inputs():
    from vllm_metal.metal import get_ops

    ops = get_ops()
    x = mx.zeros((2, 16), dtype=mx.bfloat16)
    cache = mx.zeros((2, 4, 1, 16), dtype=mx.bfloat16)
    weight = mx.zeros((16, 4), dtype=mx.bfloat16)
    cu = mx.array([0, 2], dtype=mx.int32)
    hist = mx.zeros((1, 3), dtype=mx.int32)
    slots = mx.array([0, 1], dtype=mx.int32)

    with pytest.raises(ValueError, match="history_slots"):
        ops.paged_short_conv(
            x, cache, weight, cu, mx.zeros((1, 2), dtype=mx.int32), slots, 2.0
        )
    with pytest.raises(ValueError, match="divisor"):
        ops.paged_short_conv(x, cache, weight, cu, hist, slots, 0.0)
    with pytest.raises(ValueError, match="num_heads"):
        ops.paged_short_conv(x, cache, weight, cu, hist, slots, 2.0, num_heads=2)
