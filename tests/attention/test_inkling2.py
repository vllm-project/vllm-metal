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

from tests.stub_runner import _grouping_config, make_stub_runner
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
        hidden_size=192,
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
    runner = make_stub_runner(inkling2_plan=plan, kv_cache_dtype=mx.bfloat16)
    runner.cache_config.block_size = 8
    specs = runner.get_kv_cache_layer_configs()
    grouping = _grouping_config(8, 2048)
    groups = get_kv_cache_groups(grouping, specs)
    storage = get_kv_cache_config_from_groups(
        grouping,
        groups,
        num_blocks=2048,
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


def run_paged(
    model,
    runtime,
    requests,
    *,
    decode_count: int = 0,
    merge_verify_windows: bool = False,
):
    """Requests are (tokens, absolute offset, physical block base)."""
    decode = []
    prefill = []
    tokens = []
    sizes = runtime.kv_group_block_sizes()
    for idx, (ids, offset, base) in enumerate(requests):
        tables = _tables_for_request(sizes, base, offset + len(ids))
        if idx < decode_count:
            decode.append(
                (tables, offset) if len(ids) == 1 else (tables, offset, len(ids))
            )
        else:
            prefill.append((tables, len(ids), offset))
        tokens.extend(ids)
    prepare_grouped(decode, prefill, sizes, merge_verify_windows=merge_verify_windows)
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


@pytest.mark.parametrize(
    "mode, bits, group, scale_name",
    [
        ("nvfp4", 4, 16, "weight_scale_2"),
        ("nvfp4", 4, 16, "weight_global_scale"),
        ("mxfp8", 8, 32, None),
    ],
)
def test_repeated_expert_routes_preserve_router_order(
    models, mode, bits, group, scale_name
):
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    from vllm_metal.switch_layers import install_grouped_experts

    model, _, _ = models
    mlp = model.model.layers[0].mlp.switch_mlp
    for name in ("up_proj", "gate_proj", "down_proj"):
        layer = mlp[name].to_quantized(group_size=group, bits=bits, mode=mode)
        if scale_name:
            shape = () if scale_name == "weight_global_scale" else (layer.num_experts,)
            scale = mx.random.uniform(0.1, 2.0, shape)
            layer = ScaledQuantizedSwitchLinear(layer, scale, scale_name)
        mlp[name] = layer
    mlp.eval()
    x = mx.random.normal((1, 7, 192)).astype(mx.bfloat16)
    # Expert 2 spans two tiles, with its slot switching between tokens.
    routes = mx.array([[[2, 0], [1, 2], [2, 3], [0, 2], [2, 1], [1, 2], [2, 3]]])
    expected = mlp(x.reshape(7, 1, 192), routes.reshape(7, 1, 2))
    install_grouped_experts(model)
    actual = model.model.layers[0].mlp.switch_mlp(x, routes)
    assert mx.array_equal(actual, expected.reshape(1, 7, 2, 192))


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
        plan.cache_layer_configs(64, torch.bfloat16)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        plan.cache_layer_configs(16, torch.float32)
    with pytest.raises(ValueError, match="Unsupported Inkling GQA geometry"):
        Inkling2Plan((0,), (-1,), (4,), (2,), (64,), 128, 4).cache_layer_configs(
            16, torch.bfloat16
        )
    with pytest.raises(ValueError, match="Unsupported Inkling GQA geometry"):
        Inkling2Plan((0,), (-1,), (4,), (2,), (256,), 128, 4).cache_layer_configs(
            8, torch.bfloat16
        )


@pytest.mark.parametrize("verify", [False, True])
def test_only_supported_experts_group_packed_decode_rows(models, monkeypatch, verify):
    from vllm_metal import switch_layers

    model, _, runtime = models
    # Just the first layer can group. The other layers must keep single rows.
    mlp = model.model.layers[0].mlp.switch_mlp
    for name in ("up_proj", "gate_proj", "down_proj"):
        mlp[name] = mlp[name].to_quantized(group_size=32, bits=8, mode="mxfp8")
    model.eval()
    if verify:
        rows = [([3, 4], 2, 1)]
        histories = [[1, 2, 3, 4]]
    else:
        rows = [([3], 2, 1), ([4], 2, 40)]
        histories = [[1, 2, 3], [5, 6, 4]]
    expected = mx.concatenate(
        [
            model(mx.array([ids]), cache=model.make_cache()).logits[:, 2:]
            for ids in histories
        ],
        axis=1,
    )
    switch_layers.install_grouped_experts(model)
    runtime.patch_model(model)

    grouped = switch_layers.grouped_experts
    calls = []

    def record(layer, x, indices, weights):
        calls.append((layer is mlp, x.shape[:2]))
        return grouped(layer, x, indices, weights)

    monkeypatch.setattr(switch_layers, "grouped_experts", record)
    run_paged(
        model,
        runtime,
        [(ids[:2], 0, row[2]) for ids, row in zip(histories, rows, strict=True)],
    )
    calls.clear()
    actual = run_paged(
        model, runtime, rows, decode_count=len(rows), merge_verify_windows=verify
    )
    _assert_logits_close(actual, expected)
    assert calls == [(True, (2, 1))]


@pytest.mark.parametrize("merge_verify_windows", [False, True])
def test_multi_token_speculative_verify_and_partial_acceptance(
    models, merge_verify_windows
):
    """Merged and expanded verify windows convolve per request and overwrite rejected slots."""
    reference, paged, runtime = models
    prefixes = [[1, 2, 3, 4, 5], [8, 9]]
    run_paged(paged, runtime, [(prefixes[0], 0, 1), (prefixes[1], 0, 40)])

    verify_step_1 = [[10, 11, 12, 13], [20, 21, 22]]
    actual_1 = run_paged(
        paged,
        runtime,
        [(verify_step_1[0], 5, 1), (verify_step_1[1], 2, 40)],
        decode_count=2,
        merge_verify_windows=merge_verify_windows,
    )
    expected_1 = [
        reference(mx.array([prefix + window]), cache=reference.make_cache()).logits[
            :, len(prefix) :
        ]
        for prefix, window in zip(prefixes, verify_step_1, strict=True)
    ]
    _assert_logits_close(actual_1, mx.concatenate(expected_1, axis=1))

    # Request 0 rejects every draft (keeps anchor 10, bonus 31 at offset 6);
    # Request 1 accepts 1 draft (20, 21, bonus 41 at offset 4), plus a fresh prefill.
    accepted_prefixes = [prefixes[0] + [10], prefixes[1] + [20, 21]]
    verify_step_2 = [[31, 32, 33, 34], [41, 42]]
    fresh_prefill = [3, 4, 5, 6]
    actual_2 = run_paged(
        paged,
        runtime,
        [
            (verify_step_2[0], len(accepted_prefixes[0]), 1),
            (verify_step_2[1], len(accepted_prefixes[1]), 40),
            (fresh_prefill, 0, 80),
        ],
        decode_count=2,
        merge_verify_windows=merge_verify_windows,
    )
    expected_2 = [
        reference(
            mx.array([accepted_prefixes[0] + verify_step_2[0]]),
            cache=reference.make_cache(),
        ).logits[:, len(accepted_prefixes[0]) :],
        reference(
            mx.array([accepted_prefixes[1] + verify_step_2[1]]),
            cache=reference.make_cache(),
        ).logits[:, len(accepted_prefixes[1]) :],
        reference(mx.array([fresh_prefill]), cache=reference.make_cache()).logits,
    ]
    _assert_logits_close(actual_2, mx.concatenate(expected_2, axis=1))


def test_inkling_short_conv_matches_native_bit_for_bit():
    """Static and dynamic convolutions over cached history match mlx-vlm exactly,
    including rounding to the input dtype before adding an FP32 residual."""
    import math

    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.inkling2.language import (
        DynamicShortConvolution,
        ShortConvolution,
    )

    from vllm_metal.metal import get_ops

    mx.random.seed(7)
    channels, kernel_size = 384, 4  # Span a full channel tile and a partial one.
    history = mx.random.normal((1, kernel_size - 1, channels)).astype(mx.bfloat16)
    x = mx.random.normal((1, 2, channels)).astype(mx.bfloat16)
    cache = mx.zeros((2, 4, 1, channels), dtype=mx.bfloat16)
    cache[0, : kernel_size - 1, 0] = history[0]
    paged = {
        "cu_seqlens": mx.array([0, 2], dtype=mx.int32),
        "history_slots": mx.array([[0, 1, 2]], dtype=mx.int32),
        "slot_mapping": mx.array([-1, -1], dtype=mx.int32),
    }

    def native_cache():
        c = ArraysCache(1)
        c[0] = history.astype(mx.float32)
        return c

    static = ShortConvolution(channels, kernel_size, 0)
    static.conv.weight = (mx.random.normal(static.conv.weight.shape) * 0.2).astype(
        mx.bfloat16
    )
    residual = mx.random.normal(x.shape)
    expected = static(
        x, cache=native_cache(), residual=residual, output_dtype=mx.float32
    )
    actual, _ = get_ops().inkling_short_conv(
        x[0],
        cache,
        static.conv.weight,
        divisor=math.sqrt(kernel_size + 1),
        residual=residual[0],
        output_f32=True,
        **paged,
    )
    np.testing.assert_array_equal(np.array(actual), np.array(expected[0]))

    cfg = TextConfig(
        model_type="inkling2_text", hidden_size=channels, sconv_kernel_size=kernel_size
    )
    dynamic = DynamicShortConvolution(cfg, channels, 4, 0)
    dynamic.static_weight = (
        mx.random.normal(dynamic.static_weight.shape) * 0.2
    ).astype(mx.bfloat16)
    dynamic.weight_proj.weight = (
        mx.random.normal(dynamic.weight_proj.weight.shape) * 0.2
    ).astype(mx.bfloat16)
    dynamic_input = mx.random.normal(x.shape).astype(mx.bfloat16)
    expected = dynamic(x, dynamic_input, cache=native_cache())
    actual, _ = get_ops().inkling_short_conv(
        x[0],
        cache,
        dynamic.static_weight,
        divisor=math.sqrt(2 * kernel_size + 1),
        dynamic_weight=dynamic.weight_proj(dynamic_input)[0],
        num_heads=4,
        **paged,
    )
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected[0].astype(mx.float32))
    )
