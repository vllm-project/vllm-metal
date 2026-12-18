# SPDX-License-Identifier: Apache-2.0
"""GQA production selection and fallback, verified after native evaluation.

Kernel correctness is covered independently in test_gqa_paged_decode.py.
Tests inject core counts only when hardware detection is unavailable.
"""

from __future__ import annotations

import contextlib

import mlx.core as mx
import pytest

from tests.gqa_test_utils import (
    GQA_PARTITION_SIZE,
    _assert_close,
    _assert_fallback,
    _dispatch_family,
    _fallback_reason,
    _mixed_call,
    _mixed_inputs,
    _primitive,
    _run_primitive,
)
from tests.test_gqa_paged_decode import (
    GQA_GEOMETRIES,
    GQA_SIMD_GROUPS_PER_CORE,
    NUM_QUERY_HEADS,
)
from vllm_metal.metal import get_ops


def _restore_test_gpu_cores() -> None:
    ops = get_ops()
    ops._override_detected_gpu_core_count_for_test(-1)
    if ops.detected_gpu_core_count() <= 0:
        ops._override_detected_gpu_core_count_for_test(10)


@pytest.fixture(scope="module", autouse=True)
def _enable_dispatch_diagnostics():
    ops = get_ops()
    previous = ops._set_paged_dispatch_diagnostics(True)
    try:
        yield
    finally:
        mx.synchronize()
        ops._set_paged_dispatch_diagnostics(previous)


@pytest.fixture(scope="module", autouse=True)
def _inject_test_gpu_cores():
    """CI runners often omit IORegistry gpu-core-count; keep routing tests on."""
    _restore_test_gpu_cores()
    yield
    get_ops()._override_detected_gpu_core_count_for_test(-1)


def _require_grid(kv_len: int, query_heads: int) -> None:
    """Positive route tests need the measured grid guard on this GPU."""
    cores = get_ops().detected_gpu_core_count()
    if cores <= 0:
        pytest.skip("GPU core count unavailable: GQA conservatively disabled")
    if (kv_len // GQA_PARTITION_SIZE) * query_heads < GQA_SIMD_GROUPS_PER_CORE * cores:
        pytest.skip("This boundary is below the GQA grid guard on this GPU")


def _eligible_context(query_heads: int = NUM_QUERY_HEADS, minimum: int = 32768) -> int:
    cores = get_ops().detected_gpu_core_count()
    if cores <= 0:
        pytest.skip("GPU core count unavailable: GQA conservatively disabled")
    # Round to whole partitions; this helper only sizes positive-test inputs.
    # Expected shape/length decisions are explicit in the boundary tests.
    partitions = (GQA_SIMD_GROUPS_PER_CORE * cores + query_heads - 1) // query_heads
    return max(minimum, partitions * GQA_PARTITION_SIZE)


def test_core_count_override_restores_hardware_detection() -> None:
    ops = get_ops()
    original = ops.detected_gpu_core_count()
    ops._override_detected_gpu_core_count_for_test(7)
    try:
        assert ops.detected_gpu_core_count() == 7
    finally:
        _restore_test_gpu_cores()
    assert ops.detected_gpu_core_count() == original


def test_core_count_override_changes_default_routing() -> None:
    """Production dispatch reads the override through detected_gpu_core_count()."""
    ops = get_ops()
    # Q=32, KV=8000: 31 full P256 partitions. P256 requires 31*32 >= 33*cores;
    # forty cores step down to P128, while ten cores select P256.
    ops._override_detected_gpu_core_count_for_test(40)
    try:
        assert ops.detected_gpu_core_count() == 40
        out, ref = _run_primitive(
            [8000],
            mx.bfloat16,
            interleaved=False,
            seed=41,
            num_decode_requests=1,
        )
        assert _dispatch_family() == "gqa_decode"
        assert ops.last_gqa_partition_size() == 128
        assert _fallback_reason() == ""
        _assert_close(out, ref, mx.bfloat16)
        ops._override_detected_gpu_core_count_for_test(10)
        out, ref = _run_primitive(
            [8000],
            mx.bfloat16,
            interleaved=False,
            seed=41,
            num_decode_requests=1,
        )
        assert _dispatch_family() == "gqa_decode"
        assert ops.last_gqa_partition_size() == 256
        assert _fallback_reason() == ""
        _assert_close(out, ref, mx.bfloat16)
    finally:
        _restore_test_gpu_cores()


def test_unknown_core_count_keeps_measured_shape_on_baseline() -> None:
    ops = get_ops()
    ops._override_detected_gpu_core_count_for_test(0)
    try:
        assert ops.detected_gpu_core_count() == 0
        assert ops.min_decode_grid() == 14 * 8
        out, ref = _run_primitive(
            [32768],
            mx.bfloat16,
            interleaved=False,
            seed=37,
            num_decode_requests=1,
        )
        assert _dispatch_family() == "per_token_ps512"
        assert _fallback_reason() == "unknown_gpu_cores"
        _assert_close(out, ref, mx.bfloat16)
    finally:
        _restore_test_gpu_cores()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("offset,interleaved", [(0, False), (17, True)])
def test_gqa_decode_matches_reference(dtype, offset, interleaved) -> None:
    n = _eligible_context() + offset
    out, ref = _run_primitive(
        [n],
        dtype,
        interleaved=interleaved,
        seed=0,
        native_reference=not interleaved,
    )
    assert _dispatch_family() == "gqa_decode"
    _assert_close(out, ref, dtype)


@pytest.mark.parametrize("num_decode_requests", [-1, 1])
def test_one_decode_request_takes_gqa(num_decode_requests) -> None:
    out, ref = _run_primitive(
        [_eligible_context()],
        mx.bfloat16,
        interleaved=True,
        seed=4,
        num_decode_requests=num_decode_requests,
    )
    assert _dispatch_family() == "gqa_decode"
    _assert_close(out, ref, mx.bfloat16)


@pytest.mark.parametrize("q,kv,head,block_size", GQA_GEOMETRIES)
@pytest.mark.parametrize("n", [131071, 131072, 131073, 196608, 262144, 262145])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.slow
def test_each_geometry_stays_on_gqa_at_long_context(q, kv, head, block_size, n, dtype):
    _require_grid(n, q)
    out, ref = _run_primitive(
        [n],
        dtype,
        interleaved=True,
        seed=716,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block_size,
    )
    assert _dispatch_family() == "gqa_decode"
    _assert_close(out, ref, dtype)


# Every unselected geometry is pinned by test_policy_rejects_unmeasured_geometries;
# these run a representative subset natively: one case per unshipped head dim
# (64, 96, 256), plus MHA and an unmeasured page size on a shipped geometry.
# MLX SDPA is the oracle because the fp32 CPU reference dominates at this length.
@pytest.mark.parametrize(
    "q,kv,head,block_size",
    [
        (32, 4, 64, 16),  # Head dim 64 is not a shipped GQA specialization.
        (16, 2, 96, 16),  # Neither is head dim 96.
        (16, 4, 256, 16),  # 16/4/256 is outside default routing.
        (16, 16, 128, 16),  # MHA.
        (32, 8, 128, 8),  # Unmeasured page size on a shipped geometry.
        (16, 4, 256, 32),
    ],
)
def test_unselected_shapes_really_use_fallback(q, kv, head, block_size):
    out, ref = _run_primitive(
        [32768],
        mx.bfloat16,
        interleaved=True,
        seed=717,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block_size,
        native_reference=True,
    )
    _assert_fallback("unsupported_geometry")
    _assert_close(out, ref, mx.bfloat16)


@pytest.mark.parametrize("num_decode_requests", [-1, 2])
def test_multi_request_decode_stays_off_gqa(num_decode_requests):
    n = 32768
    out, ref = _run_primitive(
        [n, n + 1],
        mx.float16,
        interleaved=True,
        seed=2,
        num_decode_requests=num_decode_requests,
    )
    _assert_fallback("unmarked_decode_rows")
    _assert_close(out, ref, mx.float16)


@pytest.mark.parametrize("num_decode_requests", [-2, 0, 2])
def test_scheduler_must_confirm_one_decode_or_omit_count(num_decode_requests):
    out, ref = _run_primitive(
        [32768],
        mx.float16,
        interleaved=True,
        seed=3,
        num_decode_requests=num_decode_requests,
    )
    _assert_fallback("unmarked_decode_rows")
    _assert_close(out, ref, mx.float16)


@pytest.mark.parametrize("query_lens", [[3], [1, 2]])
def test_prefill_and_mixed_batches_stay_off_gqa(query_lens):
    n = 32768
    out, ref = _run_primitive(
        [n] * len(query_lens),
        mx.float16,
        interleaved=True,
        seed=8,
        query_lens=query_lens,
        num_decode_requests=1 if len(query_lens) == 2 else 0,
    )
    assert _dispatch_family() in {"nax_prefill", "tiled_prefill"}
    assert _fallback_reason() == ""
    _assert_close(out, ref, mx.float16)


@pytest.mark.parametrize("prefill", ["force_tiled_prefill", "nax_prefill"])
def test_packed_prefill_keeps_rows_across_query_block_boundaries(request, prefill):
    """The empty grid block after 64 rows must not consume the next request."""
    request.getfixturevalue(prefill)
    out, ref = _run_primitive(
        [73, 41, 111],
        mx.float16,
        interleaved=True,
        seed=8,
        query_lens=[64, 1, 65],
        num_decode_requests=0,
    )
    _assert_close(out, ref, mx.float16)


@pytest.fixture(params=["tiled", "nax"])
def mixed_family(request):
    fixture, family = {
        "tiled": ("force_tiled_prefill", "mixed_prefill_decode"),
        "nax": ("nax_prefill", "mixed_nax_prefill_decode"),
    }[request.param]
    request.getfixturevalue(fixture)
    return family


@contextlib.contextmanager
def _gpu_cores(count: int):
    """Keep admission independent of the runner's core count."""
    get_ops()._override_detected_gpu_core_count_for_test(count)
    try:
        yield
    finally:
        _restore_test_gpu_cores()


def _assert_mixed_matches_standalone(inputs, lengths, family, partition, **routing):
    """Check routing and row ownership against the independently tested kernels."""
    ops = get_ops()
    rows = len(lengths)
    mixed = _mixed_call(inputs, **routing)
    assert _dispatch_family() == family
    assert ops.last_nax_heads_per_threadgroup() == int(
        family == "mixed_nax_prefill_decode"
    )
    assert ops.last_gqa_partition_size() == partition
    assert ops.last_gqa_num_requests() == (rows if partition else 0)
    assert (_fallback_reason() == "") == bool(partition)
    pure = _primitive(
        inputs["query"][:rows],
        inputs["key_cache"],
        inputs["value_cache"],
        inputs["block_tables"][:rows],
        inputs["seq_lens"][:rows],
        inputs["block_size"],
        max(lengths),
        lengths,
        gqa_disabled=partition == 0,
    )
    mx.eval(pure)
    if partition:
        assert _dispatch_family() == "gqa_decode"
    else:
        _assert_fallback()
    assert ops.last_gqa_partition_size() == partition
    whole = _mixed_call(
        inputs, num_decode_requests=0, num_decode_tokens=0, max_decode_context_len=0
    )
    assert _dispatch_family() == (
        "nax_prefill" if family == "mixed_nax_prefill_decode" else "tiled_prefill"
    )
    assert mx.array_equal(mixed[:rows], pure).item()
    assert mx.array_equal(mixed[rows:], whole[rows:]).item()


@pytest.mark.parametrize(
    "lengths,dtype",
    [([4096], mx.float16), ([4096, 4353], mx.bfloat16)],
    ids=["single", "ragged"],
)
def test_mixed_decode_prefix_uses_gqa(mixed_family, lengths, dtype):
    # At eight cores, one 4K row already clears the work budget.
    inputs = _mixed_inputs(lengths, dtype=dtype)
    plan = get_ops().gqa_decode_length_plan(lengths)
    with _gpu_cores(8):
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 256, gqa_length_plan=plan
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_tiled_key_ranges_preserve_packed_rows_with_translated_pages(
    force_tiled_prefill, dtype
):
    ops = get_ops()
    inputs = _mixed_inputs(
        [131], dtype=dtype, prefill_kv=1057, geometry=(24, 4, 256, 16), cache_block=784
    )
    assert ops._tiled_prefill_range_plan(
        inputs["query"],
        inputs["key_cache"],
        inputs["value_cache"],
        2,
        inputs["block_size"],
        inputs["max_seq_len"],
        0,
        0,
        0,
        None,
    ) == (16, False)
    plain = bounded = inputs["query"]
    range_inputs = tuple(
        inputs[name]
        for name in (
            "key_cache",
            "value_cache",
            "block_tables",
            "seq_lens",
            "cu_seqlens_q",
            "scale",
            "block_size",
        )
    )
    with pytest.raises(ValueError, match="invalid tiled-attention FP32 state shape"):
        ops._tiled_prefill_key_range(
            bounded,
            *range_inputs,
            512,
            1024,
            False,
            mx.zeros(bounded.shape, mx.float32),
        )
    for _ in range(2):
        plain = _mixed_call(
            inputs, query=plain, num_decode_requests=0, num_decode_tokens=0
        )
        assert _dispatch_family() == "tiled_prefill"
        # The decode row exhausts its keys in the first range; the prefill
        # still reaches a partial final key tile through translated pages.
        previous = None
        for begin, end in ((0, 512), (512, 1024), (1024, 1072)):
            previous = ops._tiled_prefill_key_range(
                bounded, *range_inputs, begin, end, end == 1072, previous
            )
            mx.eval(previous)
            mx.synchronize()
        bounded = previous
        assert mx.array_equal(bounded, plain).item()


def test_tiled_key_range_rejects_split_heads(force_tiled_prefill):
    inputs = _mixed_inputs([64], geometry=(4, 1, 512, 16))
    with pytest.raises(ValueError, match="key ranges require unsplit heads"):
        get_ops()._tiled_prefill_key_range(
            inputs["query"],
            inputs["key_cache"],
            inputs["value_cache"],
            inputs["block_tables"],
            inputs["seq_lens"],
            inputs["cu_seqlens_q"],
            inputs["scale"],
            inputs["block_size"],
            0,
            64,
            False,
            None,
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_bounded_tiled_plan_keeps_native_split_decode(force_tiled_prefill, dtype):
    ops = get_ops()
    inputs = _mixed_inputs(
        [256, 300],
        dtype=dtype,
        geometry=(24, 4, 256, 16),
        prefill_kv=1057,
        cache_block=784,
    )
    prefix_plan = ops.gqa_decode_length_plan([256, 300])
    mixed = _mixed_call(inputs, gqa_length_plan=prefix_plan)
    assert _dispatch_family() == "mixed_prefill_decode"
    assert ops._tiled_prefill_range_plan(
        inputs["query"],
        inputs["key_cache"],
        inputs["value_cache"],
        3,
        inputs["block_size"],
        inputs["max_seq_len"],
        inputs["num_decode_requests"],
        inputs["num_decode_tokens"],
        inputs["max_decode_context_len"],
        prefix_plan,
    ) == (16, True)
    query = inputs["query"]
    tables = inputs["block_tables"]
    lengths = inputs["seq_lens"]
    offsets = inputs["cu_seqlens_q"]
    decode = _mixed_call(
        inputs,
        query=query[:2],
        block_tables=tables[:2],
        seq_lens=lengths[:2],
        cu_seqlens_q=offsets[:3],
        max_seq_len=300,
        gqa_length_plan=prefix_plan,
    )
    prefill = None
    for begin, end in ((0, 512), (512, 1024), (1024, 1072)):
        prefill = ops._tiled_prefill_key_range(
            query[2:],
            inputs["key_cache"],
            inputs["value_cache"],
            tables[2:],
            lengths[2:],
            offsets[2:] - 2,
            inputs["scale"],
            inputs["block_size"],
            begin,
            end,
            end == 1072,
            prefill,
        )
        mx.eval(prefill)
        mx.synchronize()
    assert mx.array_equal(mixed, mx.concatenate((decode, prefill))).item()


@pytest.mark.parametrize(
    "geometry,cache_block,dtype",
    [
        ((24, 4, 256, 16), 784, mx.float16),
        ((24, 4, 256, 32), 800, mx.bfloat16),
        ((16, 2, 256, 32), 1056, mx.bfloat16),
    ],
    ids=["block16", "block32-800", "block32"],
)
def test_mixed_decode_prefix_reads_translated_pages(
    mixed_family, geometry, cache_block, dtype
):
    lengths = [4096, 4097]
    inputs = _mixed_inputs(
        lengths, geometry=geometry, dtype=dtype, cache_block=cache_block
    )
    plan = get_ops().gqa_decode_length_plan(lengths)
    with _gpu_cores(8):
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 256, gqa_length_plan=plan
        )


def test_long_prefill_does_not_admit_short_decode_prefix(mixed_family):
    # At 20 cores, 4K stays on P128 while an incorrectly counted 8K selects P256.
    lengths = [4096]
    inputs = _mixed_inputs(lengths, prefill_kv=8192)
    plan = get_ops().gqa_decode_length_plan(lengths)
    with _gpu_cores(20):
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 128, gqa_length_plan=plan
        )


def test_mixed_prefix_plan_ignores_allocation_bound(mixed_family):
    lengths = [4096]
    inputs = _mixed_inputs(lengths)
    bound = 4 * 1024 * 1024
    tables = inputs["block_tables"]
    inputs["block_tables"] = mx.pad(
        tables, ((0, 0), (0, bound // inputs["block_size"] - tables.shape[1]))
    )
    plan = get_ops().gqa_decode_length_plan(lengths)
    with _gpu_cores(8):
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 256, max_seq_len=bound, gqa_length_plan=plan
        )


@pytest.mark.parametrize(
    "lengths,disabled",
    [([4096], False), ([4096, 4353], True)],
    ids=["missing-plan", "disabled-with-plan"],
)
def test_mixed_decode_prefix_retains_per_token(mixed_family, lengths, disabled):
    inputs = _mixed_inputs(lengths)
    routing = (
        {"gqa_length_plan": get_ops().gqa_decode_length_plan(lengths)}
        if disabled
        else {}
    )
    with _gpu_cores(8):
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 0, gqa_disabled=disabled, **routing
        )


@pytest.mark.parametrize("plan_lengths", [[2, 2, 2], [2, 3]], ids=["count", "length"])
def test_mixed_prefix_plan_must_match_decode_rows(plan_lengths):
    inputs = _mixed_inputs([2, 2])
    plan = get_ops().gqa_decode_length_plan(plan_lengths)
    with pytest.raises(ValueError, match="leading ordinary decode rows"):
        _mixed_call(inputs, max_seq_len=3, gqa_length_plan=plan)


def test_spec_window_does_not_switch_kernel_family() -> None:
    out, ref = _run_primitive(
        [32768 + 4],
        mx.float16,
        interleaved=True,
        seed=9,
        window_seqlen_q=4,
        query_lens=[4],
    )
    assert _dispatch_family().startswith("window_")
    assert _fallback_reason() == "spec_verify_window"
    _assert_close(out, ref, mx.float16)


def test_special_attention_features_use_fallback():
    with _gpu_cores(10):
        out, ref = _run_primitive(
            [32768],
            mx.float16,
            interleaved=True,
            seed=10,
            softcap=2.0,
        )
        _assert_fallback("logit_softcap")
    _assert_close(out, ref, mx.float16)


def test_turboquant_sliding_window_routes_to_standalone_kernel():
    with _gpu_cores(10):
        out, ref = _run_primitive(
            [32768],
            mx.float16,
            interleaved=True,
            seed=10,
            sliding_window=4096,
            turboquant=True,
        )
        assert _dispatch_family() == "turboquant_decode"
        assert get_ops().last_gqa_partition_size() == 256
    _assert_close(out, ref, mx.float16)


def test_turboquant_takes_p256_with_dequantized_reference() -> None:
    """TurboQuant decode dispatches the standalone GQA kernel."""
    out, ref = _run_primitive(
        [65536],
        mx.float16,
        interleaved=False,
        seed=12,
        num_query_heads=16,
        num_kv_heads=2,
        turboquant=True,
    )
    assert _dispatch_family() == "turboquant_decode"
    assert get_ops().last_gqa_partition_size() == 256
    _assert_close(out, ref, mx.float16)


@pytest.mark.parametrize("kv_len,expected_partition", [(3839, 128), (3840, 256)])
def test_turboquant_shares_the_work_budget(kv_len, expected_partition) -> None:
    """Seven cores need 33 * 7 = 231: 15 full P256 partitions * 16 heads take P256, 14 step down to P128."""
    ops = get_ops()
    ops._override_detected_gpu_core_count_for_test(7)
    try:
        out, ref = _run_primitive(
            [kv_len],
            mx.float16,
            interleaved=True,
            seed=13,
            num_query_heads=16,
            num_kv_heads=2,
            turboquant=True,
            num_decode_requests=1,
        )
        assert _dispatch_family() == "turboquant_decode"
        assert ops.last_gqa_partition_size() == expected_partition
        _assert_close(out, ref, mx.float16)
    finally:
        _restore_test_gpu_cores()


def test_matching_float32_uses_fallback() -> None:
    out, ref = _run_primitive([32768], mx.float32, interleaved=True, seed=11)
    _assert_fallback("unsupported_dtype")
    _assert_close(out, ref, mx.float32)


def test_gqa_disable_flag_forces_established_kernels(monkeypatch) -> None:
    from vllm_metal import envs

    monkeypatch.delenv("VLLM_METAL_DISABLE_GQA_DECODE", raising=False)
    assert envs.VLLM_METAL_DISABLE_GQA_DECODE is False
    n = _eligible_context(minimum=0)
    out_on, ref = _run_primitive([n], mx.bfloat16, interleaved=True, seed=7)
    assert _dispatch_family() == "gqa_decode"
    out_off, _ = _run_primitive(
        [n], mx.bfloat16, interleaved=True, seed=7, gqa_disabled=True
    )
    _assert_fallback()
    _assert_close(out_on, ref, mx.bfloat16)
    _assert_close(out_off, ref, mx.bfloat16)

    monkeypatch.setenv("VLLM_METAL_DISABLE_GQA_DECODE", "1")
    assert envs.VLLM_METAL_DISABLE_GQA_DECODE is True
    out_env, _ = _run_primitive(
        [n],
        mx.bfloat16,
        interleaved=True,
        seed=7,
        gqa_disabled=envs.VLLM_METAL_DISABLE_GQA_DECODE,
    )
    _assert_fallback()
    _assert_close(out_env, ref, mx.bfloat16)


# Golden boundaries remain independent of the exported budget. Sharing the
# supported geometries must not turn these into an implementation self-check.
_ADMISSION_AT_CORE_COUNT = {
    32: {20: 5376, 40: 10752},
    24: {40: 14080, 86: 30464},
    16: {40: 21248, 80: 42240, 86: 45568},
    8: {20: 21248, 40: 42240},
}


@pytest.mark.parametrize(
    "q,kv,head,block,cores,minimum",
    [
        (*geometry, cores, minimum)
        for geometry in GQA_GEOMETRIES
        for cores, minimum in _ADMISSION_AT_CORE_COUNT[geometry[0]].items()
    ],
)
def test_partition_threshold_by_core_count(q, kv, head, block, cores, minimum):
    ops = get_ops()
    assert ops.gqa_decode_partition_size(q, kv, head, minimum - 1, cores, block) == 128
    assert ops.gqa_decode_partition_size(q, kv, head, minimum, cores, block) == 256
    assert ops.gqa_decode_partition_size(q, kv, head, minimum + 1, cores, block) == 256


@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
@pytest.mark.parametrize("n,cores", [(0, 40), (-1, 40), (262145, 0), (65536, -1)])
def test_unknown_core_count_or_empty_length_is_not_eligible(
    q, kv, head, block, n, cores
):
    assert get_ops().gqa_decode_partition_size(q, kv, head, n, cores, block) == 0


@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
@pytest.mark.parametrize("n", [131072, 131073, 262145, 524289, 1048576])
def test_policy_has_no_fixed_long_context_ceiling(q, kv, head, block, n):
    assert get_ops().gqa_decode_partition_size(q, kv, head, n, 40, block) == 256


@pytest.mark.parametrize(
    "q,kv,head,block",
    [
        (16, 4, 256, 16),
        (32, 4, 64, 16),
        (64, 8, 64, 16),
        (16, 2, 96, 16),
        (32, 4, 256, 16),
        (16, 8, 128, 16),
        (16, 16, 128, 16),
        (8, 1, 128, 16),
        (18, 4, 128, 16),
        (16, 0, 128, 16),
        (32, 8, 128, 8),
        (32, 8, 128, 32),
        (16, 2, 256, 8),
        (16, 4, 256, 32),
    ],
)
def test_policy_rejects_unmeasured_geometries(q, kv, head, block):
    assert get_ops().gqa_decode_partition_size(q, kv, head, 65536, 40, block) == 0


@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
@pytest.mark.parametrize("offset", [-1, 0])
def test_default_partition_executes_and_matches_oracle(q, kv, head, block, offset):
    # Both dtypes and partial tails are covered by the forced-kernel suite.
    ops = get_ops()
    cores = ops.detected_gpu_core_count()
    if cores <= 0:
        pytest.skip("GPU core count unavailable")
    threshold = GQA_PARTITION_SIZE * ((GQA_SIMD_GROUPS_PER_CORE * cores + q - 1) // q)
    out, ref = _run_primitive(
        [threshold + offset],
        mx.bfloat16,
        interleaved=True,
        seed=719,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        num_decode_requests=1,
    )
    expected = GQA_PARTITION_SIZE if offset >= 0 else 128
    assert _dispatch_family() == "gqa_decode"
    assert ops.last_gqa_partition_size() == expected
    _assert_close(out, ref, mx.bfloat16)


def test_sliding_layer_takes_gqa_over_its_window() -> None:
    """One request: native plans its own window, counting only visible work."""
    # Budget 330 at 10 cores; 32 heads x 16 visible partitions = 512.
    with _gpu_cores(10):
        out, ref = _run_primitive(
            [32768 + 5],
            mx.bfloat16,
            interleaved=True,
            seed=1272,
            sliding_window=4096,
            num_decode_requests=1,
        )
        assert _dispatch_family() == "gqa_decode"
    _assert_close(out, ref, mx.bfloat16)


# Sliding-layer geometries (#1272), admitted for both layer types.
SLIDING_MODEL_GEOMETRIES = (
    (8, 4, 256, 16),
    (8, 2, 256, 16),
    (16, 8, 256, 16),
    (32, 16, 128, 16),
)


@pytest.mark.parametrize("q,kv,head,block_size", SLIDING_MODEL_GEOMETRIES)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sliding_model_geometries_take_gqa_on_both_layer_types(
    q, kv, head, block_size, dtype
) -> None:
    window = 1024
    lengths = [window - 7, 2 * window + 3, 5000, window, 3 * window + 17, 4097]
    requests = 16
    lengths = (lengths * 3)[:requests]
    common = {
        "interleaved": True,
        "seed": 1273,
        "num_query_heads": q,
        "num_kv_heads": kv,
        "head_size": head,
        "block_size": block_size,
        "num_decode_requests": requests,
        "num_decode_tokens": requests,
        "max_decode_context_len": max(lengths),
        "gqa_lengths": lengths,
    }
    # One plan for the forward: the sliding layer counts only its window.
    # Budget 330 at 10 cores; the 8-head rows see 8 x 61 visible partitions.
    for layer_window in (window, -1):
        with _gpu_cores(10):
            out, ref = _run_primitive(
                lengths, dtype, sliding_window=layer_window, **common
            )
            assert _dispatch_family() == "gqa_decode"
            assert get_ops().last_gqa_num_requests() == requests
        _assert_close(out, ref, dtype)


def test_windowed_work_counts_only_the_visible_span() -> None:
    ops = get_ops()

    def partition(requests: int, window: int = 1024) -> int:
        return ops.gqa_decode_batch_partition_size(
            16, 8, 256, [100000] * requests, 10, 16, sliding_window=window
        )

    # 16 heads x 4 full P256 partitions per request against 33 x 10.
    assert partition(5) == 128
    assert partition(6) == GQA_PARTITION_SIZE
    # The same plan on a full-attention layer counts whole contexts.
    assert ops.gqa_decode_batch_partition_size(16, 8, 256, [100000] * 1, 10, 16) == (
        GQA_PARTITION_SIZE
    )
    # A sliding layer of a full-attention geometry also counts only its window.
    assert (
        ops.gqa_decode_batch_partition_size(
            32, 8, 128, [100000] * 2, 10, 16, sliding_window=1024
        )
        == 128
    )


def test_mixed_decode_prefix_takes_windowed_gqa(mixed_family) -> None:
    """A sliding layer's decode prefix takes GQA from the forward's plan."""
    window, lengths = 1024, [3000, 1500, 4100, 1024, 2600, 5000, 999, 3333]
    inputs = _mixed_inputs(lengths, prefill_kv=40, geometry=(16, 8, 256, 16))
    inputs["sliding_window"] = window
    ops = get_ops()
    plan = ops.gqa_decode_length_plan(lengths)
    # 16 heads x 31 visible P256 partitions = 496; whole contexts hold 81.
    with _gpu_cores(8):  # budget 264
        mixed = _mixed_call(inputs, gqa_length_plan=plan)
        assert _dispatch_family() == mixed_family
        assert ops.last_gqa_partition_size() == 256
        assert ops.last_gqa_num_requests() == len(lengths)
    # Budget 660: met by whole contexts (1296) but not by the visible span, so
    # the prefix steps down to P128 rather than taking P256.
    with _gpu_cores(20):
        stepped = _mixed_call(inputs, gqa_length_plan=plan)
        assert ops.last_gqa_partition_size() == 128
        assert _fallback_reason() == ""
    rows = len(lengths)
    _assert_close(mixed[:rows], stepped[:rows], mx.bfloat16)
    assert mx.array_equal(mixed[rows:], stepped[rows:]).item()


@pytest.mark.parametrize(
    "lengths,sliding_window,cores,expected_partition,expected_num_partitions",
    [
        ([128] * 8, -1, 40, 128, 1),
        ([512], -1, 40, 128, 4),
        ([4096], 128, 40, 128, 1),
        ([4096], 1024, 40, 128, 8),
    ],
    ids=[
        "batched_short_1pass",
        "single_request_512_p128",
        "window_128_1pass",
        "window_1024_p128",
    ],
)
def test_short_and_windowed_decode_select_direct_or_p128(
    lengths: list[int],
    sliding_window: int,
    cores: int,
    expected_partition: int,
    expected_num_partitions: int,
) -> None:
    ops = get_ops()
    with _gpu_cores(cores):
        out, ref = _run_primitive(
            lengths,
            mx.bfloat16,
            interleaved=True,
            seed=88,
            sliding_window=sliding_window,
            num_decode_requests=len(lengths),
            num_decode_tokens=len(lengths),
            max_decode_context_len=max(lengths),
            gqa_lengths=lengths,
        )
        assert _dispatch_family() == "gqa_decode"
        assert _fallback_reason() == ""
        assert ops.last_gqa_partition_size() == expected_partition
        assert ops.last_gqa_num_partitions() == expected_num_partitions
    _assert_close(out, ref, mx.bfloat16)


def test_mixed_decode_prefix_runs_single_pass_gqa_concurrently(mixed_family) -> None:
    lengths = [96, 128]
    inputs = _mixed_inputs(lengths, prefill_kv=64)
    plan = get_ops().gqa_decode_length_plan(lengths)
    with _gpu_cores(40):
        _mixed_call(inputs, gqa_length_plan=plan)
        assert get_ops().last_gqa_num_partitions() == 1
        _assert_mixed_matches_standalone(
            inputs, lengths, mixed_family, 128, gqa_length_plan=plan
        )


@pytest.mark.parametrize(
    "lengths,sliding_window,block_size,expected_partitions",
    [
        ([128], -1, 16, 1),
        ([2048], 1024, 8, 8),
    ],
    ids=["direct_1pass", "windowed_2pass_bs8"],
)
@pytest.mark.parametrize(
    "feature",
    [
        {"sink_value": 2.0},
        {"query_sinks": True},
        {"bias_extent": 64},
        {"query_sinks": True, "bias_extent": 1024},
    ],
    ids=["head_sinks", "query_sinks", "relative_bias", "inkling_both"],
)
def test_score_terms_route_to_gqa_decode(
    lengths: list[int],
    sliding_window: int,
    block_size: int,
    expected_partitions: int,
    feature: dict[str, object],
) -> None:
    ops = get_ops()
    # 1-D sinks without relative_bias use the calibrated geometry table.
    if set(feature) == {"sink_value"}:
        block_size = 16
    with _gpu_cores(40):
        out, ref = _run_primitive(
            lengths,
            mx.bfloat16,
            interleaved=True,
            seed=93,
            num_query_heads=24,
            num_kv_heads=8,
            head_size=128,
            block_size=block_size,
            sliding_window=sliding_window,
            num_decode_requests=len(lengths),
            num_decode_tokens=len(lengths),
            max_decode_context_len=max(lengths),
            **feature,
        )
        assert _dispatch_family() == "gqa_decode"
        assert _fallback_reason() == ""
        assert ops.last_gqa_num_partitions() == expected_partitions
    _assert_close(out, ref, mx.bfloat16)


@pytest.mark.parametrize(
    "dtype,cu_seqlens,sliding_window,num_decode,expected_reason",
    [
        (mx.float32, [0, 2], -1, 0, "non_tiled_prefill"),
        (mx.float16, [0, 1], 0, 1, "zero_sliding_window"),
        (mx.float16, [0, 1, 2], -1, 2, "missing_length_plan"),
    ],
    ids=["non_tiled_prefill", "zero_sliding_window", "missing_length_plan"],
)
def test_metadata_fallback_reasons(
    dtype, cu_seqlens, sliding_window, num_decode, expected_reason
) -> None:
    ops = get_ops()
    num_seqs = len(cu_seqlens) - 1
    total_q = cu_seqlens[-1]
    out = ops.paged_attention_primitive(
        mx.ones((total_q, 32, 128), dtype),
        mx.ones((4, 16, 8, 128), dtype),
        mx.ones((4, 16, 8, 128), dtype),
        8,
        128**-0.5,
        0.0,
        mx.zeros((num_seqs, 4), mx.int32),
        mx.full((num_seqs,), 64, mx.int32),
        mx.array(cu_seqlens, mx.int32),
        16,
        64,
        sliding_window,
        num_decode_requests=num_decode,
        num_decode_tokens=num_decode,
    )
    mx.eval(out)
    _assert_fallback(expected_reason)


@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,head,maximum,length,expected_reason",
    [
        (256, 24, 4, 256, 131072, 131072, "scratch_limit"),
        (10, 32, 8, 128, 1046529, 1536, "reducer_threadgroup_memory"),
    ],
    ids=["scratch_limit", "reducer_threadgroup_memory"],
)
def test_resource_limit_fallback_reasons(
    batch, q_heads, kv_heads, head, maximum, length, expected_reason
) -> None:
    block = 16
    with _gpu_cores(10):
        out = _primitive(
            mx.zeros((batch, q_heads, head), mx.float16),
            mx.zeros((1, block, kv_heads, head), mx.float16),
            mx.zeros((1, block, kv_heads, head), mx.float16),
            mx.zeros((batch, (maximum + block - 1) // block), mx.int32),
            mx.ones((batch,), mx.int32),
            block,
            maximum,
            [length] * batch,
            max_decode_context_len=length,
        )
        mx.eval(out)
        assert _dispatch_family() == "per_token_ps0"
        assert _fallback_reason() == expected_reason


def test_fallback_reason_clears_with_diagnostics() -> None:
    ops = get_ops()
    _run_primitive([64], mx.float32, interleaved=False, seed=21)
    assert _fallback_reason() == "unsupported_dtype"
    ops._set_paged_dispatch_diagnostics(False)
    assert _fallback_reason() == ""
    ops._set_paged_dispatch_diagnostics(True)
    assert _fallback_reason() == ""
