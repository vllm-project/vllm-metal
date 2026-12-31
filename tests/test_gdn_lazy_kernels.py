# SPDX-License-Identifier: Apache-2.0
"""Focused regression tests for lazy GDN kernels."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from tests.stub_runner import make_state_cache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.metal import get_ops


class _DepthwiseConv1D:
    def __init__(self, weight: mx.array) -> None:
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        kernel_size = self.weight.shape[1]
        outputs = []
        for pos in range(x.shape[1] - kernel_size + 1):
            window = x[:, pos : pos + kernel_size, :]
            outputs.append(mx.sum(window * self.weight.T[None, :, :], axis=1))
        return mx.stack(outputs, axis=1)


class _RaisingKernel:
    def __call__(self, *_: Any, **__: Any) -> tuple[mx.array, mx.array]:
        raise AssertionError("fallback path should not invoke lazy kernel")


class _ConstantKernel:
    def __init__(self, output: mx.array, state_output: mx.array) -> None:
        outputs: tuple[mx.array, mx.array] = (output, state_output)
        self.outputs = outputs
        self.grid: tuple[int, int, int] | None = None
        self.output_shapes: list[tuple[int, ...]] | None = None

    def __call__(self, **kwargs: Any) -> tuple[mx.array, mx.array]:
        self.grid = kwargs.get("grid")
        self.output_shapes = kwargs.get("output_shapes")
        return self.outputs


class TestPagedStateCache:
    def test_replacing_pending_conv_state_scatters_existing_update(self) -> None:
        # Arrange
        cache = _make_state_cache(max_seqs=4, conv_kernel_dim=3, conv_dim=4)
        cache.set_pending_conv_state(0, [2], mx.full((1, 2, 4), 5, dtype=mx.float32))

        # Act
        cache.set_pending_conv_state(0, [0, 1], mx.full((2, 2, 4), 9, dtype=mx.float32))

        # Assert
        assert cache.pending_conv_slot_ids[0] == [0, 1]
        pending_state = cache.pending_conv_states[0]
        assert pending_state is not None
        mx.eval(cache.conv_states[0], pending_state)
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0][2]), np.full((2, 4), 5)
        )
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0][:2]), np.zeros((2, 2, 4))
        )
        np.testing.assert_array_equal(np.array(pending_state), np.full((2, 2, 4), 9))

    def test_replacing_pending_recurrent_state_scatters_existing_update(self) -> None:
        # Arrange
        cache = _make_state_cache(max_seqs=4)
        cache.set_pending_recurrent_state(
            0, [2], mx.full((1, 1, 4, 32), 5, dtype=mx.float32)
        )

        # Act
        cache.set_pending_recurrent_state(
            0, [0, 1], mx.full((2, 1, 4, 32), 9, dtype=mx.float32)
        )

        # Assert
        assert cache.pending_recurrent_slot_ids[0] == [0, 1]
        pending_state = cache.pending_recurrent_states[0]
        assert pending_state is not None
        mx.eval(cache.recurrent_states[0], pending_state)
        np.testing.assert_array_equal(
            np.array(cache.recurrent_states[0][2]), np.full((1, 4, 32), 5)
        )
        np.testing.assert_array_equal(
            np.array(cache.recurrent_states[0][:2]), np.zeros((2, 1, 4, 32))
        )
        np.testing.assert_array_equal(
            np.array(pending_state), np.full((2, 1, 4, 32), 9)
        )

    def test_copy_slots_gathers_overlapping_sources_before_writing(self) -> None:
        cache = _make_state_cache(
            max_seqs=4,
            conv_kernel_dim=2,
            conv_dim=1,
            value_head_dim=1,
            key_head_dim=1,
        )
        cache.conv_states[0] = mx.arange(4, dtype=mx.float32).reshape(4, 1, 1)
        cache.recurrent_states[0] = mx.arange(4, dtype=mx.float32).reshape(4, 1, 1, 1)

        # Destination 2 is also the second source. Both source rows must be
        # gathered before the in-place writes begin.
        cache.copy_slots([1, 2], [2, 3], [0])
        mx.eval(cache.conv_states[0], cache.recurrent_states[0])

        np.testing.assert_array_equal(
            np.array(cache.conv_states[0]).reshape(-1), [0.0, 1.0, 1.0, 2.0]
        )
        np.testing.assert_array_equal(
            np.array(cache.recurrent_states[0]).reshape(-1), [0.0, 1.0, 1.0, 2.0]
        )

    def test_apply_pending_states_drains_every_layer(self) -> None:
        cache = _make_state_cache(num_layers=3, max_seqs=4)
        for layer_idx in range(3):
            cache.set_pending_recurrent_state(
                layer_idx, [layer_idx], mx.full((1, 1, 4, 32), 2, dtype=mx.float32)
            )

        cache.apply_pending_states()

        for layer_idx in range(3):
            assert not cache.has_pending_recurrent_state(layer_idx)
            np.testing.assert_array_equal(
                np.array(cache.recurrent_states[layer_idx][layer_idx]), 2.0
            )


def _require_metal() -> None:
    try:
        available = mx.metal.is_available()
    except AttributeError:
        available = False
    if not available:
        pytest.skip("MLX Metal is not available")


def _get_native_ops_or_skip() -> Any:
    try:
        return get_ops()
    except ImportError as exc:
        if "Symbol not found" in str(exc):
            pytest.skip(
                "cached native _paged_ops extension is incompatible with "
                "the active MLX; remove ~/.cache/vllm-metal/_paged_ops*.so "
                "to rebuild it"
            )
        raise


def _make_state_cache(
    *,
    num_layers: int = 1,
    max_seqs: int = 3,
    conv_kernel_dim: int = 3,
    conv_dim: int = 4,
    value_head_dim: int = 4,
    key_head_dim: int = 32,
    dtype: mx.Dtype = mx.float32,
) -> PagedStateCache:
    return make_state_cache(
        num_layers=num_layers,
        max_seqs=max_seqs,
        conv_kernel_dim=conv_kernel_dim,
        conv_dim=conv_dim,
        num_v_heads=1,
        value_head_dim=value_head_dim,
        key_head_dim=key_head_dim,
        dtype=dtype,
    )


class TestLazyConvDecode:
    def test_matches_eager_per_request_conv(self) -> None:
        # Arrange
        _require_metal()
        mx.random.seed(0)
        conv_dim = 4
        kernel_size = 3
        cache = _make_state_cache(conv_kernel_dim=kernel_size, conv_dim=conv_dim)
        initial_state = mx.random.normal(cache.conv_states[0].shape).astype(mx.float32)
        cache.conv_states[0] = mx.array(initial_state)
        weight = mx.random.normal((conv_dim, kernel_size)).astype(mx.float32)
        inner = SimpleNamespace(
            conv_kernel_size=kernel_size, conv1d=_DepthwiseConv1D(weight)
        )
        mixed_qkv = mx.random.normal((1, 2, conv_dim)).astype(mx.float32)
        slot_ids = [1, 0]

        expected_state = mx.array(initial_state)
        expected_outputs = []
        for req_idx, slot in enumerate(slot_ids):
            conv_input = mx.concatenate(
                [
                    expected_state[slot : slot + 1],
                    mixed_qkv[:, req_idx : req_idx + 1],
                ],
                axis=1,
            )
            expected_state[slot : slot + 1] = conv_input[:, -(kernel_size - 1) :]
            expected_outputs.append(nn.silu(inner.conv1d(conv_input))[:, -1:])
        expected = mx.concatenate(expected_outputs, axis=1)

        # Act
        actual = GDNLazyKernels().try_conv_decode(mixed_qkv, inner, cache, 0, slot_ids)

        # Assert
        assert actual is not None
        mx.eval(actual, expected, cache.conv_states[0], expected_state)
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-5)
        np.testing.assert_allclose(
            np.array(cache.conv_states[0]), np.array(expected_state), atol=1e-5
        )

    def test_chained_updates_alias_strided_pool_and_preserve_padding(self) -> None:
        _require_metal()
        ops = _get_native_ops_or_skip()
        channels = 7
        page = 3 * channels + 8
        backing = mx.arange(5 * page, dtype=mx.float32)
        pool = ops.as_strided(backing, (4, 3, channels), (page, channels, 1), 5)
        w = mx.ones((channels, 4))
        live = mx.array([3, 1], dtype=mx.int32)
        expected = np.arange(5 * page, dtype=np.float32)
        history = expected.reshape(5, page)[:4, 5 : 5 + 3 * channels].reshape(
            pool.shape
        )
        results, references = [], []
        for step in (2, 5):
            x = mx.full((2, channels), step, dtype=mx.float32)
            dot = history[[3, 1]].sum(axis=1) + step
            references.append(dot / (1 + np.exp(-dot)))
            history[[3, 1], :-1] = history[[3, 1], 1:]
            history[[3, 1], -1] = step
            y, pool = ops.gdn_conv1d_update(x, pool, w, live)
            results.append(y)
        mx.eval(*results, pool)
        np.testing.assert_allclose(np.array(mx.stack(results)), references, rtol=1e-6)
        np.testing.assert_array_equal(np.array(backing), expected)

    @pytest.mark.parametrize(
        "input_dtype,state_dtype",
        [
            (mx.float32, mx.bfloat16),
            (mx.float32, mx.float16),
            (mx.bfloat16, mx.float32),
        ],
    )
    def test_mixed_dtype_state_update_matches_eager_conv(
        self, input_dtype, state_dtype
    ) -> None:
        # Arrange
        _require_metal()
        mx.random.seed(1)
        conv_dim = 4
        kernel_size = 3
        cache = _make_state_cache(
            conv_kernel_dim=kernel_size, conv_dim=conv_dim, dtype=state_dtype
        )
        initial_state = mx.random.normal(cache.conv_states[0].shape).astype(state_dtype)
        cache.conv_states[0] = mx.array(initial_state)
        weight = mx.random.normal((conv_dim, kernel_size)).astype(mx.float32)
        inner = SimpleNamespace(
            conv_kernel_size=kernel_size, conv1d=_DepthwiseConv1D(weight)
        )
        mixed_qkv = mx.random.normal((1, 2, conv_dim)).astype(input_dtype)
        slot_ids = [1, 0]

        expected_state = mx.array(initial_state)
        expected_outputs = []
        for req_idx, slot in enumerate(slot_ids):
            conv_input = mx.concatenate(
                [
                    expected_state[slot : slot + 1],
                    mixed_qkv[:, req_idx : req_idx + 1],
                ],
                axis=1,
            )
            expected_state[slot : slot + 1] = conv_input[
                :, -(kernel_size - 1) :
            ].astype(state_dtype)
            expected_outputs.append(nn.silu(inner.conv1d(conv_input))[:, -1:])
        expected = mx.concatenate(expected_outputs, axis=1)

        # Act
        actual = GDNLazyKernels().try_conv_decode(mixed_qkv, inner, cache, 0, slot_ids)

        # Assert
        assert actual is not None
        mx.eval(actual, expected, cache.conv_states[0], expected_state)
        assert actual.dtype == mx.float32
        assert cache.conv_states[0].dtype == state_dtype
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=5e-3)
        np.testing.assert_allclose(
            np.array(cache.conv_states[0].astype(mx.float32)),
            np.array(expected_state.astype(mx.float32)),
            atol=5e-3,
        )


class TestLazyConvPrefill:
    def test_rejects_empty_history_before_launch(self) -> None:
        cache = _make_state_cache(conv_kernel_dim=1, conv_dim=1)
        inner = SimpleNamespace(
            conv_kernel_size=1, conv1d=SimpleNamespace(weight=mx.ones((1, 1)))
        )
        kernels = GDNLazyKernels(conv_prefill_kernel=_RaisingKernel())
        with pytest.raises(ValueError, match="kernel size"):
            kernels.try_conv_prefill(mx.ones((1, 2, 1)), inner, cache, 0, [0], [0, 2])

    @pytest.mark.parametrize("cu_seqlens", [[0, 2, 5], [0, 1, 3]])
    def test_matches_eager_per_request_conv(self, cu_seqlens: list[int]) -> None:
        # Arrange
        _require_metal()
        mx.random.seed(2)
        conv_dim = 4
        kernel_size = 4
        total_tokens = cu_seqlens[-1]
        cache = _make_state_cache(
            max_seqs=4, conv_kernel_dim=kernel_size, conv_dim=conv_dim
        )
        initial_state = mx.random.normal(cache.conv_states[0].shape).astype(mx.float32)
        cache.conv_states[0] = mx.array(initial_state)
        weight = mx.random.normal((conv_dim, kernel_size)).astype(mx.float32)
        inner = SimpleNamespace(
            conv_kernel_size=kernel_size, conv1d=_DepthwiseConv1D(weight)
        )
        slot_ids = [3, 1]
        mixed_qkv = mx.random.normal((1, total_tokens, conv_dim)).astype(mx.bfloat16)

        expected_state = mx.array(initial_state)
        expected_outputs = []
        for req_idx, slot in enumerate(slot_ids):
            start = cu_seqlens[req_idx]
            end = cu_seqlens[req_idx + 1]
            conv_input = mx.concatenate(
                [expected_state[slot : slot + 1], mixed_qkv[:, start:end]],
                axis=1,
            )
            expected_state[slot : slot + 1] = conv_input[:, -(kernel_size - 1) :]
            expected_outputs.append(
                nn.silu(inner.conv1d(conv_input))[:, -(end - start) :]
            )
        expected = mx.concatenate(expected_outputs, axis=1)

        # Act
        actual = GDNLazyKernels().try_conv_prefill(
            mixed_qkv, inner, cache, 0, slot_ids, cu_seqlens
        )

        # Assert
        assert actual is not None
        assert cache.pending_conv_slot_ids[0] == slot_ids
        pending_state = cache.pending_conv_states[0]
        assert pending_state is not None
        mx.eval(actual, expected, pending_state, expected_state)
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-5)
        np.testing.assert_allclose(
            np.array(pending_state), np.array(expected_state[slot_ids]), atol=1e-5
        )

        cache.apply_pending_conv_state(0)
        mx.eval(cache.conv_states[0])
        np.testing.assert_allclose(
            np.array(cache.conv_states[0]), np.array(expected_state), atol=1e-5
        )

    def test_updates_only_active_conv_slots(self) -> None:
        # Arrange
        fake_kernel = _ConstantKernel(
            mx.ones((5, 4), dtype=mx.float32),
            mx.full((2, 2, 4), 9, dtype=mx.float32),
        )
        cache = _make_state_cache(max_seqs=4, conv_kernel_dim=3, conv_dim=4)
        initial_state = mx.arange(4 * 2 * 4, dtype=mx.float32).reshape(4, 2, 4)
        cache.conv_states[0] = mx.array(initial_state)
        inner = SimpleNamespace(
            conv_kernel_size=3,
            conv1d=SimpleNamespace(weight=mx.ones((4, 3), dtype=mx.float32)),
        )
        slot_ids = [3, 1]

        # Act
        result = GDNLazyKernels(
            conv_kernel=_RaisingKernel(),
            conv_prefill_kernel=fake_kernel,
        ).try_conv_prefill(
            mx.zeros((1, 5, 4), dtype=mx.float32),
            inner,
            cache,
            0,
            slot_ids,
            [0, 2, 5],
        )

        # Assert
        assert result is not None
        assert fake_kernel.grid == (36, 1, 1)
        assert fake_kernel.output_shapes == [(5, 4), (2, 2, 4)]
        assert cache.pending_conv_slot_ids[0] == slot_ids
        pending_state = cache.pending_conv_states[0]
        assert pending_state is not None
        mx.eval(cache.conv_states[0], pending_state)
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0]), np.array(initial_state)
        )
        np.testing.assert_array_equal(np.array(pending_state), np.full((2, 2, 4), 9))

        cache.apply_pending_conv_state(0)
        expected_state = np.array(initial_state)
        expected_state[slot_ids] = 9
        mx.eval(cache.conv_states[0])
        np.testing.assert_array_equal(np.array(cache.conv_states[0]), expected_state)

    @pytest.mark.parametrize("decode_slots", [[3, 1], [1, 3]])
    def test_deferred_prefill_state_is_consumed_by_next_decode(self, decode_slots):
        _require_metal()
        cache = _make_state_cache(max_seqs=4, conv_kernel_dim=3, conv_dim=4)
        initial = np.arange(32, dtype=np.float32).reshape(4, 2, 4)
        cache.conv_states[0] = mx.array(initial)
        pending = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
        cache.set_pending_conv_state(0, [3, 1], mx.array(pending))
        x = np.arange(8, dtype=np.float32).reshape(2, 4)
        inner = SimpleNamespace(
            conv_kernel_size=3, conv1d=SimpleNamespace(weight=mx.ones((4, 3)))
        )
        y = GDNLazyKernels().try_conv_decode(
            mx.array(x)[None], inner, cache, 0, decode_slots
        )
        assert y is not None and not cache.has_pending_conv_state(0)
        expected = initial.copy()
        expected[[3, 1]] = pending
        dot = expected[decode_slots].sum(axis=1) + x
        expected[decode_slots, 0] = expected[decode_slots, 1]
        expected[decode_slots, 1] = x
        mx.eval(y, cache.conv_states[0])
        np.testing.assert_allclose(np.array(y[0]), dot / (1 + np.exp(-dot)), rtol=1e-6)
        np.testing.assert_array_equal(np.array(cache.conv_states[0]), expected)

    def test_next_conv_prefill_scatters_pending_state_before_replacing_it(self) -> None:
        # Arrange
        prefill_kernel = _ConstantKernel(
            mx.ones((5, 4), dtype=mx.float32),
            mx.full((2, 2, 4), 9, dtype=mx.float32),
        )

        cache = _make_state_cache(max_seqs=4, conv_kernel_dim=3, conv_dim=4)
        initial_state = mx.arange(4 * 2 * 4, dtype=mx.float32).reshape(4, 2, 4)
        cache.conv_states[0] = mx.array(initial_state)
        cache.set_pending_conv_state(0, [2], mx.full((1, 2, 4), 5, dtype=mx.float32))
        inner = SimpleNamespace(
            conv_kernel_size=3,
            conv1d=SimpleNamespace(weight=mx.ones((4, 3), dtype=mx.float32)),
        )

        # Act
        result = GDNLazyKernels(
            conv_kernel=_RaisingKernel(),
            conv_prefill_kernel=prefill_kernel,
        ).try_conv_prefill(
            mx.zeros((1, 5, 4), dtype=mx.float32),
            inner,
            cache,
            0,
            [0, 1],
            [0, 2, 5],
        )

        # Assert
        assert result is not None
        assert cache.pending_conv_slot_ids[0] == [0, 1]
        pending_state = cache.pending_conv_states[0]
        assert pending_state is not None
        mx.eval(cache.conv_states[0], pending_state)
        expected_state = np.array(initial_state)
        expected_state[2] = 5
        np.testing.assert_array_equal(np.array(cache.conv_states[0]), expected_state)
        np.testing.assert_array_equal(np.array(pending_state), np.full((2, 2, 4), 9))

    @pytest.mark.parametrize("cu_seqlens", [[0, 4, 3, 5], [0, 0, 3, 5]])
    def test_rejects_ineligible_or_inconsistent_cu_seqlens(
        self, cu_seqlens: list[int]
    ) -> None:
        # Arrange
        cache = _make_state_cache(max_seqs=2, conv_kernel_dim=3, conv_dim=4)
        inner = SimpleNamespace(
            conv_kernel_size=3,
            conv1d=SimpleNamespace(weight=mx.ones((4, 3), dtype=mx.float32)),
        )

        # Act
        result = GDNLazyKernels(
            conv_kernel=_RaisingKernel(),
            conv_prefill_kernel=_RaisingKernel(),
        ).try_conv_prefill(
            mx.zeros((1, 5, 4), dtype=mx.float32),
            inner,
            cache,
            0,
            [0, 1, 2],
            cu_seqlens,
        )

        # Assert
        assert result is None


class TestGDNPrecision:
    @pytest.mark.parametrize(
        "dtype,boundary_values",
        [
            (mx.float16, False),
            (mx.bfloat16, False),
            (mx.float32, False),
            (mx.float16, True),
        ],
        ids=["fp16", "bf16", "fp32", "fp16-boundaries"],
    )
    @pytest.mark.parametrize("prefill", [False, True])
    def test_conv_matches_native_activation_rounding(
        self, dtype: mx.Dtype, boundary_values: bool, prefill: bool
    ) -> None:
        mx.random.seed(314)
        channels, tokens = (3 if boundary_values else 8), (2 if prefill else 1)
        cache = _make_state_cache(
            max_seqs=1, conv_kernel_dim=4, conv_dim=channels, dtype=dtype
        )
        conv = nn.Conv1d(channels, channels, 4, groups=channels, bias=False)
        conv.weight = mx.random.normal(conv.weight.shape).astype(dtype)
        cache.conv_states[0] = mx.random.normal(cache.conv_states[0].shape).astype(
            dtype
        )
        x = mx.random.normal((1, tokens, channels)).astype(dtype)
        if boundary_values:
            # Exact accumulators -70016, +70016 and -20 exercise FP16
            # convolution overflow and sigmoid underflow in the MLX reference.
            conv.weight = mx.zeros_like(conv.weight)
            conv.weight[:, -1, 0] = 2
            cache.conv_states[0] = mx.zeros_like(cache.conv_states[0])
            x = mx.broadcast_to(mx.array([-35008, 35008, -10], dtype=dtype), x.shape)
        inner = SimpleNamespace(conv_kernel_size=4, conv1d=conv)
        expected = nn.silu(conv(mx.concatenate([cache.conv_states[0], x], axis=1)))
        mx.eval(expected)
        kernels = GDNLazyKernels()
        if prefill:
            actual = kernels.try_conv_prefill(x, inner, cache, 0, [0], [0, tokens])
        else:
            actual = kernels.try_conv_decode(x, inner, cache, 0, [0])
        assert actual is not None
        assert actual.dtype == dtype
        got = np.array(actual.astype(mx.float32))
        ref = np.array(expected.astype(mx.float32))
        np.testing.assert_array_equal(got, ref)
        if boundary_values:
            assert np.isnan(got[..., 0]).all()
            assert (got[..., 1] == np.inf).all()
            assert (got[..., 2] == 0).all() and np.signbit(got[..., 2]).all()
            assert np.signbit(ref[..., 2]).all()

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_decay_gate_stays_fp32(self, dtype: mx.Dtype) -> None:
        inner = SimpleNamespace(
            head_k_dim=32,
            num_k_heads=1,
            num_v_heads=1,
            A_log=mx.zeros((1,)),
            dt_bias=mx.zeros((1,)),
        )
        wrapper = GDNPagedAttentionWrapper(inner, 0, 0, _make_state_cache(dtype=dtype))
        a = mx.full((1, 1, 1), -9.25, dtype=dtype)
        g, beta = wrapper._compute_gates(a, mx.zeros_like(a))
        assert g.dtype == mx.float32 and beta.dtype == mx.float32
        assert g.item() < 1.0
        assert g.astype(dtype).item() == 1.0  # half precision loses this decay


class TestLazyDecodeFallbacks:
    def test_falls_back_for_multi_token_requests(self) -> None:
        # Arrange
        cache = _make_state_cache()
        conv_state = mx.ones_like(cache.conv_states[0])
        cache.conv_states[0] = conv_state
        kernels = GDNLazyKernels(conv_kernel=_RaisingKernel())

        # Act
        result = kernels.try_conv_decode(
            mx.zeros((1, 3, cache.conv_dim), dtype=mx.float32),
            SimpleNamespace(
                conv_kernel_size=(cache.conv_states[0].shape[1] + 1),
                conv1d=_RaisingKernel(),
            ),
            cache,
            0,
            [0, 1],
        )

        # Assert
        assert result is None
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0]), np.array(conv_state)
        )


class TestNativeGDNStateScatter:
    """The in-place row scatter that replaces MLX's whole-pool copy."""

    @staticmethod
    def _scatter_fn() -> Any:
        return _get_native_ops_or_skip().gdn_state_scatter

    @pytest.mark.parametrize(
        ("shape", "dtype", "slots"),
        [
            ((8, 3, 4), mx.float32, [0, 5, 2]),
            ((8, 1, 4, 32), mx.float32, [7, 1]),
            ((8, 3, 4), mx.float16, [3]),
            ((8, 3, 4), mx.bfloat16, [6, 0]),
            ((16, 2, 6144), mx.float32, [15, 4, 9]),
            # row lengths not divisible by 4 take the scalar kernel
            ((8, 3), mx.float32, [0, 5]),
            ((8, 7), mx.float16, [2]),
            ((8, 5, 3), mx.bfloat16, [6, 1]),
        ],
    )
    def test_matches_mlx_indexed_assignment(
        self, shape: tuple[int, ...], dtype: mx.Dtype, slots: list[int]
    ) -> None:
        scatter = self._scatter_fn()
        rng = np.random.default_rng(0)
        pool_np = rng.standard_normal(shape).astype(np.float32)
        rows_np = rng.standard_normal((len(slots), *shape[1:])).astype(np.float32)
        ids = mx.array(slots, dtype=mx.int32)

        reference = mx.array(pool_np).astype(dtype)
        reference[ids] = mx.array(rows_np).astype(dtype)
        mx.eval(reference)

        pool = mx.array(pool_np).astype(dtype)
        mx.eval(pool)
        out = scatter(pool, mx.array(rows_np).astype(dtype), ids)
        mx.eval(out)

        np.testing.assert_array_equal(
            np.array(out.astype(mx.float32)), np.array(reference.astype(mx.float32))
        )

    def test_writes_through_the_original_buffer(self) -> None:
        # The output aliases the pool buffer -- that is what avoids the copy,
        # and what makes the caller's rebind mandatory.
        scatter = self._scatter_fn()
        pool = mx.zeros((4, 2, 2), dtype=mx.float32)
        mx.eval(pool)
        out = scatter(
            pool, mx.ones((1, 2, 2), dtype=mx.float32), mx.array([2], mx.int32)
        )
        mx.eval(out)
        np.testing.assert_array_equal(np.array(pool[2]), 1.0)

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
    @pytest.mark.parametrize("width", [5, 12])
    def test_paged_scatter_preserves_padding_and_untouched_slots(
        self, dtype, width
    ) -> None:
        ops = _get_native_ops_or_skip()
        page_stride = 4 * width
        backing = mx.full((2 * page_stride,), 99, dtype=dtype)
        pool = ops.as_strided(backing, (2, 3, width), (page_stride, width, 1))
        slots = mx.array([4, 1, 5], dtype=mx.int32)
        values = mx.arange(3 * width).reshape(3, width).astype(dtype)

        updated = ops.gdn_state_scatter(pool, values, slots, paged=True)
        mx.eval(updated)

        expected = np.full(2 * page_stride, 99, dtype=np.float32)
        for row, slot in enumerate([4, 1, 5]):
            start = (slot // 3) * page_stride + (slot % 3) * width
            expected[start : start + width] = np.arange(row * width, (row + 1) * width)
        np.testing.assert_array_equal(np.array(backing.astype(mx.float32)), expected)

    @pytest.mark.parametrize("dtype", [mx.uint8, mx.int8, mx.float16, mx.float32])
    @pytest.mark.parametrize(("dst_offset", "src_offset"), [(1, 0), (0, 1), (3, 1)])
    @pytest.mark.parametrize("zero", [False, True])
    def test_unaligned_views_preserve_bytes_outside_the_write(
        self, dtype, dst_offset, src_offset, zero
    ) -> None:
        ops = _get_native_ops_or_skip()
        backing = mx.full((80,), 99, dtype=dtype)
        source = mx.arange(16).astype(dtype)
        pool = ops.as_strided(backing, (4, 8), (16, 1), offset=dst_offset)
        rows = ops.as_strided(source, (1, 8), (8, 1), offset=src_offset)

        updated = ops.gdn_state_scatter(pool, rows, mx.array([2]), zero=zero)
        mx.eval(updated)

        expected = np.full(80, 99, dtype=np.float32)
        expected[32 + dst_offset : 40 + dst_offset] = (
            0 if zero else np.arange(src_offset, src_offset + 8)
        )
        np.testing.assert_array_equal(np.array(backing.astype(mx.float32)), expected)

    def test_empty_update_leaves_the_pool_alone(self) -> None:
        scatter = self._scatter_fn()
        pool = mx.ones((4, 2, 2), dtype=mx.float32)
        mx.eval(pool)
        out = scatter(
            pool,
            mx.zeros((0, 2, 2), dtype=mx.float32),
            mx.array([], dtype=mx.int32),
        )
        mx.eval(out)
        np.testing.assert_array_equal(np.array(out), 1.0)

    def test_rejects_mismatched_inputs(self) -> None:
        scatter = self._scatter_fn()
        pool = mx.zeros((4, 2, 2), dtype=mx.float32)
        mx.eval(pool)
        with pytest.raises(RuntimeError, match="dtypes differ"):
            scatter(
                pool,
                mx.ones((1, 2, 2), dtype=mx.float16),
                mx.array([0], dtype=mx.int32),
            )
        with pytest.raises(RuntimeError, match="dst_ids must be int32"):
            scatter(
                pool,
                mx.ones((1, 2, 2), dtype=mx.float32),
                mx.array([0], dtype=mx.int64),
            )
        with pytest.raises(RuntimeError, match="one dst id per src row"):
            scatter(
                pool,
                mx.ones((2, 2, 2), dtype=mx.float32),
                mx.array([0], dtype=mx.int32),
            )
        with pytest.raises(TypeError):
            scatter(pool, mx.ones((1, 2, 2), dtype=mx.float32), [0])
        with pytest.raises(RuntimeError, match="row shape does not match"):
            scatter(
                pool,
                mx.ones((1, 3, 2), dtype=mx.float32),
                mx.array([0], dtype=mx.int32),
            )
        with pytest.raises(RuntimeError, match="row shape does not match"):
            scatter(
                pool,
                mx.array(1, dtype=mx.float32),
                mx.array([0], dtype=mx.int32),
            )

    def test_rejects_unsupported_pool_dtype(self) -> None:
        scatter = self._scatter_fn()
        with pytest.raises(RuntimeError, match="pool dtype must be"):
            scatter(
                mx.zeros((4, 2), dtype=mx.int32),
                mx.ones((1, 2), dtype=mx.int32),
                mx.array([0], dtype=mx.int32),
            )

    def test_materializes_noncontiguous_source_and_ids(self) -> None:
        scatter = self._scatter_fn()
        pool = mx.zeros((4, 2), dtype=mx.float32)
        rows = mx.arange(8, dtype=mx.float32).reshape(2, 4)[:, ::2]
        ids = mx.array([0, 3, 1, 3], dtype=mx.int32)[::2]

        updated = scatter(pool, rows, ids)
        mx.eval(updated)

        np.testing.assert_array_equal(np.array(updated[:2]), [[0.0, 2.0], [4.0, 6.0]])

    def test_materializes_noncontiguous_pool(self) -> None:
        scatter = self._scatter_fn()
        base = mx.arange(8, dtype=mx.float32).reshape(2, 4)
        mx.eval(base)
        pool = base.T
        updated = scatter(
            pool,
            mx.array([[9.0, 10.0]], dtype=mx.float32),
            mx.array([1], dtype=mx.int32),
        )
        mx.eval(updated)

        np.testing.assert_array_equal(
            np.array(updated),
            [[0.0, 4.0], [9.0, 10.0], [2.0, 6.0], [3.0, 7.0]],
        )

    def test_converts_source_dtype_like_mlx_does(self) -> None:
        # MLX's indexed assignment converts the source implicitly, so callers
        # pass int literals into fp32 pools; the primitive demands an exact
        # match, so the cache helper must convert before dispatching.
        self._scatter_fn()  # skip when the primitive is unavailable
        cache = _make_state_cache(max_seqs=4, conv_kernel_dim=3, conv_dim=4)
        pool = cache.conv_states[0]
        rows = mx.full((1, 2, 4), 5)  # int32, unlike the fp32 pool
        assert rows.dtype != pool.dtype

        updated = cache._scatter_rows(pool, rows, mx.array([2], dtype=mx.int32))
        mx.eval(updated)

        np.testing.assert_array_equal(np.array(updated[2]), 5.0)
