# SPDX-License-Identifier: Apache-2.0
"""Focused regression tests for lazy GDN wrapper dispatch."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
from mlx_lm.models.qwen3_next import Qwen3NextGatedDeltaNet

import vllm_metal.attention.impls.linear as attention_linear
from tests.stub_runner import make_state_cache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.gdn_spec import apply_spec_decode_acceptance
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper


class _LastTokenConv1D:
    def __init__(self, conv_dim: int) -> None:
        self.weight = mx.broadcast_to(mx.array([0.0, 1.0]), (conv_dim, 2))

    def __call__(self, x: mx.array) -> mx.array:
        return x[:, -1:, :]


class _TinyGDNInner:
    num_k_heads = 1
    num_v_heads = 1
    head_k_dim = 32
    head_v_dim = 4
    key_dim = 32
    conv_dim = 68
    conv_kernel_size = 2

    def __init__(self) -> None:
        self.conv1d = _LastTokenConv1D(self.conv_dim)


class _TinyQwen3NextGDNInner(_TinyGDNInner):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkvz = object()


_NUM_SLOTS = 3


def _make_state_cache(
    inner: _TinyGDNInner | GatedDeltaNet | Qwen3NextGatedDeltaNet,
) -> PagedStateCache:
    return make_state_cache(
        num_layers=1,
        max_seqs=_NUM_SLOTS,
        conv_kernel_dim=inner.conv_kernel_size,
        conv_dim=inner.conv_dim,
        num_v_heads=inner.num_v_heads,
        value_head_dim=inner.head_v_dim,
        key_head_dim=inner.head_k_dim,
        dtype=mx.float32,
    )


def _run_step(
    wrapper: GDNPagedAttentionWrapper,
    x: mx.array,
    slots: list[int],
    cu_seqlens: list[int],
    num_decode_requests: int,
) -> mx.array:
    set_context(
        PagedAttentionContext(
            slot_mapping=[],
            cu_seqlens=cu_seqlens,
            state_group_slot_mappings=(slots,),
            num_decode_requests=num_decode_requests,
        )
    )
    try:
        return wrapper(x)
    finally:
        clear_context()


class TestGDNPagedAttentionWrapperLazyKernels:
    @pytest.mark.parametrize(
        ("layer", "value_heads", "prefill_len", "dtype"),
        [
            pytest.param(GatedDeltaNet, 1, 1, mx.float32, id="compact-single-token"),
            pytest.param(GatedDeltaNet, 2, 3, mx.float32, id="expanded"),
            pytest.param(Qwen3NextGatedDeltaNet, 2, 3, mx.float32, id="combined"),
            pytest.param(GatedDeltaNet, 1, 3, mx.bfloat16, id="compact-bf16"),
            pytest.param(GatedDeltaNet, 2, 3, mx.bfloat16, id="expanded-bf16"),
        ],
    )
    def test_mixed_step_matches_independent_requests(
        self,
        layer: type[GatedDeltaNet] | type[Qwen3NextGatedDeltaNet],
        value_heads: int,
        prefill_len: int,
        dtype: mx.Dtype,
    ) -> None:
        """Match mlx_lm for a continuing request and a new one in noncontiguous slots."""
        mx.random.seed(0)
        args = TextModelArgs(
            hidden_size=32,
            linear_num_key_heads=1,
            linear_num_value_heads=value_heads,
            linear_key_head_dim=32,
            linear_value_head_dim=8,
        )
        inner = layer(args)
        inner.set_dtype(dtype)
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        first, second = ArraysCache(size=2), ArraysCache(size=2)
        for reference in (first, second):  # fp32 like the pool, whatever the layer
            reference[0] = mx.zeros((1, inner.conv_kernel_size - 1, inner.conv_dim))
        prompt = mx.random.normal((1, 1, args.hidden_size), dtype)
        decode = mx.random.normal((1, 1, args.hidden_size), dtype)
        prefill = mx.random.normal((1, prefill_len, args.hidden_size), dtype)
        inner(prompt, cache=first)
        expected = mx.concatenate(
            [inner(decode, cache=first), inner(prefill, cache=second)], axis=1
        )

        _run_step(wrapper, prompt, [2], [0, 1], 0)
        assert cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        actual = _run_step(
            wrapper,
            mx.concatenate([decode, prefill], axis=1),
            [2, 0],
            [0, 1, 1 + prefill_len],
            1,
        )
        assert cache.pending_conv_slot_ids[0] == [2, 0]
        assert cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        cache.apply_pending_states()
        assert actual.dtype == dtype
        np.testing.assert_allclose(
            np.array(actual.astype(mx.float32)),
            np.array(expected),
            atol=1e-5 if dtype == mx.float32 else 1e-2,
        )
        for slot, ref in ((2, first), (0, second)):
            for pool, state in (
                (cache.conv_states, ref[0]),
                (cache.recurrent_states, ref[1]),
            ):
                np.testing.assert_allclose(
                    np.array(pool[0][slot]), np.array(state[0]), atol=1e-5
                )

    def test_rejected_draft_leaves_no_trace_in_the_state(self) -> None:
        mx.random.seed(0)
        args = TextModelArgs(
            hidden_size=32,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=8,
        )
        inner = GatedDeltaNet(args)
        inner.A_log = mx.full(inner.A_log.shape, -2.0)  # decay slowly
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        prompt = mx.random.normal((1, 4, args.hidden_size))
        verified = mx.random.normal((1, 3, args.hidden_size))
        reference = ArraysCache(size=2)
        inner(prompt, cache=reference)
        inner(verified[:, :2], cache=reference)

        _run_step(wrapper, prompt, [1], [0, 4], 0)
        _run_step(wrapper, verified, [1], [0, 3], 1)
        apply_spec_decode_acceptance(cache, [2])
        cache.apply_pending_states()

        for pool, state in (
            (cache.conv_states, reference[0]),
            (cache.recurrent_states, reference[1]),
        ):
            np.testing.assert_allclose(
                np.array(pool[0][1]), np.array(state[0]), atol=1e-5
            )

    def test_multi_request_prefill_separate_projection_keeps_conv_state_lazy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        inner = _TinyGDNInner()
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )
        eval_args: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            attention_linear.mx,
            "eval",
            lambda *args: eval_args.append(args),
        )
        state = attention_linear._GDNForwardState(
            x=mx.zeros((1, 4, inner.conv_dim), dtype=mx.float32),
            cu_seqlens=[0, 2, 4],
            num_requests=2,
            total_tokens=4,
            slot_ids=[0, 1],
            num_decode_requests=0,
        )

        # Act
        wrapper._run_conv(mx.ones((1, 4, inner.conv_dim), dtype=mx.float32), state)

        # Assert
        assert cache.pending_conv_slot_ids[0] == [0, 1]
        assert cache.has_pending_conv_state(0)
        assert not eval_args

    def test_eager_conv_prefill_fallback_defers_compact_state(self) -> None:
        # Arrange
        inner = _TinyGDNInner()
        cache = _make_state_cache(inner)
        cache.set_pending_conv_state(
            0, [2], mx.full((1, inner.conv_kernel_size - 1, inner.conv_dim), 5)
        )
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )
        state = attention_linear._GDNForwardState(
            x=mx.zeros((1, 4, inner.conv_dim), dtype=mx.float32),
            cu_seqlens=[0, 2, 4],
            num_requests=2,
            total_tokens=4,
            slot_ids=[0, 1],
            num_decode_requests=0,
        )

        # Act
        result = wrapper._run_conv(
            mx.ones((1, 4, inner.conv_dim), dtype=mx.float32), state
        )

        # Assert
        assert result.shape[-1] == inner.conv_dim
        assert cache.pending_conv_slot_ids[0] == [0, 1]
        pending_state = cache.pending_conv_states[0]
        assert pending_state is not None
        mx.eval(cache.conv_states[0], pending_state)
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0][2]),
            np.full((inner.conv_kernel_size - 1, inner.conv_dim), 5, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.array(cache.conv_states[0][:2]),
            np.zeros((2, inner.conv_kernel_size - 1, inner.conv_dim), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.array(pending_state),
            np.ones((2, inner.conv_kernel_size - 1, inner.conv_dim), dtype=np.float32),
        )

    def test_multi_request_prefill_qwen3_next_style_keeps_conv_state_lazy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        inner = _TinyQwen3NextGDNInner()
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )
        eval_args: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            attention_linear.mx,
            "eval",
            lambda *args: eval_args.append(args),
        )
        state = attention_linear._GDNForwardState(
            x=mx.zeros((1, 4, inner.conv_dim), dtype=mx.float32),
            cu_seqlens=[0, 2, 4],
            num_requests=2,
            total_tokens=4,
            slot_ids=[0, 1],
            num_decode_requests=0,
        )

        # Act
        wrapper._run_conv(mx.ones((1, 4, inner.conv_dim), dtype=mx.float32), state)

        # Assert
        assert eval_args == []

    @pytest.mark.parametrize(
        ("slots", "error"),
        [
            (None, "state_slot_mapping"),
            ([0], "one slot per request"),
            ([1, 1], "unique slots"),
            ([0, _NUM_SLOTS], "out-of-range slot mapping"),
        ],
    )
    def test_rejects_invalid_state_slots(
        self, slots: list[int] | None, error: str
    ) -> None:
        inner = _TinyGDNInner()
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=_make_state_cache(inner)
        )
        set_context(
            PagedAttentionContext(
                slot_mapping=[0, 1],
                cu_seqlens=[0, 1, 2],
                state_slot_mapping=slots,
            )
        )
        try:
            with pytest.raises(RuntimeError, match=error):
                wrapper(mx.ones((1, 2, inner.conv_dim), dtype=mx.float32))
        finally:
            clear_context()

    @pytest.mark.parametrize("head_k_dim", [16, 48, 288])
    def test_rejects_key_head_dim_the_recurrent_scan_cannot_run(
        self, head_k_dim: int
    ) -> None:
        # Arrange
        inner = _TinyGDNInner()
        inner.head_k_dim = head_k_dim

        # Act / Assert
        with pytest.raises(ValueError, match=f"key head dim {head_k_dim}"):
            GDNPagedAttentionWrapper(
                inner, layer_idx=0, cache_idx=0, state_cache=_make_state_cache(inner)
            )


class TestSplitAndNormalize:
    @pytest.mark.parametrize(
        "dtype,rtol",
        [
            (mx.float32, 1e-4),
            (mx.float16, 2e-3),
            (mx.bfloat16, 1e-2),
        ],
    )
    def test_q_k_norm_matches_l2norm_with_eps_on_the_sum_of_squares(
        self, dtype: mx.Dtype, rtol: float
    ) -> None:
        inner = _TinyGDNInner()
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )
        state = attention_linear._GDNForwardState(
            x=mx.zeros((1, 2, inner.conv_dim), dtype=dtype),
            cu_seqlens=[0, 2],
            num_requests=1,
            total_tokens=2,
            slot_ids=[0],
            num_decode_requests=0,
        )
        # Elements of 1e-3 put sum(x^2) near the 1e-6 eps, where adding it to
        # the mean instead of the sum changes the result by tens of percent.
        packed = np.random.default_rng(0).normal(size=(1, 2, inner.conv_dim))
        inputs = mx.array((packed * 1e-3).astype(np.float32)).astype(dtype)
        reference = np.array(inputs.astype(mx.float32), dtype=np.float64)

        q, k, _ = wrapper._split_and_normalize(inputs, state)
        mx.eval(q, k)

        def l2norm(x: np.ndarray) -> np.ndarray:
            return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + 1e-6)

        heads = (1, 2, inner.num_k_heads, inner.head_k_dim)
        q_in = reference[..., : inner.key_dim].reshape(heads)
        k_in = reference[..., inner.key_dim : 2 * inner.key_dim].reshape(heads)
        inv_scale = inner.head_k_dim**-0.5
        q_out = np.array(q.astype(mx.float32))
        k_out = np.array(k.astype(mx.float32))
        np.testing.assert_allclose(q_out, inv_scale * l2norm(q_in), rtol=rtol)
        np.testing.assert_allclose(k_out, l2norm(k_in), rtol=rtol)
