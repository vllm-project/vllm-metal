# SPDX-License-Identifier: Apache-2.0
"""Focused regression tests for lazy GDN wrapper dispatch."""

from __future__ import annotations

from collections.abc import Iterator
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
from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper


@pytest.fixture(autouse=True)
def _reset_lazy_gdn_kernels() -> Iterator[None]:
    GDNLazyKernels.reset_shared_for_tests()
    yield
    GDNLazyKernels.reset_shared_for_tests()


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
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)

    def in_proj_qkv(self, x: mx.array) -> mx.array:
        return x

    def in_proj_z(self, x: mx.array) -> mx.array:
        return mx.zeros(
            (1, x.shape[1], self.num_v_heads * self.head_v_dim), dtype=x.dtype
        )

    def in_proj_b(self, x: mx.array) -> mx.array:
        return mx.zeros((1, x.shape[1], self.num_v_heads), dtype=x.dtype)

    def in_proj_a(self, x: mx.array) -> mx.array:
        return mx.zeros((1, x.shape[1], self.num_k_heads), dtype=x.dtype)

    def norm(self, out: mx.array, z: mx.array) -> mx.array:
        return out

    def out_proj(self, out: mx.array) -> mx.array:
        return out


class _TinyQwen3NextGDNInner(_TinyGDNInner):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkvz = object()


class _TinyExpandedValueGDNInner(_TinyGDNInner):
    num_v_heads = 2
    head_v_dim = 4
    value_dim = 8
    conv_dim = 72

    def in_proj_a(self, x: mx.array) -> mx.array:
        return mx.zeros((1, x.shape[1], self.num_v_heads), dtype=x.dtype)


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


class TestGDNPagedAttentionWrapperLazyKernels:
    @pytest.mark.parametrize(
        ("layer", "value_heads", "prefill_len", "deferred"),
        [
            pytest.param(GatedDeltaNet, 1, 1, True, id="compact-single-token"),
            pytest.param(GatedDeltaNet, 2, 3, False, id="expanded"),
            pytest.param(Qwen3NextGatedDeltaNet, 2, 3, True, id="combined"),
        ],
    )
    def test_mixed_step_matches_independent_requests(
        self,
        layer: type[GatedDeltaNet] | type[Qwen3NextGatedDeltaNet],
        value_heads: int,
        prefill_len: int,
        deferred: bool,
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
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        first, second = ArraysCache(size=2), ArraysCache(size=2)
        prompt = mx.random.normal((1, 1, args.hidden_size))
        decode = mx.random.normal((1, 1, args.hidden_size))
        prefill = mx.random.normal((1, prefill_len, args.hidden_size))
        inner(prompt, cache=first)
        expected = mx.concatenate(
            [inner(decode, cache=first), inner(prefill, cache=second)], axis=1
        )

        def run(
            x: mx.array, slots: list[int], cu: list[int], num_decode: int
        ) -> mx.array:
            set_context(
                PagedAttentionContext(
                    slot_mapping=[],
                    cu_seqlens=cu,
                    state_group_slot_mappings=(slots,),
                    num_decode_requests=num_decode,
                )
            )
            try:
                return wrapper(x)
            finally:
                clear_context()

        run(prompt, [2], [0, 1], 0)
        assert cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        actual = run(
            mx.concatenate([decode, prefill], axis=1),
            [2, 0],
            [0, 1, 1 + prefill_len],
            1,
        )
        assert cache.pending_conv_state(0, [2, 0]) is not None
        assert cache.has_pending_recurrent_state(0) is deferred
        cache.apply_pending_states()
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-5)
        for slot, ref in ((2, first), (0, second)):
            for pool, state in (
                (cache.conv_states, ref[0]),
                (cache.recurrent_states, ref[1]),
            ):
                np.testing.assert_allclose(
                    np.array(pool[0][slot]), np.array(state[0]), atol=1e-5
                )

    def test_expanded_separate_projection_uses_fp32_prefill_and_wider_decode(
        self,
    ) -> None:
        # Arrange
        inner = _TinyExpandedValueGDNInner()
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )

        # Act / Assert
        assert wrapper._recurrent_decode_threadgroup_dv() == 8
        dtype = wrapper._recurrent_prefill_compute_dtype()
        assert dtype is not None and dtype == mx.float32

    def test_compact_and_combined_projection_keep_default_decode_threadgroup(
        self,
    ) -> None:
        # Arrange
        compact_inner = _TinyGDNInner()
        compact_cache = _make_state_cache(compact_inner)
        combined_inner = _TinyQwen3NextGDNInner()
        combined_inner.num_v_heads = 2
        combined_cache = _make_state_cache(combined_inner)

        # Act
        compact = GDNPagedAttentionWrapper(
            compact_inner, layer_idx=0, cache_idx=0, state_cache=compact_cache
        )
        combined = GDNPagedAttentionWrapper(
            combined_inner, layer_idx=0, cache_idx=0, state_cache=combined_cache
        )

        # Assert
        assert compact._recurrent_decode_threadgroup_dv() == 4
        assert combined._recurrent_decode_threadgroup_dv() == 4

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
        pending_state = cache.pending_conv_state(0, [0, 1])
        assert pending_state is not None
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
        pending_state = cache.pending_conv_state(0, [0, 1])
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
    def test_rejects_key_head_dim_the_recurrent_kernels_cannot_run(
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

    def test_raises_when_no_recurrent_kernel_accepts_the_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        monkeypatch.setattr(mx.metal, "is_available", lambda: False)
        inner = _TinyGDNInner()
        cache = _make_state_cache(inner)
        wrapper = GDNPagedAttentionWrapper(
            inner, layer_idx=0, cache_idx=0, state_cache=cache
        )
        set_context(
            PagedAttentionContext(
                slot_mapping=[0],
                cu_seqlens=[0, 1],
                state_group_slot_mappings=([0],),
                num_decode_requests=1,
            )
        )

        # Act / Assert
        try:
            with pytest.raises(RuntimeError, match="No Metal recurrent kernel"):
                wrapper(mx.ones((1, 1, inner.conv_dim), dtype=mx.float32))
        finally:
            clear_context()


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
