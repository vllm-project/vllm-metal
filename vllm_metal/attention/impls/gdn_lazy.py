# SPDX-License-Identifier: Apache-2.0
"""Lazy Gated DeltaNet kernels for MLX/Metal execution."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, ClassVar

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.impls.packed_conv import packed_conv, packed_conv_kernel
from vllm_metal.metal import _read_v2_metal_source, get_ops

_GDN_RECURRENT_DECODE_V2_SOURCE = _read_v2_metal_source("gdn_recurrent_decode.metal")
_GDN_RECURRENT_PREFILL_V2_SOURCE = _read_v2_metal_source("gdn_recurrent_prefill.metal")
_RECURRENT_SIMDGROUP_WIDTH = 32
_RECURRENT_MAX_KEY_HEAD_DIM = 256
_RECURRENT_PREFILL_THREADGROUP_DV = 4
_RECURRENT_PREFILL_PACKED_THREADGROUP_DV = 2
# The packed prefill kernel gives each lane Dk/4 state elements and packs
# 32/4 value rows per SIMD-group, so it needs Dk == 128 and Dv % 8 == 0.
_RECURRENT_PREFILL_PACKED_KEY_HEAD_DIM = 128
_RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP = 8


def supports_recurrent_key_head_dim(key_head_dim: int) -> bool:
    """Return whether the recurrent kernels can run this key head size.

    Each kernel spreads Dk across one SIMD group with a fixed-size per-thread
    register array, so Dk must be a positive multiple of the SIMD width.
    """
    return (
        0 < key_head_dim <= _RECURRENT_MAX_KEY_HEAD_DIM
        and key_head_dim % _RECURRENT_SIMDGROUP_WIDTH == 0
    )


@dataclass(frozen=True)
class GDNRecurrentRequest:
    """Common inputs for one lazy GDN recurrent kernel attempt."""

    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    state_cache: PagedStateCache
    cache_idx: int
    slot_ids: list[int]
    output_dtype: mx.Dtype

    @property
    def total_tokens(self) -> int:
        return self.q.shape[1]

    @property
    def num_key_heads(self) -> int:
        return self.q.shape[2]

    @property
    def num_value_heads(self) -> int:
        return self.v.shape[2]

    @property
    def key_head_dim(self) -> int:
        return self.q.shape[3]

    @property
    def value_head_dim(self) -> int:
        return self.v.shape[3]


@dataclass(frozen=True)
class GDNRecurrentDecodeRequest(GDNRecurrentRequest):
    """Inputs for one lazy GDN recurrent decode attempt."""

    threadgroup_dv: int = 4
    # Return the new state as a pending compact update and leave the pool
    # untouched. Spec-decode acceptance re-scans need the pool's depth-0 state.
    defer_state_update: bool = False


@dataclass(frozen=True)
class GDNRecurrentPrefillRequest(GDNRecurrentRequest):
    """Inputs for one lazy GDN recurrent prefill-containing attempt."""

    cu_seqlens: list[int]
    compute_dtype: mx.Dtype | None = None
    defer_state_scatter: bool = False


def _decodes_in_place(request: GDNRecurrentDecodeRequest) -> bool:
    """Whether the native kernel can take these inputs without a lossy cast.

    It reads q, k, v and beta in one dtype and writes y in it. The decay gate
    may stay fp32, since a half-precision gate can round a decay to one. Other
    mixes keep the compact kernel, which types every input separately.
    """
    dtype = request.q.dtype
    return (
        not request.defer_state_update
        and request.k.dtype == dtype
        and request.v.dtype == dtype
        and request.beta.dtype == dtype
        and request.output_dtype == dtype
        and request.g.dtype in (dtype, mx.float32)
    )


class GDNLazyKernels:
    """Owner for lazy GDN fast-path policy and kernels.

    Decode convolution uses the shared Metal shader through an in-place MLX
    Primitive. Deferred convolution history is flushed to its paged slot before
    decoding. Prefill and recurrent operations retain their compact updates.
    """

    _shared: ClassVar[GDNLazyKernels | None] = None
    _shared_lock: ClassVar[Lock] = Lock()

    def __init__(
        self,
        *,
        conv_kernel: Any | None = None,
        conv_prefill_kernel: Any | None = None,
        recurrent_decode_kernel: Any | None = None,
        recurrent_prefill_kernel: Any | None = None,
    ) -> None:
        if conv_kernel is None:
            conv_kernel = get_ops().gdn_conv1d_update
        self._conv_kernel = conv_kernel
        if conv_prefill_kernel is None:
            conv_prefill_kernel = packed_conv_kernel()
        self._conv_prefill_kernel = conv_prefill_kernel
        self._recurrent_decode_kernel = (
            recurrent_decode_kernel
            if recurrent_decode_kernel is not None
            else self._make_kernel(
                "gdn_recurrent_decode_v2",
                [
                    "q",
                    "k",
                    "v",
                    "g",
                    "beta",
                    "state_in",
                    "slot_mapping",
                    "num_requests",
                ],
                ["y", "state_out"],
                _GDN_RECURRENT_DECODE_V2_SOURCE,
            )
        )
        self._recurrent_prefill_kernel = (
            recurrent_prefill_kernel
            if recurrent_prefill_kernel is not None
            else self._make_kernel(
                "gdn_recurrent_prefill_v2",
                [
                    "q",
                    "k",
                    "v",
                    "g",
                    "beta",
                    "state_in",
                    "cu_seqlens",
                    "slot_mapping",
                    "num_requests",
                ],
                ["y", "state_out"],
                _GDN_RECURRENT_PREFILL_V2_SOURCE,
            )
        )

    @classmethod
    def shared(cls) -> GDNLazyKernels:
        """Get the process-level lazy GDN kernel owner."""
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    @classmethod
    def reset_shared_for_tests(cls) -> None:
        """Reset the shared lazy GDN kernel owner for tests."""
        with cls._shared_lock:
            cls._shared = None

    @staticmethod
    def _make_kernel(
        name: str,
        input_names: list[str],
        output_names: list[str],
        source: str,
    ) -> Any:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            source=source,
            ensure_row_contiguous=False,
        )

        def run(*, inputs, **kwargs):
            inputs = [
                mx.contiguous(value)
                if isinstance(value, mx.array)
                and key not in ("state_in", "conv_state_in")
                else value
                for key, value in zip(input_names, inputs, strict=True)
            ]
            return kernel(inputs=inputs, **kwargs)

        return run

    def try_conv_decode(
        self,
        mixed_qkv: mx.array,
        inner: Any,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: list[int],
    ) -> mx.array | None:
        """Run the lazy GDN conv decode fast path, or return None."""
        num_requests = len(slot_ids)
        total_tokens = mixed_qkv.shape[1]
        if total_tokens != num_requests:
            return None

        conv_dim = state_cache.conv_dim
        state_cache.require_allocated_slots(slot_ids)
        state_cache.apply_pending_conv_state(cache_idx)
        pool = state_cache.conv_states[cache_idx]
        weight = inner.conv1d.weight.reshape(conv_dim, inner.conv_kernel_size)
        dtype = mx.result_type(mixed_qkv, pool, weight)
        out, updated = self._conv_kernel(
            mixed_qkv.reshape(num_requests, conv_dim).astype(dtype),
            pool,
            weight.astype(dtype),
            mx.array(slot_ids, dtype=mx.int32),
        )
        state_cache.store_conv_state(cache_idx, updated)
        return out.reshape(1, total_tokens, conv_dim)

    def try_conv_prefill(
        self,
        mixed_qkv: mx.array,
        inner: Any,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: list[int],
        cu_seqlens: list[int],
    ) -> mx.array | None:
        """Run the lazy GDN conv prefill-containing fast path, or return None."""
        num_requests = len(slot_ids)
        total_tokens = mixed_qkv.shape[1]
        prefill_batch = (
            total_tokens > num_requests
            and len(cu_seqlens) == num_requests + 1
            and cu_seqlens[0] == 0
            and cu_seqlens[-1] == total_tokens
            and all(cu_seqlens[i + 1] > cu_seqlens[i] for i in range(num_requests))
        )
        if not prefill_batch:
            return None

        if state_cache.has_pending_conv_state(cache_idx):
            state_cache.apply_pending_conv_state(cache_idx)
        conv_out, updates = packed_conv(
            self._conv_prefill_kernel,
            mixed_qkv,
            state_cache.conv_states[cache_idx],
            inner.conv1d.weight,
            cu_seqlens,
            mx.array(slot_ids, dtype=mx.int32),
            gated=False,
        )
        state_cache.set_pending_conv_state(cache_idx, slot_ids, updates)
        return conv_out

    def try_recurrent_decode(
        self,
        request: GDNRecurrentDecodeRequest,
    ) -> mx.array | None:
        """Run the lazy GDN recurrent decode fast path, or return None."""
        total_tokens = request.total_tokens
        n_hk = request.num_key_heads
        n_hv = request.num_value_heads
        d_k = request.key_head_dim
        d_v = request.value_head_dim
        num_requests = len(request.slot_ids)
        if total_tokens != num_requests or not supports_recurrent_key_head_dim(d_k):
            return None

        state_cache = request.state_cache
        if _decodes_in_place(request):
            return self._recurrent_decode_in_place(request)
        state_view = state_cache.recurrent_state_for_decode(
            request.cache_idx, request.slot_ids
        )
        state_in = state_view.state
        state_slot_ids_arr = state_view.state_slot_ids

        kernel_inputs = [
            request.q.reshape(total_tokens, n_hk, d_k),
            request.k.reshape(total_tokens, n_hk, d_k),
            request.v.reshape(total_tokens, n_hv, d_v),
            request.g.reshape(total_tokens, n_hv),
            request.beta.reshape(total_tokens, n_hv),
            state_in,
            state_slot_ids_arr,
            num_requests,
        ]
        template = [
            ("T", request.output_dtype),
            ("StT", state_in.dtype),
            ("Dk", d_k),
            ("Dv", d_v),
            ("Hk", n_hk),
            ("Hv", n_hv),
        ]
        y_out, state_updates = self._recurrent_decode_kernel(
            inputs=kernel_inputs,
            template=template,
            grid=(_RECURRENT_SIMDGROUP_WIDTH, d_v, num_requests * n_hv),
            threadgroup=(_RECURRENT_SIMDGROUP_WIDTH, request.threadgroup_dv, 1),
            output_shapes=[(total_tokens, n_hv, d_v), (num_requests, n_hv, d_v, d_k)],
            output_dtypes=[request.output_dtype, state_in.dtype],
        )
        # Park the compact update instead of scattering it into the stable
        # pool: a spec-decode acceptance re-scan still needs the pool's
        # depth-0 state.
        #
        # ``recurrent_state_for_decode`` above already drained any pending
        # update whose slot order did not match, so the only pending state
        # that can still be live here is this layer's own previous step —
        # which ``state_updates`` supersedes.  Clear it rather than letting
        # ``set_pending_recurrent_state`` scatter that stale slab first.
        state_cache.clear_pending_recurrent_state(request.cache_idx)
        state_cache.set_pending_recurrent_state(
            request.cache_idx, request.slot_ids, state_updates
        )
        return y_out

    def _recurrent_decode_in_place(
        self, request: GDNRecurrentDecodeRequest
    ) -> mx.array:
        """Decode against the pool slots themselves, as upstream does on CUDA.

        The pool is current after every step, so prefix-caching checkpoints
        and KV connector saves need no per-step publish of this layer.
        """
        state_cache = request.state_cache
        num_requests = len(request.slot_ids)
        # The kernel writes each slot from its own threads: slots must be
        # distinct, which AlignStateManager.step_slot_ids guarantees.
        state_cache.require_allocated_slots(request.slot_ids)
        # A prefill or spec-decode step may have parked this layer's state.
        state_cache.apply_pending_recurrent_state(request.cache_idx)
        pool = state_cache.recurrent_states[request.cache_idx]
        y_out, pool = get_ops().gdn_recurrent_decode_update(
            request.q.reshape(num_requests, request.num_key_heads, -1),
            request.k.reshape(num_requests, request.num_key_heads, -1),
            request.v.reshape(num_requests, request.num_value_heads, -1),
            request.g.reshape(num_requests, -1),
            request.beta.reshape(num_requests, -1),
            pool,
            mx.array(request.slot_ids, dtype=mx.int32),
            request.threadgroup_dv,
        )
        state_cache.store_recurrent_state(request.cache_idx, pool)
        return y_out

    def try_recurrent_prefill(
        self,
        request: GDNRecurrentPrefillRequest,
    ) -> mx.array | None:
        """Run the lazy GDN recurrent prefill-containing fast path, or return None."""
        total_tokens = request.total_tokens
        n_hk = request.num_key_heads
        n_hv = request.num_value_heads
        d_k = request.key_head_dim
        d_v = request.value_head_dim
        num_requests = len(request.slot_ids)
        # Every segment may be one token long, including all of them.
        prefill_batch = (
            len(request.cu_seqlens) == num_requests + 1
            and request.cu_seqlens[0] == 0
            and request.cu_seqlens[-1] == total_tokens
            and all(
                request.cu_seqlens[i + 1] - request.cu_seqlens[i] >= 1
                for i in range(num_requests)
            )
        )
        if not prefill_batch or not supports_recurrent_key_head_dim(d_k):
            return None

        state_cache = request.state_cache
        if state_cache.has_pending_recurrent_state(request.cache_idx):
            state_cache.apply_pending_recurrent_state(request.cache_idx)
        state_in = state_cache.recurrent_states[request.cache_idx]
        slot_ids_arr = mx.array(request.slot_ids, dtype=mx.int32)
        cu_seqlens_arr = mx.array(request.cu_seqlens, dtype=mx.int32)
        kernel_dtype = request.compute_dtype or request.output_dtype
        state_dtype = state_in.dtype

        kernel_inputs = [
            request.q.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype),
            request.k.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype),
            request.v.reshape(total_tokens, n_hv, d_v).astype(kernel_dtype),
            request.g.reshape(total_tokens, n_hv),
            request.beta.reshape(total_tokens, n_hv).astype(kernel_dtype),
            state_in,
            cu_seqlens_arr,
            slot_ids_arr,
            num_requests,
        ]
        use_packed_prefill = (
            d_k == _RECURRENT_PREFILL_PACKED_KEY_HEAD_DIM
            and d_v % _RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP == 0
        )
        template = [
            ("T", kernel_dtype),
            ("StT", state_dtype),
            ("Dk", d_k),
            ("Dv", d_v),
            ("Hk", n_hk),
            ("Hv", n_hv),
            ("Packed", use_packed_prefill),
        ]
        if use_packed_prefill:
            grid = (
                _RECURRENT_SIMDGROUP_WIDTH,
                d_v // _RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP,
                num_requests * n_hv,
            )
            threadgroup = (
                _RECURRENT_SIMDGROUP_WIDTH,
                _RECURRENT_PREFILL_PACKED_THREADGROUP_DV,
                1,
            )
        else:
            grid = (_RECURRENT_SIMDGROUP_WIDTH, d_v, num_requests * n_hv)
            threadgroup = (
                _RECURRENT_SIMDGROUP_WIDTH,
                _RECURRENT_PREFILL_THREADGROUP_DV,
                1,
            )
        y_out, state_updates = self._recurrent_prefill_kernel(
            inputs=kernel_inputs,
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(total_tokens, n_hv, d_v), (num_requests, n_hv, d_v, d_k)],
            output_dtypes=[kernel_dtype, state_dtype],
        )
        if request.defer_state_scatter:
            request.state_cache.set_pending_recurrent_state(
                request.cache_idx, request.slot_ids, state_updates
            )
        else:
            request.state_cache.write_recurrent_rows(
                request.cache_idx, state_updates, slot_ids_arr
            )
        y_out = y_out.astype(request.output_dtype)
        return y_out
