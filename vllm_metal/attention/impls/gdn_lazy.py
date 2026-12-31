# SPDX-License-Identifier: Apache-2.0
"""Lazy Gated DeltaNet convolution kernels for MLX/Metal execution."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.impls.packed_conv import packed_conv, packed_conv_kernel
from vllm_metal.metal import get_ops


class GDNLazyKernels:
    """Owner for lazy GDN convolution policy and kernels.

    Decode convolution uses the shared Metal shader through an in-place MLX
    Primitive. Deferred convolution history is flushed to its paged slot before
    decoding. Prefill retains its compact updates.
    """

    def __init__(
        self,
        *,
        conv_kernel: Any | None = None,
        conv_prefill_kernel: Any | None = None,
    ) -> None:
        if conv_kernel is None:
            conv_kernel = get_ops().gdn_conv1d_update
        self._conv_kernel = conv_kernel
        if conv_prefill_kernel is None:
            conv_prefill_kernel = packed_conv_kernel()
        self._conv_prefill_kernel = conv_prefill_kernel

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
