# SPDX-License-Identifier: Apache-2.0
"""Scan of recurrent pool state over a packed step, for GDN, KDA and Mamba-2."""

from __future__ import annotations

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.metal import get_ops

_SIMDGROUP_WIDTH = 32
_MAX_KEY_HEAD_DIM = 256


def supports_recurrent_key_head_dim(key_head_dim: int) -> bool:
    """Return whether the recurrent scan can run this key head size.

    The kernel spreads Dk across one SIMD group with a fixed-size per-thread
    register array, so Dk must be a positive multiple of the SIMD width.
    """
    return (
        0 < key_head_dim <= _MAX_KEY_HEAD_DIM and key_head_dim % _SIMDGROUP_WIDTH == 0
    )


def recurrent_scan(
    state_cache: PagedStateCache,
    cache_idx: int,
    slot_ids: list[int],
    cu_seqlens: list[int],
    *,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    read_back: bool,
    skip: mx.array | None = None,
    in_place: bool = True,
) -> mx.array:
    """Advance each request's state over its tokens and return the outputs.

    ``q``, ``k`` and ``v`` share a dtype, ``g`` and ``beta`` are fp32.
    ``g`` has one decay per value head, or one per key element as in KDA.
    ``read_back`` subtracts what the state holds for the key before each update,
    as GDN does. ``skip`` adds ``skip * v`` to the output, as Mamba-2 does. The
    state is updated in its pool slot. With ``in_place=False`` the pool keeps the
    state from before the step and the new rows stay pending.
    """
    # A speculative verify may have left rows pending.
    state_cache.apply_pending_recurrent_state(cache_idx)
    output, state = get_ops().recurrent_scan(
        q,
        k,
        v,
        g,
        beta,
        state_cache.recurrent_states[cache_idx],
        mx.array(cu_seqlens, dtype=mx.int32),
        mx.array(slot_ids, dtype=mx.int32),
        read_back=read_back,
        skip=skip,
        in_place=in_place,
    )
    if in_place:
        state_cache.store_recurrent_state(cache_idx, state)
    else:
        state_cache.set_pending_recurrent_state(cache_idx, slot_ids, state)
    return output
