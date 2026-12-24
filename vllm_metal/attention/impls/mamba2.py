# SPDX-License-Identifier: Apache-2.0
"""Mamba-2 mixers on paged recurrent state.

The wrapper drives the unmodified mlx_lm mixer and hands it a per-step
``ArraysCache`` stand-in whose reads and writes address rows of the shared
state pools, so mlx_lm keeps owning the conv and SSM math.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.caches.state_cache import (
    PagedStateCache,
    StateSlotArraysCache,
)
from vllm_metal.attention.context import PagedAttentionContext, get_context

# mlx_lm's single-token ssm_update kernel covers this many state columns per
# thread; a state width off that grid is left unwritten.
_SSM_KERNEL_STATE_COLUMNS = 32


def is_mamba2_mixer(module: nn.Module) -> bool:
    """Return True for an mlx_lm Mamba-2 mixer.

    Matches the surface the wrapper reads (``conv1d`` and ``ssm_state_size``),
    which GDN modules do not carry.
    """
    return hasattr(module, "conv1d") and hasattr(module, "ssm_state_size")


@dataclass(frozen=True, slots=True)
class _Mamba2Step:
    cu_seqlens: list[int]
    slot_ids: list[int]
    num_requests: int
    num_decode_requests: int


class Mamba2PagedStateWrapper(nn.Module):
    """Runs an mlx_lm Mamba-2 mixer against per-request rows of the state pools.

    Decode rows run as one batch gathered by slot; prefills run one request at a
    time (the SSD path keeps one state per batch row and mlx_lm's Nemotron-H mixer
    drops ``lengths`` before ``ssm_update``).
    Without a ``PagedAttentionContext`` the call delegates to the mixer as is.
    """

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        self._validate_ssm_state_size(inner, layer_idx)
        state_cache.require_mixer_dtype(inner.conv1d.weight.dtype, layer_idx=layer_idx)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_mamba2_layer_idx", layer_idx)
        object.__setattr__(self, "_mamba2_cache_idx", cache_idx)
        object.__setattr__(self, "_mamba2_state_cache", state_cache)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        """Refresh pooled state refs in place (cached model reuse)."""
        object.__setattr__(self, "_mamba2_cache_idx", cache_idx)
        object.__setattr__(self, "_mamba2_state_cache", state_cache)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: object | None = None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache)
        step = self._prepare_step(ctx)
        # Decode rows are packed first, one token each, so they run as one batch.
        num_decode = step.num_decode_requests
        outputs = []
        if num_decode:
            outputs.append(
                self._run_decode(x[:, :num_decode], step.slot_ids[:num_decode])
            )
        for request_idx in range(num_decode, step.num_requests):
            start, end = step.cu_seqlens[request_idx : request_idx + 2]
            outputs.append(
                self._run_prefill(x[:, start:end], step.slot_ids[request_idx])
            )
        return mx.concatenate(outputs, axis=1)

    def _prepare_step(self, ctx: PagedAttentionContext) -> _Mamba2Step:
        cu_seqlens = ctx.cu_seqlens
        if cu_seqlens is None or len(cu_seqlens) < 2:
            raise RuntimeError("Mamba-2 wrapper requires cu_seqlens in context")
        num_requests = len(cu_seqlens) - 1
        slot_ids = self._mamba2_state_cache.step_slot_ids(
            ctx, self._mamba2_cache_idx, num_requests
        )
        return _Mamba2Step(
            cu_seqlens=cu_seqlens,
            slot_ids=slot_ids,
            num_requests=num_requests,
            num_decode_requests=ctx.num_decode_requests,
        )

    def _run_decode(self, x: mx.array, slot_ids: list[int]) -> mx.array:
        cache = self._slot_cache(mx.array(slot_ids, dtype=mx.int32))
        y = self._inner(x.swapaxes(0, 1), mask=None, cache=cache)
        cache.flush()
        return y.swapaxes(0, 1)

    def _run_prefill(self, x: mx.array, slot_id: int) -> mx.array:
        # The slice is one unpadded request, so the mixer needs no mask.
        cache = self._slot_cache(mx.array([slot_id], dtype=mx.int32))
        y = self._inner(x, mask=None, cache=cache)
        cache.flush()
        return y

    def _slot_cache(self, slot_ids: mx.array) -> StateSlotArraysCache:
        return StateSlotArraysCache(
            self._mamba2_state_cache, self._mamba2_cache_idx, slot_ids
        )

    @staticmethod
    def _validate_ssm_state_size(inner: nn.Module, layer_idx: int) -> None:
        if inner.ssm_state_size % _SSM_KERNEL_STATE_COLUMNS != 0:
            raise NotImplementedError(
                f"Mamba-2 paged decode at layer {layer_idx} requires ssm_state_size "
                f"to be a multiple of {_SSM_KERNEL_STATE_COLUMNS}, got "
                f"ssm_state_size={inner.ssm_state_size}."
            )
