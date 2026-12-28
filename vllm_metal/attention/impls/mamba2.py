# SPDX-License-Identifier: Apache-2.0
"""Mamba-2 mixers on paged recurrent state.

The projections and the norm are the mlx_lm mixer's own. The convolution and the
state update run once per step over every request, whatever its length.
"""

from __future__ import annotations

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.ssm import compute_dt

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.packed_conv import packed_conv, packed_conv_kernel
from vllm_metal.attention.impls.recurrent_scan import (
    recurrent_scan,
    recurrent_scan_kernel,
    supports_recurrent_key_head_dim,
)


def is_mamba2_mixer(module: nn.Module) -> bool:
    """Return True for an mlx_lm Mamba-2 mixer.

    Matches ``conv1d`` and ``ssm_state_size``, which GDN modules do not carry
    together.
    """
    return hasattr(module, "conv1d") and hasattr(module, "ssm_state_size")


@partial(mx.compile, shapeless=True)
def _dt_and_decay(
    dt: mx.array,
    dt_bias: mx.array,
    a_log: mx.array,
    time_step_limit: tuple[float, float],
) -> tuple[mx.array, mx.array]:
    dt = compute_dt(dt, dt_bias, time_step_limit)
    return dt, mx.exp(-mx.exp(a_log.astype(mx.float32)) * dt)


class Mamba2PagedStateWrapper(nn.Module):
    """Runs an mlx_lm Mamba-2 mixer against per-request rows of the state pools.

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
        cu_seqlens = ctx.cu_seqlens
        if cu_seqlens is None or len(cu_seqlens) < 2:
            raise RuntimeError("Mamba-2 wrapper requires cu_seqlens in context")
        inner = self._inner
        state_cache, cache_idx = self._mamba2_state_cache, self._mamba2_cache_idx
        slot_ids = state_cache.step_slot_ids(ctx, cache_idx, len(cu_seqlens) - 1)
        slots = mx.array(slot_ids, dtype=mx.int32)

        gate, conv_input, dt = mx.split(
            inner.in_proj(x),
            [inner.intermediate_size, inner.intermediate_size + inner.conv_dim],
            axis=-1,
        )
        conv_output, conv_rows = packed_conv(
            packed_conv_kernel(),
            conv_input,
            state_cache.conv_states[cache_idx],
            inner.conv1d.weight,
            cu_seqlens,
            slots,
            gated=False,
            bias=inner.conv1d.get("bias"),
        )
        state_cache.write_conv_rows(cache_idx, conv_rows, slots)
        tokens, groups, state_size = x.shape[1], inner.n_groups, inner.ssm_state_size
        value, b, c = mx.split(
            conv_output,
            [inner.intermediate_size, inner.intermediate_size + groups * state_size],
            axis=-1,
        )
        dt, decay = _dt_and_decay(dt, inner.dt_bias, inner.A_log, inner.time_step_limit)
        view = state_cache.recurrent_state_for_decode(cache_idx, slot_ids)
        y, state_rows = recurrent_scan(
            recurrent_scan_kernel(),
            q=c.reshape(tokens, groups, state_size),
            k=b.reshape(tokens, groups, state_size),
            v=value.reshape(tokens, inner.num_heads, inner.head_dim),
            g=decay[0],
            beta=dt[0],
            state=view.state,
            boundaries=cu_seqlens,
            slots=view.state_slot_ids,
            read_back=False,
            skip=inner.D,
        )
        # These rows supersede the ones just read. Drop those first, or the setter
        # writes them to the pool.
        state_cache.clear_pending_recurrent_state(cache_idx)
        state_cache.set_pending_recurrent_state(cache_idx, slot_ids, state_rows)
        return inner.out_proj(inner.norm(y.reshape(gate.shape), gate))

    @staticmethod
    def _validate_ssm_state_size(inner: nn.Module, layer_idx: int) -> None:
        if not supports_recurrent_key_head_dim(inner.ssm_state_size):
            raise NotImplementedError(
                f"Mamba-2 ssm_state_size {inner.ssm_state_size} at layer {layer_idx} "
                "is unsupported: the Metal recurrent kernels need a positive multiple "
                "of 32, at most 256."
            )
