# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention with scheduler-managed recurrent state."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import compute_lower_bound_g, normalize_qk

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
from vllm_metal.attention.impls.recurrent_scan import (
    recurrent_scan,
    supports_recurrent_key_head_dim,
)


def is_kda_attention(module: nn.Module) -> bool:
    """Return whether a module exposes the KDA interface used by the wrapper."""
    return all(
        hasattr(module, name)
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "q_conv1d",
            "k_conv1d",
            "v_conv1d",
            "projection_size",
            "conv_kernel_size",
        )
    )


@dataclass(frozen=True, slots=True)
class _KDAStep:
    cu_seqlens: list[int]
    slot_ids: list[int]
    num_requests: int
    num_decode_requests: int


class KDAPagedAttentionWrapper(nn.Module):
    """Run packed KDA segments against scheduler-managed state slots."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        if not is_kda_attention(inner):
            raise TypeError(f"{type(inner).__name__} is not a KDA module")
        if not supports_recurrent_key_head_dim(inner.head_dim):
            raise ValueError(
                f"KDA head dim {inner.head_dim} is unsupported: the Metal "
                "recurrent scan needs a positive multiple of 32, at most 256."
            )
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_kda_layer_idx", layer_idx)
        object.__setattr__(self, "_kernels", GDNLazyKernels())
        object.__setattr__(self, "_conv", None)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def _validate_state_cache(
        self, state_cache: PagedStateCache, cache_idx: int
    ) -> None:
        inner = self._inner
        projection_size = int(inner.projection_size)
        expected_conv = (int(inner.conv_kernel_size) - 1, 3 * projection_size)
        actual_conv = state_cache.conv_states[cache_idx].shape[1:]
        if actual_conv != expected_conv:
            raise RuntimeError(
                f"KDA conv state shape {actual_conv} does not match {expected_conv}"
            )
        expected_recurrent = (
            int(inner.num_heads),
            int(inner.head_dim),
            int(inner.head_dim),
        )
        actual_recurrent = state_cache.recurrent_states[cache_idx].shape[1:]
        if actual_recurrent != expected_recurrent:
            raise RuntimeError(
                f"KDA recurrent state shape {actual_recurrent} does not match "
                f"{expected_recurrent}"
            )
        state_cache.require_mixer_dtype(
            inner.q_conv1d.weight.dtype, layer_idx=self._kda_layer_idx
        )

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        """Refresh pooled state references for a cached model."""
        self._validate_state_cache(state_cache, cache_idx)
        object.__setattr__(self, "_kda_cache_idx", cache_idx)
        object.__setattr__(self, "_kda_state_cache", state_cache)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: nn.Module | None = None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache)

        step = self._prepare_step(ctx)
        q, k, v = self._run_conv(x, step)
        y = self._run_recurrent(x, q, k, v, step)
        return self._project_output(x, y)

    def _prepare_step(self, ctx: PagedAttentionContext) -> _KDAStep:
        cu_seqlens = ctx.cu_seqlens
        if cu_seqlens is None or len(cu_seqlens) < 2:
            raise RuntimeError("KDA wrapper requires cu_seqlens")
        num_requests = len(cu_seqlens) - 1
        return _KDAStep(
            cu_seqlens=cu_seqlens,
            slot_ids=self._kda_state_cache.step_slot_ids(
                ctx, self._kda_cache_idx, num_requests
            ),
            num_requests=num_requests,
            num_decode_requests=ctx.num_decode_requests,
        )

    def _run_conv(
        self, x: mx.array, step: _KDAStep
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run the q, k and v short convolutions as one packed launch."""
        inner = self._inner
        qkv = mx.concatenate(
            [inner.q_proj(x), inner.k_proj(x), inner.v_proj(x)], axis=-1
        )
        args = (
            qkv,
            self._packed_conv(),
            self._kda_state_cache,
            self._kda_cache_idx,
            step.slot_ids,
        )
        if step.num_decode_requests == step.num_requests:
            out = self._kernels.try_conv_decode(*args)
        else:
            out = self._kernels.try_conv_prefill(*args, step.cu_seqlens)
        if out is None:
            raise RuntimeError(f"No Metal conv kernel accepts this KDA batch: {step}")
        shape = (1, x.shape[1], inner.num_heads, inner.head_dim)
        q, k, v = (part.reshape(shape) for part in mx.split(out, 3, axis=-1))
        q, k = normalize_qk(q, k, inv_scale=inner.head_dim**-0.5, eps=1e-6)
        return q, k, v

    def _run_recurrent(
        self, x: mx.array, q: mx.array, k: mx.array, v: mx.array, step: _KDAStep
    ) -> mx.array:
        """Advance every request's recurrent state in one packed launch."""
        inner = self._inner
        gate = compute_lower_bound_g(
            inner.A_log.reshape(inner.num_heads, 1),
            inner.f_proj(x).reshape(q.shape),
            inner.dt_bias.reshape(inner.num_heads, inner.head_dim),
            inner.lower_bound,
        )
        y = recurrent_scan(
            self._kda_state_cache,
            self._kda_cache_idx,
            step.slot_ids,
            step.cu_seqlens,
            q=q.squeeze(0),
            k=k.squeeze(0),
            v=v.squeeze(0),
            g=gate.squeeze(0),
            beta=mx.sigmoid(inner.b_proj(x).astype(mx.float32)).squeeze(0),
            read_back=True,
        )
        return y[None]

    def _project_output(self, x: mx.array, y: mx.array) -> mx.array:
        inner = self._inner
        gate = mx.sigmoid(inner.g_proj(x).reshape(y.shape).astype(mx.float32))
        out = inner.o_norm(y) * gate.astype(y.dtype)
        return inner.o_proj(out.reshape(1, x.shape[1], -1))

    def _packed_conv(self) -> SimpleNamespace:
        """View the three depthwise convolutions as one over q|k|v channels."""
        if self._conv is None:
            inner = self._inner
            convs = (inner.q_conv1d, inner.k_conv1d, inner.v_conv1d)
            weight = mx.concatenate([conv.weight for conv in convs])
            object.__setattr__(
                self,
                "_conv",
                SimpleNamespace(
                    conv1d=SimpleNamespace(weight=weight),
                    conv_kernel_size=inner.conv_kernel_size,
                ),
            )
        return self._conv
