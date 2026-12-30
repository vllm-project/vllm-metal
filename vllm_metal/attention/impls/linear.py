# SPDX-License-Identifier: Apache-2.0
"""Linear attention (Gated DeltaNet) with paged Metal state dispatch.

Decomposes the mlx_lm GDN module's forward pass and runs the recurrence through
the scan it shares with Mamba-2.  Conv batches the lazy kernels skip use the
eager per-request conv path.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import compute_g

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
from vllm_metal.attention.impls.gdn_spec import (
    GDNSpecVerifyStep,
    is_spec_verify_batch,
    stash_spec_verify_layer,
)
from vllm_metal.attention.impls.recurrent_scan import (
    recurrent_scan,
    supports_recurrent_key_head_dim,
)


def is_linear_attention(module: nn.Module) -> bool:
    """Return True for an mlx_lm GatedDeltaNet module (Qwen3.5 family, Qwen3-Next).

    Matches the projection layout the wrapper dispatches on, so Mamba-2 mixers
    (``in_proj`` + ``conv1d``) are not mistaken for GDN.
    """
    return hasattr(module, "conv1d") and (
        hasattr(module, "in_proj_qkv") or hasattr(module, "in_proj_qkvz")
    )


# Compiled so that beta's cast does not become a launch of its own.
@partial(mx.compile, shapeless=True)
def _decay_and_beta(
    a_log: mx.array, a: mx.array, dt_bias: mx.array, b: mx.array
) -> tuple[mx.array, mx.array]:
    return compute_g(a_log, a, dt_bias), mx.sigmoid(b).astype(mx.float32)


@dataclass(frozen=True)
class _GDNForwardState:
    x: mx.array
    cu_seqlens: list[int]
    num_requests: int
    total_tokens: int
    slot_ids: list[int]
    num_decode_requests: int
    is_spec_verify: bool = False


class GDNPagedAttentionWrapper(nn.Module):
    """Wraps a GDN linear attention module for paged state dispatch.

    The forward pass decomposes the mlx_lm GDN module into:
    1. Projections (in_proj_qkv, z, a, b) — stateless, batched
    2. Conv1d with state management — per-request (stateful)
    3. Q/K/V split + RMS norm + gating — stateless, batched
    4. Recurrent update — one Metal scan, batched
    5. Output norm + projection — stateless, batched

    When no ``PagedAttentionContext`` is active, delegates to the original
    module unchanged.
    """

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        if not supports_recurrent_key_head_dim(inner.head_k_dim):
            raise ValueError(
                f"GDN key head dim {inner.head_k_dim} is unsupported: the Metal "
                "recurrent scan needs a positive multiple of 32, at most 256."
            )
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_gdn_layer_idx", layer_idx)
        object.__setattr__(self, "_gdn_cache_idx", cache_idx)
        object.__setattr__(self, "_gdn_state_cache", state_cache)
        object.__setattr__(self, "_gdn_lazy", GDNLazyKernels())
        # Compact separate projections (Qwen3.5) are small enough that the extra
        # Metal launch can dominate long prompts, so they keep the eager conv path.
        object.__setattr__(
            self,
            "_gdn_lazy_conv_prefill",
            hasattr(inner, "in_proj_qkvz") or inner.num_v_heads > inner.num_k_heads,
        )

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        """Refresh pooled state refs in place (cached model reuse)."""
        object.__setattr__(self, "_gdn_cache_idx", cache_idx)
        object.__setattr__(self, "_gdn_state_cache", state_cache)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: nn.Module | None = None,
        position_ids: mx.array | None = None,
        **kwargs: Any,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            # GDN is recurrent — does not use position_ids; drop it.
            return self._inner(x, mask=mask, cache=cache)

        state = self._prepare_gdn_forward_state(x, ctx)
        mixed_qkv, z, a, b = self._project_inputs(state)
        conv_packed = self._run_conv(mixed_qkv, state)
        q, k, v = self._split_and_normalize(conv_packed, state)
        g, beta = self._compute_gates(a, b)
        y_flat = self._run_recurrent(q, k, v, g, beta, state)
        if state.is_spec_verify:
            self._stash_spec_verify(state, mixed_qkv, q, k, v, g, beta)
        return self._project_output(y_flat, z, state)

    def _stash_spec_verify(
        self,
        state: _GDNForwardState,
        mixed_qkv: mx.array,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
    ) -> None:
        """Stage this layer's verify activations for the acceptance fixup."""
        state_cache = self._gdn_state_cache
        stash = state_cache.spec_verify_stash
        if stash is None:
            stash = GDNSpecVerifyStep()
            state_cache.spec_verify_stash = stash
        stash_spec_verify_layer(
            stash,
            cache_idx=self._gdn_cache_idx,
            slot_ids=state.slot_ids,
            cu_seqlens=state.cu_seqlens,
            num_decode_requests=state.num_decode_requests,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            mixed_qkv=mixed_qkv,
        )

    def _prepare_gdn_forward_state(
        self, x: mx.array, ctx: PagedAttentionContext
    ) -> _GDNForwardState:
        cu_seqlens = ctx.cu_seqlens
        if cu_seqlens is None or len(cu_seqlens) < 2:
            raise RuntimeError("GDN wrapper requires cu_seqlens in context")

        num_requests = len(cu_seqlens) - 1
        slot_ids = self._gdn_state_cache.step_slot_ids(
            ctx, self._gdn_cache_idx, num_requests
        )

        return _GDNForwardState(
            x=x,
            cu_seqlens=cu_seqlens,
            num_requests=num_requests,
            total_tokens=x.shape[1],
            slot_ids=slot_ids,
            num_decode_requests=ctx.num_decode_requests,
            is_spec_verify=is_spec_verify_batch(ctx.num_decode_requests, cu_seqlens),
        )

    def _project_inputs(
        self, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        # === Step 1: Projections (stateless, on full packed input) ===
        inner = self._inner
        total_tokens = state.total_tokens
        x = state.x

        if hasattr(inner, "in_proj_qkvz"):
            # Qwen3-Next style: combined projections
            q_pre, k_pre, v_pre, z, b, a = inner.fix_query_key_value_ordering(
                inner.in_proj_qkvz(x), inner.in_proj_ba(x)
            )
            # z: [1, total_tokens, num_v_heads, head_v_dim]
            # b, a: [1, total_tokens, num_v_heads]
            mixed_qkv = mx.concatenate(
                [
                    q_pre.reshape(1, total_tokens, -1),
                    k_pre.reshape(1, total_tokens, -1),
                    v_pre.reshape(1, total_tokens, -1),
                ],
                axis=-1,
            )
        else:
            # Qwen3.5 style: separate projections
            mixed_qkv = inner.in_proj_qkv(x)  # [1, total_tokens, conv_dim]
            z = inner.in_proj_z(x)  # [1, total_tokens, Hv * Dv]
            z = z.reshape(1, total_tokens, -1, inner.head_v_dim)
            b = inner.in_proj_b(x)  # [1, total_tokens, Hv]
            a = inner.in_proj_a(x)  # [1, total_tokens, Hk]

        return mixed_qkv, z, a, b

    def _run_conv(self, mixed_qkv: mx.array, state: _GDNForwardState) -> mx.array:
        # === Step 2: Conv1d (per-request, needs conv_state) ===
        inner = self._inner
        state_cache = self._gdn_state_cache
        cache_idx = self._gdn_cache_idx
        slot_ids = state.slot_ids

        if state.num_decode_requests == state.num_requests and not state.is_spec_verify:
            conv_packed = self._gdn_lazy.try_conv_decode(
                mixed_qkv, inner, state_cache, cache_idx, slot_ids
            )
            if conv_packed is not None:
                return conv_packed
        elif self._should_try_conv_prefill_containing_lazy(state):
            conv_packed = self._gdn_lazy.try_conv_prefill(
                mixed_qkv, inner, state_cache, cache_idx, slot_ids, state.cu_seqlens
            )
            if conv_packed is not None:
                return conv_packed

        state_cache.apply_pending_conv_state(cache_idx)
        conv_outputs = []
        conv_updates = []
        defer_conv_state = self._should_defer_conv_prefill_containing_state(state)
        for req_idx in range(state.num_requests):
            slot = slot_ids[req_idx]
            start = state.cu_seqlens[req_idx]
            end = state.cu_seqlens[req_idx + 1]
            req_qkv = mixed_qkv[:, start:end, :]

            # Load conv state from stable slot.
            conv_state = state_cache.conv_states[cache_idx][slot : slot + 1]
            conv_input = mx.concatenate([conv_state, req_qkv], axis=1)

            # Prefill-containing batches keep compact updates so model_runner
            # avoids submitting the full max_num_seqs conv pool.
            new_conv = conv_input[:, -(inner.conv_kernel_size - 1) :]
            if defer_conv_state:
                conv_updates.append(new_conv)
            else:
                state_cache.write_conv_rows(
                    cache_idx, new_conv, mx.array([slot], dtype=mx.int32)
                )

            conv_out = nn.silu(inner.conv1d(conv_input))
            # Take only the output tokens (not the conv state prefix)
            conv_outputs.append(conv_out[:, -(end - start) :, :])

        if defer_conv_state:
            state_cache.set_pending_conv_state(
                cache_idx,
                slot_ids,
                mx.concatenate(conv_updates, axis=0).astype(state_cache.dtype),
            )

        return mx.concatenate(conv_outputs, axis=1)

    def _split_and_normalize(
        self, conv_packed: mx.array, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array, mx.array]:
        # === Step 3: Split Q/K/V + norm ===
        inner = self._inner
        q, k, v = [
            t.reshape(1, state.total_tokens, h, d)
            for t, h, d in zip(
                mx.split(
                    conv_packed,
                    [inner.key_dim, 2 * inner.key_dim],
                    axis=-1,
                ),
                [inner.num_k_heads, inner.num_k_heads, inner.num_v_heads],
                [inner.head_k_dim, inner.head_k_dim, inner.head_v_dim],
                strict=True,
            )
        ]
        inv_scale = k.shape[-1] ** -0.5
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
        return q, k, v

    def _compute_gates(self, a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        # === Step 4: Gating (stateless) ===
        # The scan reads both in FP32: a near-one decay rounds to 1 in half
        # precision, even when the recurrent cache is half.
        return _decay_and_beta(self._inner.A_log, a, self._inner.dt_bias, b)

    def _run_recurrent(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: _GDNForwardState,
    ) -> mx.array:
        # === Step 5: Batched recurrent update ===
        # Acceptance re-scans a verify step from the state before it, so that
        # state has to stay in the pool.
        y = recurrent_scan(
            self._gdn_state_cache,
            self._gdn_cache_idx,
            state.slot_ids,
            state.cu_seqlens,
            q=q.squeeze(0),
            k=k.squeeze(0),
            v=v.squeeze(0),
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            read_back=True,
            in_place=not state.is_spec_verify,
        )
        return y.astype(state.x.dtype)

    def _should_defer_conv_prefill_containing_state(
        self, state: _GDNForwardState
    ) -> bool:
        return state.num_decode_requests < state.num_requests or state.is_spec_verify

    def _should_try_conv_prefill_containing_lazy(self, state: _GDNForwardState) -> bool:
        return (
            state.num_decode_requests < state.num_requests or state.is_spec_verify
        ) and self._gdn_lazy_conv_prefill

    def _project_output(
        self, y_flat: mx.array, z: mx.array, state: _GDNForwardState
    ) -> mx.array:
        # === Step 6: Output norm + projection ===
        inner = self._inner
        out = y_flat.reshape(1, state.total_tokens, inner.num_v_heads, inner.head_v_dim)
        out = inner.norm(out, z)
        return inner.out_proj(out.reshape(1, state.total_tokens, -1))
