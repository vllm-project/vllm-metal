# SPDX-License-Identifier: Apache-2.0
"""LFM ShortConv with per-request or scheduler-block-indexed state.

The checkpoint is the last ``L_cache - 1`` rows of the gated input B*x,
before convolution. Align-mode state motion happens before this wrapper;
the wrapper writes only the destination selected for each request.
"""

from __future__ import annotations

from itertools import pairwise

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.packed_conv import packed_conv, packed_conv_kernel


def is_shortconv(module: nn.Module) -> bool:
    return (
        hasattr(module, "conv")
        and hasattr(module, "in_proj")
        and hasattr(module, "out_proj")
        and hasattr(module, "L_cache")
        and not hasattr(module, "q_proj")
    )


class ShortConvPagedWrapper(nn.Module):
    """Apply gated ShortConv with independent histories for packed requests."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: nn.Module | None = None,
        gdn_sink: list | None = None,
    ) -> mx.array:
        """``gdn_sink`` collects pre-update conv state for speculative rollback.

        mlx_vlm's LFM2 tower passes it on every layer call; mlx_lm's does not
        take it at all, so it is only forwarded when a caller actually asks
        for capture.
        """
        ctx = get_context()
        if ctx is None:
            if gdn_sink is None:
                return self._inner(x, mask=mask, cache=cache)
            return self._inner(x, mask=mask, cache=cache, gdn_sink=gdn_sink)
        if gdn_sink is not None:
            raise RuntimeError(
                "ShortConv paged state is committed in place and cannot be "
                "rolled back, so speculative state capture is unsupported on "
                "the paged path."
            )

        cache_idx = self._cache_idx
        state_cache = self._state_cache
        boundaries = ctx.cu_seqlens
        if (
            not boundaries
            or len(boundaries) < 2
            or boundaries[0] != 0
            or boundaries[-1] != x.shape[1]
            or any(a >= b for a, b in pairwise(boundaries))
        ):
            raise ValueError(
                "ShortConv requires nonempty request spans covering the input"
            )
        slots = state_cache.step_slot_ids(ctx, cache_idx, len(boundaries) - 1)
        inner = self._inner
        projected = inner.in_proj(x)
        pool = state_cache.conv_states[cache_idx]
        ids = mx.array(slots, dtype=mx.int32)
        if mx.default_device() == mx.gpu and "bias" not in inner.conv:
            gated_out, updates = packed_conv(
                packed_conv_kernel(),
                projected,
                pool,
                inner.conv.weight,
                boundaries,
                ids,
                gated=True,
            )
        else:
            gated_out, updates = self._native_conv(projected, boundaries, slots, ids)

        state_cache.write_conv_rows(cache_idx, updates, ids)
        return inner.out_proj(gated_out).astype(x.dtype)

    def _native_conv(
        self,
        projected: mx.array,
        boundaries: list[int],
        slots: list[int],
        ids: mx.array,
    ) -> tuple[mx.array, mx.array]:
        inner = self._inner
        state_cache = self._state_cache
        cache_idx = self._cache_idx
        pool = state_cache.conv_states[cache_idx]
        b_gate, c_gate, x_gate = mx.split(projected, 3, axis=-1)
        bx = b_gate * x_gate
        n_keep = inner.L_cache - 1
        if boundaries == list(range(len(slots) + 1)):
            # One token per request: a single batched convolution.
            conv_input = mx.concatenate(
                [
                    state_cache.gather_conv_rows(cache_idx, ids),
                    bx.reshape(len(slots), 1, -1),
                ],
                axis=1,
            )
            updates = conv_input[:, -n_keep:, :]
            conv_out = inner.conv(conv_input).reshape(1, len(slots), -1)
        else:
            outputs = []
            tails = []
            for request, slot in enumerate(slots):
                start, end = boundaries[request : request + 2]
                conv_input = mx.concatenate(
                    [pool[slot : slot + 1], bx[:, start:end, :]], axis=1
                )
                outputs.append(inner.conv(conv_input))
                tails.append(conv_input[:, -n_keep:, :])
            conv_out = mx.concatenate(outputs, axis=1)
            updates = mx.concatenate(tails, axis=0)

        return c_gate * conv_out, updates
