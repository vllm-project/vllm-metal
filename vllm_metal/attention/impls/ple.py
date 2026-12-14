# SPDX-License-Identifier: Apache-2.0
"""Qwen4's per-layer n-gram embedding (PLE) with per-request paged state.

A request's state is the tail of the dilated convolution input and its last
``ngram_size - 1`` token ids. A fresh request starts from a zeroed tail and
EOS context, as mlx-vlm's own cache does.
"""

from __future__ import annotations

from itertools import pairwise

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.cache import ArraysCache

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context

# mlx-vlm keeps the convolution tail and token context in these cache slots.
_CONV_TAIL_SLOT = 2
_TOKEN_CONTEXT_SLOT = 3


def is_ple_layer(module: nn.Module) -> bool:
    return hasattr(module, "ple_embedding") and hasattr(module, "short_conv_state_len")


class PLEPagedWrapper(nn.Module):
    """Run mlx-vlm's PLE layer once per packed request, or once per decode step."""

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
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: object | None,
        mask: mx.array | None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(hidden_states, input_ids, cache, mask)

        state_cache = self._state_cache
        cache_idx = self._cache_idx
        boundaries = ctx.cu_seqlens
        num_requests = len(boundaries) - 1
        slots = state_cache.step_slot_ids(ctx, cache_idx, num_requests)
        ids = mx.array(slots, dtype=mx.int32)
        tails = state_cache.gather_conv_rows(cache_idx, ids).astype(hidden_states.dtype)
        contexts = state_cache.gather_recurrent_rows(cache_idx, ids).astype(mx.int64)
        fresh = mx.array([offset == 0 for offset in ctx.offsets])[:, None]
        contexts = mx.where(fresh, self._inner.ple_embedding.eos_token_id, contexts)

        if boundaries == list(range(num_requests + 1)):
            # One token per request: a single batched call.
            outputs, tails, contexts = self._forward_with_state(
                hidden_states.reshape(num_requests, 1, -1),
                input_ids.reshape(num_requests, 1),
                tails,
                contexts,
            )
            outputs = outputs.reshape(1, num_requests, -1)
        else:
            runs = [
                self._forward_with_state(
                    hidden_states[:, start:end],
                    input_ids[:, start:end],
                    tails[request : request + 1],
                    contexts[request : request + 1],
                )
                for request, (start, end) in enumerate(pairwise(boundaries))
            ]
            outputs = mx.concatenate([run[0] for run in runs], axis=1)
            tails = mx.concatenate([run[1] for run in runs], axis=0)
            contexts = mx.concatenate([run[2] for run in runs], axis=0)

        state_cache.write_conv_rows(cache_idx, tails, ids)
        state_cache.write_recurrent_rows(cache_idx, contexts.astype(mx.float32), ids)
        return outputs

    def _forward_with_state(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        tails: mx.array,
        contexts: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        cache = ArraysCache(4)
        cache[_CONV_TAIL_SLOT] = tails
        cache[_TOKEN_CONTEXT_SLOT] = contexts
        outputs = self._inner(hidden_states, input_ids, cache, None)
        return outputs, cache[_CONV_TAIL_SLOT], cache[_TOKEN_CONTEXT_SLOT]
