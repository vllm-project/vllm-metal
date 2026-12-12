# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 serving with per-request mlx-vlm caches (milestone A).

DeepSeek-V4.1's attention reads a 128-token sliding window plus compressed
latents chosen by a learned indexer, and two layers add hashed n-gram (Engram)
lookups over the token history. None of that maps onto the paged KV kernels
yet, so this runtime keeps mlx-vlm's own ``DeepseekV41Cache`` per request and
runs each request of a packed step through the model on its own.

The scheduler still sees one small attention layer, ``TOKEN_LAYER``, so it
counts tokens and admits requests as usual; its blocks hold no data. The real
per-request state is small (about 0.13 GiB at 32k tokens) and lives outside
the paged pool. Prefix caching is not supported: a request's state cannot be
rebuilt from shared blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from vllm_metal.attention.context import get_context
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase

TOKEN_LAYER = "deepseek_v41.tokens"
# Width of the placeholder per-token KV row. The scheduler budget is set from
# this, so a 4-wide bf16 row costs 16 bytes per token (K and V).
_TOKEN_ROW_DIM = 4


@dataclass(frozen=True)
class DeepseekV41Plan:
    """Scheduler view of a DeepSeek-V4.1 model served by this runtime."""

    max_num_seqs: int
    max_model_len: int

    def cache_layer_configs(
        self, block_size: int, dtype: torch.dtype
    ) -> dict[str, KVCacheLayerConfig]:
        return {
            TOKEN_LAYER: KVCacheLayerConfig(
                FullAttentionManager.config(),
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=_TOKEN_ROW_DIM,
                    dtype=dtype,
                ),
            )
        }

    def pool_bytes(self, block_size: int, dtype_bytes: int) -> int:
        """Placeholder pool for every admitted token, plus one spare block each."""
        blocks_per_seq = -(-self.max_model_len // block_size) + 1
        page = 2 * block_size * _TOKEN_ROW_DIM * dtype_bytes
        return self.max_num_seqs * blocks_per_seq * page


@dataclass
class _Pool:
    num_blocks: int
    block_size: int


class DeepseekV41TextModel(nn.Module):
    """The text model the runner calls; routes packed steps through the runtime."""

    def __init__(self, language_model: nn.Module) -> None:
        super().__init__()
        self.language_model = language_model
        object.__setattr__(self, "_runtime", None)

    @property
    def config(self) -> Any:
        return self.language_model.config

    @property
    def layers(self) -> list[nn.Module]:
        return self.language_model.layers

    def __call__(
        self,
        input_ids: mx.array,
        cache: Any = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
        **kwargs: Any,
    ) -> Any:
        del cache
        if collect_hidden_states or logits_indices is not None or kwargs:
            raise NotImplementedError(
                "DeepSeek-V4.1 serving returns full logits only "
                f"(got collect_hidden_states={collect_hidden_states}, "
                f"logits_indices={logits_indices is not None}, {sorted(kwargs)})"
            )
        runtime = self._runtime
        if runtime is None or get_context() is None:
            # Profiling and warm-up: one sequence on a throwaway cache.
            lm = self.language_model
            return lm(input_ids, cache=lm.make_cache())
        return runtime.forward(self.language_model, input_ids)


class DeepseekV41Runtime(PagedAttentionRuntimeBase):
    """Per-request mlx-vlm caches behind the paged-runtime interface."""

    def __init__(self, plan: DeepseekV41Plan) -> None:
        self.plan = plan
        self._caches: dict[str, Any] = {}
        self._step_req_ids: list[str] | None = None
        self._touched: list[Any] = []

    def initialize_from_config(self, config: Any) -> None:
        groups = config.kv_cache_groups
        if len(groups) != 1 or list(groups[0].layer_names) != [TOKEN_LAYER]:
            raise RuntimeError(
                f"DeepSeek-V4.1 expects one KV group for {TOKEN_LAYER!r}; got "
                f"{[list(g.layer_names) for g in groups]}"
            )
        block_size = groups[0].block_size
        self._cache = _Pool(num_blocks=config.num_blocks, block_size=block_size)

    def patch_model(self, model: Any) -> int:
        if not isinstance(model, DeepseekV41TextModel):
            raise TypeError(f"expected DeepseekV41TextModel, got {type(model)}")
        object.__setattr__(model, "_runtime", self)
        return len(model.layers)

    def needs_step_context(self) -> bool:
        return True

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: Any,
        state_block_ids: Any = None,
        step_positions: Any = None,
    ) -> None:
        del ctx, state_block_ids, step_positions
        self._step_req_ids = list(req_ids)

    def forward(self, lm: nn.Module, input_ids: mx.array) -> Any:
        from mlx_vlm.models.base import LanguageModelOutput

        ctx = get_context()
        req_ids = self._step_req_ids
        bounds = None if ctx is None else ctx.cu_seqlens
        if (
            ctx is None
            or req_ids is None
            or bounds is None
            or len(bounds) != len(req_ids) + 1
        ):
            raise RuntimeError("DeepSeek-V4.1 step context is missing or stale")
        if input_ids.shape[0] != 1 or input_ids.shape[1] != bounds[-1]:
            raise RuntimeError(
                f"expected one packed row of {bounds[-1]} tokens, "
                f"got {tuple(input_ids.shape)}"
            )
        logits = []
        self._touched = []
        for i, req_id in enumerate(req_ids):
            start = ctx.offsets[i]
            cache = self._caches.get(req_id)
            if cache is None or cache[0].offset != start:
                if start != 0:
                    raise RuntimeError(
                        f"request {req_id} resumes at {start} but its cache holds "
                        f"{None if cache is None else cache[0].offset} tokens; "
                        "DeepSeek-V4.1 state cannot be rebuilt from blocks "
                        "(prefix caching must stay off)"
                    )
                cache = lm.make_cache()
                self._caches[req_id] = cache
            self._touched.append(cache)
            segment = input_ids[:, bounds[i] : bounds[i + 1]]
            logits.append(lm(segment, cache=cache).logits)
        self._step_req_ids = None
        out = logits[0] if len(logits) == 1 else mx.concatenate(logits, axis=1)
        return LanguageModelOutput(logits=out)

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        self._require_initialized("kv_scheduler_group_indices")
        return (0,)

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        if block_copies:
            raise NotImplementedError("DeepSeek-V4.1 blocks hold no data to copy")

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        # Evaluating the logits does not force every cache write a later step
        # reads (window ring, compressor carry), so force this step's caches.
        for cache in self._touched:
            outputs.extend(_cache_arrays(cache))
        self._touched = []

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._caches.pop(req_id, None)

    def release_kv_memory(self) -> None:
        self._caches.clear()

    def restore_kv_memory(self) -> None:
        pass


def _cache_arrays(cache: Any) -> list[mx.array]:
    arrays: list[mx.array] = []

    def visit(value: Any) -> None:
        if isinstance(value, mx.array):
            arrays.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif hasattr(value, "__dict__"):
            for item in vars(value).values():
                visit(item)

    visit(cache)
    return arrays
