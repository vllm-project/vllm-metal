# SPDX-License-Identifier: Apache-2.0
"""Autoregressive drafting with feedback from the target's hidden states."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.v1.spec_decode.proposer import PendingDraftTokens, ProposeContext

if TYPE_CHECKING:
    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.spec_decode import PagedDecodeSegment

logger = init_logger(__name__)


_DraftSpec = tuple[Sequence[Sequence[int]], int, int]


class TargetDependentARAdapter(Protocol):
    @property
    def name(self) -> str: ...

    def kv_specs(self, block_size: int, dtype: mx.Dtype) -> dict[str, KVCacheSpec]: ...

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        dtype: mx.Dtype,
        block_size: int,
    ) -> int:
        """Patch the drafter's layers onto ``storage`` and return its block size."""
        ...

    def forward_step(self, tokens: mx.array, hidden: mx.array) -> mx.array: ...

    def sample_greedy(
        self, hidden: mx.array, mask: list[tuple[int, list[int]]] | None = None
    ) -> tuple[mx.array, mx.array]:
        """Return greedy token IDs and the hidden states for the next step."""
        ...

    def profile_warmup(self, tokens: mx.array, max_num_seqs: int) -> None: ...


@dataclass(frozen=True, slots=True)
class _DraftPlan:
    req_id: str
    seed_row: int
    position: int
    blocks: Sequence[int]
    k: int


def select_hidden_rows(tensor: mx.array, rows: list[int]) -> mx.array:
    start = rows[0]
    if all(row == start + i for i, row in enumerate(rows)):
        if start == 0 and len(rows) == tensor.shape[0]:
            return tensor
        return tensor[start : start + len(rows)]
    return mx.take(tensor, mx.array(rows, dtype=mx.int32), axis=0)


def draft_autoregressive(
    tokens: mx.array,
    hidden: mx.array,
    *,
    num_steps: int,
    advance: Callable[
        [mx.array, mx.array, int, Sequence[int]], tuple[mx.array, mx.array]
    ],
    limits: list[int] | None = None,
) -> mx.array:
    """Feed each token and hidden row into the next draft step.

    A row leaves the batch at its limit. Restore the original request order
    in each column for the scheduler.
    """
    batch = tokens.shape[0]
    active: Sequence[int] = range(batch)
    columns = [tokens]
    for step in range(1, num_steps):
        if limits is not None:
            keep = [j for j, i in enumerate(active) if limits[i] > step]
            if len(keep) != len(active):
                index = mx.array(keep, dtype=mx.int32)
                tokens = mx.take(tokens, index, axis=0)
                hidden = mx.take(hidden, index, axis=0)
                active = [active[j] for j in keep]
        tokens, hidden = advance(tokens, hidden, step, active)
        if len(active) == batch:
            columns.append(tokens)
        else:
            col = mx.zeros((batch,), dtype=tokens.dtype)
            col[mx.array(active, dtype=mx.int32)] = tokens
            columns.append(col)
    return mx.stack(columns, axis=1)


class TargetDependentARProposer:
    """Write (h[p], t[p+1]) to the drafter's KV for prefix reuse.

    The next ingest overwrites speculative entries with committed rows.
    """

    def __init__(
        self,
        *,
        adapter: TargetDependentARAdapter,
        runner: MetalModelRunner,
    ) -> None:
        self._adapter = adapter
        self._runner = runner
        self._controller = runner._spec_decode_controller
        self._block_ids_index: int | None = None
        self._block_size = 0
        self._max_model_len = 0
        self._storage: KVCacheStorage | None = None

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        dtype = self._runner.kv_cache_dtype
        if dtype is None:
            raise RuntimeError("KV cache dtype not initialized; load_model() first")
        return self._adapter.kv_specs(block_size, dtype)

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: Sequence[int],
        max_model_len: int,
    ) -> None:
        if len(group_index) != 1:
            raise NotImplementedError(
                f"{self._adapter.name} requires its layers to share one "
                "scheduler KV group"
            )
        runner_groups = self._runner._paged_scheduler_group_indices
        if group_index[0] not in runner_groups:
            raise NotImplementedError(
                f"{self._adapter.name} requires its layers in a scheduler KV "
                f"group of the target's attention (got group {group_index[0]}, "
                f"target groups {runner_groups})"
            )
        dtype = self._runner.kv_cache_dtype
        assert dtype is not None
        self._block_size = self._adapter.bind_cache(
            storage,
            dtype=dtype,
            block_size=self._runner.cache_config.block_size,
        )
        self._block_ids_index = runner_groups.index(group_index[0])
        self._max_model_len = max_model_len
        self._storage = storage
        logger.info(
            "%s KV bound to scheduler group %d (block_size=%d)",
            self._adapter.name,
            group_index[0],
            self._block_size,
        )

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        self._adapter.profile_warmup(tokens, runner.scheduler_config.max_num_seqs)

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        del decode_segments, has_final_prefill
        return True

    def release_requests(self, req_ids: set[str]) -> None:
        del req_ids

    def propose(self, ctx: ProposeContext) -> PendingDraftTokens | None:
        if self._block_ids_index is None or self._storage is None:
            raise RuntimeError(
                f"{self._adapter.name} propose() called before bind_cache() -- "
                "initialize_kv_cache() must bind drafter KV first"
            )
        hidden = ctx.target_hidden_states
        if hidden is None:
            raise RuntimeError(
                f"{self._adapter.name} requires the target's hidden states"
            )

        tokens: list[int] = []
        rows: list[int] | None = None
        decode_specs: list[_DraftSpec] = []
        prefill_specs: list[_DraftSpec] = []
        # req_id -> (packed row of its newest entry, that entry's position,
        # its scheduler block table)
        seeds: dict[str, tuple[int, int, Sequence[int]]] = {}

        for span in ctx.committed_spans():
            blocks = span.block_ids[self._block_ids_index]
            # Committed rows form a prefix until a rejected draft leaves a gap.
            if rows is None and span.start_row != len(tokens):
                rows = list(range(len(tokens)))
            if rows is not None:
                rows.extend(range(span.start_row, span.start_row + span.count))

            # The runner has appended sampled tokens. The same one-token shift
            # reads the next prompt token for intermediate prefill chunks.
            history = ctx.request_states[span.req_id].token_ids
            tokens.extend(history[span.start_pos + 1 : span.end_pos + 1])
            if span.is_prefill:
                prefill_specs.append(((blocks,), span.count, span.start_pos))
            else:
                decode_specs.append(((blocks,), span.start_pos, span.count))
            seeds[span.req_id] = (len(tokens) - 1, span.end_pos - 1, blocks)

        if not tokens:
            return None

        if rows is not None:
            hidden = mx.take(hidden, mx.array(rows, dtype=mx.int32), axis=0)
        elif len(tokens) < hidden.shape[0]:
            hidden = hidden[: len(tokens)]
        draft_hidden = self._forward(tokens, hidden, decode_specs, prefill_specs)
        return self._draft(draft_hidden, seeds, ctx)

    def _forward(
        self,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
        decode_specs: list[_DraftSpec],
        prefill_specs: list[_DraftSpec],
    ) -> mx.array:
        ids = (
            tokens if isinstance(tokens, mx.array) else mx.array(tokens, mx.int32)
        ).reshape(1, -1)
        prepare_grouped(
            decode_specs,
            prefill_specs,
            (self._block_size,),
            merge_verify_windows=self._runner.merge_verify_windows,
        )
        try:
            return self._adapter.forward_step(ids, hidden)
        finally:
            clear_context()

    def _draft(
        self,
        draft_hidden: mx.array,
        seeds: dict[str, tuple[int, int, Sequence[int]]],
        ctx: ProposeContext,
    ) -> PendingDraftTokens | None:
        assert self._storage is not None
        buffers = self._storage.buffers
        if ctx.num_speculative_tokens <= 0 or not seeds:
            mx.async_eval(*buffers)
            return None

        eligible = self._controller.draft_eligible_requests(ctx)
        pending_stop: dict[int, tuple[int, list[int]]] = {}
        plans: list[_DraftPlan] = []
        for req_id, state in eligible:
            if state.sampling_params.structured_outputs is not None:
                continue
            seed_row, position, blocks = seeds[req_id]
            # The first draft uses the seed row. Later drafts need writable KV.
            k = min(
                ctx.draft_limit(req_id, state),
                self._max_model_len - position - 2,
                len(blocks) * self._block_size - position,
            )
            if k > 0:
                params = state.sampling_params
                remaining = params.min_tokens - state.generated_tokens
                if remaining > 0 and params.all_stop_token_ids:
                    pending_stop[len(plans)] = (
                        remaining,
                        sorted(params.all_stop_token_ids),
                    )
                plans.append(_DraftPlan(req_id, seed_row, position, blocks, k))
        if not plans:
            mx.async_eval(*buffers)
            return None

        seed_hidden = select_hidden_rows(
            draft_hidden, [plan.seed_row for plan in plans]
        )

        def stop_mask(
            step: int, active: Sequence[int]
        ) -> list[tuple[int, list[int]]] | None:
            # Rows are repacked when shorter draft plans finish.
            if not pending_stop:
                return None
            return [
                (row, pending_stop[i][1])
                for row, i in enumerate(active)
                if i in pending_stop and step < pending_stop[i][0]
            ]

        tokens, step_hidden = self._adapter.sample_greedy(
            seed_hidden, stop_mask(0, range(len(plans)))
        )

        def advance(
            tokens: mx.array, hidden: mx.array, step: int, active: Sequence[int]
        ) -> tuple[mx.array, mx.array]:
            hidden = self._forward(
                tokens,
                hidden,
                [((plans[i].blocks,), plans[i].position + step, 1) for i in active],
                [],
            )
            return self._adapter.sample_greedy(hidden, stop_mask(step, active))

        widths = [plan.k for plan in plans]
        max_k = max(widths)
        limits = widths if min(widths) != max_k else None
        draft_matrix = draft_autoregressive(
            tokens,
            step_hidden,
            num_steps=max_k,
            advance=advance,
            limits=limits,
        )
        return PendingDraftTokens(
            [plan.req_id for plan in plans],
            draft_matrix,
            buffers=buffers,
            limits=limits,
        )
