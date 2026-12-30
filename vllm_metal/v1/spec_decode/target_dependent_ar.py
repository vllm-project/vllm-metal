# SPDX-License-Identifier: Apache-2.0
"""Shared autoregressive proposer for target-dependent drafters (MTP / EAGLE).

Each paged KV entry at position ``p`` pairs token ``t[p + 1]`` with the target
hidden state at ``p`` (aligned with vLLM's one-token MTP hash lookahead).
Every committed row ingests; speculative entries from steps ``2..K`` are
overwritten by the next step's committed ingest.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_metal.attention.context import clear_context, prepare_unified
from vllm_metal.v1.spec_decode.proposer import PendingDraftTokens, ProposeContext

if TYPE_CHECKING:
    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

logger = init_logger(__name__)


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
        self, logits_hidden: mx.array, mask: list[tuple[int, list[int]]] | None = None
    ) -> mx.array:
        """Greedy draft tokens; ``mask`` lists (row, stop token ids) to censor."""
        ...

    def profile_warmup(self, tokens: mx.array, max_num_seqs: int) -> None: ...


@dataclass(frozen=True, slots=True)
class _DraftPlan:
    req_id: str
    seed_row: int
    position: int
    blocks: list[int]
    k: int


def _gather_rows(
    tensor: mx.array,
    rows: list[int],
    *,
    contiguous: bool,
) -> mx.array:
    count = len(rows)
    if contiguous:
        start = rows[0]
        if start == 0 and count == tensor.shape[0]:
            return tensor
        return tensor[start : start + count]
    return mx.take(tensor, mx.array(rows, dtype=mx.int32), axis=0)


class TargetDependentARProposer:
    """:class:`~vllm_metal.v1.spec_decode.proposer.MetalProposer` for
    target-dependent autoregressive drafters over scheduler-owned paged KV."""

    def __init__(
        self,
        *,
        adapter: TargetDependentARAdapter,
        runner: MetalModelRunner,
        controller: SpeculativeDecodeController,
    ) -> None:
        self._adapter = adapter
        self._runner = runner
        self._controller = controller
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
        """Attach the drafter's layers to their scheduler-owned KV group."""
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
        rows: list[int] = []
        contiguous = True
        decode_specs: list[tuple[list[int], int, int]] = []
        prefill_specs: list[tuple[list[int], int, int]] = []
        # req_id -> (packed row of its newest entry, that entry's position,
        # its scheduler block table)
        seeds: dict[str, tuple[int, int, list[int]]] = {}

        for segment, sampled in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            span_len = len(sampled)
            accepted = span_len - 1
            blocks = list(segment.block_ids[self._block_ids_index])
            tokens.extend(segment.draft_token_ids[:accepted])
            tokens.append(int(sampled[-1]))
            seg_start = segment.start_row
            if rows and seg_start != rows[-1] + 1:
                contiguous = False
            rows.extend(range(seg_start, seg_start + span_len))
            decode_specs.append((blocks, segment.cache_start_pos, span_len))
            seeds[segment.req_id] = (
                len(tokens) - 1,
                segment.cache_start_pos + accepted,
                blocks,
            )

        num_decode = ctx.num_decode_segments
        for i, (prefill, mode) in enumerate(
            zip(ctx.prefill_reqs, ctx.prefill_result_modes, strict=True)
        ):
            count = len(prefill.token_ids)
            end = prefill.start_pos + count
            if mode == "intermediate":
                # Scheduler never ends a chunk within the MTP prefill lookahead.
                lookahead = ctx.request_states[prefill.req_id].token_ids[end]
            else:
                lookahead = ctx.prefill_token_ids[i]
            blocks = list(prefill.block_ids[self._block_ids_index])
            tokens.extend(prefill.token_ids[1:])
            tokens.append(int(lookahead))
            seg_start = ctx.cu_seqlens[num_decode + i]
            if rows and seg_start != rows[-1] + 1:
                contiguous = False
            rows.extend(range(seg_start, seg_start + count))
            prefill_specs.append((blocks, count, prefill.start_pos))
            if mode != "intermediate":
                seeds[prefill.req_id] = (len(tokens) - 1, end - 1, blocks)

        if not tokens:
            return None

        ingest_hidden = _gather_rows(hidden, rows, contiguous=contiguous)
        draft_hidden = self._forward(tokens, ingest_hidden, decode_specs, prefill_specs)
        return self._draft(draft_hidden, seeds, ctx)

    def _forward(
        self,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
        decode_specs: list[tuple[list[int], int, int]],
        prefill_specs: list[tuple[list[int], int, int]],
    ) -> mx.array:
        ids = (
            tokens if isinstance(tokens, mx.array) else mx.array(tokens, mx.int32)
        ).reshape(1, -1)
        prepare_unified(
            decode_specs,
            prefill_specs,
            self._block_size,
            merge_verify_windows=self._runner.merge_verify_windows,
        )
        try:
            return self._adapter.forward_step(ids, hidden)
        finally:
            clear_context()

    def _draft(
        self,
        draft_hidden: mx.array,
        seeds: dict[str, tuple[int, int, list[int]]],
        ctx: ProposeContext,
    ) -> PendingDraftTokens | None:
        assert self._storage is not None
        buffers = self._storage.buffers
        if ctx.num_speculative_tokens <= 0 or not seeds:
            mx.async_eval(*buffers)
            return None

        eligible = self._controller.draft_eligible_requests(ctx)
        # Requests still below min_tokens: the sampler suppresses their stop
        # tokens, so the drafter masks them too. Verification masks them as
        # well; this only saves rejections. Values are (min_tokens, stop ids,
        # output count at propose time, which includes this step's samples).
        pending_stop: dict[str, tuple[int, list[int], int]] = {}
        for req_id, state in eligible:
            min_tokens = state.sampling_params.min_tokens or 0
            stop_ids = sorted(state.sampling_params.all_stop_token_ids)
            if min_tokens > 0 and stop_ids:
                pending_stop[req_id] = (min_tokens, stop_ids, state.generated_tokens)
        plans: list[_DraftPlan] = []
        for req_id, state in eligible:
            # Grammar-constrained requests stay on the target's sampler.
            if state.sampling_params.structured_outputs is not None:
                continue
            seed_row, position, blocks = seeds[req_id]
            k = self._draft_length(req_id, state, position, len(blocks), ctx)
            if k > 0:
                plans.append(_DraftPlan(req_id, seed_row, position, blocks, k))
        if not plans:
            mx.async_eval(*buffers)
            return None

        seed_rows = [plan.seed_row for plan in plans]
        seed_contiguous = all(
            seed_rows[i] == seed_rows[0] + i for i in range(1, len(seed_rows))
        )
        step_hidden = _gather_rows(draft_hidden, seed_rows, contiguous=seed_contiguous)
        max_k = max(plan.k for plan in plans)
        min_k = min(plan.k for plan in plans)
        num_plans = len(plans)
        active = list(range(num_plans))

        def stop_mask(draft_step: int) -> list[tuple[int, list[int]]] | None:
            """Rows whose draft token is still below ``min_tokens``.

            Draft step ``draft_step`` (1-based) lands at output index
            ``generated + draft_step - 1``; while that index is below the
            request's ``min_tokens`` its stop tokens stay masked.
            """
            masked = []
            for j, i in enumerate(active):
                info = pending_stop.get(plans[i].req_id)
                if info is None:
                    continue
                min_tokens, stop_ids, generated = info
                if generated + draft_step - 1 < min_tokens:
                    masked.append((j, stop_ids))
            return masked or None

        step_tokens = self._adapter.sample_greedy(step_hidden, stop_mask(1))
        columns: list[mx.array] = [step_tokens]
        for step in range(1, max_k):
            keep = [j for j, i in enumerate(active) if plans[i].k > step]
            if len(keep) != len(active):
                index = mx.array(keep, dtype=mx.int32)
                step_tokens = mx.take(step_tokens, index, axis=0)
                step_hidden = mx.take(step_hidden, index, axis=0)
                active = [active[j] for j in keep]
            step_hidden = self._forward(
                step_tokens,
                step_hidden,
                [(plans[i].blocks, plans[i].position + step, 1) for i in active],
                [],
            )
            step_tokens = self._adapter.sample_greedy(step_hidden, stop_mask(step + 1))
            if len(active) == num_plans:
                columns.append(step_tokens)
            else:
                col = mx.zeros((num_plans,), dtype=mx.int32)
                col[mx.array(active, dtype=mx.int32)] = step_tokens
                columns.append(col)

        draft_matrix = mx.stack(columns, axis=1)
        limits = None if min_k == max_k else [plan.k for plan in plans]
        return PendingDraftTokens(
            [plan.req_id for plan in plans],
            draft_matrix,
            buffers=buffers,
            limits=limits,
        )

    def _draft_length(
        self,
        req_id: str,
        state: RequestState,
        position: int,
        num_blocks: int,
        ctx: ProposeContext,
    ) -> int:
        """Drafts for a request whose newest entry sits at ``position``.

        Draft step ``j`` writes the entry at ``position + j``; the scheduler
        reserves ``num_lookahead_tokens`` slots past the verify span for them,
        unless it withheld the lookahead (e.g. for an async KV load).
        """
        k = ctx.num_speculative_tokens
        cap = ctx.draft_caps.get(req_id) if ctx.draft_caps is not None else None
        if cap is not None:
            k = min(k, cap)
        max_tokens = state.sampling_params.max_tokens
        if max_tokens is not None:
            # Verification also emits a correction or bonus token (#1078).
            k = min(k, max_tokens - state.generated_tokens - 1)
        # The next verify span ends at position + 1 + k.
        k = min(k, self._max_model_len - position - 2)
        writable = num_blocks * self._block_size - position
        return max(0, min(k, writable))
