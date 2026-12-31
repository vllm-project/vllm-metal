# SPDX-License-Identifier: Apache-2.0
"""Autoregressive drafting with feedback from the target's hidden states."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    from vllm_metal.v1.spec_decode import PagedDecodeSegment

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

    def sample_greedy(self, logits_hidden: mx.array) -> mx.array: ...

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

        def advance(
            tokens: mx.array, hidden: mx.array, step: int, active: Sequence[int]
        ) -> tuple[mx.array, mx.array]:
            hidden = self._forward(
                tokens,
                hidden,
                [(plans[i].blocks, plans[i].position + step, 1) for i in active],
                [],
            )
            return self._adapter.sample_greedy(hidden), hidden

        widths = [plan.k for plan in plans]
        max_k = max(widths)
        limits = widths if min(widths) != max_k else None
        draft_matrix = draft_autoregressive(
            self._adapter.sample_greedy(step_hidden),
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

    def _draft_length(
        self,
        req_id: str,
        state: RequestState,
        position: int,
        num_blocks: int,
        ctx: ProposeContext,
    ) -> int:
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
        # The first draft uses the seed row. Later drafts need lookahead slots.
        writable = num_blocks * self._block_size - position
        return max(0, min(k, writable))
