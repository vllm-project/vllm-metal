# SPDX-License-Identifier: Apache-2.0
"""Shared proposer contracts and per-step target metadata."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

import mlx.core as mx
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import DraftTokenIds

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import (
        MetalModelRunner,
        PrefillRequest,
        RequestState,
    )
    from vllm_metal.v1.spec_decode import PagedDecodeSegment


def validate_scheduler_blocks(
    req_id: str,
    block_ids: Sequence[int],
    block_size: int,
    *,
    total_positions: int,
) -> None:
    """Check capacity without allocating or changing the scheduler's block table."""
    needed = cdiv(total_positions, block_size)
    if needed > len(block_ids):
        raise RuntimeError(
            f"Draft KV allocation for request {req_id!r} needs "
            f"{needed} blocks for {total_positions} positions, but the "
            f"scheduler supplied {len(block_ids)}."
        )


@dataclass(frozen=True, slots=True)
class CommittedSpan:
    """Target rows retained after sampling, in packed and request coordinates."""

    req_id: str
    start_row: int
    start_pos: int
    count: int
    block_ids: Sequence[Sequence[int]]
    is_prefill: bool

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.count


@dataclass(frozen=True, slots=True)
class ProposeContext:
    """Target rows and committed tokens available to the next draft."""

    target_hidden_states: mx.array | None
    decode_reqs: Sequence[tuple[str, RequestState]]
    decode_segments: Sequence[PagedDecodeSegment]
    decode_token_ids: Sequence[Sequence[int]]
    prefill_reqs: Sequence[PrefillRequest]
    prefill_token_ids: Sequence[int]
    prefill_result_modes: Sequence[str]
    request_states: Mapping[str, RequestState]
    cu_seqlens: Sequence[int]
    num_decode_segments: int
    num_speculative_tokens: int
    # vLLM may reissue a finished ID in this same step. Clear old state first.
    finished_req_ids: set[str]
    target_aux_hidden_states: tuple[mx.array, ...] = ()
    # Hybrid targets cap the next verification span at a state checkpoint.
    draft_caps: Mapping[str, int] | None = None

    def committed_spans(self) -> Iterator[CommittedSpan]:
        """Include intermediate prefills even when no new drafts can be issued."""
        for segment, sampled in zip(
            self.decode_segments, self.decode_token_ids, strict=True
        ):
            # The anchor and accepted drafts have target rows. The correction
            # or bonus token becomes the next anchor.
            yield CommittedSpan(
                segment.req_id,
                segment.start_row,
                segment.cache_start_pos,
                len(sampled),
                segment.block_ids,
                is_prefill=False,
            )
        for i, prefill in enumerate(self.prefill_reqs, self.num_decode_segments):
            yield CommittedSpan(
                prefill.req_id,
                self.cu_seqlens[i],
                prefill.start_pos,
                len(prefill.token_ids),
                prefill.block_ids,
                is_prefill=True,
            )

    def sampled_requests(self) -> Iterator[tuple[str, RequestState, Sequence[int]]]:
        """Yield the tokens just committed by decode or final prefill."""
        for (req_id, state), tokens in zip(
            self.decode_reqs, self.decode_token_ids, strict=True
        ):
            if tokens:
                yield req_id, state, tokens

        for i, (prefill, mode) in enumerate(
            zip(self.prefill_reqs, self.prefill_result_modes, strict=True)
        ):
            if mode == "intermediate":
                continue
            yield (
                prefill.req_id,
                self.request_states[prefill.req_id],
                (self.prefill_token_ids[i],),
            )


def draft_autoregressive[H: (mx.array, None)](
    tokens: mx.array,
    hidden: H,
    *,
    limits: Sequence[int],
    advance: Callable[[mx.array, H, int, Sequence[int]], tuple[mx.array, H]],
) -> mx.array:
    """Drop rows at their limits and restore request order in each output column."""
    batch = tokens.shape[0]
    active: Sequence[int] = range(batch)
    columns = [tokens]
    next_exit = min(limits)
    output_rows = None
    for step in range(1, max(limits)):
        if step == next_exit:
            keep = [j for j, i in enumerate(active) if limits[i] > step]
            index = mx.array(keep, dtype=mx.int32)
            tokens = mx.take(tokens, index, axis=0)
            if hidden is not None:
                hidden = mx.take(hidden, index, axis=0)
            active = [active[j] for j in keep]
            output_rows = mx.array(active, dtype=mx.int32)
            next_exit = min(limits[i] for i in active)
        tokens, hidden = advance(tokens, hidden, step, active)
        if output_rows is None:
            columns.append(tokens)
        else:
            col = mx.zeros((batch,), dtype=tokens.dtype)
            col[output_rows] = tokens
            columns.append(col)
    return mx.stack(columns, axis=1)


class PendingDraftTokens:
    """Schedule a device proposal and materialize it once at handoff."""

    def __init__(
        self,
        req_ids: list[str],
        tokens: mx.array,
        *,
        buffers: Sequence[mx.array] = (),
        limits: list[int] | None = None,
        on_ready: Callable[[list[list[int]]], None] | None = None,
    ) -> None:
        mx.async_eval(tokens, *buffers)
        self.req_ids = req_ids
        self._tokens = tokens
        self._limits = limits if limits and min(limits) < tokens.shape[1] else None
        self._on_ready = on_ready

    @cached_property
    def draft_token_ids(self) -> list[list[int]]:
        """Keep the same editable rows if a probe reads them before hand-off."""
        rows: list[list[int]] = self._tokens.tolist()  # type: ignore[assignment]
        if self._limits is not None:
            rows = [row[:limit] for row, limit in zip(rows, self._limits, strict=True)]
        if self._on_ready is not None:
            self._on_ready(rows)
        return rows


class MetalProposer(Protocol):
    """Uniform drafting seam."""

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        """Whether the runner must collect target hidden states for this drafter."""
        ...

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | PendingDraftTokens | None:
        """Return pending device tokens without waiting for the GPU.

        Only CPU proposers (n-gram) return host IDs directly. The runner
        reads device tokens in ``take_draft_token_ids``.
        """
        ...

    def release_requests(self, req_ids: set[str]) -> None:
        """Clear per-request drafter state on eviction or preemption.

        The runner calls this before a request can reuse an ID or recompute
        its prefix. Physical KV blocks remain scheduler-owned; a stateless
        proposer is a no-op.
        """
        ...

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        """Return KV specs for the layers the proposer adds to the scheduler."""
        ...

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: Sequence[int],
        max_model_len: int,
    ) -> None:
        """Attach the scheduler's draft KV pool, if any."""
        ...

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Include proposer allocations in the runner's memory profile."""
        ...


class NoOwnKVProposer:
    """Defaults for proposers that own no scheduler-visible KV layers.

    N-gram holds no KV, Gemma4 MTP shares the target's, and the draft-model
    group comes from ``cache_policy._draft_layer_specs``. Inherit this instead
    of restating the three no-op seam members.
    """

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        return {}

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: Sequence[int],
        max_model_len: int,
    ) -> None:
        pass

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        pass
