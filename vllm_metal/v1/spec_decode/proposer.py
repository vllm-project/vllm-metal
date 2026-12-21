# SPDX-License-Identifier: Apache-2.0
"""Proposer seam for Metal speculative decoding.

The model runner owns a single :class:`MetalProposer` and drives drafting
through its uniform :meth:`MetalProposer.propose` call, mirroring vLLM's
polymorphic ``self.drafter``. Gemma4 MTP and draft-model speculative decoding
are interchangeable implementations; the runner holds no per-method knowledge.

The shared *verify* half stays in
:class:`vllm_metal.v1.spec_decode.SpeculativeDecodeController`
(``build_decode_segments`` + ``verify_greedy``); only the *propose* half is
polymorphic here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

import mlx.core as mx
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import DraftTokenIds

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import (
        MetalModelRunner,
        PrefillRequest,
        RequestState,
    )
    from vllm_metal.v1.spec_decode import PagedDecodeSegment


# Ingests at or below this size are submitted as expanded decode rows instead
# of a prefill segment (see _ingest_and_draft_first). Keeps small steady-state
# ingests on decode and full-prompt catch-up on the tiled prefill kernel.
_DECODE_INGEST_MAX_TOKENS = 16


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
class ProposeContext:
    """Per-step state a proposer may consume to draft the next tokens.

    Carries everything computed during target sampling that a drafter needs.
    Long-lived collaborators (models, caches, the assistant runtime) are held
    by the proposer implementation itself, not here.
    """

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
    # Request ids the scheduler finished this step. vLLM can hand a finished
    # id straight back out to a new request in the same step, so a proposer
    # that keeps its own per-request state must clear against this, not
    # against absence from request_states (which the new request repopulates
    # under the same id).
    finished_req_ids: set[str]
    target_aux_hidden_states: tuple[mx.array, ...] = ()
    # Per-request cap on draft length for the NEXT step (req_id -> max
    # drafts). Set for hybrid align-mode targets: a verify span must not
    # cross a state-checkpoint block boundary, or the checkpoint left behind
    # would hold a state at the wrong depth for prefix reuse. Proposers trim
    # to the cap; None or missing means uncapped.
    draft_caps: Mapping[str, int] | None = None


class PendingDraftTokens:
    """Submit a GPU proposal now and read it once at the runner hand-off."""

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
        self._limits = limits
        self._on_ready = on_ready

    @property
    def is_resolved(self) -> bool:
        """Whether host token IDs have already been materialized."""
        return "draft_token_ids" in self.__dict__

    def row_limit(self, row: int) -> int:
        """Maximum draft count valid for ``row``."""
        if self._limits is not None:
            return self._limits[row]
        return int(self._tokens.shape[1]) if self._tokens.ndim >= 2 else 0

    def placeholder_token_ids(self) -> list[list[int]]:
        """Width-accurate zero placeholders for deferred scheduler handoff."""
        return [[0] * self.row_limit(row) for row in range(len(self.req_ids))]

    def token_slice(self, row: int, count: int) -> mx.array:
        """Lazy device slice of ``count`` proposed tokens for ``row``."""
        return self._tokens[row, :count].astype(mx.int32)

    @cached_property
    def draft_token_ids(self) -> list[list[int]]:
        """Keep the same editable rows if a probe reads them before hand-off."""
        rows: list[list[int]] = self._tokens.tolist()  # type: ignore[assignment]
        if self._on_ready is not None:
            self._on_ready(rows)
        if self._limits is None:
            return rows
        return [row[:limit] for row, limit in zip(rows, self._limits, strict=True)]


@dataclass(frozen=True, slots=True)
class DeferredStepDrafts:
    """Deferred proposals scheduled in one target verification step."""

    entries: Mapping[str, tuple[PendingDraftTokens, int]]

    def assemble_input_ids(
        self,
        all_token_ids: Sequence[int],
        decode_segments: Sequence[PagedDecodeSegment],
    ) -> mx.array:
        """Splice lazy device draft slices into the step's packed input row."""
        positions: list[int] = []
        slices: list[mx.array] = []
        cursor = 0
        for segment in decode_segments:
            n_draft = len(segment.draft_token_ids)
            entry = self.entries.get(segment.req_id)
            if n_draft and entry is not None:
                pending, row = entry
                positions.extend(range(cursor + 1, cursor + 1 + n_draft))
                slices.append(pending.token_slice(row, n_draft))
            cursor += segment.num_query_tokens
        base = mx.array(all_token_ids, dtype=mx.int32)
        if not slices:
            return base[None, :]
        draft_ids = slices[0] if len(slices) == 1 else mx.concatenate(slices, axis=0)
        updated = mx.put_along_axis(
            base, mx.array(positions, dtype=mx.int32), draft_ids, axis=0
        )
        return updated[None, :]

    def resolve_segments(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        scheduled_spec_tokens: dict[str, list[int]],
    ) -> tuple[PagedDecodeSegment, ...]:
        """Materialize host draft token IDs right before greedy verification."""
        resolved: list[PagedDecodeSegment] = []
        for segment in decode_segments:
            n_draft = len(segment.draft_token_ids)
            entry = self.entries.get(segment.req_id)
            if not n_draft or entry is None:
                resolved.append(segment)
                continue
            pending, row = entry
            draft_ids = tuple(int(t) for t in pending.draft_token_ids[row][:n_draft])
            if segment.req_id in scheduled_spec_tokens:
                scheduled_spec_tokens[segment.req_id][:] = draft_ids
            resolved.append(
                replace(
                    segment,
                    input_token_ids=(segment.input_token_ids[0], *draft_ids),
                    draft_token_ids=draft_ids,
                )
            )
        return tuple(resolved)


class DeferredDraftTracker:
    """Track unmaterialized GPU draft proposals across the scheduler handoff.

    When ``take_draft_token_ids`` defers a :class:`PendingDraftTokens`, the
    scheduler receives width-accurate zero placeholders without waiting for the
    GPU draft forward. The next step that schedules those requests splices the
    device draft slices directly into ``input_ids`` so target graph build and
    Metal command encoding overlap the in-flight draft forward; host token IDs
    and any ``on_ready`` callback resolve before greedy verification.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[PendingDraftTokens, int]] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._entries)

    def defer(self, pending: PendingDraftTokens) -> DraftTokenIds:
        for row, req_id in enumerate(pending.req_ids):
            prior = self._entries.pop(req_id, None)
            if prior is not None:
                _ = prior[0].draft_token_ids
            self._entries[req_id] = (pending, row)
        return DraftTokenIds(
            req_ids=pending.req_ids,
            draft_token_ids=pending.placeholder_token_ids(),
        )

    def discard(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._entries.pop(req_id, None)

    def flush(self) -> None:
        seen: set[int] = set()
        for pending, _ in self._entries.values():
            if id(pending) not in seen:
                seen.add(id(pending))
                _ = pending.draft_token_ids
        self._entries.clear()

    def consume_step(
        self,
        decode_reqs: Sequence[tuple[str, object]],
        active_spec_tokens: dict[str, tuple[int, ...]],
        scheduled_spec_tokens: dict[str, list[int]],
        *,
        allow_lazy_input: bool,
    ) -> DeferredStepDrafts | None:
        if not self._entries:
            return None
        step_entries: dict[str, tuple[PendingDraftTokens, int]] = {}
        for req_id, _ in decode_reqs:
            entry = self._entries.pop(req_id, None)
            if entry is None:
                continue
            pending, row = entry
            scheduled = active_spec_tokens.get(req_id, ())
            if not scheduled:
                _ = pending.draft_token_ids
                continue
            limit = pending.row_limit(row)
            if len(scheduled) > limit:
                raise ValueError(
                    f"Scheduled {len(scheduled)} draft tokens for {req_id!r}, "
                    f"exceeding deferred proposal budget {limit}"
                )
            if allow_lazy_input:
                step_entries[req_id] = (pending, row)
            else:
                resolved = tuple(
                    int(t) for t in pending.draft_token_ids[row][: len(scheduled)]
                )
                active_spec_tokens[req_id] = resolved
                if req_id in scheduled_spec_tokens:
                    scheduled_spec_tokens[req_id][:] = resolved
        return DeferredStepDrafts(step_entries) if step_entries else None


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
        """Scheduler-visible KV specs for layers the proposer owns beyond the
        target model's (and the draft-model group cache_policy already adds).

        ``{}`` for proposers that draft over the target's own KV or hold no
        KV at all — n-gram, draft-model, and in-model MTP all qualify; only a
        proposer with dedicated scheduler-visible layers (DFlash/DSpark) reports
        specs and is then bound via :meth:`bind_cache`.
        """
        ...

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: Sequence[int],
        max_model_len: int,
    ) -> None:
        """Attach the scheduler-owned KV pool for the proposer's own layers.

        ``group_index`` lists the scheduler cache groups of those layers in
        layer order. Called only when :meth:`kv_specs` reported a non-empty
        set; no-op otherwise.
        """
        ...

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Materialize the proposer's own allocations during memory profiling.

        No-op for proposers whose memory is already covered by the target's
        warmup; a proposer that builds extra buffers on first use (DFlash's
        captured-feature projection and block drafting) realizes them here so
        the profile sees them.
        """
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


class Gemma4MTPProposer(NoOwnKVProposer):
    """:class:`MetalProposer` backed by the in-model Gemma4 MTP assistant.

    The assistant is read lazily from the runner: cache setup replaces it with
    a KV-sharing-bound instance (see ``cache_policy.install_gemma4_mtp_kv_sharing``)
    after model load, so capturing it at construction time would pin the
    pre-sharing object.
    """

    def __init__(self, runner: MetalModelRunner) -> None:
        self._runner = runner

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        # The assistant consumes the previous target step's hidden states for
        # decode and final-prefill rows; intermediate prefill chunks never
        # sample, so they cannot seed a draft.
        return bool(decode_segments) or has_final_prefill

    def release_requests(self, req_ids: set[str]) -> None:
        # The assistant reads the target's paged KV (released by the runtime);
        # the proposer holds no per-request state of its own.
        del req_ids

    def propose(self, ctx: ProposeContext) -> PendingDraftTokens | None:
        if ctx.num_speculative_tokens <= 0:
            return None

        runner = self._runner
        assistant = runner._gemma4_mtp_assistant
        if (
            assistant is None
            or not assistant.forward_ready
            or ctx.target_hidden_states is None
        ):
            return None

        seeds = runner._spec_decode_controller.build_gemma4_mtp_draft_seeds(
            decode_reqs=ctx.decode_reqs,
            decode_segments=ctx.decode_segments,
            decode_token_ids=ctx.decode_token_ids,
            prefill_reqs=ctx.prefill_reqs,
            prefill_token_ids=ctx.prefill_token_ids,
            prefill_result_modes=ctx.prefill_result_modes,
            request_states=ctx.request_states,
            cu_seqlens=ctx.cu_seqlens,
            num_decode_segments=ctx.num_decode_segments,
        )
        if not seeds:
            return None

        tokens = assistant.propose_draft_token_ids(
            seeds=seeds,
            target_hidden_states=ctx.target_hidden_states,
            # Each recurrence step embeds its own drafted token, so the
            # runtime needs the target's backbone-width table, not one
            # pre-computed row block.
            embed_target_tokens=runner._target_input_embeddings,
            num_speculative_tokens=ctx.num_speculative_tokens,
        )
        return PendingDraftTokens([seed.req_id for seed in seeds], tokens)
