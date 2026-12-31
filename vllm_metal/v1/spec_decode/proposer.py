# SPDX-License-Identifier: Apache-2.0
"""Proposer seam for Metal speculative decoding.

The model runner owns a single :class:`MetalProposer` and drives drafting
through its uniform :meth:`MetalProposer.propose` call, mirroring vLLM's
polymorphic ``self.drafter``. Gemma4 MTP and draft-model speculative decoding
are interchangeable implementations; the runner holds no per-method knowledge.

The shared *verify* half stays in
:class:`vllm_metal.v1.spec_decode.SpeculativeDecodeController`
(``build_decode_segments`` + ``verify``); only the *propose* half is
polymorphic here.
"""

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

    def draft_limit(self, req_id: str, state: RequestState) -> int:
        """Maximum drafts the target can verify for this request next step."""
        limit = self.num_speculative_tokens
        if self.draft_caps is not None:
            limit = min(limit, self.draft_caps.get(req_id, limit))
        max_tokens = state.sampling_params.max_tokens
        if max_tokens is not None:
            # Leave room for the correction or bonus token.
            limit = min(limit, max_tokens - state.generated_tokens - 1)
        return max(0, limit)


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

    @cached_property
    def draft_token_ids(self) -> list[list[int]]:
        """Keep the same editable rows if a probe reads them before hand-off."""
        rows: list[list[int]] = self._tokens.tolist()  # type: ignore[assignment]
        if self._on_ready is not None:
            self._on_ready(rows)
        if self._limits is None:
            return rows
        return [row[:limit] for row, limit in zip(rows, self._limits, strict=True)]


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
        KV at all — n-gram, draft-model, and Gemma4 MTP. Qwen MTP, DFlash and
        DSpark report their own layers and bind them via :meth:`bind_cache`.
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

        seeds = runner._spec_decode_controller.build_gemma4_mtp_draft_seeds(ctx)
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
