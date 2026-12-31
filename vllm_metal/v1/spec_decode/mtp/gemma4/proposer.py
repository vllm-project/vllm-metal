# SPDX-License-Identifier: Apache-2.0
"""Draft from the last committed hidden state using Gemma 4's shared KV."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_metal.v1.spec_decode.mtp.gemma4.assistant import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.proposer import (
    NoOwnKVProposer,
    PendingDraftTokens,
    ProposeContext,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )


def build_draft_seeds(
    ctx: ProposeContext, controller: SpeculativeDecodeController
) -> tuple[Gemma4MTPDraftSeed, ...]:
    """Seed the assistant from the last committed target row."""
    eligible = dict(controller.draft_eligible_requests(ctx))
    return tuple(
        Gemma4MTPDraftSeed(
            req_id=span.req_id,
            token_id=eligible[span.req_id].token_ids[-1],
            target_hidden_row=span.start_row + span.count - 1,
            target_position=span.end_pos - 1,
            block_ids=tuple(tuple(group) for group in span.block_ids),
        )
        for span in ctx.committed_spans()
        if span.req_id in eligible
    )


class Gemma4MTPProposer(NoOwnKVProposer):
    """Draft using the in-model Gemma4 MTP assistant.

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

        seeds = build_draft_seeds(ctx, runner._spec_decode_controller)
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
