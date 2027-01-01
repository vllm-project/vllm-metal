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
) -> tuple[list[Gemma4MTPDraftSeed], list[int]]:
    """Pair each eligible target row with its draft budget."""
    spans = {span.req_id: span for span in ctx.committed_spans()}
    seeds, limits = [], []
    for req_id, state, limit in controller.draft_eligible_requests(ctx):
        span = spans[req_id]
        seeds.append(
            Gemma4MTPDraftSeed(
                req_id=req_id,
                token_id=state.token_ids[-1],
                target_hidden_row=span.start_row + span.count - 1,
                target_position=span.end_pos - 1,
                block_ids=tuple(tuple(group) for group in span.block_ids),
            )
        )
        limits.append(limit)
    return seeds, limits


class Gemma4MTPProposer(NoOwnKVProposer):
    """Read the assistant lazily because KV setup replaces it after loading."""

    def __init__(self, runner: MetalModelRunner) -> None:
        self._runner = runner

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        return bool(decode_segments) or has_final_prefill

    def release_requests(self, req_ids: set[str]) -> None:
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

        seeds, limits = build_draft_seeds(ctx, runner._spec_decode_controller)
        if not seeds:
            return None

        tokens = assistant.propose_draft_token_ids(
            seeds=seeds,
            target_hidden_states=ctx.target_hidden_states,
            embed_target_tokens=runner._target_input_embeddings,
            limits=limits,
        )
        return PendingDraftTokens(
            [seed.req_id for seed in seeds], tokens, limits=limits
        )
