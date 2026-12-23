# SPDX-License-Identifier: Apache-2.0
"""N-gram (prompt-lookup) speculative decoding proposer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.v1.spec_decode.ngram_matcher import NgramMatcher
from vllm_metal.v1.spec_decode.proposer import NoOwnKVProposer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig

    from vllm_metal.v1.model_runner import RequestState
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )
    from vllm_metal.v1.spec_decode.proposer import ProposeContext

logger = init_logger(__name__)

# Pause lookups after repeated misses so non-repetitive requests skip scans.
_MAX_CONSECUTIVE_MISSES = 8
_COOLDOWN_STEPS = 8


class NgramProposer(NoOwnKVProposer):
    """MetalProposer backed by NgramMatcher with miss-streak throttling."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        controller: SpeculativeDecodeController,
    ) -> None:
        self._controller = controller
        self._miss_streak: dict[str, int] = {}
        self._cooldown: dict[str, int] = {}
        self._pending: dict[str, tuple[int, tuple[int, ...]]] = {}
        self._ngram = NgramMatcher(vllm_config)
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.prompt_lookup_min is not None
        self._prompt_lookup_min = spec.prompt_lookup_min

        logger.info(
            "N-gram speculative decoding enabled "
            "(prompt_lookup=[%d, %d], num_speculative_tokens=%d)",
            spec.prompt_lookup_min,
            spec.prompt_lookup_max,
            spec.num_speculative_tokens,
        )

    @classmethod
    def build(
        cls,
        *,
        vllm_config: VllmConfig,
        controller: SpeculativeDecodeController,
    ) -> NgramProposer:
        return cls(vllm_config=vllm_config, controller=controller)

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        return False

    def release_requests(self, req_ids: set[str]) -> None:
        # Throttle counters survive preemption and clear only when finished.
        del req_ids

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        # Run bookkeeping even when drafting is disabled so reused IDs drop stale state.
        self._prune_finished(ctx.finished_req_ids)
        self._resolve_pending(ctx)

        if ctx.num_speculative_tokens <= 0:
            return None

        drafting = [
            (req_id, state)
            for req_id, state in self._controller.draft_eligible_requests(ctx)
            if not self._on_cooldown(req_id)
        ]
        if not drafting:
            return None

        drafts = self._ngram.propose(
            ctx.num_speculative_tokens,
            [state.token_ids for _, state in drafting],
        )

        req_ids: list[str] = []
        draft_token_ids: list[list[int]] = []
        for (req_id, state), draft in zip(drafting, drafts, strict=True):
            limit = self._draft_limit(ctx, req_id, state)
            if limit is not None and len(draft) > limit:
                draft = draft[:limit]
                if not draft:
                    continue
            if not draft:
                if len(state.token_ids) >= self._prompt_lookup_min:
                    self._record_miss(req_id)
                continue
            self._pending[req_id] = (len(state.token_ids), tuple(draft))
            req_ids.append(req_id)
            draft_token_ids.append(draft)

        if not req_ids:
            return None

        return DraftTokenIds(req_ids=req_ids, draft_token_ids=draft_token_ids)

    @staticmethod
    def _draft_limit(
        ctx: ProposeContext, req_id: str, state: RequestState
    ) -> int | None:
        cap = ctx.draft_caps.get(req_id) if ctx.draft_caps is not None else None
        max_tokens = state.sampling_params.max_tokens
        if max_tokens is None:
            return cap
        # Verification also emits a correction or bonus token (#1078).
        remaining = max(0, max_tokens - state.generated_tokens - 1)
        return remaining if cap is None else min(cap, remaining)

    def _on_cooldown(self, req_id: str) -> bool:
        remaining = self._cooldown.get(req_id, 0)
        if remaining <= 0:
            return False
        if remaining == 1:
            del self._cooldown[req_id]
        else:
            self._cooldown[req_id] = remaining - 1
        return True

    def _record_miss(self, req_id: str) -> None:
        # Cap rather than reset so a retry miss returns straight to cooldown.
        streak = min(self._miss_streak.get(req_id, 0) + 1, _MAX_CONSECUTIVE_MISSES)
        self._miss_streak[req_id] = streak
        if streak >= _MAX_CONSECUTIVE_MISSES:
            self._cooldown[req_id] = _COOLDOWN_STEPS

    def _resolve_pending(self, ctx: ProposeContext) -> None:
        """Score pending drafts that were verified this step."""
        if not self._pending:
            return
        verified_req_ids = {
            segment.req_id for segment in ctx.decode_segments if segment.draft_token_ids
        }
        decode_states = dict(ctx.decode_reqs)
        for req_id in list(self._pending):
            if req_id not in verified_req_ids:
                continue
            state = decode_states.get(req_id)
            if state is None:
                continue
            position, proposed = self._pending.pop(req_id)
            if (
                position < len(state.token_ids)
                and state.token_ids[position] == proposed[0]
            ):
                self._miss_streak.pop(req_id, None)
            else:
                self._record_miss(req_id)

    def _prune_finished(self, finished_req_ids: set[str]) -> None:
        if not finished_req_ids:
            return
        for req_id in finished_req_ids:
            self._miss_streak.pop(req_id, None)
            self._cooldown.pop(req_id, None)
            self._pending.pop(req_id, None)
