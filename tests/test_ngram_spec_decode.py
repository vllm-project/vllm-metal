# SPDX-License-Identifier: Apache-2.0
"""N-gram matching, draft eligibility and per-request throttling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams

from vllm_metal.v1.model_runner import PrefillRequest, RequestState
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.spec_decode import ngram_proposer as ngram_mod
from vllm_metal.v1.spec_decode.ngram_proposer import NgramProposer
from vllm_metal.v1.spec_decode.proposer import ProposeContext


def _proposer(
    *,
    prompt_lookup_min: int = 2,
    prompt_lookup_max: int = 3,
    max_model_len: int = 512,
) -> NgramProposer:
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            prompt_lookup_min=prompt_lookup_min,
            prompt_lookup_max=prompt_lookup_max,
            num_speculative_tokens=3,
        ),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )
    return NgramProposer(
        vllm_config=vllm_config,
        controller=SpeculativeDecodeController(),
    )


def _request_state(
    token_ids: list[int], *, temperature: float = 0.0, generated_tokens: int = 1
) -> RequestState:
    return RequestState(
        token_ids=list(token_ids),
        prompt_len=len(token_ids) - generated_tokens,
        sampling_params=SamplingParams(temperature=temperature),
        generated_tokens=generated_tokens,
    )


def _context(
    *,
    decode_reqs: list[tuple[str, RequestState]] | None = None,
    decode_token_ids: list[list[int]] | None = None,
    scheduled_drafts: dict[str, list[int]] | None = None,
    prefill_reqs: list[tuple[str, RequestState]] | None = None,
    prefill_result_modes: list[str] | None = None,
    request_states: dict[str, RequestState] | None = None,
    num_speculative_tokens: int = 3,
    finished_req_ids: set[str] | None = None,
    draft_caps: dict[str, int] | None = None,
) -> ProposeContext:
    decode_reqs = decode_reqs or []
    prefill_reqs = prefill_reqs or []
    if decode_token_ids is None:
        decode_token_ids = [[state.token_ids[-1]] for _, state in decode_reqs]
    if request_states is None:
        request_states = dict(decode_reqs + prefill_reqs)
    return ProposeContext(
        target_hidden_states=None,
        decode_reqs=decode_reqs,
        decode_segments=SpeculativeDecodeController().build_decode_segments(
            decode_reqs, scheduled_drafts, {}
        ),
        decode_token_ids=decode_token_ids,
        prefill_reqs=[
            PrefillRequest(
                req_id=req_id,
                token_ids=state.token_ids[:-1],
                sampling_params=state.sampling_params,
                block_ids=state.block_ids,
                generator=None,
                prompt_len=state.prompt_len,
                start_pos=0,
                full_prompt_token_ids=None,
            )
            for req_id, state in prefill_reqs
        ],
        prefill_token_ids=[state.token_ids[-1] for _, state in prefill_reqs],
        prefill_result_modes=prefill_result_modes or ["final"] * len(prefill_reqs),
        request_states=request_states,
        cu_seqlens=[],
        num_decode_segments=len(decode_reqs),
        num_speculative_tokens=num_speculative_tokens,
        finished_req_ids=finished_req_ids or set(),
        draft_caps=draft_caps,
    )


class TestNgramMatcher:
    @pytest.mark.parametrize(
        ("history", "k", "max_model_len", "expected"),
        [
            pytest.param(
                [1, 2, 3, 9, 5, 2, 3, 7, 1, 2, 3], 3, 64, [9, 5, 2], id="longest-match"
            ),
            pytest.param(
                [1, 2, 7, 1, 2, 8, 1, 2], 3, 64, [7, 1, 2], id="earliest-equal-match"
            ),
            pytest.param([1, 2, 3, 1, 2], 5, 64, [3, 1, 2], id="history-end"),
            pytest.param([1, 2, 3, 1, 2], 3, 6, [3], id="max-model-len"),
            pytest.param([1, 2, 3, 2], 3, 64, [], id="match-below-min-n"),
            pytest.param([1], 3, 64, [], id="history-below-min-n"),
        ],
    )
    def test_drafts_tokens_after_longest_suffix_match(
        self, history, k, max_model_len, expected
    ) -> None:
        matcher = _proposer(max_model_len=max_model_len)._ngram

        assert matcher.propose(k, [history]) == [expected]

    def test_ragged_empty_and_max_model_len_sequences(self) -> None:
        """Ragged lists/ndarrays, empty histories, and max-length sequences match independently."""
        matcher = _proposer(max_model_len=64)._ngram
        assert matcher.propose(
            3,
            [
                [1, 2, 3, 1, 2],
                np.array([5, 6, 7, 8], dtype=np.int32),
                [],
            ],
        ) == [[3, 1, 2], [], []]

        at_limit = _proposer(max_model_len=5)._ngram
        assert at_limit.propose(3, [[1, 2, 3, 1, 2]]) == [[]]


class TestNgramProposer:
    def test_never_needs_target_hidden_states(self) -> None:
        proposer = _proposer()
        assert proposer.needs_target_hidden_states([], has_final_prefill=False) is False
        assert proposer.needs_target_hidden_states([], has_final_prefill=True) is False

    @pytest.mark.parametrize("width,expected", [(1, [3]), (3, [3, 1, 2])])
    def test_scheduler_limits_the_matched_continuation(self, width, expected) -> None:
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        ctx = _context(decode_reqs=[("r0", state)], num_speculative_tokens=width)

        drafts = _proposer().propose(ctx)

        assert drafts is not None
        assert drafts.req_ids == ["r0"]
        assert drafts.draft_token_ids == [expected]

    @pytest.mark.parametrize("positional_cap,max_tokens", [(1, None), (1, 5), (3, 3)])
    def test_draft_caps_take_the_tighter_bound(
        self, positional_cap, max_tokens
    ) -> None:
        # The match yields three tokens. With one output already committed,
        # max_tokens=5/3 leaves a draft budget of 3/1, respectively.
        proposer = _proposer()
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        state.sampling_params.max_tokens = max_tokens
        ctx = _context(decode_reqs=[("r0", state)], draft_caps={"r0": positional_cap})

        drafts = proposer.propose(ctx)

        assert drafts is not None
        assert drafts.req_ids == ["r0"]
        assert drafts.draft_token_ids == [[3]]

    def test_draft_cap_to_empty_is_not_miss_evidence(self) -> None:
        proposer = _proposer()
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        capped = _context(decode_reqs=[("r0", state)], draft_caps={"r0": 0})

        for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES):
            assert proposer.propose(capped) is None

        uncapped = _context(decode_reqs=[("r0", state)])
        drafts = proposer.propose(uncapped)
        assert drafts is not None
        assert drafts.draft_token_ids == [[3, 1, 2]]

    def test_empty_context_returns_none(self) -> None:
        assert _proposer().propose(_context()) is None

    def test_skips_request_without_sampled_tokens(self) -> None:
        proposer = _proposer()
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        # An empty sampled-ids entry marks a row that did not decode this step.
        ctx = _context(decode_reqs=[("r0", state)], decode_token_ids=[[]])

        assert proposer.propose(ctx) is None

    @pytest.mark.parametrize("temperature,max_tokens", [(0.8, 16), (0.0, 1)])
    def test_skips_ineligible_request(self, temperature, max_tokens) -> None:
        proposer = _proposer()
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2], temperature=temperature)
        state.sampling_params.max_tokens = max_tokens
        ctx = _context(decode_reqs=[("r0", state)])

        assert proposer.propose(ctx) is None

    @pytest.mark.parametrize(
        "max_tokens,eos_token_id,mode,expected",
        [
            (16, 2, "final", [6, 4, 5]),
            (16, 5, "final", []),
            (2, 2, "final", []),
            (16, 2, "intermediate", []),
        ],
        ids=["live", "eos", "only-bonus-fits", "intermediate"],
    )
    def test_prefill_eligibility(
        self, max_tokens, eos_token_id, mode, expected
    ) -> None:
        state = _request_state([4, 5, 6, 4, 5, 6, 4, 5])
        state.sampling_params.max_tokens = max_tokens
        state.sampling_params.update_from_generation_config(
            {}, eos_token_id=eos_token_id
        )
        ctx = _context(prefill_reqs=[("p0", state)], prefill_result_modes=[mode])

        drafts = _proposer().propose(ctx)

        if expected:
            assert drafts is not None
            assert drafts.req_ids == ["p0"]
            assert drafts.draft_token_ids == [expected]
        else:
            assert drafts is None

    def test_mixed_batch_drops_unmatched_keeps_matched(self) -> None:
        proposer = _proposer()
        matched = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        unmatched = _request_state([7, 8, 9])
        ctx = _context(decode_reqs=[("r0", matched), ("r1", unmatched)])

        drafts = proposer.propose(ctx)

        # Only the matched request appears; the kernel returned [] for r1.
        assert drafts is not None
        assert drafts.req_ids == ["r0"]
        assert drafts.draft_token_ids == [[3, 1, 2]]

    def test_mixed_output_budgets_preserve_request_alignment(self) -> None:
        proposer = _proposer()
        short = _request_state([1, 2, 3, 1, 2, 3, 1, 2], generated_tokens=2)
        last = _request_state([4, 5, 6, 4, 5, 6, 4, 5], generated_tokens=3)
        full = _request_state([7, 8, 9, 7, 8, 9, 7, 8])
        short.sampling_params.max_tokens = last.sampling_params.max_tokens = 4
        # Drop the middle row; distinct histories expose any shifted IDs.
        ctx = _context(decode_reqs=[("r0", short), ("r1", last), ("r2", full)])

        drafts = proposer.propose(ctx)

        assert drafts is not None
        assert drafts.req_ids == ["r0", "r2"]
        assert drafts.draft_token_ids == [[3], [9, 7, 8]]

    def test_drops_prefill_already_seen_as_decode(self) -> None:
        # A request present in both decode and prefill lists must draft once.
        proposer = _proposer()
        state = _request_state([1, 2, 3, 1, 2, 3, 1, 2])
        ctx = _context(decode_reqs=[("r0", state)], prefill_reqs=[("r0", state)])

        drafts = proposer.propose(ctx)

        assert drafts is not None
        assert drafts.req_ids == ["r0"]


class TestNgramMissThrottle:
    def test_cooldown_skips_scans_and_restarts_on_a_failed_retry(self) -> None:
        proposer = _proposer()
        miss = _context(decode_reqs=[("r", _request_state([7, 8, 9]))])
        match = _context(decode_reqs=[("r", _request_state([1, 2, 3, 1, 2]))])

        with patch.object(
            proposer._ngram, "propose", wraps=proposer._ngram.propose
        ) as lookup:
            for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES):
                assert proposer.propose(miss) is None
            assert lookup.call_count == ngram_mod._MAX_CONSECUTIVE_MISSES

            for retry in (miss, match):
                lookup.reset_mock()
                for _ in range(ngram_mod._COOLDOWN_STEPS):
                    assert proposer.propose(match) is None
                lookup.assert_not_called()
                result = proposer.propose(retry)
                lookup.assert_called_once()
            assert result is not None

    def test_only_verified_drafts_change_the_miss_streak(self) -> None:
        proposer = _proposer()
        ids = ["rejected", "plain", "partial", "unscheduled"]
        miss = _context(
            decode_reqs=[(req_id, _request_state([7, 8, 9])) for req_id in ids]
        )
        history = [1, 2, 3, 1, 2]
        rows = [(req_id, _request_state(history)) for req_id in ids]
        match = _context(decode_reqs=rows)

        for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES - 1):
            proposer.propose(miss)
        drafts = proposer.propose(match)
        assert drafts is not None
        assert drafts.draft_token_ids == [[3, 1, 2]] * len(ids)

        # The next draft width is zero, but this step still verified two rows.
        emitted = {"rejected": [9], "plain": [8], "partial": [3, 9]}
        decoded = [
            (req_id, _request_state(history + tokens, generated_tokens=1 + len(tokens)))
            for req_id, tokens in emitted.items()
        ]
        verified = _context(
            decode_reqs=decoded,
            request_states=dict(rows + decoded),
            scheduled_drafts={"rejected": [3, 1, 2], "partial": [3, 1, 2]},
            decode_token_ids=list(emitted.values()),
            num_speculative_tokens=0,
        )
        assert proposer.propose(verified) is None
        drafts = proposer.propose(match)
        assert drafts is not None
        assert drafts.req_ids == ["plain", "partial", "unscheduled"]

        # Only the partial acceptance earned a full window of retries.
        for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES - 1):
            proposer.propose(miss)
        drafts = proposer.propose(_context(decode_reqs=rows[1:]))
        assert drafts is not None
        assert drafts.req_ids == ["partial"]

    def test_short_history_does_not_trigger_cooldown(self) -> None:
        proposer = _proposer(prompt_lookup_min=4, prompt_lookup_max=5)
        short = _context(decode_reqs=[("r", _request_state([1, 2]))])
        for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES):
            assert proposer.propose(short) is None

        state = _request_state([1, 2, 3, 4, 1, 2, 3, 4])
        assert proposer.propose(_context(decode_reqs=[("r", state)])) is not None

    def test_finished_id_clears_cooldown_even_when_drafting_is_disabled(self) -> None:
        proposer = _proposer()
        miss = _context(decode_reqs=[("r", _request_state([7, 8, 9]))])
        for _ in range(ngram_mod._MAX_CONSECUTIVE_MISSES):
            proposer.propose(miss)

        rows = [("r", _request_state([1, 2, 3, 1, 2]))]
        proposer.release_requests({"r"})
        assert proposer.propose(_context(decode_reqs=rows)) is None

        reused = _context(
            decode_reqs=rows, finished_req_ids={"r"}, num_speculative_tokens=0
        )
        assert proposer.propose(reused) is None
        proposer.propose(miss)
        assert proposer.propose(_context(decode_reqs=rows)) is not None
