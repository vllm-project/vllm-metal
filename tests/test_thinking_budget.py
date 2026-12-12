# SPDX-License-Identifier: Apache-2.0
"""thinking_token_budget: the forcing decision and the sampling paths.

The decision mirrors vLLM 0.35's Model Runner V2 ``_thinking_budget_kernel``
(vllm/v1/worker/gpu/sample/thinking_budget.py); the expected values below
follow that kernel's arithmetic.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from tests.stub_runner import make_stub_runner
from vllm_metal.v1 import model_runner as mr
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.sampling.thinking_budget import (
    FORCED_TOKEN_LOGIT,
    ForcedTokenLogits,
    ThinkingMarkers,
    ThinkingScanCache,
    budget_may_force_next,
    forced_thinking_token,
)
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    native_sampling_key,
    sample_decode_tokens,
    sample_from_logits,
    sample_prefill_tokens,
)
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController

START, END = 5, 6
MARKERS = ThinkingMarkers(start=(START,), natural_end=(END,), forced_end=(END,))
VOCAB = 16


def _force(token_ids, budget, markers=MARKERS, cache=None, extra=()):
    return forced_thinking_token(
        markers,
        budget,
        token_ids,
        cache if cache is not None else ThinkingScanCache(),
        extra,
    )


class TestMarkers:
    def test_from_reasoning_config(self) -> None:
        config = SimpleNamespace(
            enabled=True,
            reasoning_start_token_ids=[5],
            reasoning_end_token_ids=[9, 6],
            natural_reasoning_end_token_ids=[6],
        )
        assert ThinkingMarkers.from_reasoning_config(config) == ThinkingMarkers(
            (5,), (6,), (9, 6)
        )

    @pytest.mark.parametrize(
        "config",
        [
            None,
            SimpleNamespace(
                enabled=False,
                reasoning_start_token_ids=None,
                reasoning_end_token_ids=None,
                natural_reasoning_end_token_ids=None,
            ),
            SimpleNamespace(
                enabled=True,
                reasoning_start_token_ids=[5],
                reasoning_end_token_ids=[],
                natural_reasoning_end_token_ids=[6],
            ),
        ],
        ids=["no-config", "not-initialized", "empty-end"],
    )
    def test_disabled_without_all_markers(self, config) -> None:
        assert ThinkingMarkers.from_reasoning_config(config) is None


class TestForcedThinkingToken:
    def test_no_budget_never_forces(self) -> None:
        assert _force([1, START] + [7] * 50, None) is None

    def test_budget_not_hit(self) -> None:
        # Prompt ends with <think>; 3 reasoning tokens generated, budget 4.
        assert _force([1, 2, START, 7, 7, 7], 4) is None

    def test_budget_hit_forces_end(self) -> None:
        # 4 reasoning tokens generated, budget 4: the next token is </think>.
        assert _force([1, 2, START, 7, 7, 7, 7], 4) == END

    def test_budget_zero_forces_end_right_after_start(self) -> None:
        assert _force([1, 2, START], 0) == END

    def test_prompt_tokens_after_start_count(self) -> None:
        # A template that adds "<think>\n" counts the newline as reasoning,
        # as upstream does (count = effective_len - (last_start + 1)).
        assert _force([1, START, 8], 1) == END
        assert _force([1, START, 8], 2) is None

    @pytest.mark.parametrize("budget", [0, 1, 128])
    def test_thinking_disabled_never_forces(self, budget) -> None:
        # enable_thinking: false renders "<think></think>" in the prompt.
        assert _force([1, 2, START, END], budget) is None
        assert _force([1, 2, START, END, 7, 7, 7], budget) is None

    def test_no_markers_never_forces(self) -> None:
        assert _force([1, 2, 3, 4], 0) is None

    def test_natural_end_stops_forcing(self) -> None:
        assert _force([1, START, 7, 7, END, 7, 7, 7, 7], 2) is None

    def test_reopened_think_block_counts_from_new_start(self) -> None:
        tokens = [1, START, 7, END, 7, START, 7, 7]
        assert _force(tokens, 3) is None
        assert _force(tokens, 2) == END

    def test_resumed_history_counts_against_budget(self) -> None:
        # Preempted request: prompt plus committed reasoning come back as one
        # history; the earlier reasoning still counts.
        assert _force([1, START] + [7] * 10, 10) == END

    def test_multi_token_forced_end_continues_prefix(self) -> None:
        # Forced end "9 6" (a transition token then </think>).
        markers = ThinkingMarkers((START,), (END,), (9, END))
        assert _force([1, START, 7, 7], 2, markers) == 9
        # The tail already holds the first forced token: force the next one.
        assert _force([1, START, 7, 7, 9], 2, markers) == END
        # A model-chosen 9 under the budget does not force anything.
        assert _force([1, START, 9], 5, markers) is None

    def test_multi_token_start_marker(self) -> None:
        markers = ThinkingMarkers((4, START), (END,), (END,))
        assert _force([1, 4, START, 7, 7], 2, markers) == END
        assert _force([1, START, 7, 7], 0, markers) is None

    def test_incremental_cache_matches_cold_scan(self) -> None:
        cache = ThinkingScanCache()
        tokens = [1, 2, START]
        rng = [7, 8, END, 7, START, 7, 9, 7, 7, 7, END, 7, START]
        for token in rng:
            for budget in (0, 1, 2, 3):
                incremental = _force(tokens, budget, cache=cache)
                assert incremental == _force(tokens, budget), (tokens, budget)
            tokens = [*tokens, token]

    def test_cache_restarts_when_history_shrinks(self) -> None:
        cache = ThinkingScanCache()
        assert _force([1, START, 7, 7, END, 7, 7], 1, cache=cache) is None
        assert _force([1, START, 7], 1, cache=cache) == END

    def test_drafts_are_searched(self) -> None:
        cache = ThinkingScanCache()
        committed = [1, START, 7]
        # Position after one draft token: 2 reasoning tokens.
        assert _force(committed, 2, cache=cache, extra=(7,)) == END
        assert _force(committed, 2, cache=cache, extra=()) is None
        # A draft that closes the block frees the following position.
        assert _force(committed, 1, cache=cache, extra=(END,)) is None
        # A draft that opens a block is counted from there.
        assert _force([1, 2], 0, extra=(START,)) == END
        # Drafts are not cached.
        assert cache.last_end == -1

    def test_placeholder_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="placeholder"):
            _force([1, START, 7, -1], 1)


class TestBudgetMayForceNext:
    @pytest.mark.parametrize(
        ("token_ids", "budget", "expected"),
        [
            ([1, START, 7], 3, False),
            ([1, START, 7], 2, True),
            ([1, START, 7, -1], 3, False),
            ([1, START, 7, -1], 2, True),
            ([1, START, END, 7], 1, False),
            ([1, START, END, 7], 0, True),
            ([1, 2, 3, -1], 0, True),
            ([1, 2, 3, -1], 1, False),
            ([1, START, 7, 7, 7], None, False),
        ],
    )
    def test_conservative_one_token_ahead(self, token_ids, budget, expected) -> None:
        assert (
            budget_may_force_next(MARKERS, budget, token_ids, ThinkingScanCache())
            is expected
        )

    def test_never_misses_a_force(self) -> None:
        # For every history and every next token, a step judged safe one
        # token ahead does not need forcing.
        histories = [[1, START], [1, START, 7], [1, START, END], [1, 2], [1]]
        for history in histories:
            for budget in range(4):
                if budget_may_force_next(
                    MARKERS, budget, [*history, -1], ThinkingScanCache()
                ):
                    continue
                for unseen in (7, START, END):
                    assert _force([*history, unseen], budget) is None


def _batch(params, outputs=None, forced=None, prompts=None):
    n = len(params)
    return SamplingBatch(
        params,
        prompts or [[1, START]] * n,
        outputs or [[]] * n,
        vocab_size=VOCAB,
        forced_token_ids=forced,
    )


def _logits(rows: int) -> mx.array:
    # Token 3 is every row's clear favourite.
    values = mx.zeros((rows, VOCAB), dtype=mx.float32)
    return values + mx.array([10.0 if i == 3 else 0.0 for i in range(VOCAB)])


def _no_torch_sampler() -> Mock:
    sampler = Mock(spec=Sampler)
    sampler.forward.side_effect = AssertionError("must stay on the native path")
    return sampler


class TestSamplingPaths:
    def test_no_forced_rows_store_none(self) -> None:
        batch = _batch([SamplingParams(temperature=0.0)] * 2, forced=[None, None])
        assert batch.forced_token_ids is None
        assert batch.make_sampling_metadata().thinking_budget_state_holder is None

    def test_forced_list_length_is_checked(self) -> None:
        with pytest.raises(ValueError, match="forced token"):
            _batch([SamplingParams(temperature=0.0)], forced=[END, None])

    def test_native_greedy_mixed_budgets(self) -> None:
        params = [
            SamplingParams(temperature=0.0, thinking_token_budget=2),
            SamplingParams(temperature=0.0),
            SamplingParams(temperature=0.0, thinking_token_budget=100),
        ]
        result = sample_from_logits(
            _logits(3), _batch(params, forced=[END, None, None]), _no_torch_sampler()
        )
        assert result.token_ids == [END, 3, 3]

    def test_native_random_forces_only_its_row(self) -> None:
        params = [
            SamplingParams(temperature=0.8, top_k=4, top_p=0.9, seed=1),
            SamplingParams(temperature=0.8, top_k=4, top_p=0.9, seed=2),
        ]
        keys = iter(native_sampling_key(0, i, domain="engine") for i in range(8))
        result = sample_from_logits(
            _logits(2),
            _batch(params, forced=[None, END]),
            _no_torch_sampler(),
            next_native_rng_key=lambda: next(keys),
        )
        assert result.token_ids == [3, END]

    def test_penalized_and_json_schema_rows_are_forced(self) -> None:
        # Penalties and structured outputs take the torch sampler: the forced
        # logit wins there too.
        params = [
            SamplingParams(temperature=0.7, repetition_penalty=1.3, seed=3),
            SamplingParams(
                temperature=0.0,
                structured_outputs=StructuredOutputsParams(json={"type": "object"}),
            ),
            SamplingParams(temperature=0.7, frequency_penalty=0.5, seed=4),
        ]
        keys = iter(native_sampling_key(0, i, domain="engine") for i in range(8))
        result = sample_from_logits(
            _logits(3),
            _batch(params, outputs=[[3], [], [3, 3]], forced=[END, END, None]),
            Sampler(),
            next_native_rng_key=lambda: next(keys),
        )
        assert result.token_ids[:2] == [END, END]
        assert result.token_ids[2] == 3

    def test_torch_rows_force_logits_and_logprobs(self) -> None:
        # A logprobs row needs the torch sampler; the forced token must be
        # the sample and its logprob the raw model logprob (raw_logprobs).
        params = [
            SamplingParams(temperature=0.0, logprobs=1),
            SamplingParams(temperature=0.7, seed=5, repetition_penalty=1.2),
        ]
        logits = _logits(2)
        raw_logprob_of_end = float(
            (logits[0] - mx.logsumexp(logits[0], axis=-1))[END].item()
        )
        keys = iter(native_sampling_key(0, i, domain="engine") for i in range(8))
        result = sample_from_logits(
            logits,
            _batch(params, outputs=[[3], [3]], forced=[END, END]),
            Sampler(),
            next_native_rng_key=lambda: next(keys),
        )
        assert result.token_ids == [END, END]
        assert result.logprobs is not None
        assert int(result.logprobs.logprob_token_ids[0, 0]) == END
        assert float(result.logprobs.logprobs[0, 0]) == pytest.approx(
            raw_logprob_of_end, abs=1e-4
        )

    def test_torch_only_batch_uses_holder(self) -> None:
        # Without a native key everything goes through torch: random rows
        # with top-k/top-p, penalties, a json_schema row and a free row.
        params = [
            SamplingParams(temperature=0.9, top_k=5, top_p=0.9, presence_penalty=1.0),
            SamplingParams(
                temperature=0.0,
                structured_outputs=StructuredOutputsParams(json={"type": "object"}),
            ),
            SamplingParams(temperature=0.0),
        ]
        batch = _batch(params, outputs=[[3], [], []], forced=[END, END, None])
        holder = batch.make_sampling_metadata().thinking_budget_state_holder
        assert isinstance(holder, ForcedTokenLogits)
        result = sample_from_logits(_logits(3), batch, Sampler())
        assert result.token_ids == [END, END, 3]

    def test_forced_logit_overrides_masks(self) -> None:
        # Upstream forces after bad words / allowed-token masks: the forced
        # token wins even if a mask removed it.
        params = [
            SamplingParams(temperature=0.0, allowed_token_ids=[3]),
            SamplingParams(temperature=0.0, logit_bias={END: -100.0}),
        ]
        result = sample_from_logits(
            _logits(2), _batch(params, forced=[END, END]), Sampler()
        )
        assert result.token_ids == [END, END]

    def test_holder_writes_upstream_logit(self) -> None:
        logits = torch.zeros(3, VOCAB)
        ForcedTokenLogits([None, 7, 2]).apply_to_logits(logits, False, None)
        assert logits[1, 7] == FORCED_TOKEN_LOGIT
        assert logits[2, 2] == FORCED_TOKEN_LOGIT
        assert logits.count_nonzero() == 2

    def test_decode_and_prefill_helpers_pass_forced_rows(self) -> None:
        logits = mx.expand_dims(_logits(3), 0)
        states = [
            (
                "a",
                SimpleNamespace(
                    sampling_params=SamplingParams(temperature=0.0),
                    token_ids=[1, START, 7],
                    prompt_len=2,
                    generator=None,
                ),
            ),
            (
                "b",
                SimpleNamespace(
                    sampling_params=SamplingParams(temperature=0.0),
                    token_ids=[1, START, 7],
                    prompt_len=2,
                    generator=None,
                ),
            ),
        ]
        result = sample_decode_tokens(
            logits,
            states,
            2,
            _no_torch_sampler(),
            vocab_size=VOCAB,
            forced_token_ids=[None, END],
        )
        assert result.token_ids == [3, END]

        prefill = [
            SimpleNamespace(
                prompt_len=None,
                sampling_params=SamplingParams(temperature=0.0),
                token_ids=[1],
                full_prompt_token_ids=None,
                generator=None,
            ),
            SimpleNamespace(
                prompt_len=2,
                sampling_params=SamplingParams(temperature=0.0),
                token_ids=[1, START],
                full_prompt_token_ids=None,
                generator=None,
            ),
        ]
        result = sample_prefill_tokens(
            logits,
            prefill,
            [0, 1, 2, 3],
            0,
            _no_torch_sampler(),
            vocab_size=VOCAB,
            forced_token_ids=[None, END],
        )
        assert result.token_ids == [0, END]


class TestSpecVerify:
    def test_forced_positions_replace_argmax(self) -> None:
        controller = SpeculativeDecodeController.__new__(SpeculativeDecodeController)
        controller._validate_greedy_sampling = lambda reqs: None
        logits = mx.expand_dims(_logits(3), 0)
        segment = PagedDecodeSegment(
            req_id="r",
            input_token_ids=(START, 3, 3),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(3, 3),
            cache_start_pos=2,
            block_ids=((0,),),
        )
        reqs = [("r", SimpleNamespace(sampling_params=SamplingParams(temperature=0.0)))]
        # No forcing: both drafts accepted plus the bonus token.
        assert controller.verify_greedy(logits, reqs, [segment]) == [[3, 3, 3]]
        # Forced at the second position: the draft there is rejected and the
        # forced token is the correction.
        assert controller.verify_greedy(
            logits, reqs, [segment], forced_token_ids=[[None, END, None]]
        ) == [[3, END]]


class TestRunnerDecision:
    def _runner(self):
        runner = make_stub_runner()
        runner._thinking_markers = MARKERS
        return runner

    def test_state_keeps_its_scan(self) -> None:
        runner = self._runner()
        state = mr.RequestState(
            token_ids=[1, START, 7],
            prompt_len=2,
            sampling_params=SamplingParams(thinking_token_budget=2),
        )
        assert (
            runner._forced_thinking_token(state, state.sampling_params, state.token_ids)
            is None
        )
        assert state.thinking_scan is not None
        state.token_ids.append(7)
        assert (
            runner._forced_thinking_token(state, state.sampling_params, state.token_ids)
            == END
        )

    def test_unbudgeted_request_skips_the_scan(self) -> None:
        runner = self._runner()
        state = mr.RequestState(
            token_ids=[1, START] + [7] * 10,
            prompt_len=2,
            sampling_params=SamplingParams(),
        )
        assert (
            runner._forced_thinking_token(state, state.sampling_params, state.token_ids)
            is None
        )
        assert state.thinking_scan is None

    def test_without_reasoning_markers_nothing_is_forced(self) -> None:
        runner = self._runner()
        runner._thinking_markers = None
        params = SamplingParams(thinking_token_budget=0)
        assert runner._forced_thinking_token(None, params, [1, START]) is None

    def test_spec_drafts_forced_per_position(self) -> None:
        runner = self._runner()
        state = mr.RequestState(
            token_ids=[1, START, 7],
            prompt_len=2,
            sampling_params=SamplingParams(thinking_token_budget=2),
        )
        forced = [
            runner._forced_thinking_token(
                state, state.sampling_params, state.token_ids, (7, 7)[:i]
            )
            for i in range(3)
        ]
        assert forced == [None, END, END]
