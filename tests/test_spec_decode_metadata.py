# SPDX-License-Identifier: Apache-2.0
"""Tests for paged speculative decode metadata helpers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import mlx.core as mx
import pytest
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

from vllm_metal.v1.sampling_batch import SamplingBatch
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
)
from vllm_metal.v1.spec_decode.mtp.gemma4.assistant import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.mtp.gemma4.proposer import build_draft_seeds
from vllm_metal.v1.spec_decode.proposer import ProposeContext


def _state(token_ids: list[int], block_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(token_ids=token_ids, block_ids=[block_ids])


def _request_state(
    temperature: float = 0.0,
    *,
    max_tokens: int | None = 16,
    generated_tokens: int = 1,
    stop_token_ids: list[int] | None = None,
    min_tokens: int = 0,
    eos_token_id: int | None = None,
) -> SimpleNamespace:
    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        min_tokens=min_tokens,
    )
    if eos_token_id is not None:
        # The engine adds eos to the stop set through the generation config.
        params.update_from_generation_config({}, eos_token_id=eos_token_id)
    return SimpleNamespace(sampling_params=params, generated_tokens=generated_tokens)


def _scheduler_output(
    *,
    scheduled_spec_decode_tokens: dict[str, list[int]],
    num_scheduled_tokens: dict[str, int] | None = None,
) -> SchedulerOutput:
    num_scheduled = num_scheduled_tokens or {
        req_id: len(tokens) + 1
        for req_id, tokens in scheduled_spec_decode_tokens.items()
    }
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _gemma4_mtp_speculative_config() -> SimpleNamespace:
    return SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="gemma4_assistant",
                architectures=["Gemma4AssistantForCausalLM"],
            )
        ),
    )


def _engine_key() -> mx.array:
    return mx.random.key(11)


def _segment(req_id: str, start_row: int, drafts: list[int]) -> PagedDecodeSegment:
    return PagedDecodeSegment(
        req_id=req_id,
        input_token_ids=(0, *drafts),
        start_row=start_row,
        num_query_tokens=len(drafts) + 1,
        draft_token_ids=tuple(drafts),
        cache_start_pos=1,
        block_ids=((0,),),
    )


def _logits(token_ids: list[int], vocab_size: int = 16) -> mx.array:
    rows = []
    for token_id in token_ids:
        row = [0.0] * vocab_size
        row[token_id] = 10.0
        rows.append(row)
    return mx.array([rows])


class TestPagedDecodeSegment:
    def test_freezes_single_row_decode_shape(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(9,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=7,
            block_ids=((11, 12),),
        )

        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.draft_token_ids == ()

        with pytest.raises(FrozenInstanceError):
            segment.start_row = 1  # type: ignore[misc]


class TestBuildPagedDecodeSegments:
    def test_single_row_decode_matches_current_shape(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9], [41, 42]))],
            scheduled_spec_decode_tokens={},
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        segment = segments[0]
        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.start_row == 0
        assert segment.num_query_tokens == 1
        assert segment.draft_token_ids == ()
        assert segment.cache_start_pos == 7
        assert segment.block_ids == ((41, 42),)

    def test_single_row_decode_uses_len_minus_one_fallback(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9, 17], [41, 42]))],
            scheduled_spec_decode_tokens=None,
            paged_request_seq_lens={},
        )

        assert segments[0].cache_start_pos == 2

    def test_draft_tokens_expand_the_row_span(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9], [41, 42]))],
            scheduled_spec_decode_tokens={"r0": [23, 24]},
            paged_request_seq_lens={"r0": 7},
        )

        segment = segments[0]
        assert segment.input_token_ids == (9, 23, 24)
        assert segment.num_query_tokens == 3
        assert segment.draft_token_ids == (23, 24)
        assert segment.start_row == 0

    def test_mixed_batch_uses_cumulative_start_rows(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [
                ("r0", _state([1, 2], [10])),
                ("r1", _state([3, 4, 5], [11])),
                ("r2", _state([6], [12])),
            ],
            scheduled_spec_decode_tokens={
                "r1": [21, 22],
                "r2": [31],
            },
            paged_request_seq_lens={"r0": 1, "r1": 2, "r2": 0},
        )

        assert [segment.start_row for segment in segments] == [0, 1, 4]
        assert [segment.num_query_tokens for segment in segments] == [1, 3, 2]
        assert [segment.draft_token_ids for segment in segments] == [
            (),
            (21, 22),
            (31,),
        ]

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"missing": [3]},
                paged_request_seq_lens={"r0": 1},
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"r0": [-1]},
                paged_request_seq_lens={"r0": 1},
            )


class TestSpecDecodePolicy:
    @pytest.mark.parametrize(
        "generated,max_tokens,expected",
        [(4, 2, 0), (4, 4, 0), (4, 5, 0), (4, 6, 1), (4, 9, 3), (4, None, 3)],
    )
    def test_draft_limit_reserves_a_correction_or_bonus(
        self, generated, max_tokens, expected
    ) -> None:
        state = _request_state(generated_tokens=generated, max_tokens=max_tokens)
        assert SpeculativeDecodeController().draft_limit(state, [1], 3) == expected

    def test_logits_processor_controls_are_not_drafted(self) -> None:
        state = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0.0, logit_bias={1: 5.0}),
            generated_tokens=1,
        )
        assert SpeculativeDecodeController().draft_limit(state, [1], 3) == 0

    @pytest.mark.parametrize("native_sampling", [False, True])
    def test_sampled_requests_are_drafted_with_native_sampling(
        self, native_sampling: bool
    ) -> None:
        controller = SpeculativeDecodeController(
            _engine_key if native_sampling else None
        )
        params = SamplingParams(temperature=0.6, top_k=20, top_p=0.95)
        state = SimpleNamespace(sampling_params=params, generated_tokens=1)
        assert controller.draft_limit(state, [1], 3) == (3 if native_sampling else 0)

        # No native draw applies penalties, so these stay on the torch sampler.
        params.repetition_penalty = 1.1
        assert controller.draft_limit(state, [1], 3) == 0

    def test_min_tokens_request_is_draft_eligible_before_the_minimum(self) -> None:
        params = SamplingParams(temperature=0.0, min_tokens=2)
        controller = SpeculativeDecodeController()
        pending = SimpleNamespace(sampling_params=params, generated_tokens=1)
        reached = SimpleNamespace(sampling_params=params, generated_tokens=2)
        assert controller.draft_limit(pending, [1], 3) == 3
        assert controller.draft_limit(reached, [1], 3) == 3

    @pytest.mark.parametrize(
        "sampled,ignore_eos,stop_tokens,eligible",
        [
            ([2], False, [], False),
            ([2, 8], False, [], False),
            ([2, 8], True, [], True),
            ([2, 8], True, [2], False),
            ([7, 8], True, [7], False),
            ([8], False, [7], True),
        ],
        ids=[
            "eos",
            "eos-before-bonus",
            "ignored-eos",
            "ignored-eos-as-explicit-stop",
            "stop-before-bonus",
            "nonterminal",
        ],
    )
    def test_eos_and_stop_tokens_control_draft_eligibility(
        self, sampled, ignore_eos, stop_tokens, eligible
    ) -> None:
        state = _request_state()
        state.sampling_params = SamplingParams(
            temperature=0, ignore_eos=ignore_eos, stop_token_ids=stop_tokens
        )
        state.sampling_params.update_from_generation_config({}, eos_token_id=2)
        assert SpeculativeDecodeController().draft_limit(state, sampled, 3) == (
            3 if eligible else 0
        )

    def test_empty_scheduled_tokens_are_supported(self) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={}),
            (),
            is_hybrid=True,
        )

    def test_sampled_scheduled_tokens_are_accepted(self) -> None:
        SpeculativeDecodeController(_engine_key).validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, 8]}),
            [("r0", _request_state(0.7))],
            is_hybrid=False,
        )

    def test_gemma4_mtp_rejects_async_scheduling(self) -> None:
        with pytest.raises(NotImplementedError, match="no-async-scheduling"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={}),
                (),
                is_hybrid=False,
                use_async_scheduling=True,
                speculative_config=_gemma4_mtp_speculative_config(),
            )

    @pytest.mark.parametrize(
        "speculative_config",
        [
            SimpleNamespace(method="ngram"),
            SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="qwen3_5_mtp")
                ),
            ),
        ],
        ids=["ngram", "qwen3_5_mtp"],
    )
    def test_hybrid_scheduled_tokens_are_accepted(self, speculative_config) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
            [("r0", _request_state())],
            is_hybrid=True,
            speculative_config=speculative_config,
            hybrid_supports_spec_decode=True,
        )

    @pytest.mark.parametrize("family", ["mamba2", None])
    def test_hybrid_requires_spec_decode_support(self, family: str | None) -> None:
        with pytest.raises(NotImplementedError, match="GDN state family only"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
                hybrid_family=family,
            )

    def test_hybrid_rejects_unsupported_speculator(self) -> None:
        with pytest.raises(NotImplementedError, match="ngram method"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                hybrid_supports_spec_decode=True,
                speculative_config=SimpleNamespace(method="draft_model"),
            )

    def test_hybrid_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                hybrid_supports_spec_decode=True,
                speculative_config=SimpleNamespace(method="ngram"),
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": [1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_empty_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": []}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_mismatched_scheduler_token_accounting(self) -> None:
        with pytest.raises(ValueError, match="inconsistent token accounting"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(
                    scheduled_spec_decode_tokens={"r0": [1, 2]},
                    num_scheduled_tokens={"r0": 2},
                ),
                [("r0", _request_state())],
                is_hybrid=False,
            )


class TestGemma4MTPDraftSeeds:
    @pytest.mark.parametrize("skip_reason", ["sampled", "output_budget", "stop_token"])
    def test_decode_seeds_use_last_accepted_target_row(self, skip_reason) -> None:
        live = _request_state()
        live.token_ids = [5, 6, 8]
        ctx = ProposeContext(
            target_hidden_states=None,
            num_speculative_tokens=1,
            finished_req_ids=set(),
            decode_reqs=[
                ("r0", live),
                (
                    "r1",
                    _request_state(
                        temperature=0.7 if skip_reason == "sampled" else 0.0,
                        max_tokens=2 if skip_reason == "output_budget" else 16,
                        stop_token_ids=[9] if skip_reason == "stop_token" else None,
                    ),
                ),
            ],
            decode_segments=[
                PagedDecodeSegment(
                    req_id="r0",
                    input_token_ids=(5, 6),
                    start_row=0,
                    num_query_tokens=2,
                    draft_token_ids=(6,),
                    cache_start_pos=4,
                    block_ids=((1,),),
                ),
                PagedDecodeSegment(
                    req_id="r1",
                    input_token_ids=(7,),
                    start_row=2,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=9,
                    block_ids=((2,),),
                ),
            ],
            decode_token_ids=[[6, 8], [9]],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={},
            cu_seqlens=[0, 2, 3],
            num_decode_segments=2,
        )

        seeds, limits = build_draft_seeds(ctx, SpeculativeDecodeController())
        assert limits == [1]
        assert seeds == [
            Gemma4MTPDraftSeed(
                req_id="r0",
                token_id=8,
                target_hidden_row=1,
                target_position=5,
                block_ids=((1,),),
            ),
        ]

    @pytest.mark.parametrize(
        "skip_reason", ["intermediate", "output_budget", "stop_token"]
    )
    def test_prefill_seeds_skip_ineligible_rows(self, skip_reason) -> None:
        live = _request_state()
        live.token_ids = [1, 2, 3, 11]
        final_prefill = SimpleNamespace(
            req_id="p0",
            token_ids=[1, 2, 3],
            block_ids=[[4]],
            start_pos=10,
        )
        intermediate_prefill = SimpleNamespace(
            req_id="p1",
            token_ids=[4, 5],
            block_ids=[[5]],
            start_pos=20,
        )

        ctx = ProposeContext(
            target_hidden_states=None,
            num_speculative_tokens=1,
            finished_req_ids=set(),
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[final_prefill, intermediate_prefill],
            prefill_token_ids=[11, 12],
            prefill_result_modes=[
                "final",
                "intermediate" if skip_reason == "intermediate" else "final",
            ],
            request_states={
                "p0": live,
                "p1": _request_state(
                    max_tokens=2 if skip_reason == "output_budget" else 16,
                    stop_token_ids=[12] if skip_reason == "stop_token" else None,
                ),
            },
            cu_seqlens=[0, 3, 5],
            num_decode_segments=0,
        )

        seeds, limits = build_draft_seeds(ctx, SpeculativeDecodeController())
        assert limits == [1]
        assert seeds == [
            Gemma4MTPDraftSeed(
                req_id="p0",
                token_id=11,
                target_hidden_row=2,
                target_position=12,
                block_ids=((4,),),
            ),
        ]


class TestVerifySpecDecode:
    def test_specific_token_logprobs_are_not_draft_eligible(self) -> None:
        state = SimpleNamespace(
            sampling_params=SamplingParams(
                temperature=0.0,
                logprob_token_ids=[0, 3],
            ),
            generated_tokens=1,
        )

        assert SpeculativeDecodeController().draft_limit(state, [1], 3) == 0

    def test_accepts_all_drafts_and_emits_bonus_token(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify(
            _logits([7, 8, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 8, 9]]

    def test_rejects_first_mismatched_draft_and_stops_before_bonus(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify(
            _logits([7, 5, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 5]]

    def test_sampled_drafts_keep_the_target_distribution(self) -> None:
        requests = 4096
        rows = mx.log(mx.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]))
        logits = mx.tile(rows, (requests, 1))[None]
        segments = [_segment(f"r{i}", 2 * i, [0]) for i in range(requests)]

        output = SpeculativeDecodeController(_engine_key).verify(
            logits,
            [(segment.req_id, _request_state(1.0)) for segment in segments],
            segments,
        )

        # The draft (token 0) is kept as often as the target would sample it,
        # and a kept draft must not bias the token after it.
        first = [tokens[0] for tokens in output]
        after_draft = [tokens[1] for tokens in output if len(tokens) == 2]
        assert len(after_draft) == first.count(0)
        for sampled, probs in (
            (first, [0.6, 0.3, 0.1]),
            (after_draft, [0.2, 0.5, 0.3]),
        ):
            for token, prob in enumerate(probs):
                assert sampled.count(token) / len(sampled) == pytest.approx(
                    prob, abs=0.04
                )

    @pytest.mark.parametrize("greedy_row", [0, 1], ids=["row-between", "row-before"])
    @pytest.mark.parametrize("min_tokens", [0, 7])
    def test_seeded_drafts_emit_the_tokens_of_undrafted_decode(
        self, greedy_row: int, min_tokens: int
    ) -> None:
        params = SamplingParams(
            temperature=0.8,
            top_k=12,
            top_p=0.95,
            seed=7,
            min_tokens=min_tokens,
            stop_token_ids=[0],
        )
        state = SimpleNamespace(sampling_params=params, generated_tokens=5)
        logits = mx.random.normal((1, 7, 64), key=mx.random.key(3))
        # The stop becomes eligible partway through the second window.
        if min_tokens:
            logits[0, 3:, 0] = 100.0
        undrafted = [
            SamplingBatch.native_sample_tokens(
                logits[0, 3 + i : 4 + i],
                [params],
                next_native_rng_key=_engine_key,
                output_lengths=[5 + i],
            ).item()
            for i in range(4)
        ]
        greedy = mx.argmax(logits[0, greedy_row : greedy_row + 2], axis=-1).tolist()
        greedy_state = _request_state()
        # Sampled requests are not drafted under a grammar, but greedy ones are.
        greedy_state.sampling_params.structured_outputs = StructuredOutputsParams(
            regex="a*"
        )

        # The remaining row belongs to an undrafted request.
        output = SpeculativeDecodeController(_engine_key).verify(
            logits,
            [("greedy", greedy_state), ("seeded", state)],
            [
                _segment("greedy", greedy_row, [greedy[0]]),
                _segment("seeded", 3, [*undrafted[:2], undrafted[2] ^ 1]),
            ],
        )

        assert output == [greedy, undrafted[:3]]
        if min_tokens:
            assert output[1].index(0) == min_tokens - state.generated_tokens

    def test_copies_only_the_window_rows(self) -> None:
        # The same step can carry gigabytes of prefill logits.
        logits = mx.zeros((1, 2048, 1024))
        mx.eval(logits)
        before = mx.get_active_memory()
        mx.reset_peak_memory()

        SpeculativeDecodeController().verify(
            logits, [("r0", _request_state())], [_segment("r0", 0, [7, 8])]
        )

        assert mx.get_peak_memory() - before < logits.nbytes // 4

    def test_rejects_sampling_without_native_sampling(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        with pytest.raises(NotImplementedError, match="with native sampling"):
            SpeculativeDecodeController().verify(
                _logits([7, 9]),
                [("r0", _request_state(temperature=0.7))],
                (segment,),
            )

    def test_min_tokens_masks_stop_tokens_until_the_minimum(self) -> None:
        """Below min_tokens the sampler suppresses stop tokens, so verification
        reads the same masked logits: pending rows never emit a stop token,
        and masking stops once the minimum is reached (the bonus row here)."""
        segment = _segment("r0", 0, [7, 8])
        # Rows yield output tokens at indexes 1, 2, 3 (generated_tokens=1);
        # min_tokens=3 masks stop token 2 on the first two rows only.
        logits = _logits([7, 8, 2])
        logits[0, :, 2] = 20.0
        state = _request_state(generated_tokens=1, min_tokens=3, eos_token_id=2)

        output = SpeculativeDecodeController().verify(
            logits, [("r0", state)], (segment,)
        )

        # Row 0: stop token masked, argmax 7 accepts draft 7; row 1: masked
        # argmax 8 accepts draft 8; the bonus row is past the minimum, so the
        # stop token 2 is emitted there.
        assert output == [[7, 8, 2]]

    def test_min_tokens_preserves_grammar_only_stop_tokens(self) -> None:
        state = _request_state(min_tokens=3, stop_token_ids=[2, 3])
        state.sampling_params.structured_outputs = StructuredOutputsParams(regex="a*")
        # Grammar permits a non-stop draft, then only stops on the bonus row.
        logits = mx.array([[[-mx.inf, 1.0, 3.0, 2.0], [-mx.inf, -mx.inf, 2.0, 3.0]]])

        output = SpeculativeDecodeController().verify(
            logits, [("r0", state)], (_segment("r0", 0, [1]),)
        )

        assert output == [[1, 3]]

    def test_min_tokens_rejects_a_drafted_stop_token(self) -> None:
        """A stop token drafted below min_tokens is rejected and replaced by
        the masked argmax — the correction, never the stop token, is emitted."""
        segment = _segment("r0", 0, [2])
        logits = _logits([7, 9])
        logits[0, :, 2] = 20.0
        state = _request_state(generated_tokens=1, min_tokens=3, eos_token_id=2)

        output = SpeculativeDecodeController().verify(
            logits, [("r0", state)], (segment,)
        )

        assert output == [[7]]

    def test_min_tokens_masks_stop_token_ids_not_just_eos(self) -> None:
        """The processor masks all_stop_token_ids, stop_token_ids included."""
        segment = _segment("r0", 0, [7])
        # generated_tokens=0, min_tokens=2: both rows (output indexes 0, 1)
        # are pending, so stop token 5 is masked on each.
        logits = _logits([7, 9])
        logits[0, :, 5] = 20.0
        state = _request_state(generated_tokens=0, min_tokens=2, stop_token_ids=[5])

        output = SpeculativeDecodeController().verify(
            logits, [("r0", state)], (segment,)
        )

        # Row 0: masked argmax 7 accepts the draft; bonus row 1: masked argmax 9.
        assert output == [[7, 9]]

    def test_min_tokens_sampled_request_verifies_with_masked_logits(self) -> None:
        """A sampled request below min_tokens verifies natively: the stop token
        is masked and the pending minimum does not trip the native gate.
        top_k=1 makes the draw deterministic (the masked argmax)."""
        segment = _segment("r0", 0, [7])
        logits = _logits([7, 9])
        logits[0, :, 2] = 20.0
        state = _request_state(
            temperature=1.0, generated_tokens=0, min_tokens=2, eos_token_id=2
        )
        state.sampling_params.top_k = 1

        output = SpeculativeDecodeController(_engine_key).verify(
            logits, [("r0", state)], (segment,)
        )

        # Both rows are pending (output indexes 0, 1 < min_tokens=2): the stop
        # token 2 is masked, so top_k=1 draws 7 (accepting the draft) then the
        # bonus 9 — never the stop token the sampler would have suppressed.
        assert output == [[7, 9]]


class TestSchedulerPaddedDrafts:
    """vLLM 0.25 pads a newly admitted decode request with placeholder drafts."""

    def test_padded_drafts_are_dropped(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {}

    @pytest.mark.parametrize(
        ("spec_tokens", "num_scheduled"),
        [
            ([7, 8], None),
            ([-2, -2], None),
            ([-1, -1], {"r0": 5}),
        ],
        ids=[
            "real_drafts",
            "foreign_sentinel",
            "mismatched_accounting",
        ],
    )
    def test_non_padding_handoffs_are_kept(
        self,
        spec_tokens: list[int],
        num_scheduled: dict[str, int] | None,
    ) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": spec_tokens},
            num_scheduled_tokens=num_scheduled,
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {"r0": tuple(spec_tokens)}

    def test_padded_request_outside_decode_set_is_accepted(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"new": [-1, -1]},
        )

        SpeculativeDecodeController().validate_supported(
            scheduler_output,
            [],
            is_hybrid=False,
        )

    def test_padded_drafts_reach_build_decode_segments_as_zero_drafts(self) -> None:
        controller = SpeculativeDecodeController()
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )
        decode_reqs = [("r0", _state([5, 9], [41, 42]))]

        segments = controller.build_decode_segments(
            decode_reqs,
            controller.active_spec_decode_tokens(scheduler_output),
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        assert segments[0].num_query_tokens == 1
        assert segments[0].input_token_ids == (9,)
        assert segments[0].draft_token_ids == ()
        assert segments[0].start_row == 0


def test_plain_scheduler_output_without_invalid_token_metadata():
    """vLLM rc0 removed invalid-token counts, including for plain generation."""
    output = _scheduler_output(
        num_scheduled_tokens={"r0": 1}, scheduled_spec_decode_tokens={}
    )
    controller = SpeculativeDecodeController()
    assert controller.active_spec_decode_tokens(output) == {}
    controller.validate_supported(output, [], is_hybrid=False)
