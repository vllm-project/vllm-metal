# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache hits preserve request history and paged attention metadata."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

import vllm_metal.v1.model_runner as mr
from tests.stub_runner import make_stub_runner
from vllm_metal.attention import context as pac
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.v1.sampling_batch import _SamplingResult


def _make_paged_runner() -> mr.MetalModelRunner:
    """Build a minimal MetalModelRunner with paged KV wired up."""
    return make_stub_runner(
        model_args={"vocab_size": 100},
        model=MagicMock(),
        _paged_attention_runtime=SDPAPagedAttentionRuntime(
            block_size=4, dtype=mx.float32
        ),
        _paged_block_size=4,
        num_layers=2,
    )


def _make_scheduler_output(new_reqs: list[NewRequestData]) -> SchedulerOutput:
    """Build a SchedulerOutput with new requests."""
    num_scheduled = {
        request.req_id: len(request.prompt_token_ids) - request.num_computed_tokens
        for request in new_reqs
    }

    return SchedulerOutput(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=CachedRequestData(
            req_ids=[],
            new_block_ids=[],
            new_token_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        ),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(),
        has_structured_output_requests=False,
    )


def _make_new_req(
    req_id: str,
    prompt_token_ids: list[int],
    num_computed_tokens: int = 0,
    block_ids: list[int] | None = None,
) -> NewRequestData:
    if block_ids is None:
        num_blocks = (len(prompt_token_ids) + 3) // 4 + 1
        block_ids = list(range(num_blocks))
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_token_ids,
        prefill_token_ids=prompt_token_ids,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        pooling_params=None,
        block_ids=(block_ids,),
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
    )


class TestPagedPrefixCacheHit:
    """Verify model runner handles num_computed_tokens > 0 on new requests."""

    def test_prefix_hit_preserves_full_prompt_and_sequence_length(self) -> None:
        """Keep the cached prefix in history when sampling the remaining prompt."""
        runner = _make_paged_runner()
        prompt = [10, 20, 30, 40, 50, 60, 70, 80]
        num_computed = 4
        expected_token = 99
        logits = mx.zeros((1, len(prompt) - num_computed, 100))
        logits[..., expected_token] = 1
        runner.model.return_value = logits
        new_req = _make_new_req("req-1", prompt, num_computed_tokens=num_computed)
        sched_out = _make_scheduler_output([new_req])

        runner.execute_model(sched_out)
        runner.sample_tokens(None)

        state = runner._request_states["req-1"]
        assert state.token_ids == prompt + [expected_token]
        assert state.prompt_len == len(prompt)
        assert state.generated_tokens == 1
        assert runner._paged_request_seq_lens["req-1"] == len(prompt)


class TestSamplingMetadataWithPenalties:
    """Verify advanced sampling uses full prompt on prefix cache hits."""

    def test_sampling_metadata_uses_full_prompt_with_penalties(self) -> None:
        """Pass the cached prefix to sampling so penalties see the full prompt."""
        runner = _make_paged_runner()
        prompt = [10, 20, 30, 40, 50, 60, 70, 80]
        num_computed = 4
        runner.model.return_value = mx.zeros((1, len(prompt) - num_computed, 100))
        runner._sampler = MagicMock()
        new_req = _make_new_req("req-1", prompt, num_computed_tokens=num_computed)
        new_req.sampling_params = SamplingParams(
            temperature=0.8, repetition_penalty=1.2
        )
        sched_out = _make_scheduler_output([new_req])

        with patch(
            "vllm_metal.v1.sampling_batch.sample_from_logits",
            return_value=_SamplingResult([99]),
        ) as sample:
            runner.execute_model(sched_out)
            runner.sample_tokens(None)

        sample.assert_called_once()
        assert sample.call_args.args[1].prompt_token_id_lists == [prompt]


def _make_cached_scheduler_output(
    req_ids: list[str],
    num_computed_tokens: list[int],
    num_scheduled: dict[str, int],
) -> SchedulerOutput:
    """Build a SchedulerOutput with cached requests only."""
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=req_ids,
            new_block_ids=[None] * len(req_ids),
            new_token_ids=[],
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=[0] * len(req_ids),
        ),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(),
        has_structured_output_requests=False,
    )


class TestMixedDecodeAndPrefixHitPrefill:
    """Verify a decode request and a prefix-hit prefill in the same unified step."""

    def test_decode_and_prefix_hit_prefill_produce_correct_state(self):
        runner = _make_paged_runner()
        prompt_a = [10, 20, 30]
        runner._request_states["req-A"] = mr.RequestState(
            token_ids=prompt_a + [99],
            prompt_len=len(prompt_a),
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            generated_tokens=1,
            block_ids=[[0, 1]],
        )
        runner._paged_request_seq_lens["req-A"] = len(prompt_a)

        prompt_b = [1, 2, 3, 4, 5, 6]
        num_computed_b = 4
        suffix_len_b = len(prompt_b) - num_computed_b
        logits = mx.zeros((1, 1 + suffix_len_b, 100))
        decode_token = 55
        prefill_token = 77
        logits[0, 0, decode_token] = 1
        logits[0, -1, prefill_token] = 1
        runner.model.return_value = logits

        new_req_b = _make_new_req("req-B", prompt_b, num_computed_tokens=num_computed_b)
        sched_out = SchedulerOutput(
            scheduled_new_reqs=[new_req_b],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=["req-A"],
                new_block_ids=[None],
                new_token_ids=[],
                num_computed_tokens=[len(prompt_a)],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"req-A": 1, "req-B": suffix_len_b},
            total_num_scheduled_tokens=1 + suffix_len_b,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids=set(),
            has_structured_output_requests=False,
        )

        runner.execute_model(sched_out)
        runner.sample_tokens(None)

        state_a = runner._request_states["req-A"]
        assert state_a.token_ids[-1] == decode_token
        assert state_a.generated_tokens == 2

        state_b = runner._request_states["req-B"]
        assert state_b.token_ids == prompt_b + [prefill_token]
        assert state_b.prompt_len == len(prompt_b)
        assert state_b.generated_tokens == 1
        assert runner._paged_request_seq_lens["req-B"] == len(prompt_b)


class TestCachedRequestContinuation:
    """Verify the cached/intermediate-chunk path works with prefix offsets."""

    def test_final_prefill_chunk_with_offset(self):
        """Final chunk (computed + scheduled == prompt_len) with offset:
        token is kept and state transitions to decode phase."""
        runner = _make_paged_runner()
        prompt = list(range(1, 13))  # 12 tokens
        block_ids = list(range(4))

        runner._request_states["req-1"] = mr.RequestState(
            token_ids=list(prompt),
            prompt_len=len(prompt),
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            generated_tokens=0,
            block_ids=[block_ids],
        )
        runner._paged_request_seq_lens["req-1"] = 6

        expected_token = 42
        logits = mx.zeros((1, 6, 100))
        logits[..., expected_token] = 1
        runner.model.return_value = logits
        sched_out = _make_cached_scheduler_output(
            req_ids=["req-1"],
            num_computed_tokens=[6],
            num_scheduled={"req-1": 6},
        )

        runner.execute_model(sched_out)
        runner.sample_tokens(None)

        state = runner._request_states["req-1"]
        assert state.token_ids == prompt + [expected_token]
        assert state.generated_tokens == len(state.token_ids) - state.prompt_len
        assert runner._paged_request_seq_lens["req-1"] == len(prompt)

    def test_true_intermediate_chunk_with_prefix_cache_hit(self):
        """An unfinished prefill advances cache length without generating a token."""
        runner = _make_paged_runner()
        prompt = list(range(1, 13))  # 12 tokens
        block_ids = list(range(4))

        # Prefix cache hit: 4 tokens already computed
        runner._request_states["req-1"] = mr.RequestState(
            token_ids=list(prompt),
            prompt_len=len(prompt),
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            generated_tokens=0,
            block_ids=[block_ids],
        )
        runner._paged_request_seq_lens["req-1"] = 4

        # Intermediate chunk: computed=4, scheduled=4 → 4+4=8 < 12
        vocab = 100
        chunk_len = 4
        logits = mx.zeros((1, chunk_len, vocab))
        runner.model.return_value = logits

        sched_out = _make_cached_scheduler_output(
            req_ids=["req-1"],
            num_computed_tokens=[4],
            num_scheduled={"req-1": 4},
        )

        runner.execute_model(sched_out)
        runner.sample_tokens(None)

        state = runner._request_states["req-1"]
        assert state.generated_tokens == 0
        assert state.token_ids == prompt
        assert runner._paged_request_seq_lens["req-1"] == 8


class TestPagedContextSlotMapping:
    """Check the real context produced by the runner for fresh and cached prefills."""

    @pytest.mark.parametrize(
        ("num_computed", "expected_slots", "expected_offsets"),
        [
            pytest.param(0, [0, 1, 2, 3], [0], id="fresh-prefill"),
            pytest.param(2, [2, 3], [2], id="cached-prefix"),
        ],
    )
    def test_prefill_context_uses_remaining_slots_and_rope_offset(
        self, num_computed, expected_slots, expected_offsets
    ) -> None:
        runner = _make_paged_runner()
        prompt = [10, 20, 30, 40]
        logits = mx.zeros((1, len(prompt) - num_computed, 100))
        runner.model.return_value = logits
        new_req = _make_new_req(
            "req-1", prompt, num_computed_tokens=num_computed, block_ids=[0]
        )
        sched_out = _make_scheduler_output([new_req])

        with patch.object(pac, "set_context", wraps=pac.set_context) as set_context:
            runner.execute_model(sched_out)
            runner.sample_tokens(None)

        set_context.assert_called_once()
        ctx = set_context.call_args.args[0]
        assert ctx.slot_mapping == expected_slots
        assert ctx.offsets == expected_offsets
        assert ctx.context_lens == [len(prompt)]
