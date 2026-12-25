# SPDX-License-Identifier: Apache-2.0
"""Prompt logprobs accounting and tensor construction."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch

from vllm_metal.v1.prompt_logprobs import (
    PromptLogprobsAccumulator,
    PromptLogprobsTracker,
    PromptLogprobsWindow,
    compute_prompt_scores,
    gather_prompt_logprobs,
    prompt_logprobs_window,
)


class TestPromptLogprobsWindow:
    def test_single_chunk_scores_every_prompt_token_but_the_first(self) -> None:
        window = prompt_logprobs_window(start_pos=0, num_tokens=5, prompt_len=5)

        assert window == PromptLogprobsWindow(0, 4, completes=True)
        assert window.first_target == 1

    def test_intermediate_chunk_scores_all_its_rows(self) -> None:
        window = prompt_logprobs_window(start_pos=0, num_tokens=3, prompt_len=8)

        assert window == PromptLogprobsWindow(0, 3, completes=False)

    def test_final_chunk_drops_the_row_that_predicts_the_sampled_token(self) -> None:
        window = prompt_logprobs_window(start_pos=3, num_tokens=5, prompt_len=8)

        # rows for positions 3..7 -> targets 4..7 (four prompt tokens)
        assert window == PromptLogprobsWindow(3, 4, completes=True)

    def test_chunk_ending_one_before_the_prompt_end_is_not_yet_complete(self) -> None:
        # Positions 0..6 forwarded for an 8-token prompt: the == case in vLLM.
        window = prompt_logprobs_window(start_pos=0, num_tokens=7, prompt_len=8)

        assert window == PromptLogprobsWindow(0, 7, completes=False)

        final = prompt_logprobs_window(start_pos=7, num_tokens=1, prompt_len=8)
        assert final == PromptLogprobsWindow(7, 0, completes=True)

    def test_one_token_prompt_has_nothing_to_score(self) -> None:
        window = prompt_logprobs_window(start_pos=0, num_tokens=1, prompt_len=1)

        assert window == PromptLogprobsWindow(0, 0, completes=True)


class TestGatherPromptLogprobs:
    def test_column_zero_is_the_target_and_rank_is_one_based(self) -> None:
        logits = mx.array(
            [
                [0.0, 1.0, 3.0, 2.0],
                [5.0, 0.0, 0.0, 0.0],
            ],
            dtype=mx.float16,
        )

        tensors = gather_prompt_logprobs(
            compute_prompt_scores(logits), [1, 0], num_logprobs=2
        )

        expected = torch.log_softmax(
            torch.tensor(np.array(logits.astype(mx.float32))), dim=-1
        )
        assert tensors.logprob_token_ids.shape == (2, 3)
        assert tensors.logprobs.shape == (2, 3)
        assert tensors.logprob_token_ids[:, 0].tolist() == [1, 0]
        torch.testing.assert_close(tensors.logprobs[0, 0], expected[0, 1])
        torch.testing.assert_close(tensors.logprobs[1, 0], expected[1, 0])
        # Top-2 alternatives in descending order.
        assert tensors.logprob_token_ids[0, 1:].tolist() == [2, 3]
        assert tensors.logprob_token_ids[1, 1:].tolist() == [0, 1]
        # Token 1 in row 0 is the third highest logit; token 0 in row 1 the highest.
        assert tensors.selected_token_ranks.tolist() == [3, 1]

    def test_zero_logprobs_keeps_only_the_target_column(self) -> None:
        logits = mx.array([[0.0, 2.0, 1.0]], dtype=mx.float32)

        tensors = gather_prompt_logprobs(
            compute_prompt_scores(logits), [2], num_logprobs=0
        )

        assert tensors.logprob_token_ids.shape == (1, 1)
        assert tensors.logprob_token_ids.tolist() == [[2]]
        assert tensors.selected_token_ranks.tolist() == [2]

    def test_raw_logits_mode_returns_logits_not_logprobs(self) -> None:
        logits = mx.array([[0.0, 1.0, 2.0]], dtype=mx.float32)

        tensors = gather_prompt_logprobs(
            compute_prompt_scores(logits, "raw_logits"),
            [2],
            num_logprobs=1,
        )

        assert tensors.logprobs[0, 0].item() == pytest.approx(2.0)


class TestPromptLogprobsAccumulator:
    def test_chunks_fill_disjoint_positions_of_one_tensor_set(self) -> None:
        acc = PromptLogprobsAccumulator(prompt_len=6, num_logprobs=1)
        first = gather_prompt_logprobs(
            torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 0.0]]).log_softmax(-1),
            [1, 0, 1],
            num_logprobs=1,
        )
        second = gather_prompt_logprobs(
            torch.tensor([[2.0, 0.0], [0.0, 2.0]]).log_softmax(-1), [0, 0], 1
        )

        acc.fill(prompt_logprobs_window(start_pos=0, num_tokens=3, prompt_len=6), first)
        acc.fill(
            prompt_logprobs_window(start_pos=3, num_tokens=3, prompt_len=6), second
        )

        assert acc.tensors.logprob_token_ids.shape == (5, 2)
        assert acc.tensors.logprob_token_ids[:, 0].tolist() == [1, 0, 1, 0, 0]
        torch.testing.assert_close(acc.tensors.logprobs[:3], first.logprobs)
        torch.testing.assert_close(acc.tensors.logprobs[3:], second.logprobs)
        assert acc.tensors.selected_token_ranks.tolist() == (
            first.selected_token_ranks.tolist() + second.selected_token_ranks.tolist()
        )


class TestPromptLogprobsTracker:
    def test_requested_ids_default_to_first_prompt_row(self) -> None:
        tracker = PromptLogprobsTracker()
        ids = np.array([[2, 0], [0, 1]], dtype=np.int32)
        tracker.register("req", num_logprobs=None, requested_token_ids=ids)
        logits = mx.arange(9, dtype=mx.float32).reshape(3, 3)

        result = tracker.observe_chunk("req", [0, 1, 2], 0, 3, logits, "raw_logits")

        assert result is not None
        top_k, scores = result
        assert top_k is None
        # Rows 0 and 1 predict prompt tokens. Row 2 predicts generation.
        torch.testing.assert_close(scores, torch.tensor([[2.0, 0.0], [3.0, 4.0]]))

    def test_delivers_only_on_the_completing_chunk(self) -> None:
        tracker = PromptLogprobsTracker()
        prompt = [3, 1, 0, 2, 1, 0]
        vocab = 4
        full_rows = mx.arange(len(prompt) * vocab, dtype=mx.float32).reshape(
            len(prompt), vocab
        ) * mx.array([0.1])

        tracker.register("req-a", 1)
        first = tracker.observe_chunk(
            "req-a",
            prompt_token_ids=prompt,
            start_pos=0,
            num_tokens=3,
            chunk_logits=full_rows[0:3],
            logprobs_mode="raw_logprobs",
        )
        assert first is None

        result = tracker.observe_chunk(
            "req-a",
            prompt_token_ids=prompt,
            start_pos=3,
            num_tokens=3,
            chunk_logits=full_rows[3:6],
            logprobs_mode="raw_logprobs",
        )
        assert result is not None
        final, token_scores = result
        assert final is not None and token_scores is None
        # One row per scored prompt position, column 0 is the prompt token.
        assert final.logprob_token_ids.shape == (len(prompt) - 1, 2)
        assert final.logprob_token_ids[:, 0].tolist() == prompt[1:]
        # Values match a one-shot gather over the same rows.
        expected = gather_prompt_logprobs(
            compute_prompt_scores(full_rows[:5]), prompt[1:], 1
        )
        torch.testing.assert_close(final.logprobs, expected.logprobs)
        assert final.selected_token_ranks.tolist() == (
            expected.selected_token_ranks.tolist()
        )
        # Delivery clears all lifecycle state so decode preemption cannot
        # re-emit prompt logprobs for the same request.
        assert not tracker.wants("req-a")

    @pytest.mark.parametrize(
        ("num_logprobs", "expected_token_ids"),
        [
            (0, [[0], [1]]),
            (-1, [[0, 2, 1, 0], [1, 0, 2, 1]]),
        ],
        ids=["target_only", "full_vocabulary"],
    )
    def test_single_chunk_prompt_completes_immediately(
        self, num_logprobs: int, expected_token_ids: list[list[int]]
    ) -> None:
        tracker = PromptLogprobsTracker()
        tracker.register("req-b", num_logprobs)
        prompt = [2, 0, 1]
        rows = mx.array(
            [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [1.0, 2.0, 0.0]], dtype=mx.float32
        )

        result = tracker.observe_chunk(
            "req-b",
            prompt_token_ids=prompt,
            start_pos=0,
            num_tokens=3,
            chunk_logits=rows,
            logprobs_mode="raw_logprobs",
        )

        assert result is not None
        tensors, _ = result
        assert tensors is not None
        assert tensors.logprob_token_ids.tolist() == expected_token_ids

    def test_one_token_prompt_delivers_empty_tensors(self) -> None:
        tracker = PromptLogprobsTracker()
        tracker.register("req-c", 2)
        result = tracker.observe_chunk(
            "req-c",
            prompt_token_ids=[5],
            start_pos=0,
            num_tokens=1,
            chunk_logits=mx.zeros((1, 8)),
            logprobs_mode="raw_logprobs",
        )

        assert result is not None
        tensors, _ = result
        assert tensors is not None
        assert tensors.logprob_token_ids.shape == (0, 3)

    def test_discard_drops_in_progress_state(self) -> None:
        tracker = PromptLogprobsTracker()
        tracker.register("req-e", 1)
        tracker.observe_chunk(
            "req-e",
            prompt_token_ids=[1, 2, 3, 4],
            start_pos=0,
            num_tokens=2,
            chunk_logits=mx.zeros((2, 8)),
            logprobs_mode="raw_logprobs",
        )
        assert tracker.wants("req-e")

        tracker.discard({"req-e", "never-seen"})

        assert not tracker.wants("req-e")

        tracker.register("req-e", 0)
        result = tracker.observe_chunk(
            "req-e",
            prompt_token_ids=[1, 2],
            start_pos=0,
            num_tokens=2,
            chunk_logits=mx.zeros((2, 8)),
            logprobs_mode="raw_logprobs",
        )

        assert result is not None
        tensors, _ = result
        assert tensors is not None
        assert tensors.logprob_token_ids.shape == (1, 1)


class TestRunnerWiring:
    """The two #680 symptoms, pinned at the runner seams.

    ``prompt_logprobs_dict`` was hardcoded ``{}`` in the output builder and
    nothing ever produced tensors, so ``echo+logprobs`` 500'd (the API layer
    indexed a generated-token dict with a prompt token id) and bare
    ``prompt_logprobs`` returned ``[None]`` silently.
    """

    def _runner(self):
        from tests.stub_runner import make_stub_runner

        return make_stub_runner(num_kv_heads=2)

    def test_batch_output_carries_prompt_logprobs_dict(self) -> None:
        import vllm_metal.v1.model_runner as mr

        batch = mr._ExecutionBatch()
        batch.add_output("req-0", [1])
        tensors = gather_prompt_logprobs(torch.zeros((1, 8)), [3], num_logprobs=1)
        batch.prompt_logprobs_dict["req-0"] = tensors

        output = batch.to_model_runner_output()

        assert output.prompt_logprobs_dict == {"req-0": tensors}

    @pytest.mark.parametrize(
        ("top_k", "with_ids"),
        [(1, False), (None, True), (1, True)],
        ids=["top_k_only", "requested_ids_only", "both"],
    )
    def test_paged_gather_delivers_on_completing_chunk(
        self, top_k: int | None, with_ids: bool
    ) -> None:
        from vllm.sampling_params import SamplingParams

        import vllm_metal.v1.model_runner as mr
        from tests.stub_runner import admit_prefill_request

        runner = self._runner()
        prompt = [3, 1, 4, 1, 5, 9]
        vocab = 16
        ids = np.array([[3, -1], [3, 4]], dtype=np.int32) if with_ids else None
        params = SamplingParams(
            temperature=0,
            prompt_logprobs=top_k,
            prompt_logprob_start=3,
            prompt_logprob_token_ids=ids,
        )

        def _prefill(start: int, end: int, prompt_len: int | None):
            return mr.PrefillRequest(
                req_id="req-p",
                token_ids=prompt[start:end],
                sampling_params=params,
                block_ids=[[0]],
                generator=None,
                prompt_len=prompt_len,
                start_pos=start,
                full_prompt_token_ids=prompt,
            )

        # Rows 0 and 1 are cached. Scoring starts at row 3, so skip only row 2.
        admit_prefill_request(runner, _prefill(2, len(prompt), len(prompt)))
        batch = mr._ExecutionBatch()
        logits = mx.eye(vocab)  # Each row's top token ID is its prompt position.
        chunk1 = logits[None, 2:4]
        runner._gather_prefill_prompt_logprobs(
            batch, [_prefill(2, 4, None)], chunk1, [0, 2], 0
        )
        assert batch.prompt_logprobs_dict == {}
        assert batch.prompt_token_id_logprobs_dict == {}

        chunk2 = logits[None, 4:6]
        runner._gather_prefill_prompt_logprobs(
            batch, [_prefill(4, 6, len(prompt))], chunk2, [0, 2], 0
        )
        output = batch.to_model_runner_output()
        high, low = torch.eye(vocab)[0].log_softmax(-1)[:2]
        if with_ids:
            # Row 4 ranks ID 4 above ID 3, but we asked for ID 3 first.
            torch.testing.assert_close(
                output.prompt_token_id_logprobs_dict["req-p"],
                torch.tensor([[high, -torch.inf], [low, high]]),
            )
        else:
            assert output.prompt_token_id_logprobs_dict == {}

        if top_k is None:
            assert output.prompt_logprobs_dict == {}
        else:
            tensors = output.prompt_logprobs_dict["req-p"]
            # Rows 3 and 4 score the next prompt tokens. Row 5 predicts generation.
            assert tensors.logprob_token_ids.tolist() == [
                [prompt[4], 3],
                [prompt[5], 4],
            ]
            torch.testing.assert_close(
                tensors.logprobs, torch.tensor([[low, high], [low, high]])
            )

        replay = mr._ExecutionBatch()
        runner._gather_prefill_prompt_logprobs(
            replay,
            [_prefill(0, len(prompt), len(prompt))],
            mx.zeros((1, len(prompt), vocab)),
            [0, len(prompt)],
            0,
        )
        assert replay.prompt_logprobs_dict == {}
        assert replay.prompt_token_id_logprobs_dict == {}

    def test_paged_gather_rejects_pruned_segment_rows(self) -> None:
        from vllm.sampling_params import SamplingParams

        import vllm_metal.v1.model_runner as mr

        runner = self._runner()
        prompt = [3, 1, 4, 1]
        prefill = mr.PrefillRequest(
            req_id="req-q",
            token_ids=prompt,
            sampling_params=SamplingParams(temperature=0, prompt_logprobs=1),
            block_ids=[[0]],
            generator=None,
            prompt_len=len(prompt),
            start_pos=0,
            full_prompt_token_ids=prompt,
        )
        batch = mr._ExecutionBatch()
        runner._prompt_logprobs_tracker.register("req-q", 1)

        # A selective-logits layout would leave one row per prefill segment.
        with pytest.raises(RuntimeError, match="selective-logits"):
            runner._gather_prefill_prompt_logprobs(
                batch, [prefill], mx.zeros((1, 1, 8)), [0, 1], 0
            )

    def test_paged_gather_requires_full_prompt(self) -> None:
        from vllm.sampling_params import SamplingParams

        import vllm_metal.v1.model_runner as mr

        runner = self._runner()
        prefill = mr.PrefillRequest(
            req_id="req-r",
            token_ids=[1, 2],
            sampling_params=SamplingParams(temperature=0, prompt_logprobs=1),
            block_ids=[[0]],
            generator=None,
            prompt_len=None,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        batch = mr._ExecutionBatch()
        runner._prompt_logprobs_tracker.register("req-r", 1)

        with pytest.raises(RuntimeError, match="full prompt"):
            runner._gather_prefill_prompt_logprobs(
                batch, [prefill], mx.zeros((1, 2, 8)), [0, 2], 0
            )
