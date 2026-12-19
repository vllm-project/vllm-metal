# SPDX-License-Identifier: Apache-2.0
"""Tests for Metal sampling with vLLM Sampler integration."""

from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.outputs import LogprobsLists

from tests.stub_runner import make_stub_runner
from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1 import sampling_batch
from vllm_metal.v1.logits_processors import LogitsProcessors
from vllm_metal.v1.model_runner import (
    PrefillRequest,
    RequestState,
    _ExecutionBatch,
)
from vllm_metal.v1.native_logprobs import gather_native_logprobs
from vllm_metal.v1.sampling import Sampler, SamplingMetadata
from vllm_metal.v1.sampling.torch_utils import make_tensor_with_pad
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    create_request_generator,
    sample_decode_tokens,
    sample_from_logits,
)

VOCAB_SIZE = 1024
MAX_NUM_PROMPT_TOKENS = 64
NUM_OUTPUT_TOKENS = 20


class TestNativeLogprobs:
    def test_large_vocabulary_preserves_low_probability_mass(self) -> None:
        import math

        vocab_size = 151_936
        logits = mx.concatenate(
            [mx.zeros((1, 1)), mx.full((1, vocab_size - 1), -18.0)], axis=-1
        )

        result = gather_native_logprobs(logits, mx.array([0]), 0).tolists()

        expected = -math.log1p((vocab_size - 1) * math.exp(-18.0))
        assert result.logprobs[0, 0] == pytest.approx(expected, abs=5e-6)

    @pytest.mark.parametrize("logits_mode", [False, True])
    @pytest.mark.parametrize("k", [1, 3, 17])
    def test_large_topk_covers_tail_and_few_finite_scores(
        self, logits_mode: bool, k: int
    ) -> None:
        vocab_size = 4099
        raw = torch.stack(
            [
                torch.arange(vocab_size, dtype=torch.float32),
                torch.full((vocab_size,), -2.0),
                torch.full((vocab_size,), float("-inf")),
            ]
        )
        raw[1, [0, 513, 2049, vocab_size - 1]] = 7.0
        raw[2, 511] = 2.0
        targets = [vocab_size - 1, 0, vocab_size - 2]
        reference = raw if logits_mode else raw.log_softmax(dim=-1)

        result = gather_native_logprobs(
            mx.array(raw.tolist()),
            mx.array(targets),
            k,
            logits_mode=logits_mode,
        ).tolists()

        for row, target in enumerate(targets):
            ids = result.logprob_token_ids[row].tolist()
            assert ids[0] == target
            assert len(set(ids[1:])) == k
            assert all(0 <= token < vocab_size for token in ids)
            torch.testing.assert_close(
                torch.tensor(result.logprobs[row]), reference[row, ids]
            )
            torch.testing.assert_close(
                torch.tensor(result.logprobs[row, 1:]),
                torch.topk(reference[row], k).values,
            )
            assert result.sampled_token_ranks[row] == int(
                (reference[row] >= reference[row, target]).sum()
            )

    @pytest.mark.parametrize("logits_mode", [False, True])
    def test_inclusive_ranks_count_ties_and_masked_targets(
        self, logits_mode: bool
    ) -> None:
        raw = mx.array([[2.0, 2.0, 1.0, -mx.inf], [2.0, 2.0, 1.0, -mx.inf]])

        result = gather_native_logprobs(
            raw,
            mx.array([0, 3]),
            [0, 2],
            logits_mode=logits_mode,
        ).tolists()

        assert result.sampled_token_ranks.tolist() == [2, 4]
        assert result.logprob_token_ids[0].tolist() == [0, 0, 0]
        assert set(result.logprob_token_ids[1, 1:].tolist()) == {0, 1}
        assert result.logprobs[1, 0] == float("-inf")

    @pytest.mark.parametrize(
        "mode",
        ["raw_logprobs", "raw_logits", "processed_logprobs", "processed_logits"],
    )
    def test_mixed_greedy_rows_match_torch_scores(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        raw = [[50.0, 1.0, 4.0, 2.0, 0.0, -1.0]] * 4
        params = [
            SamplingParams(temperature=0.0, logprobs=3),
            SamplingParams(temperature=0.0, logprob_token_ids=[0, 3]),
            SamplingParams(temperature=0.0, logprobs=0),
            SamplingParams(temperature=0.0),
        ]
        batch = SamplingBatch(params, [[1]] * 4, [[] for _ in range(4)], vocab_size=6)
        original_gate = SamplingBatch.params_allow_native_greedy

        def torch_only_gate(*args, **kwargs):
            if kwargs.get("allow_logprobs"):
                return False
            return original_gate(*args, **kwargs)

        monkeypatch.setattr(
            SamplingBatch,
            "params_allow_native_greedy",
            staticmethod(torch_only_gate),
        )
        expected = sample_from_logits(mx.array(raw), batch, Sampler(mode))
        monkeypatch.undo()
        actual = sample_from_logits(mx.array(raw), batch, Sampler(mode))

        assert actual.token_ids == expected.token_ids
        assert actual.logprobs is not None and expected.logprobs is not None
        np.testing.assert_array_equal(
            actual.logprobs.logprob_token_ids[:, :1],
            expected.logprobs.logprob_token_ids[:, :1],
        )
        np.testing.assert_array_equal(
            actual.logprobs.sampled_token_ranks,
            expected.logprobs.sampled_token_ranks,
        )
        for row in range(4):
            expected_scores = {
                int(token): float(score)
                for token, score in zip(
                    expected.logprobs.logprob_token_ids[row],
                    expected.logprobs.logprobs[row],
                    strict=True,
                )
                if int(token) >= 0 and np.isfinite(score)
            }
            for token, score in zip(
                actual.logprobs.logprob_token_ids[row],
                actual.logprobs.logprobs[row],
                strict=True,
            ):
                token = int(token)
                if token in expected_scores and np.isfinite(score):
                    assert score == pytest.approx(
                        expected_scores[token], abs=2e-6, rel=2e-6
                    )


def create_prompt_tokens_tensor(
    prompt_token_ids: list[list[int]],
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Create padded tensor from variable-length prompt token lists."""
    return make_tensor_with_pad(
        prompt_token_ids,
        pad=vocab_size,
        device=device,
        dtype=torch.int64,
        pin_memory=False,
    )


def create_fake_logits_mlx(batch_size: int, vocab_size: int) -> mx.array:
    """Create uniform logits as MLX array."""
    logits = mx.full((batch_size, vocab_size), 1e-2)
    mx.eval(logits)
    return logits


def create_sampling_metadata(
    batch_size: int,
    vocab_size: int,
    device: torch.device,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> SamplingMetadata:
    """Create SamplingMetadata matching vLLM's structure."""
    output_token_ids = [
        np.random.randint(0, vocab_size, size=NUM_OUTPUT_TOKENS).tolist()
        for _ in range(batch_size)
    ]
    prompt_token_ids = [
        np.random.randint(
            0, vocab_size, size=np.random.randint(1, MAX_NUM_PROMPT_TOKENS)
        ).tolist()
        for _ in range(batch_size)
    ]

    # Determine if all greedy or all random
    all_greedy = temperature < 1e-5
    all_random = not all_greedy

    return SamplingMetadata(
        temperature=None
        if all_greedy
        else torch.full((batch_size,), temperature, device=device),
        all_greedy=all_greedy,
        all_random=all_random,
        top_p=None
        if top_p is None
        else torch.full((batch_size,), top_p, device=device),
        top_k=None
        if top_k is None
        else torch.full((batch_size,), top_k, dtype=torch.int, device=device),
        generators={},
        max_num_logprobs=None,
        prompt_token_ids=create_prompt_tokens_tensor(
            prompt_token_ids, vocab_size, device
        ),
        output_token_ids=output_token_ids,
        frequency_penalties=torch.zeros(batch_size, device=device),
        presence_penalties=torch.zeros(batch_size, device=device),
        repetition_penalties=torch.ones(batch_size, device=device),
        no_penalties=True,
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


class TestMLXToTorchSampling:
    """Test MLX logits -> torch conversion -> vLLM Sampler."""

    @pytest.mark.parametrize("batch_size", [1, 2, 32])
    def test_greedy_sampling_with_vllm_sampler(self, batch_size: int) -> None:
        """Test greedy sampling using vLLM's Sampler with MLX logits."""
        # Create MLX logits with known maximum
        logits_mlx = create_fake_logits_mlx(batch_size, VOCAB_SIZE)
        # Set a clear maximum at different positions per batch
        logits_list = []
        for i in range(batch_size):
            target_idx = (i * 7) % VOCAB_SIZE  # Different max per request
            row = mx.full((VOCAB_SIZE,), 1e-2)
            row = row.at[target_idx].add(10.0)
            logits_list.append(row)
        logits_mlx = mx.stack(logits_list)
        mx.eval(logits_mlx)

        # Convert to torch
        logits_torch = mlx_to_torch(logits_mlx, device="cpu")

        # Create sampling metadata (greedy)
        metadata = create_sampling_metadata(
            batch_size, VOCAB_SIZE, torch.device("cpu"), temperature=0.0
        )

        # Use vLLM's Sampler
        sampler = Sampler()
        output = sampler.forward(logits_torch, metadata)

        # Verify correct tokens sampled
        for i in range(batch_size):
            expected_idx = (i * 7) % VOCAB_SIZE
            assert output.sampled_token_ids[i, 0].item() == expected_idx

    @pytest.mark.parametrize("batch_size", [1, 8])
    @pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
    def test_temperature_sampling(self, batch_size: int, temperature: float) -> None:
        """Test temperature-based sampling with vLLM Sampler."""
        logits_mlx = create_fake_logits_mlx(batch_size, VOCAB_SIZE)
        mx.eval(logits_mlx)

        logits_torch = mlx_to_torch(logits_mlx, device="cpu")
        metadata = create_sampling_metadata(
            batch_size, VOCAB_SIZE, torch.device("cpu"), temperature=temperature
        )

        sampler = Sampler()
        output = sampler.forward(logits_torch, metadata)

        # Should produce valid token IDs
        assert output.sampled_token_ids.shape == (batch_size, 1)
        assert (output.sampled_token_ids >= 0).all()
        assert (output.sampled_token_ids < VOCAB_SIZE).all()

    @pytest.mark.parametrize("top_k", [1, 10, 50])
    def test_top_k_sampling(self, top_k: int) -> None:
        """Test top-k sampling limits candidates."""
        batch_size = 4
        logits_mlx = mx.random.normal((batch_size, VOCAB_SIZE))
        mx.eval(logits_mlx)

        logits_torch = mlx_to_torch(logits_mlx, device="cpu")
        metadata = create_sampling_metadata(
            batch_size,
            VOCAB_SIZE,
            torch.device("cpu"),
            temperature=1.0,
            top_k=top_k,
        )

        sampler = Sampler()
        output = sampler.forward(logits_torch, metadata)

        # With top_k=1, should always pick the maximum
        if top_k == 1:
            expected = torch.argmax(logits_torch, dim=-1)
            assert (output.sampled_token_ids.squeeze() == expected).all()

    @pytest.mark.parametrize("top_p", [0.1, 0.5, 0.9])
    def test_top_p_sampling(self, top_p: float) -> None:
        """Test top-p (nucleus) sampling."""
        batch_size = 4
        # Create skewed logits
        logits_mlx = mx.zeros((batch_size, VOCAB_SIZE))
        # Set first token to have high probability
        logits_list = []
        for _ in range(batch_size):
            row = mx.zeros((VOCAB_SIZE,))
            row = row.at[0].add(10.0)
            logits_list.append(row)
        logits_mlx = mx.stack(logits_list)
        mx.eval(logits_mlx)

        logits_torch = mlx_to_torch(logits_mlx, device="cpu")
        metadata = create_sampling_metadata(
            batch_size,
            VOCAB_SIZE,
            torch.device("cpu"),
            temperature=1.0,
            top_p=top_p,
        )

        sampler = Sampler()
        output = sampler.forward(logits_torch, metadata)

        # With very low top_p and skewed distribution, should mostly pick token 0
        if top_p <= 0.1:
            assert (output.sampled_token_ids == 0).sum() >= batch_size // 2


class TestBatchedPerRequestSampling:
    """Test batched sampling with different params per request."""

    def test_mixed_greedy_and_random(self) -> None:
        """Test batch with some greedy, some random requests."""
        batch_size = 4
        # Create logits with different maxima per request
        logits_list = []
        for i in range(batch_size):
            row = mx.full((VOCAB_SIZE,), 1e-2)
            row = row.at[i * 10].add(10.0)
            logits_list.append(row)
        logits_mlx = mx.stack(logits_list)
        mx.eval(logits_mlx)

        logits_torch = mlx_to_torch(logits_mlx, device="cpu")

        # Create per-request temperatures (half greedy, half random)
        temperatures = torch.tensor([0.0, 1.0, 0.0, 1.0])

        metadata = SamplingMetadata(
            temperature=temperatures,
            all_greedy=False,
            all_random=False,
            top_p=None,
            top_k=None,
            generators={i: torch.Generator().manual_seed(42 + i) for i in [1, 3]},
            max_num_logprobs=None,
            prompt_token_ids=None,
            output_token_ids=[[] for _ in range(batch_size)],
            frequency_penalties=torch.zeros(batch_size),
            presence_penalties=torch.zeros(batch_size),
            repetition_penalties=torch.ones(batch_size),
            no_penalties=True,
            allowed_token_ids_mask=None,
            bad_words_token_ids={},
            logitsprocs=LogitsProcessors(),
        )

        sampler = Sampler()
        output = sampler.forward(logits_torch, metadata)

        # Greedy requests (0, 2) should pick the max
        assert output.sampled_token_ids[0, 0].item() == 0
        assert output.sampled_token_ids[2, 0].item() == 20


class TestV1SeededSamplingGenerator:
    def test_seeded_sampling_generator_advances_across_decode_steps(self) -> None:
        """Seeded sampling should reuse (and advance) a per-request generator."""

        vocab_size = 32
        sampler = Sampler()

        sp = SamplingParams(temperature=1.0, seed=123)
        generator = create_request_generator(sp)
        assert generator is not None

        state = RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=sp,
            generator=generator,
        )

        before = generator.get_state()
        sample_decode_tokens(
            mx.zeros((1, 1, vocab_size), dtype=mx.float32),
            [("r1", state)],
            num_decode=1,
            vocab_size=vocab_size,
            sampler=sampler,
        )
        after_first = generator.get_state()
        sample_decode_tokens(
            mx.zeros((1, 1, vocab_size), dtype=mx.float32),
            [("r1", state)],
            num_decode=1,
            vocab_size=vocab_size,
            sampler=sampler,
        )
        after_second = generator.get_state()

        assert not torch.equal(after_first, before)
        assert not torch.equal(after_second, after_first)


class TestSamplerDevicePolicy:
    """Regression tests for #622: torch sampling must never run on MPS.

    ``exponential_()`` on MPS can return exact zeros, which the vLLM
    sampler's Gumbel-style division turns into inf/NaN rows whose argmax
    lands on an arbitrary vocab id.
    """

    def test_sampling_metadata_tensors_live_on_cpu(self) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.8, top_k=20, top_p=0.9),
                SamplingParams(temperature=1.0, presence_penalty=0.5),
                SamplingParams(temperature=0.7, allowed_token_ids=[1, 2]),
            ],
            [[1, 2], [3], [4]],
            [[], [], []],
            vocab_size=VOCAB_SIZE,
        )

        metadata = batch.make_sampling_metadata()

        assert metadata.temperature is not None
        assert metadata.temperature.device.type == "cpu"
        assert metadata.top_k is not None
        assert metadata.top_k.device.type == "cpu"
        assert metadata.top_p is not None
        assert metadata.top_p.device.type == "cpu"
        assert metadata.prompt_token_ids is not None
        assert metadata.prompt_token_ids.device.type == "cpu"
        assert metadata.frequency_penalties.device.type == "cpu"
        assert metadata.presence_penalties.device.type == "cpu"
        assert metadata.repetition_penalties.device.type == "cpu"
        assert metadata.allowed_token_ids_mask is not None
        assert metadata.allowed_token_ids_mask.device.type == "cpu"

    def test_seeded_generator_lives_on_cpu(self) -> None:
        generator = create_request_generator(SamplingParams(temperature=1.0, seed=7))

        assert generator is not None
        assert generator.device.type == "cpu"

    @pytest.mark.parametrize(
        "overrides",
        [
            None,
            {"repetition_penalty": 1.1},
            {"logprobs": 1},
            {"logprob_token_ids": [1, 2]},
            {"presence_penalty": 0.5},
            {"allowed_token_ids": [1, 2]},
        ],
    )
    def test_bridged_logits_reach_sampler_on_cpu(self, overrides) -> None:
        logits = mx.array([[0.0, 1.0, 4.0, 2.0]], dtype=mx.float32)
        batch = SamplingBatch(
            [SamplingParams(temperature=0.8, top_k=2, **(overrides or {}))],
            [[1]],
            [[]],
            vocab_size=4,
        )
        seen_devices: list[torch.device] = []

        class SpySampler(Sampler):
            def forward(self, logits_torch, sampling_metadata):  # noqa: ANN001
                seen_devices.append(logits_torch.device)
                return super().forward(logits_torch, sampling_metadata)

        runner = make_stub_runner(_native_sampling_enabled=True)
        next_native_rng_key = runner._next_native_sample_key if overrides else None
        result = sample_from_logits(
            logits, batch, SpySampler(), next_native_rng_key=next_native_rng_key
        )

        assert [d.type for d in seen_devices] == ["cpu"]
        assert 0 <= result.token_ids[0] < 4
        assert runner._native_sampling_step == 0


class TestV1SamplingBatch:
    @staticmethod
    def _batch(params_list: list[SamplingParams]) -> SamplingBatch:
        return SamplingBatch(
            params_list,
            [[1]] * len(params_list),
            [[]] * len(params_list),
            vocab_size=VOCAB_SIZE,
        )

    @pytest.mark.parametrize("temperatures", [(0.0, 0.0), (0.7, 1.0), (0.0, 1.0)])
    def test_enabled_native_sampling_advances_counter_only_for_random_rows(
        self, temperatures
    ) -> None:
        all_greedy = all(t == 0.0 for t in temperatures)
        logits = mx.array([[0.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 0.0]])
        batch = SamplingBatch(
            [SamplingParams(temperature=t, top_k=3, top_p=0.8) for t in temperatures],
            [[1], [2]],
            [[], []],
            vocab_size=4,
        )
        runner = make_stub_runner(_native_sampling_enabled=True)
        sampler = Mock(spec=Sampler)
        sampler.forward.side_effect = AssertionError("Native sampling must skip torch")

        result = sample_from_logits(
            logits, batch, sampler, next_native_rng_key=runner._next_native_sample_key
        )

        assert len(result.token_ids) == 2
        for row, temperature in enumerate(temperatures):
            if temperature == 0.0:
                assert result.token_ids[row] == int(mx.argmax(logits[row]).item())
            else:
                assert result.token_ids[row] in {1, 2}
        assert result.logprobs is None
        assert runner._native_sampling_step == (0 if all_greedy else 1)
        sampler.forward.assert_not_called()

    @pytest.mark.parametrize("prompt_logprobs", [0, 1])
    def test_native_random_allows_prompt_logprobs(self, prompt_logprobs) -> None:
        assert SamplingBatch.params_allow_native_random(
            [SamplingParams(temperature=0.8, prompt_logprobs=prompt_logprobs)]
        )

    def test_native_random_rejects_structured_outputs(self) -> None:
        assert not SamplingBatch.params_allow_native_random(
            [
                SamplingParams(
                    temperature=0.8,
                    structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
                )
            ]
        )

    def test_explicit_generator_uses_torch_without_advancing_native_counter(
        self,
    ) -> None:
        logits = mx.array([[0.0, 1.0, 4.0, 2.0]], dtype=mx.float32)
        batch = SamplingBatch(
            [SamplingParams(temperature=0.8)],
            [[1]],
            [[]],
            vocab_size=4,
            generators={0: torch.Generator().manual_seed(7)},
        )
        runner = make_stub_runner(_native_sampling_enabled=True)
        sampler = Mock(spec=Sampler)
        sampler.forward.side_effect = Sampler().forward

        result = sample_from_logits(
            logits, batch, sampler, next_native_rng_key=runner._next_native_sample_key
        )

        assert 0 <= result.token_ids[0] < 4
        sampler.forward.assert_called_once()
        assert runner._native_sampling_step == 0

    def test_prefill_requests_share_one_sampler_batch(self, monkeypatch) -> None:
        logits = mx.arange(24, dtype=mx.float16).reshape(1, 6, 4)
        greedy_params = SamplingParams(temperature=0.0, logprobs=1)
        random_params = SamplingParams(temperature=0.7, top_k=3, logprobs=1)
        generator = torch.Generator().manual_seed(42)
        prefill_reqs = [
            PrefillRequest("p0", [10, 11], greedy_params, [[0]], None, 2, 0, None),
            PrefillRequest(
                "p1", [21, 22], random_params, [[1]], generator, 3, 1, [20, 21, 22]
            ),
        ]
        sampler_calls: list[tuple[mx.array, SamplingBatch]] = []

        def capture_batch(
            logits_2d: mx.array,
            batch: SamplingBatch,
            *_args: object,
            **_kwargs: object,
        ) -> sampling_batch._SamplingResult:
            sampler_calls.append((logits_2d, batch))
            return sampling_batch._SamplingResult([7] * len(batch.sampling_params_list))

        monkeypatch.setattr(sampling_batch, "sample_from_logits", capture_batch)

        result = sampling_batch.sample_prefill_tokens(
            logits,
            prefill_reqs,
            cu_seqlens=[0, 2, 4, 6],
            num_decode=1,
            sampler=Sampler(),
            vocab_size=4,
        )

        assert len(sampler_calls) == 1
        sampled_logits, batch = sampler_calls[0]
        assert sampled_logits.tolist() == [
            [12.0, 13.0, 14.0, 15.0],
            [20.0, 21.0, 22.0, 23.0],
        ]
        assert sampled_logits.dtype == mx.float16
        assert batch.sampling_params_list == [greedy_params, random_params]
        assert batch.prompt_token_id_lists == [[10, 11], [20, 21, 22]]
        assert batch.output_token_id_lists == [[], []]
        assert batch.generators == {1: generator}
        assert result.token_ids == [7, 7]

    def test_empty_prefill_batch_skips_sampling(self) -> None:
        result = sampling_batch.sample_prefill_tokens(
            mx.zeros((1, 0, 4)),
            [],
            cu_seqlens=[0],
            num_decode=0,
            sampler=Sampler(),
            vocab_size=4,
        )

        assert result == sampling_batch._SamplingResult([])

    @pytest.mark.parametrize("has_final", [False, True])
    def test_native_prefill_samples_only_completed_chunks(self, has_final) -> None:
        requests = [
            PrefillRequest(
                "p0", [1, 2], SamplingParams(seed=7), [[0]], None, None, 0, None
            ),
            PrefillRequest(
                "p1",
                [2, 3],
                SamplingParams(temperature=0.7, top_k=1),
                [[1]],
                None,
                2 if has_final else None,
                0,
                None,
            ),
        ]
        runner = make_stub_runner(_native_sampling_enabled=True)
        sampler = Mock(spec=Sampler)
        sampler.forward.side_effect = AssertionError("Native sampling must skip torch")

        result = sampling_batch.sample_prefill_tokens(
            10.0 * mx.eye(4)[None],
            requests,
            cu_seqlens=[0, 2, 4],
            num_decode=0,
            sampler=sampler,
            vocab_size=4,
            next_native_rng_key=runner._next_native_sample_key,
        )

        assert result == sampling_batch._SamplingResult([0, 3 if has_final else 0])
        assert runner._native_sampling_step == int(has_final)
        sampler.forward.assert_not_called()

    @pytest.mark.parametrize("selective_logits", [False, True])
    @pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "processed_logprobs"])
    def test_mixed_prefill_samples_only_completed_chunks(
        self, selective_logits: bool, logprobs_mode: str
    ) -> None:
        # Intermediate chunks surround two final chunks, one of which is a
        # resumed request with generated history. A decode segment precedes
        # them in the logits tensor. Keep the original row mapping in both
        # the full and selective-head layouts.
        params = [
            SamplingParams(
                temperature=0.8,
                seed=7 + i,
                logprobs=2,
                presence_penalty=0.5,
                repetition_penalty=1.2,
            )
            for i in range(5)
        ]
        generators = [create_request_generator(sp) for sp in params]
        before = [generator.get_state() for generator in generators]
        requests = [
            PrefillRequest(
                f"p{i}",
                [2, 3],
                params[i],
                [[i]],
                generators[i],
                2 if i in (1, 3) else None,
                2 if i == 3 else 0,
                [0, 1, 2, 3] if i == 3 else [2, 3],
            )
            for i in range(5)
        ]
        # The intermediate rows must neither sample nor leak logprobs into
        # a neighboring final row. Use distinct distributions for every row.
        rows = mx.random.normal((12, 8))
        boundaries = [0, 2, 4, 6, 8, 10, 12]
        if selective_logits:
            rows = mx.take(rows, mx.array([0, 1, 3, 5, 7, 9, 11]), axis=0)
            boundaries = [0, 2, 3, 4, 5, 6, 7]

        result = sampling_batch.sample_prefill_tokens(
            rows[None],
            requests,
            cu_seqlens=boundaries,
            num_decode=1,
            sampler=Sampler(logprobs_mode=logprobs_mode),
            vocab_size=8,
        )

        for i in (0, 2, 4):
            assert torch.equal(generators[i].get_state(), before[i])
        assert len(result.token_ids) == len(requests)
        assert result.logprobs is not None
        for i in (1, 3):
            request = requests[i]
            reference_generator = create_request_generator(params[i])
            reference = sample_from_logits(
                mx.array(rows[boundaries[i + 2] - 1 : boundaries[i + 2]]),
                SamplingBatch(
                    [params[i]],
                    [request.full_prompt_token_ids[:2]],
                    [request.full_prompt_token_ids[2:] if i == 3 else []],
                    vocab_size=8,
                    generators={0: reference_generator},
                ),
                Sampler(logprobs_mode=logprobs_mode),
            )
            assert result.token_ids[i] == reference.token_ids[0]
            assert torch.equal(
                generators[i].get_state(), reference_generator.get_state()
            )
            assert reference.logprobs is not None
            np.testing.assert_array_equal(
                result.logprobs.logprob_token_ids[i],
                reference.logprobs.logprob_token_ids[0],
            )
            np.testing.assert_allclose(
                result.logprobs.logprobs[i], reference.logprobs.logprobs[0]
            )
            assert (
                result.logprobs.sampled_token_ranks[i]
                == reference.logprobs.sampled_token_ranks[0]
            )

    def test_all_intermediate_prefills_leave_rng_untouched(self, monkeypatch) -> None:
        # This path still runs with a drafter installed, even when there are
        # no decode or final-prefill rows. No sampling work is needed.
        params = SamplingParams(temperature=0.8, seed=7)
        generator = create_request_generator(params)
        before = generator.get_state()
        global_before = torch.random.get_rng_state()
        requests = [
            PrefillRequest("p0", [1, 2], params, [[0]], generator, None, 0, None),
            PrefillRequest("p1", [3, 4], SamplingParams(), [[1]], None, None, 0, None),
        ]

        def unexpected_sample(*args, **kwargs):
            raise AssertionError("Intermediate prompt chunks must not sample")

        monkeypatch.setattr(sampling_batch, "sample_from_logits", unexpected_sample)
        result = sampling_batch.sample_prefill_tokens(
            mx.zeros((1, 4, 8)),
            requests,
            cu_seqlens=[0, 2, 4],
            num_decode=0,
            sampler=Sampler(),
            vocab_size=8,
        )

        assert len(result.token_ids) == len(requests)
        assert result.logprobs is None
        assert torch.equal(generator.get_state(), before)
        assert torch.equal(torch.random.get_rng_state(), global_before)

    def test_can_use_native_greedy_requires_greedy_without_filters(self) -> None:
        assert self._batch([SamplingParams(temperature=0.0)]).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.8)]
        ).can_use_native_greedy()
        # vLLM normalizes top-k/top-p back to no-op under greedy decoding.
        assert self._batch(
            [SamplingParams(temperature=0.0, top_k=5)]
        ).can_use_native_greedy()
        assert self._batch(
            [SamplingParams(temperature=0.0, top_p=0.9)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.8, top_k=5)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.8, top_p=0.9)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, presence_penalty=0.5)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, repetition_penalty=1.1)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, logprobs=1)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, logprob_token_ids=[1, 2])]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, allowed_token_ids=[1, 2])]
        ).can_use_native_greedy()
        bad_sp = SamplingParams(temperature=0.0)
        bad_sp._bad_words_token_ids = [[99]]
        assert not self._batch([bad_sp]).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, logit_bias={1: 5.0})]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0, min_tokens=2)]
        ).can_use_native_greedy()

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=1.0, logit_bias={1: 5.0}),
            SamplingParams(temperature=1.0, min_tokens=2),
        ],
        ids=["logit-bias", "min-tokens"],
    )
    def test_logits_processor_controls_leave_native_random(
        self, params: SamplingParams
    ) -> None:
        assert not SamplingBatch.params_allow_native_random([params])

    def test_min_tokens_leaves_native_paths_only_until_reached(self) -> None:
        params = [
            SamplingParams(temperature=0.0, min_tokens=2),
            SamplingParams(temperature=0.0),
        ]
        assert not SamplingBatch.params_allow_native_greedy(params, [1, 0])
        assert not SamplingBatch.params_allow_native_random(params, [1, 0])
        assert SamplingBatch.params_allow_native_greedy(params, [2, 0])
        assert SamplingBatch.params_allow_native_random(params, [2, 0])
        assert not SamplingBatch(
            params, [[1], [1]], [[5], []], vocab_size=VOCAB_SIZE
        ).can_use_native_greedy()
        assert SamplingBatch(
            params, [[1], [1]], [[5, 6], []], vocab_size=VOCAB_SIZE
        ).can_use_native_greedy()

    def test_logit_bias_changes_greedy_token_for_its_row_only(self) -> None:
        logits = mx.array([[10.0, 1.0, 5.0, 1.0]] * 2, dtype=mx.float32)
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logit_bias={2: 6.0}),
                SamplingParams(temperature=0.0),
            ],
            [[1], [1]],
            [[], []],
            vocab_size=4,
        )
        assert sample_from_logits(logits, batch, Sampler()).token_ids == [2, 0]

    def test_min_tokens_blocks_stop_tokens_until_reached(self) -> None:
        sp = SamplingParams(temperature=0.0, min_tokens=2, stop_token_ids=[0])
        sampler = Sampler()

        def sample(output_token_ids: list[int]) -> int:
            logits = mx.array([[10.0, 1.0, 5.0, 1.0]], dtype=mx.float32)
            batch = SamplingBatch([sp], [[1]], [output_token_ids], vocab_size=4)
            return sample_from_logits(logits, batch, sampler).token_ids[0]

        assert sample([]) == 2
        assert sample([2]) == 2
        assert sample([2, 2]) == 0

    def test_allowed_token_ids_constrains_greedy_sampling(self) -> None:
        """Greedy with allowed_token_ids must fall back and the constraint works."""
        logits = mx.array([[10.0, 1.0, 5.0, 1.0]], dtype=mx.float32)
        batch = SamplingBatch(
            [SamplingParams(temperature=0.0, allowed_token_ids=[2, 3])],
            [[1, 2, 3]],
            [[]],
            vocab_size=4,
        )
        result = sample_from_logits(logits, batch, Sampler())
        assert result.token_ids[0] in [2, 3]

    def test_allowed_token_ids_mixed_batch(self) -> None:
        """Mixed batch: try one constrained, one unconstrained."""
        logits = mx.array(
            [[10.0, 1.0, 5.0, 1.0], [1.0, 10.0, 1.0, 1.0]], dtype=mx.float32
        )
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, allowed_token_ids=[2, 3]),
                SamplingParams(temperature=0.0),
            ],
            [[1, 2], [3, 4]],
            [[], []],
            vocab_size=4,
        )
        result = sample_from_logits(logits, batch, Sampler())
        assert result.token_ids[0] in [2, 3]
        assert result.token_ids[1] == 1  # unconstrained, should pick highest logit

    def test_mixed_disabled_and_enabled_top_k(self) -> None:
        """Mixed top_k=0 (disabled) and top_k=64 rows must not crash.

        Regression for issue #646: the disabled row reached vLLM's sampler as
        raw 0, which the PyTorch top-k path interprets as a gather index of
        vocab_size (out of bounds). It must carry the vocab_size sentinel
        instead, matching GPUInputBatch. Exercises the real Sampler.forward()
        path via sample_from_logits (native greedy is unavailable for a mixed
        batch).
        """
        top_k = 64
        logits = mx.arange(2 * VOCAB_SIZE, dtype=mx.float32).reshape(2, VOCAB_SIZE)
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0),
                SamplingParams(temperature=1.0, top_k=top_k, top_p=0.95),
            ],
            [[1], [2]],
            [[], []],
            vocab_size=VOCAB_SIZE,
        )
        # Disabled row must be normalized to the vocab_size sentinel.
        metadata = batch.make_sampling_metadata()
        assert metadata.top_k is not None
        assert metadata.top_k.tolist() == [VOCAB_SIZE, top_k]

        result = sample_from_logits(logits, batch, Sampler())
        # Greedy row samples from the full vocab: argmax of row 0.
        assert result.token_ids[0] == VOCAB_SIZE - 1
        # Top-k row stays inside the top-64 candidates (values 960..1023).
        assert VOCAB_SIZE - top_k <= result.token_ids[1] < VOCAB_SIZE

    def test_min_p_narrows_candidates_before_top_p(self) -> None:
        """Native sampling applies min_p before top_p."""
        probs = [0.5, 0.4, 0.1]
        logits = mx.array([[float(np.log(p)) for p in probs]], dtype=mx.float32)
        params = [SamplingParams(temperature=1.0, top_p=0.55, min_p=0.25)]
        assert SamplingBatch.params_allow_native_random(params)

        keys = iter([mx.random.key(seed) for seed in range(64)])
        sampled = {
            int(
                SamplingBatch.native_sample_tokens(
                    logits,
                    params,
                    next_native_rng_key=lambda: next(keys),
                    output_lengths=[0],
                ).item()
            )
            for _ in range(64)
        }
        assert sampled == {0}

    def test_min_p_masks_after_temperature_on_torch_path(self) -> None:
        """Torch sampling applies min_p after temperature."""
        sampler = Sampler()
        sampled = set()
        for seed in range(40):
            logits = mx.array([[4.0, 2.0, 0.0, -2.0]], dtype=mx.float32)
            sp = SamplingParams(temperature=2.0, min_p=0.3, seed=seed)
            batch = SamplingBatch(
                [sp],
                [[1]],
                [[]],
                vocab_size=4,
                generators={0: torch.Generator().manual_seed(seed)},
            )
            metadata = batch.make_sampling_metadata()
            assert len(list(metadata.logitsprocs.argmax_invariant)) == 1

            sampled.add(sample_from_logits(logits, batch, sampler).token_ids[0])
        assert sampled == {0, 1}

    def test_bad_words_blocks_greedy_token(self) -> None:
        """Greedy + bad_words_token_ids must fall back and block the banned token."""
        logits = mx.array([[10.0, 1.0, 5.0, 1.0]], dtype=mx.float32)
        sp = SamplingParams(temperature=0.0)
        sp._bad_words_token_ids = [[0]]  # ban token 0 (the highest logit)
        batch = SamplingBatch(
            [sp],
            [[1, 2, 3]],
            [[]],
            vocab_size=4,
        )
        result = sample_from_logits(logits, batch, Sampler())
        assert result.token_ids[0] != 0  # token 0 should be blocked

    def test_can_use_native_greedy_requires_every_request_to_match(self) -> None:
        assert self._batch(
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.0)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.3)]
        ).can_use_native_greedy()
        assert not self._batch(
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.8, top_k=4)]
        ).can_use_native_greedy()

    def test_sampling_metadata_skips_penalty_allocation_when_no_penalties(
        self,
    ) -> None:
        """When the batch has no penalties, the per-request penalty tensors
        should be zero-length placeholders rather than ``batch_size`` allocations.

        Both ``Sampler.apply_penalties`` and ``RejectionSampler`` short-circuit
        on ``no_penalties=True`` before reading these fields, so skipping the
        allocations is safe and removes 3 redundant ``torch.tensor(...)`` calls
        per decode step on hot paths.
        """
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0),
                SamplingParams(temperature=0.8),
                SamplingParams(temperature=1.0, top_k=10),
            ],
            [[1, 2, 3], [4, 5], [6]],
            [[], [], []],
            vocab_size=VOCAB_SIZE,
        )
        assert batch.no_penalties

        metadata = batch.make_sampling_metadata()

        assert metadata.no_penalties is True
        assert metadata.frequency_penalties.numel() == 0
        assert metadata.presence_penalties.numel() == 0
        assert metadata.repetition_penalties.numel() == 0
        assert metadata.frequency_penalties.dtype == torch.float32
        assert metadata.presence_penalties.dtype == torch.float32
        assert metadata.repetition_penalties.dtype == torch.float32

    def test_sampling_metadata_allocates_penalty_tensors_when_penalized(
        self,
    ) -> None:
        """Regression: ensure penalty tensors are still built per-request when
        any request opts into a non-default penalty value.
        """
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0),
                SamplingParams(temperature=0.8, frequency_penalty=0.5),
                SamplingParams(temperature=0.8, repetition_penalty=1.2),
            ],
            [[1], [2], [3]],
            [[], [], []],
            vocab_size=VOCAB_SIZE,
        )
        assert not batch.no_penalties

        metadata = batch.make_sampling_metadata()

        assert metadata.no_penalties is False
        assert metadata.frequency_penalties.tolist() == pytest.approx([0.0, 0.5, 0.0])
        assert metadata.presence_penalties.tolist() == pytest.approx([0.0, 0.0, 0.0])
        assert metadata.repetition_penalties.tolist() == pytest.approx([1.0, 1.0, 1.2])

    def test_sampling_metadata_uses_requested_logprobs(self) -> None:
        batch = SamplingBatch(
            [SamplingParams(temperature=0.0, logprobs=5)],
            [[1, 2, 3]],
            [[]],
            vocab_size=VOCAB_SIZE,
        )

        metadata = batch.make_sampling_metadata()

        assert metadata.max_num_logprobs == 5

    @pytest.mark.parametrize(
        "mode", ["raw_logprobs", "processed_logprobs", "raw_logits", "processed_logits"]
    )
    @pytest.mark.parametrize("specific", [False, True], ids=["topk", "specific_ids"])
    def test_full_vocab_scores_in_a_mixed_batch(
        self, mode: str, specific: bool
    ) -> None:
        # Token 0 wins on raw logits but is disallowed in row 0.
        logits = mx.array([[4.0, 1.0, 3.0, 2.0], [0.0, 3.0, 2.0, 1.0]])
        other = (
            SamplingParams(temperature=0, logprob_token_ids=[3, 0])
            if specific
            else SamplingParams(temperature=0, logprobs=2)
        )
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0, logprobs=-1, allowed_token_ids=[1, 2, 3]),
                other,
            ],
            [[1], [1]],
            [[], []],
            vocab_size=4,
        )

        result = sample_from_logits(logits, batch, Sampler(logprobs_mode=mode))

        assert result.token_ids == [2, 1]
        rows = result.logprobs
        assert rows is not None
        expected = torch.tensor([4.0, 1.0, 3.0, 2.0])
        if mode.startswith("processed"):
            expected[0] = -torch.inf
        if mode.endswith("logprobs"):
            expected = expected.log_softmax(dim=0)
        ids = [2, *expected.argsort(descending=True).tolist()]
        assert rows.logprob_token_ids[0].tolist() == ids
        np.testing.assert_allclose(rows.logprobs[0], expected[ids].numpy(), atol=1e-6)
        assert rows.sampled_token_ranks[0] == ids[1:].index(2) + 1
        expected_other = [1, 3, 0] if specific else [1, 1, 2]
        assert rows.logprob_token_ids[1, :3].tolist() == expected_other

    def test_sample_from_logits_returns_logprobs_for_greedy_request(self) -> None:
        logits = mx.array([[0.0, 1.0, 4.0, 2.0]], dtype=mx.float32)
        batch = SamplingBatch(
            [SamplingParams(temperature=0.0, logprobs=2)],
            [[1, 2, 3]],
            [[]],
            vocab_size=4,
        )

        result = sample_from_logits(logits, batch, Sampler())

        assert result.token_ids == [2]
        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.shape == (1, 3)
        assert result.logprobs.logprob_token_ids[0, 0] == 2
        assert result.logprobs.sampled_token_ranks.tolist() == [1]

    def test_sample_from_logits_returns_requested_token_logprobs(self) -> None:
        logits = mx.array([[0.0, 1.0, 4.0, 2.0]], dtype=mx.float32)
        batch = SamplingBatch(
            [SamplingParams(temperature=0.0, logprob_token_ids=[0, 3])],
            [[1, 2, 3]],
            [[]],
            vocab_size=4,
        )

        result = sample_from_logits(logits, batch, Sampler())

        assert result.token_ids == [2]
        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.tolist() == [[2, 0, 3]]
        expected = torch.log_softmax(torch.tensor([0.0, 1.0, 4.0, 2.0]), dim=0)
        assert result.logprobs.logprobs[0].tolist() == pytest.approx(
            expected[[2, 0, 3]].tolist()
        )
        assert result.logprobs.sampled_token_ranks.tolist() == [1]

    def test_empty_requested_token_list_does_not_request_logprobs(self) -> None:
        params = SamplingParams(temperature=0.0, logprob_token_ids=[])
        batch = SamplingBatch([params], [[1, 2, 3]], [[]], vocab_size=4)

        assert params.num_logprobs is None
        assert batch.can_use_native_greedy()
        assert batch.make_sampling_metadata().logprob_token_ids is None
        assert (
            sample_from_logits(
                mx.array([[0.0, 1.0, 4.0, 2.0]], dtype=mx.float32),
                batch,
                Sampler(),
            ).logprobs
            is None
        )

    @pytest.mark.parametrize("specific_row", [0, 1])
    def test_mixed_specific_and_topk_logprobs_preserve_each_row(
        self, specific_row: int
    ) -> None:
        raw_logits = [[0.0, 1.0, 4.0, 2.0], [5.0, 1.0, 3.0, 2.0]]
        logits = mx.array(raw_logits, dtype=mx.float32)
        specific_params = SamplingParams(temperature=0.0, logprob_token_ids=[0, 3])
        topk_params = SamplingParams(temperature=0.0, logprobs=2)
        sampling_params = [
            specific_params if row == specific_row else topk_params for row in range(2)
        ]
        batch = SamplingBatch(
            sampling_params,
            [[1, 2], [3, 4]],
            [[], []],
            vocab_size=4,
        )

        topk_ids = [[2, 3], [0, 2]]
        assert batch.mixes_topk_and_specific_logprobs
        metadata = batch.make_sampling_metadata()
        assert metadata.max_num_logprobs == -1
        assert metadata.logprob_token_ids is None

        result = sample_from_logits(logits, batch, Sampler())

        assert result.token_ids == [2, 0]
        assert result.logprobs is not None
        expected_ids = []
        for row, sampled_token_id in enumerate(result.token_ids):
            requested_ids = [0, 3] if row == specific_row else topk_ids[row]
            expected_ids.append([sampled_token_id, *requested_ids])
        assert result.logprobs.logprob_token_ids.tolist() == expected_ids
        expected = torch.log_softmax(
            torch.tensor([[0.0, 1.0, 4.0, 2.0], [5.0, 1.0, 3.0, 2.0]]),
            dim=1,
        )
        for row, token_ids in enumerate(expected_ids):
            assert result.logprobs.logprobs[row].tolist() == pytest.approx(
                expected[row, token_ids].tolist()
            )
        assert result.logprobs.sampled_token_ranks.tolist() == [1, 1]

    @pytest.mark.parametrize(
        "logprobs_mode", ["processed_logprobs", "processed_logits"]
    )
    def test_mixed_topk_logprobs_rank_processed_values(
        self, logprobs_mode: str
    ) -> None:
        # Token 0 has the highest raw logit but is not allowed in row 1, so a
        # processed mode must not list it among that row's top-k.
        logits = mx.array(
            [[0.0, 1.0, 4.0, 2.0], [5.0, 1.0, 3.0, 2.0]], dtype=mx.float32
        )
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logprob_token_ids=[0, 3]),
                SamplingParams(
                    temperature=0.0, logprobs=2, allowed_token_ids=[1, 2, 3]
                ),
            ],
            [[1, 2], [3, 4]],
            [[], []],
            vocab_size=4,
        )

        result = sample_from_logits(logits, batch, Sampler(logprobs_mode=logprobs_mode))

        assert result.token_ids == [2, 2]
        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.tolist() == [[2, 0, 3], [2, 2, 3]]
        assert result.logprobs.sampled_token_ranks.tolist() == [1, 1]

    def test_same_row_specific_logprobs_override_topk_without_logits(self) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(
                    temperature=0.0,
                    logprobs=2,
                    logprob_token_ids=[0, 3],
                )
            ],
            [[1, 2]],
            [[]],
            vocab_size=4,
        )

        metadata = batch.make_sampling_metadata()

        assert metadata.max_num_logprobs is None
        assert metadata.logprob_token_ids == {0: [0, 3]}

    def test_mixed_sampled_token_only_and_specific_logprobs_need_no_logits(
        self,
    ) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logprob_token_ids=[0, 3]),
                SamplingParams(temperature=0.0, logprobs=0),
            ],
            [[1, 2], [3, 4]],
            [[], []],
            vocab_size=4,
        )

        assert not batch.mixes_topk_and_specific_logprobs
        metadata = batch.make_sampling_metadata()

        assert metadata.max_num_logprobs is None
        assert metadata.logprob_token_ids == {0: [0, 3], 1: []}

    def test_mixed_topk_logprobs_preserve_scores_across_ties(self) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logprob_token_ids=[0]),
                SamplingParams(temperature=0.0, logprobs=2),
                SamplingParams(temperature=0.0, logprobs=5),
            ],
            [[1], [2], [3]],
            [[], [], []],
            vocab_size=8,
        )
        logits = mx.array(
            [
                [0.0] * 8,
                [-1.0, -1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 0.0],
                list(range(8)),
            ],
            dtype=mx.float32,
        )

        result = sample_from_logits(logits, batch, Sampler())

        assert result.logprobs is not None
        token_ids = result.logprobs.logprob_token_ids
        assert token_ids[0, 1:2].tolist() == [0]
        assert token_ids[1, 1] == 5
        assert token_ids[1, 2] in (3, 6, 7)
        assert result.logprobs.logprobs[1, 1] > result.logprobs.logprobs[1, 2]
        assert token_ids[2, 1:6].tolist() == [7, 6, 5, 4, 3]

    def test_topk_only_batch_uses_max_width_and_masks_shorter_rows(self) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logprobs=1),
                SamplingParams(temperature=0.0, logprobs=3),
                SamplingParams(temperature=0.0),
            ],
            [[1], [2], [3]],
            [[], [], []],
            vocab_size=5,
        )
        logits = mx.array([[4.0, 3.0, 2.0, 1.0, 0.0]] * 3, dtype=mx.float32)

        result = sample_from_logits(logits, batch, Sampler())

        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.shape == (3, 4)
        assert result.logprobs.logprob_token_ids.tolist() == [[0, 0, 1, 2]] * 3
        assert np.isfinite(result.logprobs.logprobs).all()

    def test_specific_ids_batch_keeps_topk_only_rows_at_sampled_column(
        self,
    ) -> None:
        batch = SamplingBatch(
            [
                SamplingParams(temperature=0.0, logprobs=0),
                SamplingParams(temperature=0.0, logprob_token_ids=[2, 1]),
            ],
            [[1], [2]],
            [[], []],
            vocab_size=4,
        )
        logits = mx.array([[4.0, 3.0, 2.0, 1.0]] * 2, dtype=mx.float32)

        result = sample_from_logits(logits, batch, Sampler())

        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.tolist() == [
            [0, 0, 0],
            [0, 2, 1],
        ]
        assert result.logprobs.logprobs[0, 1:].tolist() == [
            -float("inf"),
            -float("inf"),
        ]

    def test_native_logprobs_do_not_enable_deferred_gate(self) -> None:
        params = [SamplingParams(temperature=0.0, logprobs=1)]

        assert not SamplingBatch.params_allow_native_greedy(params)
        assert SamplingBatch.params_allow_native_greedy(params, allow_logprobs=True)

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=0.7, logprobs=1),
            SamplingParams(temperature=0.0, logprobs=-1),
            SamplingParams(temperature=0.0, logprobs=1, repetition_penalty=1.1),
            SamplingParams(temperature=0.0, logprobs=1, allowed_token_ids=[1, 2]),
            SamplingParams(temperature=0.0, logprobs=1, min_tokens=2),
        ],
        ids=["random", "full_vocab", "penalty", "allowed_ids", "min_tokens"],
    )
    def test_unsupported_native_logprobs_keep_torch_sampling(
        self, monkeypatch: pytest.MonkeyPatch, params: SamplingParams
    ) -> None:
        batch = SamplingBatch([params], [[1]], [[]], vocab_size=4)
        sampler = Sampler()

        def fail_native(*args, **kwargs):
            raise AssertionError("native path should not handle this request")

        monkeypatch.setattr(sampling_batch, "gather_native_logprobs", fail_native)
        result = sample_from_logits(mx.array([[0.0, 1.0, 4.0, 2.0]]), batch, sampler)

        assert result.token_ids

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=0.0, logprob_token_ids=[99]),
            SamplingParams(temperature=0.0, logprob_token_ids=[-1]),
            SamplingParams(temperature=0.0, logprobs=99),
        ],
        ids=["specific_above_vocab", "specific_negative", "topk_above_vocab"],
    )
    def test_invalid_logprob_bounds_keep_torch_behavior(
        self, monkeypatch: pytest.MonkeyPatch, params: SamplingParams
    ) -> None:
        batch = SamplingBatch([params], [[1]], [[]], vocab_size=4)

        def fail_native(*args, **kwargs):
            raise AssertionError("invalid bounds must use the Torch path")

        monkeypatch.setattr(sampling_batch, "gather_native_logprobs", fail_native)
        with pytest.raises(RuntimeError):
            sample_from_logits(mx.array([[0.0, 1.0, 4.0, 2.0]]), batch, Sampler())

    def test_model_runner_output_keeps_logprobs_slot_alignment(self) -> None:
        batch = _ExecutionBatch()
        batch.add_output("intermediate", [])
        batch.add_output(
            "decode",
            [7],
            LogprobsLists(
                logprob_token_ids=np.array([[7, 7, 3]], dtype=np.int32),
                logprobs=np.array([[-0.1, -0.1, -2.0]], dtype=np.float32),
                sampled_token_ranks=np.array([1], dtype=np.int32),
            ),
        )

        output = batch.to_model_runner_output()

        assert output.logprobs is not None
        assert output.logprobs.logprob_token_ids.shape == (2, 3)
        assert output.logprobs.slice_request(1, 1).logprob_token_ids[0, 0] == 7

    def test_logprobs_flow_through_request_output_processing(self) -> None:
        sampling_params = SamplingParams(
            temperature=0.0,
            logprobs=2,
            max_tokens=1,
            detokenize=False,
        )
        request = EngineCoreRequest(
            request_id="req-1",
            prompt_token_ids=[1, 2, 3],
            mm_features=None,
            sampling_params=sampling_params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            external_req_id="req-1",
        )
        output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
        output_processor.add_request(request, prompt=None)

        result = output_processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="req-1",
                    new_token_ids=[7],
                    new_logprobs=LogprobsLists(
                        logprob_token_ids=np.array([[7, 5, 3]], dtype=np.int32),
                        logprobs=np.array([[-0.1, -1.0, -2.0]], dtype=np.float32),
                        sampled_token_ranks=np.array([1], dtype=np.int32),
                    ),
                    finish_reason=FinishReason.LENGTH,
                )
            ]
        )

        assert not result.reqs_to_abort
        [request_output] = result.request_outputs
        assert isinstance(request_output, RequestOutput)
        [completion_output] = request_output.outputs
        assert completion_output.token_ids == [7]
        assert completion_output.logprobs is not None
        assert completion_output.logprobs[0] is not None
        assert completion_output.logprobs[0][7].logprob == pytest.approx(-0.1)


class TestV1PenaltyTokenAccounting:
    """Regression tests for prompt vs output token accounting in penalties."""

    @staticmethod
    def _fixed_logits(vocab_size: int, token_a: int, token_b: int) -> mx.array:
        logits = mx.zeros((1, 1, vocab_size), dtype=mx.float32)
        logits = logits.at[:, :, token_a].add(10.0)
        return logits.at[:, :, token_b].add(9.5)

    def test_presence_penalty_does_not_apply_to_prompt_tokens(self) -> None:
        """Presence/frequency penalties should apply only to generated tokens."""
        vocab_size = 64
        prompt_token = 5
        alternative_token = 7
        already_generated_token = 11

        logits = self._fixed_logits(vocab_size, prompt_token, alternative_token)

        # If prompt tokens were incorrectly treated as output tokens, a presence penalty
        # would demote `prompt_token` and flip greedy selection to `alternative_token`.
        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=1.0,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
        )
        state = RequestState(
            # `token_ids` stores prompt + already-generated output tokens.
            # `prompt_len` splits them so presence_penalty is applied to output-only.
            token_ids=[prompt_token, already_generated_token],
            prompt_len=1,
            sampling_params=sp,
            generated_tokens=0,
        )

        next_tokens = sample_decode_tokens(
            logits,
            [("r1", state)],
            num_decode=1,
            vocab_size=vocab_size,
            sampler=Sampler(),
        ).token_ids

        assert next_tokens == [prompt_token]

    def test_frequency_penalty_does_not_apply_to_prompt_tokens(self) -> None:
        """Frequency penalty should apply only to generated tokens."""
        vocab_size = 64
        prompt_token = 5
        alternative_token = 7
        already_generated_token = 11

        logits = self._fixed_logits(vocab_size, prompt_token, alternative_token)

        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            frequency_penalty=1.0,
        )
        state = RequestState(
            token_ids=[prompt_token, already_generated_token],
            prompt_len=1,
            sampling_params=sp,
            generated_tokens=0,
        )

        next_tokens = sample_decode_tokens(
            logits,
            [("r1", state)],
            num_decode=1,
            vocab_size=vocab_size,
            sampler=Sampler(),
        ).token_ids

        assert next_tokens == [prompt_token]

    def test_presence_penalty_applies_to_output_tokens(self) -> None:
        """Presence penalty should apply to generated tokens."""
        vocab_size = 64
        repeated_token = 5
        alternative_token = 7

        logits = torch.zeros((1, vocab_size), dtype=torch.float32)
        logits[0, repeated_token] = 10.0
        logits[0, alternative_token] = 9.5

        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=1.0,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
        )
        metadata = SamplingBatch(
            sampling_params_list=[sp],
            prompt_token_id_lists=[[]],
            # Mock: the model has already generated `repeated_token`, so presence_penalty
            # should demote it and flip greedy selection to `alternative_token`.
            output_token_id_lists=[[repeated_token]],
            vocab_size=vocab_size,
        ).make_sampling_metadata()

        output = Sampler().forward(logits, metadata)

        assert int(output.sampled_token_ids[0, 0].item()) == alternative_token

    def test_frequency_penalty_applies_to_output_tokens(self) -> None:
        """Frequency penalty should apply to generated tokens."""
        vocab_size = 64
        repeated_token = 5
        alternative_token = 7

        logits = torch.zeros((1, vocab_size), dtype=torch.float32)
        logits[0, repeated_token] = 10.0
        logits[0, alternative_token] = 9.5

        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            frequency_penalty=1.0,
        )
        metadata = SamplingBatch(
            sampling_params_list=[sp],
            prompt_token_id_lists=[[]],
            # Mock: the model has already generated `repeated_token` once, so a positive
            # frequency_penalty should reduce its probability and pick `alternative_token`.
            output_token_id_lists=[[repeated_token]],
            vocab_size=vocab_size,
        ).make_sampling_metadata()

        output = Sampler().forward(logits, metadata)

        assert int(output.sampled_token_ids[0, 0].item()) == alternative_token

    def test_repetition_penalty_applies_to_prompt_tokens(self) -> None:
        """Repetition penalty should consider prompt+output tokens (vLLM semantics)."""
        vocab_size = 64
        prompt_token = 5
        alternative_token = 7

        # Model "prefers" prompt_token, but repetition penalty should demote it because
        # it already appears in the prompt.
        logits = torch.zeros((1, vocab_size), dtype=torch.float32)
        logits[0, prompt_token] = 10.0
        logits[0, alternative_token] = 9.5

        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.2,
            frequency_penalty=0.0,
        )
        metadata = SamplingBatch(
            sampling_params_list=[sp],
            # Mock: the prompt already contains `prompt_token`, so repetition_penalty
            # should demote it and prefer `alternative_token`.
            prompt_token_id_lists=[[prompt_token]],
            output_token_id_lists=[[]],
            vocab_size=vocab_size,
        ).make_sampling_metadata()

        output = Sampler().forward(logits, metadata)

        assert int(output.sampled_token_ids[0, 0].item()) == alternative_token

    def test_repetition_penalty_applies_to_output_tokens(self) -> None:
        """Repetition penalty should consider output tokens as well."""
        vocab_size = 64
        repeated_token = 5
        alternative_token = 7

        logits = torch.zeros((1, vocab_size), dtype=torch.float32)
        logits[0, repeated_token] = 10.0
        logits[0, alternative_token] = 9.5

        sp = SamplingParams(
            temperature=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.2,
            frequency_penalty=0.0,
        )
        metadata = SamplingBatch(
            sampling_params_list=[sp],
            prompt_token_id_lists=[[]],
            # Mock: `repeated_token` is already in the generated output, so repetition_penalty
            # should demote it and select `alternative_token`.
            output_token_id_lists=[[repeated_token]],
            vocab_size=vocab_size,
        ).make_sampling_metadata()

        output = Sampler().forward(logits, metadata)

        assert int(output.sampled_token_ids[0, 0].item()) == alternative_token


def test_vllm_metal_no_longer_imports_removed_v1_sampling_modules() -> None:
    """The switchover is complete: nothing under ``vllm_metal``, ``tests`` or
    ``tools`` imports the V1 sampling modules or names that
    vllm-project/vllm#63373 removes. The vendored stack lives in
    ``vllm_metal.v1.sampling``."""
    import ast
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    removed = {
        "vllm.v1.sample.sampler",
        "vllm.v1.sample.metadata",
        "vllm.v1.sample.logits_processor",
        "vllm.v1.sample.thinking_budget_state",
        "vllm.v1.sample.ops.penalties",
        "vllm.v1.sample.ops.bad_words",
        "vllm.v1.sample.ops.logprobs",
    }
    # Names #63373 removes from modules it keeps.
    removed_names = {
        "vllm.v1.sample.ops.topk_topp_sampler": {"TopKTopPSampler", "random_sample"},
        "vllm.utils.torch_utils": {"make_tensor_with_pad"},
    }

    def hits(module: str, names: set[str]) -> bool:
        # Submodule paths (e.g. logits_processor.state) count as the package.
        if any(module == name or module.startswith(name + ".") for name in removed):
            return True
        return bool(names & removed_names.get(module, set()))

    offenders = []
    paths = [
        path
        for package in ("vllm_metal", "tests", "tools")
        for path in (repo / package).rglob("*.py")
    ]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and hits(
                node.module or "", {alias.name for alias in node.names}
            ):
                offenders.append(f"{path.relative_to(repo)}:{node.lineno}")
            elif isinstance(node, ast.Import) and any(
                hits(alias.name, set()) for alias in node.names
            ):
                offenders.append(f"{path.relative_to(repo)}:{node.lineno}")
    assert offenders == []


def test_gather_logprobs_runs_eagerly_without_torch_compile() -> None:
    logprobs = torch.log_softmax(torch.tensor([[0.0, 3.0, 1.0, 2.0]]), dim=-1)
    with torch.compiler.set_stance("fail_on_recompile"):
        result = Sampler.gather_logprobs(logprobs, 2, torch.tensor([3]))
    assert result.selected_token_ranks.tolist() == [2]
    assert result.logprob_token_ids.tolist() == [[3, 1, 3]]
