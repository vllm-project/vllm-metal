# SPDX-License-Identifier: Apache-2.0
"""Tests for MLX-native temperature/top-k/top-p sampling."""

import math
from unittest.mock import Mock

import mlx.core as mx
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

from tests.stub_runner import make_stub_runner
from vllm_metal.metal import get_ops
from vllm_metal.v1.sampling_batch import SamplingBatch, native_sampling_key

VOCAB_SIZE = 512
BATCH_SIZE = 4


def _reference_filtered_logits(
    logits: mx.array,
    temperatures: list[float],
    top_k: list[int],
    top_p: list[float],
    min_p: list[float],
) -> torch.Tensor:
    values = torch.tensor(logits.astype(mx.float32).tolist())
    scales = torch.tensor([temperature or 1.0 for temperature in temperatures])
    values /= scales[:, None]
    probabilities = values.softmax(dim=-1)
    threshold = torch.tensor(min_p)[:, None] * probabilities.amax(dim=-1, keepdim=True)
    values.masked_fill_(probabilities < threshold, -float("inf"))
    return apply_top_k_top_p(
        values,
        torch.tensor([k if k > 0 else values.shape[-1] for k in top_k]),
        torch.tensor(top_p),
    )


def _random_params(**overrides) -> SamplingParams:
    defaults = {"temperature": 0.7, "top_k": 20, "top_p": 0.95}
    defaults.update(overrides)
    return SamplingParams(**defaults)


class TestNativeRandomEligibility:
    def test_plain_temperature_top_k_top_p_batch_is_eligible(self) -> None:
        params = [
            _random_params(temperature=0.7),
            _random_params(temperature=1.0),
        ]

        assert SamplingBatch.params_allow_native_random(params)

    def test_empty_specific_token_list_is_eligible(self) -> None:
        assert SamplingBatch.params_allow_native_random(
            [_random_params(logprob_token_ids=[])]
        )

    @pytest.mark.parametrize(
        ("label", "params_list"),
        [
            ("greedy request", [_random_params(temperature=0.0)]),
            (
                "mixed greedy and random",
                [_random_params(), _random_params(temperature=0.0)],
            ),
            (
                "mixed top_k",
                [_random_params(top_k=20), _random_params(top_k=40)],
            ),
            (
                "mixed top_p",
                [_random_params(top_p=0.95), _random_params(top_p=0.8)],
            ),
            (
                "mixed min_p",
                [_random_params(min_p=0.1), _random_params(min_p=0.0)],
            ),
            (
                "seeded request",
                [_random_params(seed=7), _random_params()],
            ),
        ],
    )
    def test_per_row_masks_keep_mixed_batches_eligible(
        self, label, params_list
    ) -> None:
        """Masks are per row: one request must never push the whole batch
        onto the torch sampler (that serialises every decode step)."""
        assert SamplingBatch.params_allow_native_random(params_list)

    @pytest.mark.parametrize(
        ("label", "params_list"),
        [
            ("empty batch", []),
            ("frequency penalty", [_random_params(frequency_penalty=0.5)]),
            ("presence penalty", [_random_params(presence_penalty=0.5)]),
            ("repetition penalty", [_random_params(repetition_penalty=1.2)]),
            ("sample logprobs", [_random_params(logprobs=1)]),
            (
                "logprob token ids",
                [_random_params(logprob_token_ids=[1, 2])],
            ),
            (
                "allowed token ids",
                [_random_params(allowed_token_ids=[1, 2])],
            ),
            ("logit bias", [_random_params(logit_bias={1: 5.0})]),
            ("min tokens still pending", [_random_params(min_tokens=2)]),
        ],
    )
    def test_ineligible_batches_fall_back(self, label, params_list) -> None:
        assert not SamplingBatch.params_allow_native_random(params_list)

    def test_bad_words_fall_back(self) -> None:
        params = _random_params()
        params._bad_words_token_ids = [[99]]

        assert not SamplingBatch.params_allow_native_random([params])

    def test_min_tokens_returns_to_native_random_once_reached(self) -> None:
        params = [_random_params(min_tokens=2), _random_params()]
        assert not SamplingBatch.params_allow_native_random(params, [1, 0])
        assert SamplingBatch.params_allow_native_random(params, [2, 0])


class TestTopKTopPMaskParity:
    """The MLX mask must keep exactly the candidates vLLM's mask keeps."""

    @pytest.mark.parametrize(
        ("top_k", "top_p"),
        [
            (20, 1.0),
            (0, 0.95),
            (20, 0.95),
            (1, 1.0),
            (0, 1.0),
            (VOCAB_SIZE, 0.5),
            (0, 0.999999),
        ],
    )
    def test_mask_matches_vllm_reference(self, top_k: int, top_p: float) -> None:
        logits = mx.random.normal((BATCH_SIZE, VOCAB_SIZE), key=mx.random.key(42))
        mx.eval(logits)
        logits_torch = torch.tensor(logits.tolist())
        k_arg = (
            None
            if top_k <= 0 or top_k >= VOCAB_SIZE
            else torch.full((BATCH_SIZE,), top_k)
        )
        p_arg = None if top_p == 1.0 else torch.full((BATCH_SIZE,), top_p)

        expected = apply_top_k_top_p(logits_torch, k_arg, p_arg)

        actual = SamplingBatch._filter_candidate_logits(
            logits, [top_k] * BATCH_SIZE, [top_p] * BATCH_SIZE, [0.0] * BATCH_SIZE
        )

        assert actual.tolist() == expected.tolist()

    def test_top_p_boundary_ties_are_masked_positionally(self) -> None:
        """Boundary ties must not all survive (vLLM masks sorted positions).

        Four equal logits at top_p=0.25: each holds 0.25 mass, so exactly
        one sorted position has leading mass < 0.25 and only one survives.
        """
        logits = mx.array([[2.0, 2.0, 2.0, 2.0]])
        logits_torch = torch.full((1, 4), 2.0)

        masked_ref = apply_top_k_top_p(logits_torch, None, torch.full((1,), 0.25))

        masked = SamplingBatch._filter_candidate_logits(logits, [0], [0.25], [0.0])

        kept_count = sum(v != float("-inf") for v in masked.tolist()[0])
        kept_count_ref = int((masked_ref != float("-inf")).sum().item())
        assert kept_count == kept_count_ref == 1

    def test_per_row_masks_match_vllm_reference(self) -> None:
        """Each row keeps exactly the candidates vLLM keeps for its own k/p."""
        logits = mx.random.normal((4, VOCAB_SIZE), key=mx.random.key(9))
        mx.eval(logits)
        top_k = [20, 0, 7, VOCAB_SIZE]
        top_p = [1.0, 0.9, 0.5, 0.75]
        expected = apply_top_k_top_p(
            torch.tensor(logits.tolist()),
            torch.tensor([20, VOCAB_SIZE, 7, VOCAB_SIZE]),
            torch.tensor(top_p),
        )

        actual = SamplingBatch._filter_candidate_logits(logits, top_k, top_p, [0.0] * 4)

        assert actual.tolist() == expected.tolist()

    @pytest.mark.parametrize(
        ("logits", "top_k", "expected"),
        [
            pytest.param(
                [[3.0, 2.0, 2.0, 2.0, 1.0, 0.0]],
                [2],
                [[3.0, 2.0, 2.0, 2.0, -mx.inf, -mx.inf]],
                id="single-row",
            ),
            pytest.param(
                [[3.0, 2.0, 2.0, 2.0, 1.0, 0.0], [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]],
                [2, 4],
                [
                    [3.0, 2.0, 2.0, 2.0, -mx.inf, -mx.inf],
                    [5.0, 4.0, 3.0, 2.0, -mx.inf, -mx.inf],
                ],
                id="mixed-top-k",
            ),
        ],
    )
    def test_top_k_keeps_all_ties_at_each_rows_kth_value(
        self, logits, top_k, expected
    ) -> None:
        logits = mx.array(logits)

        actual = SamplingBatch._filter_candidate_logits(
            logits, top_k, [1.0] * len(top_k), [0.0] * len(top_k)
        )

        assert actual.tolist() == expected

    @pytest.mark.parametrize("top_k", [0, 200], ids=["top-p", "top-k-and-p"])
    def test_top_p_keeps_half_the_candidates_when_all_logits_tie(self, top_k) -> None:
        logits = mx.full((1, 2000), 1.5)
        expected = [[-mx.inf] * 1000 + [1.5] * 1000]

        actual = SamplingBatch._filter_candidate_logits(logits, [top_k], [0.5], [0.0])

        assert mx.sort(actual).tolist() == expected

    def test_near_equal_logits_match_upstream_top_k_top_p(self) -> None:
        logits = mx.concatenate(
            [mx.linspace(5.0, 4.999, 1400), mx.linspace(-10.0, -20.0, 600)]
        )[None, :]
        expected = apply_top_k_top_p(
            torch.tensor(logits.tolist()), torch.tensor([1200]), torch.tensor([0.5])
        )

        actual = SamplingBatch._filter_candidate_logits(logits, [1200], [0.5], [0.0])

        assert actual.tolist() == expected.tolist()

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_combined_filters_preserve_low_precision_candidate_values(
        self, dtype
    ) -> None:
        logits = (
            mx.random.normal((4, VOCAB_SIZE), key=mx.random.key(53)) * 2.5
        ).astype(dtype)
        temperatures = [0.0, 0.8, 1.2, 1.0]
        top_k = [0, 25, 0, 12]
        top_p = [1.0, 0.9, 0.85, 0.7]
        min_p = [0.0, 0.05, 0.1, 0.02]
        expected = _reference_filtered_logits(logits, temperatures, top_k, top_p, min_p)
        cutoff = expected.masked_fill(expected.isneginf(), float("inf")).amin(
            dim=-1, keepdim=True
        )

        masked = SamplingBatch._filter_candidate_logits(
            logits, top_k, top_p, min_p, temperatures=temperatures
        )
        actual = torch.tensor(masked.tolist())

        # Equal boundary logits may select different IDs across sort implementations.
        torch.testing.assert_close(
            actual.sort(dim=-1).values,
            expected.sort(dim=-1).values,
            rtol=1e-6,
            atol=1e-6,
        )
        assert torch.equal(actual > cutoff, expected > cutoff)
        assert mx.array_equal(masked[0], logits[0].astype(mx.float32)).item()

    @pytest.mark.parametrize(
        ("size", "tail", "peaks", "top_p", "kept"),
        [
            (512, -38.0, 64, 0.5, 33),
            (151936, -32.0, 64, 0.5, 33),
            (151936, -32.0, 80, 0.95, 77),
        ],
    )
    def test_top_p_counts_tiny_tail_mass_before_breaking_ties(
        self, size, tail, peaks, top_p, kept
    ) -> None:
        # The tiny positive tail pushes the prefix just past a tie boundary.
        logits = mx.full((size,), tail)
        logits[: 4 * peaks : 4] = 0.0
        if peaks == 80:
            logits[320:327] = -16.0
            logits[327:338] = -17.75

        actual = SamplingBatch._filter_candidate_logits(
            logits[None], [0], [top_p], [0.0]
        )

        expected = mx.full((size,), -mx.inf)
        expected[: 4 * kept : 4] = 0.0
        assert mx.array_equal(actual[0], expected).item()

    @pytest.mark.parametrize(
        ("size", "top_k", "min_p"),
        [(151937, 0, 0.0), (2048, 3, 0.0), (151936, 3, 4.66e-15)],
        ids=["odd-vocab", "saturated-bin", "min-p"],
    )
    def test_tail_mass_retains_both_maxima_at_half_probability(
        self, size, top_k, min_p
    ) -> None:
        logits = mx.full((size,), -100.0 if top_k else -mx.inf)
        if not top_k:
            logits[388:390] = -32.0
            logits[-1] = -32.0
        elif min_p:
            logits[388:391] = -32.0
        else:
            logits[::4] = -36.5
        logits[:2] = 0.0

        actual = SamplingBatch._filter_candidate_logits(
            logits[None], [top_k], [0.5], [min_p]
        )

        assert actual[0, :2].tolist() == [0.0, 0.0]
        assert mx.all(actual[0, 2:] == -mx.inf).item()

    @pytest.mark.parametrize("top_k", [1, 20, 64, 65, 128, 129, 256, 512, 1024])
    def test_top_k_on_odd_vocab_keeps_boundary_ties_and_last_token(self, top_k) -> None:
        logits = -(mx.arange(32001, dtype=mx.float32) // 3) / 64
        logits[-1] = 1.0
        actual = SamplingBatch._filter_candidate_logits(
            logits[None], [top_k], [1.0], [0.0]
        )
        # The final token ranks first, then the remaining tokens are descending.
        cutoff = 1.0 if top_k == 1 else logits[top_k - 2]
        expected = mx.where(logits >= cutoff, logits, -mx.inf)
        assert mx.array_equal(actual[0], expected).item()

    def test_qwen_sized_vocabulary_matches_upstream_candidate_mask(self) -> None:
        logits = mx.random.normal((2, 151936), key=mx.random.key(31)) * 2.5
        expected = _reference_filtered_logits(
            logits, [1.0, 1.0], [50, 0], [0.95, 0.9], [0.0, 0.0]
        )

        actual = SamplingBatch._filter_candidate_logits(
            logits, [50, 0], [0.95, 0.9], [0.0, 0.0]
        )

        assert actual.tolist() == expected.tolist()

    @pytest.mark.parametrize(
        ("logit_scale", "top_p"),
        [(2.5, 0.9), (1e-4, 0.9), (1.0, 0.999999)],
        ids=["wide", "nearly-tied", "near-one"],
    )
    def test_large_vocabulary_top_p_keeps_a_minimal_probability_prefix(
        self, logit_scale, top_p
    ) -> None:
        logits = mx.random.normal((4, 151936), key=mx.random.key(123)) * logit_scale
        values = torch.tensor(logits.tolist(), dtype=torch.float64)
        probabilities = values.softmax(dim=-1)
        tolerance = torch.finfo(torch.float32).eps

        actual = SamplingBatch._filter_candidate_logits(
            logits, [0] * 4, [top_p] * 4, [0.0] * 4
        )
        kept = torch.tensor(actual.tolist()).isfinite()
        mass = (probabilities * kept).sum(dim=-1)
        last_probability = probabilities.masked_fill(~kept, float("inf")).amin(dim=-1)

        assert torch.all(mass >= top_p - tolerance)
        assert torch.all(mass - last_probability <= top_p + tolerance)
        assert torch.all(
            values.masked_fill(kept, -float("inf")).amax(dim=-1)
            <= values.masked_fill(~kept, float("inf")).amin(dim=-1)
        )

    @pytest.mark.parametrize("tail_logit", [-20.0, -26.0])
    def test_top_p_keeps_required_mass_with_one_dominant_token_and_a_long_tail(
        self, tail_logit
    ) -> None:
        vocab_size = 262144
        top_p = 0.999999
        logits = mx.concatenate(
            [mx.array([0.0]), mx.full((vocab_size - 1,), tail_logit)]
        )
        tail_weight = math.exp(tail_logit)
        total_weight = 1.0 + (vocab_size - 1) * tail_weight
        tolerance = torch.finfo(torch.float32).eps

        actual = SamplingBatch._filter_candidate_logits(
            logits[None, :], [0], [top_p], [0.0]
        )
        kept = int(mx.sum(mx.isfinite(actual)).item())
        kept_mass = (1.0 + (kept - 1) * tail_weight) / total_weight

        assert actual[0, 0].item() == 0.0
        assert kept_mass >= top_p - tolerance
        assert kept_mass - tail_weight / total_weight <= top_p + tolerance

    @pytest.mark.parametrize("tail_logit", [-14.0, -15.9])
    @pytest.mark.parametrize("top_k", [511, 512, 513, 1024])
    def test_top_k_top_p_keeps_a_minimal_prefix_with_one_dominant_token(
        self, tail_logit, top_k
    ) -> None:
        logits = mx.array(
            [[0.0] + [tail_logit] * (top_k - 1) + [-40.0] * (4096 - top_k)]
        )
        probabilities = torch.tensor(logits.tolist(), dtype=torch.float64)
        probabilities[:, top_k:] = -torch.inf
        probabilities = probabilities.softmax(dim=-1)
        top_p = float(torch.tensor(0.999999))
        tolerance = torch.finfo(torch.float32).eps

        actual = SamplingBatch._filter_candidate_logits(logits, [top_k], [top_p], [0.0])
        kept = torch.tensor(actual.tolist()).isfinite()
        kept_mass = probabilities[kept].sum()
        last_probability = probabilities[kept].amin()

        assert actual[0, 0].item() == 0.0
        assert not kept[0, top_k:].any()
        assert kept_mass >= top_p - tolerance
        assert kept_mass - last_probability <= top_p + tolerance

    def test_filter_reads_strided_logits_without_changing_the_source(self) -> None:
        source = mx.random.normal((8, VOCAB_SIZE + 3), key=mx.random.key(71))
        original = source.tolist()
        logits = source[::2, 1:-2]
        expected = _reference_filtered_logits(
            logits, [1.0] * 4, [20, 0, 7, 1], [1.0, 0.9, 0.5, 1.0], [0.0] * 4
        )

        actual = SamplingBatch._filter_candidate_logits(
            logits, [20, 0, 7, 1], [1.0, 0.9, 0.5, 1.0], [0.0] * 4
        )

        assert actual.tolist() == expected.tolist()
        assert source.tolist() == original

    @pytest.mark.parametrize(
        ("logits", "top_k", "top_p", "expected"),
        [
            pytest.param([-mx.inf] * 4, 2, 0.9, [-mx.inf] * 4, id="all-masked"),
            pytest.param([math.nan] * 4, 2, 0.9, [math.nan] * 4, id="all-nan"),
            pytest.param(
                [-mx.inf, 1.0, -mx.inf, 2.0],
                4,
                1.0,
                [-mx.inf, 1.0, -mx.inf, 2.0],
                id="fewer-candidates-than-k",
            ),
            pytest.param(
                [math.nan, 3.0, 1.0, 2.0],
                2,
                1.0,
                [-mx.inf, 3.0, -mx.inf, 2.0],
                id="mixed-nan-and-finite",
            ),
        ],
    )
    def test_filter_preserves_valid_candidates_in_non_finite_rows(
        self, logits, top_k, top_p, expected
    ) -> None:
        logits = mx.array([logits])

        actual = SamplingBatch._filter_candidate_logits(logits, [top_k], [top_p], [0.0])

        torch.testing.assert_close(
            torch.tensor(actual.tolist()),
            torch.tensor([expected]),
            rtol=0,
            atol=0,
            equal_nan=True,
        )

    @pytest.mark.parametrize("top_k", [1, 2, 4])
    @pytest.mark.parametrize("top_p", [1.0, 0.9])
    def test_positive_infinity_preserves_upstream_top_k_mask(
        self, top_k, top_p
    ) -> None:
        logits = [[float("inf"), 3.0, 2.0, 1.0]]
        expected = apply_top_k_top_p(
            torch.tensor(logits), torch.tensor([top_k]), torch.tensor([top_p])
        )

        actual = SamplingBatch._filter_candidate_logits(
            mx.array(logits), [top_k], [top_p], [0.0]
        )

        assert actual.tolist() == expected.tolist()

    def test_log_space_min_p_matches_softmax_threshold_on_mixed_rows(self) -> None:
        """Log-space min_p keeps the exact same candidates as probability thresholding."""
        logits = mx.random.normal((4, VOCAB_SIZE), key=mx.random.key(31)) * 2.0
        min_p = [0.0, 0.05, 0.5, 1.0]

        masked = SamplingBatch._apply_min_p_mask(logits, min_p)
        probs = mx.softmax(logits, axis=-1)
        expected = mx.where(
            probs
            >= mx.array(min_p, dtype=mx.float32)[:, None]
            * probs.max(axis=-1, keepdims=True),
            logits,
            -mx.inf,
        )
        mx.eval(masked, expected)

        assert mx.array_equal(masked, expected).item()
        assert mx.array_equal(masked[0], logits[0]).item()

    @pytest.mark.parametrize(
        ("logits", "min_p", "expected"),
        [
            pytest.param(
                [0.0, -120.0, -200.0], 0.0, [0.0, -120.0, -200.0], id="disabled"
            ),
            pytest.param(
                [0.0, -120.0, -200.0], 1e-50, [0.0, -120.0, -200.0], id="fp32-underflow"
            ),
            pytest.param([0.0, 0.0, -1.0], 1.0, [0.0, 0.0, -mx.inf], id="maximum-ties"),
            pytest.param([-mx.inf, -mx.inf], 0.5, [-mx.inf, -mx.inf], id="all-masked"),
        ],
    )
    def test_min_p_preserves_disabled_rows_and_boundary_candidates(
        self, logits, min_p, expected
    ) -> None:
        actual = SamplingBatch._apply_min_p_mask(mx.array([logits]), [min_p])

        assert actual.tolist() == [expected]

    @pytest.mark.parametrize(
        ("top_k", "top_p", "min_p"),
        [(0, 1.0, 0.05), (20, 1.0, 0.0), (0, 0.9, 0.0), (20, 0.95, 0.05)],
    )
    def test_native_filtered_draws_match_reference_without_argsort(
        self, monkeypatch, top_k, top_p, min_p
    ) -> None:
        logits = mx.random.normal((2, VOCAB_SIZE), key=mx.random.key(37)) * 2.0
        params = [
            _random_params(temperature=0.0),
            _random_params(temperature=0.8, top_k=top_k, top_p=top_p, min_p=min_p),
        ]
        key = mx.random.key(99)
        reference = _reference_filtered_logits(
            logits, [0.0, 0.8], [0, top_k], [1.0, top_p], [0.0, min_p]
        )
        expected = get_ops().gumbel_sample(
            mx.array(reference.tolist()),
            mx.repeat(key.view(mx.int64), 2),
            mx.arange(2, dtype=mx.int64),
            mx.array([0.0, 1.0]),
        )

        monkeypatch.setattr(
            mx,
            "argsort",
            Mock(side_effect=AssertionError("Unexpected vocabulary sort")),
        )

        actual = SamplingBatch.native_sample_tokens(
            logits,
            params,
            next_native_rng_key=lambda: key,
            output_lengths=[0, 0],
        )

        assert actual.tolist() == expected.tolist()


class TestMlxRandomTokens:
    def test_greedy_row_with_tied_maximum_stays_on_the_argmax(self) -> None:
        """A greedy row in a mixed batch picks the lowest token ID on an exact tie."""
        logits = mx.array([[1.0, 5.0, 5.0, 0.0], [1.0, 2.0, 3.0, 4.0]])
        params = [
            _random_params(temperature=0.0),
            _random_params(temperature=1.0, top_k=0, top_p=0.9),
        ]
        expected = int(mx.argmax(logits[0]).item())

        drawn = set()
        for seed in range(50):
            tokens = SamplingBatch._native_random_tokens(
                logits, params, mx.random.key(seed)
            )
            mx.eval(tokens)
            drawn.add(int(tokens.tolist()[0]))

        assert drawn == {expected}

    def test_mixed_batch_rows_follow_their_own_params(self) -> None:
        """A greedy row sticks to its argmax and a narrow top-k row stays inside
        its candidates while a wide row keeps exploring — all in one draw."""
        logits = mx.random.normal((3, VOCAB_SIZE), key=mx.random.key(21))
        mx.eval(logits)
        argmax = int(mx.argmax(logits[0]).item())
        narrow_candidates = {int(i) for i in mx.argsort(logits[1])[::-1][:4].tolist()}
        params = [
            _random_params(temperature=0.0),
            _random_params(temperature=1.5, top_k=4, top_p=1.0),
            _random_params(temperature=2.0, top_k=0, top_p=1.0),
        ]
        assert SamplingBatch.params_allow_native_random(params)

        greedy_row, narrow_row, wide_row = set(), set(), set()
        key = mx.random.key(1)
        for _ in range(200):
            key, subkey = mx.random.split(key)
            tokens = SamplingBatch._native_random_tokens(logits, params, subkey)
            mx.eval(tokens)
            g, n, w = tokens.tolist()
            greedy_row.add(g)
            narrow_row.add(n)
            wide_row.add(w)

        assert greedy_row == {argmax}
        assert narrow_row <= narrow_candidates and len(narrow_row) > 1
        assert len(wide_row) > len(narrow_candidates)

    def test_samples_stay_inside_candidate_set(self) -> None:
        candidate_count = 8
        logits = mx.full((BATCH_SIZE, VOCAB_SIZE), -100.0)
        logits[:, :candidate_count] = mx.linspace(5.0, 1.0, candidate_count)[None, :]
        mx.eval(logits)
        params = [_random_params(top_k=candidate_count)] * BATCH_SIZE

        sampled = []
        key = mx.random.key(0)
        for _ in range(200):
            key, subkey = mx.random.split(key)
            tokens = SamplingBatch._native_random_tokens(logits, params, subkey)
            mx.eval(tokens)
            sampled.extend(tokens.tolist())

        assert all(0 <= token < candidate_count for token in sampled)
        assert len(set(sampled)) > 1

    @pytest.mark.parametrize("top_k", [2**31, 2**63 - 1])
    def test_top_k_beyond_int32_matches_disabled_top_k(self, top_k: int) -> None:
        """vLLM accepts any positive top_k; one past the vocabulary disables it."""
        logits = mx.random.normal((BATCH_SIZE, VOCAB_SIZE), key=mx.random.key(5))
        mx.eval(logits)
        key = mx.random.key(13)

        huge = SamplingBatch._native_random_tokens(
            logits, [_random_params(top_k=top_k)] * BATCH_SIZE, key
        )
        disabled = SamplingBatch._native_random_tokens(
            logits, [_random_params(top_k=0)] * BATCH_SIZE, key
        )
        mx.eval(huge, disabled)

        assert huge.tolist() == disabled.tolist()

    def test_same_key_is_deterministic(self) -> None:
        logits = mx.random.normal((BATCH_SIZE, VOCAB_SIZE), key=mx.random.key(3))
        mx.eval(logits)
        params = [_random_params()] * BATCH_SIZE
        key = mx.random.key(11)

        first = SamplingBatch._native_random_tokens(logits, params, key)
        second = SamplingBatch._native_random_tokens(logits, params, key)
        mx.eval(first, second)

        assert first.tolist() == second.tolist()

    def test_per_row_temperatures_shape_distinct_distributions(self) -> None:
        """Row temperatures are per-row facts: a near-zero-temperature row
        must stick to the argmax while a hot row keeps exploring."""
        logits = mx.array([[5.0, 4.5, 4.0, 3.5]] * 2)
        mx.eval(logits)
        params = [
            _random_params(temperature=0.01, top_k=0, top_p=1.0),
            _random_params(temperature=2.0, top_k=0, top_p=1.0),
        ]

        cold_row, hot_row = set(), set()
        key = mx.random.key(7)
        for _ in range(100):
            key, subkey = mx.random.split(key)
            tokens = SamplingBatch._native_random_tokens(logits, params, subkey)
            mx.eval(tokens)
            cold_row.add(tokens.tolist()[0])
            hot_row.add(tokens.tolist()[1])

        assert cold_row == {0}
        assert len(hot_row) > 1

    def test_distribution_tracks_probabilities(self) -> None:
        probs = [0.5, 0.3, 0.2]
        logits = mx.log(mx.array([probs] * 64))
        mx.eval(logits)
        params = [_random_params(temperature=1.0, top_k=0, top_p=1.0)] * 64

        counts = [0, 0, 0]
        key = mx.random.key(5)
        draws = 0
        for _ in range(400):
            key, subkey = mx.random.split(key)
            tokens = SamplingBatch._native_random_tokens(logits, params, subkey)
            mx.eval(tokens)
            for token in tokens.tolist():
                counts[token] += 1
                draws += 1

        for index, expected in enumerate(probs):
            assert abs(counts[index] / draws - expected) < 0.02


class TestNativeSamplingKey:
    @pytest.mark.parametrize(
        ("seed", "step", "legacy_key_seed"),
        [
            (0, 0, 0xCFD8C22A91380BA0),
            (7, 3, 0x3D1DD505FE98FC2C),
            (-7, 3, 0xA9DE8C3DA842F403),
        ],
    )
    def test_engine_keys_are_separate_from_legacy_request_keys(
        self, seed: int, step: int, legacy_key_seed: int
    ) -> None:
        """Preserve #1233's request keys without sharing the engine stream."""
        request_key = native_sampling_key(seed, step)
        engine_key = native_sampling_key(seed, step, domain="engine")
        legacy_key = mx.random.key(legacy_key_seed)
        mx.eval(request_key, engine_key, legacy_key)
        assert request_key.tolist() == legacy_key.tolist()
        assert engine_key.tolist() != request_key.tolist()

    @pytest.mark.parametrize("seed", [0, 42, -7])
    def test_engine_seed_and_step_reproduce_keys_and_tokens(self, seed: int) -> None:
        runner = make_stub_runner(
            _native_sampling_enabled=True, _native_sampling_step=11
        )
        runner.model_config.seed = seed
        key = runner._next_native_sample_key()
        same_key = native_sampling_key(seed, 11, domain="engine")
        next_key = runner._next_native_sample_key()
        logits = mx.zeros((8, VOCAB_SIZE))
        params = [_random_params(temperature=0.8, top_k=0, top_p=1.0)] * 8
        tokens = [
            SamplingBatch.native_sample_tokens(
                logits,
                params,
                next_native_rng_key=lambda k=k: k,
                output_lengths=[0] * len(params),
            )
            for k in (key, same_key, next_key)
        ]
        mx.eval(key, same_key, next_key, *tokens)
        assert key.tolist() == same_key.tolist()
        assert key.tolist() != next_key.tolist()
        assert tokens[0].tolist() == tokens[1].tolist()
        assert tokens[0].tolist() != tokens[2].tolist()

    @pytest.mark.parametrize("seeds", [(0, 42), (0, 0), (42, 42)])
    def test_runner_keys_respect_engine_seed(self, seeds: tuple[int, int]) -> None:
        keys = []
        for seed in seeds:
            runner = make_stub_runner(
                _native_sampling_enabled=True, _native_sampling_step=11
            )
            runner.model_config.seed = seed
            keys.append(runner._next_native_sample_key())
        mx.eval(*keys)
        assert (keys[0].tolist() == keys[1].tolist()) == (seeds[0] == seeds[1])


class TestSeededNativeSampling:
    """Seeded requests draw from a seed-derived per-request MLX key."""

    @staticmethod
    def _sample(
        logits: mx.array,
        params: list[SamplingParams],
        output_lengths: list[int],
        engine_seed: int = 0,
    ) -> list[int]:
        key = mx.random.key(engine_seed)
        tokens = SamplingBatch.native_sample_tokens(
            logits,
            params,
            next_native_rng_key=lambda: key,
            output_lengths=output_lengths,
        )
        mx.eval(tokens)
        return tokens.tolist()

    @pytest.mark.parametrize(
        ("params", "steps_per_call"),
        [
            ([_random_params(seed=1), _random_params(seed=2)], 0),
            ([_random_params(seed=1), _random_params(temperature=0.0)], 0),
            ([_random_params(seed=1), _random_params()], 1),
        ],
        ids=["all-seeded", "seeded-plus-greedy", "seeded-plus-unseeded"],
    )
    def test_engine_counter_advances_only_for_unseeded_random_rows(
        self, params: list[SamplingParams], steps_per_call: int
    ) -> None:
        logits = mx.random.normal((len(params), VOCAB_SIZE), key=mx.random.key(3))
        runner = make_stub_runner(_native_sampling_enabled=True)
        steps = 4
        for n in range(steps):
            tokens = SamplingBatch.native_sample_tokens(
                logits,
                params,
                next_native_rng_key=runner._next_native_sample_key,
                output_lengths=[n] * len(params),
            )
            mx.eval(tokens)
        assert runner._native_sampling_step == steps_per_call * steps

    def test_row_key_is_pure_and_position_dependent(self) -> None:
        a = native_sampling_key(7, 3)
        b = native_sampling_key(7, 3)
        mx.eval(a, b)
        assert a.tolist() == b.tolist()
        others = [
            native_sampling_key(7, 4),
            native_sampling_key(8, 3),
            native_sampling_key(-7, 3),
        ]
        mx.eval(*others)
        assert all(o.tolist() != a.tolist() for o in others)

    def test_same_seed_reproduces_tokens(self) -> None:
        logits = mx.random.normal((1, VOCAB_SIZE), key=mx.random.key(5))
        params = [_random_params(temperature=1.5, top_k=0, top_p=1.0, seed=42)]
        runs = [
            [self._sample(logits, params, [n], engine_seed=e)[0] for n in range(32)]
            for e in (0, 1)
        ]
        assert runs[0] == runs[1]
        assert len(set(runs[0])) > 1

    def test_different_seeds_differ(self) -> None:
        logits = mx.random.normal((1, VOCAB_SIZE), key=mx.random.key(5))

        def stream(seed: int) -> list[int]:
            params = [_random_params(temperature=1.5, top_k=0, top_p=1.0, seed=seed)]
            return [self._sample(logits, params, [n])[0] for n in range(32)]

        assert stream(1) != stream(2)

    def test_seeded_row_independent_of_batch_neighbors(self) -> None:
        logits = mx.random.normal((4, VOCAB_SIZE), key=mx.random.key(9))
        mx.eval(logits)
        seeded = _random_params(temperature=1.2, top_k=50, top_p=0.9, seed=123)
        alone = self._sample(logits[2:3], [seeded], [5])[0]
        neighbors = [
            _random_params(temperature=0.0),
            _random_params(temperature=0.9, min_p=0.05),
            seeded,
            _random_params(temperature=1.0, seed=999),
        ]
        for engine_seed in range(4):
            mixed = self._sample(logits, neighbors, [0, 3, 5, 1], engine_seed)
            assert mixed[2] == alone
            assert mixed[0] == int(mx.argmax(logits[0]).item())

    def test_seeded_draws_respect_candidate_set(self) -> None:
        logits = mx.random.normal((1, VOCAB_SIZE), key=mx.random.key(13))
        mx.eval(logits)
        top = {int(i) for i in mx.argsort(logits[0])[::-1][:4].tolist()}
        params = [_random_params(temperature=2.0, top_k=4, top_p=1.0, seed=3)]
        drawn = {self._sample(logits, params, [n])[0] for n in range(64)}
        assert drawn <= top and len(drawn) > 1

    def test_unseeded_rows_unchanged_by_seeded_neighbor(self) -> None:
        """Unseeded rows keep the shared batched draw, bitwise."""
        logits = mx.random.normal((3, VOCAB_SIZE), key=mx.random.key(17))
        mx.eval(logits)
        plain = [_random_params(temperature=1.0, top_k=0, top_p=1.0)] * 3
        with_seed = [plain[0], _random_params(seed=5), plain[2]]
        key = mx.random.key(77)
        base = SamplingBatch._native_random_tokens(logits, plain, key)
        mixed = SamplingBatch.native_sample_tokens(
            logits,
            with_seed,
            next_native_rng_key=lambda: key,
            output_lengths=[0, 0, 0],
        )
        mx.eval(base, mixed)
        assert [base.tolist()[i] for i in (0, 2)] == [mixed.tolist()[i] for i in (0, 2)]


def _sampling_golden_cases():
    # The two sampled IDs per case come from the pinned vLLM FP32 Triton sampler:
    # https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/sample/gumbel.py#L165-L205
    for vocab_size, sampled_ids in (
        (3, (1, 1)),
        (1025, (524, 991)),
        (6562, (3619, 3169)),
    ):
        logits = ((torch.arange(vocab_size) % 17).float() / 8).repeat(5, 1)
        logits[0].zero_()
        logits[:, 2::5] = -float("inf")
        # An invalid row must still return a real ID, even across reordered tiles.
        logits[3:].fill_(float("nan"))
        logits[4, -1] = -20.0
        seeds, positions, temperatures = (
            [42, -1, (1 << 62) + 31, 42, 42],
            [0, 2, 17, 0, 0],
            [0.0, 0.8, 1.5, 1.0, 1.0],
        )
        expected = [0, *sampled_ids, 0, vocab_size - 1]
        yield logits, seeds, positions, temperatures, expected


def test_mlx_sampler_matches_upstream_with_padding_and_reordering():
    """Padded MLX rows preserve upstream draws and original token-ID ties."""

    for logits, seeds, positions, temperatures, expected in _sampling_golden_cases():
        values = mx.array(logits.numpy())
        order = mx.argsort(values, axis=-1)[:, ::-1]
        values = mx.pad(
            mx.take_along_axis(values, order, axis=-1),
            ((0, 0), (1, 2)),
            constant_values=1000.0,
        )[:, 1:-2]
        mlx_ids = get_ops().gumbel_sample(
            values,
            mx.array(seeds, dtype=mx.int64),
            mx.array(positions, dtype=mx.int64),
            mx.array(temperatures, dtype=mx.float32),
            order,
        )
        assert mlx_ids.tolist() == expected, logits.shape[-1]


def _check_mps_sampler_against_upstream():
    from vllm.v1.worker.gpu.sample import sampler

    from vllm_metal.pytorch_backend.bindings import install, register_kernel_overrides

    register_kernel_overrides()
    install()
    for logits, seeds, positions, temperatures, expected in _sampling_golden_cases():
        mps_logits = torch.nn.functional.pad(logits.to("mps"), (1, 2), value=1000.0)
        mps_ids = sampler.gumbel_sample(
            mps_logits[:, 1:-2],
            torch.arange(len(seeds), dtype=torch.int32, device="mps"),
            torch.tensor(temperatures, device="mps"),
            torch.tensor(seeds, device="mps"),
            torch.tensor(positions, device="mps"),
            True,
            False,
        )
        assert mps_ids.cpu().tolist() == expected, logits.shape[-1]


def test_broadcast_logits_use_per_row_candidate_ids():

    # The same strided scores select different token IDs in the two rows.
    scores = mx.array([[-9.0, 1.0, -9.0, 5.0, -9.0, 2.0]])[:, 1::2]
    tokens = get_ops().gumbel_sample(
        mx.broadcast_to(scores, (2, 3)),
        mx.zeros(2, mx.int64),
        mx.zeros(2, mx.int64),
        mx.zeros(2, mx.float32),
        mx.array([[1, 0, 2], [0, 2, 1]], dtype=mx.uint32),
    )
    assert tokens.tolist() == [0, 2]
