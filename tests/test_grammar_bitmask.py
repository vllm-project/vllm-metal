# SPDX-License-Identifier: Apache-2.0
"""Tests for MetalStructuredOutputApplier.apply_paged and grammar integration in
execute_model / sample_tokens."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

import vllm_metal.v1.model_runner as mr
import vllm_metal.v1.structured_output as so
from tests.stub_runner import make_stub_runner
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.sampling_batch import create_request_generator
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier

# Shared instance used by unit tests that call apply_paged directly.
_applier = MetalStructuredOutputApplier(mask_stride=1)
# Two speculative tokens: each structured request owns three bitmask rows.
_spec_applier = MetalStructuredOutputApplier(mask_stride=3)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VOCAB_SIZE = 64
NUM_BITMASK_WORDS = math.ceil(VOCAB_SIZE / 32)  # 2 int32 words for vocab=64


def _make_full_bitmask(num_rows: int = 1, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """All tokens allowed (all bits = 1, i.e. fill_value=-1 == 0xFFFFFFFF)."""
    words = math.ceil(vocab_size / 32)
    return np.full((num_rows, words), fill_value=-1, dtype=np.int32)


def _make_single_token_bitmask(
    token_id: int, vocab_size: int = VOCAB_SIZE
) -> np.ndarray:
    """Bitmask that allows only `token_id`, forbids everything else."""
    words = math.ceil(vocab_size / 32)
    bitmask = np.zeros((1, words), dtype=np.int32)
    word_idx = token_id // 32
    bit_idx = token_id % 32
    bitmask[0, word_idx] = 1 << bit_idx
    return bitmask


def _strided_bitmask(*blocks: list[int], stride: int = 3) -> np.ndarray:
    """vLLM's layout: one block per request, unused rows left forbid-all."""
    rows = []
    for allowed_tokens in blocks:
        rows += [_make_single_token_bitmask(token) for token in allowed_tokens]
        rows += [np.zeros((1, NUM_BITMASK_WORDS), dtype=np.int32)] * (
            stride - len(allowed_tokens)
        )
    return np.vstack(rows)


def _make_scheduler_output(
    req_ids: list[str],
    *,
    num_scheduled_tokens: dict[str, int] | None = None,
    scheduled_spec_decode_tokens: dict[str, list[int]] | None = None,
    has_structured_output_requests: bool = False,
) -> SchedulerOutput:
    num_scheduled = num_scheduled_tokens or dict.fromkeys(req_ids, 1)
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens or {},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(),
        has_structured_output_requests=has_structured_output_requests,
    )


def _make_grammar_output(
    req_ids: list[str],
    bitmask: np.ndarray,
) -> SimpleNamespace:
    """Minimal GrammarOutput stub."""
    return SimpleNamespace(
        structured_output_request_ids=req_ids,
        grammar_bitmask=bitmask,
    )


def _uniform_logits_2d(batch: int, vocab: int = VOCAB_SIZE) -> mx.array:
    return mx.zeros((batch, vocab))


def _uniform_logits_3d(total_tokens: int, vocab: int = VOCAB_SIZE) -> mx.array:
    """Paged-path logits: shape (1, total_tokens, vocab)."""
    return mx.zeros((1, total_tokens, vocab))


def _to_numpy(arr: mx.array) -> np.ndarray:
    """Materialise an MLX array to numpy (triggers lazy evaluation)."""
    return np.array(arr)


def _make_decode_req(req_id: str) -> tuple[str, SimpleNamespace]:
    """Minimal (req_id, RequestState) pair for a decode request."""
    state = SimpleNamespace(
        token_ids=[1, 2, 3],
        block_ids=[],
        prompt_len=2,
        cache=[],
        sampling_params=None,
        generator=None,
        generated_tokens=1,
    )
    return (req_id, state)


def _make_prefill_req(req_id: str, num_tokens: int) -> SimpleNamespace:
    """Minimal PrefillRequest for a prefill request."""
    return SimpleNamespace(
        req_id=req_id,
        token_ids=list(range(num_tokens)),
        block_ids=[],
        start_pos=0,
        prompt_len=num_tokens,
        full_prompt_token_ids=None,
        generator=None,
        sampling_params=None,
    )


def _build_cu_seqlens(num_decode: int, prefill_lens: list[int]) -> list[int]:
    """Build cumulative sequence lengths matching _start_paged_forward logic."""
    cu = [0]
    for _ in range(num_decode):
        cu.append(cu[-1] + 1)
    for length in prefill_lens:
        cu.append(cu[-1] + length)
    return cu


def _build_cu_seqlens_from_segment_lengths(
    decode_lengths: list[int], prefill_lens: list[int]
) -> list[int]:
    """Build cu_seqlens for decode row spans plus prefill chunks."""
    cu = [0]
    for length in decode_lengths:
        cu.append(cu[-1] + length)
    for length in prefill_lens:
        cu.append(cu[-1] + length)
    return cu


# ---------------------------------------------------------------------------
# MetalStructuredOutputApplier.apply_paged — 3D paged-path helper
# ---------------------------------------------------------------------------


class TestApplyGrammarBitmaskPaged:
    def test_decode_only_forbidden_tokens_neg_inf(self) -> None:
        """Decode request: forbidden tokens become -inf in the correct row."""
        allowed_token = 5
        # 2 decode requests → logits shape (1, 2, vocab)
        logits = _uniform_logits_3d(2)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        grammar = _make_grammar_output(
            ["r0"], _make_single_token_bitmask(allowed_token)
        )

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)
        )

        # Row 0 (r0): only allowed_token survives
        assert np.isfinite(result[0, 0, allowed_token])
        assert result[0, 0, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")
        # Row 1 (r1): unconstrained — all finite
        assert np.all(np.isfinite(result[0, 1]))

    def test_decode_row_mapping_correct(self) -> None:
        """Grammar is applied to the correct decode row (not always row 0)."""
        allowed_in_r1 = 11
        logits = _uniform_logits_3d(2)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        grammar = _make_grammar_output(
            ["r1"], _make_single_token_bitmask(allowed_in_r1)
        )

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)
        )

        # Row 0 (r0): unconstrained
        assert np.all(np.isfinite(result[0, 0]))
        # Row 1 (r1): constrained
        assert np.isfinite(result[0, 1, allowed_in_r1])
        assert result[0, 1, (allowed_in_r1 + 1) % VOCAB_SIZE] == float("-inf")

    def test_prefill_last_token_row_constrained(self) -> None:
        """Grammar bitmask is applied to the last token row of a prefill request."""
        allowed_token = 9
        prefill_len = 4  # tokens at rows 0,1,2,3 in logits[0]
        # Only prefill, no decode. total_tokens = 4.
        logits = _uniform_logits_3d(prefill_len)
        prefill_reqs = [_make_prefill_req("p0", prefill_len)]
        cu = _build_cu_seqlens(num_decode=0, prefill_lens=[prefill_len])
        sched = _make_scheduler_output(["p0"])
        grammar = _make_grammar_output(
            ["p0"], _make_single_token_bitmask(allowed_token)
        )

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, [], prefill_reqs, cu, 0, logits)
        )

        # Only the LAST row (row 3) should be constrained
        last_row = prefill_len - 1
        assert np.isfinite(result[0, last_row, allowed_token])
        assert result[0, last_row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")
        # Earlier rows untouched
        for row in range(last_row):
            assert np.all(np.isfinite(result[0, row]))

    def test_mixed_decode_and_prefill(self) -> None:
        """Grammar constraints work correctly across decode + prefill in one batch."""
        allowed_decode = 7
        allowed_prefill = 15
        # 1 decode (row 0) + 1 prefill of 3 tokens (rows 1,2,3)
        logits = _uniform_logits_3d(4)
        decode_reqs = [_make_decode_req("d0")]
        prefill_reqs = [_make_prefill_req("p0", 3)]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[3])
        sched = _make_scheduler_output(["d0", "p0"])
        bitmask = np.vstack(
            [
                _make_single_token_bitmask(allowed_decode),
                _make_single_token_bitmask(30),
                _make_single_token_bitmask(allowed_prefill),
            ]
        )
        grammar = _make_grammar_output(["d0", "absent", "p0"], bitmask)

        result = _to_numpy(
            _applier.apply_paged(
                sched, grammar, decode_reqs, prefill_reqs, cu, 1, logits
            )
        )
        # Decode row 0 (d0)
        assert np.isfinite(result[0, 0, allowed_decode])
        assert result[0, 0, (allowed_decode + 1) % VOCAB_SIZE] == float("-inf")
        # Prefill last token row 3 (p0)
        assert np.isfinite(result[0, 3, allowed_prefill])
        assert result[0, 3, (allowed_prefill + 1) % VOCAB_SIZE] == float("-inf")
        # Prefill intermediate rows 1,2 untouched
        for row in [1, 2]:
            assert np.all(np.isfinite(result[0, row]))

    def test_compact_mixed_layout_keeps_decode_rows_and_moves_prefill_rows(
        self,
    ) -> None:
        """Compact layout: decode rows stay in place, prefill rows move down.

        Packed rows are [d0][p0 x3] = 4 rows; the projected tensor is
        [d0][p0 last] = 2 rows. The decode row keeps index 0 (that is why the
        decode prefix is never gathered), and p0's row moves from 3 to 1.
        """
        allowed_decode = 7
        allowed_prefill = 15
        logits = _uniform_logits_3d(2)
        decode_reqs = [_make_decode_req("d0")]
        prefill_reqs = [_make_prefill_req("p0", 3)]
        compact_cu = [0, 1, 2]
        sched = _make_scheduler_output(["d0", "p0"])
        bitmask = np.vstack(
            [
                _make_single_token_bitmask(allowed_decode),
                _make_single_token_bitmask(allowed_prefill),
            ]
        )
        grammar = _make_grammar_output(["d0", "p0"], bitmask)

        result = _to_numpy(
            _applier.apply_paged(
                sched, grammar, decode_reqs, prefill_reqs, compact_cu, 1, logits
            )
        )

        assert np.isfinite(result[0, 0, allowed_decode])
        assert result[0, 0, (allowed_decode + 1) % VOCAB_SIZE] == float("-inf")
        assert np.isfinite(result[0, 1, allowed_prefill])
        assert result[0, 1, (allowed_prefill + 1) % VOCAB_SIZE] == float("-inf")

    def test_row_span_metadata_masks_verification_rows_and_prefill_tail(self) -> None:
        """Row-span metadata must mask structured rows while leaving plain spec rows alone."""
        allowed_decode_rows = (7, 8, 9)
        allowed_prefill = 15
        decode_reqs = [_make_decode_req("a"), _make_decode_req("b")]
        prefill_reqs = [_make_prefill_req("pf0", 2)]
        scheduled_spec_decode_tokens = {"a": [101, 102], "b": [201]}
        segments = SpeculativeDecodeController().build_decode_segments(
            decode_reqs,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            paged_request_seq_lens={"a": 1, "b": 2},
        )
        logits = _uniform_logits_3d(7)
        cu = _build_cu_seqlens_from_segment_lengths(
            [segment.num_query_tokens for segment in segments],
            prefill_lens=[2],
        )
        sched = _make_scheduler_output(
            ["a", "b"],
            num_scheduled_tokens={"a": 3, "b": 2},
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        )
        grammar = _make_grammar_output(
            ["pf0", "a"],
            _strided_bitmask([allowed_prefill], list(allowed_decode_rows)),
        )

        result = _to_numpy(
            _spec_applier.apply_paged(
                sched,
                grammar,
                decode_reqs,
                prefill_reqs,
                cu,
                len(segments),
                logits,
                decode_segments=segments,
            )
        )

        # Verification rows for a live at rows 0 and 1; row 2 is its bonus row.
        for row, allowed_token in enumerate(allowed_decode_rows):
            assert np.isfinite(result[0, row, allowed_token])
            assert result[0, row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")

        # Plain speculative decode rows for b stay untouched.
        np.testing.assert_array_equal(result[0, 3:5], _to_numpy(logits)[0, 3:5])

        # Prefill tail row is indexed after all decode rows (0..4), not after num_decode.
        assert np.isfinite(result[0, 6, allowed_prefill])
        assert result[0, 6, (allowed_prefill + 1) % VOCAB_SIZE] == float("-inf")

    def test_row_span_metadata_keeps_request_bitmasks_isolated_by_req_id(self) -> None:
        """Structured-output rows must stay attached to their request IDs."""
        allowed_a_rows = (3, 4, 5)
        allowed_b_rows = (19, 20)
        decode_reqs = [_make_decode_req("a"), _make_decode_req("b")]
        scheduled_spec_decode_tokens = {"a": [101, 102], "b": [201]}
        segments = SpeculativeDecodeController().build_decode_segments(
            decode_reqs,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            paged_request_seq_lens={"a": 1, "b": 2},
        )
        logits = _uniform_logits_3d(5)
        cu = _build_cu_seqlens_from_segment_lengths(
            [segment.num_query_tokens for segment in segments],
            prefill_lens=[],
        )
        sched = _make_scheduler_output(
            ["a", "b"],
            num_scheduled_tokens={"a": 3, "b": 2},
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        )
        grammar = _make_grammar_output(
            ["b", "a"],
            _strided_bitmask(list(allowed_b_rows), list(allowed_a_rows)),
        )

        result = _to_numpy(
            _spec_applier.apply_paged(
                sched,
                grammar,
                decode_reqs,
                [],
                cu,
                len(segments),
                logits,
                decode_segments=segments,
            )
        )

        # a occupies rows 0,1 (verification rows) and row 2 is its bonus row.
        for row, allowed_token in enumerate(allowed_a_rows):
            assert np.isfinite(result[0, row, allowed_token])
            assert result[0, row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")

        # b's rows remain tied to b, even though grammar_output order differs.
        for row, allowed_token in zip([3, 4], allowed_b_rows, strict=True):
            assert np.isfinite(result[0, row, allowed_token])
            assert result[0, row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")

    def test_row_span_metadata_requires_per_position_bitmask_rows(self) -> None:
        """A multi-row speculative target must not reuse one request-level bitmask."""
        decode_reqs = [_make_decode_req("a")]
        scheduled_spec_decode_tokens = {"a": [101, 102]}
        segments = SpeculativeDecodeController().build_decode_segments(
            decode_reqs,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            paged_request_seq_lens={"a": 1},
        )
        logits = _uniform_logits_3d(3)
        cu = _build_cu_seqlens_from_segment_lengths(
            [segment.num_query_tokens for segment in segments],
            prefill_lens=[],
        )
        sched = _make_scheduler_output(
            ["a"],
            num_scheduled_tokens={"a": 3},
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        )
        grammar = _make_grammar_output(["a"], _make_single_token_bitmask(7))

        with pytest.raises(ValueError, match="must match the scheduled spans"):
            _spec_applier.apply_paged(
                sched,
                grammar,
                decode_reqs,
                [],
                cu,
                len(segments),
                logits,
                decode_segments=segments,
            )

    def test_row_span_metadata_skips_request_absent_from_batch(self) -> None:
        """A structured request not in the batch advances past its bitmask span."""
        allowed_a_rows = (7, 8, 9)
        decode_reqs = [_make_decode_req("a")]
        scheduled_spec_decode_tokens = {"a": [101, 102]}
        segments = SpeculativeDecodeController().build_decode_segments(
            decode_reqs,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            paged_request_seq_lens={"a": 1},
        )
        logits = _uniform_logits_3d(3)
        cu = _build_cu_seqlens_from_segment_lengths(
            [segment.num_query_tokens for segment in segments],
            prefill_lens=[],
        )
        sched = _make_scheduler_output(
            ["a"],
            num_scheduled_tokens={"a": 3},
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        )
        # "absent" owns a full block but is not in the batch.
        grammar = _make_grammar_output(
            ["a", "absent"], _strided_bitmask(list(allowed_a_rows), [10])
        )

        result = _to_numpy(
            _spec_applier.apply_paged(
                sched,
                grammar,
                decode_reqs,
                [],
                cu,
                len(segments),
                logits,
                decode_segments=segments,
            )
        )

        for row, allowed_token in enumerate(allowed_a_rows):
            assert np.isfinite(result[0, row, allowed_token])
            assert result[0, row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")

    def test_no_constrained_requests_returns_unchanged_logits(self) -> None:
        """If no scheduled request has grammar constraints, logits are returned as-is."""
        data = np.random.randn(1, 2, VOCAB_SIZE).astype(np.float32)
        logits = mx.array(data)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        # Grammar output references a request not in this batch
        grammar = _make_grammar_output(["absent"], _make_single_token_bitmask(0))

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)
        )

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_empty_structured_output_request_ids_returns_unchanged(self) -> None:
        """GrammarOutput with empty request list must not touch logits."""
        data = np.random.randn(1, 1, VOCAB_SIZE).astype(np.float32)
        logits = mx.array(data)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(["r0"])
        # empty structured_output_request_ids — grammar engine sent a no-op
        grammar = _make_grammar_output(
            [], np.zeros((0, NUM_BITMASK_WORDS), dtype=np.int32)
        )

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits)
        )

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_dtype_preserved(self) -> None:
        """Output dtype must match the input dtype."""
        logits = mx.zeros((1, 1, VOCAB_SIZE), dtype=mx.float16)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(["r0"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(0))

        result = _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits)

        assert result.dtype == mx.float16

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
    def test_signed_bit_and_partial_word_survive_mask_reuse(self, dtype) -> None:
        # Bit 31 is the sign bit. Token 32 is the only valid bit of the last word.
        masks = np.array([[-(1 << 31), 1]], dtype=np.int32)
        logits = mx.arange(33, dtype=dtype).reshape(1, 1, 33)
        result = _applier.apply_paged(
            _make_scheduler_output(["r0"]),
            _make_grammar_output(["r0"], masks),
            [_make_decode_req("r0")],
            [],
            [0, 1],
            1,
            logits,
        )
        masks.fill(0)  # Reuse the scheduler buffer before evaluating lazy logits.
        expected = np.full((1, 1, 33), -np.inf, dtype=np.float32)
        expected[0, 0, 31:] = [31, 32]
        assert result.dtype == dtype
        np.testing.assert_array_equal(_to_numpy(result.astype(mx.float32)), expected)

    def test_raises_if_xgrammar_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        logits = _uniform_logits_3d(1)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(["r0"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(0))

        monkeypatch.setattr(so, "apply_token_bitmask_mlx", None)

        with pytest.raises(RuntimeError, match="xgrammar is required"):
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits)

    def test_rejects_2d_logits(self) -> None:
        """The paged helper must reject 2D logits with a clear assertion."""
        logits_2d = _uniform_logits_2d(2)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(["r0"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(0))

        with pytest.raises(AssertionError):
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits_2d)

    def test_batch_order_independent_of_grammar_output_order(self) -> None:
        """Bitmask must reach the correct row even when grammar_output order differs."""
        allowed_r0 = 3
        allowed_r1 = 19
        # bitmask is ordered [r1, r0] but batch is [r0, r1]
        bitmask = np.vstack(
            [
                _make_single_token_bitmask(allowed_r1),
                _make_single_token_bitmask(allowed_r0),
            ]
        )
        logits = _uniform_logits_3d(2)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        grammar = _make_grammar_output(["r1", "r0"], bitmask)

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)
        )

        assert np.isfinite(result[0, 0, allowed_r0])
        assert result[0, 0, (allowed_r0 + 1) % VOCAB_SIZE] == float("-inf")
        assert np.isfinite(result[0, 1, allowed_r1])
        assert result[0, 1, (allowed_r1 + 1) % VOCAB_SIZE] == float("-inf")

    def test_dtype_preserved_for_bfloat16(self) -> None:
        logits = mx.zeros((1, 1, VOCAB_SIZE), dtype=mx.bfloat16)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(["r0"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(0))

        result = _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits)

        assert result.dtype == mx.bfloat16

    def test_input_array_not_mutated(self) -> None:
        """Caller-held input mx.array must be unchanged after the call."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((1, 2, VOCAB_SIZE)).astype(np.float32)
        logits = mx.array(data)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(5))

        _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)

        np.testing.assert_array_equal(_to_numpy(logits), data)

    def test_non_constrained_rows_unchanged_at_float16(self) -> None:
        """Non-constrained rows must round-trip bit-identically at fp16."""
        rng = np.random.default_rng(7)
        data = rng.standard_normal((1, 2, VOCAB_SIZE)).astype(np.float16)
        logits = mx.array(data)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        # Only r0 is constrained; r1 (row 1) must come back unchanged.
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(5))

        result = _to_numpy(
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)
        )

        np.testing.assert_array_equal(result[0, 1], data[0, 1])

    def test_non_constrained_rows_unchanged_at_bfloat16(self) -> None:
        """Non-constrained rows must round-trip bit-identically at bfloat16."""
        rng = np.random.default_rng(13)
        data_fp32 = rng.standard_normal((1, 2, VOCAB_SIZE)).astype(np.float32)
        logits = mx.array(data_fp32).astype(mx.bfloat16)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(["r0", "r1"])
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(5))

        result = _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)

        # Row 1 (r1) is unconstrained — values must match the input row exactly.
        np.testing.assert_array_equal(
            np.array(result[0, 1].astype(mx.float32)),
            np.array(logits[0, 1].astype(mx.float32)),
        )

    def test_multiple_prefill_requests_correct_last_row(self) -> None:
        """cu_seqlens index must identify the last row for each prefill correctly."""
        # 1 decode (row 0) + prefill-0 of 3 tokens (rows 1,2,3)
        #                   + prefill-1 of 5 tokens (rows 4,5,6,7,8)
        allowed_p0 = 7
        allowed_p1 = 13
        total_tokens = 1 + 3 + 5
        logits = _uniform_logits_3d(total_tokens)
        decode_reqs = [_make_decode_req("d0")]
        prefill_reqs = [_make_prefill_req("p0", 3), _make_prefill_req("p1", 5)]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[3, 5])
        sched = _make_scheduler_output(["d0", "p0", "p1"])
        bitmask = np.vstack(
            [
                _make_single_token_bitmask(allowed_p0),
                _make_single_token_bitmask(allowed_p1),
            ]
        )
        grammar = _make_grammar_output(["p0", "p1"], bitmask)

        result = _to_numpy(
            _applier.apply_paged(
                sched, grammar, decode_reqs, prefill_reqs, cu, 1, logits
            )
        )

        # d0 row 0: unconstrained
        assert np.all(np.isfinite(result[0, 0]))
        # p0 last row = 1 + 3 - 1 = 3
        assert np.isfinite(result[0, 3, allowed_p0])
        assert result[0, 3, (allowed_p0 + 1) % VOCAB_SIZE] == float("-inf")
        # p1 last row = 1 + 3 + 5 - 1 = 8
        assert np.isfinite(result[0, 8, allowed_p1])
        assert result[0, 8, (allowed_p1 + 1) % VOCAB_SIZE] == float("-inf")
        # intermediate rows untouched
        for row in [1, 2, 4, 5, 6, 7]:
            assert np.all(np.isfinite(result[0, row]))

    def test_spec_decode_raises_when_constrained_req_has_spec_tokens(self) -> None:
        """Paged helper must raise when a structured-output request has spec-decode."""
        logits = _uniform_logits_3d(2)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(
            ["r0"],
            num_scheduled_tokens={"r0": 2},
            scheduled_spec_decode_tokens={"r0": [9]},
        )
        grammar = _make_grammar_output(["r0"], _make_single_token_bitmask(0))

        with pytest.raises(NotImplementedError, match="speculative decoding"):
            _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 1, logits)

    def test_spec_decode_plain_req_does_not_block_structured_req(self) -> None:
        """Plain req with spec tokens must not block a structured-output req.

        r1 (plain) has spec tokens; r0 (structured) does not.
        The guard must allow this batch — only raise when the structured-output
        request itself overlaps with spec-decode.
        """
        allowed_token = 5
        logits = _uniform_logits_3d(3)
        decode_reqs = [_make_decode_req("r0"), _make_decode_req("r1")]
        cu = _build_cu_seqlens(num_decode=2, prefill_lens=[])
        sched = _make_scheduler_output(
            ["r0", "r1"],
            num_scheduled_tokens={"r0": 1, "r1": 2},
            scheduled_spec_decode_tokens={"r1": [99]},
        )
        grammar = _make_grammar_output(
            ["r0"], _make_single_token_bitmask(allowed_token)
        )

        # Must not raise — r0 (structured) has no spec tokens.
        result = _applier.apply_paged(sched, grammar, decode_reqs, [], cu, 2, logits)

        result_np = _to_numpy(result)
        # r0 (row 0) is constrained to allowed_token
        assert np.isfinite(result_np[0, 0, allowed_token])
        assert result_np[0, 0, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")
        # r1 (row 1) is unconstrained — all logits finite
        assert np.all(np.isfinite(result_np[0, 1]))
        # row 2 is r1's spec-token slot; it is outside grammar_output.structured_output_request_ids
        # so it receives no masking — intentionally not asserted here.


# ---------------------------------------------------------------------------
# sample_tokens — paged path applies grammar bitmask before sampling
# ---------------------------------------------------------------------------


class TestSampleTokensGrammarPagedPath:
    """Integration tests for the paged decode path: execute_model → sample_tokens."""

    @pytest.mark.parametrize(
        ("temperature", "seed", "enabled", "steps"),
        [
            (0.0, None, True, 0),
            (1.0, None, True, 1),
            (1.0, 42, True, 0),
            (1.0, None, False, 0),
        ],
    )
    def test_grammar_constraint_applied_on_paged_decode(
        self, temperature: float, seed: int | None, enabled: bool, steps: int
    ) -> None:
        """Grammar bitmask must constrain sampling on the paged path.

        Injects _execute_model_state directly (no live model available in unit
        tests) to isolate the sample_tokens bitmask-then-sample ordering.
        Covers the state that execute_model leaves behind after a paged forward.
        """
        vocab = 64
        allowed_token = 5

        runner = make_stub_runner(
            model_args={"vocab_size": vocab},
            _paged_request_seq_lens={},
            _native_sampling_enabled=enabled,
        )
        runner._sampler = Sampler()

        params = SamplingParams(
            temperature=temperature,
            seed=seed,
            structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
        )
        req_state = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=params,
            generator=create_request_generator(params),
            generated_tokens=0,
        )
        decode_reqs = [("r0", req_state)]

        # Uniform logits: without bitmask, greedy argmax = token 0.
        logits = mx.zeros((1, 1, vocab))

        scheduler_output = _make_scheduler_output(
            ["r0"], has_structured_output_requests=True
        )
        grammar_output = _make_grammar_output(
            ["r0"], _make_single_token_bitmask(allowed_token)
        )

        # Simulate the paged forward state that execute_model leaves behind.
        batch = mr._ExecutionBatch()
        batch.paged_decode_reqs = decode_reqs

        runner._execute_model_state = mr._PagedForwardState(
            batch=batch,
            prefill_reqs=[],
            decode_reqs=decode_reqs,
            scheduler_output=scheduler_output,
            logits=logits,
            target_hidden_states=None,
            cu_seqlens=[0, 1],
            logits_cu_seqlens=[0, 1],
            decode_segments=(
                mr.PagedDecodeSegment(
                    req_id="r0",
                    input_token_ids=(1,),
                    start_row=0,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=0,
                    block_ids=((0,),),
                ),
            ),
            num_decode_tokens=1,
            mm_prefill_deltas={},
        )

        output = runner.sample_tokens(grammar_output=grammar_output)

        assert output is not None
        assert output.sampled_token_ids[0][0] == allowed_token
        assert runner._native_sampling_step == steps

    def test_scheduler_padded_structured_req_pairs_its_single_row(self) -> None:
        """A padded structured-output req keeps its bitmask span but one logits row.

        vLLM 0.25 pads a newly admitted decode request with placeholder drafts
        (``[-1] * num_spec_tokens``), and lays out the grammar bitmask by that
        padded width. Metal drops the placeholders and emits a single logits row,
        so only that row is paired, against the first bitmask row of the span.
        """
        allowed_token = 5
        logits = _uniform_logits_3d(1)
        decode_reqs = [_make_decode_req("r0")]
        cu = _build_cu_seqlens(num_decode=1, prefill_lens=[])
        sched = _make_scheduler_output(
            ["r0"],
            num_scheduled_tokens={"r0": 3},
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )
        # vLLM gives each structured request a block of mask_stride = 3 rows.
        grammar = _make_grammar_output(
            ["r0"],
            np.vstack(
                [
                    _make_single_token_bitmask(allowed_token),
                    _make_single_token_bitmask(11),
                    _make_single_token_bitmask(12),
                ]
            ),
        )

        result = _spec_applier.apply_paged(
            sched, grammar, decode_reqs, [], cu, 1, logits
        )

        result_np = _to_numpy(result)
        assert np.isfinite(result_np[0, 0, allowed_token])
        assert result_np[0, 0, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")

    def test_mixed_active_and_padded_structured_reqs(self) -> None:
        """An active-spec and a padded structured req share a batch correctly.

        The active request expands to draft rows plus a bonus row; the padded
        request keeps a full bitmask span but a single logits row. Each request's
        span must stay aligned to its own bitmask rows.
        """
        allowed_a_rows = (3, 4, 5)
        allowed_b_token = 20
        decode_reqs = [_make_decode_req("a"), _make_decode_req("b")]
        scheduled_spec_decode_tokens = {"a": [101, 102], "b": [-1, -1]}
        sched = _make_scheduler_output(
            ["a", "b"],
            num_scheduled_tokens={"a": 3, "b": 3},
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        )
        segments = SpeculativeDecodeController().build_decode_segments(
            decode_reqs,
            SpeculativeDecodeController.active_spec_decode_tokens(sched),
            paged_request_seq_lens={"a": 1, "b": 1},
        )
        logits = _uniform_logits_3d(4)
        cu = _build_cu_seqlens_from_segment_lengths(
            [segment.num_query_tokens for segment in segments],
            prefill_lens=[],
        )
        # a: 3 rows (raw span 3). b: padded, 3-row span but one real logits row.
        grammar = _make_grammar_output(
            ["a", "b"],
            np.vstack(
                [
                    *(_make_single_token_bitmask(token) for token in allowed_a_rows),
                    _make_single_token_bitmask(allowed_b_token),
                    _make_single_token_bitmask(21),
                    _make_single_token_bitmask(22),
                ]
            ),
        )

        result = _to_numpy(
            _spec_applier.apply_paged(
                sched,
                grammar,
                decode_reqs,
                [],
                cu,
                len(segments),
                logits,
                decode_segments=segments,
            )
        )

        # a's three rows pair with the first three bitmask rows.
        for row, allowed_token in enumerate(allowed_a_rows):
            assert np.isfinite(result[0, row, allowed_token])
            assert result[0, row, (allowed_token + 1) % VOCAB_SIZE] == float("-inf")
        # b's single real row (row 3) pairs with the first row of b's span.
        assert np.isfinite(result[0, 3, allowed_b_token])
        assert result[0, 3, (allowed_b_token + 1) % VOCAB_SIZE] == float("-inf")
