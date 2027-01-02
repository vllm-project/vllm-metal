# SPDX-License-Identifier: Apache-2.0
"""Grammar masks for packed decode and prefill logits."""

import mlx.core as mx
import numpy as np
import pytest
from vllm.v1.core.sched.output import GrammarOutput

import vllm_metal.v1.structured_output as so
from vllm_metal.v1.model_runner import PrefillRequest
from vllm_metal.v1.spec_decode import PagedDecodeSegment
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier


def _segment(req_id: str, start: int, *drafts: int) -> PagedDecodeSegment:
    return PagedDecodeSegment(
        req_id, (1, *drafts), start, len(drafts) + 1, drafts, 0, ((0,),)
    )


@pytest.mark.parametrize("compact", [False, True])
def test_masks_follow_request_ids_and_skip_unused_speculative_rows(compact) -> None:
    segments = [
        _segment("plain", 0),
        _segment("active", 1, 3, 4),
        _segment("padded", 4),
    ]
    prefills = [
        PrefillRequest("p", [2, 3], [[1]], 2, 0, [2, 3]),
        PrefillRequest("q", [4, 5, 6], [[2]], 3, 0, [4, 5, 6]),
    ]
    # The scheduler reserves three masks even for absent or padded requests.
    grammar = GrammarOutput(
        ["padded", "absent", "q", "active", "p"],
        np.array([[1 << i] for i in range(15)], dtype=np.int32),
    )
    ends = [0, 1, 4, 5, 6, 7] if compact else [0, 1, 4, 5, 7, 10]
    logits = mx.arange(ends[-1] * 16, dtype=mx.float32).reshape(1, -1, 16)
    original = np.array(logits).copy()

    result = MetalStructuredOutputApplier(mask_stride=3).apply_paged(
        grammar, segments, prefills, ends, logits
    )

    expected = original.copy()
    rows = [1, 2, 3, 4, 5, 6] if compact else [1, 2, 3, 4, 6, 9]
    allowed = [9, 10, 11, 0, 12, 6]
    expected[0, rows] = -np.inf
    expected[0, rows, allowed] = original[0, rows, allowed]
    np.testing.assert_array_equal(np.array(result), expected)
    np.testing.assert_array_equal(np.array(logits), original)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_signed_bit_and_partial_word_survive_mask_reuse(dtype) -> None:
    # Bit 31 is the sign bit. Token 32 is the only valid bit of the last word.
    masks = np.array([[-(1 << 31), 1]], dtype=np.int32)
    logits = mx.arange(66, dtype=dtype).reshape(1, 2, 33)
    result = MetalStructuredOutputApplier(mask_stride=1).apply_paged(
        GrammarOutput(["r"], masks),
        [_segment("r", 0), _segment("plain", 1)],
        [],
        [0, 1, 2],
        logits,
    )
    masks.fill(0)
    expected = np.arange(66, dtype=np.float32).reshape(1, 2, 33)
    expected[0, 0, :31] = -np.inf
    assert result.dtype == dtype
    np.testing.assert_array_equal(np.array(result.astype(mx.float32)), expected)


@pytest.mark.parametrize("stride,mask_count", [(1, 1), (3, 2)])
def test_incomplete_masks_cannot_spill_into_the_next_request(
    stride, mask_count
) -> None:
    grammar = GrammarOutput(["r"], np.ones((mask_count, 1), dtype=np.int32))
    with pytest.raises(ValueError, match="Grammar bitmask"):
        MetalStructuredOutputApplier(mask_stride=stride).apply_paged(
            grammar, [_segment("r", 0, 1)], [], [0, 2], mx.zeros((1, 2, 16))
        )


def test_no_matching_requests_preserves_logits() -> None:
    grammar = GrammarOutput(["absent"], np.zeros((1, 1), dtype=np.int32))
    logits = mx.zeros((1, 1, 16))
    result = MetalStructuredOutputApplier(mask_stride=1).apply_paged(
        grammar, [_segment("plain", 0)], [], [0, 1], logits
    )
    assert result is logits


def test_paged_logits_require_a_batch_axis() -> None:
    grammar = GrammarOutput(["r"], np.ones((1, 1), dtype=np.int32))
    with pytest.raises(AssertionError):
        MetalStructuredOutputApplier(mask_stride=1).apply_paged(
            grammar, [_segment("r", 0)], [], [0, 1], mx.zeros((1, 16))
        )


def test_missing_xgrammar_fails_before_sampling(monkeypatch) -> None:
    monkeypatch.setattr(so, "apply_token_bitmask_mlx", None)
    grammar = GrammarOutput(["r"], np.ones((1, 1), dtype=np.int32))
    with pytest.raises(RuntimeError, match="xgrammar is required"):
        MetalStructuredOutputApplier(mask_stride=1).apply_paged(
            grammar, [_segment("r", 0)], [], [0, 1], mx.zeros((1, 1, 16))
        )
