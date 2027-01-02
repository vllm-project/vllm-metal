# SPDX-License-Identifier: Apache-2.0
"""Map scheduler grammar masks to the packed logits used for sampling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import mlx.core as mx
from vllm.v1.core.sched.output import GrammarOutput

from vllm_metal.v1.spec_decode import PagedDecodeSegment

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import PrefillRequest

try:
    from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx
except ImportError:
    apply_token_bitmask_mlx = None  # type: ignore[assignment]


class MetalStructuredOutputApplier:
    def __init__(self, *, mask_stride: int) -> None:
        self._mask_stride = mask_stride

    def apply_paged(
        self,
        grammar_output: GrammarOutput,
        decode_segments: Sequence[PagedDecodeSegment],
        prefill_reqs: Sequence[PrefillRequest],
        logits_cu_seqlens: Sequence[int],
        logits: mx.array,
    ) -> mx.array:
        if apply_token_bitmask_mlx is None:
            raise RuntimeError(
                "xgrammar is required for structured output. "
                "Install the vLLM-pinned version with MLX kernel support."
            )

        assert logits.ndim == 3 and logits.shape[0] == 1, (
            f"apply_paged expects shape (1, T, V), got {logits.shape}"
        )

        # Verification reads every draft row and the bonus. Prefill reads only
        # the last row, even when the model projected the whole prompt.
        targets = {
            seg.req_id: range(seg.start_row, seg.start_row + seg.num_query_tokens)
            for seg in decode_segments
        }
        for i, req in enumerate(prefill_reqs, start=len(decode_segments)):
            end = logits_cu_seqlens[i + 1]
            targets[req.req_id] = range(end - 1, end)

        # Each request owns a full block, including padded or absent requests.
        req_ids = grammar_output.structured_output_request_ids
        logit_rows: list[int] = []
        bitmask_rows: list[int] = []
        for i, req_id in enumerate(req_ids):
            rows = targets.get(req_id)
            if rows is None:
                continue
            if len(rows) > self._mask_stride:
                raise ValueError(
                    f"Grammar bitmask span is too small for request {req_id!r}: "
                    f"{self._mask_stride} bitmask rows for {len(rows)} logits rows."
                )
            start = i * self._mask_stride
            logit_rows.extend(rows)
            bitmask_rows.extend(range(start, start + len(rows)))

        if not logit_rows:
            return logits

        grammar_bitmask = grammar_output.grammar_bitmask
        expected = len(req_ids) * self._mask_stride
        if grammar_bitmask.shape[0] != expected:
            raise ValueError(
                "Grammar bitmask row count must match the scheduled spans: "
                f"expected {expected}, got {grammar_bitmask.shape[0]}."
            )

        # Advanced indexing snapshots the scheduler buffer before lazy evaluation.
        result = logits[0]
        result[logit_rows] = apply_token_bitmask_mlx(
            mx.array(grammar_bitmask[bitmask_rows]),
            result[logit_rows],
            logits.shape[-1],
        )
        return result[None]
