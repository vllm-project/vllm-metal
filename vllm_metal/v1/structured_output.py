# SPDX-License-Identifier: Apache-2.0
"""Structured output (grammar / JSON-schema bitmask) support for the Metal paged path.

Owns xgrammar bridging, bitmask application, and request-to-logit-row remapping.
``model_runner.py`` stays orchestration-only and delegates here via
``MetalStructuredOutputApplier``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any

import mlx.core as mx
import numpy as np
import torch

try:
    import xgrammar as xgr
except ImportError:
    xgr = None  # type: ignore[assignment]

from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

from vllm_metal.tensor_bridge import torch_to_mlx
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController


@cache
def _grammar_bitmask_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="vllm_apply_grammar_bitmask",
        input_names=["scores", "words"],
        output_names=["masked"],
        source="""
            const uint token = thread_position_in_grid.x;
            const size_t row = thread_position_in_grid.y;
            const size_t i = row * scores_shape[1] + token;
            const uint word = uint(words[row * words_shape[1] + (token >> 5)]);
            masked[i] = (word & (1u << (token & 31u))) ? scores[i] : T(-INFINITY);
        """,
    )


class MetalStructuredOutputApplier:
    """Applies grammar/structured-output bitmask constraints to paged-path logits.

    Instantiate once on MetalModelRunner and call apply_paged() from
    _sample_paged_batch(). The class boundary keeps future extensions
    (e.g. xgrammar allocator caching) out of model_runner.py.
    """

    def __init__(self, *, mask_stride: int) -> None:
        # Bitmask rows each structured request owns, as vLLM lays them out.
        self._mask_stride = mask_stride

    def apply_paged(
        self,
        scheduler_output: SchedulerOutput,
        grammar_output: GrammarOutput,
        decode_reqs: list[tuple[str, Any]],
        prefill_reqs: list[Any],
        cu_seqlens: list[int],
        num_decode: int,
        logits: mx.array,
        *,
        decode_segments: Sequence[PagedDecodeSegment] | None = None,
    ) -> mx.array:
        """Apply grammar bitmask to paged-path logits of shape (1, total_tokens, vocab).

        Only the sample positions are constrained:
        - Decode request i  → row cu_seqlens[i] of logits[0]
        - Prefill request j → last-token row per sequence (from cu_seqlens)

        Metal applies packed masks directly to the selected rows. Other layouts
        use the CPU/xgrammar bridge.

        Args:
            scheduler_output: Used to guard against spec-decode requests when no
                row-span metadata is available.
            grammar_output: Grammar bitmask and structured-output request IDs.
            decode_reqs: (req_id, RequestState) pairs in decode-batch order.
            prefill_reqs: PrefillRequest objects in prefill order.
            cu_seqlens: Cumulative token counts for decode verification spans
                and prefill chunks. Used to locate sample rows.
            num_decode: Number of decode requests/segments.
            logits: Full paged logits, shape (1, total_tokens, vocab).
            decode_segments: Optional row-span metadata produced by the paged
                speculative decode path.

        Returns:
            Logits with forbidden token positions set to -inf, same shape and dtype.
        """
        if xgr is None:
            raise RuntimeError(
                "xgrammar is required for structured output. "
                "Install it with: pip install xgrammar"
            )

        assert logits.ndim == 3 and logits.shape[0] == 1, (
            f"apply_paged expects shape (1, T, V), got {logits.shape}"
        )

        structured_req_ids = set(grammar_output.structured_output_request_ids)
        spec_req_ids = {
            req_id
            for req_id, tokens in SpeculativeDecodeController.active_spec_decode_tokens(
                scheduler_output
            ).items()
            if tokens
        }
        structured_spec_req_ids = spec_req_ids & structured_req_ids
        if structured_spec_req_ids and decode_segments is None:
            raise NotImplementedError(
                "Grammar/structured-output constraints with speculative decoding "
                "require paged decode row-span metadata on Metal."
            )

        grammar_bitmask: np.ndarray = grammar_output.grammar_bitmask

        # Fast path: if none of the structured-output request IDs appear in this
        # batch, skip row-map construction and cu_seqlens validation entirely.
        batch_req_ids = {req_id for req_id, _ in decode_reqs} | {
            pr.req_id for pr in prefill_reqs
        }
        if not any(
            rid in batch_req_ids for rid in grammar_output.structured_output_request_ids
        ):
            return logits

        row_targets = self._build_paged_row_targets(
            decode_reqs,
            prefill_reqs,
            cu_seqlens,
            num_decode,
            decode_segments=decode_segments,
        )
        constrained = self._build_constrained_rows(
            grammar_output.structured_output_request_ids,
            row_targets,
            grammar_bitmask_row_count=grammar_bitmask.shape[0],
        )

        return self._apply_grammar_bitmask_to_rows(logits, grammar_bitmask, constrained)

    def _build_paged_row_targets(
        self,
        decode_reqs: Sequence[tuple[str, Any]],
        prefill_reqs: Sequence[Any],
        cu_seqlens: Sequence[int],
        num_decode: int,
        *,
        decode_segments: Sequence[PagedDecodeSegment] | None,
    ) -> dict[str, tuple[int, ...]]:
        """Build request-id -> constrained-logit-row mapping for paged SO."""
        if num_decode != len(decode_reqs):
            raise AssertionError(
                f"num_decode={num_decode} must match decode_reqs={len(decode_reqs)}"
            )
        assert len(cu_seqlens) == num_decode + len(prefill_reqs) + 1, (
            f"cu_seqlens length {len(cu_seqlens)}, "
            f"expected num_decode={num_decode} + prefill_count={len(prefill_reqs)} + 1"
        )

        req_id_to_rows: dict[str, tuple[int, ...]] = {}
        if decode_segments is None:
            for i, (req_id, _) in enumerate(decode_reqs):
                req_id_to_rows[req_id] = (cu_seqlens[i],)
        else:
            if len(decode_segments) != len(decode_reqs):
                raise ValueError(
                    "decode_segments must match decode_reqs one-to-one when provided"
                )
            for i, ((req_id, _), segment) in enumerate(
                zip(decode_reqs, decode_segments, strict=True)
            ):
                if segment.req_id != req_id:
                    raise ValueError(
                        "decode_segments must be ordered with decode_reqs: "
                        f"{segment.req_id!r} != {req_id!r}"
                    )
                if segment.start_row != cu_seqlens[i]:
                    raise ValueError(
                        "decode segment start_row must match cu_seqlens: "
                        f"{segment.start_row} != {cu_seqlens[i]} for {req_id!r}"
                    )
                req_id_to_rows[req_id] = tuple(
                    range(
                        segment.start_row, segment.start_row + segment.num_query_tokens
                    )
                )

        for j, pr in enumerate(prefill_reqs):
            # cu_seqlens[num_decode + j + 1] is the exclusive end of prefill seq j.
            req_id_to_rows[pr.req_id] = (cu_seqlens[num_decode + j + 1] - 1,)

        return req_id_to_rows

    def _build_constrained_rows(
        self,
        structured_output_request_ids: Sequence[str],
        row_targets: dict[str, tuple[int, ...]],
        *,
        grammar_bitmask_row_count: int,
    ) -> list[tuple[int, int]]:
        """Pair target logits rows with grammar bitmask rows.

        vLLM gives each request in structured_output_request_ids a block of
        ``mask_stride`` bitmask rows: one per scheduled position, the
        speculative draft rows first, then the bonus row. A request's logits
        rows pair with its block from the front, and the rest of the block is
        skipped, including the full span of a request the scheduler padded.
        """
        constrained: list[tuple[int, int]] = []
        bitmask_row = 0
        grammar_span = self._mask_stride
        for req_id in structured_output_request_ids:
            rows = row_targets.get(req_id, ())
            if len(rows) > grammar_span:
                raise ValueError(
                    "Grammar bitmask span is smaller than the logits rows for "
                    f"request {req_id!r}: {grammar_span} bitmask rows for "
                    f"{len(rows)} logits rows."
                )
            for row_offset, row in enumerate(rows):
                constrained.append((row, bitmask_row + row_offset))
            bitmask_row += grammar_span

        if bitmask_row != grammar_bitmask_row_count:
            raise ValueError(
                "Grammar bitmask row count must match the scheduled spans: "
                f"consumed {bitmask_row}, got {grammar_bitmask_row_count}."
            )

        return constrained

    def _apply_grammar_bitmask_to_rows(
        self,
        logits: mx.array,
        grammar_bitmask: np.ndarray,
        constrained: Sequence[tuple[int, int]],
    ) -> mx.array:
        """Apply grammar bitmask rows to explicit logits rows."""
        if not constrained:
            return logits

        logit_rows = [logit_row for logit_row, _ in constrained]
        bitmask_rows = [bitmask_row for _, bitmask_row in constrained]
        # Advanced indexing snapshots the packed words before the scheduler
        # reuses its buffer. Metal may only evaluate the mask at sampling time.
        masks = grammar_bitmask[bitmask_rows]
        vocab = logits.shape[-1]
        if (
            vocab > 0
            and masks.shape == (len(constrained), (vocab + 31) // 32)
            and masks.dtype == np.int32
            and logits.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            # Skip both gather and scatter for an ordered, fully constrained batch.
            dense = len(logit_rows) == logits.shape[1] and logit_rows == list(
                range(len(logit_rows))
            )
            rows = logits[0] if dense else logits[0, logit_rows, :]
            (masked,) = _grammar_bitmask_kernel()(
                inputs=[rows, mx.array(masks)],
                template=[("T", logits.dtype)],
                grid=(vocab, len(logit_rows), 1),
                threadgroup=(min(vocab, 256), 1, 1),
                output_shapes=[rows.shape],
                output_dtypes=[logits.dtype],
            )
            if dense:
                return masked[None]
        else:
            # xgrammar needs a writable CPU copy. NumPy has no native bfloat16.
            rows_np = np.array(logits[0, logit_rows, :].astype(mx.float32))
            rows_torch = torch.from_numpy(rows_np)
            xgr.apply_token_bitmask_inplace(rows_torch, torch.from_numpy(masks))
            masked = torch_to_mlx(rows_torch).astype(logits.dtype)

        result = logits[0]
        result[logit_rows] = masked
        return result[None]
