# SPDX-License-Identifier: Apache-2.0
"""Per-query image-block ranges for the tiled prefill kernel (Gemma 4 vision).

Mirrors vLLM's ``fill_mm_prefix_query_ranges`` (``vllm/v1/attention/backends/
utils.py``): every query row of the batch carries the inclusive absolute
``[start, end]`` of the image block it lies in, ``(-1, -1)`` otherwise.  The
kernel unmasks ``start <= key <= end`` for such rows on top of the causal rule
and ANDs the sliding window afterwards, which is HF's
``(causal OR same_block) AND window``.

Leaf module: numpy and ``vllm_metal.envs`` only, so the attention impl, the
model runner and tests can import it without MLX or torch.
"""

from __future__ import annotations

import numpy as np

import vllm_metal.envs as envs


def build_mm_prefix_rows(
    cu_seqlens: list[int],
    context_lens: list[int],
    segment_bidi_ranges: list[list[tuple[int, int]] | None],
) -> np.ndarray | None:
    """``(L, 2)`` int32 rows of inclusive absolute block bounds, ``(-1, -1)`` elsewhere.

    Ranges are half-open ``[r0, r1)`` on input (the runner's convention) and
    stored inclusive as ``(r0, r1 - 1)``.  Degenerate ranges (``r1 <= r0``) and
    one-token blocks are skipped: a lone token's block row is its causal row,
    and vLLM likewise drops an inclusive ``(p, p)``.  Returns ``None`` when no
    query row lies inside a block, so the caller keeps the kernel's plain path;
    a batch of one-token blocks (a DiffusionGemma canvas of length 1, or one
    truncated at ``max_model_len``) must not reach the tiled kernel, which
    refuses ranges without a multi-token segment.
    """
    total = cu_seqlens[-1]
    rows = np.full((total, 2), -1, dtype=np.int32)
    found = False
    for i, ranges in enumerate(segment_bidi_ranges):
        if not ranges:
            continue
        q_start = cu_seqlens[i]
        n = cu_seqlens[i + 1] - q_start
        q_lo = context_lens[i] - n
        for r0, r1 in ranges:
            if r1 - r0 <= 1:
                continue
            a, b = max(r0, q_lo), min(r1, q_lo + n)
            if b <= a:
                continue
            rows[q_start + (a - q_lo) : q_start + (b - q_lo)] = (r0, r1 - 1)
            found = True
    return rows if found else None


def image_block_path(float32_cache: bool) -> str:
    """Select the image-block path; the tiled kernel has no float32 variant."""
    path = envs.VLLM_METAL_MM_PREFIX_PATH or "kernel"
    return "recompute" if float32_cache else path
