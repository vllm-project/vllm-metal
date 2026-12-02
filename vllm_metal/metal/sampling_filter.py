# SPDX-License-Identifier: Apache-2.0
"""MLX launcher for the shared Metal top-k / min-p / top-p sampling filter."""

from __future__ import annotations

from functools import cache
from typing import Any

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source

# Each row uses one threadgroup with less than 12 KiB of shared memory.
_THREADGROUP_SIZE = 512

_MLX_KERNEL_BODY = f"""
    threadgroup SamplingFilterScratch<{_THREADGROUP_SIZE}u> smem;
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg_id = tid >> 5u;
    const uint lane_id = tid & 31u;
    const uint vocab_size = uint(logits_shape[1]);
    const uint64_t row_off = uint64_t(row) * uint64_t(vocab_size);
    sampling_filter_row<{_THREADGROUP_SIZE}u>(
        logits + row_off,
        out + row_off,
        vocab_size,
        temperatures[row],
        top_k[row],
        top_p[row],
        min_p[row],
        false,
        tid,
        sg_id,
        lane_id,
        smem
    );
"""


@cache
def _sampling_filter_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="sampling_filter",
        input_names=["logits", "temperatures", "top_k", "top_p", "min_p"],
        output_names=["out"],
        header=_read_v2_metal_source("sampling_filter.metal"),
        source=_MLX_KERNEL_BODY,
        ensure_row_contiguous=True,
    )


def sampling_filter(
    logits: mx.array,
    temperatures: mx.array,
    top_k: mx.array,
    top_p: mx.array,
    min_p: mx.array,
) -> mx.array:
    """Filter ``[batch, vocab]`` logits and return fp32 values in vocabulary order.

    SamplingBatch supplies non-empty fp16/bf16/fp32 logits and one parameter per row:
    int32 top-k and fp32 temperature, top-p, and min-p.
    """
    batch_size, vocab_size = logits.shape
    return _sampling_filter_kernel()(
        inputs=[logits, temperatures, top_k, top_p, min_p],
        grid=(batch_size * _THREADGROUP_SIZE, 1, 1),
        threadgroup=(_THREADGROUP_SIZE, 1, 1),
        output_shapes=[(batch_size, vocab_size)],
        output_dtypes=[mx.float32],
    )[0]
