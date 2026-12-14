# SPDX-License-Identifier: Apache-2.0
"""Packed depthwise convolution over read-only history and current inputs."""

from __future__ import annotations

from functools import cache
from typing import Any

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source


@cache
def packed_conv_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="packed_conv1d",
        input_names=[
            "input",
            "conv_state_in",
            "weights",
            "cu_seqlens",
            "slot_mapping",
            "num_requests",
            "total_tokens",
        ],
        output_names=["output", "conv_state_out"],
        source=_read_v2_metal_source("packed_conv1d.metal"),
        header=_read_v2_metal_source("utils.metal"),
        ensure_row_contiguous=False,
    )


def packed_conv(
    kernel: Any,
    x: mx.array,
    state: mx.array,
    weight: mx.array,
    boundaries: list[int],
    slots: mx.array,
    *,
    gated: bool,
) -> tuple[mx.array, mx.array]:
    """Return packed outputs and one replacement history per active slot.

    GDN supplies projected channels and applies SiLU. Gated ShortConv supplies
    [B, C, X] and stores B * X before multiplying the convolution by C.
    """
    _, tail, channels = state.shape
    if tail < 1:
        raise ValueError("Packed convolution requires a kernel size of at least 2")
    count = slots.size
    tokens = x.shape[1]
    if x.shape != (1, tokens, channels * (3 if gated else 1)):
        raise ValueError("Packed convolution input does not match the state width")
    if weight.shape not in ((channels, tail + 1), (channels, tail + 1, 1)):
        raise ValueError("Depthwise convolution weight does not match the state")
    dtype = mx.result_type(x, state, weight)
    grid = (tokens + count * tail) * channels
    output, updates = kernel(
        inputs=[
            mx.contiguous(x),
            state,
            mx.contiguous(weight),
            mx.array(boundaries, dtype=mx.int32),
            mx.contiguous(slots),
            count,
            tokens,
        ],
        template=[
            ("T", dtype),
            ("InT", x.dtype),
            ("StT", state.dtype),
            ("CONV_DIM", channels),
            ("KERNEL_SIZE", tail + 1),
            ("Gated", gated),
        ],
        grid=(grid, 1, 1),
        threadgroup=(min(256, grid), 1, 1),
        output_shapes=[(tokens, channels), (count, tail, channels)],
        output_dtypes=[dtype, state.dtype],
    )
    return output.reshape(1, tokens, channels), updates
