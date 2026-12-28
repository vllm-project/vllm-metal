# SPDX-License-Identifier: Apache-2.0
"""Scan of recurrent state rows over a packed step, for GDN prefill and Mamba-2."""

from __future__ import annotations

from functools import cache
from typing import Any

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source

RECURRENT_SIMDGROUP_WIDTH = 32
_MAX_KEY_HEAD_DIM = 256
_THREADGROUP_DV = 4
_PACKED_THREADGROUP_DV = 2
# The packed layout gives each lane Dk/4 state elements and packs 32/4 value
# rows per SIMD-group, so it needs Dk == 128 and Dv % 8 == 0.
_PACKED_KEY_HEAD_DIM = 128
_PACKED_ROWS_PER_SIMDGROUP = 8


def supports_recurrent_key_head_dim(key_head_dim: int) -> bool:
    """Return whether the recurrent kernels can run this key head size.

    Each kernel spreads Dk across one SIMD group with a fixed-size per-thread
    register array, so Dk must be a positive multiple of the SIMD width.
    """
    return (
        0 < key_head_dim <= _MAX_KEY_HEAD_DIM
        and key_head_dim % RECURRENT_SIMDGROUP_WIDTH == 0
    )


@cache
def recurrent_scan_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="recurrent_scan",
        input_names=[
            "q",
            "k",
            "v",
            "g",
            "beta",
            "state_in",
            "cu_seqlens",
            "slot_mapping",
            "num_requests",
            "skip",
        ],
        output_names=["y", "state_out"],
        source=_read_v2_metal_source("recurrent_scan.metal"),
        ensure_row_contiguous=False,
    )


def recurrent_scan(
    kernel: Any,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    boundaries: list[int],
    slots: mx.array,
    *,
    read_back: bool,
    skip: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Return the outputs and one replacement state per active slot.

    GDN subtracts what the state already holds for the key (``read_back``).
    Mamba-2 does not, and adds ``skip * v`` to the output.
    """
    _, key_heads, key_dim = q.shape
    _, value_heads, value_dim = v.shape
    count = slots.size
    packed = (
        key_dim == _PACKED_KEY_HEAD_DIM and value_dim % _PACKED_ROWS_PER_SIMDGROUP == 0
    )
    return kernel(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(g),
            mx.contiguous(beta),
            state,
            mx.array(boundaries, dtype=mx.int32),
            mx.contiguous(slots),
            count,
            beta if skip is None else skip,  # unread without a skip
        ],
        template=[
            ("T", v.dtype),
            ("StT", state.dtype),
            ("Dk", key_dim),
            ("Dv", value_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
            ("Packed", packed),
            ("ReadBack", read_back),
            ("HasSkip", skip is not None),
        ],
        grid=(
            RECURRENT_SIMDGROUP_WIDTH,
            value_dim // _PACKED_ROWS_PER_SIMDGROUP if packed else value_dim,
            count * value_heads,
        ),
        threadgroup=(
            RECURRENT_SIMDGROUP_WIDTH,
            _PACKED_THREADGROUP_DV if packed else _THREADGROUP_DV,
            1,
        ),
        output_shapes=[v.shape, (count, value_heads, value_dim, key_dim)],
        output_dtypes=[v.dtype, state.dtype],
    )
