# SPDX-License-Identifier: Apache-2.0
"""Qwen Sparse Attention (QSA) on paged K/V.

One sparse kernel launch attends each query row to its selected key groups
and its open group, reading K/V through the row's request block table.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import Any

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source

_SPARSE_ATTENTION_SOURCE = _read_v2_metal_source("qsa_sparse_attention.metal")
# One threadgroup per (row, query head): SIMD_SIZE SIMD groups of SIMD_SIZE
# lanes, each lane holding head_dim / SIMD_SIZE values.
_SIMD_SIZE = 32
QSA_KERNEL_HEAD_SIZES = (64, 96, 128, 192, 256, 512)


@cache
def _sparse_attention_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention",
        input_names=[
            "queries",
            "k_cache",
            "v_cache",
            "block_tables",
            "row_requests",
            "selected_groups",
            "query_ends",
            "scale",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_SPARSE_ATTENTION_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _scale_array(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def paged_qsa_attention(
    queries: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    block_tables: mx.array,
    row_requests: mx.array,
    selected_groups: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    group_size: int,
) -> mx.array:
    """Attend each query row to its selected groups plus its open group.

    ``queries`` is ``[rows, q_heads, head_dim]``; ``k_cache``/``v_cache`` are
    the layer's ``[num_blocks, block_size, kv_heads, head_dim]`` page views and
    ``block_tables`` holds each request's scheduler block ids. Row ``r``
    belongs to request ``row_requests[r]``, sees ``query_ends[r]`` tokens and
    attends the ascending ``selected_groups[r]`` (``-1`` marks unused slots).
    """
    rows, q_heads, head_dim = queries.shape
    _, block_size, kv_heads, _ = k_cache.shape
    return _sparse_attention_kernel()(
        inputs=[
            mx.contiguous(queries),
            k_cache,
            v_cache,
            mx.contiguous(block_tables),
            mx.contiguous(row_requests),
            mx.contiguous(selected_groups),
            mx.contiguous(query_ends),
            _scale_array(scale),
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", head_dim),
            ("NUM_Q_HEADS", q_heads),
            ("NUM_KV_HEADS", kv_heads),
            ("GQA_FACTOR", q_heads // kv_heads),
            ("GROUP", group_size),
            ("BLOCK_SIZE", block_size),
            ("TOPK_GROUPS", selected_groups.shape[-1]),
            ("SIMD_SIZE", _SIMD_SIZE),
        ],
        grid=(_SIMD_SIZE * _SIMD_SIZE, rows * q_heads, 1),
        threadgroup=(_SIMD_SIZE * _SIMD_SIZE, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
