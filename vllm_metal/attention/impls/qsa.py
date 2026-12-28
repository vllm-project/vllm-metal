# SPDX-License-Identifier: Apache-2.0
"""Qwen Sparse Attention (QSA) layers on paged K/V.

With indexer keys in the attention pages, every row of a QSA layer attends
its selected groups and open group through the same head-tiled kernel; a query
that sees at most ``block_topk`` complete groups selects all of them.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vllm.logger import init_logger

from vllm_metal.attention.attention_contracts import attention_contract_for
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.qsa_cache import QSAIndexerCache
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.qsa_indexer import PagedQSAIndexer, QSAStepPlan
from vllm_metal.attention.impls.sdpa import is_sdpa, prepare_sdpa_qkv
from vllm_metal.attention.runtime.hybrid_plan import QSAIndexerGeometry
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = init_logger(__name__)

_REDUCE_SOURCE = _read_v2_metal_source("qsa_sparse_attention_reduce.metal")
_SPARSE_ATTENTION_SOURCE = _read_v2_metal_source("qsa_sparse_attention.metal")
_SIMD_SIZE = 32
_MMA_BLOCK_H = 8
_MMA_D_SPLIT = 4
_MMA_MAX_SHMEM_BYTES = 32768
_TARGET_THREADGROUPS = 64
_MIN_TILES_PER_SPLIT = 4
_MMA_HEADER = """#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
template <typename V, typename T>
inline void qsa_load_vec(threadgroup T* dst, const device T* src) {
  *reinterpret_cast<threadgroup V*>(dst) = *reinterpret_cast<const device V*>(src);
}
template <typename V, typename T>
inline void qsa_load_vec(threadgroup T* dst, const constant T* src) {
  *reinterpret_cast<threadgroup V*>(dst) = *reinterpret_cast<const constant V*>(src);
}
"""
QSA_KERNEL_HEAD_SIZES = (64, 96, 128, 192, 256, 512)


@cache
def _sparse_attention_kernel(split: bool) -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention_partial" if split else "qsa_sparse_attention",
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
        output_names=["out", "stats"] if split else ["out"],
        header=f"#define QSA_PARTIAL {int(split)}\n{_MMA_HEADER}",
        source=_SPARSE_ATTENTION_SOURCE,
        ensure_row_contiguous=False,
    )


@cache
def _reduce_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention_reduce",
        input_names=["partials", "stats"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_REDUCE_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _scale_array(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def _mma_tile_kv(head_dim: int, itemsize: int) -> int:
    """Fit K, V, the score exchange and validity flags in threadgroup memory."""
    shmem_16 = 2 * 16 * (head_dim + 8) * itemsize + _MMA_D_SPLIT * 2 * 256 + 16
    return 16 if shmem_16 <= _MMA_MAX_SHMEM_BYTES else 8


@lru_cache(maxsize=1)
def _select_splits(
    query_ends: tuple[int, ...],
    groups_per_row: int,
    topk: int,
    group_size: int,
    tile_kv: int,
) -> int:
    """Fill a small grid without splitting short rows into mostly empty work."""
    # Match the kernel's [start_tile, total_tiles). Unused group slots are
    # left-padded, and the open group always starts after all top-k slots.
    longest = total = 0
    for end in query_ends:
        complete, tail = divmod(end, group_size)
        start = max(topk - complete, 0) * group_size // tile_kv
        tiles = (topk * group_size + tail + tile_kv - 1) // tile_kv - start
        longest = max(longest, tiles)
        total += tiles

    # Count short rows in proportion to their work. One SIMD group merges
    # the partitions, so there can be at most one partition per lane.
    splits = 1
    while (
        splits < _SIMD_SIZE
        and longest >= 2 * splits * _MIN_TILES_PER_SPLIT
        and total * groups_per_row * splits < _TARGET_THREADGROUPS * longest
    ):
        splits *= 2
    return splits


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
    host_query_ends: np.ndarray,
) -> mx.array:
    """Attend each query row to its selected groups plus its open group.

    ``queries`` is ``[rows, q_heads, head_dim]``; ``k_cache``/``v_cache`` are
    the layer's ``[num_blocks, block_size, kv_heads, head_dim]`` page views and
    ``block_tables`` holds each request's scheduler block ids. Row ``r``
    belongs to request ``row_requests[r]``, sees ``query_ends[r]`` tokens and
    attends the ascending ``selected_groups[r]`` (``-1`` marks unused slots).
    The host copy of ``query_ends`` lets small grids split KV without a readback.
    """
    rows, q_heads, head_dim = queries.shape
    _, block_size, kv_heads, _ = k_cache.shape
    gqa = q_heads // kv_heads
    tile_kv = _mma_tile_kv(head_dim, queries.itemsize)
    groups_per_row = kv_heads * ((gqa + _MMA_BLOCK_H - 1) // _MMA_BLOCK_H)
    topk = selected_groups.shape[-1]
    num_splits = 1
    if rows * groups_per_row < _TARGET_THREADGROUPS:
        num_splits = _select_splits(
            tuple(host_query_ends.tolist()), groups_per_row, topk, group_size, tile_kv
        )

    inputs = [
        mx.contiguous(queries),
        k_cache,
        v_cache,
        mx.contiguous(block_tables),
        mx.contiguous(row_requests),
        mx.contiguous(selected_groups),
        mx.contiguous(query_ends),
        _scale_array(scale),
    ]
    template: list[tuple[str, Any]] = [
        ("T", queries.dtype),
        ("D_SIZE", head_dim),
        ("NUM_Q_HEADS", q_heads),
        ("GQA_FACTOR", gqa),
        ("GROUP", group_size),
        ("BLOCK_SIZE", block_size),
        ("TOPK_GROUPS", topk),
        ("TILE_KV", tile_kv),
        ("SPLITS", num_splits),
    ]
    split = num_splits > 1
    threads = _SIMD_SIZE * _MMA_D_SPLIT
    if not split:
        output_shapes = [queries.shape]
        output_dtypes = [queries.dtype]
    else:
        shape = (rows, q_heads, num_splits)
        output_shapes = [(*shape, head_dim), (*shape, 2)]
        output_dtypes = [mx.float32, mx.float32]

    results = _sparse_attention_kernel(split)(
        inputs=inputs,
        template=template,
        grid=(threads * num_splits, rows, groups_per_row),
        threadgroup=(threads, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    if not split:
        return results[0]
    return _reduce_kernel()(
        inputs=results,
        template=[("T", queries.dtype), ("D_SIZE", head_dim), ("SPLITS", num_splits)],
        grid=(_SIMD_SIZE, rows * q_heads, head_dim // _SIMD_SIZE),
        threadgroup=(_SIMD_SIZE, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def is_qsa_attention(module: nn.Module) -> bool:
    """Return whether ``module`` is SDPA attention with a QSA indexer."""
    indexer = getattr(module, "indexer", None)
    return is_sdpa(module) and hasattr(indexer, "index_qk_proj")


class QSAPagedAttentionWrapper(nn.Module):
    """Run a QSA attention layer on paged K/V with its indexer keys paged."""

    def __init__(
        self,
        inner: nn.Module,
        cache_idx: int,
        kv_cache: MetalPagedKVCache,
        index_cache: QSAIndexerCache,
        geometry: QSAIndexerGeometry,
        num_qsa_layers: int,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_geometry", geometry)
        object.__setattr__(self, "_num_qsa_layers", num_qsa_layers)
        object.__setattr__(self, "_contract", attention_contract_for(inner))
        object.__setattr__(
            self,
            "_indexer",
            PagedQSAIndexer(inner, index_cache, cache_idx, geometry),
        )
        self.rebind_cache(kv_cache, index_cache, cache_idx=cache_idx)

    @property
    def rotary_emb(self) -> Any:
        """Expose the wrapped attention's M-RoPE module."""
        return self._inner.rotary_emb

    def rebind_cache(
        self,
        kv_cache: MetalPagedKVCache,
        index_cache: QSAIndexerCache,
        *,
        cache_idx: int,
    ) -> None:
        object.__setattr__(self, "_kv_cache", kv_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)
        self._indexer.rebind(index_cache, cache_idx)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        position_ids: mx.array | None = None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache, position_ids=position_ids)

        inner, kv_cache, layer = self._inner, self._kv_cache, self._cache_idx
        plan = QSAStepPlan.for_context(ctx, self._geometry, self._num_qsa_layers)
        group = ctx.kv_groups[kv_cache.group_index_for_layer(layer)]
        width = max(map(len, group.block_tables))
        tables = mx.array(
            [row + [0] * (width - len(row)) for row in group.block_tables],
            dtype=mx.int32,
        )
        qk = inner.indexer.index_qk_proj(x)[0]
        self._indexer.update(qk, plan, tables, group.block_size)
        selected_groups = self._indexer.select(qk, plan, tables, group.block_size)
        if plan.score_batches:
            logger.info_once(
                "Metal: QSA sparse attention serving requests past %d tokens.",
                self._geometry.dense_context_len,
            )

        queries, keys, values, gate, _ = prepare_sdpa_qkv(
            inner,
            x,
            ctx,
            inner.num_attention_heads,
            inner.num_key_value_heads,
            attention_contract=self._contract,
        )
        new_k, new_v = get_ops().reshape_and_cache(
            mx.contiguous(keys[0].transpose(1, 0, 2).astype(kv_cache.dtype)),
            mx.contiguous(values[0].transpose(1, 0, 2).astype(kv_cache.dtype)),
            kv_cache.key_caches[layer],
            kv_cache.value_caches[layer],
            mx.array(group.slot_mapping, dtype=mx.int64),
        )
        kv_cache.replace_layer_cache(layer, new_k, new_v)
        output = paged_qsa_attention(
            queries[0].transpose(1, 0, 2).astype(kv_cache.dtype),
            new_k,
            new_v,
            tables,
            plan.row_requests,
            selected_groups,
            plan.query_ends,
            scale=inner.scale,
            group_size=self._geometry.compress_ratio,
            host_query_ends=plan.host_query_ends,
        )
        output = output.reshape(1, output.shape[0], -1).astype(queries.dtype)
        return inner.o_proj(output * mx.sigmoid(gate))
