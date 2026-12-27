# SPDX-License-Identifier: Apache-2.0
"""Qwen Sparse Attention (QSA) layers on paged K/V.

With indexer keys in the attention pages, every row of a QSA layer attends
its selected groups and open group through one sparse kernel launch; a query
that sees at most ``block_topk`` complete groups selects all of them.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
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

_SPARSE_ATTENTION_SOURCE = _read_v2_metal_source("qsa_sparse_attention.metal")
_SPARSE_ATTENTION_MMA_SOURCE = _read_v2_metal_source("qsa_sparse_attention_mma.metal")
_SIMD_SIZE = 32
_MMA_BLOCK_H = 8
_MMA_D_SPLIT = 4
_MMA_MIN_GQA = 4
_MMA_MIN_TGS = 64
_MMA_MAX_SHMEM_BYTES = 32768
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
def _sparse_attention_kernel(mma: bool = False) -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention_mma" if mma else "qsa_sparse_attention",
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
        header=(
            _MMA_HEADER
            if mma
            else "#include <metal_simdgroup>\nusing namespace metal;\n"
        ),
        source=_SPARSE_ATTENTION_MMA_SOURCE if mma else _SPARSE_ATTENTION_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _scale_array(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def _mma_tile_kv(head_dim: int) -> int:
    """Largest KV tile (16 or 8) whose K/V staging and S exchange fit in 32 KiB."""
    shmem_16 = 2 * 16 * (head_dim + 8) * 2 + _MMA_D_SPLIT * 2 * 256 + 16
    return 16 if shmem_16 <= _MMA_MAX_SHMEM_BYTES else 8


def _use_mma_kernel(queries: mx.array, kv_heads: int) -> bool:
    """Use the 8x8 MMA kernel once GQA fills half the tile and grid saturates GPUs."""
    rows, q_heads, head_dim = queries.shape
    gqa = q_heads // kv_heads
    if (
        queries.dtype not in (mx.float16, mx.bfloat16)
        or gqa < _MMA_MIN_GQA
        or head_dim % (_MMA_D_SPLIT * 8) != 0
    ):
        return False
    tiles_per_row = kv_heads * ((gqa + _MMA_BLOCK_H - 1) // _MMA_BLOCK_H)
    return rows * tiles_per_row >= _MMA_MIN_TGS


def _pick_heads_per_tg(
    query_shape: tuple[int, ...], kv_heads: int, num_decode_tokens: int
) -> int:
    rows, q_heads, head_dim = query_shape
    # TODO: Use split-KV to restore decode parallelism when pairing heads.
    if num_decode_tokens == rows:
        return 1
    # Pair only within a KV head and cap the combined head size at 512.
    return 2 if head_dim <= 256 and q_heads % (2 * kv_heads) == 0 else 1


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
    num_decode_tokens: int,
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
    gqa = q_heads // kv_heads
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
        ("NUM_KV_HEADS", kv_heads),
        ("GQA_FACTOR", gqa),
        ("GROUP", group_size),
        ("BLOCK_SIZE", block_size),
        ("TOPK_GROUPS", selected_groups.shape[-1]),
    ]
    if num_decode_tokens != rows and _use_mma_kernel(queries, kv_heads):
        tiles_per_row = kv_heads * ((gqa + _MMA_BLOCK_H - 1) // _MMA_BLOCK_H)
        threads = _SIMD_SIZE * _MMA_D_SPLIT
        return _sparse_attention_kernel(mma=True)(
            inputs=inputs,
            template=[*template, ("TILE_KV", _mma_tile_kv(head_dim))],
            grid=(threads, rows, tiles_per_row),
            threadgroup=(threads, 1, 1),
            output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]

    heads_per_tg = _pick_heads_per_tg(queries.shape, kv_heads, num_decode_tokens)
    # Wide accumulators can lower the pipeline's thread limit below 1024.
    # Use two logical KV stripes per SIMD group to preserve reduction order.
    simdgroups = 16 if head_dim * heads_per_tg > 256 else 32
    threads = _SIMD_SIZE * simdgroups
    return _sparse_attention_kernel()(
        inputs=inputs,
        template=[
            *template,
            ("HEADS_PER_TG", heads_per_tg),
            ("SIMD_SIZE", _SIMD_SIZE),
            ("NUM_SIMDGROUPS", simdgroups),
        ],
        grid=(threads, rows * (q_heads // heads_per_tg), 1),
        threadgroup=(threads, 1, 1),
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
            num_decode_tokens=ctx.num_decode_tokens,
        )
        output = output.reshape(1, output.shape[0], -1).astype(queries.dtype)
        return inner.o_proj(output * mx.sigmoid(gate))
