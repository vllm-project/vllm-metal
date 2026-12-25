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

_SPARSE_ATTENTION_HEADER = _read_v2_metal_source("qsa_sparse_attention.metal")
_SIMD_SIZE = 32
_SINGLE_MAX_COMBINED_DIM = 512
_SPLIT_MAX_COMBINED_DIM = 1024
_SINGLE_WIDE_MIN_TGS = 32
_SPLIT_WIDE_TARGET_TGS = 128
_SPLIT_MAX_SPLITS = 8
_SPLIT_MIN_KV_LEN = 1024
_REDUCE_SIMDGROUPS = 8
QSA_KERNEL_HEAD_SIZES = (64, 96, 128, 192, 256, 512)

_ATTENTION_INPUT_NAMES = [
    "queries",
    "k_cache",
    "v_cache",
    "block_tables",
    "row_requests",
    "selected_groups",
    "query_ends",
    "scale",
]

_SINGLE_PASS_SOURCE = """
threadgroup qsa_vec_t<HEADS_PER_TG> outputs[SIMD_SIZE * SIMD_SIZE];
threadgroup qsa_vec_t<HEADS_PER_TG> max_scores[SIMD_SIZE];
threadgroup qsa_vec_t<HEADS_PER_TG> sum_exp_scores[SIMD_SIZE];
qsa_single_pass<T, D_SIZE, NUM_Q_HEADS, GQA_FACTOR, HEADS_PER_TG, GROUP,
                BLOCK_SIZE, TOPK_GROUPS, SIMD_SIZE, NUM_SIMDGROUPS>(
    queries, k_cache, v_cache, block_tables, row_requests, selected_groups,
    query_ends, scale[0], out,
    int64_t(k_cache_strides[0]), int64_t(k_cache_strides[1]),
    int64_t(k_cache_strides[2]), int64_t(v_cache_strides[0]),
    int64_t(v_cache_strides[1]), int64_t(v_cache_strides[2]),
    int64_t(block_tables_strides[0]),
    threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup,
    thread_index_in_simdgroup, outputs, max_scores, sum_exp_scores);
"""

_SPLIT_PASS1_SOURCE = """
qsa_split_pass1<D_SIZE, NUM_Q_HEADS, GQA_FACTOR, HEADS_PER_TG, GROUP,
                BLOCK_SIZE, TOPK_GROUPS, SIMD_SIZE, NUM_SIMDGROUPS>(
    queries, k_cache, v_cache, block_tables, row_requests, selected_groups,
    query_ends, scale[0], partials, max_scores, sum_scores,
    int64_t(k_cache_strides[0]), int64_t(k_cache_strides[1]),
    int64_t(k_cache_strides[2]), int64_t(v_cache_strides[0]),
    int64_t(v_cache_strides[1]), int64_t(v_cache_strides[2]),
    int64_t(block_tables_strides[0]),
    threadgroup_position_in_grid.y, threadgroup_position_in_grid.z,
    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_SPLIT_REDUCE_SOURCE = """
threadgroup float tile[SIMD_SIZE * (SIMD_SIZE + 1)];
qsa_split_reduce<T, D_SIZE, SIMD_SIZE, NUM_SIMDGROUPS>(
    partials, max_scores, sum_scores, out,
    threadgroup_position_in_grid.y, threadgroup_position_in_grid.z,
    simdgroup_index_in_threadgroup, thread_index_in_simdgroup, tile);
"""


@cache
def _sparse_attention_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention",
        input_names=_ATTENTION_INPUT_NAMES,
        output_names=["out"],
        header=_SPARSE_ATTENTION_HEADER,
        source=_SINGLE_PASS_SOURCE,
        ensure_row_contiguous=False,
    )


@cache
def _sparse_attention_split_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention_split",
        input_names=_ATTENTION_INPUT_NAMES,
        output_names=["partials", "max_scores", "sum_scores"],
        header=_SPARSE_ATTENTION_HEADER,
        source=_SPLIT_PASS1_SOURCE,
        ensure_row_contiguous=False,
    )


@cache
def _sparse_attention_reduce_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_sparse_attention_reduce",
        input_names=["partials", "max_scores", "sum_scores"],
        output_names=["out"],
        header=_SPARSE_ATTENTION_HEADER,
        source=_SPLIT_REDUCE_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _scale_array(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def _max_heads_per_tg(gqa: int, head_dim: int, max_combined_dim: int) -> int:
    for heads in (4, 2):
        if gqa % heads == 0 and head_dim * heads <= max_combined_dim:
            return heads
    return 1


def _pick_kernel_config(
    query_shape: tuple[int, ...],
    kv_heads: int,
    max_kv_len: int,
) -> tuple[int, int]:
    """Choose ``(heads_per_tg, num_splits)`` from attention geometry."""
    rows, q_heads, head_dim = query_shape
    gqa = q_heads // kv_heads
    single_heads = _max_heads_per_tg(gqa, head_dim, _SINGLE_MAX_COMBINED_DIM)
    split_heads = _max_heads_per_tg(gqa, head_dim, _SPLIT_MAX_COMBINED_DIM)

    # Split-KV keeps one stripe per SIMD group and removes TG shared memory,
    # restoring parallelism and allowing wider head grouping once KV work
    # amortizes the reduction pass.
    if (
        split_heads > 1
        and head_dim * split_heads > 256
        and max_kv_len >= _SPLIT_MIN_KV_LEN
    ):
        base_tgs = rows * (q_heads // split_heads)
        split_limit = (
            _SPLIT_WIDE_TARGET_TGS
            if split_heads > single_heads
            else _SINGLE_WIDE_MIN_TGS
        )
        if base_tgs < split_limit:
            num_splits = 2
            while (
                num_splits < _SPLIT_MAX_SPLITS
                and base_tgs * num_splits < _SPLIT_WIDE_TARGET_TGS
            ):
                num_splits *= 2
            return split_heads, num_splits

    # Single-pass drops from 32 to 16 SIMD groups above combined width 256;
    # keep narrow grouping when too few threadgroups remain.
    while (
        single_heads > 1
        and head_dim * single_heads > 256
        and rows * (q_heads // single_heads) < _SINGLE_WIDE_MIN_TGS
    ):
        single_heads //= 2
    return single_heads, 1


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
    max_kv_len: int | None = None,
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
    selected_kv = selected_groups.shape[-1] * group_size + group_size - 1
    effective_kv = selected_kv if max_kv_len is None else min(max_kv_len, selected_kv)
    heads_per_tg, num_splits = _pick_kernel_config(
        queries.shape, kv_heads, effective_kv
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
    base_template: list[tuple[str, Any]] = [
        ("T", queries.dtype),
        ("D_SIZE", head_dim),
        ("NUM_Q_HEADS", q_heads),
        ("GQA_FACTOR", q_heads // kv_heads),
        ("HEADS_PER_TG", heads_per_tg),
        ("GROUP", group_size),
        ("BLOCK_SIZE", block_size),
        ("TOPK_GROUPS", selected_groups.shape[-1]),
        ("SIMD_SIZE", _SIMD_SIZE),
    ]
    if num_splits == 1:
        # Wide accumulators can lower the pipeline's thread limit below 1024.
        # Use two logical KV stripes per SIMD group to preserve reduction order.
        simdgroups = 16 if head_dim * heads_per_tg > 256 else 32
        threads = _SIMD_SIZE * simdgroups
        return _sparse_attention_kernel()(
            inputs=inputs,
            template=[*base_template, ("NUM_SIMDGROUPS", simdgroups)],
            grid=(threads, rows * (q_heads // heads_per_tg), 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]

    simdgroups = _SIMD_SIZE // num_splits
    threads = _SIMD_SIZE * simdgroups
    partials, max_scores, sum_scores = _sparse_attention_split_kernel()(
        inputs=inputs,
        template=[*base_template, ("NUM_SIMDGROUPS", simdgroups)],
        grid=(threads, rows * (q_heads // heads_per_tg), num_splits),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (rows, q_heads, _SIMD_SIZE, head_dim),
            (rows, q_heads, _SIMD_SIZE),
            (rows, q_heads, _SIMD_SIZE),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    reduce_threads = _SIMD_SIZE * _REDUCE_SIMDGROUPS
    return _sparse_attention_reduce_kernel()(
        inputs=[partials, max_scores, sum_scores],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", head_dim),
            ("SIMD_SIZE", _SIMD_SIZE),
            ("NUM_SIMDGROUPS", _REDUCE_SIMDGROUPS),
        ],
        grid=(reduce_threads, rows * q_heads, head_dim // _SIMD_SIZE),
        threadgroup=(reduce_threads, 1, 1),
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
            max_kv_len=max(ctx.context_lens),
        )
        output = output.reshape(1, output.shape[0], -1).astype(queries.dtype)
        return inner.o_proj(output * mx.sigmoid(gate))
