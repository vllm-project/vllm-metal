# SPDX-License-Identifier: Apache-2.0
"""QSA indexer: paged group keys, and the groups each query attends.

Qwen Sparse Attention (QSA) compresses every ``compress_ratio`` raw index keys
of a request into one group key and lets each query attend the ``block_topk``
groups its index heads score highest, plus its open group. The keys live in
the attention pages (``caches.qsa_cache``); this module writes them and selects
from them with mlx-vlm 0.8.3's operations, in its order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import mlx.core as mx
import numpy as np
from vllm.logger import init_logger

from vllm_metal.attention.caches.qsa_cache import QSAIndexerCache
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.runtime.hybrid_plan import QSAIndexerGeometry

logger = init_logger(__name__)

# M-RoPE rotates three position sections; text positions repeat on each.
_MROPE_SECTIONS = 3
# Scores are float32, as mlx-vlm computes them.
_SCORE_BYTES = 4
# Gather indices are int32.
_INDEX_BYTES = 4


def _text_positions(positions: np.ndarray) -> mx.array:
    """M-RoPE position ids ``(3, 1, n)`` for text tokens at ``positions``."""
    ids = mx.array(positions.astype(np.int32))
    return mx.broadcast_to(ids[None, None, :], (_MROPE_SECTIONS, 1, ids.size))


def _int32(values: Any) -> mx.array:
    return mx.array(np.asarray(values, dtype=np.int32))


def _finalize_groups(picked: mx.array, complete: mx.array) -> mx.array:
    """Mark picks past each row's complete groups unused, ``-1`` sorted first."""
    return mx.sort(mx.where(picked < complete[..., None], picked, -1), axis=-1)


@dataclass(frozen=True, eq=False)
class QSAScoreChunk:
    """Rows of a score batch scored in one matmul.

    ``rows`` and ``complete`` are ``[requests, rows_per_request]``: the packed
    row index of each scored query and the complete groups it sees. In the
    bounded lane, ``evaluate`` ends a run of chunks that fits the chunk budget.
    """

    rows: mx.array
    complete: mx.array
    evaluate: bool


@dataclass(frozen=True, eq=False)
class QSAScoreBatch:
    """Requests whose groups are gathered once and scored in ``chunks``."""

    requests: mx.array
    num_groups: int
    chunks: tuple[QSAScoreChunk, ...]


@dataclass(frozen=True, eq=False)
class QSAStepPlan:
    """What one forward's QSA layers read, write and select.

    Built once per forward from the paged context; every QSA layer applies it
    to its own block table. Positions are absolute token positions.
    """

    # Groups this step completes: request, first position, and the members as
    # rows of ``concatenate([step raw keys, open rows read])``.
    close_requests: mx.array
    close_positions: mx.array
    close_rope_positions: mx.array
    member_sources: mx.array
    # Open-group raw keys from earlier steps that this step completes.
    read_requests: mx.array
    read_positions: mx.array
    # Raw keys of the groups the step leaves open, and their step rows.
    write_requests: mx.array
    write_positions: mx.array
    write_rows: mx.array
    # Per packed row: request, tokens seen and M-RoPE position ids.
    row_requests: mx.array
    query_ends: mx.array
    row_rope_positions: mx.array
    # Each row's groups when it keeps every complete group, as the kernel reads
    # them; scored rows overwrite theirs in every layer.
    every_group: mx.array
    # Rows past ``block_topk`` complete groups, in scoring batches.
    score_batches: tuple[QSAScoreBatch, ...]

    @classmethod
    def for_context(
        cls,
        ctx: PagedAttentionContext,
        geometry: QSAIndexerGeometry,
        num_qsa_layers: int,
    ) -> QSAStepPlan:
        """Return the context's plan, building it on the forward's first layer."""
        if ctx.qsa_step_plan is None:
            ctx.qsa_step_plan = _StepPlanner(ctx, geometry, num_qsa_layers).build()
        return ctx.qsa_step_plan


class _StepPlanner:
    """Host-side bookkeeping for one ``QSAStepPlan``."""

    def __init__(
        self,
        ctx: PagedAttentionContext,
        geometry: QSAIndexerGeometry,
        num_qsa_layers: int,
    ) -> None:
        assert ctx.cu_seqlens is not None
        self._geometry = geometry
        self._num_qsa_layers = num_qsa_layers
        self._spans = [
            (lo, hi, end - (hi - lo), end)
            for (lo, hi), end in zip(
                pairwise(ctx.cu_seqlens), ctx.context_lens, strict=True
            )
        ]

    def build(self) -> QSAStepPlan:
        ratio, topk = self._geometry.compress_ratio, self._geometry.block_topk
        num_rows = self._spans[-1][1]
        close_req, close_pos, sources = [], [], []
        read_req, read_pos = [], []
        write_req, write_pos, write_rows = [], [], []
        num_read = 0
        for request, (lo, _, start, end) in enumerate(self._spans):
            members = np.arange(start // ratio, end // ratio)[
                :, None
            ] * ratio + np.arange(ratio)
            reused = members < start
            read_index = num_rows + num_read + np.cumsum(reused).reshape(reused.shape)
            sources.append(np.where(reused, read_index - 1, lo + members - start))
            read_pos.append(members[reused])
            read_req.append(np.full(int(reused.sum()), request))
            num_read += int(reused.sum())
            close_pos.append(members[:, 0])
            close_req.append(np.full(len(members), request))
            open_positions = np.arange(max(start, end // ratio * ratio), end)
            write_pos.append(open_positions)
            write_req.append(np.full(len(open_positions), request))
            write_rows.append(lo + open_positions - start)
        row_positions = np.concatenate(
            [np.arange(start, end) for _, _, start, end in self._spans]
        )
        close_positions = np.concatenate(close_pos)
        batches = self._score_batches()
        return QSAStepPlan(
            close_requests=_int32(np.concatenate(close_req)),
            close_positions=_int32(close_positions),
            close_rope_positions=_text_positions(close_positions),
            member_sources=_int32(np.concatenate(sources).reshape(-1, ratio)),
            read_requests=_int32(np.concatenate(read_req)),
            read_positions=_int32(np.concatenate(read_pos)),
            write_requests=_int32(np.concatenate(write_req)),
            write_positions=_int32(np.concatenate(write_pos)),
            write_rows=_int32(np.concatenate(write_rows)),
            row_requests=_int32(
                np.concatenate(
                    [
                        np.full(hi - lo, request)
                        for request, (lo, hi, _, _) in enumerate(self._spans)
                    ]
                )
            ),
            query_ends=_int32(row_positions + 1),
            row_rope_positions=_text_positions(row_positions),
            every_group=_finalize_groups(
                mx.broadcast_to(mx.arange(topk, dtype=mx.int32), (num_rows, topk)),
                _int32((row_positions + 1) // ratio),
            ),
            score_batches=batches,
        )

    def _score_batches(self) -> tuple[QSAScoreBatch, ...]:
        """Group scored rows: decode rows by group-count bucket, prefill per request.

        Decode rows of requests whose group counts round up to the same power
        of two share a batch, padded to its widest request.
        """
        ratio, topk = self._geometry.compress_ratio, self._geometry.block_topk
        decode: dict[int, list[tuple[int, int, int]]] = {}
        prefill: list[tuple[int, np.ndarray, np.ndarray]] = []
        for request, (lo, hi, start, end) in enumerate(self._spans):
            complete = (np.arange(start, end) + 1) // ratio
            scored = np.flatnonzero(complete > topk)
            if not scored.size:
                continue
            rows = lo + scored
            if hi - lo == 1:
                bucket = 1 << (end // ratio - 1).bit_length()
                decode.setdefault(bucket, []).append((request, rows[0], end // ratio))
            else:
                prefill.append((request, rows, complete[scored]))
        candidates = [
            [(request, [row], [groups]) for request, row, groups in members]
            for members in decode.values()
        ] + [[(request, list(rows), list(seen))] for request, rows, seen in prefill]
        widths = [
            int(max(max(seen) for _, _, seen in members)) for members in candidates
        ]
        estimate = sum(
            PagedQSAIndexer.workspace_bytes(
                self._geometry, len(members), len(members[0][1]), width
            )
            for members, width in zip(candidates, widths, strict=True)
        )
        # Each QSA layer also scores into its own copy of the [rows, topk] groups.
        estimate += self._spans[-1][1] * topk * _INDEX_BYTES
        bounded = estimate * self._num_qsa_layers > PagedQSAIndexer.LAZY_BUDGET_BYTES
        if bounded:
            logger.info_once("Metal: bounded QSA selection lane active.")
        # A prefill request's row chunks share one gather of its groups; the
        # requests of a split decode bucket each gather their own.
        gathers = []
        for members, width in zip(candidates, widths, strict=True):
            pieces = self._chunks(members, width, bounded)
            if len(members) == 1:
                gathers.append((width, pieces))
            else:
                gathers += [(width, [piece]) for piece in pieces]
        sizes = [
            PagedQSAIndexer.workspace_bytes(
                self._geometry, len(piece), len(piece[0][1]), width
            )
            for width, pieces in gathers
            for piece in pieces
        ]
        batches, pending, index = [], 0, 0
        for width, pieces in gathers:
            chunks = []
            for piece in pieces:
                pending += sizes[index]
                index += 1
                # Evaluate before the next chunk would push the run past the budget.
                evaluate = bounded and (
                    index == len(sizes)
                    or pending + sizes[index] > PagedQSAIndexer.CHUNK_BUDGET_BYTES
                )
                if evaluate:
                    pending = 0
                chunks.append(
                    QSAScoreChunk(
                        rows=_int32([rows for _, rows, _ in piece]),
                        complete=_int32([seen for _, _, seen in piece]),
                        evaluate=evaluate,
                    )
                )
            batches.append(
                QSAScoreBatch(
                    requests=_int32([request for request, _, _ in pieces[0]]),
                    num_groups=width,
                    chunks=tuple(chunks),
                )
            )
        return tuple(batches)

    def _chunks(
        self, members: list[tuple[int, list[int], list[int]]], width: int, bounded: bool
    ) -> list[list[tuple[int, list[int], list[int]]]]:
        """Split a batch so each piece fits the bounded lane's chunk budget."""
        if not bounded:
            return [members]
        budget = PagedQSAIndexer.CHUNK_BUDGET_BYTES
        if len(members) > 1:
            per_request = PagedQSAIndexer.workspace_bytes(self._geometry, 1, 1, width)
            size = max(1, budget // per_request)
            return [members[i : i + size] for i in range(0, len(members), size)]
        ((request, rows, seen),) = members
        per_row = PagedQSAIndexer.workspace_bytes(self._geometry, 1, 1, width)
        key_bytes = PagedQSAIndexer.workspace_bytes(self._geometry, 1, 0, width)
        size = max(1, (budget - key_bytes) // max(per_row - key_bytes, 1))
        return [
            [(request, rows[i : i + size], seen[i : i + size])]
            for i in range(0, len(rows), size)
        ]


class PagedQSAIndexer:
    """One QSA layer's index keys in the attention pages, and its selection."""

    # Bounds the scoring memory reserved before KV sizing.
    SELECTION_WORKSPACE_BYTES = 512 << 20
    # A step stays lazy while every layer's scoring together fits the
    # workspace; otherwise runs of chunks, each run at most half of it, are
    # evaluated in turn.
    LAZY_BUDGET_BYTES = SELECTION_WORKSPACE_BYTES
    CHUNK_BUDGET_BYTES = SELECTION_WORKSPACE_BYTES // 2

    @staticmethod
    def workspace_bytes(
        geometry: QSAIndexerGeometry, requests: int, rows: int, groups: int
    ) -> int:
        """Bytes one scoring batch materializes: its keys, queries and scores.

        Per group a request builds its page and row index, gathers its bf16
        key and casts it to float32; per scored row its index queries are
        normalized, rotated and cast to float32; per scored (row, group) the
        per-head products and their rectified copy are alive with the summed,
        scaled, masked score and its pick index.
        """
        key_bytes = geometry.head_dim * (2 + _SCORE_BYTES) + 2 * _INDEX_BYTES
        query_bytes = 3 * _SCORE_BYTES * geometry.n_heads * geometry.head_dim
        cell_bytes = _SCORE_BYTES * (2 * geometry.n_heads + 4)
        return requests * (
            groups * key_bytes + rows * (query_bytes + groups * cell_bytes)
        )

    def __init__(
        self,
        attention: Any,
        index_cache: QSAIndexerCache,
        cache_idx: int,
        geometry: QSAIndexerGeometry,
    ) -> None:
        self._attention = attention
        self._index_cache = index_cache
        self._cache_idx = cache_idx
        self._geometry = geometry

    def rebind(self, index_cache: QSAIndexerCache, cache_idx: int) -> None:
        self._index_cache = index_cache
        self._cache_idx = cache_idx

    def update(
        self, qk: mx.array, plan: QSAStepPlan, tables: mx.array, block_size: int
    ) -> None:
        """Write the raw keys of open groups and the key of each closed group."""
        geometry, indexer = self._geometry, self._attention.indexer
        ratio, width = geometry.compress_ratio, geometry.head_dim
        rows_per_page = block_size // ratio
        raw_keys = qk[:, geometry.n_heads * width :]
        reused = []
        if plan.read_requests.size:
            reused.append(
                self._index_cache.gather_open(
                    self._cache_idx,
                    tables[plan.read_requests, plan.read_positions // block_size],
                    plan.read_positions % ratio,
                )
            )
        if plan.close_requests.size:
            members = mx.concatenate([raw_keys, *reused])[plan.member_sources]
            pooled = indexer.k_layernorm(
                mx.mean(members.astype(mx.float32), axis=1).astype(raw_keys.dtype)
            )[None, None]
            pooled, _ = self._attention.rotary_emb.apply_rotary(
                pooled, pooled, plan.close_rope_positions
            )
            self._index_cache.write_compressed(
                self._cache_idx,
                pooled[0, 0],
                tables[plan.close_requests, plan.close_positions // block_size],
                (plan.close_positions // ratio) % rows_per_page,
            )
        if plan.write_rows.size:
            # A new open group can reuse the rows just read; write after them.
            self._index_cache.write_open(
                self._cache_idx,
                raw_keys[plan.write_rows],
                tables[plan.write_requests, plan.write_positions // block_size],
                plan.write_positions % ratio,
                after=reused,
            )

    def select(
        self, qk: mx.array, plan: QSAStepPlan, tables: mx.array, block_size: int
    ) -> mx.array:
        """Return each row's ``[block_topk]`` attended groups in the kernel layout."""
        if not plan.score_batches:
            return plan.every_group
        # Item assignment rebinds in place; keep the plan's array for later layers.
        selected = mx.array(plan.every_group)
        pending = None
        for batch in plan.score_batches:
            keys = self._gather_keys(batch, tables, block_size)
            for chunk in batch.chunks:
                picked = self._score(qk, plan, keys, chunk)
                selected[chunk.rows.reshape(-1)] = picked.reshape(
                    -1, self._geometry.block_topk
                )
                if chunk.evaluate:
                    submitted = mx.array(selected)
                    mx.async_eval(submitted)
                    if pending is not None:
                        mx.eval(pending)
                    pending = submitted
        if pending is not None:
            mx.eval(pending)
        return selected

    def _gather_keys(
        self, batch: QSAScoreBatch, tables: mx.array, block_size: int
    ) -> mx.array:
        """Read the batch's ``[requests, num_groups, head_dim]`` keys as float32."""
        rows_per_page = block_size // self._geometry.compress_ratio
        groups = mx.arange(batch.num_groups, dtype=mx.int32)
        return self._index_cache.gather_compressed(
            self._cache_idx,
            tables[batch.requests[:, None], groups // rows_per_page],
            groups % rows_per_page,
        ).astype(mx.float32)

    def _rotated_queries(
        self, qk: mx.array, plan: QSAStepPlan, rows: mx.array
    ) -> mx.array:
        """Normalize and rotate the index query heads of ``rows``.

        Returns ``[requests, n_heads, rows_per_request, head_dim]``.
        """
        geometry = self._geometry
        flat = rows.reshape(-1)
        queries = self._attention.indexer.q_layernorm(
            qk[flat, : geometry.n_heads * geometry.head_dim].reshape(
                -1, geometry.n_heads, geometry.head_dim
            )
        ).transpose(1, 0, 2)[None]
        rotated, _ = self._attention.rotary_emb.apply_rotary(
            queries, queries, plan.row_rope_positions[..., flat]
        )
        return (
            rotated[0]
            .reshape(geometry.n_heads, *rows.shape, geometry.head_dim)
            .transpose(1, 0, 2, 3)
        )

    def _score(
        self, qk: mx.array, plan: QSAStepPlan, keys: mx.array, chunk: QSAScoreChunk
    ) -> mx.array:
        """Pick each of the chunk's rows' ``block_topk`` best complete groups."""
        geometry = self._geometry
        heads = self._rotated_queries(qk, plan, chunk.rows)
        scores = heads.astype(mx.float32) @ keys[:, None].transpose(0, 1, 3, 2)
        scores = mx.sum(mx.maximum(scores, 0), axis=1)
        scores = scores / math.sqrt(geometry.head_dim)
        groups = mx.arange(keys.shape[1], dtype=mx.int32)
        scores = mx.where(groups < chunk.complete[..., None], scores, -mx.inf)
        picked = mx.argpartition(scores, kth=-geometry.block_topk, axis=-1)[
            ..., -geometry.block_topk :
        ].astype(mx.int32)
        return _finalize_groups(picked, chunk.complete)
