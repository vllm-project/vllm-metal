# SPDX-License-Identifier: Apache-2.0
"""Qwen4's QSA indexer: its keys in the attention pages, selection and attention."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import torch
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
from vllm.config import VllmConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.impls.qsa import paged_qsa_attention
from vllm_metal.metal import get_ops

BLOCK_SIZE = 1056


def _bind_kv_pages(dtype: torch.dtype, *, block_size: int, num_blocks: int):
    """Bind one Qwen4-geometry attention layer's K/V on vLLM's placement.

    Each page carries 268 rows of 128 values past its K/V, as QSA pages do.
    """
    item = torch.finfo(dtype).bits // 8
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=256,
        dtype=dtype,
        page_size_padded=block_size * 2 * 2 * 256 * item
        + (block_size // 4 + 4) * 128 * item,
    )
    vllm_config = VllmConfig()
    record_kv_cache_layout(vllm_config.cache_config, KV_CACHE_LAYOUT)
    group = KVCacheGroup.from_layers(
        {"layers.3.self_attn": FullAttentionManager.layer_config(spec)}
    )
    config = get_kv_cache_config_from_groups(
        vllm_config, [group], num_blocks=num_blocks
    )
    config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
    return MetalPagedKVCache.from_upstream(
        KVCacheStorage(config), ["layers.3.self_attn"]
    )


class TestQSASparseAttention:
    # (context length, scheduler blocks) for a decode request and a prefill one.
    REQUESTS = ((3001, [5, 2, 7]), (2202, [1, 8, 0]))
    # Decode rows with tails 1, 0, 3, 2, then prefill rows across the bound.
    ROWS = ((0, 3000), (0, 2999), (0, 2998), (0, 2997)) + tuple(
        (1, p) for p in range(1600, 2202)
    )

    def _launch(self, dtype: mx.Dtype):
        mx.random.seed(3)
        kv_cache = _bind_kv_pages(
            {mx.bfloat16: torch.bfloat16, mx.float32: torch.float32}[dtype],
            block_size=BLOCK_SIZE,
            num_blocks=9,
        )
        keys_cache, values_cache = kv_cache.key_caches[0], kv_cache.value_caches[0]
        contexts = []
        for length, blocks in self.REQUESTS:
            keys = mx.random.normal((length, 2, 256)).astype(dtype)
            values = mx.random.normal((length, 2, 256)).astype(dtype)
            slots = mx.array(
                [
                    blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE
                    for p in range(length)
                ],
                dtype=mx.int64,
            )
            keys_cache, values_cache = get_ops().reshape_and_cache(
                keys, values, keys_cache, values_cache, slots
            )
            contexts.append((keys, values))
        complete = mx.array([(p + 1) // 4 for _, p in self.ROWS], dtype=mx.int32)
        picks = mx.stack(
            [
                mx.random.permutation(max(int(c), 512))[:512].astype(mx.int32)
                if c > 512
                else mx.arange(512, dtype=mx.int32)
                for c in complete.tolist()
            ]
        )
        selected = mx.sort(mx.where(picks < complete[:, None], picks, -1), axis=-1)
        queries = mx.random.normal((len(self.ROWS), 16, 256)).astype(dtype)
        query_ends = mx.array([p + 1 for _, p in self.ROWS], dtype=mx.int32)
        row_requests = mx.array([r for r, _ in self.ROWS], dtype=mx.int32)
        out = paged_qsa_attention(
            queries,
            keys_cache,
            values_cache,
            mx.array([blocks for _, blocks in self.REQUESTS], dtype=mx.int32),
            row_requests,
            selected,
            query_ends,
            scale=256**-0.5,
            group_size=4,
        )
        return out, contexts, queries, selected, query_ends, row_requests

    def test_bf16_rows_equal_mlx_vlm_kernel_bit_for_bit(self) -> None:
        out, contexts, queries, selected, query_ends, row_requests = self._launch(
            mx.bfloat16
        )
        expected = []
        for request, (keys, values) in enumerate(contexts):
            rows = mx.array(np.flatnonzero(np.array(row_requests) == request))
            expected.append(
                qsa_sparse_attention(
                    queries[rows].transpose(1, 0, 2)[None],
                    keys.transpose(1, 0, 2)[None],
                    values.transpose(1, 0, 2)[None],
                    selected[rows][None],
                    query_ends[rows][None],
                    scale=256**-0.5,
                    block_size=4,
                    allow_sparse_decode=True,
                )[0].transpose(1, 0, 2)
            )

        assert mx.array_equal(out, mx.concatenate(expected))

    def test_f32_rows_match_float64_attention(self) -> None:
        out, contexts, queries, selected, query_ends, row_requests = self._launch(
            mx.float32
        )
        expected = []
        for row, (request, end, groups) in enumerate(
            zip(
                np.array(row_requests),
                np.array(query_ends),
                np.array(selected),
                strict=True,
            )
        ):
            keys, values = (np.array(t, dtype=np.float64) for t in contexts[request])
            tail = np.arange(end // 4 * 4, end)
            picked = (groups[groups >= 0, None] * 4 + np.arange(4)).reshape(-1)
            tokens = np.concatenate([picked[picked < end], tail])
            query = np.array(queries[row], dtype=np.float64).reshape(2, 8, 256)
            scores = np.einsum("hgd,thd->hgt", query, keys[tokens]) / 16.0
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            weights /= weights.sum(-1, keepdims=True)
            expected.append(
                np.einsum("hgt,thd->hgd", weights, values[tokens]).reshape(16, 256)
            )

        np.testing.assert_allclose(np.array(out), np.stack(expected), atol=2e-5)
