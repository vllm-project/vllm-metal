# SPDX-License-Identifier: Apache-2.0
"""Qwen4's QSA indexer: its keys in the attention pages, selection and attention."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
from vllm.config import AttentionConfig, VllmConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

from tests.stub_runner import (
    make_cache_config,
    make_stub_runner,
)
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.caches.qsa_cache import QSAAttentionSpec, QSAIndexerCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.impls.qsa import paged_qsa_attention
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.config import MetalConfig
from vllm_metal.metal import get_ops

# The geometry of mlx-community/Qwen4-35B-A3B-oQ4e-mtp's text config.
QWEN4_ARGS = {
    "model_type": "qwen4_moe_text",
    "full_attention_interval": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "ple_conv_kernel_size": 4,
    "hidden_size": 2048,
    "hc_count": 4,
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}
NUM_LAYERS = 40
BLOCK_SIZE = 1056
KV_PAGE_BYTES = BLOCK_SIZE * 2 * 2 * 256 * 2


@pytest.fixture
def turboquant(monkeypatch):
    def configure(enabled: bool) -> None:
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(mlx_device="gpu", turboquant=enabled),
        )

    configure(False)
    return configure


def _qwen4_runner(max_model_len: int, *, head_dim: int = 256, **arg_overrides):
    model_args = {**QWEN4_ARGS, **arg_overrides}
    plan = build_hybrid_runtime_plan(
        model_args, NUM_LAYERS, (torch.bfloat16, torch.float32)
    )
    return make_stub_runner(
        model_args=model_args,
        is_hybrid=True,
        hybrid_runtime_plan=plan,
        num_layers=NUM_LAYERS,
        num_kv_cache_layers=NUM_LAYERS,
        num_kv_heads=2,
        head_dim=head_dim,
        kv_cache_dtype=mx.bfloat16,
        model_config=SimpleNamespace(
            is_hybrid=True, max_model_len=max_model_len, runner_type="generate"
        ),
        cache_config=make_cache_config(
            block_size=BLOCK_SIZE,
            mamba_block_size=max_model_len,
            mamba_page_size_padded=KV_PAGE_BYTES,
            enable_prefix_caching=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, disable_hybrid_kv_cache_manager=False
        ),
    )


def _scheduler_groups(runner):
    engine_config = SimpleNamespace(
        cache_config=runner.cache_config,
        scheduler_config=runner.scheduler_config,
        kv_transfer_config=None,
        speculative_config=None,
        attention_config=AttentionConfig(),
    )
    return get_kv_cache_groups(engine_config, runner.get_kv_cache_layer_configs())


class TestQSAPages:
    def test_past_the_dense_bound_every_attention_page_grows_by_its_index_rows(
        self, turboquant
    ) -> None:
        # 264 compressed rows and 4 open-group rows of 128 bf16.
        expected_page = KV_PAGE_BYTES + (264 + 4) * 128 * 2

        dense_groups = _scheduler_groups(_qwen4_runner(2051))
        qsa_groups = _scheduler_groups(_qwen4_runner(2052))

        dense_attention, qsa_attention = (
            [
                spec
                for group in groups
                for name, spec in group.kv_cache_specs.items()
                if name.endswith("self_attn")
            ]
            for groups in (dense_groups, qsa_groups)
        )
        assert len(qsa_attention) == 10
        assert not any(isinstance(spec, QSAAttentionSpec) for spec in dense_attention)
        assert all(isinstance(spec, QSAAttentionSpec) for spec in qsa_attention)
        assert len(qsa_groups) == len(dense_groups)
        assert {
            spec.page_size_bytes
            for group in qsa_groups
            for spec in group.kv_cache_specs.values()
        } == {expected_page}

    @pytest.mark.parametrize(
        ("use_turboquant", "overrides", "dense_bound", "expected"),
        [
            (
                True,
                {},
                2051,
                "TurboQuant is not supported for Qwen4 sparse attention. Disable "
                "`turboquant` in --additional-config or pass --max-model-len 2051 "
                "or less.",
            ),
            (
                False,
                {"head_dim": 80},
                2051,
                "Qwen4 sparse attention does not support head_dim=80; supported "
                "head_dim values: 64, 96, 128, 192, 256, 512. Pass --max-model-len "
                "2051 or less.",
            ),
            (
                False,
                {"indexer_compress_ratio": 64},
                2111,
                "Qwen4 sparse attention does not support block_size=1056: it is not "
                "a multiple of indexer_compress_ratio=64. Pass --max-model-len 2111 "
                "or less.",
            ),
        ],
        ids=["turboquant", "head_dim", "compress_ratio"],
    )
    def test_unservable_index_rows_reject_only_past_the_dense_bound(
        self,
        turboquant,
        use_turboquant: bool,
        overrides: dict,
        dense_bound: int,
        expected: str,
    ) -> None:
        turboquant(use_turboquant)
        dense = _qwen4_runner(dense_bound, **overrides)
        sparse = _qwen4_runner(dense_bound + 1, **overrides)

        dense_specs = dense.get_kv_cache_layer_configs()
        with pytest.raises(NotImplementedError) as excinfo:
            sparse.get_kv_cache_layer_configs()

        assert not isinstance(dense_specs["layers.3.self_attn"].spec, QSAAttentionSpec)
        assert str(excinfo.value) == expected

    def test_index_rows_round_trip_beside_kv_rows(self) -> None:
        spec = QSAAttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
            compress_ratio=4,
            index_head_dim=32,
        )
        vllm_config = VllmConfig()
        record_kv_cache_layout(vllm_config.cache_config, KV_CACHE_LAYOUT)
        group = KVCacheGroup.from_layers(
            {"layers.0.self_attn": FullAttentionManager.layer_config(spec)}
        )
        config = get_kv_cache_config_from_groups(vllm_config, [group], num_blocks=6)
        config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
        storage = KVCacheStorage(config)
        kv_cache = MetalPagedKVCache.from_upstream(storage, ["layers.0.self_attn"])
        index_cache = QSAIndexerCache.from_upstream(storage, ["layers.0.self_attn"])
        mx.random.seed(0)
        keys = mx.random.normal((128, 2, 64)).astype(mx.float16)
        values = mx.random.normal((128, 2, 64)).astype(mx.float16)
        kv_slots = mx.concatenate([mx.arange(3 * 64, 4 * 64), mx.arange(64, 2 * 64)])
        compressed = mx.random.normal((32, 32)).astype(mx.float16)
        compressed_blocks = mx.repeat(mx.array([3, 1], dtype=mx.int32), 16)
        open_rows = mx.random.normal((4, 32)).astype(mx.float16)
        blocks = mx.array([3, 1])[:, None]

        key_cache, value_cache = get_ops().reshape_and_cache(
            keys,
            values,
            kv_cache.key_caches[0],
            kv_cache.value_caches[0],
            kv_slots.astype(mx.int64),
        )
        kv_cache.replace_layer_cache(0, key_cache, value_cache)
        index_cache.write_compressed(
            0, compressed, compressed_blocks, mx.tile(mx.arange(16), 2)
        )
        index_cache.write_open(0, open_rows, mx.full((4,), 3), mx.arange(4))

        read_keys = kv_cache.key_caches[0][mx.array([3, 1])].reshape(128, 2, 64)
        read_values = kv_cache.value_caches[0][mx.array([3, 1])].reshape(128, 2, 64)
        read_compressed = index_cache.gather_compressed(
            0, blocks, mx.arange(16)[None]
        ).reshape(32, 32)
        read_open = index_cache.gather_open(0, mx.array([3]), mx.arange(4))
        assert mx.array_equal(read_keys, keys)
        assert mx.array_equal(read_values, values)
        assert mx.array_equal(read_compressed, compressed)
        assert mx.array_equal(read_open, open_rows)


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
