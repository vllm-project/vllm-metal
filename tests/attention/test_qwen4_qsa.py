# SPDX-License-Identifier: Apache-2.0
"""Qwen4's QSA indexer: its keys in the attention pages, selection and attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import accumulate
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx_vlm.models.qwen4_exp.language import QSAKVCache
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
from vllm.config import AttentionConfig, VllmConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup

from tests.attention.test_qwen4_hybrid import (
    _PagedQwen4Steps,
    _randomize,
    _tiny_qwen4_language_model,
)
from tests.stub_runner import (
    initialize_hybrid_runtime,
    make_cache_config,
    make_stub_runner,
)
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.caches.qsa_cache import QSAAttentionSpec, QSAIndexerCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qsa import (
    QSAPagedAttentionWrapper,
    _mma_tile_kv,
    _pick_heads_per_tg,
    _sparse_attention_kernel,
    _use_mma_kernel,
    paged_qsa_attention,
)
from vllm_metal.attention.impls.qsa_indexer import PagedQSAIndexer, QSAStepPlan
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.config import MetalConfig
from vllm_metal.metal import get_ops
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE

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
# The tiny models' indexer: 4 complete groups before scoring, and a head count
# that differs from the compress ratio.
TINY_INDEXER = {"indexer_n_heads": 8, "indexer_head_dim": 128, "indexer_budget": 16}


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
        ("max_model_len", "workspace"), [(2051, 0), (2052, 512 << 20)]
    )
    def test_selection_workspace_is_reserved_only_with_index_rows(
        self, turboquant, max_model_len: int, workspace: int
    ) -> None:
        runner = _qwen4_runner(max_model_len)

        assert runner.qsa_selection_workspace_bytes == workspace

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


class _SelectionHarness:
    """Run the paged indexer and mlx-vlm's on the same projected rows.

    Each request has a block id per position range and its own mlx-vlm
    ``QSAKVCache``; the paged indexer reads and writes vLLM-placed pages.
    """

    BLOCK = 16
    KV_HEADS = 2

    def __init__(self, *, zero_index_keys: bool = False) -> None:
        mx.random.seed(0)
        model = _tiny_qwen4_language_model(**TINY_INDEXER)
        _randomize(model)
        model.set_dtype(mx.bfloat16)
        self.attention = model.model.layers[3].self_attn
        self.geometry = build_hybrid_runtime_plan(
            asdict(model.args), 8, (torch.bfloat16, torch.float32)
        ).qsa_indexer
        spec = QSAAttentionSpec(
            block_size=self.BLOCK,
            num_kv_heads=self.KV_HEADS,
            head_size=model.args.head_dim,
            dtype=torch.bfloat16,
            compress_ratio=self.geometry.compress_ratio,
            index_head_dim=self.geometry.head_dim,
        )
        vllm_config = VllmConfig()
        record_kv_cache_layout(vllm_config.cache_config, KV_CACHE_LAYOUT)
        group = KVCacheGroup.from_layers(
            {"layers.3.self_attn": FullAttentionManager.layer_config(spec)}
        )
        config = get_kv_cache_config_from_groups(vllm_config, [group], num_blocks=24)
        config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
        self.storage = KVCacheStorage(config)
        self.index_cache = QSAIndexerCache.from_upstream(
            self.storage, ["layers.3.self_attn"]
        )
        self.indexer = PagedQSAIndexer(
            self.attention, self.index_cache, 0, self.geometry
        )
        self.width = (self.geometry.n_heads + 1) * self.geometry.head_dim
        self.zero_index_keys = zero_index_keys
        self.references = {}

    def fill_pages_with_nan(self) -> None:
        """Leave NaN in every index row, as stale bytes of a reused block."""
        # Four compressed rows (16 / ratio) and four open-group rows per page.
        blocks = mx.repeat(mx.arange(24, dtype=mx.int32), 4)
        rows = mx.tile(mx.arange(4, dtype=mx.int32), 24)
        nan = mx.full((blocks.size, self.geometry.head_dim), mx.nan, mx.bfloat16)
        self.index_cache.write_compressed(0, nan, blocks, rows)
        self.index_cache.write_open(0, nan, blocks, rows)

    def step(self, requests):
        """Run one step of ``(name, start, end, blocks)``; return both selections."""
        qk = mx.random.normal(
            (sum(end - start for _, start, end, _ in requests), self.width)
        )
        if self.zero_index_keys:
            qk = mx.zeros_like(qk)
        qk = qk.astype(mx.bfloat16)
        cu_seqlens = list(
            accumulate((end - start for _, start, end, _ in requests), initial=0)
        )
        ctx = PagedAttentionContext(
            slot_mapping=[],
            context_lens=[end for _, _, end, _ in requests],
            offsets=[start for _, start, _, _ in requests],
            cu_seqlens=cu_seqlens,
        )
        width = max(len(blocks) for *_, blocks in requests)
        tables = mx.array(
            [blocks + [0] * (width - len(blocks)) for *_, blocks in requests],
            dtype=mx.int32,
        )
        plan = QSAStepPlan.for_context(ctx, self.geometry, 1)
        self.indexer.update(qk, plan, tables, self.BLOCK)
        paged = np.array(self.indexer.select(qk, plan, tables, self.BLOCK))
        reference = []
        for (name, start, end, _), lo in zip(requests, cu_seqlens[:-1], strict=True):
            cache = self.references.setdefault(name, QSAKVCache())
            if start == 0:
                cache = self.references[name] = QSAKVCache()
            rows = qk[None, lo : lo + end - start]
            positions = mx.broadcast_to(
                mx.arange(start, end, dtype=mx.int32)[None, None], (3, 1, end - start)
            )
            selection = self.attention.indexer.select_from_projected(
                rows, cache, positions
            )
            zeros = mx.zeros((1, self.KV_HEADS, end - start, 1), dtype=mx.bfloat16)
            cache.update_and_fetch(zeros, zeros)
            complete = (np.arange(start, end) + 1) // self.geometry.compress_ratio
            if selection is None:
                groups = np.zeros((end - start, 0), dtype=np.int32)
            else:
                groups = np.sort(np.array(selection.selected_blocks[0]), axis=-1)
            reference.append((complete, groups))
        return paged, reference

    def assert_rows_match(self, paged, reference) -> int:
        """Assert each row mlx-vlm selected for picks its groups in its layout.

        mlx-vlm selects for every prefill row and for decode rows past
        ``block_topk`` groups; return how many compared rows were past it.
        """
        row, scored = 0, 0
        for complete, groups in reference:
            for i, seen in enumerate(complete):
                if groups.shape[1]:
                    np.testing.assert_array_equal(paged[row + i], groups[i])
                    scored += int(seen > self.geometry.block_topk)
            row += len(complete)
        return scored


@dataclass(frozen=True)
class _SelectionCase:
    """Steps of ``(request, start, end)`` and how many rows mlx-vlm scores."""

    name: str
    blocks: dict[str, list[int]]
    steps: tuple[tuple[tuple[str, int, int], ...], ...]
    scored_rows: int
    zero_index_keys: bool = False
    fill_nan: bool = False


def _decode(request: str, start: int, stop: int):
    return tuple(((request, p, p + 1),) for p in range(start, stop))


SELECTION_CASES = (
    # 7/6/9 ends mid-group twice; position 12 reuses the open row of 4.
    _SelectionCase(
        name="chunks-ending-mid-group",
        blocks={"a": [5, 2, 9, 4]},
        steps=((("a", 0, 7),), (("a", 7, 13),), (("a", 13, 22),))
        + _decode("a", 22, 40),
        scored_rows=40 - 19,
    ),
    # b and a share a decode bucket, the narrower one first; c has its own.
    _SelectionCase(
        name="interleaved-decode-buckets",
        blocks={"b": [2, 4, 6, 8, 10], "a": [1, 3, 5, 7, 9, 11, 13], "c": [12, 14]},
        steps=((("b", 0, 70),), (("a", 0, 100),), (("c", 0, 30),))
        + tuple(
            (("b", 70 + k, 71 + k), ("a", 100 + k, 101 + k), ("c", 30 + k, 31 + k))
            for k in range(5)
        ),
        scored_rows=(100 - 19) + (70 - 19) + (30 - 19) + 3 * 5,
    ),
    _SelectionCase(
        name="reused-blocks-full-of-nan",
        blocks={"a": [3, 7]},
        steps=((("a", 0, 9),), (("a", 9, 30),), (("a", 30, 31),), (("a", 31, 32),)),
        scored_rows=32 - 19,
        fill_nan=True,
    ),
    _SelectionCase(
        name="tied-scores",
        blocks={"a": [4, 8]},
        steps=((("a", 0, 26),), (("a", 26, 27),), (("a", 27, 28),)),
        scored_rows=28 - 19,
        zero_index_keys=True,
    ),
)


class TestQSASelection:
    @pytest.mark.parametrize("bounded", [False, True], ids=["lazy", "bounded"])
    @pytest.mark.parametrize("case", SELECTION_CASES, ids=lambda case: case.name)
    def test_paged_selection_matches_mlx_vlm(
        self, monkeypatch, case: _SelectionCase, bounded: bool
    ) -> None:
        if bounded:
            # Every scored request and row gets its own evaluated chunk.
            monkeypatch.setattr(PagedQSAIndexer, "LAZY_BUDGET_BYTES", 0)
            monkeypatch.setattr(PagedQSAIndexer, "CHUNK_BUDGET_BYTES", 0)
        harness = _SelectionHarness(zero_index_keys=case.zero_index_keys)
        if case.fill_nan:
            harness.fill_pages_with_nan()

        results = [
            harness.step(
                [(name, start, end, case.blocks[name]) for name, start, end in step]
            )
            for step in case.steps
        ]

        scored = sum(harness.assert_rows_match(*result) for result in results)
        assert scored == case.scored_rows


def _bind_kv_pages(dtype: torch.dtype, *, block_size: int, num_blocks: int):
    # Remapping a page must work even if its indexer padding breaks alignment.
    spec = QSAAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=256,
        dtype=dtype,
        compress_ratio=4,
        index_head_dim=129,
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
    storage = KVCacheStorage(config)
    # Leave unused slots, pages and the indexer region filled with NaNs.
    storage.scatter_rows(
        [mx.full(page.shape, 0xFF, dtype=mx.uint8) for page in storage.pages],
        list(range(num_blocks)),
    )
    return MetalPagedKVCache.from_upstream(storage, ["layers.3.self_attn"])


class TestQSASparseAttention:
    # (context length, scheduler blocks) for a decode request and a prefill one.
    REQUESTS = ((3001, [5, 2, 7]), (2202, [1, 8, 0]))
    # Decode rows with tails 1, 0, 3, 2, then prefill rows across the bound.
    ROWS = ((0, 3000), (0, 2999), (0, 2998), (0, 2997)) + tuple(
        (1, p) for p in range(1600, 2202)
    )

    def _launch(self, dtype: mx.Dtype, *, decode: bool = False):
        # 32 rows already reach the MMA threshold for prefill.
        rows = self.ROWS[:32] if decode else self.ROWS
        mx.random.seed(3)
        kv_cache = _bind_kv_pages(
            MLX_TO_TORCH_DTYPE[dtype],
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
        query_ends = mx.array([p + 1 for _, p in rows], dtype=mx.int32)
        complete = query_ends // 4
        picks = mx.stack(
            [
                mx.random.permutation(max(int(c), 512))[:512].astype(mx.int32)
                if c > 512
                else mx.arange(512, dtype=mx.int32)
                for c in complete.tolist()
            ]
        )
        selected = mx.sort(mx.where(picks < complete[:, None], picks, -1), axis=-1)
        queries = mx.random.normal((len(rows), 16, 256)).astype(dtype)
        row_requests = mx.array([r for r, _ in rows], dtype=mx.int32)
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
            num_decode_tokens=len(rows) if decode else 4,
        )
        return out, contexts, queries, selected, query_ends, row_requests

    def test_head_pairing(self) -> None:
        assert _pick_heads_per_tg((3, 16, 256), kv_heads=2, num_decode_tokens=0) == 2
        assert _pick_heads_per_tg((3, 16, 256), kv_heads=2, num_decode_tokens=1) == 2
        assert _pick_heads_per_tg((3, 16, 256), kv_heads=2, num_decode_tokens=3) == 1
        assert _pick_heads_per_tg((3, 6, 256), kv_heads=2, num_decode_tokens=0) == 1
        assert _pick_heads_per_tg((3, 16, 512), kv_heads=2, num_decode_tokens=0) == 1

    def test_mma_admission(self) -> None:
        assert _use_mma_kernel(mx.zeros((32, 8, 512), mx.float16), kv_heads=2)
        assert not _use_mma_kernel(mx.zeros((31, 16, 256), mx.bfloat16), kv_heads=2)
        assert not _use_mma_kernel(mx.zeros((64, 4, 256), mx.bfloat16), kv_heads=2)
        assert _mma_tile_kv(256) == 16
        assert _mma_tile_kv(512) == 8

    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    @pytest.mark.parametrize("decode", [False, True])
    def test_rows_match_mlx_vlm_kernel(self, dtype: mx.Dtype, decode: bool) -> None:
        # Only the MMA entry is warm, so a vector launch misses the cache.
        _sparse_attention_kernel.cache_clear()
        _sparse_attention_kernel(mma=True)
        out, contexts, queries, selected, query_ends, row_requests = self._launch(
            dtype, decode=decode
        )
        assert bool(_sparse_attention_kernel.cache_info().hits) == (not decode)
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

        ref = mx.concatenate(expected)
        if decode:
            assert mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16))
        else:
            atol = 2e-3 if dtype == mx.bfloat16 else 5e-4
            assert mx.allclose(out, ref, rtol=0, atol=atol)

    def test_mma_small_logit_gap(self) -> None:
        # Logits 16 and 16 + 2^-16 with values -1 and +1 give tanh(2^-17).
        q = mx.ones((32, 16, 256), mx.float16)
        k = mx.zeros((1, 2, 2, 256), q.dtype)
        k[..., 0] = 256
        k[:, 1, :, 64] = 2**-12
        v = mx.ones_like(k)
        v[:, 0] = -1
        out = paged_qsa_attention(
            q,
            k,
            v,
            mx.zeros((1, 1), mx.int32),
            mx.zeros((32,), mx.int32),
            mx.full((32, 1), -1, mx.int32),
            mx.full((32,), 2, mx.int32),
            scale=1 / 16,
            group_size=4,
            num_decode_tokens=0,
        )
        expected = np.float16(np.tanh(2**-17))
        np.testing.assert_allclose(
            np.asarray(out), expected, atol=np.spacing(expected), rtol=0
        )

    @pytest.mark.parametrize(
        "dtype,atol", [(mx.float32, 2e-5), (mx.float16, 5e-4), (mx.bfloat16, 2e-3)]
    )
    def test_rows_match_float64_attention(self, dtype: mx.Dtype, atol: float) -> None:
        out, contexts, queries, selected, query_ends, row_requests = self._launch(dtype)

        def fp64(x: mx.array) -> np.ndarray:
            return np.asarray(x.astype(mx.float32), dtype=np.float64)

        kv = [(fp64(k), fp64(v)) for k, v in contexts]
        expected = []
        for query, request, end, groups in zip(
            fp64(queries).reshape(-1, 2, 8, 256),
            row_requests.tolist(),
            query_ends.tolist(),
            np.asarray(selected),
            strict=True,
        ):
            keys, values = kv[request]
            tail = np.arange(end // 4 * 4, end)
            picked = (groups[groups >= 0, None] * 4 + np.arange(4)).reshape(-1)
            tokens = np.concatenate([picked[picked < end], tail])
            scores = np.einsum("hgd,thd->hgt", query, keys[tokens]) / 16.0
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            weights /= weights.sum(-1, keepdims=True)
            expected.append(
                np.einsum("hgt,thd->hgd", weights, values[tokens]).reshape(16, 256)
            )

        np.testing.assert_allclose(fp64(out), np.stack(expected), rtol=0, atol=atol)


class TestQSAPagedRuntime:
    @pytest.mark.parametrize(
        "zero_index_keys", [True, False], ids=["tied-scores", "random-scores"]
    )
    def test_requests_match_mlx_vlm_across_chunks_reuse_and_preemption(
        self, zero_index_keys: bool
    ) -> None:
        # At this seed random scores sit at least 0.7% from every top-k cut-off,
        # well past the paged and reference runs' rounding.
        mx.random.seed(8007)
        reference_lm = _tiny_qwen4_language_model(**TINY_INDEXER)
        _randomize(reference_lm)
        # Every index score ties at zero, so both sides keep the newest groups
        # whatever rounding the projections before the indexer leave.
        for layer in reference_lm.model.layers:
            if zero_index_keys and not layer.is_linear:
                proj = layer.self_attn.indexer.index_qk_proj
                proj.weight = mx.zeros_like(proj.weight)
        paged_lm = _tiny_qwen4_language_model(**TINY_INDEXER)
        paged_lm.update(reference_lm.parameters())
        args = paged_lm.args
        plan = build_hybrid_runtime_plan(
            asdict(args), 8, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(
            runtime,
            160,
            block_size=16,
            num_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            qsa_pages=True,
        )
        patched = runtime.patch_model(paged_lm)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        # Block sets: a, b, d and d's after preemption; c inherits a's.
        owners = ("a", "b", "d", "d2")
        kv_blocks = {
            req: [[4 * (4 * g + r) + i for i in range(4)] for g in range(num_kv_groups)]
            for r, req in enumerate(owners)
        }
        kv_blocks["c"] = kv_blocks["a"]
        state_blocks = {
            req: [120 + r * num_state_groups + g for g in range(num_state_groups)]
            for r, req in enumerate((*owners, "c"))
        }
        tokens = {
            req: list(range(9 + 60 * r, 69 + 60 * r))
            for r, req in enumerate(("a", "b", "c", "d"))
        }
        seen = dict.fromkeys(tokens, 0)

        def segments(*lengths: tuple[str, int]):
            parts = []
            for req, n in lengths:
                parts.append(tokens[req][seen[req] : seen[req] + n])
                seen[req] += n
            return tuple(req for req, _ in lengths), tuple(parts)

        steps = _PagedQwen4Steps(
            reference_lm,
            paged_lm,
            runtime,
            kv_blocks=kv_blocks,
            state_blocks=state_blocks,
            block_size=16,
        )
        results = []
        # a ends mid-group twice, crosses the bound and is absent once; b then
        # sends a chunk wholly past the bound.
        for lengths, num_decode in [
            ((("a", 7), ("b", 13)), 0),
            ((("a", 15), ("b", 10)), 0),
            *[((("a", 1), ("b", 1)), 2)] * 3,
            ((("b", 1),), 1),
            ((("a", 1), ("b", 9)), 1),
            *[((("a", 1), ("b", 1)), 2)] * 2,
        ]:
            results += steps.run(*segments(*lengths), num_decode)
        runtime.release_requests({"a"})
        stale = sorted({block for group in kv_blocks["a"] for block in group})
        runtime.storage.scatter_rows(
            [
                mx.full((len(stale), page.shape[1]), 0xFF, dtype=mx.uint8)
                for page in runtime.storage.pages
            ],
            stale,
        )
        # c prefills on a's NaN-filled blocks; d is preempted before the bound
        # and starts over on new blocks.
        for lengths, num_decode in [
            ((("b", 1), ("c", 21)), 1),
            *[((("b", 1), ("c", 1)), 2)] * 2,
            ((("d", 10),), 0),
        ]:
            results += steps.run(*segments(*lengths), num_decode)
        steps.restart("d")
        runtime.release_requests({"d"})
        seen["d"] = 0
        steps.kv_blocks["d"] = kv_blocks["d2"]
        steps.state_blocks["d"] = state_blocks["d2"]
        for lengths, num_decode in [
            ((("b", 1), ("c", 1), ("d", 22)), 2),
            *[((("b", 1), ("c", 1), ("d", 1)), 3)] * 2,
        ]:
            results += steps.run(*segments(*lengths), num_decode)

        assert patched == 9
        assert [type(paged_lm.model.layers[i].self_attn) for i in (3, 7)] == [
            QSAPagedAttentionWrapper
        ] * 2
        for want, got in results:
            np.testing.assert_allclose(got, want, atol=2e-3)
