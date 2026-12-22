# SPDX-License-Identifier: Apache-2.0
"""Tests for per-layer KV cache shape support."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import pytest
import torch
from mlx_lm.models.olmo3 import ModelArgs as Olmo3Args
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
    plan_kv_cache,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.request import Request

from tests.stub_runner import (
    make_bailing_hybrid_plan,
    make_gemma4_mixed_attention_runner,
    make_stub_runner,
)
from vllm_metal.attention.block_tables import build_block_tables
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.impls.sdpa_wrapper import SDPAPagedAttentionWrapper
from vllm_metal.attention.runtime.sdpa import (
    SDPAPagedAttentionRuntime,
)
from vllm_metal.config import MetalConfig
from vllm_metal.metal import get_ops
from vllm_metal.v1.cache_policy import WorkerCachePlanner
from vllm_metal.v1.kv_offload.connector import validate_metal_support
from vllm_metal.v1.model_adapter import DefaultModelAdapter


def vllm_config_for_kv_grouping() -> VllmConfig:
    vllm_config = VllmConfig()
    # The engine core resolves the layout before grouping; mirror that here.
    record_kv_cache_layout(vllm_config.cache_config, KV_CACHE_LAYOUT)
    return vllm_config


def _make_uniform_olmo3_runner(*, disable_hybrid_manager: bool = False):
    args = asdict(
        Olmo3Args(
            model_type="olmo3",
            hidden_size=128,
            num_hidden_layers=8,
            intermediate_size=256,
            num_attention_heads=2,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=512,
            sliding_window=64,
            rope_theta=500000,
        )
    )
    adapter = DefaultModelAdapter()
    config = vllm_config_for_kv_grouping()
    config.model_config = SimpleNamespace(
        max_model_len=512,
        original_max_model_len=512,
        supports_kv_cache_grouping=False,
    )
    config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hybrid_manager
    config.scheduler_config.max_num_batched_tokens = 16
    config.cache_config.block_size = 16
    runner = make_stub_runner(
        model_args=args,
        num_layers=8,
        num_kv_cache_layers=8,
        num_kv_heads=2,
        head_dim=64,
        kv_cache_dtype=mx.bfloat16,
        vllm_config=config,
        cache_config=config.cache_config,
        scheduler_config=config.scheduler_config,
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=object()) for _ in range(8)]
        ),
        sliding_window_per_layer=adapter.build_sliding_window_per_layer(args, 8),
    )
    return adapter, args, runner


@pytest.mark.parametrize("is_hybrid", [False, True])
def test_windowed_mla_layers_keep_full_attention_manager(monkeypatch, is_hybrid):
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config", lambda: MetalConfig(mlx_device="gpu")
    )
    runner = make_stub_runner(
        model_args={"kv_lora_rank": 512, "qk_rope_head_dim": 64},
        is_hybrid=is_hybrid,
        num_layers=2,
        num_kv_heads=1,
        head_dim=576,
        kv_cache_dtype=mx.float16,
        sliding_window_per_layer=[64, 64],
        hybrid_runtime_plan=make_bailing_hybrid_plan(2) if is_hybrid else None,
    )

    configs = runner.get_kv_cache_layer_configs()
    attention = [
        layer for layer in configs.values() if isinstance(layer.spec, MLAAttentionSpec)
    ]
    assert len(attention) == (1 if is_hybrid else 2)
    assert all(layer.manager_cls is FullAttentionManager for layer in attention)


def test_uniform_olmo3_geometry_uses_window_groups(monkeypatch) -> None:
    adapter, args, runner = _make_uniform_olmo3_runner()
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config", lambda: MetalConfig(mlx_device="gpu")
    )
    assert (
        adapter.build_per_layer_kv_shapes(
            args, num_layers=8, num_kv_heads=2, head_dim=64
        )
        is None
    )
    specs = runner.get_kv_cache_layer_configs()
    assert sum(spec.manager_cls is SlidingWindowManager for spec in specs.values()) == 6
    assert sum(spec.manager_cls is FullAttentionManager for spec in specs.values()) == 2
    assert runner.scheduler_memory_reporting_mode() == "paged_attention_layout_budget"
    budget = runner.get_cache_block_size_bytes() * 64
    grouped = plan_kv_cache(
        runner.vllm_config,
        [specs],
        [budget],
        get_global_kv_cache_groups(runner.vllm_config, [specs]),
    )[1][0]
    grouped.kv_cache_layout = runner.cache_config.kv_cache_layout
    assert runner.paged_attention_runtime is None
    runner.initialize_kv_cache(grouped)
    backend = runner.paged_attention_runtime
    assert isinstance(backend, SDPAPagedAttentionRuntime)
    assert len(grouped.kv_cache_groups) == 4
    assert len({backend.kv_cache.group_index_for_layer(i) for i in range(8)}) == 4
    assert backend.kv_cache.sliding_window_per_layer == [64, 64, 64, -1] * 2
    assert grouped.kv_cache_tensors[0].size <= budget
    assert all(
        isinstance(layer.self_attn, SDPAPagedAttentionWrapper)
        for layer in runner.model.layers
    )


def test_uniform_olmo3_respects_disabled_hybrid_manager(monkeypatch) -> None:
    _, _, runner = _make_uniform_olmo3_runner(disable_hybrid_manager=True)
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config", lambda: MetalConfig(mlx_device="gpu")
    )
    specs = runner.get_kv_cache_layer_configs()

    assert all(spec.manager_cls is FullAttentionManager for spec in specs.values())
    assert runner.scheduler_memory_reporting_mode() == "paged_attention_layout_budget"


def test_uniform_olmo3_window_groups_release_old_blocks(monkeypatch) -> None:
    _, _, runner = _make_uniform_olmo3_runner()
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config", lambda: MetalConfig(mlx_device="gpu")
    )
    specs = runner.get_kv_cache_layer_configs()
    budget = runner.get_cache_block_size_bytes() * 64
    grouped = plan_kv_cache(
        runner.vllm_config,
        [specs],
        [budget],
        get_global_kv_cache_groups(runner.vllm_config, [specs]),
    )[1][0]
    grouped.kv_cache_layout = runner.cache_config.kv_cache_layout
    manager = KVCacheManager(
        grouped,
        max_model_len=512,
        scheduler_block_size=16,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    free_before = manager.block_pool.get_num_free_blocks()
    request = Request("windowed", list(range(512)), SamplingParams(max_tokens=1), None)
    for _ in range(32):
        assert manager.allocate_slots(request, 16) is not None
        request.num_computed_tokens += 16
    for group, blocks in zip(
        grouped.kv_cache_groups,
        manager.get_blocks(request.request_id).blocks,
        strict=True,
    ):
        resident = sum(not block.is_null for block in blocks)
        if group.manager_cls is SlidingWindowManager:
            assert resident <= 5  # window plus the boundary block
        else:
            assert resident == 32
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == free_before


def _plan_gemma4_yoco(monkeypatch, *, kv_connector: str | None = None):
    """Plan a 30-layer mixed-window YOCO model whose last 12 layers share KV."""
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config", lambda: MetalConfig(mlx_device="gpu")
    )
    runner = make_gemma4_mixed_attention_runner(
        num_layers=30,
        sliding_kv_heads=1,
        full_kv_heads=1,
        max_model_len=4096,
        original_max_model_len=4096,
        num_kv_shared_layers=12,
    )
    if kv_connector is not None:
        runner.vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=kv_connector
        )
    specs = runner.get_kv_cache_layer_configs()
    budget = runner.get_cache_block_size_bytes() * 512
    config = plan_kv_cache(
        runner.vllm_config,
        [specs],
        [budget],
        get_global_kv_cache_groups(runner.vllm_config, [specs]),
    )[1][0]
    config.kv_cache_layout = runner.cache_config.kv_cache_layout
    return runner, specs, config


def test_yoco_owner_layers_use_window_groups(monkeypatch) -> None:
    """Only cache owners are grouped; sharers resolve to an owner of their type."""
    runner, specs, config = _plan_gemma4_yoco(monkeypatch)
    owners, mapping = runner._yoco_cache_mapping
    layer_types = runner.model_args["layer_types"]

    assert list(specs) == [f"layers.{index}.self_attn" for index in range(owners)]
    for index, layer in enumerate(specs.values()):
        sliding = layer_types[index] == "sliding_attention"
        assert layer.manager_cls is (
            SlidingWindowManager if sliding else FullAttentionManager
        )

    runner.initialize_kv_cache(config)
    cache = runner.paged_attention_runtime.kv_cache
    assert len(cache.key_caches) == owners
    for layer_idx, cache_idx in mapping.items():
        group = config.kv_cache_groups[cache.group_index_for_layer(cache_idx)]
        sliding = layer_types[layer_idx] == "sliding_attention"
        assert (group.manager_cls is SlidingWindowManager) is sliding
        assert cache.sliding_window_per_layer[cache_idx] == (1024 if sliding else -1)


def test_yoco_window_groups_release_old_blocks(monkeypatch) -> None:
    _, _, config = _plan_gemma4_yoco(monkeypatch)
    manager = KVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=32,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    free_before = manager.block_pool.get_num_free_blocks()
    request = Request("yoco", list(range(4096)), SamplingParams(max_tokens=1), None)
    for _ in range(128):
        assert manager.allocate_slots(request, 32) is not None
        request.num_computed_tokens += 32
    for group, blocks in zip(
        config.kv_cache_groups,
        manager.get_blocks(request.request_id).blocks,
        strict=True,
    ):
        resident = sum(not block.is_null for block in blocks) * group.block_size
        if group.manager_cls is SlidingWindowManager:
            # The window plus one scheduling step, rounded out to whole blocks.
            assert 1024 <= resident <= 1024 + 32 + 16
        else:
            assert resident == 4096
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_yoco_stays_dense_for_kv_offloading(monkeypatch) -> None:
    """The offloading connector refuses window groups."""
    _, _, config = _plan_gemma4_yoco(monkeypatch, kv_connector="OffloadingConnector")

    (group,) = config.kv_cache_groups
    assert group.manager_cls is FullAttentionManager
    validate_metal_support(config)


def config_from_vllm_groups(
    groups: list[KVCacheGroup],
    num_blocks: int,
    vllm_config: VllmConfig | None = None,
) -> KVCacheConfig:
    engine_config = vllm_config or vllm_config_for_kv_grouping()
    config = get_kv_cache_config_from_groups(
        engine_config, groups, num_blocks=num_blocks
    )
    config.kv_cache_layout = engine_config.cache_config.kv_cache_layout
    return config


def merged_full_attention_config() -> tuple[KVCacheConfig, tuple[str, ...]]:
    names = tuple(f"layers.{index}.self_attn" for index in range(4))
    specs = {
        names[0]: FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=16, head_size=256, dtype=torch.bfloat16
            )
        ),
        names[1]: FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=16, head_size=256, dtype=torch.bfloat16
            )
        ),
        names[2]: FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=4, head_size=512, dtype=torch.bfloat16
            )
        ),
        names[3]: FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=4, head_size=512, dtype=torch.bfloat16
            )
        ),
    }
    groups = get_kv_cache_groups(vllm_config_for_kv_grouping(), specs)
    assert len(groups) == 1
    return config_from_vllm_groups(groups, 3), names


class TestCachePolicyPerLayerBytes:
    """Block-size-bytes and one-sequence-bytes with per-layer shapes."""

    _BLOCK_SIZE = 16
    _DTYPE = mx.bfloat16

    def _make_runner(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        kv_heads_per_layer: list[int] | None = None,
        head_dim_per_layer: list[int] | None = None,
        is_hybrid: bool = False,
    ) -> object:
        return make_stub_runner(
            is_hybrid=is_hybrid,
            num_layers=num_layers,
            num_kv_cache_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_cache_dtype=self._DTYPE,
            cache_config=SimpleNamespace(block_size=self._BLOCK_SIZE),
            kv_heads_per_layer=kv_heads_per_layer,
            head_dim_per_layer=head_dim_per_layer,
        )

    def test_uniform_per_layer_matches_scalar_block_bytes(self) -> None:
        """Uniform per-layer lists give identical block bytes to scalar path."""
        num_layers = 4
        num_kv_heads = 8
        head_dim = 128

        scalar_runner = self._make_runner(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        per_layer_runner = self._make_runner(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_heads_per_layer=[num_kv_heads] * num_layers,
            head_dim_per_layer=[head_dim] * num_layers,
        )

        assert (
            scalar_runner.get_cache_block_size_bytes()
            == per_layer_runner.get_cache_block_size_bytes()
        )

    def test_heterogeneous_block_bytes_equals_hand_computed_sum(self) -> None:
        """Per-layer bytes sum matches hand computation."""
        kv_heads = [16, 4]
        head_dims = [256, 512]
        dtype_size = self._DTYPE.size
        kv_factor = 2

        runner = self._make_runner(
            num_layers=2,
            num_kv_heads=kv_heads[0],
            head_dim=head_dims[0],
            kv_heads_per_layer=kv_heads,
            head_dim_per_layer=head_dims,
        )

        expected = (
            kv_factor
            * self._BLOCK_SIZE
            * dtype_size
            * sum(h * d for h, d in zip(kv_heads, head_dims, strict=True))
        )
        assert runner.get_cache_block_size_bytes() == expected

    def test_hybrid_per_layer_shapes_raise_early(self) -> None:
        """Unsupported hybrid + per-layer combos should fail at public APIs."""
        runner = self._make_runner(
            num_layers=4,
            num_kv_heads=4,
            head_dim=256,
            kv_heads_per_layer=[4, 4, 4, 4],
            head_dim_per_layer=[256, 256, 256, 256],
            is_hybrid=True,
        )

        with pytest.raises(
            NotImplementedError, match="Per-layer KV shapes with hybrid models"
        ):
            runner.get_kv_cache_layer_configs()

        with pytest.raises(
            NotImplementedError, match="Per-layer KV shapes with hybrid models"
        ):
            runner.validate_paged_attention_support()

    def test_turboquant_per_layer_shapes_raise_early(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unsupported TurboQuant + per-layer combos should fail at public APIs."""
        runner = self._make_runner(
            num_layers=2,
            num_kv_heads=4,
            head_dim=256,
            kv_heads_per_layer=[4, 2],
            head_dim_per_layer=[256, 512],
        )
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(
                mlx_device="gpu",
                turboquant=True,
            ),
        )

        with pytest.raises(
            NotImplementedError,
            match="TurboQuant with per-layer KV shapes is not yet supported",
        ):
            runner.validate_paged_attention_support()

        with pytest.raises(
            NotImplementedError,
            match="TurboQuant with per-layer KV shapes is not yet supported",
        ):
            runner.get_kv_cache_layer_configs()


class TestUpstreamAttentionStorage:
    """vLLM-managed standard attention cache layout contracts."""

    def gemma4_mixed_runner(
        self,
        *,
        num_layers: int,
        sliding_kv_heads: int,
        full_kv_heads: int,
        disable_hybrid_manager: bool = False,
        num_gpu_blocks_override: int | None = None,
    ):
        return make_gemma4_mixed_attention_runner(
            num_layers=num_layers,
            sliding_kv_heads=sliding_kv_heads,
            full_kv_heads=full_kv_heads,
            disable_hybrid_manager=disable_hybrid_manager,
            num_gpu_blocks_override=num_gpu_blocks_override,
        )

    def _mixed_attention_config(
        self, vllm_config: VllmConfig | None = None
    ) -> tuple[KVCacheConfig, tuple[str, ...]]:
        names = tuple(f"layers.{index}.self_attn" for index in range(4))
        specs = {
            names[0]: FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=32, num_kv_heads=4, head_size=512, dtype=torch.bfloat16
                )
            ),
            names[1]: SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=16, num_kv_heads=16, head_size=256, dtype=torch.bfloat16
                ),
                sliding_window=1024,
            ),
            names[2]: FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=32, num_kv_heads=4, head_size=512, dtype=torch.bfloat16
                )
            ),
            names[3]: SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=16, num_kv_heads=16, head_size=256, dtype=torch.bfloat16
                ),
                sliding_window=1024,
            ),
        }
        vllm_config = vllm_config or vllm_config_for_kv_grouping()
        groups = get_kv_cache_groups(vllm_config, specs)
        assert len(groups) == 2
        return config_from_vllm_groups(groups, 3, vllm_config), names

    def test_binds_upstream_regions_and_groups(self) -> None:
        config, names = self._mixed_attention_config()
        storage = KVCacheStorage(config)
        cache = MetalPagedKVCache.from_upstream(storage, names, dtype=mx.bfloat16)

        assert len(storage.buffers) == 2
        assert [cache.group_index_for_layer(i) for i in range(4)] == [0, 1, 0, 1]
        assert [cache.block_size_for_layer(i) for i in range(4)] == [32, 16, 32, 16]
        assert cache.sliding_window_per_layer == [-1, 1024, -1, 1024]
        assert storage.nbytes == config.kv_cache_tensors[0].size
        assert sum(buffer.nbytes for buffer in storage.buffers) == storage.nbytes

    def test_attention_views_keep_upstream_shapes(self) -> None:
        config, names = self._mixed_attention_config()
        cache = MetalPagedKVCache.from_upstream(KVCacheStorage(config), names)
        assert cache.key_caches[0].shape == (3, 32, 4, 512)
        assert cache.key_caches[1].shape == (3, 16, 16, 256)
        assert cache.group_index_for_layer(1) == 1
        assert cache.block_size_for_layer(1) == 16

    def test_rejects_head_size_without_kernel_on_any_layer(self) -> None:
        """Checks every layer's head size, not only the first layer's."""
        names = ("layers.0.self_attn", "layers.1.self_attn")
        groups = [
            KVCacheGroup.from_layers(
                {
                    name: FullAttentionManager.layer_config(
                        AttentionSpec(
                            block_size=16,
                            num_kv_heads=num_kv_heads,
                            head_size=head_size,
                            dtype=torch.bfloat16,
                        )
                    )
                }
            )
            # KV heads keep the groups' page sizes equal, as vLLM requires.
            for name, num_kv_heads, head_size in zip(
                names, (1, 8), (256, 32), strict=True
            )
        ]
        config = config_from_vllm_groups(groups, 2)

        with pytest.raises(
            NotImplementedError, match=r"head_dim=32 \(layer 'layers\.1\.self_attn'\)"
        ):
            MetalPagedKVCache.from_upstream(KVCacheStorage(config), names)

    def test_cache_policy_binds_engine_layout_without_preallocation(
        self, monkeypatch
    ) -> None:
        config, _ = self._mixed_attention_config()
        runner = make_stub_runner(
            num_layers=4,
            num_kv_cache_layers=4,
            num_kv_heads=4,
            head_dim=512,
            kv_cache_dtype=mx.bfloat16,
            cache_config=SimpleNamespace(block_size=32),
        )
        backend = SDPAPagedAttentionRuntime(block_size=32, dtype=mx.bfloat16)
        monkeypatch.setattr(
            runner._cache_policy, "_build_sdpa_backend", lambda **_: backend
        )
        patch_model = Mock(return_value=4)
        fast_prefill = Mock()
        monkeypatch.setattr(backend, "patch_model", patch_model)
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.try_enable_gemma4_yoco_fast_prefill",
            fast_prefill,
        )
        assert runner.paged_attention_runtime is None
        runner.initialize_kv_cache(config)
        patch_model.assert_called_once_with(runner.model)
        fast_prefill.assert_called_once_with(
            runner.model, runner.model_args, num_paged_layers=4
        )
        assert backend.kv_cache.group_index_for_layer(1) == 1
        assert backend.kv_cache.block_size_for_layer(1) == 16
        assert runner._paged_scheduler_group_indices == (0, 1)
        assert runner._paged_group_block_sizes == (32, 16)

    def test_cache_policy_binds_merged_single_group(self, monkeypatch) -> None:
        config, _ = merged_full_attention_config()
        runner = make_stub_runner(
            num_layers=4,
            num_kv_cache_layers=4,
            num_kv_heads=16,
            head_dim=256,
            kv_cache_dtype=mx.bfloat16,
            cache_config=SimpleNamespace(block_size=16),
            kv_heads_per_layer=[16, 16, 4, 4],
            head_dim_per_layer=[256, 256, 512, 512],
        )
        backend = runner._cache_policy._build_sdpa_backend(block_size=16)
        monkeypatch.setattr(
            runner._cache_policy, "_build_sdpa_backend", lambda **_: backend
        )
        monkeypatch.setattr(backend, "patch_model", lambda _: 4)
        runner.initialize_kv_cache(config)
        assert backend.kv_cache.key_caches[2].shape == (3, 16, 4, 512)
        assert runner._paged_scheduler_group_indices == (0,)
        assert runner._paged_group_block_sizes == (16,)

    @pytest.mark.parametrize(
        ("num_layers", "sliding_kv_heads", "full_kv_heads"),
        (
            (60, 16, 4),
            (30, 8, 2),
        ),
    )
    @pytest.mark.parametrize("explicit", [False, True])
    def test_cache_policy_initializes_gemma4_grouped_layout_from_budget(
        self,
        monkeypatch,
        num_layers: int,
        sliding_kv_heads: int,
        full_kv_heads: int,
        explicit: bool,
    ) -> None:
        runner = self.gemma4_mixed_runner(
            num_layers=num_layers,
            sliding_kv_heads=sliding_kv_heads,
            full_kv_heads=full_kv_heads,
        )
        metal_config = MetalConfig(
            mlx_device="gpu",
            turboquant=False,
        )
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: metal_config,
        )
        # vLLM 0.29.0 reserves the null block before its capacity check, so two
        # dense blocks no longer serve one max_model_len request.
        reported_dense_blocks = 3
        dense_block_bytes = runner.get_cache_block_size_bytes()
        if explicit:
            runner.cache_config.gpu_memory_utilization = 0.1
            runner.cache_config.kv_cache_memory_bytes = (
                dense_block_bytes * reported_dense_blocks + 17
            )
        worker = SimpleNamespace(
            model_runner=runner,
            metal_config=metal_config,
            vllm_config=runner.vllm_config,
            get_cache_block_size_bytes=runner.get_cache_block_size_bytes,
        )
        planner = WorkerCachePlanner(worker)
        monkeypatch.setattr(runner, "profile_run", lambda: 0)
        monkeypatch.setattr(planner, "get_model_memory_usage", lambda: 0)
        monkeypatch.setattr(
            planner,
            "_metal_limit_bytes",
            lambda: dense_block_bytes * reported_dense_blocks,
        )

        available = planner.determine_available_memory()
        if explicit:
            assert available == runner.cache_config.kv_cache_memory_bytes

        specs = runner.get_kv_cache_layer_configs()
        config = plan_kv_cache(
            runner.vllm_config,
            [specs],
            [available],
            get_global_kv_cache_groups(runner.vllm_config, [specs]),
        )[1][0]
        config.kv_cache_layout = runner.cache_config.kv_cache_layout

        assert runner.paged_attention_runtime is None
        assert available // dense_block_bytes == reported_dense_blocks
        assert specs["layers.0.self_attn"].manager_cls is SlidingWindowManager
        assert specs["layers.5.self_attn"].manager_cls is FullAttentionManager
        assert len(config.kv_cache_groups) == 6
        assert config.num_blocks > reported_dense_blocks
        # One tensor per group; the physical slots are what the layout derives.
        assert len(config.kv_cache_tensors) == len(config.kv_cache_groups)

        runner.initialize_kv_cache(config)

        backend = runner.paged_attention_runtime
        assert isinstance(backend, SDPAPagedAttentionRuntime)
        # Group descriptors alias one allocation; count its backing only once.
        assert backend.storage.nbytes <= available
        assert backend.num_blocks() == config.num_blocks
        assert runner._paged_scheduler_group_indices == (0, 1, 2, 3, 4, 5)
        assert runner._paged_group_block_sizes == (16, 16, 16, 16, 16, 32)
        assert backend.kv_cache.group_index_for_layer(5) == 5
        assert backend.kv_cache.block_size_for_layer(5) == 32
        assert backend.kv_cache.sliding_window_per_layer[0] == 1024
        assert backend.kv_cache.sliding_window_per_layer[5] == -1
        assert len(backend.kv_cache.key_caches) == num_layers
        assert all(
            isinstance(layer.self_attn, SDPAPagedAttentionWrapper)
            for layer in runner.model.layers
        )

    def test_disabled_hybrid_manager_keeps_full_attention_specs(
        self, monkeypatch
    ) -> None:
        runner = self.gemma4_mixed_runner(
            num_layers=60,
            sliding_kv_heads=16,
            full_kv_heads=4,
            disable_hybrid_manager=True,
        )
        metal_config = MetalConfig(
            mlx_device="gpu",
            turboquant=False,
        )
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: metal_config,
        )
        dense_block_bytes = runner.get_cache_block_size_bytes()
        worker = SimpleNamespace(
            model_runner=runner,
            metal_config=metal_config,
            vllm_config=runner.vllm_config,
            get_cache_block_size_bytes=runner.get_cache_block_size_bytes,
        )
        planner = WorkerCachePlanner(worker)
        monkeypatch.setattr(runner, "profile_run", lambda: 0)
        monkeypatch.setattr(planner, "get_model_memory_usage", lambda: 0)
        budget_blocks = 16
        monkeypatch.setattr(
            planner,
            "_metal_limit_bytes",
            lambda: dense_block_bytes * budget_blocks,
        )

        available = planner.determine_available_memory()
        specs = runner.get_kv_cache_layer_configs()
        config = plan_kv_cache(
            runner.vllm_config,
            [specs],
            [available],
            get_global_kv_cache_groups(runner.vllm_config, [specs]),
        )[1][0]
        config.kv_cache_layout = runner.cache_config.kv_cache_layout
        runner.initialize_kv_cache(config)

        assert all(spec.manager_cls is FullAttentionManager for spec in specs.values())
        assert runner._paged_scheduler_group_indices == (0,)
        assert runner.paged_attention_runtime is not None
        assert runner.paged_attention_runtime.num_blocks() == config.num_blocks

    @pytest.mark.parametrize("explicit", [False, True])
    def test_block_override_uses_engine_block_count(
        self, monkeypatch, explicit
    ) -> None:
        runner = self.gemma4_mixed_runner(
            num_layers=6,
            sliding_kv_heads=2,
            full_kv_heads=1,
            num_gpu_blocks_override=100,
        )
        metal_config = MetalConfig(
            mlx_device="gpu",
            turboquant=False,
        )
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: metal_config,
        )
        dense_block_bytes = runner.get_cache_block_size_bytes()
        if explicit:
            runner.cache_config.kv_cache_memory_bytes = dense_block_bytes
        worker = SimpleNamespace(
            model_runner=runner,
            metal_config=metal_config,
            vllm_config=runner.vllm_config,
            get_cache_block_size_bytes=runner.get_cache_block_size_bytes,
        )
        planner = WorkerCachePlanner(worker)
        monkeypatch.setattr(runner, "profile_run", lambda: 0)
        # The explicit block override replaces the profiled budget upstream.
        monkeypatch.setattr(
            planner, "get_model_memory_usage", lambda: 2 * dense_block_bytes
        )
        monkeypatch.setattr(
            planner,
            "_metal_limit_bytes",
            lambda: dense_block_bytes,
        )

        available = planner.determine_available_memory()
        specs = runner.get_kv_cache_layer_configs()
        config = plan_kv_cache(
            runner.vllm_config,
            [specs],
            [available],
            get_global_kv_cache_groups(runner.vllm_config, [specs]),
        )[1][0]
        config.kv_cache_layout = runner.cache_config.kv_cache_layout

        if explicit:
            assert available == dense_block_bytes
        else:
            assert available < 0
        assert config.num_blocks == 100
        runner.initialize_kv_cache(config)
        assert runner.paged_attention_runtime.num_blocks() == 100

    def test_native_write_preserves_upstream_aliases(self) -> None:
        config, names = self._mixed_attention_config()
        storage = KVCacheStorage(config)
        cache = MetalPagedKVCache.from_upstream(storage, names)
        assert (
            storage.tensors[names[0]].data_ptr() == storage.tensors[names[1]].data_ptr()
        )
        keys, values = get_ops().reshape_and_cache(
            mx.ones((16, 16, 256), dtype=mx.bfloat16),
            mx.full((16, 16, 256), 2, dtype=mx.bfloat16),
            cache.key_caches[1],
            cache.value_caches[1],
            mx.arange(16, dtype=mx.int64),
        )
        cache.replace_layer_cache(1, keys, values)
        mx.eval(*storage.buffers)
        assert cache.key_caches[0][0, 0, 0].tolist() == [1.0] * 256 + [2.0] * 256

    def test_upstream_full_attention_reads_translated_cache_blocks(self) -> None:
        cache_block_size = 64
        head_size = 512
        groups = [
            KVCacheGroup.from_layers(
                {
                    name: FullAttentionManager.layer_config(
                        AttentionSpec(
                            block_size=cache_block_size,
                            num_kv_heads=1,
                            head_size=head_size,
                            dtype=torch.bfloat16,
                        )
                    )
                    for name in ["full"]
                }
            )
        ]
        config = config_from_vllm_groups(groups, 2)
        cache = MetalPagedKVCache.from_upstream(
            KVCacheStorage(config), ["full"], dtype=mx.bfloat16
        )

        seq_len = 40
        mx.random.seed(0)
        query = mx.random.normal((seq_len, 1, head_size)).astype(mx.bfloat16)
        key = mx.random.normal((seq_len, 1, head_size)).astype(mx.bfloat16)
        value = mx.random.normal((seq_len, 1, head_size)).astype(mx.bfloat16)
        key_cache, value_cache = get_ops().reshape_and_cache(
            key,
            value,
            cache.key_caches[0],
            cache.value_caches[0],
            mx.arange(seq_len, dtype=mx.int64),
        )
        block_tables, kernel_block_size = build_block_tables(
            [[0]], cache.block_size_for_layer(0)
        )
        output = mx.array(0)
        scale = head_size**-0.5
        output = get_ops().paged_attention_primitive(
            query,
            key_cache,
            value_cache,
            1,
            scale,
            0.0,
            block_tables,
            mx.array([seq_len], dtype=mx.int32),
            mx.array([0, seq_len], dtype=mx.int32),
            kernel_block_size,
            seq_len,
            -1,
        )
        reference = mx.fast.scaled_dot_product_attention(
            query.transpose(1, 0, 2)[None],
            key.transpose(1, 0, 2)[None],
            value.transpose(1, 0, 2)[None],
            scale=scale,
            mask="causal",
        )[0].transpose(1, 0, 2)
        mx.eval(output, reference)

        assert cache.block_size_for_layer(0) == cache_block_size
        assert kernel_block_size == 32
        assert mx.allclose(output, reference, atol=0.03, rtol=0.02).item()
