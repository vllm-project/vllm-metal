# SPDX-License-Identifier: Apache-2.0
"""Hybrid + TurboQuant sizing must match the runtime's packed KV layout."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
import torch
from vllm.config import AttentionConfig, CacheConfig, CompilationConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from tests.stub_runner import (
    make_bailing_hybrid_plan,
    make_gdn_hybrid_plan,
    make_stub_runner,
)
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.config import MetalConfig
from vllm_metal.platform import MetalPlatform
from vllm_metal.v1.cache_policy import (
    TurboQuantAttentionSpec,
    turboquant_page_size_bytes,
)

BLOCK_SIZE = 1056
NUM_LAYERS = 8
SDPA_LAYERS = [3, 7]
KV_HEADS = 4
HEAD_DIM = 128
MAMBA_BLOCK_SIZE = 2048
K_QUANT = "q4_0"
V_QUANT = "q4_0"

TQ_PAGE = turboquant_page_size_bytes(
    block_size=BLOCK_SIZE,
    num_kv_heads=KV_HEADS,
    head_dim=HEAD_DIM,
    k_quant=K_QUANT,
    v_quant=V_QUANT,
)


def _hybrid_runner():
    return make_stub_runner(
        is_hybrid=True,
        num_layers=NUM_LAYERS,
        hybrid_runtime_plan=make_gdn_hybrid_plan(
            NUM_LAYERS,
            SDPA_LAYERS,
            conv_kernel_dim=4,
            conv_dim=1024,
            num_v_heads=16,
            value_head_dim=64,
            key_head_dim=64,
        ),
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        kv_cache_dtype=mx.float16,
        cache_config=SimpleNamespace(
            block_size=BLOCK_SIZE,
            mamba_page_size_padded=None,
            mamba_block_size=MAMBA_BLOCK_SIZE,
            enable_prefix_caching=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )


def _tq_config() -> MetalConfig:
    return MetalConfig(
        mlx_device="gpu",
        turboquant=True,
        k_quant=K_QUANT,
        v_quant=V_QUANT,
    )


class TestHybridTurboQuantCachePolicy:
    def test_hybrid_mla_is_rejected(self) -> None:
        runner = make_stub_runner(
            model_args={"kv_lora_rank": 512, "qk_rope_head_dim": 64},
            is_hybrid=True,
            num_layers=2,
            hybrid_runtime_plan=make_bailing_hybrid_plan(2),
            num_kv_heads=1,
            head_dim=576,
            kv_cache_dtype=mx.float16,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        )

        with (
            patch("vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()),
            pytest.raises(NotImplementedError, match="TurboQuant.*MLA"),
        ):
            runner._cache_policy._build_hybrid_backend()

    def test_sdpa_specs_report_packed_pages(self) -> None:
        runner = _hybrid_runner()
        with patch("vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()):
            specs = runner._cache_policy.get_kv_cache_spec()

        for idx in SDPA_LAYERS:
            spec = specs[f"layers.{idx}.self_attn"]
            assert isinstance(spec, TurboQuantAttentionSpec)
            assert spec.page_size_bytes == TQ_PAGE
        for idx in set(range(NUM_LAYERS)) - set(SDPA_LAYERS):
            assert isinstance(specs[f"layers.{idx}.linear_attn"], MambaSpec)

    def test_windowed_sdpa_layers_keep_full_attention_manager(self) -> None:
        runner = _hybrid_runner()
        runner.sliding_window_per_layer = [512] * NUM_LAYERS
        with patch("vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()):
            configs = runner.get_kv_cache_layer_configs()

        for idx in SDPA_LAYERS:
            layer = configs[f"layers.{idx}.self_attn"]
            assert layer.manager_config.manager_cls is FullAttentionManager
            assert isinstance(layer.spec, TurboQuantAttentionSpec)

    def test_per_block_bytes_use_packed_pages(self) -> None:
        runner = _hybrid_runner()
        with patch("vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()):
            per_block = runner._cache_policy.get_cache_block_size_bytes()

        assert per_block == len(SDPA_LAYERS) * TQ_PAGE

    def test_upstream_groups_separate_attention_and_state(self) -> None:
        for sdpa_layers in ([3, 7], [0, 4]):
            runner = make_stub_runner(
                is_hybrid=True,
                num_layers=NUM_LAYERS,
                hybrid_runtime_plan=make_gdn_hybrid_plan(
                    NUM_LAYERS,
                    sdpa_layers,
                    conv_kernel_dim=4,
                    conv_dim=1024,
                    num_v_heads=16,
                    value_head_dim=64,
                    key_head_dim=64,
                ),
                num_kv_heads=KV_HEADS,
                head_dim=HEAD_DIM,
                kv_cache_dtype=mx.float16,
                cache_config=SimpleNamespace(
                    block_size=BLOCK_SIZE,
                    mamba_page_size_padded=None,
                    mamba_block_size=MAMBA_BLOCK_SIZE,
                    enable_prefix_caching=False,
                ),
                scheduler_config=SimpleNamespace(max_num_seqs=4),
            )
            with patch(
                "vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()
            ):
                specs = runner._cache_policy.get_kv_cache_spec()

            cache = CacheConfig(enable_prefix_caching=False, block_size=BLOCK_SIZE)
            cache.mamba_page_size_padded = TQ_PAGE
            config = TestTurboQuantHybridAlignment()._vllm_config_with_cache(cache)
            runner.cache_config = cache
            with patch(
                "vllm_metal.v1.cache_policy.get_config", return_value=_tq_config()
            ):
                configs = runner.get_kv_cache_layer_configs()
            groups = get_kv_cache_groups(config, configs)
            assert {group.manager_cls for group in groups} == {
                FullAttentionManager,
                MambaManager,
            }
            assert {name for group in groups for name in group.layer_names} == set(
                specs
            )


class TestTurboQuantHybridAlignment:
    _MAMBA_SHAPES = ((3, 8192), (32, 128, 128))
    _MAMBA_PAGE = (3 * 8192 + 32 * 128 * 128) * 2
    _TQ_PAGE_1_TOKEN = turboquant_page_size_bytes(
        block_size=1,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        k_quant=K_QUANT,
        v_quant=V_QUANT,
    )

    def _vllm_config(self, *, block_size: int) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                is_hybrid=True,
                architecture="StubHybridForCausalLM",
                get_num_kv_heads=lambda parallel_config: KV_HEADS,
                get_head_size=lambda: HEAD_DIM,
            ),
            cache_config=SimpleNamespace(
                block_size=block_size,
                enable_prefix_caching=False,
                mamba_block_size=None,
                mamba_page_size_padded=block_size * 2 * KV_HEADS * HEAD_DIM * 2,
            ),
            parallel_config=SimpleNamespace(),
        )

    def _vllm_config_with_cache(self, cache_config: CacheConfig) -> SimpleNamespace:
        cache_config.mamba_block_size = MAMBA_BLOCK_SIZE
        record_kv_cache_layout(cache_config, KV_CACHE_LAYOUT)
        return SimpleNamespace(
            speculative_config=None,
            num_reprefillable_tokens=0,
            attention_config=AttentionConfig(),
            model_config=SimpleNamespace(
                is_hybrid=True,
                architecture="StubHybridForCausalLM",
                max_model_len=MAMBA_BLOCK_SIZE,
                dtype=torch.float16,
                use_mla=False,
                get_num_kv_heads=lambda parallel_config: KV_HEADS,
                get_head_size=lambda: HEAD_DIM,
                get_mamba_chunk_size=lambda: None,
            ),
            cache_config=cache_config,
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            kv_transfer_config=None,
            # The hybrid alignment's mamba_state_alignment reads this property.
            use_flashinfer_replayssm=False,
        )

    def _stub_model_cls(self) -> SimpleNamespace:
        return SimpleNamespace(
            get_mamba_state_shape_from_config=lambda vllm_config: self._MAMBA_SHAPES,
            get_mamba_state_dtype_from_config=lambda vllm_config: (
                torch.float16,
                torch.float16,
            ),
        )

    def _patch_model_cls(self, monkeypatch) -> None:
        monkeypatch.setattr(
            ModelRegistry,
            "resolve_model_cls",
            lambda architecture, model_config: (self._stub_model_cls(), None),
        )

    def test_realign_grows_block_and_pads_mamba_to_packed_page(
        self, monkeypatch
    ) -> None:
        vllm_config = self._vllm_config(block_size=544)
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: _tq_config())
        self._patch_model_cls(monkeypatch)

        MetalPlatform._realign_hybrid_block_size_for_turboquant(
            vllm_config,
            user_block_size=None,
            hash_block_size=None,
        )

        expected_block = 16 * -(-self._MAMBA_PAGE // (16 * self._TQ_PAGE_1_TOKEN))
        assert vllm_config.cache_config.block_size == expected_block
        expected_page = expected_block * self._TQ_PAGE_1_TOKEN
        assert expected_page >= self._MAMBA_PAGE
        assert vllm_config.cache_config.mamba_page_size_padded == expected_page

    def test_realign_resyncs_mamba_block_size_under_align(self, monkeypatch) -> None:
        """Growing the block size must drag mamba_block_size along under align.

        vLLM 0.28.0 pins mamba_block_size = block_size for align mode before
        the platform hook runs; without the re-sync the hybrid coordinator's
        divisibility asserts fail at engine startup.
        """
        vllm_config = self._vllm_config(block_size=544)
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_block_size = 544
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: _tq_config())
        self._patch_model_cls(monkeypatch)

        MetalPlatform._realign_hybrid_block_size_for_turboquant(
            vllm_config,
            user_block_size=None,
            hash_block_size=None,
        )

        assert vllm_config.cache_config.block_size != 544
        assert (
            vllm_config.cache_config.mamba_block_size
            == vllm_config.cache_config.block_size
        )

    def test_realign_noop_without_turboquant(self, monkeypatch) -> None:
        vllm_config = self._vllm_config(block_size=544)
        before_padded = vllm_config.cache_config.mamba_page_size_padded
        config = _tq_config()
        config.turboquant = False
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: config)

        MetalPlatform._realign_hybrid_block_size_for_turboquant(
            vllm_config,
            user_block_size=None,
            hash_block_size=None,
        )

        assert vllm_config.cache_config.block_size == 544
        assert vllm_config.cache_config.mamba_page_size_padded == before_padded

    def test_realign_noop_for_non_hybrid(self, monkeypatch) -> None:
        vllm_config = self._vllm_config(block_size=16)
        vllm_config.model_config.is_hybrid = False
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: _tq_config())

        MetalPlatform._realign_hybrid_block_size_for_turboquant(
            vllm_config,
            user_block_size=None,
            hash_block_size=None,
        )

        assert vllm_config.cache_config.block_size == 16

    def test_update_block_size_aligns_hybrid_without_turboquant(
        self, monkeypatch
    ) -> None:
        cache_config = CacheConfig(enable_prefix_caching=False)
        vllm_config = self._vllm_config_with_cache(cache_config)
        # An MLX model registers no attention layers for vLLM's backend lookup.
        vllm_config.compilation_config = CompilationConfig()
        monkeypatch.setattr(
            "vllm_metal.platform.get_config", lambda: MetalConfig(mlx_device="gpu")
        )
        self._patch_model_cls(monkeypatch)
        attn_page_1_token = 2 * KV_HEADS * HEAD_DIM * torch.float16.itemsize
        expected_block = 16 * -(-self._MAMBA_PAGE // (16 * attn_page_1_token))

        MetalPlatform.update_block_size_for_backend(vllm_config)

        assert cache_config.block_size == expected_block
        assert cache_config.mamba_page_size_padded == expected_block * attn_page_1_token

    @pytest.mark.parametrize(
        "cache_kwargs,hash_consumer",
        [
            ({"block_size": 64}, False),
            ({"block_size": 64, "prefix_match_unit": 64}, True),
            ({"prefix_match_unit": 64}, True),
        ],
        ids=["user_block", "user_block_and_hash", "hash_only"],
    )
    def test_update_block_size_survives_vllm_grouping(
        self, cache_kwargs, hash_consumer, monkeypatch
    ) -> None:
        cache_config = CacheConfig(enable_prefix_caching=False, **cache_kwargs)
        vllm_config = self._vllm_config_with_cache(cache_config)
        if hash_consumer:
            vllm_config.kv_transfer_config = SimpleNamespace()
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: _tq_config())
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config", lambda: _tq_config()
        )
        self._patch_model_cls(monkeypatch)
        runner = _hybrid_runner()
        runner.cache_config = cache_config

        MetalPlatform.update_block_size_for_backend(vllm_config)
        specs = runner._cache_policy.get_kv_cache_layer_configs()
        groups = get_kv_cache_groups(vllm_config, specs)
        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=groups),
            vllm_config,
        )

        expected_block = 64 * -(-self._MAMBA_PAGE // (64 * self._TQ_PAGE_1_TOKEN))
        assert cache_config.block_size == expected_block
        assert {
            spec.page_size_bytes
            for group in groups
            for spec in group.kv_cache_specs.values()
        } == {cache_config.block_size * self._TQ_PAGE_1_TOKEN}
        expected_scheduler = math.lcm(expected_block, runner.model_config.max_model_len)
        assert scheduler_block_size == expected_scheduler
        if cache_config.prefix_match_unit is not None:
            assert cache_config.block_size % cache_config.prefix_match_unit == 0
        # Divergent Mamba block sizes disable fine-grained hashing upstream.
        assert hash_block_size == scheduler_block_size

    def test_initialize_kv_cache_selects_sdpa_scheduler_group(
        self, monkeypatch
    ) -> None:
        cache_config = CacheConfig(enable_prefix_caching=False, block_size=64)
        vllm_config = self._vllm_config_with_cache(cache_config)
        monkeypatch.setattr("vllm_metal.platform.get_config", lambda: _tq_config())
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config", lambda: _tq_config()
        )
        self._patch_model_cls(monkeypatch)
        runner = _hybrid_runner()
        runner.cache_config = cache_config

        MetalPlatform.update_block_size_for_backend(vllm_config)
        specs = runner._cache_policy.get_kv_cache_layer_configs()
        groups = get_kv_cache_groups(vllm_config, specs)
        expected_group = next(
            index
            for index, group in enumerate(groups)
            if any(name.endswith(".self_attn") for name in group.layer_names)
        )
        from vllm.v1.attention.backends.utils import record_kv_cache_layout
        from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups

        from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

        record_kv_cache_layout(cache_config, "LBNHC")
        cache_config.num_gpu_blocks_override = 2
        config = get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=2)
        config.kv_cache_layout = "LBNHC"
        monkeypatch.setattr(
            HybridPagedAttentionRuntime, "patch_model", lambda self, model: 0
        )
        runner.initialize_kv_cache(config)

        assert runner._paged_scheduler_group_indices == (expected_group,)
        assert runner._paged_group_block_sizes == (cache_config.block_size,)
