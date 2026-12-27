# SPDX-License-Identifier: Apache-2.0
"""LFM2 family routing, scheduler layout, and physical cache integration."""

from __future__ import annotations

from dataclasses import asdict
from importlib import import_module
from types import SimpleNamespace

import mlx.core as mx
import pytest
import torch
from vllm.config import AttentionConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

from tests.stub_runner import make_cache_config, make_stub_runner
from vllm_metal.config import MetalConfig
from vllm_metal.v1.model_lifecycle import ModelLifecycle

BLOCK_SIZE = 16
NUM_BLOCKS = 12
ATTENTION_INDICES = (1, 4)
STATE_INDICES = (0, 2, 3, 5)

pytestmark = pytest.mark.usefixtures("inspect_vllm_models_in_process")


@pytest.fixture(params=["lfm2", "lfm2_moe"])
def lfm_model(request):
    module = import_module(f"mlx_lm.models.{request.param}")
    args = {
        "model_type": request.param,
        "vocab_size": 32,
        "hidden_size": 64,
        "num_hidden_layers": 6,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "max_position_embeddings": 128,
        "norm_eps": 1e-5,
        "conv_bias": False,
        "conv_L_cache": 3,
        # The nonalternating layout catches implicit interval assumptions.
        "layer_types": [
            "conv",
            "full_attention",
            "conv",
            "conv",
            "full_attention",
            "conv",
        ],
    }
    if request.param == "lfm2":
        args.update(
            block_dim=64,
            block_ff_dim=128,
            block_multiple_of=16,
            block_ffn_dim_multiplier=1.0,
            block_auto_adjust_ff_dim=False,
        )
    else:
        args.update(
            intermediate_size=128,
            moe_intermediate_size=64,
            num_experts=2,
            num_experts_per_tok=1,
            norm_topk_prob=True,
            use_expert_bias=False,
            num_dense_layers=1,
        )
    return module.Model(module.ModelArgs(**args))


@pytest.fixture(autouse=True)
def _ordinary_paged_cache(monkeypatch):
    monkeypatch.setattr(
        "vllm_metal.v1.cache_policy.get_config",
        lambda: MetalConfig(
            mlx_device="gpu",
            turboquant=False,
        ),
    )


def _runner(model, *, mode="align", cache_dtype="auto"):
    args = getattr(model, "args", None) or model.config
    runner = make_stub_runner(
        model=model,
        model_args=asdict(args),
        is_hybrid=True,
        kv_cache_dtype=mx.bfloat16,
        model_config=SimpleNamespace(
            is_hybrid=True,
            model_impl="vllm",
            registry=ModelRegistry,
            architecture={
                "lfm2": "Lfm2ForCausalLM",
                "lfm2_moe": "Lfm2MoeForCausalLM",
                "lfm3": "Lfm3ForCausalLM",
            }[args.model_type],
            dtype=torch.bfloat16,
        ),
        cache_config=make_cache_config(
            block_size=BLOCK_SIZE,
            mamba_block_size=BLOCK_SIZE if mode == "align" else 128,
            enable_prefix_caching=mode == "align",
            mamba_cache_dtype=cache_dtype,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=3,
            disable_hybrid_kv_cache_manager=False,
        ),
    )
    ModelLifecycle(runner, runner._model_adapter).resolve_model_dims()
    return runner


def test_lfm3_scheduler_preserves_conv_sliding_and_full_attention():
    """The tri-hybrid model must retain all three kinds of scheduler state."""
    from mlx_vlm.models.lfm3 import Model, ModelConfig

    model = Model(
        ModelConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            layer_types=["conv", "full_attention", "sliding_attention"],
            sliding_window=32,
        )
    )
    runner = _runner(model)
    info, _ = ModelRegistry.inspect_model_cls(
        "Lfm3ForCausalLM", model_config=runner.model_config
    )
    assert info.is_hybrid and info.has_inner_state
    specs = runner._cache_policy.get_kv_cache_spec()
    assert isinstance(specs["layers.0.conv"], MambaSpec)
    assert specs["layers.0.conv"].shapes == ((6, 64),)
    assert isinstance(specs["layers.1.self_attn"], AttentionSpec)
    sliding = runner.get_kv_cache_layer_configs()["layers.2.self_attn"]
    assert sliding.manager_cls is SlidingWindowManager
    assert sliding.manager_config.params.sliding_window == 32


@pytest.mark.parametrize("mode", ["none", "align"])
def test_scheduler_spec_bills_only_the_convolution_tail(lfm_model, mode):
    runner = _runner(lfm_model, mode=mode)
    specs = runner._cache_policy.get_kv_cache_spec()
    expected_names = {
        *(f"layers.{i}.conv" for i in STATE_INDICES),
        *(f"layers.{i}.self_attn" for i in ATTENTION_INDICES),
    }
    assert set(specs) == expected_names
    for index in STATE_INDICES:
        spec = specs[f"layers.{index}.conv"]
        assert isinstance(spec, MambaSpec)
        assert spec.shapes == ((2, 64),)
        assert spec.dtypes == (torch.bfloat16,)
        assert spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV
        policy = runner.get_kv_cache_layer_configs()[f"layers.{index}.conv"]
        assert policy.manager_config.params.enable_prefix_caching == (mode == "align")
        assert spec.block_size == (BLOCK_SIZE if mode == "align" else 128)
        assert spec.page_size_bytes == 256
    for index in ATTENTION_INDICES:
        spec = specs[f"layers.{index}.self_attn"]
        assert isinstance(spec, AttentionSpec)
        assert spec.page_size_bytes == 4096
    assert runner.get_cache_block_size_bytes() == 2 * 4096


def test_upstream_scheduler_groups_adopt_conv_names_and_shared_state_pools(lfm_model):
    """Round-trip real vLLM grouping, including its aliased physical layout."""
    runner = _runner(lfm_model, cache_dtype="float32")
    engine_config = SimpleNamespace(
        cache_config=runner.cache_config,
        scheduler_config=runner.scheduler_config,
        kv_transfer_config=None,
        speculative_config=None,
        attention_config=AttentionConfig(),
    )
    groups = get_kv_cache_groups(engine_config, runner.get_kv_cache_layer_configs())
    scheduler_cache = get_kv_cache_config_from_groups(
        engine_config,
        groups,
        num_blocks=NUM_BLOCKS,
    )
    scheduler_cache.kv_cache_layout = engine_config.cache_config.kv_cache_layout
    assert scheduler_cache.num_blocks == NUM_BLOCKS
    runner.initialize_kv_cache(scheduler_cache)
    runtime = runner.paged_attention_runtime

    expected_state_groups = tuple(
        i
        for i, group in enumerate(groups)
        if all(isinstance(spec, MambaSpec) for spec in group.kv_cache_specs.values())
    )
    expected_attention_groups = tuple(
        i
        for i, group in enumerate(groups)
        if all(
            isinstance(spec, AttentionSpec) for spec in group.kv_cache_specs.values()
        )
    )
    assert len(expected_state_groups) == 2
    assert len(expected_attention_groups) == 1
    assert runtime.state_scheduler_group_indices() == expected_state_groups
    assert runtime.kv_scheduler_group_indices() == expected_attention_groups
    assert runner._paged_state_group_indices == expected_state_groups

    cache = runtime.state_caches[0]
    assert cache.conv_states[0].shape[0] == NUM_BLOCKS
    assert cache.conv_states[0].dtype == mx.float32
    # Groups overlay one allocation: conv layers whose regions start at the same
    # byte address share a physical pool but belong to different groups.
    indices_by_address: dict[int, list[int]] = {}
    for tensor in scheduler_cache.kv_cache_tensors:
        for position, name in enumerate(tensor.layers):
            if name.endswith(".conv"):
                address = tensor.offset + position * tensor.layer_stride
                indices_by_address.setdefault(address, []).append(
                    STATE_INDICES.index(int(name.split(".")[1]))
                )
    assert len(indices_by_address) == 2
    for indices in indices_by_address.values():
        assert len(indices) == 2
        assert (
            cache.conv_states.descriptors[indices[0]]
            == cache.conv_states.descriptors[indices[1]]
        )
        assert cache.layer_group_ordinal(indices[0]) != cache.layer_group_ordinal(
            indices[1]
        )
    assert runtime.storage.nbytes == scheduler_cache.kv_cache_tensors[0].size
