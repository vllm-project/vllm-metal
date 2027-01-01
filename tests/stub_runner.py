# SPDX-License-Identifier: Apache-2.0
"""Shared test helper for constructing ``MetalModelRunner`` stubs."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import torch
from vllm.config import AttentionConfig, CacheConfig, DeviceConfig, ParallelConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.sched.output import NewRequestData

import vllm_metal.v1.model_runner as mr
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import GDN_STATE_KIND
from vllm_metal.attention.runtime.families.shortconv import SHORTCONV_STATE_KIND
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    ConvStateGeometry,
    HybridLayerPlan,
    HybridRuntimePlan,
    RecurrentStateGeometry,
    StateFamilySpec,
    StateKindPlan,
)
from vllm_metal.v1.cache_policy import ModelCachePolicy
from vllm_metal.v1.decode_pipeline import DecodePipeline
from vllm_metal.v1.lora import MetalLoRARuntime
from vllm_metal.v1.model_adapter import DefaultModelAdapter
from vllm_metal.v1.pooling.backends.decoder.factory import (
    build_decoder_pooling_backend,
)
from vllm_metal.v1.prompt_logprobs import PromptLogprobsTracker
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier


def admit_prefill_request(
    runner: mr.MetalModelRunner, prefill: mr.PrefillRequest
) -> mr.RequestState:
    """Install history for tests that start at a final prefill's forward/sample."""
    assert prefill.prompt_len is not None
    token_ids = list(prefill.full_prompt_token_ids or prefill.token_ids)
    return runner._admit_request(
        NewRequestData(
            req_id=prefill.req_id,
            prompt_token_ids=token_ids[: prefill.prompt_len],
            prefill_token_ids=token_ids,
            mm_features=[],
            sampling_params=prefill.sampling_params,
            pooling_params=prefill.pooling_params,
            block_ids=tuple(prefill.block_ids),
            num_computed_tokens=prefill.start_pos,
            lora_request=None,
        )
    )


def make_cache_groups(attention, layer_names, *, with_state):
    """Build an attention group with optional Mamba layers sharing its pages."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec, ManagerConfig

    groups = [
        KVCacheGroup(
            dict.fromkeys(layer_names, attention),
            ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            attention.block_size,
        )
    ]
    if with_state:
        state = MambaSpec(
            block_size=attention.block_size,
            shapes=((2, 4), (1, 4, 32)),
            dtypes=(torch.float16, torch.float32),
            page_size_padded=attention.page_size_bytes,
        )
        groups.append(
            KVCacheGroup(
                dict.fromkeys(["s0", "s1"], state),
                ManagerConfig(
                    MambaManager, MambaManager.Params(enable_prefix_caching=True)
                ),
                state.block_size,
            )
        )
    return groups


def initialize_hybrid_runtime(
    runtime,
    num_blocks,
    *,
    block_size=4,
    num_kv_heads=1,
    head_dim=64,
    prefix_caching=False,
    mla=False,
    qsa_pages=False,
    draft_layer_names=(),
):
    """Build the test runtime from vLLM's real grouping and placement functions.

    ``qsa_pages`` gives the attention layers the pages the cache policy emits
    for the plan's QSA indexer past its dense bound.
    """
    from dataclasses import replace

    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheLayerConfig,
        MambaSpec,
        ManagerConfig,
        MLAAttentionSpec,
    )

    from vllm_metal.attention.caches.qsa_cache import QSAAttentionSpec
    from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE

    plan = runtime._hybrid_plan
    common = {
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_size": head_dim,
        "dtype": MLX_TO_TORCH_DTYPE[runtime._dtype],
    }
    if qsa_pages:
        attention = QSAAttentionSpec(
            **common,
            compress_ratio=plan.qsa_indexer.compress_ratio,
            index_head_dim=plan.qsa_indexer.head_dim,
        )
    else:
        attention = (MLAAttentionSpec if mla else AttentionSpec)(**common)
    states = [
        kind.state_cache_spec(
            mamba_block_size=block_size if prefix_caching else 4096,
            page_size_padded=None,
        )
        for kind in plan.state_kinds
    ]
    page = max(spec.page_size_bytes for spec in (attention, *states))
    page = (page + 15) // 16 * 16
    attention = replace(attention, page_size_padded=page)
    specs = {f"layers.{i}.self_attn": attention for i in plan.layers.attention_indices}
    for kind, state in zip(plan.state_kinds, states, strict=True):
        state = replace(state, page_size_padded=page)
        specs.update(dict.fromkeys(kind.layer_names, state))
    config = _grouping_config(block_size, num_blocks)
    layers = {
        name: KVCacheLayerConfig(
            ManagerConfig(
                MambaManager,
                MambaManager.Params(enable_prefix_caching=prefix_caching),
            )
            if isinstance(spec, MambaSpec)
            else ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            spec,
        )
        for name, spec in specs.items()
    }
    groups = get_kv_cache_groups(config, layers)
    if draft_layer_names:
        # Force a draft-only group after the recurrent groups.
        target_name = f"layers.{plan.layers.attention_indices[0]}.self_attn"
        target = next(group for group in groups if target_name in group.layer_names)
        groups.append(
            replace(target, kv_cache_specs=dict.fromkeys(draft_layer_names, attention))
        )
    cache = get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    cache.kv_cache_layout = "LBNHC"
    # plan_kv_cache resolves this; get_kv_cache_config_from_groups leaves it False.
    cache.needs_kv_cache_zeroing = (
        cache.has_mamba_layers or cache.has_mixed_precision_kv_cache
    )
    runtime.initialize_from_config(cache)
    return cache


def initialize_mla_runtime(
    num_blocks, *, num_layers, kv_lora_rank=512, rope_dim=64, block_size=16
):
    """Build a standalone MLA runtime through the cache policy, from vLLM's real
    grouping and placement of the policy's specs."""
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    runner = make_stub_runner(
        model_args={"kv_lora_rank": kv_lora_rank, "qk_rope_head_dim": rope_dim},
        num_layers=num_layers,
        num_kv_cache_layers=num_layers,
        num_kv_heads=1,
        head_dim=kv_lora_rank + rope_dim,
        kv_cache_dtype=mx.float16,
        cache_config=make_cache_config(block_size=block_size),
        model=SimpleNamespace(layers=[]),
    )
    specs = runner.get_kv_cache_layer_configs()
    config = _grouping_config(block_size, num_blocks)
    groups = get_kv_cache_groups(config, specs)
    cache = get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    cache.kv_cache_layout = "LBNHC"
    runner.initialize_kv_cache(cache)
    return runner.paged_attention_runtime


def _grouping_config(block_size: int, num_blocks: int) -> SimpleNamespace:
    """The engine config fields vLLM's KV grouping and placement read."""
    return SimpleNamespace(
        speculative_config=None,
        num_reprefillable_tokens=0,
        attention_config=AttentionConfig(),
        cache_config=make_cache_config(
            block_size=block_size, num_gpu_blocks_override=num_blocks
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        model_config=SimpleNamespace(is_deepseek_v4=False),
    )


def make_cache_config(**kwargs: Any) -> CacheConfig:
    """Build a real ``CacheConfig`` with Metal's KV cache layout already resolved."""
    cache_config = CacheConfig(**kwargs)
    record_kv_cache_layout(cache_config, KV_CACHE_LAYOUT)
    return cache_config


def make_stub_runner(
    *,
    model_args: dict[str, Any] | None = None,
    is_hybrid: bool = False,
    block_size: int | None = None,
    **attrs: Any,
) -> mr.MetalModelRunner:
    """Create a ``MetalModelRunner`` stub without running ``__init__``.

    Sets sensible defaults for all internal attributes.  ``_vocab_size``
    is derived from ``model_args["vocab_size"]`` automatically — never
    set it separately.  ``is_hybrid`` lands on the default ``model_config``.
    Pass keyword arguments to override any attribute.
    """
    runner = mr.MetalModelRunner.__new__(mr.MetalModelRunner)

    _model_args = model_args or {}

    defaults: dict[str, Any] = {
        "vllm_config": SimpleNamespace(
            additional_config={},
            speculative_config=None,
            num_reprefillable_tokens=0,
            lora_config=None,
            kv_transfer_config=None,
            load_config=SimpleNamespace(
                download_dir=None, ignore_patterns=[], load_format="auto"
            ),
            # The value MetalPlatform resolves for the in-process executor.
            parallel_config=ParallelConfig(distributed_executor_backend="uni"),
        ),
        "cache_config": make_cache_config(
            mamba_block_size=2048,
            enable_prefix_caching=False,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
        ),
        "model_config": SimpleNamespace(
            runner_type="generate",
            get_head_size=lambda: 128,
            logprobs_mode="raw_logprobs",
            max_model_len=2048,
            is_hybrid=is_hybrid,
            seed=0,
            hf_overrides={},
        ),
        "model": object(),
        "_is_vlm": False,
        "_multimodal_adapter": None,
        "_supports_mm_inputs": True,
        "_gemma4_mtp_assistant": None,
        "_drafter": None,
        "_aux_capture": None,
        "_draft_dims": None,
        "encoder_cache": None,
        "_paged_attention_runtime": None,
        "hybrid_runtime_plan": None,
        "inkling2_plan": None,
        "_paged_scheduler_group_indices": (),
        "_paged_group_block_sizes": (),
        "_paged_state_group_indices": (),
        "_state_block_ids_by_req": {},
        "_request_states": {},
        "_awaiting_readmission": set(),
        "_mm_bidi_states": {},
        "_paged_request_seq_lens": {},
        "_intermediate_forward_supported": True,
        "_draft_token_ids": None,
        "_masked_token_ids": None,
        "_execute_model_state": None,
        "_sample_failure": None,
        "_diffusion": None,
        "_selective_logits_supported": False,
        "pp": None,
        "_pp_model": None,
        "_model_adapter": DefaultModelAdapter(),
        "_spec_decode_controller": SpeculativeDecodeController(),
        "kv_heads_per_layer": None,
        "head_dim_per_layer": None,
        "sliding_window_per_layer": None,
        "use_async_scheduling": True,
        "_sampler": None,
        "_native_sampling_enabled": False,
        "_native_sampling_step": 0,
        "_structured_output_applier": MetalStructuredOutputApplier(mask_stride=1),
        "_prompt_logprobs_tracker": PromptLogprobsTracker(),
        "_lora": MetalLoRARuntime(),
        "_yoco_cache_mapping": None,
        "model_args": _model_args,
    }

    for k, v in defaults.items():
        setattr(runner, k, v)
    for k, v in attrs.items():
        setattr(runner, k, v)
    if "vllm_config" not in attrs:
        runner.vllm_config.model_config = runner.model_config
        runner.vllm_config.cache_config = runner.cache_config
    if block_size is not None and "_paged_group_block_sizes" not in attrs:
        runner._paged_scheduler_group_indices = (0,)
        runner._paged_group_block_sizes = (block_size,)
    runner_type = getattr(runner.model_config, "runner_type", None)
    if "_is_pooling" not in attrs:
        runner._is_pooling = runner_type == "pooling"
    if "_pooling_backend" not in attrs:
        runner._pooling_backend = (
            build_decoder_pooling_backend(
                runner._forward_model,
                runner.model_config,
                attrs.get("tokenizer"),
            )
            if runner_type == "pooling"
            else None
        )

    runner._cache_policy = ModelCachePolicy(runner, runner._model_adapter)
    if "_decode_pipeline" not in attrs:
        runner._decode_pipeline = DecodePipeline(
            build_output=mr._ExecutionBatch.to_model_runner_output,
            validate=runner._validate_scheduled_outputs,
        )

    # Derive _vocab_size from model_args — single source of truth. The
    # deferred sampler reads it on every step, so default it when the test
    # does not care about vocab shape.
    _model_args.setdefault("vocab_size", 32)
    if "vocab_size" in _model_args:
        runner._vocab_size = _model_args["vocab_size"]

    return runner


def make_gemma4_mixed_attention_runner(
    num_layers: int,
    sliding_kv_heads: int,
    full_kv_heads: int,
    max_model_len: int = 16,
    original_max_model_len: int | None = 16,
    max_in_flight_tokens: int = 16,
    disable_hybrid_manager: bool = False,
    num_gpu_blocks_override: int | None = None,
) -> mr.MetalModelRunner:
    """Create a Gemma4 mixed sliding/full attention runner stub."""
    layer_types = [
        "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
        for index in range(num_layers)
    ]
    model_args = {
        "global_head_dim": 512,
        "num_global_key_value_heads": full_kv_heads,
        "sliding_window": 1024,
        "layer_types": layer_types,
    }
    adapter = DefaultModelAdapter()
    per_layer = adapter.build_per_layer_kv_shapes(
        model_args,
        num_layers=num_layers,
        num_kv_heads=sliding_kv_heads,
        head_dim=256,
    )
    sliding_windows = adapter.build_sliding_window_per_layer(
        model_args,
        num_layers=num_layers,
    )
    assert per_layer is not None
    assert sliding_windows is not None
    kv_heads_per_layer, head_dim_per_layer = per_layer
    cache_config = make_cache_config(
        block_size=16,
        gpu_memory_utilization=1.0,
        num_gpu_blocks_override=num_gpu_blocks_override,
        kv_cache_memory_bytes=None,
        enable_prefix_caching=False,
    )
    scheduler_config = SimpleNamespace(
        max_num_batched_tokens=max_in_flight_tokens,
        disable_hybrid_kv_cache_manager=disable_hybrid_manager,
    )
    vllm_config = SimpleNamespace(
        speculative_config=None,
        num_reprefillable_tokens=0,
        num_prefill_lookahead_tokens=0,
        attention_config=AttentionConfig(),
        device_config=DeviceConfig(device="cpu"),
        max_in_flight_tokens=max_in_flight_tokens,
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            original_max_model_len=original_max_model_len,
            supports_kv_cache_grouping=False,
        ),
        parallel_config=ParallelConfig(),
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        kv_transfer_config=None,
    )
    return make_stub_runner(
        model_args=model_args,
        num_layers=num_layers,
        num_kv_cache_layers=num_layers,
        num_kv_heads=sliding_kv_heads,
        head_dim=512,
        kv_cache_dtype=mx.bfloat16,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        vllm_config=vllm_config,
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=object()) for _ in range(num_layers)]
        ),
        _model_adapter=adapter,
        kv_heads_per_layer=kv_heads_per_layer,
        head_dim_per_layer=head_dim_per_layer,
        sliding_window_per_layer=sliding_windows,
    )


# Tiny mlx-lm Nemotron-H ModelArgs shared by the real-module tests.
NEMOTRON_H_TINY_ARGS: dict[str, Any] = {
    "model_type": "nemotron_h",
    "vocab_size": 100,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "max_position_embeddings": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "attention_bias": False,
    "mamba_num_heads": 4,
    "mamba_head_dim": 8,
    "mamba_proj_bias": False,
    "ssm_state_size": 32,
    "conv_kernel": 4,
    "n_groups": 2,
    "mlp_bias": False,
    "layer_norm_epsilon": 1e-5,
    "use_bias": False,
    "use_conv_bias": True,
    "hybrid_override_pattern": "M*",
}


# Production family policy and state kind, resolved through the family table from
# the smallest valid hybrid layout so tests cannot drift from what production
# installs.
_GDN_PLAN = build_hybrid_runtime_plan(
    {
        "model_type": "qwen3_5",
        "full_attention_interval": 2,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
        "linear_conv_kernel_dim": 1,
    },
    2,
    (torch.float16, torch.float32),
)
_GDN_FAMILY_SPEC = _GDN_PLAN.family
(_GDN_STATE,) = _GDN_PLAN.state_kinds


def make_bailing_hybrid_plan(
    num_layers: int,
    *,
    state_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.float32),
    **overrides: Any,
) -> HybridRuntimePlan:
    """Build a small Bailing V3 plan through the production family owner."""
    return build_hybrid_runtime_plan(
        {
            "model_type": "bailing_hybrid",
            "layer_group_size": 2,
            "num_attention_heads": 2,
            "head_dim": 4,
            "short_conv_kernel_size": 3,
            "no_kda_lora": True,
            "kda_safe_gate": True,
            **overrides,
        },
        num_layers,
        state_dtypes,
    )


def make_gdn_hybrid_plan(
    num_layers: int,
    attention_indices: Iterable[int],
    *,
    conv_kernel_dim: int,
    conv_dim: int,
    num_v_heads: int,
    value_head_dim: int,
    key_head_dim: int,
    state_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.float32),
) -> HybridRuntimePlan:
    """Build a GDN hybrid plan with explicit topology and geometry."""
    attention = frozenset(attention_indices)
    layer_plan = HybridLayerPlan(
        layer_roles=tuple(
            ATTENTION_LAYER if i in attention else STATE_LAYER
            for i in range(num_layers)
        )
    )
    return HybridRuntimePlan(
        layers=layer_plan,
        family=_GDN_FAMILY_SPEC,
        state_kinds=(
            StateKindPlan(
                spec=_GDN_STATE.spec,
                layer_indices=layer_plan.state_indices,
                geometry=RecurrentStateGeometry(
                    conv_kernel_dim=conv_kernel_dim,
                    conv_dim=conv_dim,
                    num_v_heads=num_v_heads,
                    value_head_dim=value_head_dim,
                    key_head_dim=key_head_dim,
                ),
                state_dtypes=state_dtypes,
            ),
        ),
    )


def make_nemotron_hybrid_plan(
    pattern: str,
    *,
    state_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.float32),
) -> HybridRuntimePlan:
    """Build a Nemotron-H plan for ``pattern`` through the family table."""
    return build_hybrid_runtime_plan(
        {**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": pattern},
        len(pattern),
        state_dtypes,
    )


def make_gdn_shortconv_hybrid_plan() -> HybridRuntimePlan:
    """Build a plan with GDN state on layer 0 and ShortConv state on layer 1."""
    return HybridRuntimePlan(
        layers=HybridLayerPlan(layer_roles=(STATE_LAYER, STATE_LAYER, ATTENTION_LAYER)),
        family=StateFamilySpec(label="gdn+conv", supports_prefix_caching=False),
        state_kinds=(
            StateKindPlan(
                spec=GDN_STATE_KIND,
                layer_indices=(0,),
                geometry=RecurrentStateGeometry(
                    conv_kernel_dim=2,
                    conv_dim=4,
                    num_v_heads=1,
                    value_head_dim=4,
                    key_head_dim=32,
                ),
                state_dtypes=(torch.float32, torch.float32),
            ),
            StateKindPlan(
                spec=SHORTCONV_STATE_KIND,
                layer_indices=(1,),
                geometry=ConvStateGeometry(conv_kernel_dim=2, conv_dim=4),
                state_dtypes=(torch.float32,),
            ),
        ),
    )


class DenseStateViews(list[mx.array]):
    """Dense test storage with the same row-read contract as CacheViews."""

    def gather_rows(self, layer_idx: int, ids: mx.array) -> mx.array:
        """Read selected rows from one layer."""
        return self[layer_idx][ids]


def make_state_cache(
    *,
    num_layers,
    max_seqs,
    conv_kernel_dim,
    conv_dim,
    num_v_heads=None,
    value_head_dim=None,
    key_head_dim=None,
    dtype=mx.float16,
    recurrent_dtype=mx.float32,
):
    from vllm_metal.attention.caches.state_cache import PagedStateCache

    states = [
        DenseStateViews(
            mx.zeros((max_seqs, conv_kernel_dim - 1, conv_dim), dtype=dtype)
            for _ in range(num_layers)
        )
    ]
    if num_v_heads is not None:
        states.append(
            DenseStateViews(
                mx.zeros(
                    (max_seqs, num_v_heads, value_head_dim, key_head_dim),
                    dtype=recurrent_dtype,
                )
                for _ in range(num_layers)
            )
        )
    return PagedStateCache(states)


def make_kv_cache(
    num_layers,
    num_kv_heads,
    head_dim,
    num_blocks,
    block_size,
    dtype=mx.float16,
    turboquant=False,
    k_quant=None,
    v_quant=None,
    *,
    kv_heads_per_layer=None,
    head_dim_per_layer=None,
    sliding_window_per_layer=None,
):
    """Zeroed ``MetalPagedKVCache`` bound to vLLM-allocated storage, as serving
    binds it. Layers of one shape share a cache group; groups share a page size.
    """
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        ManagerConfig,
    )

    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.cache_policy import TurboQuantAttentionSpec

    torch_dtype = {
        mx.float16: torch.float16,
        mx.bfloat16: torch.bfloat16,
        mx.float32: torch.float32,
    }[dtype]
    shapes = zip(
        kv_heads_per_layer or [num_kv_heads] * num_layers,
        head_dim_per_layer or [head_dim] * num_layers,
        sliding_window_per_layer or [-1] * num_layers,
        strict=True,
    )
    names_by_shape: dict[tuple[int, int, int], list[str]] = {}
    for i, shape in enumerate(shapes):
        names_by_shape.setdefault(shape, []).append(f"layers.{i}")
    groups = []
    for (heads, size, window), names in names_by_shape.items():
        common = {"block_size": block_size, "num_kv_heads": heads, "head_size": size}
        if turboquant:
            spec = TurboQuantAttentionSpec(
                **common,
                dtype=torch.int8,
                k_quant=k_quant,
                v_quant=v_quant or "q3_0",
            )
        else:
            spec = AttentionSpec(**common, dtype=torch_dtype)
        manager = (
            ManagerConfig(
                SlidingWindowManager, SlidingWindowManager.Params(sliding_window=window)
            )
            if window > 0 and not turboquant
            else ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
        )
        groups.append(
            KVCacheGroup(
                kv_cache_specs=dict.fromkeys(names, spec),
                manager_config=manager,
                block_size=spec.block_size,
            )
        )

    vllm_config = VllmConfig()
    record_kv_cache_layout(vllm_config.cache_config, KV_CACHE_LAYOUT)
    config = get_kv_cache_config_from_groups(
        vllm_config,
        groups,
        num_blocks=num_blocks,
    )
    config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
    assert config.num_blocks == num_blocks, (config.num_blocks, num_blocks)
    storage = KVCacheStorage(config)
    for tensor in storage.tensors.values():
        tensor.zero_()
    names = [f"layers.{i}" for i in range(num_layers)]
    return MetalPagedKVCache.from_upstream(storage, names, dtype=dtype)


def make_sdpa_runtime(
    *,
    num_layers,
    num_kv_heads,
    head_dim,
    num_blocks,
    block_size,
    dtype,
    cache_idx_map=None,
    kv_heads_per_layer=None,
    head_dim_per_layer=None,
    sliding_window_per_layer=None,
):
    """SDPA runtime over a :func:`make_kv_cache` cache.

    Serving binds runtimes from vLLM's ``KVCacheConfig``
    (``initialize_from_config``); unit fixtures size a pool directly.
    """
    from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime

    runtime = SDPAPagedAttentionRuntime(
        block_size=block_size,
        dtype=dtype,
        cache_idx_map=cache_idx_map,
        sliding_window_per_layer=sliding_window_per_layer,
    )
    runtime._cache = make_kv_cache(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_blocks=num_blocks,
        block_size=block_size,
        dtype=dtype,
        kv_heads_per_layer=kv_heads_per_layer,
        head_dim_per_layer=head_dim_per_layer,
        sliding_window_per_layer=sliding_window_per_layer,
    )
    return runtime


def make_mla_runtime(*, num_layers, latent_dim, num_blocks, block_size, dtype):
    """MLA runtime over a count-allocated latent cache (unit fixtures only)."""
    from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
    from vllm_metal.attention.runtime.mla import MLAPagedAttentionRuntime

    runtime = MLAPagedAttentionRuntime()
    runtime._cache = MLAPagedLatentCache(
        num_layers=num_layers,
        latent_dim=latent_dim,
        num_blocks=num_blocks,
        block_size=block_size,
        dtype=dtype,
    )
    return runtime


def adopt_draft_group(proposer, group_index, target_max_model_len):
    """Hand a draft proposer its scheduler group without a storage bind.

    Serving resolves both inside ``bind_paged_cache``; proposer unit fixtures
    wire their own caches and only need the group and context limit.
    """
    proposer._scheduler_group_index = group_index
    proposer._max_model_len = min(proposer._max_model_len, target_max_model_len)
