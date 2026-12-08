# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the hybrid runtime plan, its GDN family owner and the
state-family factory."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch
from mlx_lm.models.bailing_moe_v3 import (
    BailingKDA,
    BailingMLA,
)
from mlx_lm.models.bailing_moe_v3 import (
    ModelArgs as BailingModelArgs,
)
from mlx_lm.models.nemotron_h import (
    Model,
    ModelArgs,
    NemotronHMamba2Mixer,
    NemotronHMLP,
)
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.stub_runner import (
    NEMOTRON_H_TINY_ARGS,
    initialize_hybrid_runtime,
    make_bailing_hybrid_plan,
    make_gdn_hybrid_plan,
    make_nemotron_hybrid_plan,
)
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.kda import KDAPagedAttentionWrapper
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.attention.impls.mamba2 import Mamba2PagedStateWrapper
from vllm_metal.attention.impls.mla import MLAPagedAttentionWrapper
from vllm_metal.attention.impls.sdpa_wrapper import SDPAPagedAttentionWrapper
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import (
    GDN_FAMILY,
    build_gdn_hybrid_plan,
)
from vllm_metal.attention.runtime.families.nemotron_h import (
    build_nemotron_h_hybrid_plan,
)
from vllm_metal.attention.runtime.families.shortconv import SHORTCONV_FAMILY
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    STATELESS_LAYER,
    ConvStateGeometry,
    HybridLayerPlan,
    HybridRuntimePlan,
    RecurrentStateGeometry,
    StateFamilyPlan,
    StateFamilySpec,
)

STATE_DTYPES = (torch.float16, torch.float32)

NEMOTRON_H_ARGS = {
    "model_type": "nemotron_h",
    "hybrid_override_pattern": ["M", "E", "M", "*", "-", "M"],
    "mamba_num_heads": 4,
    "mamba_head_dim": 8,
    "ssm_state_size": 32,
    "n_groups": 2,
    "conv_kernel": 4,
}

GDN_ARGS = {
    "model_type": "qwen3_5",
    "full_attention_interval": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
}


class _FakeSDPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.o_proj = nn.Linear(4, 4)


class _FakeGDN(nn.Module):
    num_k_heads = 1
    num_v_heads = 1

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(4, 4)
        self.conv1d = nn.Conv1d(4, 4, 2)


class _Layer(nn.Module):
    def __init__(self, attn: nn.Module, linear: bool) -> None:
        super().__init__()
        if linear:
            self.linear_attn = attn
        else:
            self.self_attn = attn


class _FakeModel(nn.Module):
    def __init__(self, roles: str) -> None:
        super().__init__()
        self.layers = [
            _Layer(_FakeGDN() if role == "s" else _FakeSDPA(), linear=(role == "s"))
            for role in roles
        ]


def _make_tiny_plan(state_dtypes=STATE_DTYPES) -> HybridRuntimePlan:
    """Four layers, attention at 1 and 3, geometry sized for the fakes."""
    return make_gdn_hybrid_plan(
        4,
        [1, 3],
        conv_kernel_dim=2,
        conv_dim=4,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=32,
        state_dtypes=state_dtypes,
    )


def _make_nemotron_runtime() -> HybridPagedAttentionRuntime:
    """Four real Nemotron-H blocks (M-*M) on an fp32 pool sized for the tiny args."""
    return HybridPagedAttentionRuntime(
        hybrid_plan=make_nemotron_hybrid_plan(
            "M-*M", state_dtypes=(torch.float32, torch.float32)
        ),
        dtype=mx.float32,
    )


def _make_runtime(state_dtypes=STATE_DTYPES) -> HybridPagedAttentionRuntime:
    return HybridPagedAttentionRuntime(
        hybrid_plan=_make_tiny_plan(state_dtypes),
        dtype=mx.float32,
    )


def _multi_family_plan() -> HybridRuntimePlan:
    """A GDN layer and a ShortConv layer assigned to distinct families."""
    gdn_geometry = RecurrentStateGeometry(
        conv_kernel_dim=3,
        conv_dim=4,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=32,
    )
    gdn = StateFamilyPlan(
        family=GDN_FAMILY,
        layers=(0,),
        geometry=gdn_geometry,
        state_dtypes=(torch.float16, torch.float32),
    )
    conv = StateFamilyPlan(
        family=SHORTCONV_FAMILY,
        layers=(1,),
        geometry=ConvStateGeometry(conv_kernel_dim=2, conv_dim=4),
        state_dtypes=(torch.float16,),
    )
    return HybridRuntimePlan(
        layers=HybridLayerPlan(layer_roles=(STATE_LAYER, STATE_LAYER, ATTENTION_LAYER)),
        family=GDN_FAMILY,
        geometry=gdn_geometry,
        state_dtypes=(torch.float16, torch.float32),
        state_families=(gdn, conv),
    )


class TestMultiFamilyPlanCarriers:
    def test_single_family_is_synthesized_from_the_legacy_fields(self) -> None:
        plan = _make_tiny_plan()

        assert len(plan.state_families) == 1
        family_plan = plan.state_families[0]
        assert family_plan.family is plan.family
        assert family_plan.layers == plan.layers.state_indices
        assert family_plan.state_dtypes == plan.state_dtypes

    def test_family_for_layer_returns_family_local_indices(self) -> None:
        plan = _multi_family_plan()

        gdn = plan.family_for_layer(0)
        conv = plan.family_for_layer(1)
        assert gdn is not None and gdn.family is GDN_FAMILY
        assert conv is not None and conv.family is SHORTCONV_FAMILY
        assert gdn.local_index(0) == 0
        assert conv.local_index(1) == 0
        assert plan.family_for_layer(2) is None
        assert plan.is_multi_family

    def test_state_cache_spec_rejects_multi_family(self) -> None:
        with pytest.raises(ValueError, match="exactly one state family"):
            _multi_family_plan().state_cache_spec(
                mamba_block_size=16,
                page_size_padded=None,
                mamba_cache_mode="none",
            )

    def test_supports_cache_mode_intersects_families(self) -> None:
        assert _multi_family_plan().supports_cache_mode("align")
        assert not _multi_family_plan().supports_cache_mode("unknown")

    def test_rejects_unassigned_state_layer(self) -> None:
        geometry = RecurrentStateGeometry(
            conv_kernel_dim=3,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
        )
        with pytest.raises(ValueError, match="covered by at least one"):
            HybridRuntimePlan(
                layers=HybridLayerPlan(
                    layer_roles=(STATE_LAYER, STATE_LAYER, ATTENTION_LAYER)
                ),
                family=GDN_FAMILY,
                geometry=geometry,
                state_dtypes=(torch.float16, torch.float32),
                state_families=(
                    StateFamilyPlan(
                        family=GDN_FAMILY,
                        layers=(0,),
                        geometry=geometry,
                        state_dtypes=(torch.float16, torch.float32),
                    ),
                ),
            )

    def test_rejects_component_count_mismatch(self) -> None:
        geometry = RecurrentStateGeometry(
            conv_kernel_dim=3,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
        )
        with pytest.raises(ValueError, match="components"):
            HybridRuntimePlan(
                layers=HybridLayerPlan(layer_roles=(STATE_LAYER, ATTENTION_LAYER)),
                family=SHORTCONV_FAMILY,
                geometry=geometry,
                state_dtypes=(torch.float16, torch.float32),
            )


class _FakeFamilyWrapper(nn.Module):
    def __init__(self, inner, layer_idx, cache_idx, state_cache) -> None:
        super().__init__()
        self.inner = inner
        self.layer_idx = layer_idx
        self.cache_idx = cache_idx
        self.state_cache = state_cache

    def rebind_state_cache(self, state_cache, *, cache_idx: int) -> None:
        self.state_cache = state_cache
        self.cache_idx = cache_idx


class _KindModule(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind


class _AttrLayer(nn.Module):
    def __init__(self, attr: str, module: nn.Module) -> None:
        super().__init__()
        setattr(self, attr, module)


class _TwoStateLayerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [
            _AttrLayer("linear_attn", _KindModule("a")),
            _AttrLayer("conv", _KindModule("b")),
        ]


def _fake_multi_family_plan() -> HybridRuntimePlan:
    geometry = RecurrentStateGeometry(
        conv_kernel_dim=3,
        conv_dim=4,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=32,
    )

    def family(label: str, layer_name: str) -> StateFamilySpec:
        return StateFamilySpec(
            label=label,
            wrapper_cls=_FakeFamilyWrapper,
            is_state_module=lambda module: getattr(module, "kind", None) == label,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            supported_cache_modes=("none",),
            layer_name=layer_name,
        )

    first = family("a", "linear_attn")
    second = family("b", "conv")
    return HybridRuntimePlan(
        layers=HybridLayerPlan(layer_roles=(STATE_LAYER, STATE_LAYER)),
        family=first,
        geometry=geometry,
        state_dtypes=(torch.float16, torch.float32),
        state_families=(
            StateFamilyPlan(first, (0,), geometry, (torch.float16, torch.float32)),
            StateFamilyPlan(second, (1,), geometry, (torch.float16, torch.float32)),
        ),
    )


def test_multi_family_patch_routes_each_layer_to_its_family_cache() -> None:
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=_fake_multi_family_plan(), dtype=mx.float32
    )
    runtime._cache = SimpleNamespace(block_size=4)
    first_cache, second_cache = object(), object()

    class _Unit:
        def __init__(self, cache) -> None:
            self.cache = cache

    class _Coordinator:
        def unit_for_module(self, layer_idx: int, layer_name: str) -> _Unit:
            return _Unit(first_cache if layer_name == "linear_attn" else second_cache)

    runtime._state = _Coordinator()
    model = _TwoStateLayerModel()

    assert runtime.patch_model(model) == 2

    assert isinstance(model.layers[0].linear_attn, _FakeFamilyWrapper)
    assert model.layers[0].linear_attn.state_cache is first_cache
    assert model.layers[0].linear_attn.cache_idx == 0
    assert isinstance(model.layers[1].conv, _FakeFamilyWrapper)
    assert model.layers[1].conv.state_cache is second_cache
    assert model.layers[1].conv.cache_idx == 0


class _SameLayerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = _AttrLayer("linear_attn", _KindModule("a"))
        layer.ple = _KindModule("b")
        self.layers = [layer]


def _same_layer_multi_family_plan(*, with_attention: bool = False) -> HybridRuntimePlan:
    geometry = RecurrentStateGeometry(
        conv_kernel_dim=3,
        conv_dim=4,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=32,
    )

    def family(label: str, layer_name: str) -> StateFamilySpec:
        return StateFamilySpec(
            label=label,
            wrapper_cls=_FakeFamilyWrapper,
            is_state_module=lambda module: getattr(module, "kind", None) == label,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            supported_cache_modes=("none",),
            layer_name=layer_name,
        )

    first = family("a", "linear_attn")
    second = family("b", "ple")
    roles = (STATE_LAYER, ATTENTION_LAYER) if with_attention else (STATE_LAYER,)
    return HybridRuntimePlan(
        layers=HybridLayerPlan(layer_roles=roles),
        family=first,
        geometry=geometry,
        state_dtypes=(torch.float16, torch.float32),
        state_families=(
            StateFamilyPlan(first, (0,), geometry, (torch.float16, torch.float32)),
            StateFamilyPlan(second, (0,), geometry, (torch.float16, torch.float32)),
        ),
    )


def test_one_layer_can_host_two_families() -> None:
    plan = _same_layer_multi_family_plan()

    assert [p.family.label for p in plan.families_for_layer(0)] == ["a", "b"]
    assert plan.family_for_module(0, "ple").family.label == "b"
    with pytest.raises(ValueError, match="multiple state families"):
        plan.family_for_layer(0)


def test_patch_model_wraps_two_families_on_one_layer() -> None:
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=_same_layer_multi_family_plan(), dtype=mx.float32
    )
    runtime._cache = SimpleNamespace(block_size=4)
    first_cache, second_cache = object(), object()

    class _Unit:
        def __init__(self, cache) -> None:
            self.cache = cache

    class _Coordinator:
        def unit_for_module(self, layer_idx: int, layer_name: str) -> _Unit:
            return _Unit(first_cache if layer_name == "linear_attn" else second_cache)

    runtime._state = _Coordinator()
    model = _SameLayerModel()

    assert runtime.patch_model(model) == 2

    layer = model.layers[0]
    assert isinstance(layer.linear_attn, _FakeFamilyWrapper)
    assert layer.linear_attn.state_cache is first_cache
    assert layer.linear_attn.cache_idx == 0
    assert isinstance(layer.ple, _FakeFamilyWrapper)
    assert layer.ple.state_cache is second_cache
    assert layer.ple.cache_idx == 0


def test_same_layer_multi_family_uses_real_managers() -> None:
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=_same_layer_multi_family_plan(with_attention=True),
        dtype=mx.float16,
    )

    initialize_hybrid_runtime(runtime, 8)

    assert len(runtime._state.units) == 2
    first = runtime._state.unit_for_module(0, "linear_attn")
    second = runtime._state.unit_for_module(0, "ple")
    # vLLM packs each state layer into its own scheduler group here, so the
    # two families on layer 0 still occupy distinct group ordinals.
    assert len(runtime.state_scheduler_group_indices()) == 2
    assert first.cache.conv_states[0].shape == second.cache.conv_states[0].shape

    ctx = PagedAttentionContext(slot_mapping=[])
    runtime.populate_step_context(
        req_ids=["r"],
        ctx=ctx,
        state_block_ids=[[[0], [0]]],
        step_positions=[(0, 1)],
    )
    assert ctx.state_group_slot_mappings == ([0], [0])

    pending = mx.zeros((1, 2, 4), dtype=mx.float16)
    first.cache.set_pending_conv_state(0, [0], pending)
    second.cache.set_pending_conv_state(0, [0], pending)
    # Copying blocks flushes pending state for every family before the CoW.
    runtime.copy_blocks([(0, 1)])
    assert first.cache.pending_conv_states[0] is None
    assert second.cache.pending_conv_states[0] is None

    runtime.zero_blocks([0])
    runtime.release_requests({"r"})
    runtime.materialize_pending_state()


def test_multi_family_initialize_builds_one_cache_per_family() -> None:
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=_multi_family_plan(), dtype=mx.float16
    )

    initialize_hybrid_runtime(runtime, 8)

    assert len(runtime._state.units) == 2
    gdn = runtime._state.unit_for_layer(0)
    conv = runtime._state.unit_for_layer(1)
    assert gdn.plan.family.label == "gdn"
    assert conv.plan.family.label == "shortconv"
    assert len(gdn.cache.conv_states) == 1
    assert len(gdn.cache.recurrent_states) == 1
    assert len(conv.cache.conv_states) == 1
    assert conv.cache.recurrent_states == []
    with pytest.raises(RuntimeError, match="multi-family"):
        _ = runtime.state_cache
    with pytest.raises(RuntimeError, match="multi-family"):
        _ = runtime.state_manager
    with pytest.raises(NotImplementedError, match="exactly one state family"):
        runtime.spec_verify_cache()


class TestGdnPlanDecision:
    def test_topology_follows_the_interval_rule(self) -> None:
        plan = build_gdn_hybrid_plan(GDN_ARGS, 8, STATE_DTYPES)

        assert plan.layers.attention_indices == (3, 7)
        assert plan.layers.state_indices == (0, 1, 2, 4, 5, 6)
        assert plan.layers.num_attention == 2
        assert plan.layers.num_state == 6
        assert plan.layers.layer_roles == (
            STATE_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
        )

    def test_geometry_packs_qk_and_v_into_the_conv_stream(self) -> None:
        plan = build_gdn_hybrid_plan(GDN_ARGS, 8, STATE_DTYPES)

        # conv_dim = 2*32*2 + 4*16 = 192, hand-written.
        assert plan.geometry.conv_kernel_dim == 3
        assert plan.geometry.conv_dim == 192
        assert plan.geometry.num_v_heads == 4
        assert plan.geometry.value_head_dim == 16
        assert plan.geometry.key_head_dim == 32


class TestGdnPlanRejection:
    @pytest.mark.parametrize(
        "missing", ["linear_num_key_heads", "linear_conv_kernel_dim"]
    )
    def test_omitted_linear_dim_rejects_with_the_key_name(self, missing: str) -> None:
        args = {k: v for k, v in GDN_ARGS.items() if k != missing}
        expected = f"GDN hybrid model args are missing required {missing!r}."

        with pytest.raises(ValueError) as excinfo:
            build_gdn_hybrid_plan(args, 8, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(
        ("interval", "num_layers"),
        [(1, 8), (9, 8)],
        ids=["no_state_layers", "no_attention_layers"],
    )
    def test_interval_dropping_a_layer_role_rejects(
        self, interval: int, num_layers: int
    ) -> None:
        args = {**GDN_ARGS, "full_attention_interval": interval}
        expected = (
            "GDN hybrid requires 2 <= full_attention_interval <= num_layers so "
            "the model keeps both attention and state layers, got "
            f"full_attention_interval={interval} with num_layers={num_layers}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_gdn_hybrid_plan(args, num_layers, STATE_DTYPES)
        assert str(excinfo.value) == expected


class TestStateFamilyFactory:
    @pytest.mark.parametrize(
        "model_type",
        [
            "prism_hadamard_qwen35",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
            "qwen3_next",
        ],
    )
    def test_routes_gdn_model_types_to_the_gdn_family(self, model_type: str) -> None:
        plan = build_hybrid_runtime_plan(
            {**GDN_ARGS, "model_type": model_type}, 8, STATE_DTYPES
        )

        assert plan.family.label == "gdn"
        assert plan.layers.attention_indices == (3, 7)

    def test_overlapping_fields_of_an_unsupported_hybrid_still_reject(self) -> None:
        args = {**GDN_ARGS, "model_type": "falcon_h1", "mamba_num_heads": 8}
        expected = (
            "Metal hybrid runtime has no state family for model_type='falcon_h1'."
        )

        with pytest.raises(NotImplementedError) as excinfo:
            build_hybrid_runtime_plan(args, 8, STATE_DTYPES)
        assert str(excinfo.value) == expected

    def test_routes_nemotron_args_to_the_nemotron_family(self) -> None:
        plan = build_hybrid_runtime_plan(NEMOTRON_H_ARGS, 6, STATE_DTYPES)

        assert plan.family.label == "nemotron_h"
        assert plan.layers.layer_roles == (
            STATE_LAYER,
            STATELESS_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
            STATELESS_LAYER,
            STATE_LAYER,
        )

    def test_malformed_interval_is_a_gdn_error_not_a_miss(self) -> None:
        args = {**GDN_ARGS, "full_attention_interval": "4"}

        with pytest.raises(ValueError, match="must be positive integers"):
            build_hybrid_runtime_plan(args, 8, STATE_DTYPES)

    def test_routes_bailing_v3_to_the_kda_family(self) -> None:
        plan = make_bailing_hybrid_plan(5)

        assert plan.family.label == "kda"
        assert plan.layers.attention_indices == (1, 3, 4)
        assert plan.layers.state_indices == (0, 2)
        assert plan.geometry.state_shapes == ((2, 24), (2, 4, 4))


class TestNemotronHPlanDecision:
    def test_string_pattern_reads_as_characters(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            {**NEMOTRON_H_ARGS, "hybrid_override_pattern": "M*E"}, 3, STATE_DTYPES
        )

        assert plan.layers.layer_roles == (
            STATE_LAYER,
            ATTENTION_LAYER,
            STATELESS_LAYER,
        )

    def test_spec_is_mamba2_typed_with_fp32_state(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            NEMOTRON_H_ARGS, 6, (torch.bfloat16, torch.float32)
        )
        expected = MambaSpec(
            shapes=((3, 160), (4, 8, 32)),
            dtypes=(torch.bfloat16, torch.float32),
            block_size=2048,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.MAMBA2,
            mamba_cache_mode="none",
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
            mamba_cache_mode="none",
        )

        assert spec == expected

    def test_geometry_matches_the_built_mixer(self) -> None:
        plan = build_nemotron_h_hybrid_plan(NEMOTRON_H_TINY_ARGS, 2, STATE_DTYPES)
        mixer = NemotronHMamba2Mixer(ModelArgs(**NEMOTRON_H_TINY_ARGS))

        geometry = plan.geometry

        assert geometry.conv_kernel_dim == mixer.conv_kernel_size
        assert geometry.conv_dim == mixer.conv_dim
        assert geometry.num_v_heads == mixer.num_heads
        assert geometry.value_head_dim == mixer.head_dim
        assert geometry.key_head_dim == mixer.ssm_state_size

    def test_spec_shapes_match_vllm_mamba2_calculator(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            NEMOTRON_H_ARGS, 6, (torch.bfloat16, torch.float32)
        )
        expected = MambaStateShapeCalculator.mamba2_state_shape(
            tp_world_size=1,
            intermediate_size=32,
            n_groups=2,
            num_heads=4,
            head_dim=8,
            state_size=32,
            conv_kernel=4,
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
            mamba_cache_mode="none",
        )

        assert spec.shapes == expected


class TestNemotronHPlanRejection:
    @pytest.mark.parametrize("missing", ["hybrid_override_pattern", "n_groups"])
    def test_omitted_key_rejects_with_the_key_name(self, missing: str) -> None:
        args = {k: v for k, v in NEMOTRON_H_ARGS.items() if k != missing}
        expected = f"Nemotron-H hybrid model args are missing required {missing!r}."

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 6, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(("value", "shown"), [(0, "0"), ("32", "'32'")])
    def test_non_positive_or_non_int_dim_rejects(self, value, shown: str) -> None:
        args = {**NEMOTRON_H_ARGS, "ssm_state_size": value}
        expected = (
            "Nemotron-H hybrid model args must be positive integers; invalid "
            f"ssm_state_size={shown}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 6, STATE_DTYPES)
        assert str(excinfo.value) == expected

    def test_unknown_block_token_rejects(self) -> None:
        args = {**NEMOTRON_H_ARGS, "hybrid_override_pattern": "M*Z"}
        expected = "Nemotron-H hybrid_override_pattern must use M, *, - or E; got 'Z'."

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 3, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(
        "pattern", ["MEME", "*E*"], ids=["no_attention", "no_state"]
    )
    def test_pattern_missing_a_role_rejects(self, pattern: str) -> None:
        args = {**NEMOTRON_H_ARGS, "hybrid_override_pattern": pattern}
        expected = (
            "Nemotron-H hybrid requires both Mamba-2 ('M') and attention ('*') "
            f"blocks, got hybrid_override_pattern={pattern!r}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, len(pattern), STATE_DTYPES)
        assert str(excinfo.value) == expected


class TestStateCacheSpec:
    def test_spec_threads_geometry_family_and_mode(self) -> None:
        plan = make_gdn_hybrid_plan(
            4,
            [1, 3],
            conv_kernel_dim=3,
            conv_dim=192,
            num_v_heads=4,
            value_head_dim=16,
            key_head_dim=32,
        )
        expected = MambaSpec(
            shapes=((2, 192), (4, 16, 32)),
            dtypes=(torch.float16, torch.float32),
            block_size=2048,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            mamba_cache_mode="align",
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
            mamba_cache_mode="align",
        )

        assert spec == expected


class TestRuntimeUsesThePlan:
    def test_unsupported_cache_mode_rejects_with_the_family_label(self) -> None:
        expected = (
            "hybrid paged attention does not support mamba_cache_mode='all' "
            "for the 'gdn' state family (supported: ('none', 'align'))"
        )

        with pytest.raises(NotImplementedError) as excinfo:
            HybridPagedAttentionRuntime(
                hybrid_plan=_make_tiny_plan(),
                dtype=mx.float32,
                mamba_cache_mode="all",
            )
        assert str(excinfo.value) == expected

    def test_state_cache_is_sized_from_the_plan_geometry(self) -> None:
        runtime = _make_runtime((torch.float32, torch.bfloat16))

        initialize_hybrid_runtime(runtime, 2)

        state_cache = runtime.state_cache
        assert state_cache.conv_states[0].dtype == mx.float32
        assert state_cache.recurrent_states[0].dtype == mx.bfloat16
        assert state_cache.num_layers == 2
        assert state_cache.conv_states[0].shape == (2, 1, 4)
        assert state_cache.recurrent_states[0].shape == (2, 1, 4, 32)
        # Single-family GDN exposes its cache to verify-span rollback.
        assert runtime.spec_verify_cache() is state_cache


class TestHybridPatchModel:
    def test_installs_family_wrappers_at_plan_cache_indices(self) -> None:
        runtime = _make_runtime()
        initialize_hybrid_runtime(runtime, 2)
        model = _FakeModel("sasa")

        patched = runtime.patch_model(model)

        assert patched == 4
        sdpa_1 = model.layers[1].self_attn
        sdpa_3 = model.layers[3].self_attn
        gdn_0 = model.layers[0].linear_attn
        gdn_2 = model.layers[2].linear_attn
        assert isinstance(sdpa_1, SDPAPagedAttentionWrapper)
        assert isinstance(sdpa_3, SDPAPagedAttentionWrapper)
        assert isinstance(gdn_0, GDNPagedAttentionWrapper)
        assert isinstance(gdn_2, GDNPagedAttentionWrapper)
        assert sdpa_1._mk_cache_idx == 0
        assert sdpa_3._mk_cache_idx == 1
        assert gdn_0._gdn_cache_idx == 0
        assert gdn_2._gdn_cache_idx == 1
        assert gdn_0._gdn_state_cache is runtime.state_cache
        assert gdn_2._gdn_state_cache is runtime.state_cache

    def test_bailing_patches_mla_and_kda_on_shared_storage(self) -> None:
        args = BailingModelArgs(
            hidden_size=16,
            num_hidden_layers=2,
            layer_group_size=2,
            num_attention_heads=2,
            head_dim=4,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            short_conv_kernel_size=3,
            max_position_embeddings=32,
        )
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=make_bailing_hybrid_plan(
                2, state_dtypes=(torch.float32, torch.float32)
            ),
            dtype=mx.float32,
        )
        initialize_hybrid_runtime(
            runtime, 2, head_dim=args.kv_lora_rank + args.qk_rope_head_dim, mla=True
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(attention=BailingKDA(args)),
                    SimpleNamespace(attention=BailingMLA(args)),
                ]
            )
        )

        assert runtime.patch_model(model) == 2

        kda = model.model.layers[0].attention
        mla = model.model.layers[1].attention
        assert isinstance(kda, KDAPagedAttentionWrapper)
        assert isinstance(mla, MLAPagedAttentionWrapper)
        assert isinstance(runtime.kv_cache, MLAPagedLatentCache)
        assert kda._kda_cache_idx == 0
        assert mla._mla_layer_idx == 0
        assert runtime.kv_cache.latent_caches.storage is runtime.storage
        assert runtime.state_cache.conv_states.storage is runtime.storage
        assert runtime.state_cache.recurrent_states.storage is runtime.storage

    def test_repatch_rebinds_cached_wrappers_through_owner_methods(self) -> None:
        runtime_a = _make_runtime()
        initialize_hybrid_runtime(runtime_a, 2)
        model = _FakeModel("sasa")
        runtime_a.patch_model(model)
        wrapper_before = model.layers[0].linear_attn
        runtime_b = _make_runtime()
        initialize_hybrid_runtime(runtime_b, 2)

        patched = runtime_b.patch_model(model)

        assert patched == 4
        assert model.layers[0].linear_attn is wrapper_before
        assert wrapper_before._gdn_state_cache is runtime_b.state_cache
        assert wrapper_before._gdn_state_cache is not runtime_a.state_cache
        assert wrapper_before._gdn_cache_idx == 0

    def test_nemotron_layout_wraps_only_attention_and_mixers(self) -> None:
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        runtime = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime, 2, num_kv_heads=2)

        patched = runtime.patch_model(model)

        assert patched == 3
        assert isinstance(model.layers[0].mixer, Mamba2PagedStateWrapper)
        assert isinstance(model.layers[1].mixer, NemotronHMLP)
        assert isinstance(model.layers[2].mixer, SDPAPagedAttentionWrapper)
        assert isinstance(model.layers[3].mixer, Mamba2PagedStateWrapper)
        assert model.layers[0].mixer._mamba2_cache_idx == 0
        assert model.layers[3].mixer._mamba2_cache_idx == 1
        assert model.layers[3].mixer._mamba2_state_cache is runtime.state_cache

    def test_nemotron_repatch_rebinds_the_mixer_wrappers(self) -> None:
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        runtime_a = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime_a, 2, num_kv_heads=2)
        runtime_a.patch_model(model)
        wrapper_before = model.layers[3].mixer
        runtime_b = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime_b, 2, num_kv_heads=2)

        patched = runtime_b.patch_model(model)

        assert patched == 3
        assert model.layers[3].mixer is wrapper_before
        assert wrapper_before._mamba2_state_cache is runtime_b.state_cache
        assert wrapper_before._mamba2_cache_idx == 1

    def test_nemotron_state_pool_dtype_mismatch_rejects_at_patch_time(self) -> None:
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=make_nemotron_hybrid_plan(
                "M-*M", state_dtypes=(torch.bfloat16, torch.float32)
            ),
            dtype=mx.bfloat16,
        )
        initialize_hybrid_runtime(runtime, 2, num_kv_heads=2)
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        expected = (
            "state pool dtype mlx.core.bfloat16 does not match the layer 0 mixer "
            "dtype mlx.core.float32; pass --dtype matching the checkpoint so "
            "state and activations keep one dtype."
        )

        with pytest.raises(ValueError) as excinfo:
            runtime.patch_model(model)
        assert str(excinfo.value) == expected

    def test_unclassifiable_layer_rejects_with_the_family_label(self) -> None:
        runtime = _make_runtime()
        initialize_hybrid_runtime(runtime, 2)

        class _Mystery(nn.Module):
            pass

        model = _FakeModel("sasa")
        model.layers[2] = _Layer(_Mystery(), linear=True)

        with pytest.raises(RuntimeError, match="is not a 'gdn' state module"):
            runtime.patch_model(model)
