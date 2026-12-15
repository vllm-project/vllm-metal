# SPDX-License-Identifier: Apache-2.0
"""GDN linear-attention state family (Qwen3.5 / Qwen3.6, Qwen3-Next)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.impls.linear import (
    GDNPagedAttentionWrapper,
    is_linear_attention,
)
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    HybridLayerPlan,
    HybridRuntimePlan,
    LayerRole,
    RecurrentStateGeometry,
    StateFamilySpec,
    StateKindPlan,
    StateKindSpec,
)


@dataclass(frozen=True, slots=True)
class GDNHybridConfig:
    """GDN dims parsed once from the third-party model args boundary."""

    full_attention_interval: int
    layer_types: tuple[str, ...] | None
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_dim: int

    @classmethod
    def from_model_args(cls, model_args: Mapping[str, Any]) -> GDNHybridConfig:
        try:
            layer_types = model_args.get("layer_types")
            return cls(
                full_attention_interval=model_args["full_attention_interval"],
                layer_types=tuple(layer_types) if layer_types else None,
                num_key_heads=model_args["linear_num_key_heads"],
                num_value_heads=model_args["linear_num_value_heads"],
                key_head_dim=model_args["linear_key_head_dim"],
                value_head_dim=model_args["linear_value_head_dim"],
                conv_kernel_dim=model_args["linear_conv_kernel_dim"],
            )
        except KeyError as exc:
            raise ValueError(
                f"GDN hybrid model args are missing required {exc.args[0]!r}."
            ) from exc

    def __post_init__(self) -> None:
        invalid_fields = [
            f"{name}={value!r}"
            for name, value in (
                ("full_attention_interval", self.full_attention_interval),
                ("linear_num_key_heads", self.num_key_heads),
                ("linear_num_value_heads", self.num_value_heads),
                ("linear_key_head_dim", self.key_head_dim),
                ("linear_value_head_dim", self.value_head_dim),
                ("linear_conv_kernel_dim", self.conv_kernel_dim),
            )
            if type(value) is not int or value <= 0
        ]
        if invalid_fields:
            raise ValueError(
                "GDN hybrid model args must be positive integers; invalid "
                f"{', '.join(invalid_fields)}."
            )

    def layer_roles(self, num_layers: int) -> tuple[LayerRole, ...]:
        if self.layer_types is not None:
            if len(self.layer_types) != num_layers:
                raise ValueError(
                    "GDN hybrid layer_types has "
                    f"{len(self.layer_types)} entries for {num_layers} layers."
                )
            return tuple(
                ATTENTION_LAYER if layer_type == "full_attention" else STATE_LAYER
                for layer_type in self.layer_types
            )
        interval = self.full_attention_interval
        if not 2 <= interval <= num_layers:
            raise ValueError(
                "GDN hybrid requires 2 <= full_attention_interval <= num_layers so "
                "the model keeps both attention and state layers, got "
                f"full_attention_interval={interval} with num_layers={num_layers}."
            )
        return tuple(
            ATTENTION_LAYER if (i + 1) % interval == 0 else STATE_LAYER
            for i in range(num_layers)
        )

    def state_geometry(self) -> RecurrentStateGeometry:
        return RecurrentStateGeometry(
            conv_kernel_dim=self.conv_kernel_dim,
            # GDN packs q/k at key_dim and v at value_dim into one conv stream.
            conv_dim=self.num_key_heads * self.key_head_dim * 2
            + self.num_value_heads * self.value_head_dim,
            num_v_heads=self.num_value_heads,
            value_head_dim=self.value_head_dim,
            key_head_dim=self.key_head_dim,
        )


# mlx-lm names the text-only loads by the outer config; mlx-vlm flattens the
# nested text config, so the same family also arrives as the ``_text`` types.
GDN_MODEL_TYPES = frozenset(
    {
        "prism_hadamard_qwen35",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    }
)

GDN_STATE_KIND = StateKindSpec(
    wrapper_cls=GDNPagedAttentionWrapper,
    is_state_module=is_linear_attention,
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    layer_name="linear_attn",
)

GDN_FAMILY = StateFamilySpec(label="gdn", supports_prefix_caching=True)


def build_gdn_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
) -> HybridRuntimePlan:
    """Resolve GDN layer topology and recurrent geometry from model args."""
    gdn_config = GDNHybridConfig.from_model_args(model_args)
    layer_plan = HybridLayerPlan(layer_roles=gdn_config.layer_roles(num_layers))
    return HybridRuntimePlan(
        layers=layer_plan,
        family=GDN_FAMILY,
        state_kinds=(
            StateKindPlan(
                spec=GDN_STATE_KIND,
                layer_indices=layer_plan.state_indices,
                geometry=gdn_config.state_geometry(),
                state_dtypes=state_dtypes,
            ),
        ),
    )
