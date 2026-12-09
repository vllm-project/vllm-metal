# SPDX-License-Identifier: Apache-2.0
"""LFM ShortConv state family, including MoE and sliding-attention variants."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.impls.shortconv import ShortConvPagedWrapper, is_shortconv
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    ConvStateGeometry,
    HybridLayerPlan,
    HybridRuntimePlan,
    StateFamilySpec,
    StateKindPlan,
    StateKindSpec,
)

SHORTCONV_MODEL_TYPES = frozenset({"lfm2", "lfm2_moe", "lfm3"})

SHORTCONV_STATE_KIND = StateKindSpec(
    wrapper_cls=ShortConvPagedWrapper,
    is_state_module=is_shortconv,
    mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    layer_name="conv",
)

SHORTCONV_FAMILY = StateFamilySpec(label="shortconv", supports_prefix_caching=True)


def build_shortconv_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
) -> HybridRuntimePlan:
    """Resolve explicit attention/conv layer roles and the pre-conv tail shape."""
    layer_types = model_args.get("layer_types")
    if layer_types is None:
        # Older LFM2 configs enumerate attention indices instead. mlx-lm's
        # decoder uses these same indices when it constructs the layers.
        attention_indices = model_args.get("full_attn_idxs")
        if attention_indices is None:
            raise ValueError(
                "ShortConv model args require layer_types or full_attn_idxs"
            )
        layer_types = [
            "full_attention" if i in attention_indices else "conv"
            for i in range(num_layers)
        ]
    if len(layer_types) != num_layers:
        raise ValueError("ShortConv layer_types must contain one entry per model layer")
    attention_types = {"full_attention", "sliding_attention"}
    unsupported = set(layer_types) - {"conv", *attention_types}
    if unsupported:
        raise ValueError(f"Unsupported ShortConv layer_types: {sorted(unsupported)}")
    if "conv" not in layer_types or not (set(layer_types) & attention_types):
        raise ValueError(
            "ShortConv hybrid requires both attention and convolution layers"
        )
    attention_indices = model_args.get("full_attn_idxs")
    if attention_indices is not None and set(attention_indices) != {
        i for i, role in enumerate(layer_types) if role in attention_types
    }:
        # mlx-lm constructs layers from full_attn_idxs when both are present.
        # Do not report a different state/KV topology to the scheduler.
        raise ValueError("ShortConv layer_types and full_attn_idxs disagree")
    kernel = model_args.get("conv_L_cache")
    width = model_args.get("hidden_size")
    if type(kernel) is not int or kernel < 2:
        raise ValueError("ShortConv conv_L_cache must be an integer >= 2")
    if type(width) is not int or width <= 0:
        raise ValueError("ShortConv hidden_size must be a positive integer")
    layer_plan = HybridLayerPlan(
        layer_roles=tuple(
            ATTENTION_LAYER if role in attention_types else STATE_LAYER
            for role in layer_types
        )
    )
    return HybridRuntimePlan(
        layers=layer_plan,
        family=SHORTCONV_FAMILY,
        state_kinds=(
            StateKindPlan(
                spec=SHORTCONV_STATE_KIND,
                layer_indices=layer_plan.state_indices,
                geometry=ConvStateGeometry(conv_kernel_dim=kernel, conv_dim=width),
                state_dtypes=state_dtypes,
            ),
        ),
    )
