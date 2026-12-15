# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hybrid family: GDN state, the per-layer n-gram embedding (PLE) and QSA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.impls.ple import PLEPagedWrapper, is_ple_layer
from vllm_metal.attention.runtime.families.gdn import GDN_STATE_KIND, GDNHybridConfig
from vllm_metal.attention.runtime.hybrid_plan import (
    HybridLayerPlan,
    HybridRuntimePlan,
    NGramConvStateGeometry,
    QSAIndexerGeometry,
    StateFamilySpec,
    StateKindPlan,
    StateKindSpec,
)


@dataclass(frozen=True, slots=True)
class Qwen4PLEConfig:
    """PLE dims parsed once from the third-party model args boundary."""

    layer_ids: tuple[int, ...]
    ngram_size: int
    conv_kernel_size: int
    hidden_size: int
    hc_count: int

    @classmethod
    def from_model_args(cls, model_args: Mapping[str, Any]) -> Qwen4PLEConfig:
        try:
            return cls(
                layer_ids=tuple(model_args["ple_layer_ids"]),
                ngram_size=model_args["ngram_size"],
                conv_kernel_size=model_args["ple_conv_kernel_size"],
                hidden_size=model_args["hidden_size"],
                hc_count=model_args["hc_count"],
            )
        except KeyError as exc:
            raise ValueError(
                f"Qwen4 hybrid model args are missing required {exc.args[0]!r}."
            ) from exc

    def __post_init__(self) -> None:
        invalid_fields = [
            f"{name}={value!r}"
            for name, value in (
                ("ngram_size", self.ngram_size),
                ("ple_conv_kernel_size", self.conv_kernel_size),
                ("hidden_size", self.hidden_size),
                ("hc_count", self.hc_count),
                *(("ple_layer_ids", layer_id) for layer_id in self.layer_ids),
            )
            if type(value) is not int or value <= 0
        ]
        if invalid_fields:
            raise ValueError(
                "Qwen4 hybrid model args must be positive integers; invalid "
                f"{', '.join(invalid_fields)}."
            )
        if self.layer_ids and self.conv_kernel_size < 2:
            raise ValueError(
                "Qwen4 hybrid requires ple_conv_kernel_size >= 2 when ple_layer_ids "
                "is not empty so each PLE layer keeps a convolution tail, got "
                f"ple_conv_kernel_size={self.conv_kernel_size}."
            )

    def layer_indices(self) -> tuple[int, ...]:
        """Return the decoder layers hosting PLE; the config counts from 1."""
        return tuple(layer_id - 1 for layer_id in self.layer_ids)

    def state_geometry(self) -> NGramConvStateGeometry:
        return NGramConvStateGeometry(
            # mlx-vlm dilates the convolution by the n-gram size.
            conv_tail_len=(self.conv_kernel_size - 1) * self.ngram_size,
            conv_dim=self.hidden_size * self.hc_count,
            context_len=self.ngram_size - 1,
        )


@dataclass(frozen=True, slots=True)
class Qwen4QSAConfig:
    """QSA indexer dims parsed once from the third-party model args boundary."""

    n_heads: int
    head_dim: int
    compress_ratio: int
    token_budget: int

    @classmethod
    def from_model_args(cls, model_args: Mapping[str, Any]) -> Qwen4QSAConfig:
        try:
            return cls(
                n_heads=model_args["indexer_n_heads"],
                head_dim=model_args["indexer_head_dim"],
                compress_ratio=model_args["indexer_compress_ratio"],
                token_budget=model_args["indexer_budget"],
            )
        except KeyError as exc:
            raise ValueError(
                f"Qwen4 hybrid model args are missing required {exc.args[0]!r}."
            ) from exc

    def __post_init__(self) -> None:
        invalid_fields = [
            f"{name}={value!r}"
            for name, value in (
                ("indexer_n_heads", self.n_heads),
                ("indexer_head_dim", self.head_dim),
                ("indexer_compress_ratio", self.compress_ratio),
                ("indexer_budget", self.token_budget),
            )
            if type(value) is not int or value <= 0
        ]
        if invalid_fields:
            raise ValueError(
                "Qwen4 hybrid model args must be positive integers; invalid "
                f"{', '.join(invalid_fields)}."
            )

    def indexer_geometry(self) -> QSAIndexerGeometry:
        return QSAIndexerGeometry(
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            compress_ratio=self.compress_ratio,
            token_budget=self.token_budget,
        )


# vLLM names the text config qwen4_exp_text after vllm#71659's rewrite; mlx-vlm
# flattens qwen4_moe checkpoints as qwen4_moe_text.
QWEN4_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})

PLE_STATE_KIND = StateKindSpec(
    wrapper_cls=PLEPagedWrapper,
    is_state_module=is_ple_layer,
    mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    layer_name="ple",
    tp_replicated=True,
)


def _max_model_len(text_config: Any) -> int:
    """Return the longest context QSA attends in full, from its indexer settings.

    A query drops keys once it sees more than budget // ratio complete blocks,
    so the paged runtime's dense attention matches QSA up to this length.
    """
    if text_config.indexer_budget is None:
        raise NotImplementedError(
            "Qwen4 hybrid requires indexer_budget and indexer_compress_ratio to "
            "cap the context length, got indexer_budget=None."
        )
    return text_config.indexer_budget + text_config.indexer_compress_ratio - 1


QWEN4_FAMILY = StateFamilySpec(
    label="qwen4", supports_prefix_caching=False, max_model_len=_max_model_len
)


def build_qwen4_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
) -> HybridRuntimePlan:
    """Resolve GDN topology, the PLE layers' state and the QSA indexer geometry."""
    gdn_config = GDNHybridConfig.from_model_args(model_args)
    ple_config = Qwen4PLEConfig.from_model_args(model_args)
    qsa_config = Qwen4QSAConfig.from_model_args(model_args)
    layer_plan = HybridLayerPlan(layer_roles=gdn_config.layer_roles(num_layers))
    state_kinds = [
        StateKindPlan(
            spec=GDN_STATE_KIND,
            layer_indices=layer_plan.state_indices,
            geometry=gdn_config.state_geometry(),
            state_dtypes=state_dtypes,
        )
    ]
    if ple_config.layer_ids:
        state_kinds.append(
            StateKindPlan(
                spec=PLE_STATE_KIND,
                layer_indices=ple_config.layer_indices(),
                geometry=ple_config.state_geometry(),
                # Token ids are float32, exact below 2**24, because the state
                # scatter takes no int32 pools.
                state_dtypes=(state_dtypes[0], torch.float32),
            )
        )
    return HybridRuntimePlan(
        layers=layer_plan,
        family=QWEN4_FAMILY,
        state_kinds=tuple(state_kinds),
        qsa_indexer=qsa_config.indexer_geometry(),
    )
