# SPDX-License-Identifier: Apache-2.0
"""Typed carriers for the hybrid paged runtime.

``HybridLayerPlan`` owns layer topology, ``StateKindPlan`` owns the layers,
dimensions and dtypes of one kind of state module, and ``StateFamilySpec``
owns per-family policy; a family owner in ``families/`` builds them into one
``HybridRuntimePlan``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias

import mlx.nn as nn
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_metal.attention.caches.state_cache import PagedStateCache

LayerRole: TypeAlias = Literal["attention", "state", "stateless"]

ATTENTION_LAYER: LayerRole = "attention"
STATE_LAYER: LayerRole = "state"
STATELESS_LAYER: LayerRole = "stateless"


class PagedStateWrapper(Protocol):
    """Construction and rebind contract for a state-family wrapper class."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None: ...

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class HybridLayerPlan:
    """Which model layers own paged KV pages, which own state, and which own neither.

    ``layer_roles`` is the single source of truth; index tuples and counts
    are derived from it on access.
    """

    layer_roles: tuple[LayerRole, ...]

    def __post_init__(self) -> None:
        if not self.layer_roles:
            raise ValueError("hybrid layer plan requires at least one layer")

    @property
    def attention_indices(self) -> tuple[int, ...]:
        return tuple(
            i for i, role in enumerate(self.layer_roles) if role == ATTENTION_LAYER
        )

    @property
    def state_indices(self) -> tuple[int, ...]:
        return tuple(
            i for i, role in enumerate(self.layer_roles) if role == STATE_LAYER
        )

    @property
    def num_attention(self) -> int:
        return len(self.attention_indices)

    @property
    def num_state(self) -> int:
        return len(self.state_indices)

    def is_attention_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` owns paged attention KV pages."""
        return self.layer_roles[layer_idx] == ATTENTION_LAYER

    def attention_cache_index(self, layer_idx: int) -> int:
        """Return the compact KV cache ordinal owned by an attention layer."""
        return self.attention_indices.index(layer_idx)


@dataclass(frozen=True, slots=True)
class RecurrentStateGeometry:
    """Per-layer recurrent state dimensions shared by conv and SSM pools."""

    conv_kernel_dim: int
    conv_dim: int
    num_v_heads: int
    value_head_dim: int
    key_head_dim: int

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        return (
            (self.conv_kernel_dim - 1, self.conv_dim),
            (self.num_v_heads, self.value_head_dim, self.key_head_dim),
        )


@dataclass(frozen=True, slots=True)
class ConvStateGeometry:
    """Convolution tail dimensions for a family with no recurrent SSM pool."""

    conv_kernel_dim: int
    conv_dim: int

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        return ((self.conv_kernel_dim - 1, self.conv_dim),)


@dataclass(frozen=True, slots=True)
class NGramConvStateGeometry:
    """Dilated convolution tail plus the token context of an n-gram embedding."""

    conv_tail_len: int
    conv_dim: int
    context_len: int

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        return ((self.conv_tail_len, self.conv_dim), (self.context_len,))


StateGeometry: TypeAlias = (
    RecurrentStateGeometry | ConvStateGeometry | NGramConvStateGeometry
)


@dataclass(frozen=True, slots=True)
class StateKindSpec:
    """How one kind of state module is detected, wrapped and named."""

    wrapper_cls: type[PagedStateWrapper]
    is_state_module: Callable[[Any], bool]
    mamba_type: MambaAttentionBackendEnum
    layer_name: str
    tp_replicated: bool = False


@dataclass(frozen=True, slots=True)
class StateFamilySpec:
    """Per-family policy that runtime gates read before a model is built."""

    label: str
    supports_prefix_caching: bool
    max_model_len: int | None = None


@dataclass(frozen=True, slots=True)
class StateKindPlan:
    """The layers hosting one kind of state module and the state they own."""

    spec: StateKindSpec
    layer_indices: tuple[int, ...]
    geometry: StateGeometry
    state_dtypes: tuple[torch.dtype, ...]

    def __post_init__(self) -> None:
        if len(self.state_dtypes) != len(self.geometry.state_shapes):
            raise ValueError(
                f"{self.spec.layer_name} state geometry has "
                f"{len(self.geometry.state_shapes)} tensors, but upstream resolved "
                f"{len(self.state_dtypes)} state dtypes"
            )

    @property
    def layer_names(self) -> tuple[str, ...]:
        """Return the scheduler layer names of this kind's state modules."""
        return tuple(f"layers.{i}.{self.spec.layer_name}" for i in self.layer_indices)

    def state_cache_spec(
        self,
        *,
        mamba_block_size: int,
        page_size_padded: int | None,
    ) -> MambaSpec:
        """Build the scheduler-visible state spec for one layer of this kind."""
        return MambaSpec(
            shapes=self.geometry.state_shapes,
            dtypes=self.state_dtypes,
            block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            mamba_type=self.spec.mamba_type,
            tp_replicated=self.spec.tp_replicated,
        )


@dataclass(frozen=True, slots=True)
class HybridRuntimePlan:
    """Everything the hybrid runtime and cache sizing need for one model."""

    layers: HybridLayerPlan
    family: StateFamilySpec
    state_kinds: tuple[StateKindPlan, ...]

    def __post_init__(self) -> None:
        modules = [
            (layer_idx, kind_plan.spec.layer_name)
            for kind_plan in self.state_kinds
            for layer_idx in kind_plan.layer_indices
        ]
        if len(set(modules)) != len(modules):
            raise ValueError(
                f"{self.family.label} state kinds claim the same module twice"
            )
        hosting_layers = sorted({layer_idx for layer_idx, _ in modules})
        if hosting_layers != list(self.layers.state_indices):
            raise ValueError(
                f"{self.family.label} state kinds cover layers {hosting_layers}, "
                f"but the state layers are {list(self.layers.state_indices)}"
            )

    def state_kind(self, spec: StateKindSpec) -> StateKindPlan | None:
        """Return the plan for state kind ``spec``, or None when the model has none."""
        return next((plan for plan in self.state_kinds if plan.spec == spec), None)
