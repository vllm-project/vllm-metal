# SPDX-License-Identifier: Apache-2.0
"""Typed carriers for the hybrid paged runtime.

``HybridLayerPlan`` owns layer topology, ``StateFamilyPlan`` owns one family's
layers, geometry and dtypes, and ``StateFamilySpec`` owns per-family policy; a
family owner in ``families/`` builds them into one ``HybridRuntimePlan``.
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

    def is_state_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` is owned by the state runtime."""
        return self.layer_roles[layer_idx] == STATE_LAYER

    def is_attention_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` owns paged attention KV pages."""
        return self.layer_roles[layer_idx] == ATTENTION_LAYER

    def attention_cache_index(self, layer_idx: int) -> int:
        """Return the compact KV cache ordinal owned by an attention layer."""
        return self.attention_indices.index(layer_idx)

    def state_cache_index(self, layer_idx: int) -> int:
        """Return the compact state ordinal owned by a state layer.

        This is the union ordinal across every state layer, kept for the
        single-family path. Multi-family callers use
        ``HybridRuntimePlan.family_for_layer(...).local_index(...)``.
        """
        return self.state_indices.index(layer_idx)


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


StateGeometry: TypeAlias = RecurrentStateGeometry | ConvStateGeometry


@dataclass(frozen=True, slots=True)
class StateFamilySpec:
    """Per-family implementation: how state layers are detected and wrapped."""

    label: str
    wrapper_cls: type[PagedStateWrapper]
    is_state_module: Callable[[Any], bool]
    mamba_type: MambaAttentionBackendEnum
    supported_cache_modes: tuple[str, ...]
    layer_name: str
    # Number of state tensors the family binds per layer.
    component_count: int = 2
    # Whether the family implements verify-span staging and rollback.
    supports_spec_verify: bool = False


@dataclass(frozen=True, slots=True)
class StateFamilyPlan:
    """One family's layers and the geometry/dtypes that size their state.

    ``layers`` may overlap across families when a decoder layer hosts more
    than one state module (for example GDN and PLE on the same layer).
    """

    family: StateFamilySpec
    layers: tuple[int, ...]
    geometry: StateGeometry
    state_dtypes: tuple[torch.dtype, ...]

    def local_index(self, layer_idx: int) -> int:
        """Return the family-local compact state ordinal for ``layer_idx``."""
        return self.layers.index(layer_idx)

    def state_cache_spec(
        self,
        *,
        mamba_block_size: int,
        page_size_padded: int | None,
        mamba_cache_mode: str,
    ) -> MambaSpec:
        """Build the scheduler-visible state spec for one family layer."""
        return MambaSpec(
            shapes=self.geometry.state_shapes,
            dtypes=self.state_dtypes,
            block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            mamba_type=self.family.mamba_type,
            mamba_cache_mode=mamba_cache_mode,
        )


def _validate_family_plan(plan: StateFamilyPlan) -> None:
    if not plan.family.layer_name:
        raise ValueError(f"state family {plan.family.label!r} requires a layer_name")
    if not plan.layers:
        raise ValueError(f"state family {plan.family.label!r} owns no layers")
    if list(plan.layers) != sorted(plan.layers) or len(set(plan.layers)) != len(
        plan.layers
    ):
        raise ValueError(
            f"state family {plan.family.label!r} layers must be strictly ascending"
        )
    if len(plan.state_dtypes) != len(plan.geometry.state_shapes):
        raise ValueError(
            f"{plan.family.label} state geometry has "
            f"{len(plan.geometry.state_shapes)} tensors, but {len(plan.state_dtypes)} "
            "state dtypes were resolved"
        )
    if len(plan.geometry.state_shapes) != plan.family.component_count:
        raise ValueError(
            f"{plan.family.label} state family declares "
            f"{plan.family.component_count} components, but its geometry has "
            f"{len(plan.geometry.state_shapes)} state tensors"
        )


@dataclass(frozen=True, slots=True)
class HybridRuntimePlan:
    """Everything the hybrid runtime and cache sizing need for one model.

    The singular ``family``/``geometry``/``state_dtypes`` fields remain the
    primary family for backward compatibility. ``state_families`` is the
    authoritative list and is synthesized from the singular fields when a
    single family builds the plan without passing it.
    """

    layers: HybridLayerPlan
    family: StateFamilySpec
    geometry: StateGeometry
    state_dtypes: tuple[torch.dtype, ...]
    state_families: tuple[StateFamilyPlan, ...] | None = None

    def __post_init__(self) -> None:
        families = self.state_families
        if families is None:
            if self.layers.state_indices:
                families = (
                    StateFamilyPlan(
                        family=self.family,
                        layers=self.layers.state_indices,
                        geometry=self.geometry,
                        state_dtypes=self.state_dtypes,
                    ),
                )
            else:
                families = ()
            object.__setattr__(self, "state_families", families)
        elif not families:
            raise ValueError("state_families must not be empty")

        primary = families[0]
        if (primary.family, primary.geometry, primary.state_dtypes) != (
            self.family,
            self.geometry,
            self.state_dtypes,
        ):
            raise ValueError(
                "HybridRuntimePlan primary family must match the singular "
                "family/geometry/state_dtypes fields"
            )

        assigned_modules: dict[tuple[int, str], StateFamilyPlan] = {}
        labels: set[str] = set()
        covered_layers: set[int] = set()
        for plan in families:
            _validate_family_plan(plan)
            if plan.family.label in labels:
                raise ValueError(
                    f"duplicate state family {plan.family.label!r} in one plan"
                )
            labels.add(plan.family.label)
            for layer_idx in plan.layers:
                if not self.layers.is_state_layer(layer_idx):
                    raise ValueError(
                        f"state family {plan.family.label!r} owns layer {layer_idx}, "
                        "which is not a state layer in the hybrid plan"
                    )
                module_key = (layer_idx, plan.family.layer_name)
                if module_key in assigned_modules:
                    raise ValueError(
                        f"state module layers.{layer_idx}.{plan.family.layer_name} "
                        "is assigned to more than one state family"
                    )
                assigned_modules[module_key] = plan
                covered_layers.add(layer_idx)

        if covered_layers != set(self.layers.state_indices):
            raise ValueError(
                "every state layer must be covered by at least one state family; "
                f"covered {sorted(covered_layers)}, expected "
                f"{list(self.layers.state_indices)}"
            )

    @property
    def is_multi_family(self) -> bool:
        return len(self.state_families) > 1

    def families_for_layer(self, layer_idx: int) -> tuple[StateFamilyPlan, ...]:
        """Return every family that owns a state module on ``layer_idx``."""
        return tuple(plan for plan in self.state_families if layer_idx in plan.layers)

    def family_for_layer(self, layer_idx: int) -> StateFamilyPlan | None:
        """Return the sole family owning ``layer_idx``.

        Returns None for non-state layers. A layer hosting more than one state
        module is ambiguous here; use ``families_for_layer`` or
        ``family_for_module`` for those layers.
        """
        families = self.families_for_layer(layer_idx)
        if len(families) > 1:
            raise ValueError(
                f"layer {layer_idx} hosts multiple state families "
                f"{[plan.family.label for plan in families]}; use "
                "families_for_layer() or family_for_module()"
            )
        return families[0] if families else None

    def family_for_module(
        self, layer_idx: int, layer_name: str
    ) -> StateFamilyPlan | None:
        """Return the family that owns ``layer_name`` on ``layer_idx``."""
        for plan in self.state_families:
            if layer_idx in plan.layers and plan.family.layer_name == layer_name:
                return plan
        return None

    def supports_cache_mode(self, mode: str) -> bool:
        """Return whether every state family supports ``mode``."""
        return bool(self.state_families) and all(
            mode in plan.family.supported_cache_modes for plan in self.state_families
        )

    def state_cache_spec(
        self,
        *,
        mamba_block_size: int,
        page_size_padded: int | None,
        mamba_cache_mode: str,
    ) -> MambaSpec:
        """Build the shared state spec for a single-family plan.

        Multi-family plans must ask each ``StateFamilyPlan`` directly, because
        their shapes, dtypes and mamba types differ.
        """
        if len(self.state_families) != 1:
            raise ValueError(
                "state_cache_spec requires exactly one state family; use "
                "StateFamilyPlan.state_cache_spec for multi-family plans"
            )
        return self.state_families[0].state_cache_spec(
            mamba_block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            mamba_cache_mode=mamba_cache_mode,
        )
