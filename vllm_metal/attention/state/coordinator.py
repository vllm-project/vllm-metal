# SPDX-License-Identifier: Apache-2.0
"""Coordinate one state cache per family over the shared KV storage.

The single-family path delegates to the existing ``PagedStateCache`` and
``AlignStateManager`` unchanged. Mixed plans build one unit per family; each
manager keeps its own pending state and applies zero/copy motion only to the
layers it owns. Group motion depends only on scheduler positions and block
ids, so it is identical for every family in a group and needs no new planner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.runtime.hybrid_plan import StateFamilyPlan
from vllm_metal.attention.state.align import AlignStateManager, plan_step_motion

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext


@dataclass(frozen=True, slots=True)
class StateFamilyUnit:
    """One family's cache and manager over the shared allocation."""

    plan: StateFamilyPlan
    cache: PagedStateCache
    manager: AlignStateManager
    block_size: int


class StateCoordinator:
    """Shared lifecycle surface for one or more state families."""

    @property
    def units(self) -> tuple[StateFamilyUnit, ...]:
        raise NotImplementedError

    def unit_for_layer(self, layer_idx: int) -> StateFamilyUnit:
        units = [unit for unit in self.units if layer_idx in unit.plan.layers]
        if not units:
            raise KeyError(f"no state family owns layer {layer_idx}")
        if len(units) > 1:
            raise ValueError(
                f"layer {layer_idx} hosts multiple state families "
                f"{[unit.plan.family.label for unit in units]}; use "
                "unit_for_module()"
            )
        return units[0]

    def unit_for_module(self, layer_idx: int, layer_name: str) -> StateFamilyUnit:
        for unit in self.units:
            if (
                layer_idx in unit.plan.layers
                and unit.plan.family.layer_name == layer_name
            ):
                return unit
        raise KeyError(f"no state family owns layers.{layer_idx}.{layer_name}")

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        raise NotImplementedError

    def apply_pending_states(self, slot_ids: Sequence[int] | None = None) -> None:
        raise NotImplementedError

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        raise NotImplementedError

    def release_requests(self, req_ids: set[str]) -> None:
        raise NotImplementedError

    def materialize_pending_state(self) -> None:
        raise NotImplementedError

    def discard_pending_state(self) -> None:
        raise NotImplementedError

    @property
    def checkpoint_stride(self) -> int | None:
        raise NotImplementedError

    @property
    def state_cache(self) -> PagedStateCache:
        raise RuntimeError("multi-family plans have no single state cache")

    @property
    def state_manager(self) -> AlignStateManager:
        raise RuntimeError("multi-family plans have no single state manager")


@dataclass(frozen=True, slots=True)
class UnitaryStateCoordinator(StateCoordinator):
    """The existing single-family path, delegated without new behavior."""

    unit: StateFamilyUnit

    @property
    def units(self) -> tuple[StateFamilyUnit, ...]:
        return (self.unit,)

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        self.unit.manager.populate_step_context(
            req_ids=req_ids,
            ctx=ctx,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
        )

    def apply_pending_states(self, slot_ids: Sequence[int] | None = None) -> None:
        self.unit.cache.apply_pending_states(slot_ids)

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        self.unit.manager.extend_forward_eval_outputs(outputs)

    def release_requests(self, req_ids: set[str]) -> None:
        self.unit.manager.release_requests(req_ids)

    def materialize_pending_state(self) -> None:
        self.unit.manager.materialize_pending_state()

    def discard_pending_state(self) -> None:
        self.unit.manager.discard_pending_state()

    @property
    def checkpoint_stride(self) -> int | None:
        return self.unit.manager.checkpoint_stride

    @property
    def state_cache(self) -> PagedStateCache:
        return self.unit.cache

    @property
    def state_manager(self) -> AlignStateManager:
        return self.unit.manager


@dataclass(frozen=True, slots=True)
class MultiStateCoordinator(StateCoordinator):
    """Fan out family-local work and reject ambiguous shared-state access."""

    units: tuple[StateFamilyUnit, ...]

    def __post_init__(self) -> None:
        if len(self.units) < 2:
            raise ValueError("multi-family coordinator requires at least two families")
        block_sizes = {unit.block_size for unit in self.units}
        if len(block_sizes) != 1:
            raise ValueError(
                "state families sharing one scheduler stream must agree on the "
                f"mamba block size; got {sorted(block_sizes)}"
            )

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        if state_block_ids is None or step_positions is None:
            raise RuntimeError(
                "align-mode state requires per-request mamba block ids "
                "and (num_computed, num_scheduled) step positions"
            )
        # The coordinator owns the shared step map. Motion depends only on
        # scheduler positions and block ids, so it is computed once, then each
        # family applies zero/copy to its own layers.
        for unit in self.units:
            unit.manager.begin_step()
        motion = plan_step_motion(
            req_ids=req_ids,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
            block_size=self.units[0].block_size,
        )
        for unit in self.units:
            unit.manager.apply_step_motion(motion)
        ctx.state_group_slot_mappings = tuple(
            list(group_motion.dst_ids) for group_motion in motion
        )

    def apply_pending_states(self, slot_ids: Sequence[int] | None = None) -> None:
        for unit in self.units:
            unit.cache.apply_pending_states(slot_ids)

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        for unit in self.units:
            unit.manager.extend_forward_eval_outputs(outputs)

    def release_requests(self, req_ids: set[str]) -> None:
        for unit in self.units:
            unit.manager.release_requests(req_ids)

    def materialize_pending_state(self) -> None:
        for unit in self.units:
            unit.manager.materialize_pending_state()

    def discard_pending_state(self) -> None:
        for unit in self.units:
            unit.manager.discard_pending_state()

    @property
    def checkpoint_stride(self) -> int | None:
        strides = {unit.manager.checkpoint_stride for unit in self.units}
        if len(strides) != 1:
            raise RuntimeError(
                "state families disagree on the checkpoint stride: "
                f"{sorted(stride for stride in strides if stride is not None)} "
                "with None counted separately"
            )
        return next(iter(strides))


def get_state_coordinator(
    units: Sequence[StateFamilyUnit],
) -> StateCoordinator:
    """Build the unitary or multi-family coordinator for ``units``."""
    if not units:
        raise ValueError("state coordinator requires at least one family")
    if len(units) == 1:
        return UnitaryStateCoordinator(units[0])
    return MultiStateCoordinator(tuple(units))
