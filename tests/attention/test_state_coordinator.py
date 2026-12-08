# SPDX-License-Identifier: Apache-2.0
"""Lifecycle fan-out for one state cache per family."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_metal.attention.state.coordinator import (
    MultiStateCoordinator,
    StateFamilyUnit,
    UnitaryStateCoordinator,
    get_state_coordinator,
)


class _FakeCache:
    def __init__(self) -> None:
        self.pending_calls: list[list[int] | None] = []

    def apply_pending_states(self, slot_ids=None) -> None:
        self.pending_calls.append(None if slot_ids is None else list(slot_ids))


class _FakeManager:
    def __init__(self, checkpoint_stride: int | None = None) -> None:
        self.checkpoint_stride = checkpoint_stride
        self.populated: list[list[str]] = []
        self.began = 0
        self.motions: list[object] = []
        self.extended = 0
        self.released: list[set[str]] = []
        self.materialized = 0
        self.discarded = 0

    def populate_step_context(self, *, req_ids, **_kwargs) -> None:
        self.populated.append(list(req_ids))

    def begin_step(self) -> None:
        self.began += 1

    def apply_step_motion(self, motion) -> None:
        self.motions.append(motion)

    def extend_forward_eval_outputs(self, outputs) -> None:
        self.extended += 1

    def release_requests(self, req_ids) -> None:
        self.released.append(set(req_ids))

    def materialize_pending_state(self) -> None:
        self.materialized += 1

    def discard_pending_state(self) -> None:
        self.discarded += 1


def _unit(
    label: str,
    *,
    layers: tuple[int, ...] = (0,),
    block_size: int = 16,
    checkpoint_stride: int | None = None,
    layer_name: str | None = None,
) -> StateFamilyUnit:
    plan = SimpleNamespace(
        family=SimpleNamespace(label=label, layer_name=layer_name or label),
        layers=layers,
    )
    return StateFamilyUnit(
        plan=plan,
        cache=_FakeCache(),
        manager=_FakeManager(checkpoint_stride),
        block_size=block_size,
    )


def test_factory_returns_the_unitary_fast_path_for_one_family() -> None:
    unit = _unit("gdn", checkpoint_stride=8)

    coordinator = get_state_coordinator((unit,))

    assert isinstance(coordinator, UnitaryStateCoordinator)
    assert coordinator.state_cache is unit.cache
    assert coordinator.state_manager is unit.manager
    assert coordinator.checkpoint_stride == 8


def test_unitary_coordinator_delegates_every_hook() -> None:
    unit = _unit("gdn", checkpoint_stride=8)
    coordinator = get_state_coordinator((unit,))

    coordinator.populate_step_context(req_ids=["a"], ctx=None)
    coordinator.apply_pending_states([3])
    coordinator.extend_forward_eval_outputs([])
    coordinator.release_requests({"a"})
    coordinator.materialize_pending_state()
    coordinator.discard_pending_state()

    assert unit.manager.populated == [["a"]]
    assert unit.cache.pending_calls == [[3]]
    assert unit.manager.extended == 1
    assert unit.manager.released == [{"a"}]
    assert unit.manager.materialized == 1
    assert unit.manager.discarded == 1


def test_factory_returns_multi_for_two_families_and_hides_single_access() -> None:
    coordinator = get_state_coordinator(
        (_unit("gdn", layers=(0,)), _unit("shortconv", layers=(1,)))
    )

    assert isinstance(coordinator, MultiStateCoordinator)
    with pytest.raises(RuntimeError, match="multi-family"):
        _ = coordinator.state_cache
    with pytest.raises(RuntimeError, match="multi-family"):
        _ = coordinator.state_manager


def test_multi_coordinator_fans_out_every_hook() -> None:
    first = _unit("gdn", layers=(0,), checkpoint_stride=16, layer_name="linear_attn")
    second = _unit("shortconv", layers=(1,), checkpoint_stride=16, layer_name="conv")
    coordinator = get_state_coordinator((first, second))
    ctx = SimpleNamespace()

    coordinator.populate_step_context(
        req_ids=["a"],
        ctx=ctx,
        state_block_ids=[[[0]]],
        step_positions=[(0, 1)],
    )
    coordinator.apply_pending_states([4])
    coordinator.extend_forward_eval_outputs([])
    coordinator.release_requests({"a"})
    coordinator.materialize_pending_state()
    coordinator.discard_pending_state()

    for unit in (first, second):
        assert unit.manager.began == 1
        assert len(unit.manager.motions) == 1
        assert unit.cache.pending_calls == [[4]]
        assert unit.manager.extended == 1
        assert unit.manager.released == [{"a"}]
        assert unit.manager.materialized == 1
        assert unit.manager.discarded == 1
    assert ctx.state_group_slot_mappings == ([0],)
    assert coordinator.checkpoint_stride == 16


def test_multi_coordinator_routes_layers_to_their_family() -> None:
    first = _unit("gdn", layers=(0, 2), layer_name="linear_attn")
    second = _unit("shortconv", layers=(1,), layer_name="conv")
    coordinator = get_state_coordinator((first, second))

    assert coordinator.unit_for_layer(0) is first
    assert coordinator.unit_for_layer(2) is first
    assert coordinator.unit_for_layer(1) is second
    with pytest.raises(KeyError):
        coordinator.unit_for_layer(3)


def test_multi_coordinator_routes_modules_overlapping_a_layer() -> None:
    first = _unit("gdn", layers=(0,), layer_name="linear_attn")
    second = _unit("ple", layers=(0,), layer_name="ple")
    coordinator = get_state_coordinator((first, second))

    assert coordinator.unit_for_module(0, "linear_attn") is first
    assert coordinator.unit_for_module(0, "ple") is second
    with pytest.raises(ValueError, match="multiple state families"):
        coordinator.unit_for_layer(0)


def test_multi_coordinator_rejects_mismatched_block_sizes() -> None:
    with pytest.raises(ValueError, match="block size"):
        get_state_coordinator(
            (
                _unit("gdn", layers=(0,), block_size=16),
                _unit("shortconv", layers=(1,), block_size=32),
            )
        )


def test_multi_coordinator_requires_one_checkpoint_stride() -> None:
    coordinator = get_state_coordinator(
        (
            _unit("gdn", layers=(0,), checkpoint_stride=16),
            _unit("shortconv", layers=(1,), checkpoint_stride=None),
        )
    )

    with pytest.raises(RuntimeError, match="checkpoint stride"):
        _ = coordinator.checkpoint_stride
