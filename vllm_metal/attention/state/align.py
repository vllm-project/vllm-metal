# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned operator-state lifecycle for none and align modes.

With ``mamba_cache_mode="align"`` the scheduler's mamba cache groups carry a
position-indexed block table per request, exactly like upstream: the state
slab for a request is the block covering its last token, and prefix caching
checkpoints a slab whenever a scheduler step ends on a block boundary.  The
state pool is therefore indexed directly by scheduler block id (one slab id
per pool block in the shared allocation), and this
manager owns the two per-step motions
upstream runs in ``preprocess_state`` (vllm's Triton
``preprocess_mamba_align_fused_kernel`` + pre-copy):

- **copy-forward**: when a request's step moves it into a new block, copy its
  state from the previous block's slab into the new block's slab *before* the
  forward, leaving the previous slab untouched — that slab may be a cached
  checkpoint another request will restore from.
- **zero-init**: a fresh request (``num_computed == 0``) starts from zero
  state; its block may hold a previous life's bytes.

Restore-on-hit needs no extra motion: a prefix hit admits the request with
``num_computed = hit_length`` and a block table whose hit block holds the
checkpointed slab, so the first copy-forward reads the restored state.

Requests never own slabs here — the scheduler's block lifecycle does — so
release/materialize become no-ops apart from keeping the lazy pending-state
machinery drained.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext


@dataclass(frozen=True, slots=True)
class GroupMotion:
    """One scheduler state group's copy/zero motion for a step."""

    dst_ids: tuple[int, ...]
    zero_ids: tuple[int, ...]
    copy_src: tuple[int, ...]
    copy_dst: tuple[int, ...]


def plan_step_motion(
    *,
    req_ids: list[str],
    state_block_ids: list[list[list[int]]],
    step_positions: list[tuple[int, int]],
    block_size: int,
) -> tuple[GroupMotion, ...]:
    """Compute family-independent copy/zero motion for every state group."""
    if not (len(state_block_ids) == len(step_positions) == len(req_ids)):
        raise RuntimeError(
            "align state manager requires block ids and step positions "
            f"for every request (got {len(state_block_ids)} tables / "
            f"{len(step_positions)} positions for {len(req_ids)} requests)"
        )
    num_groups = len(state_block_ids[0]) if state_block_ids else 0
    motion: list[GroupMotion] = []
    for group in range(num_groups):
        dst_ids: list[int] = []
        copy_src: list[int] = []
        copy_dst: list[int] = []
        zero_ids: list[int] = []
        for req_idx, (num_computed, num_scheduled) in enumerate(step_positions):
            row = state_block_ids[req_idx][group]
            if num_scheduled <= 0:
                raise RuntimeError(
                    f"align state manager: request "
                    f"{req_ids[req_idx]!r} scheduled {num_scheduled} tokens"
                )
            dst_idx = (num_computed + num_scheduled - 1) // block_size
            if dst_idx >= len(row):
                raise RuntimeError(
                    f"align state manager: request "
                    f"{req_ids[req_idx]!r} needs state block index "
                    f"{dst_idx} but its mamba block table has {len(row)} "
                    "entries"
                )
            dst = row[dst_idx]
            dst_ids.append(dst)
            if num_computed == 0:
                zero_ids.append(dst)
                continue
            src_idx = (num_computed - 1) // block_size
            src = row[src_idx]
            if src != dst:
                copy_src.append(src)
                copy_dst.append(dst)
        motion.append(
            GroupMotion(
                dst_ids=tuple(dst_ids),
                zero_ids=tuple(zero_ids),
                copy_src=tuple(copy_src),
                copy_dst=tuple(copy_dst),
            )
        )
    return tuple(motion)


class AlignStateManager:
    """Drive block-indexed state for align-mode prefix caching."""

    def __init__(
        self,
        state_cache: PagedStateCache,
        block_size: int,
        *,
        mamba_cache_mode: str = "align",
    ) -> None:
        self._state_cache = state_cache
        self._block_size = block_size
        self._mamba_cache_mode = mamba_cache_mode
        self._needs_materialize = False

    @property
    def needs_materialize(self) -> bool:
        return self._needs_materialize

    @property
    def checkpoint_stride(self) -> int | None:
        """State-checkpoint block stride, or None for per-request states."""
        return self._block_size if self._mamba_cache_mode == "align" else None

    @property
    def mamba_cache_mode(self) -> str:
        return self._mamba_cache_mode

    def begin_step(self) -> None:
        """Drain deferred updates before planning this step's motion."""
        # Align mode materializes prefix checkpoints. None mode keeps compact
        # decode updates until a slot is copied, reset, or the request is released.
        if self._mamba_cache_mode == "align":
            self._state_cache.apply_pending_states()

    def apply_step_motion(self, motion: Sequence[GroupMotion]) -> None:
        """Apply one precomputed motion to this family's layers only."""
        for group, group_motion in enumerate(motion):
            layer_indices = self._state_cache.layers_for_group_ordinal(group)
            self._state_cache.zero_slots(list(group_motion.zero_ids), layer_indices)
            self._state_cache.copy_slots(
                list(group_motion.copy_src),
                list(group_motion.copy_dst),
                layer_indices,
            )
        self._needs_materialize |= self._mamba_cache_mode == "align"

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        """Plan one step's state motion and attach per-group slab mappings.

        ``state_block_ids[i][g]`` is request *i*'s block-id row for mamba
        group *g* (position-indexed); ``step_positions[i]`` is its
        ``(num_computed, num_scheduled)`` for this step.  Both arguments are
        required by this runtime. None mode uses the same lifecycle with one
        state block covering the request.
        """
        if state_block_ids is None or step_positions is None:
            raise RuntimeError(
                "align-mode state requires per-request mamba block ids "
                "and (num_computed, num_scheduled) step positions"
            )
        self.begin_step()
        motion = plan_step_motion(
            req_ids=req_ids,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
            block_size=self._block_size,
        )
        self.apply_step_motion(motion)
        ctx.state_group_slot_mappings = tuple(
            list(group_motion.dst_ids) for group_motion in motion
        )

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        """Append authoritative state arrays that the forward mutates."""
        outputs.extend(self._state_cache.updated_state_arrays())

    def release_requests(self, req_ids: set[str]) -> None:
        """Materialize deferred updates at a request lifecycle boundary."""
        self._needs_materialize |= bool(req_ids)

    def discard_pending_state(self) -> None:
        """Drop deferred updates whose state is being discarded."""
        self._state_cache.discard_pending_states()
        self._needs_materialize = False

    def materialize_pending_state(self) -> None:
        """Force stable state arrays out of the lazy graph between steps."""
        if not self._needs_materialize:
            return
        self._state_cache.apply_pending_states()
        mx.eval(*self._state_cache.updated_state_arrays())
        self._needs_materialize = False
