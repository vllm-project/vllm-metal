# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned operator-state lifecycle with and without prefix caching.

With prefix caching the scheduler's mamba cache groups carry a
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
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext


class AlignStateManager:
    """Drive block-indexed state for align-mode prefix caching.

    Every state cache reads the same scheduler state groups, so one step's
    motion is planned once and applied to each cache's layers in the group.
    """

    def __init__(
        self,
        state_caches: Sequence[PagedStateCache],
        block_size: int,
        *,
        prefix_caching: bool = True,
    ) -> None:
        self._state_caches = tuple(state_caches)
        self._block_size = block_size
        self._prefix_caching = prefix_caching
        self._needs_materialize = False

    @property
    def needs_materialize(self) -> bool:
        return self._needs_materialize

    @property
    def checkpoint_stride(self) -> int | None:
        """State-checkpoint block stride, or None for per-request states."""
        return self._block_size if self._prefix_caching else None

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
        required by this runtime. Without prefix caching the lifecycle is the
        same, with one state block covering the request.
        """
        if state_block_ids is None or step_positions is None:
            raise RuntimeError(
                "align-mode state requires per-request mamba block ids "
                "and (num_computed, num_scheduled) step positions"
            )
        if not (len(state_block_ids) == len(step_positions) == len(req_ids)):
            raise RuntimeError(
                "align state manager requires block ids and step positions "
                f"for every request (got {len(state_block_ids)} tables / "
                f"{len(step_positions)} positions for {len(req_ids)} requests)"
            )
        num_groups = len(state_block_ids[0]) if state_block_ids else 0

        # Publish prefix-cache updates before planning slot motion. Their
        # evaluation is deferred to the checkpoint boundaries below. Without
        # prefix caching, compact updates stay pending until a slot is copied,
        # reset, or released.
        if self._prefix_caching:
            for state_cache in self._state_caches:
                state_cache.apply_pending_states()

        group_mappings: list[list[int]] = []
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
                dst_idx = (num_computed + num_scheduled - 1) // self._block_size
                if dst_idx >= len(row):
                    raise RuntimeError(
                        f"align state manager: request "
                        f"{req_ids[req_idx]!r} needs state block index "
                        f"{dst_idx} but its mamba block table has {len(row)} "
                        "entries"
                    )
                dst = row[dst_idx]
                dst_ids.append(dst)
                crosses_block = False
                if num_computed == 0:
                    zero_ids.append(dst)
                else:
                    src_idx = (num_computed - 1) // self._block_size
                    crosses_block = src_idx != dst_idx
                    src = row[src_idx]
                    if src != dst:
                        copy_src.append(src)
                        copy_dst.append(dst)
                if self._prefix_caching and (
                    crosses_block
                    or num_scheduled > self._block_size
                    or (num_computed + num_scheduled) % self._block_size == 0
                ):
                    self._needs_materialize = True

            # A freed block can come back in another kind's group, so every
            # cache lands its deferred writes to these blocks before they move.
            moved_ids = [*zero_ids, *copy_src, *copy_dst]
            if moved_ids:
                for state_cache in self._state_caches:
                    state_cache.apply_pending_states(moved_ids)
            for state_cache in self._state_caches:
                layer_indices = state_cache.layers_for_group_ordinal(group)
                state_cache.zero_slots(zero_ids, layer_indices)
                state_cache.copy_slots(copy_src, copy_dst, layer_indices)
            group_mappings.append(dst_ids)

        ctx.state_group_slot_mappings = tuple(group_mappings)

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        """Append authoritative state arrays that the forward mutates."""
        for state_cache in self._state_caches:
            outputs.extend(state_cache.updated_state_arrays())

    def release_requests(self, req_ids: set[str]) -> None:
        """Materialize deferred updates at a request lifecycle boundary."""
        self._needs_materialize |= bool(req_ids)

    def discard_pending_state(self) -> None:
        """Drop deferred updates whose state is being discarded."""
        for state_cache in self._state_caches:
            state_cache.discard_pending_states()
        self._needs_materialize = False

    def materialize_pending_state(self) -> None:
        """Publish step updates and force checkpoint state when required.

        Prefix-cache/KV-offload steps must scatter their updates before the
        connector closes and queues this step's saves. Keep that publication
        separate from the expensive whole-pool evaluation: ordinary decode
        still leaves the arrays in the lazy forward graph until a checkpoint,
        slot motion, or request release requires a host-visible barrier.
        """
        if self._prefix_caching or self._needs_materialize:
            for state_cache in self._state_caches:
                state_cache.apply_pending_states()
        if not self._needs_materialize:
            return
        mx.eval(
            *(
                array
                for state_cache in self._state_caches
                for array in state_cache.updated_state_arrays()
            )
        )
        self._needs_materialize = False
