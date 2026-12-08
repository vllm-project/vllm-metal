# SPDX-License-Identifier: Apache-2.0
"""Paged attention and state-family execution for hybrid models.

The family plan supplies layer roles and wrappers. vLLM supplies the shared
physical allocation and scheduler-owned block IDs for both state and KV.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.mla import (
    MLAPagedAttentionWrapper,
    is_mla_attention,
)
from vllm_metal.attention.impls.sdpa import is_sdpa
from vllm_metal.attention.impls.sdpa_wrapper import (
    SDPAPagedAttentionWrapper,
)
from vllm_metal.attention.patching import (
    DEFAULT_ATTN_ATTR_NAMES,
    find_layers,
    walk_and_wrap,
    walk_and_wrap_modules,
)
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.attention.runtime.hybrid_plan import HybridRuntimePlan, StateFamilyPlan
from vllm_metal.attention.state import (
    AlignStateManager,
    StateCoordinator,
    StateFamilyUnit,
    get_state_coordinator,
)

logger = init_logger(__name__)


class HybridPagedAttentionRuntime(PagedAttentionRuntimeBase):
    """Execute attention and state layers through their registered wrappers."""

    # Class-level defaults keep ``__new__``-built test doubles working.
    _state: StateCoordinator | None = None
    _state_cache: PagedStateCache | None = None
    _state_manager: AlignStateManager | None = None

    def __init__(
        self,
        *,
        hybrid_plan: HybridRuntimePlan,
        dtype: mx.Dtype,
        # Scheduler-side mamba caching strategy.
        mamba_cache_mode: str = "none",
    ) -> None:
        self._hybrid_plan = hybrid_plan
        self._dtype = dtype
        state_family = self._hybrid_plan.family
        supported_modes = tuple(
            mode
            for mode in ("none", "align")
            if self._hybrid_plan.supports_cache_mode(mode)
        )
        if mamba_cache_mode not in supported_modes:
            raise NotImplementedError(
                f"hybrid paged attention does not support mamba_cache_mode="
                f"{mamba_cache_mode!r} for the {state_family.label!r} state "
                f"family (supported: {supported_modes})"
            )
        self._cache = None
        self._state = None
        self._state_cache = None
        self._state_manager = None
        self._scheduler_group_indices: tuple[int, ...] = ()
        self._group_block_sizes: tuple[int, ...] = ()
        self._storage: KVCacheStorage | None = None

    @property
    def storage(self) -> KVCacheStorage:
        if self._storage is None:
            raise RuntimeError("Shared KV storage has not been initialized")
        return self._storage

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        """Use the upstream allocation for both KV and recurrent state."""
        self._storage = KVCacheStorage(config)
        self._validate_state_specs(config)
        layer_plan = self._hybrid_plan.layers
        attention_names = [
            f"layers.{i}.self_attn" for i in layer_plan.attention_indices
        ]
        state_names = [
            f"layers.{i}.{family_plan.family.layer_name}"
            for family_plan in self._hybrid_plan.state_families
            for i in family_plan.layers
        ]
        attention_specs = [self.storage.specs[name] for name in attention_names]
        mla_layers = [isinstance(spec, MLAAttentionSpec) for spec in attention_specs]
        if all(mla_layers):
            self._cache = MLAPagedLatentCache.from_upstream(
                self.storage, attention_names
            )
        elif any(mla_layers):
            raise NotImplementedError(
                "hybrid models mixing MLA and standard attention are not supported"
            )
        else:
            self._cache = MetalPagedKVCache.from_upstream(
                self.storage, attention_names, dtype=self._dtype
            )
        self._scheduler_group_indices = tuple(
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(name in attention_names for name in group.layer_names)
        )
        self._group_block_sizes = tuple(
            config.kv_cache_groups[i].kv_cache_spec.block_size
            for i in self._scheduler_group_indices
        )
        self._state_group_indices = tuple(
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(name in state_names for name in group.layer_names)
        )
        units: list[StateFamilyUnit] = []
        for family_plan in self._hybrid_plan.state_families:
            family_names = [
                f"layers.{i}.{family_plan.family.layer_name}"
                for i in family_plan.layers
            ]
            group_ordinals = [
                next(
                    ordinal
                    for ordinal, group_id in enumerate(self._state_group_indices)
                    if name in config.kv_cache_groups[group_id].layer_names
                )
                for name in family_names
            ]
            cache = PagedStateCache(
                self.storage.state_views(family_names), group_ordinals
            )
            state_spec = self.storage.specs[family_names[0]]
            assert isinstance(state_spec, MambaSpec)
            manager = AlignStateManager(
                cache,
                state_spec.block_size,
                mamba_cache_mode=state_spec.mamba_cache_mode,
            )
            units.append(
                StateFamilyUnit(
                    plan=family_plan,
                    cache=cache,
                    manager=manager,
                    block_size=state_spec.block_size,
                )
            )
        if units:
            self._state = get_state_coordinator(tuple(units))
        if len(units) == 1:
            self._state_cache = units[0].cache
            self._state_manager = units[0].manager
        logger.info(
            "Hybrid shared cache: %d blocks, %.2f GiB backing for KV and state",
            config.num_blocks,
            self.storage.nbytes / (1 << 30),
        )

    def _validate_state_specs(self, config: KVCacheConfig) -> None:
        """Check each family's resolved upstream spec against its plan."""
        storage = self.storage
        for family_plan in self._hybrid_plan.state_families:
            family = family_plan.family
            for layer_idx in family_plan.layers:
                name = f"layers.{layer_idx}.{family.layer_name}"
                spec = storage.specs.get(name)
                if spec is None:
                    raise RuntimeError(
                        f"state layer {name!r} is missing from the resolved cache "
                        "config"
                    )
                if spec.shapes != family_plan.geometry.state_shapes:
                    raise ValueError(
                        f"state layer {name!r} resolved shapes {spec.shapes}, but "
                        f"the {family.label!r} plan expects "
                        f"{family_plan.geometry.state_shapes}"
                    )
                if spec.dtypes != family_plan.state_dtypes:
                    raise ValueError(
                        f"state layer {name!r} resolved dtypes {spec.dtypes}, but "
                        f"the {family.label!r} plan expects "
                        f"{family_plan.state_dtypes}"
                    )
                if spec.mamba_type != family.mamba_type:
                    raise ValueError(
                        f"state layer {name!r} resolved mamba type "
                        f"{spec.mamba_type}, but the {family.label!r} plan expects "
                        f"{family.mamba_type}"
                    )

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        """Return scheduler KV groups consumed by attention layers."""
        self._require_initialized("kv_scheduler_group_indices")
        return self._scheduler_group_indices

    def kv_group_block_sizes(self) -> tuple[int, ...]:
        """Return attention scheduler group page sizes."""
        self._require_initialized("kv_group_block_sizes")
        return self._group_block_sizes

    def patch_model(self, model: nn.Module) -> int:
        attention_cache = self._require_initialized("patch_model")
        state = self._require_state()
        layer_plan = self._hybrid_plan.layers

        def wrap_attention(layer_idx: int, attn: Any) -> Any:
            cache_idx = layer_plan.attention_cache_index(layer_idx)
            if isinstance(attention_cache, MLAPagedLatentCache):
                if isinstance(attn, MLAPagedAttentionWrapper):
                    attn.rebind_cache(attention_cache, cache_idx=cache_idx)
                    return attn
                if is_mla_attention(attn):
                    return MLAPagedAttentionWrapper(attn, cache_idx, attention_cache)
                raise RuntimeError(
                    f"Hybrid patch_model: layer {layer_idx} is an MLA layer in "
                    f"the hybrid plan but {type(attn).__name__} does not expose "
                    "the supported MLA interface."
                )
            if isinstance(attn, SDPAPagedAttentionWrapper):
                attn.rebind_cache(
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
                return attn
            if is_sdpa(attn):
                return SDPAPagedAttentionWrapper(
                    attn,
                    layer_idx,
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
            raise RuntimeError(
                f"Hybrid patch_model: layer {layer_idx} is an attention layer in "
                f"the hybrid plan but {type(attn).__name__} is not SDPA."
            )

        def wrap_state_module(layer_idx: int, attr_name: str, module: Any) -> Any:
            family_plan = state_module_owners[(layer_idx, attr_name)]
            family = family_plan.family
            cache_idx = family_plan.local_index(layer_idx)
            state_cache = state.unit_for_module(layer_idx, family.layer_name).cache
            if isinstance(module, family.wrapper_cls):
                module.rebind_state_cache(state_cache, cache_idx=cache_idx)
                return module
            if family.is_state_module(module):
                return family.wrapper_cls(module, layer_idx, cache_idx, state_cache)
            raise RuntimeError(
                f"Hybrid patch_model: layer {layer_idx} {attr_name!r} is a state "
                f"module in the hybrid plan but {type(module).__name__} is not a "
                f"{family.label!r} state module."
            )

        state_attr_names = tuple(
            dict.fromkeys(
                family_plan.family.layer_name
                for family_plan in self._hybrid_plan.state_families
            )
        )
        layers = find_layers(model)
        state_layer_modules: dict[int, list[str]] = {}
        state_module_owners: dict[tuple[int, str], StateFamilyPlan] = {}
        for family_plan in self._hybrid_plan.state_families:
            family = family_plan.family
            for layer_idx in family_plan.layers:
                layer = layers[layer_idx]
                attr_name = None
                candidate_module = None
                for candidate in (family.layer_name, *DEFAULT_ATTN_ATTR_NAMES):
                    if not hasattr(layer, candidate):
                        continue
                    module = getattr(layer, candidate)
                    if candidate_module is None:
                        candidate_module = module
                    if family.is_state_module(module) or isinstance(
                        module, family.wrapper_cls
                    ):
                        attr_name = candidate
                        break
                if attr_name is None:
                    if candidate_module is not None:
                        raise RuntimeError(
                            f"Hybrid patch_model: layer {layer_idx} is a state "
                            f"layer in the hybrid plan but "
                            f"{type(candidate_module).__name__} is not a "
                            f"{family.label!r} state module."
                        )
                    raise RuntimeError(
                        f"Hybrid patch_model: layer {layer_idx} has no module "
                        f"matching the {family.label!r} state family."
                    )
                key = (layer_idx, attr_name)
                if key in state_module_owners:
                    raise RuntimeError(
                        f"Hybrid patch_model: layer {layer_idx} {attr_name!r} is "
                        "claimed by more than one state family."
                    )
                state_module_owners[key] = family_plan
                state_layer_modules.setdefault(layer_idx, []).append(attr_name)

        patched = walk_and_wrap(
            model,
            wrap_attention,
            only_layers=list(layer_plan.attention_indices),
            attr_names=(*DEFAULT_ATTN_ATTR_NAMES, *state_attr_names),
        )
        patched += walk_and_wrap_modules(
            model, wrap_state_module, layer_modules=state_layer_modules
        )
        return patched

    @property
    def kv_cache(self) -> MetalPagedKVCache | MLAPagedLatentCache:
        return self._require_initialized("kv_cache")

    def _require_state(self) -> StateCoordinator:
        if self._state is None:
            raise RuntimeError("state coordinator accessed before initialize()")
        return self._state

    def spec_verify_cache(self) -> PagedStateCache:
        """Return the sole family cache that implements verify/rollback."""
        state = self._require_state()
        if len(state.units) != 1 or not state.units[0].plan.family.supports_spec_verify:
            raise NotImplementedError(
                "speculative decoding requires exactly one state family with "
                "verify-span rollback support; this plan has "
                f"{[unit.plan.family.label for unit in state.units]}"
            )
        return state.units[0].cache

    @property
    def state_cache(self) -> PagedStateCache:
        if self._state is not None:
            return self._state.state_cache
        if self._state_cache is None:
            raise RuntimeError("state_cache accessed before initialize()")
        return self._state_cache

    @property
    def state_manager(self) -> AlignStateManager:
        if self._state is not None:
            return self._state.state_manager
        if self._state_manager is None:
            raise RuntimeError("state_manager accessed before initialize()")
        return self._state_manager

    def needs_step_context(self) -> bool:
        return True

    @property
    def state_checkpoint_stride(self) -> int | None:
        """Stride of align-mode state checkpoints; None for per-request states."""
        if self._state is not None:
            return self._state.checkpoint_stride
        return self.state_manager.checkpoint_stride

    def zero_blocks(self, block_ids: Sequence[int]) -> None:
        self._require_state().apply_pending_states(block_ids)
        self.storage.zero_blocks(block_ids)

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        """Apply scheduler CoW copies to attention KV and align-mode state."""
        self._require_state().apply_pending_states(
            [slot for pair in block_copies for slot in pair]
        )
        self.storage.copy_blocks(block_copies)

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        self._require_state().populate_step_context(
            req_ids=req_ids,
            ctx=ctx,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
        )

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        self.storage.depend(outputs)
        outputs.extend(self.storage.buffers)
        self._require_state().extend_forward_eval_outputs(outputs)

    def release_requests(self, req_ids: set[str]) -> None:
        self._require_state().release_requests(req_ids)

    def materialize_pending_state(self) -> None:
        self._require_state().materialize_pending_state()

    def release_kv_memory(self) -> None:
        self._require_state().discard_pending_state()
        self.storage.release()

    def restore_kv_memory(self) -> None:
        self.storage.reallocate()
