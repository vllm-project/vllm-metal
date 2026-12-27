# SPDX-License-Identifier: Apache-2.0
"""OffloadingConnector that registers Metal's ``KVCacheStorage``.

Upstream's worker copies through a CUDA-only engine, so the Metal spec
supplies the worker that upstream's registration builds; the scheduler side
is inherited. No mlx import here: the scheduler process loads this module.
"""

from __future__ import annotations

import weakref
from hashlib import sha256
from typing import TYPE_CHECKING, ClassVar

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_metal.v1.kv_offload.spec import MetalTieringOffloadingSpec

if TYPE_CHECKING:
    from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker

logger = init_logger(__name__)


def _distinct_specs(group: KVCacheGroup) -> tuple[KVCacheSpec, ...]:
    """The group's distinct specs; vLLM 0.36 drops ``KVCacheGroup.distinct_specs``."""
    return tuple(dict.fromkeys(group.kv_cache_specs.values()))


def validate_metal_support(kv_cache_config: KVCacheConfig) -> None:
    groups = kv_cache_config.kv_cache_groups
    specs = [spec for group in groups for spec in _distinct_specs(group)]
    if any(
        name.startswith("draft_layers.")
        for group in groups
        for name in group.layer_names
    ):
        got = "a draft model's KV; drop --speculative-config"
    elif (
        len(groups) == 1
        and groups[0].manager_cls is FullAttentionManager
        and all(
            isinstance(spec, AttentionSpec)
            and (
                not isinstance(spec, MLAAttentionSpec) or type(spec) is MLAAttentionSpec
            )
            for spec in specs
        )
    ):
        return
    elif (
        len(groups) > 1
        and any(type(spec) is AttentionSpec for spec in specs)
        and any(isinstance(spec, MambaSpec) for spec in specs)
        and len(kv_cache_config.prefix_cacheable_group_ids) == len(groups)
        and all(
            (
                group.manager_cls is FullAttentionManager
                and all(type(spec) is AttentionSpec for spec in _distinct_specs(group))
            )
            or (
                group.manager_cls is MambaManager
                and isinstance(group.manager_config.params, MambaManager.Params)
                and group.manager_config.params.enable_prefix_caching
                and all(isinstance(spec, MambaSpec) for spec in _distinct_specs(group))
            )
            for group in groups
        )
    ):
        return
    else:
        got = ", ".join(
            f"{group.manager_cls.__name__} with "
            f"{[type(spec).__name__ for spec in _distinct_specs(group)]}"
            for group in groups
        )
        if len(groups) != 1:
            got = f"{len(groups)} groups ({got})"
    raise NotImplementedError(
        "KV offloading on Metal supports a single full-attention KV cache group "
        f"or full attention with aligned GDN state; got {got}"
    )


class MetalOffloadingConnector(OffloadingConnector):
    # The uni executor runs these in the worker's process, one per engine id.
    _scheduler_connectors: ClassVar[
        weakref.WeakValueDictionary[str, MetalOffloadingConnector]
    ] = weakref.WeakValueDictionary()

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        # The worker builds the connector before it allocates the KV cache.
        recurrent: tuple[MambaSpec, ...] = ()
        if role == KVConnectorRole.WORKER:
            validate_metal_support(kv_cache_config)
        else:
            recurrent = tuple(
                spec
                for group in kv_cache_config.kv_cache_groups
                for spec in _distinct_specs(group)
                if isinstance(spec, MambaSpec)
            )
            if recurrent:
                # FileMapper knows the attention dtype, but not the state dtypes
                # or the padded layout of the recurrent group's pages.
                layout = sha256(
                    repr((kv_cache_config.kv_cache_layout, recurrent)).encode()
                ).hexdigest()[:16]
                assert vllm_config.kv_transfer_config is not None
                extra = vllm_config.kv_transfer_config.kv_connector_extra_config
                for tier in extra.get("secondary_tiers") or ():
                    tier["hybrid_layout"] = f"gdn-{layout}"
        super().__init__(vllm_config, role, kv_cache_config)
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        assert kv_transfer_config.engine_id is not None
        self._engine_id = kv_transfer_config.engine_id
        if role == KVConnectorRole.SCHEDULER:
            self._scheduler_connectors[self._engine_id] = self
            # Upstream has resolved every form of blocks_per_chunk by now.
            assert self.connector_scheduler is not None
            if recurrent and self.connector_scheduler.config.blocks_per_chunk > 1:
                logger.warning_once(
                    "Hybrid KV offloading on Metal with blocks_per_chunk > 1 "
                    "stores GDN state only when a prompt's last full block ends "
                    "a chunk, so other prompts restore nothing. Use "
                    "blocks_per_chunk=1."
                )

    def register_kv_caches(self, kv_caches) -> None:
        from vllm_metal.attention.caches.storage import KVCacheStorage

        assert self.connector_worker is not None
        if not isinstance(kv_caches, KVCacheStorage):
            raise TypeError(
                "MetalOffloadingConnector.register_kv_caches expects the "
                f"runtime's KVCacheStorage, got {type(kv_caches).__name__}"
            )
        spec = self.connector_worker.spec
        if not isinstance(spec, MetalTieringOffloadingSpec):
            raise TypeError(
                "MetalOffloadingConnector requires MetalTieringOffloadingSpec "
                f"(got {type(spec).__name__}); check kv_connector_extra_config"
            )
        spec.bind_storage(kv_caches)
        self.connector_worker.register_kv_caches(kv_caches.tensors)

    def release_host_pool(self) -> None:
        """Free the host pool for sleep mode.

        vLLM resets the connector first only with ``reset_connector=True``.
        Reset it here either way, so no offload hit outlives the freed pages.
        This departs from upstream, which keeps the offloaded blocks with
        ``False``: on unified memory the pool shares the RAM that sleep frees.
        Disk tiers keep their blocks either way.
        """
        if (worker := self._metal_worker()) is not None:
            self._scheduler_connectors[self._engine_id].reset_cache()
            worker.release_host_pool()

    def restore_host_pool(self) -> None:
        if (worker := self._metal_worker()) is not None:
            worker.restore_host_pool()

    def _metal_worker(self) -> MetalKVOffloadWorker | None:
        # Worker side only, so importing mlx here is fine.
        from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker

        if self.connector_worker is None:
            return None
        worker = self.connector_worker.worker
        return worker if isinstance(worker, MetalKVOffloadWorker) else None
