# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import mlx.core as mx
from vllm.lora.layers import LoRAMapping
from vllm.lora.utils import get_adapter_absolute_path

from .model_manager import EncoderLoRATarget, MLXLoRAModelManager
from .peft_loader import (
    LoadedLoRA,
    default_weights_mapper,
    has_split_shared_mlp,
    load_peft_adapter,
    split_shared_mlp_targets,
    split_shared_mlp_weights,
)

if TYPE_CHECKING:
    import mlx.nn as nn
    from vllm.config.lora import LoRAConfig
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.models.utils import WeightsMapper


class MetalWorkerLoRAManager:
    def __init__(
        self,
        model: nn.Module,
        lora_config: LoRAConfig,
        dtype: mx.Dtype,
        max_position_embeddings: int | None = None,
        encoder: EncoderLoRATarget | None = None,
        weights_mapper: WeightsMapper | None = None,
    ):
        self._split_shared_mlp = has_split_shared_mlp(model)
        if self._split_shared_mlp and lora_config.target_modules is not None:
            lora_config = copy.copy(lora_config)
            lora_config.target_modules = split_shared_mlp_targets(
                lora_config.target_modules
            )
        self.lora_config = lora_config
        self.max_position_embeddings = max_position_embeddings
        self.weights_mapper = (
            default_weights_mapper(model) if weights_mapper is None else weights_mapper
        )
        self._mm = MLXLoRAModelManager(
            model,
            lora_config,
            dtype,
            encoder=encoder,
        )

    @contextmanager
    def dummy_mapping(self) -> Iterator[None]:
        """Run the base model without disturbing the serving batch's routing."""
        previous = self._mm._last_mapping
        empty = LoRAMapping(index_mapping=(), prompt_mapping=())
        self._mm.set_adapter_mapping(empty)
        try:
            yield
        finally:
            self._mm.set_adapter_mapping(previous if previous is not None else empty)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        lora_id = lora_request.lora_int_id
        already_loaded = lora_id in self._mm.list_adapters()
        if already_loaded and not lora_request.load_inplace:
            self._mm.activate_adapter(lora_id)
            return True
        adapter = load_peft_adapter(
            get_adapter_absolute_path(lora_request.lora_path),
            lora_id=lora_id,
            max_position_embeddings=self.max_position_embeddings,
            lora_config=self.lora_config,
            weights_mapper=self.weights_mapper,
        )
        if self._split_shared_mlp:
            adapter = split_shared_mlp_weights(adapter)
        self._mm.warn_disabled_embedding_modules(adapter)
        if already_loaded:
            self._mm.replace_adapter(adapter)
            return True
        return self._add_and_activate(adapter)

    def _add_and_activate(self, adapter: LoadedLoRA) -> bool:
        if not self._mm.add_adapter(adapter, require_activation_slot=True):
            return False
        try:
            self._mm.activate_adapter(adapter.lora_id)
        except (RuntimeError, ValueError):
            self._mm.remove_adapter(adapter.lora_id)
            raise
        return True

    def remove_adapter(self, lora_id: int) -> bool:
        return self._mm.remove_adapter(lora_id)

    def pin_adapter(self, lora_id: int) -> bool:
        return self._mm.pin_adapter(lora_id)

    def list_adapters(self) -> set[int]:
        return self._mm.list_adapters()

    def set_encoder_adapter(self, lora_id: int | None) -> None:
        if lora_id is not None:
            self._mm.activate_adapter(lora_id)
        self._mm.set_encoder_adapter(lora_id)

    def set_active_adapters(
        self, lora_requests: set[LoRARequest], mapping: LoRAMapping | None
    ) -> None:
        self._apply(lora_requests)
        if mapping is not None:
            self._mm.set_adapter_mapping(mapping)

    def _apply(self, lora_requests: set[LoRARequest]) -> None:
        requested = {lora_request.lora_int_id for lora_request in lora_requests}
        if len(requested) > self._mm.lora_slots:
            raise RuntimeError(
                f"Number of distinct LoRAs in batch ({len(requested)}) exceeds "
                f"--max-loras ({self._mm.lora_slots})."
            )
        active_now = {a for a in self._mm.lora_index_to_id if a is not None}
        for lora_id in active_now - requested:
            if not self._mm.is_pinned(lora_id):
                self._mm.deactivate_adapter(lora_id)
        for lora_request in sorted(
            lora_requests, key=lambda request: request.lora_int_id
        ):
            self.add_adapter(lora_request)
