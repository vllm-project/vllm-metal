# SPDX-License-Identifier: Apache-2.0
# LoRA state and per-step routing for the Metal runner.

from __future__ import annotations

import copy
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from vllm.lora.layers import LoRAMapping

from vllm_metal.tensor_bridge import TORCH_TO_MLX_DTYPE

from .worker_manager import MetalWorkerLoRAManager

if TYPE_CHECKING:
    import mlx.nn as nn
    from vllm.config.lora import LoRAConfig
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.models.utils import WeightsMapper

    from .model_manager import EncoderLoRATarget

logger = logging.getLogger(__name__)


class _LoRAMappingBuilder:
    def __init__(self) -> None:
        self._idx: list[int] = []
        self._prompt: list[int] = []
        self._use_prefill_routing = True

    def add_request(self, lora_id: int | None, num_tokens: int) -> None:
        token_id = 0 if lora_id is None else int(lora_id)
        self._idx += [token_id] * num_tokens
        self._prompt.append(token_id)
        self._use_prefill_routing &= num_tokens > 1

    def build(self) -> LoRAMapping:
        return LoRAMapping(
            tuple(self._idx),
            tuple(self._prompt),
            self._use_prefill_routing,
        )

    def is_empty(self) -> bool:
        return not self._idx


class MetalLoRARuntime:
    """Per-runner owner of LoRA bookkeeping and mapping construction."""

    def __init__(self) -> None:
        self._manager: MetalWorkerLoRAManager | None = None
        self._encoder_enabled = False
        self._requests_by_id: dict[int, LoRARequest] = {}
        self._step_uses_adapter = False

    @property
    def enabled(self) -> bool:
        return self._manager is not None

    @property
    def step_uses_adapter(self) -> bool:
        """Whether the step last prepared routes any row through an adapter."""
        return self._step_uses_adapter

    def setup(
        self,
        *,
        model: nn.Module,
        lora_config: LoRAConfig | None,
        is_stt: bool,
        speculative_decode_enabled: bool,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_position_embeddings: int | None,
        encoder: EncoderLoRATarget | None = None,
        weights_mapper: WeightsMapper | None = None,
    ) -> None:
        if lora_config is None:
            return
        if is_stt:
            logger.warning(
                "LoRA is not supported for STT models; ignoring --enable-lora"
            )
            return
        if speculative_decode_enabled:
            raise NotImplementedError(
                "LoRA combined with speculative decode is not supported on "
                "Metal yet: speculative decode forwards multiple draft rows "
                "per decode request, which the current per-request LoRA row "
                "contract does not model. Disable speculative decode or drop "
                "--enable-lora."
            )
        self._manager = MetalWorkerLoRAManager(
            model=model,
            lora_config=lora_config,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            dtype=TORCH_TO_MLX_DTYPE[lora_config.lora_dtype],
            max_position_embeddings=max_position_embeddings,
            encoder=encoder,
            weights_mapper=weights_mapper,
        )
        self._encoder_enabled = encoder is not None

    @property
    def encoder_enabled(self) -> bool:
        return self._manager is not None and self._encoder_enabled

    @contextmanager
    def dummy_mapping(self) -> Iterator[None]:
        if self._manager is None:
            yield
        else:
            with self._manager.dummy_mapping():
                yield

    @contextmanager
    def encoder_adapter(self, lora_request: LoRARequest | None) -> Iterator[None]:
        """Run the multimodal encoder through ``lora_request``'s adapter."""
        assert self._manager is not None
        if lora_request is not None:
            self.add_adapter(lora_request)
        self._manager.set_encoder_adapter(
            None if lora_request is None else lora_request.lora_int_id
        )
        try:
            yield
        finally:
            self._manager.set_encoder_adapter(None)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        if self._manager is None:
            logger.warning(
                "add_lora called but --enable-lora was not passed; ignoring."
            )
            return False
        added = self._manager.add_adapter(lora_request)
        if added:
            if lora_request.load_inplace:
                # load_inplace is a one-shot reload. Cache a copy without it so
                # prepare_step() does not reload from disk on every step.
                lora_request = copy.copy(lora_request)
                lora_request.load_inplace = False
            self._requests_by_id[lora_request.lora_int_id] = lora_request
        return added

    def remove_adapter(self, lora_id: int) -> bool:
        if self._manager is None:
            return False
        removed = self._manager.remove_adapter(lora_id)
        if removed:
            self._requests_by_id.pop(lora_id, None)
        return removed

    def pin_adapter(self, lora_id: int) -> bool:
        if self._manager is None:
            return False
        return self._manager.pin_adapter(lora_id)

    def list_adapters(self) -> set[int]:
        if self._manager is None:
            return set()
        return self._manager.list_adapters()

    def prepare_step(self, routing_entries: Iterable[tuple[int | None, int]]) -> None:
        # Push the per-step active set and token routing to the manager.
        if self._manager is None:
            return
        builder = _LoRAMappingBuilder()
        active_requests: set[LoRARequest] = set()
        for lora_id, num_tokens in routing_entries:
            builder.add_request(lora_id, num_tokens)
            if lora_id is None:
                continue
            lora_request = self._requests_by_id.get(lora_id)
            if lora_request is None:
                raise ValueError(
                    f"LoRA id {lora_id} was routed for this step but is not "
                    f"known (known ids: {sorted(self._requests_by_id)}). The engine "
                    "must call add_lora before scheduling a request that uses "
                    "it."
                )
            active_requests.add(lora_request)
        mapping = builder.build() if not builder.is_empty() else None
        self._manager.set_active_adapters(active_requests, mapping)
        self._step_uses_adapter = bool(active_requests)
