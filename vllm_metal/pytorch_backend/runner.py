# SPDX-License-Identifier: Apache-2.0
"""Upstream vLLM Model Runner V2 with MPS device operations."""

import torch
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.worker.gpu.cudagraph_utils import _teardown_profiling_state
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_metal.pytorch_backend.bindings import install

logger = init_logger(__name__)


class MPSKVBlockZeroer:
    """Clear scheduler blocks through the allocator's existing tensor views."""

    def __init__(self, caches, num_blocks):
        self.pages = [
            cache.unflatten(0, (num_blocks, cache.shape[0] // num_blocks))
            for cache in caches
        ]

    def zero_block_ids(self, block_ids):
        if not block_ids or not self.pages:
            return
        # MPS index_fill_ requires 32-bit offsets across the entire strided view.
        unique_ids = dict.fromkeys(block_ids)
        for pages in self.pages:
            for block_id in unique_ids:
                pages[block_id].zero_()


class MPSModelRunner(GPUModelRunner):
    def __init__(self, vllm_config):
        install()
        super().__init__(vllm_config, torch.device("mps:0"))
        self._profiled = False

    def load_model(self, *args, **kwargs):
        self.vllm_config.load_config.device = "mps"
        with set_current_vllm_config(self.vllm_config):
            super().load_model(*args, **kwargs)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        self.kv_block_zeroer = MPSKVBlockZeroer(
            self.kv_caches, kv_cache_config.num_blocks
        )

    def prepare_dummy_attn(self, input_batch, valid_state_slots=False):
        if valid_state_slots:
            # MRv2 otherwise sends a multi-token dummy through verification.
            input_batch.is_prefilling_np.fill(True)
            input_batch.has_prefill = True
        return super().prepare_dummy_attn(input_batch, valid_state_slots)

    @torch.inference_mode()
    def profile_activation_memory(self) -> int:
        """Warm up before KV sizing, with attention and a disposable cache."""
        builder = get_kv_cache_config_builder(self.vllm_config)
        groups = get_kv_cache_groups_from_builder(
            builder, self.vllm_config, self.get_kv_cache_layer_configs()
        )
        # Block zero is padding. One live state slot exercises recurrent layers.
        config = builder.get_kv_cache_config_from_groups(
            self.vllm_config, groups, num_blocks=2
        )
        max_reqs = self.max_num_reqs
        try:
            super().initialize_kv_cache(config, is_profiling=True)
            # Otherwise _dummy_run spreads short batches across decode requests.
            self.max_num_reqs = 1
            with set_current_vllm_config(self.vllm_config):
                reserve = self._measure_activations(max_reqs)
        finally:
            self.max_num_reqs = max_reqs
            _teardown_profiling_state(self)
        self._profiled = True
        return reserve

    def _measure_activations(self, max_reqs: int) -> int:
        # Bound startup work independently of the scheduler's prefill limit.
        tokens = min(self.max_num_tokens, max_reqs * self.max_model_len)
        sample = min(64, tokens, self.max_model_len)
        torch.accelerator.reset_peak_memory_stats()
        hidden, sampled = self._dummy_run(
            sample, is_profile=True, valid_dummy_state_slots=True
        )
        prefill_peak = torch.accelerator.max_memory_allocated()
        # Speculation can leave fewer target tokens than requested.
        sample = hidden.shape[0]
        # The MPS sampler keeps the original logits live during the FP32 cast.
        rows = min(tokens, max_reqs * self.decode_query_len)
        self.model_state.compute_sample_logits(
            sampled[:1].expand(rows, -1).contiguous()
        ).float()
        del hidden, sampled
        torch.mps.synchronize()
        # Persistent buffers are already counted in the worker's driver reading.
        resident = torch.accelerator.memory_allocated()
        prefill = prefill_peak - resident
        reserve = max(
            cdiv(prefill * tokens, sample),
            torch.accelerator.max_memory_allocated() - resident,
        )
        logger.info(
            "MPS warmup prefill %.2f MiB (%d tokens), estimated activation peak %.2f MiB "
            "(%d tokens, %d logits rows)",
            prefill / 2**20,
            sample,
            reserve / 2**20,
            tokens,
            rows,
        )
        return reserve

    def warm_up(self):
        if not self._profiled:
            with set_current_vllm_config(self.vllm_config):
                self._dummy_run(min(16, self.max_num_tokens))
        torch.mps.synchronize()

    def probe_forward(self):
        try:
            with set_current_vllm_config(self.vllm_config):
                self._dummy_run(
                    self.decode_query_len, uniform_decode=True, num_active_loras=0
                )
        finally:
            self.kv_connector.set_disabled(False)

    def get_cache_block_size_bytes(self):
        return sum(
            layer.spec.page_size_bytes
            for layer in self.get_kv_cache_layer_configs().values()
        )
