# SPDX-License-Identifier: Apache-2.0
"""Upstream vLLM Model Runner V2 with MPS device operations."""

import torch
from vllm.config import set_current_vllm_config
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_metal.pytorch_backend.bindings import install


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
        # Zero each block view directly: MPS index_fill_ requires 32-bit
        # tensor indexing (span <= 2^31 - 1) and is slower than per-block
        # blits on large cache pages.
        unique_ids = tuple(dict.fromkeys(block_ids))
        for pages in self.pages:
            for block_id in unique_ids:
                pages[block_id].zero_()


class MPSModelRunner(GPUModelRunner):
    def __init__(self, vllm_config):
        install()
        super().__init__(vllm_config, torch.device("mps:0"))

    def load_model(self, *args, **kwargs):
        self.vllm_config.load_config.device = "mps"
        with set_current_vllm_config(self.vllm_config):
            super().load_model(*args, **kwargs)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        self.kv_block_zeroer = MPSKVBlockZeroer(
            self.kv_caches, kv_cache_config.num_blocks
        )

    def warm_up(self):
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
