# SPDX-License-Identifier: Apache-2.0
"""Upstream vLLM Model Runner V2 with MPS device operations."""

import torch
from vllm.config import set_current_vllm_config
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_metal.pytorch_backend.bindings import install


def _dense_page_span(pages: torch.Tensor, num_blocks: int) -> int | None:
    """Byte span of one dense block slice, or None if the block has gaps."""
    el = pages.element_size()
    span = el + sum(
        (pages.shape[d] - 1) * pages.stride(d) * el for d in range(1, pages.ndim)
    )
    if (
        span <= pages.stride(0) * el
        and pages.numel() // num_blocks * el == span
        and all(pages.stride(d) > 0 for d in range(1, pages.ndim) if pages.shape[d] > 1)
    ):
        return span
    return None


class MPSKVBlockZeroer:
    """Clear scheduler blocks through the allocator's existing tensor views."""

    def __init__(self, caches, num_blocks):
        self.pages = []
        # Match upstream KVBlockZeroer: overlaid dense views share a base
        # address and block stride, so keep only the widest page span.
        seen_ptrs = {}
        seen_exact = set()
        for cache in caches:
            if not cache.numel():
                continue
            pages = cache.unflatten(0, (num_blocks, cache.shape[0] // num_blocks))
            dp = pages.data_ptr()
            el = pages.element_size()
            span = _dense_page_span(pages, num_blocks)
            if span is not None:
                key = (dp, pages.stride(0) * el)
                if (prev := seen_ptrs.get(key)) is not None:
                    idx, prev_span = prev
                    if span > prev_span:
                        self.pages[idx] = pages
                        seen_ptrs[key] = (idx, span)
                    continue
                seen_ptrs[key] = (len(self.pages), span)
            else:
                exact = (dp, tuple(pages.shape), tuple(pages.stride()), el)
                if exact in seen_exact:
                    continue
                seen_exact.add(exact)
            self.pages.append(pages)

    @classmethod
    def from_attn_groups(
        cls,
        device,
        attn_groups_iter,
        kernel_block_sizes,
        static_forward_context,
        num_blocks,
    ):
        caches = []
        for group in attn_groups_iter:
            if not isinstance(group.kv_cache_spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            for layer_name in group.layer_names:
                kv = static_forward_context[layer_name].kv_cache
                if not isinstance(kv, torch.Tensor):
                    continue
                if group.kernel_block_stride:
                    kv = group.map_kv_cache_to_manager_blocks(kv, num_blocks)
                if kv.device.type != device.type:
                    continue
                caches.append(kv)
        return cls(caches, num_blocks)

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

    def load_model(self, *args, **kwargs):
        self.vllm_config.load_config.device = "mps"
        with set_current_vllm_config(self.vllm_config):
            super().load_model(*args, **kwargs)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        self._init_kv_zero_meta()

    def _init_kv_zero_meta(self):
        self.kv_block_zeroer = MPSKVBlockZeroer.from_attn_groups(
            self.device,
            (g for groups in self.attn_groups for g in groups),
            self.kernel_block_sizes,
            self.compilation_config.static_forward_context,
            self.kv_cache_config.num_blocks,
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
