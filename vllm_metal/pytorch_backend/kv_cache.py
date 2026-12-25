# SPDX-License-Identifier: Apache-2.0
"""Split LBNHC backing at layer boundaries and let vLLM allocate each chunk."""

from dataclasses import replace

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayout, KVCacheTensor
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_metal.pytorch_backend.mps_ops import _load_mps_module

logger = init_logger(__name__)


def max_buffer_bytes(limit: int) -> int:
    # MPS rounds heaps up to 2 MiB and requires a strict upper bound.
    alignment = 2 << 20
    return (limit - 1) // alignment * alignment


def allocate_kv_cache_split(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int] | None = None,
    allocate=None,
    *,
    chunk_limit: int | None = None,
) -> dict[str, torch.Tensor]:
    tensors = kv_cache_config.kv_cache_tensors
    if not tensors:
        return {}
    if layout != KVCacheLayout.LBNHC or allocate is not None:
        raise NotImplementedError("MPS requires LBNHC and the default KV allocator")
    if chunk_limit is None:
        chunk_limit = max_buffer_bytes(_load_mps_module().max_buffer_length())
    if tensors[0].size <= chunk_limit:
        return allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes)

    # Sort by virtual position so overlaid layers land in the same buffer.
    layers = sorted(
        (t.offset + i * t.layer_stride, name, t)
        for t in tensors
        for i, name in enumerate(t.layers)
    )
    chunks: list[list[KVCacheTensor]] = []
    base = last_start = last_end = 0
    for start, name, tensor in layers:
        size = tensor.layer_stride
        end = start + size
        if size > chunk_limit:
            raise ValueError(
                f"{name!r} needs {size} bytes, exceeding one Metal buffer ({chunk_limit} B)"
            )
        if start < last_end and (start, end) != (last_start, last_end):
            raise ValueError("MPS KV cache layer regions overlap partially")
        if not chunks or end - base > chunk_limit:
            base = start
            chunks.append([])
        chunks[-1].append(replace(tensor, layers=[name], offset=start - base))
        last_start, last_end = start, end

    views = {}
    sizes = []
    for chunk in chunks:
        size = chunk[-1].offset + chunk[-1].layer_stride
        sizes.append(size)
        for layer in chunk:
            layer.size = size
        part = replace(kv_cache_config, kv_cache_tensors=chunk)
        views.update(allocate_kv_cache(part, device, layout, kernel_block_sizes))
    logger.info(
        "MPS KV cache: %d blocks across %d Metal buffers (%.2f GiB total, largest %.2f GiB)",
        kv_cache_config.num_blocks,
        len(chunks),
        sum(sizes) / 2**30,
        max(sizes) / 2**30,
    )
    return {name: views[name] for tensor in tensors for name in tensor.layers}
