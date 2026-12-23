# SPDX-License-Identifier: Apache-2.0
"""Split the PyTorch-MPS KV cache backing across Metal buffers.

Upstream vLLM places every KV layer in one int8 backing tensor, which PyTorch
MPS cannot allocate once the allocation reaches ``MTLDevice.maxBufferLength``.
MPS supports only the layer-compact LBNHC layout: each layer owns a contiguous
region, and cache groups overlay their layers by index. A layer view therefore
never needs bytes from another layer's region, so each chunk of layer regions
can live in its own Metal buffer while the per-layer views keep upstream's
layout.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
    create_kv_cache_views,
)
from vllm.v1.worker.utils import layer_kernel_block_size, layer_spec_for_tensor

logger = init_logger(__name__)

# PyTorch's MPS allocator rounds large heaps up to this size (kRoundLarge) and
# requires the rounded allocation to stay below MTLDevice.maxBufferLength.
_MPS_HEAP_ALIGNMENT = 2 << 20
_SUPPORTED_LAYOUT = KVCacheLayout.LBNHC


def max_buffer_bytes(limit: int) -> int:
    """Largest single MPS allocation that stays below ``maxBufferLength``."""
    return (limit - 1) // _MPS_HEAP_ALIGNMENT * _MPS_HEAP_ALIGNMENT


def device_max_buffer_bytes() -> int:
    """Largest single allocation on the current MPS device."""
    from vllm_metal.pytorch_backend.mps_ops import _load_mps_module

    return max_buffer_bytes(_load_mps_module().max_buffer_length())


def _pack_layers(
    config: KVCacheConfig, chunk_limit: int
) -> tuple[list[int], dict[int, tuple[int, int]]]:
    """Return buffer sizes and map each virtual layer start to (buffer, offset)."""
    # LBNHC gives each layer a contiguous region. Cache groups overlay
    # identical regions, so pack each interval only once.
    regions = set()
    for tensor in config.kv_cache_tensors:
        stride = tensor.layer_stride
        if stride > chunk_limit:
            raise ValueError(
                f"MPS KV cache region for layer {tensor.layers[0]!r} needs "
                f"{stride} bytes, which does not fit in one Metal buffer "
                f"({chunk_limit} bytes on this device). Reduce the KV cache size."
            )
        for i in range(len(tensor.layers)):
            start = tensor.offset + i * stride
            regions.add((start, start + stride))

    sizes: list[int] = []
    placements = {}
    chunk_start = previous_end = 0
    for start, end in sorted(regions):
        if start < previous_end:
            raise ValueError("MPS KV cache layer regions overlap partially")
        if not sizes or end - chunk_start > chunk_limit:
            chunk_start = start
            sizes.append(0)
        sizes[-1] = end - chunk_start
        placements[start] = (len(sizes) - 1, start - chunk_start)
        previous_end = end
    return sizes, placements


def allocate_kv_cache_split(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int] | None = None,
    allocate=None,
    *,
    chunk_limit: int | None = None,
) -> dict[str, torch.Tensor]:
    """Allocate the MPS KV cache in one or more buffers under ``chunk_limit``.

    Returns the same per-layer views as ``vllm.v1.worker.utils.allocate_kv_cache``.
    """
    if not kv_cache_config.kv_cache_tensors:
        return {}
    if layout != _SUPPORTED_LAYOUT:
        raise NotImplementedError(
            f"The split MPS KV cache requires {_SUPPORTED_LAYOUT.name}, "
            f"got {layout.name}."
        )
    if allocate is not None:
        raise NotImplementedError(
            "The split MPS KV cache does not support the upstream ``allocate`` "
            "hook (extensible KV cache)."
        )
    if chunk_limit is None:
        chunk_limit = device_max_buffer_bytes()
    sizes, placements = _pack_layers(kv_cache_config, chunk_limit)
    buffers = [torch.zeros(size, dtype=torch.int8, device=device) for size in sizes]
    kv_caches = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        group_id, spec = layer_spec_for_tensor(kv_cache_config, tensor)
        kernel_block_size = layer_kernel_block_size(group_id, kernel_block_sizes)
        for i, name in enumerate(tensor.layers):
            chunk, offset = placements[tensor.offset + i * tensor.layer_stride]
            (view,) = create_kv_cache_views(
                buffers[chunk],
                spec,
                kv_cache_config.num_blocks_of(tensor),
                layout,
                replace(tensor, size=sizes[chunk], layers=[name], offset=offset),
                kernel_block_size=kernel_block_size,
            )
            kv_caches[name] = view
    logger.info(
        "MPS KV cache: %d blocks across %d Metal buffer%s (%.2f GiB total, "
        "largest %.2f GiB)",
        kv_cache_config.num_blocks,
        len(sizes),
        "" if len(sizes) == 1 else "s",
        sum(sizes) / 2**30,
        max(sizes) / 2**30,
    )
    return kv_caches
