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

from dataclasses import dataclass

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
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


@dataclass(frozen=True)
class LayerPlacement:
    """Where one layer's cache view lives in the split backing."""

    name: str
    tensor: KVCacheTensor
    spec: KVCacheSpec
    kernel_block_size: int | None
    start: int
    end: int
    chunk: int
    offset: int


@dataclass(frozen=True)
class KVBackingPlan:
    """Virtual layer regions and the buffers that hold them."""

    chunks: tuple[tuple[int, int], ...]
    layers: dict[str, LayerPlacement]

    @property
    def nbytes(self) -> int:
        return sum(end - start for start, end in self.chunks)


def plan_kv_cache_backing(
    kv_cache_config: KVCacheConfig,
    layout: KVCacheLayout,
    *,
    chunk_limit: int,
    kernel_block_sizes: list[int] | None = None,
) -> KVBackingPlan:
    """Map every layer region to a chunk no larger than ``chunk_limit``.

    Regions are virtual byte intervals. Regions from different cache groups
    that name the same bytes (the layer-compact overlay) share one chunk
    placement; disjoint regions are packed into chunks in virtual order.
    """
    if layout != _SUPPORTED_LAYOUT:
        raise NotImplementedError(
            f"The split MPS KV cache requires {_SUPPORTED_LAYOUT.name}, "
            f"got {layout.name}."
        )
    if chunk_limit <= 0:
        raise ValueError(
            "No MPS KV cache allocation fits below this device's maxBufferLength"
        )

    regions = []
    names_by_interval: dict[tuple[int, int], list[str]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.host_resident:
            raise NotImplementedError(
                "Host-resident KV cache tensors are unsupported by the MPS backend."
            )
        group_id, spec = layer_spec_for_tensor(kv_cache_config, tensor)
        if not spec.has_layer_views:
            raise NotImplementedError(
                f"MPS KV cache layer {tensor.layers[0]!r} has no per-layer view."
            )
        region_bytes = kv_cache_config.num_blocks_of(tensor) * tensor.block_stride
        if tensor.layer_stride != region_bytes:
            raise ValueError(
                f"MPS KV cache tensor for {tensor.layers[0]!r} is not layer-compact: "
                f"layer stride {tensor.layer_stride} != {region_bytes} bytes"
            )
        kernel_block_size = layer_kernel_block_size(group_id, kernel_block_sizes)
        for layer_index, name in enumerate(tensor.layers):
            start = tensor.offset + layer_index * tensor.layer_stride
            end = start + region_bytes
            regions.append((name, tensor, spec, kernel_block_size, start, end))
            names_by_interval.setdefault((start, end), []).append(name)

    # Overlaid regions must match byte for byte; anything else has no
    # single layout that the per-layer views can share.
    ordered = sorted(names_by_interval)
    previous_end = None
    for start, end in ordered:
        if end <= start:
            raise ValueError(f"MPS KV cache region [{start}, {end}) is empty")
        if previous_end is not None and start < previous_end:
            raise ValueError(
                "MPS KV cache layer regions overlap partially; the split "
                "allocator needs regions that are disjoint or identical."
            )
        if end - start > chunk_limit:
            names = names_by_interval[(start, end)]
            shared = f" (shared by {len(names)} layers)" if len(names) > 1 else ""
            raise ValueError(
                f"MPS KV cache region for layer {names[0]!r}{shared} needs "
                f"{end - start} bytes, which does not fit in one Metal buffer "
                f"({chunk_limit} bytes on this device). Reduce the KV cache "
                "size or the maximum sequence length."
            )
        previous_end = end

    chunks: list[tuple[int, int]] = []
    chunk_start = chunk_end = None
    for start, end in ordered:
        if chunk_start is None:
            chunk_start, chunk_end = start, end
        elif end - chunk_start <= chunk_limit:
            chunk_end = end
        else:
            chunks.append((chunk_start, chunk_end))
            chunk_start, chunk_end = start, end
    chunks.append((chunk_start, chunk_end))

    placement_by_interval = {}
    chunk_index = 0
    for start, end in ordered:
        while chunks[chunk_index][1] < end:
            chunk_index += 1
        chunk, chunk_start = chunks[chunk_index]
        assert chunk <= start and end <= chunk_start
        placement_by_interval[(start, end)] = (chunk_index, start - chunk)

    layers = {}
    for name, tensor, spec, kernel_block_size, start, end in regions:
        if name in layers:
            raise ValueError(f"MPS KV cache layer {name!r} is placed twice")
        chunk, offset = placement_by_interval[(start, end)]
        layers[name] = LayerPlacement(
            name=name,
            tensor=tensor,
            spec=spec,
            kernel_block_size=kernel_block_size,
            start=start,
            end=end,
            chunk=chunk,
            offset=offset,
        )
    return KVBackingPlan(tuple(chunks), layers)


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
    if allocate is not None:
        raise NotImplementedError(
            "The split MPS KV cache does not support the upstream ``allocate`` "
            "hook (extensible KV cache)."
        )
    if chunk_limit is None:
        chunk_limit = device_max_buffer_bytes()
    plan = plan_kv_cache_backing(
        kv_cache_config,
        layout,
        chunk_limit=chunk_limit,
        kernel_block_sizes=kernel_block_sizes,
    )
    buffers = [
        torch.zeros(end - start, dtype=torch.int8, device=device)
        for start, end in plan.chunks
    ]
    kv_caches: dict[str, torch.Tensor] = {}
    for name, placement in plan.layers.items():
        chunk_start, chunk_end = plan.chunks[placement.chunk]
        (view,) = create_kv_cache_views(
            buffers[placement.chunk],
            placement.spec,
            kv_cache_config.num_blocks_of(placement.tensor),
            layout,
            KVCacheTensor(
                size=chunk_end - chunk_start,
                layers=[name],
                layer_stride=placement.tensor.layer_stride,
                block_stride=placement.tensor.block_stride,
                offset=placement.offset,
            ),
            kernel_block_size=placement.kernel_block_size,
        )
        kv_caches[name] = view
    logger.info(
        "MPS KV cache: %d blocks across %d Metal buffer%s (%.2f GiB total, "
        "largest %.2f GiB)",
        kv_cache_config.num_blocks,
        len(plan.chunks),
        "" if len(plan.chunks) == 1 else "s",
        plan.nbytes / 2**30,
        max(end - start for start, end in plan.chunks) / 2**30,
    )
    return kv_caches
