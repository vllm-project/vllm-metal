# SPDX-License-Identifier: Apache-2.0
"""Execute vLLM's physical cache layout on MLX; Torch is used only at init."""

from __future__ import annotations

import ctypes
import mmap
import sys
from bisect import bisect_right
from collections.abc import Callable, Sequence
from types import SimpleNamespace

import mlx.core as mx
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
)
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_metal.tensor_bridge import (
    TORCH_TO_MLX_DTYPE,
    torch_to_mlx,
)

_INT32_MAX = 2**31 - 1
logger = init_logger(__name__)


def gather_cache_coords(
    cache: mx.array,
    block_ids: mx.array,
    row_ids: mx.array,
    block_stride: int,
) -> mx.array:
    """Read ``cache[block_ids, row_ids]``; ``block_stride`` is in elements."""
    # MLX selects offset width from logical size, which misses wide pool strides
    # (#1081). Slice before indexing so each gather's offsets fit in 32 bits.
    blocks_per_take = max(_INT32_MAX // block_stride, 1)
    if cache.shape[0] <= blocks_per_take:
        # Index both page axes directly: flattening padded pages materializes
        # the entire pool even when a convolution needs only three rows.
        return cache[block_ids, row_ids]

    row_shape = cache.shape[2:]
    rows = None
    for first in range(0, cache.shape[0], blocks_per_take):
        part = cache[first : first + blocks_per_take]
        local = block_ids - first
        inside = (local >= 0) & (local < part.shape[0])
        taken = part[mx.where(inside, local, 0), row_ids]
        mask = inside.reshape(*inside.shape, *([1] * len(row_shape)))
        rows = taken if rows is None else mx.where(mask, taken, rows)
    assert rows is not None
    return rows


def gather_cache_rows(cache: mx.array, ids: mx.array, block_stride: int) -> mx.array:
    """Read rows from ``(blocks, rows_per_block, ...)``; stride is in elements."""
    rows_per_block = cache.shape[1]
    return gather_cache_coords(
        cache, ids // rows_per_block, ids % rows_per_block, block_stride
    )


# Darwin <sys/mman.h>. Python's mmap module does not expose MADV_ZERO.
_MADV_ZERO = 11


def _load_madvise() -> Callable[[int, int, int], int] | None:
    if sys.platform != "darwin":
        return None
    try:
        madvise = ctypes.CDLL(None).madvise
    except (AttributeError, OSError):
        return None
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    madvise.restype = ctypes.c_int
    return madvise


_madvise = _load_madvise()


def _zero_kv_backing(raw: torch.Tensor) -> None:
    """Zero a flat CPU byte buffer before MLX imports it."""
    if (
        raw.device.type != "cpu"
        or raw.ndim != 1
        or raw.element_size() != 1
        or not raw.is_contiguous()
    ):
        raw.zero_()
        return

    # Round both byte offsets inward. Partial pages may contain other allocations.
    address = raw.data_ptr()
    size = raw.nbytes
    start = (-address) % mmap.PAGESIZE
    stop = size - (address + size) % mmap.PAGESIZE
    if start >= stop:
        raw.zero_()
        return

    # MADV_ZERO clears recycled pages without faulting in untouched ones.
    if (
        _madvise is not None
        and _madvise(address + start, stop - start, _MADV_ZERO) == 0
    ):
        raw[:start].zero_()
        raw[stop:].zero_()
        return

    raw.zero_()
    logger.warning_once(
        "MADV_ZERO %s. Zeroed the KV cache eagerly.",
        "is unavailable" if _madvise is None else "failed",
    )


def allocate_kv_cache_lazily(
    config: KVCacheConfig,
    layout: KVCacheLayout,
) -> dict[str, torch.Tensor]:
    """Keep vLLM's layout without touching the entire pool at startup.

    Uniform attention masks unwritten slots. Mamba reads state before writing
    it, and mixed-precision caches can reinterpret stale bytes as NaN or Inf.
    Both still need a zero-filled backing, including on wake.
    """

    def allocate(size: int) -> torch.Tensor:
        raw = torch.empty(size, dtype=torch.int8, device="cpu")
        if config.needs_kv_cache_zeroing:
            _zero_kv_backing(raw)
        return raw

    return allocate_kv_cache(config, torch.device("cpu"), layout, allocate=allocate)


class CacheViews(Sequence[mx.array]):
    """Layer views following the latest native write to their shared backing."""

    def __init__(self, storage: KVCacheStorage, tensors: Sequence[torch.Tensor]):
        self.storage = storage
        self.descriptors = []
        for t in tensors:
            byte_offset = t.storage_offset() * t.element_size()
            region = bisect_right(storage.region_offsets, byte_offset) - 1
            self.descriptors.append(
                (
                    region,
                    tuple(t.shape),
                    tuple(t.stride()),
                    (byte_offset - storage.region_offsets[region]) // t.element_size(),
                    TORCH_TO_MLX_DTYPE[t.dtype],
                )
            )

    def __len__(self) -> int:
        return len(self.descriptors)

    def __getitem__(self, index: int) -> mx.array:
        from vllm_metal.metal import get_ops

        region, shape, strides, offset, dtype = self.descriptors[index]
        return get_ops().as_strided(
            self.storage.buffers[region].view(dtype), shape, strides, offset
        )

    def __setitem__(self, index: int, value: mx.array) -> None:
        # Native writes alias their input. Track the write on its region so
        # sibling views, including aliases with a different dtype, see it.
        region = self.descriptors[index][0]
        self.storage.buffers[region] = mx.depends(self.storage.buffers[region], [value])

    def gather_rows(self, index: int, ids: mx.array) -> mx.array:
        """Read selected rows from a layer's shared-pool view."""
        _, _, strides, _, _ = self.descriptors[index]
        return gather_cache_rows(self[index][:, None], ids, strides[0])


class KVCacheStorage:
    """Consume vLLM's resolved cache layout and scheduler-owned block IDs."""

    def __init__(self, config: KVCacheConfig):
        self.config = config
        self.specs = {
            name: spec
            for group in config.kv_cache_groups
            for name, spec in group.kv_cache_specs.items()
        }
        self._bind()

    def _bind(self) -> None:
        config = self.config
        self.tensors = allocate_kv_cache_lazily(
            config,
            KVCacheLayout[config.kv_cache_layout],
        )
        first = next(iter(self.tensors.values()))
        self._backing = first.untyped_storage()
        self._raw = torch.empty(0, dtype=torch.uint8).set_(self._backing)
        self.nbytes = self._backing.nbytes()
        # Metal advertises LBNHC: each distinct layer address starts a compact
        # region. Import views of those regions from vLLM's one allocation, so
        # the full cache need not fit in a single Metal buffer.
        self.region_offsets = sorted(
            {
                tensor.offset + i * tensor.layer_stride
                for tensor in config.kv_cache_tensors
                for i in range(len(tensor.layers))
            }
        )
        self._wrap_buffers()
        # CoW/zeroing cover physical bytes exactly once. Layer-outer layouts
        # place a logical block in disjoint regions of this one allocation.
        regions = {}
        for tensor in config.kv_cache_tensors:
            for i, name in enumerate(tensor.layers):
                offset = tensor.offset + i * tensor.layer_stride
                size = self.specs[name].page_size_bytes
                regions[(offset, tensor.block_stride, size)] = torch.as_strided(
                    self._raw,
                    (config.num_blocks, size),
                    (tensor.block_stride, 1),
                    offset,
                )
        self.pages = CacheViews(self, list(regions.values()))

    def _wrap_buffers(self) -> None:
        from vllm_metal.metal import get_ops

        ends = [*self.region_offsets[1:], self.nbytes]
        buffers = [
            torch_to_mlx(self._raw[start:end].view(self.config.num_blocks, -1))
            for start, end in zip(self.region_offsets, ends, strict=True)
        ]
        self._residency = get_ops().KVCacheResidency(buffers)
        self.buffers = buffers
        if self._residency.active:
            logger.info(
                "Keeping %d KV cache regions (%.2f GiB) resident from first use",
                len(buffers),
                self.nbytes / 2**30,
            )
        else:
            logger.warning(
                "Metal residency sets are unavailable; macOS may page out the "
                "%.2f GiB KV cache under memory pressure",
                self.nbytes / 2**30,
            )

    @property
    def released(self) -> bool:
        return not self.buffers

    def release(self) -> None:
        """Free the backing memory in place. Its contents are discarded.

        The tensors keep their identity, so views registered elsewhere (the KV
        offload connector's) see the memory ``reallocate`` brings back. No MLX
        array built from ``buffers`` may outlive this call: the pages go back
        to the OS even while such an array still points at them.
        """
        self.buffers = []
        mx.synchronize()
        self._residency = None
        self._backing.resize_(0)

    def reallocate(self) -> None:
        """Bring the backing memory back with the layout vLLM scheduled against."""
        self._backing.resize_(self.nbytes)
        if self.config.needs_kv_cache_zeroing:
            _zero_kv_backing(self._raw)
        self._wrap_buffers()

    def depend(self, arrays: Sequence[mx.array]) -> None:
        if arrays:
            self.buffers = mx.depends(self.buffers, list(arrays))

    def views(self, tensors: Sequence[torch.Tensor]) -> CacheViews:
        return CacheViews(self, tensors)

    def state_views(self, names: Sequence[str]) -> list[CacheViews]:
        states = []
        for name in names:
            spec = self.specs[name]
            binding = SimpleNamespace(
                get_state_shape=lambda spec=spec: spec.shapes,
                get_state_dtype=lambda spec=spec: spec.dtypes,
                # TODO: call spec.split_states directly when the pinned vLLM is 0.36.
                state_alignment=getattr(spec, "state_alignment", 1),
            )
            MambaBase.bind_kv_cache(binding, self.tensors[name])
            states.append(binding.kv_cache)
        return [self.views(component) for component in zip(*states, strict=True)]

    def copy_blocks(self, pairs: Sequence[tuple[int, int]]) -> None:
        if not pairs:
            return
        from vllm_metal.metal import get_ops

        src, dst = zip(*pairs, strict=True)
        src_ids, dst_ids = mx.array(src, dtype=mx.int32), mx.array(dst, dtype=mx.int32)
        # Snapshot all sources before any destination writes, including cycles.
        sources = [page[src_ids] for page in self.pages]
        self.depend(sources)
        for i, rows in enumerate(sources):
            self.pages[i] = get_ops().gdn_state_scatter(self.pages[i], rows, dst_ids)

    def zero_blocks(self, ids: Sequence[int]) -> None:
        if not ids:
            return
        from vllm_metal.metal import get_ops

        ids = sorted(set(ids))
        indices = mx.array(ids, dtype=mx.int32)
        for i, page in enumerate(self.pages):
            self.pages[i] = get_ops().gdn_state_scatter(page, page, indices, zero=True)

    def scatter_rows(self, rows: Sequence[mx.array], block_ids: Sequence[int]) -> None:
        """Scatter ``rows[i]`` into page ``i`` at the ``block_ids`` slots.

        One entry in ``rows`` per page, as the KV offloading worker's loads
        provide. An MLX index-assign on a page view would never reach the
        backing buffer, so the write goes through the native scatter like
        ``copy_blocks`` does.
        """
        if len(rows) != len(self.pages):
            raise ValueError(
                f"scatter_rows takes one row array per page: got {len(rows)} "
                f"for {len(self.pages)} pages"
            )
        if not rows:
            return
        from vllm_metal.metal import get_ops

        dst = mx.array(block_ids, dtype=mx.int32)
        for i, page_rows in enumerate(rows):
            self.pages[i] = get_ops().gdn_state_scatter(self.pages[i], page_rows, dst)
