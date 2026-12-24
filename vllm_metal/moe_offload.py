# SPDX-License-Identifier: Apache-2.0
"""Stream routed MoE experts from the checkpoint instead of keeping them resident.

Experts are the bulk of an MoE checkpoint, but each token uses only ``top_k``
of them. With offloading enabled, the expert tensors stay on disk and each
MoE layer reads the experts its tokens route to, through a byte-bounded LRU
cache. The layer stacks the selected experts and runs mlx-lm's own
``SwitchGLU`` or ``SwitchMLP`` forward with remapped expert indices.

This module is format-agnostic. A checkpoint format implements
``OffloadedExpertStack`` for each projection that ``find_expert_projections``
finds: ``vllm_metal.safetensors_offload`` for mlx-lm safetensors and
``vllm_metal.gguf.offload`` for GGUF. ``offload_experts`` then swaps each
projection for an ``OffloadedSwitchLinear`` reading its stack, and makes each
switch layer load its experts into all projections at once.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched, chain, islice
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchGLU,
    SwitchLinear,
    SwitchMLP,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

# Parallel preads; SSD reads are latency bound.
READ_THREADS = 8

# A call reading this many times a layer's fair share is a prefill, not a
# decode step: it may claim the other layers' private caches.
WIDE_CALL_SHARE = 2


@dataclass(frozen=True, slots=True)
class ByteRange:
    path: Path
    offset: int
    nbytes: int


class ExpertStore:
    """Byte-bounded expert caches: one LRU per layer, the rest shared.

    A layer keeps what it last read, so a cache below one step still hits; a
    prefill wider than a layer's share reclaims the other layers' caches.
    """

    def __init__(self, cache_bytes: int, stack_bytes: int, num_layers: int = 1) -> None:
        self._cache_bytes = cache_bytes
        self._num_layers = max(1, num_layers)
        # Prefill can need every expert of a layer; its values outlive eviction.
        self.reserved_bytes = max(cache_bytes, stack_bytes) + stack_bytes
        self._private: dict[int, OrderedDict[Hashable, tuple[Any, int]]] = {}
        self._private_bytes: dict[int, int] = {}
        self._shared: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._shared_bytes = 0
        # Bytes each layer read in its last call: bounds that layer's cache.
        self._step_bytes: dict[int, int] = {}
        # Order in which layers last kept an entry: a prefill reclaims from the
        # least recently used ones first.
        self._used: dict[int, int] = {}
        self._tick = 0
        self._handles: dict[Path, int] = {}
        self._pool = ThreadPoolExecutor(max_workers=READ_THREADS)
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def observe_step(self, layer: int, step_bytes: int) -> None:
        """Record the bytes ``layer`` reads per call, all projections included."""
        self._step_bytes[layer] = step_bytes

    def fetch(
        self, stack: OffloadedExpertStack, experts: list[int], layer: int = 0
    ) -> Callable[[], list[Any]]:
        """Start reading the ``stack``'s uncached ``experts``.

        The returned function waits, caches each expert as ``stack`` decodes
        it, and returns every expert in order. ``layer`` is its MoE layer.
        """
        keys = [(stack, expert) for expert in experts]
        values = {key: self._get(layer, key) for key in keys}
        ranges = {
            key: stack.byte_ranges_in_file(key[1])
            for key, value in values.items()
            if value is None
        }
        raws = self._read_all([piece for pieces in ranges.values() for piece in pieces])

        def wait() -> list[Any]:
            for key, pieces in ranges.items():
                value, nbytes = stack.decode(key[1], list(islice(raws, len(pieces))))
                # Cached only once decoded, so a failed read is retried.
                values[key] = value
                self._retain(layer, key, value, nbytes)
                self.misses += 1
            # The returned values outlive their eviction until the layer
            # stacks them.
            self._trim(layer)
            return [values[key] for key in keys]

        return wait

    def clear(self) -> None:
        self._shared.clear()
        self._shared_bytes = 0
        self._private.clear()
        self._private_bytes.clear()
        self._step_bytes.clear()
        self._used.clear()
        self._tick = 0
        self.bytes = 0

    def close(self) -> None:
        """Wait for pending reads and close all checkpoint files."""
        self._pool.shutdown()
        for handle in self._handles.values():
            os.close(handle)
        self._handles.clear()
        self.clear()

    def _get(self, layer: int, key: Hashable) -> Any | None:
        private = self._private.get(layer)
        if private is not None and key in private:
            self.hits += 1
            private.move_to_end(key)
            return private[key][0]
        if key not in self._shared:
            return None
        self.hits += 1
        value, nbytes = self._shared.pop(key)
        self._shared_bytes -= nbytes
        self.bytes -= nbytes
        # A layer's own recent expert wins a place in its private cache.
        self._retain(layer, key, value, nbytes)
        return value

    def _retain(self, layer: int, key: Hashable, value: Any, nbytes: int) -> None:
        private = self._private.setdefault(layer, OrderedDict())
        previous = private.get(key)
        if previous is not None:
            self._private_bytes[layer] -= previous[1]
            self.bytes -= previous[1]
        private[key] = (value, nbytes)
        self._private_bytes[layer] = self._private_bytes.get(layer, 0) + nbytes
        self.bytes += nbytes
        self._used[layer] = self._tick
        self._tick += 1
        self._spill(layer)

    def _spill(self, layer: int) -> None:
        """Move the entries beyond a layer's private budget to the shared LRU."""
        private = self._private[layer]
        size = self._private_bytes[layer]
        budget = self._private_budget(layer)
        while size > budget and private:
            key, (value, nbytes) = private.popitem(last=False)
            size -= nbytes
            self._shared[key] = (value, nbytes)
            self._shared_bytes += nbytes
        self._private_bytes[layer] = size

    def _private_budget(self, layer: int) -> int:
        """Bytes ``layer`` may keep before its entries share a cache."""
        fair = self._cache_bytes // self._num_layers
        step_bytes = self._step_bytes.get(layer)
        if not step_bytes:
            return fair
        return min(step_bytes, fair)

    def _trim(self, active: int | None = None) -> None:
        """Evict the least recently used entries down to the budget.

        Only the bytes the private caches hold count against the shared pool:
        a layer whose experts all spilled keeps no reservation. The ``active``
        layer's call may be a prefill, which reclaims the other layers' private
        entries for its own experts.
        """
        for layer in list(self._private):
            self._spill(layer)
        if active is not None:
            self._reclaim(active)
        reserved = sum(self._private_bytes.values())
        while self._shared_bytes > self._cache_bytes - reserved:
            _, (_, nbytes) = self._shared.popitem(last=False)
            self._shared_bytes -= nbytes
            self.bytes -= nbytes

    def _reclaim(self, active: int) -> None:
        """Demote other layers' private entries to the shared cache, so a call
        wider than ``active``'s fair share is served without going over."""
        fair = self._cache_bytes // self._num_layers
        demand = self._step_bytes.get(active, 0)
        if demand <= WIDE_CALL_SHARE * fair:
            return
        excess = min(demand, self._cache_bytes) - fair
        for layer in sorted(
            (layer for layer in self._private if layer != active),
            key=lambda layer: self._used.get(layer, 0),
        ):
            private = self._private[layer]
            while excess > 0 and private:
                key, (value, nbytes) = private.popitem(last=False)
                self._private_bytes[layer] -= nbytes
                self._shared[key] = (value, nbytes)
                # Reclaimed entries go first: the layer that needs the room
                # keeps its own experts.
                self._shared.move_to_end(key, last=False)
                self._shared_bytes += nbytes
                excess -= nbytes
            if excess <= 0:
                return

    def _read_all(self, pieces: list[ByteRange]) -> Iterator[bytes]:
        """Start reading ``pieces``; the result yields their bytes in order."""
        for piece in pieces:
            if piece.path not in self._handles:
                # Opened here: reads run on pool threads.
                self._handles[piece.path] = os.open(piece.path, os.O_RDONLY)
        # One batch per I/O worker: a wide prefill otherwise schedules
        # hundreds of reads for one projection.
        batch_size = max(1, cdiv(len(pieces), READ_THREADS))
        futures = [
            self._pool.submit(self._read_batch, batch)
            for batch in batched(pieces, batch_size)
        ]
        return chain.from_iterable(future.result() for future in futures)

    def _read_batch(self, pieces: tuple[ByteRange, ...]) -> list[bytes]:
        return [
            os.pread(self._handles[piece.path], piece.nbytes, piece.offset)
            for piece in pieces
        ]


class OffloadedExpertStack(ABC):
    """One projection's experts in a checkpoint file: where each sits, how to
    decode it, and how to assemble the decoded experts for a call."""

    num_experts: int
    # One expert's decoded bytes.
    expert_bytes: int

    @abstractmethod
    def byte_ranges_in_file(self, expert: int) -> list[ByteRange]: ...

    @abstractmethod
    def decode(self, expert: int, raws: list[bytes]) -> tuple[Any, int]:
        """The expert decoded from its ``ranges``' bytes, and its byte size."""

    @abstractmethod
    def assemble(self, replaced: nn.Module, parts: list[Any]) -> nn.Module:
        """A module computing ``parts`` as experts 0.., in place of
        ``replaced``."""


class OffloadedSwitchLinear(nn.Module):
    """An expert projection whose experts stay in the checkpoint.

    It stands in for the ``SwitchLinear`` or ``QuantizedSwitchLinear`` it
    replaces. For each call, its ``OffloadedSwitchLayer`` calls ``load`` with
    the experts the call routes to, which ``__call__`` then numbers 0.. in
    that order, and ``unload`` after.
    """

    def __init__(self, replaced: nn.Module, expert_stack: OffloadedExpertStack) -> None:
        super().__init__()
        self.expert_stack = expert_stack
        self._pending: Callable[[], list[Any]] | None = None
        _strip_arrays(replaced)
        # Hidden from the module tree: experts are stacked onto it only
        # during a call.
        object.__setattr__(self, "_replaced", replaced)

    @property
    def num_experts(self) -> int:
        return self.expert_stack.num_experts

    def load(self, touched: list[int], store: ExpertStore, layer: int) -> None:
        """Start fetching the ``touched`` experts from ``store``; ``__call__``
        waits for them."""
        self._pending = store.fetch(self.expert_stack, touched, layer)

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        assert self._pending is not None, "load must precede each call"
        stacked = self.expert_stack.assemble(self._replaced, self._pending())
        return stacked(x, indices, sorted_indices=sorted_indices)

    def unload(self) -> None:
        self._pending = None
        _strip_arrays(self._replaced)


class OffloadedSwitchLayer:
    """Mixin for an mlx-lm switch layer whose projections are
    ``OffloadedSwitchLinear``.

    Each call loads the experts it routes to into every projection, then runs
    mlx-lm's own forward. It syncs with the host mid-forward to read its
    routing.
    """

    _store: ExpertStore
    # Index of this layer in the model's MoE layers, for its private cache.
    _layer_index: int

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        projections = _offloaded_projections(self)
        # Routing must be known on the host to pick the experts to read.
        touched = np.unique(np.asarray(indices)).tolist()
        self._store.observe_step(
            self._layer_index,
            len(touched) * sum(p.expert_stack.expert_bytes for p in projections),
        )
        # Every projection starts its reads before any waits on them.
        for projection in projections:
            projection.load(touched, self._store, self._layer_index)
        compact = mx.zeros((projections[0].num_experts,), dtype=indices.dtype)
        compact[mx.array(touched)] = mx.arange(len(touched), dtype=indices.dtype)
        try:
            return super().__call__(x, compact[indices])
        finally:
            for projection in projections:
                projection.unload()


class OffloadedSwitchGLU(OffloadedSwitchLayer, SwitchGLU):
    """``SwitchGLU`` reading its experts per call."""


class OffloadedSwitchMLP(OffloadedSwitchLayer, SwitchMLP):
    """``SwitchMLP`` reading its experts per call."""


_OFFLOADED_LAYERS: dict[type[nn.Module], type[OffloadedSwitchLayer]] = {
    SwitchGLU: OffloadedSwitchGLU,
    SwitchMLP: OffloadedSwitchMLP,
}


def stack_arrays(module: nn.Module, parts: list[dict[str, mx.array]]) -> nn.Module:
    """``module`` holding ``parts`` stacked, one per expert."""
    for name in parts[0]:
        module[name] = mx.stack([part[name] for part in parts])
    return module


def find_expert_projections(model: nn.Module) -> dict[str, nn.Module]:
    """The resident expert projections of every ``SwitchGLU`` and ``SwitchMLP``
    of ``model``, by module path.

    Only switch layer children count: DeepSeek V4.1 also runs attention through
    a ``SwitchLinear``.
    """
    return {
        f"{path}.{name}": projection
        for path, layer in _switch_layers(model).items()
        for name, projection in _resident_projections(layer).items()
    }


def offload_experts(
    model: nn.Module, stacks: Mapping[str, OffloadedExpertStack], cache_bytes: int
) -> ExpertStore:
    """Replace each expert projection of ``model`` with an
    ``OffloadedSwitchLinear`` reading its stack in ``stacks``, and each switch
    layer with its ``OffloadedSwitchLayer``, reading through one new store of
    ``cache_bytes``.

    ``stacks`` is keyed like ``find_expert_projections``. Nothing is evaluated.
    """
    layers = _switch_layers(model)
    for path, layer in layers.items():
        if type(layer) not in _OFFLOADED_LAYERS:
            raise TypeError(f"No offloaded layer for {type(layer).__name__}.")
        projections = _resident_projections(layer)
        if not projections:
            raise ValueError(f"MoE expert offloading found no projections of {path}.")
        for name, projection in projections.items():
            stack = stacks.get(f"{path}.{name}")
            if stack is None:
                raise ValueError(
                    f"MoE expert offloading found no experts for {path}.{name}."
                )
            if stack.num_experts != projection.num_experts:
                raise ValueError(
                    f"MoE expert offloading found {stack.num_experts} experts for "
                    f"{path}.{name}, the model has {projection.num_experts}."
                )
            layer[name] = OffloadedSwitchLinear(projection, stack)
    stack_bytes = max(
        sum(
            p.num_experts * p.expert_stack.expert_bytes
            for p in _offloaded_projections(layer)
        )
        for layer in layers.values()
    )
    store = ExpertStore(cache_bytes, stack_bytes, num_layers=len(layers))
    for index, layer in enumerate(layers.values()):
        # In place: the layer keeps its children, so parameter paths hold.
        layer.__class__ = _OFFLOADED_LAYERS[type(layer)]
        layer._store = store
        layer._layer_index = index
    files = {piece.path for s in stacks.values() for piece in s.byte_ranges_in_file(0)}
    logger.info(
        "MoE expert offloading: %d layers stream experts from %s with a "
        "%.2f GiB cache.",
        len(layers),
        os.path.commonpath(files),
        cache_bytes / 2**30,
    )
    return store


def _switch_layers(model: nn.Module) -> dict[str, nn.Module]:
    layers: dict[str, nn.Module] = {
        path: module
        for path, module in sorted(model.named_modules())
        if isinstance(module, SwitchGLU | SwitchMLP)
    }
    if not layers:
        raise ValueError(
            "MoE expert offloading requires a model with mlx-lm SwitchGLU or "
            "SwitchMLP experts."
        )
    return layers


def _resident_projections(layer: nn.Module) -> dict[str, nn.Module]:
    return {
        name: child
        for name, child in layer.children().items()
        if isinstance(child, SwitchLinear | QuantizedSwitchLinear)
    }


def _strip_arrays(module: nn.Module) -> None:
    for key in [k for k, v in module.items() if isinstance(v, mx.array)]:
        del module[key]


def _offloaded_projections(layer: Any) -> list[OffloadedSwitchLinear]:
    return [
        child
        for child in layer.children().values()
        if isinstance(child, OffloadedSwitchLinear)
    ]
