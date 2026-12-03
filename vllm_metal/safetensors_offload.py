# SPDX-License-Identifier: Apache-2.0
"""Read mlx-lm safetensors MoE experts from the checkpoint instead of keeping them resident.

``SafetensorsExpertStack`` is the safetensors ``OffloadedExpertStack`` of
``vllm_metal.moe_offload``.

Two layouts are read in place: experts stacked under the switch layer's own
path, as mlx-lm saves them (mlx-community conversions), and one tensor per
expert under ``<block>.experts.<j>``, where ``<block>`` holds the switch layer
(the Hugging Face layout mlx-lm stacks at load time). The per-expert layout
needs the checkpoint to use mlx-lm's projection names.
mlx-vlm's ``moe_offload`` needs a repacked copy of the checkpoint and computes
each expert separately, so its outputs differ from ``SwitchGLU``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from vllm_metal.moe_offload import (
    ByteRange,
    OffloadedExpertStack,
    find_expert_projections,
    stack_arrays,
)

# safetensors dtype -> (numpy dtype that reads the raw bytes, MLX dtype).
DTYPES: dict[str, tuple[type, mx.Dtype]] = {
    "U32": (np.uint32, mx.uint32),
    "U8": (np.uint8, mx.uint8),
    "F16": (np.float16, mx.float16),
    "F32": (np.float32, mx.float32),
    "BF16": (np.uint16, mx.bfloat16),
}

# One projection of one expert: {array name: array}.
SafetensorsPart = dict[str, mx.array]


@dataclass(frozen=True, slots=True)
class TensorLocation:
    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class SafetensorsMoEInfo:
    """One array of a projection (``weight``, ``scales``, ...), split by
    expert."""

    name: str
    # One expert's.
    shape: tuple[int, ...]
    dtype: str
    # By expert.
    ranges: list[ByteRange]


class SafetensorsExpertStack(OffloadedExpertStack):
    """A projection's experts in safetensors files."""

    def __init__(self, arrays: list[SafetensorsMoEInfo]) -> None:
        self.num_experts = len(arrays[0].ranges)
        self.expert_bytes = sum(array.ranges[0].nbytes for array in arrays)
        self._arrays = arrays

    def byte_ranges_in_file(self, expert: int) -> list[ByteRange]:
        return [array.ranges[expert] for array in self._arrays]

    def decode(self, expert: int, raws: list[bytes]) -> tuple[SafetensorsPart, int]:
        part = {
            array.name: _to_array(array, raw)
            for array, raw in zip(self._arrays, raws, strict=True)
        }
        return part, sum(len(raw) for raw in raws)

    def assemble(self, replaced: nn.Module, parts: list[SafetensorsPart]) -> nn.Module:
        return stack_arrays(replaced, parts)


def find_expert_stacks(
    model: nn.Module, model_dir: Path
) -> dict[str, SafetensorsExpertStack]:
    """The expert stacks of ``model``'s checkpoint in ``model_dir``, keyed like
    ``find_expert_projections``.

    Reads only the safetensors headers.
    """
    index = _index_checkpoint(model_dir)
    return {
        path: SafetensorsExpertStack(
            [
                _expert_array(index, path, name, projection.num_experts)
                for name, value in projection.items()
                if isinstance(value, mx.array)
            ]
        )
        for path, projection in find_expert_projections(model).items()
    }


def _shard_paths(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return sorted(model_dir.glob("model*.safetensors"))
    with index_path.open() as handle:
        weight_map = json.load(handle)["weight_map"]
    return [model_dir / name for name in sorted(set(weight_map.values()))]


def _index_checkpoint(model_dir: Path) -> dict[str, TensorLocation]:
    index: dict[str, TensorLocation] = {}
    for path in _shard_paths(model_dir):
        with path.open("rb") as handle:
            (header_len,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_len))
        data_start = 8 + header_len
        for name, meta in header.items():
            # An expert tensor in another dtype fails _expert_array with its
            # name.
            if name == "__metadata__" or meta["dtype"] not in DTYPES:
                continue
            index[name] = TensorLocation(
                path,
                data_start + meta["data_offsets"][0],
                tuple(meta["shape"]),
                meta["dtype"],
            )
    return index


def _expert_array(
    index: dict[str, TensorLocation],
    module_path: str,
    name: str,
    num_experts: int,
) -> SafetensorsMoEInfo:
    """Array ``name`` of projection ``module_path``, stacked under the
    projection or saved per expert under ``<block>.experts.<j>``."""
    stacked = index.get(f"{module_path}.{name}")
    if stacked is not None:
        shape = stacked.shape[1:]
        nbytes = _nbytes(shape, stacked.dtype)
        return SafetensorsMoEInfo(
            name,
            shape,
            stacked.dtype,
            [
                ByteRange(stacked.path, stacked.offset + expert * nbytes, nbytes)
                for expert in range(num_experts)
            ],
        )
    layer_path, _, projection = module_path.rpartition(".")
    block_path = layer_path.rpartition(".")[0]
    singles = []
    for expert in range(num_experts):
        single = index.get(f"{block_path}.experts.{expert}.{projection}.{name}")
        if single is None:
            raise KeyError(
                "MoE expert offloading found no checkpoint tensor for "
                f"{module_path}.{name} expert {expert}. Looked for stacked "
                f"'{module_path}.{name}' and per-expert "
                f"'{block_path}.experts.{expert}.{projection}.{name}'."
            )
        singles.append(single)
    return SafetensorsMoEInfo(
        name,
        singles[0].shape,
        singles[0].dtype,
        [
            ByteRange(single.path, single.offset, _nbytes(single.shape, single.dtype))
            for single in singles
        ],
    )


def _nbytes(shape: tuple[int, ...], dtype: str) -> int:
    return int(np.prod(shape)) * np.dtype(DTYPES[dtype][0]).itemsize


def _to_array(array: SafetensorsMoEInfo, raw: bytes) -> mx.array:
    np_dtype, mx_dtype = DTYPES[array.dtype]
    result = mx.array(np.frombuffer(raw, dtype=np_dtype).reshape(array.shape))
    return result.view(mx_dtype) if result.dtype != mx_dtype else result
