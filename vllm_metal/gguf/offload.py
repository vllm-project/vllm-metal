# SPDX-License-Identifier: Apache-2.0
"""Read GGUF MoE experts from the file instead of keeping them resident.

``GGUFExpertStack`` is the GGUF ``OffloadedExpertStack`` of
``vllm_metal.moe_offload``. With offloading enabled, the GGUF loader leaves
each expert stack in the file, at a ``GGUFMoELocation``, and hands its
``GGUFExpertStack`` to ``offload_experts`` before reading any other weight.

Plain experts stack into the model's own ``SwitchLinear``; quantized experts
stack into a ``GGUFSwitchLinear``, whose tensor runs the qtype's kernel as the
resident model does.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from gguf import GGMLQuantizationType

from vllm_metal.gguf.decode import (
    PLAIN_NUMPY_DTYPES,
    GGUFQuantTensor,
    decode_plain_tensor,
    decode_quant_tensor,
)
from vllm_metal.gguf.wrappers import GGUFSwitchLinear
from vllm_metal.moe_offload import (
    ByteRange,
    OffloadedExpertStack,
    stack_arrays,
)

# One projection of one expert: plain arrays by name, or a quantized tensor.
GGUFExpertPart = dict[str, mx.array] | GGUFQuantTensor


@dataclasses.dataclass(frozen=True)
class GGUFMoEInfo:
    """Where one projection's expert stack sits in a ``.gguf`` file."""

    path: Path
    offset: int
    nbytes: int
    # Logical (num_experts, out_features, in_features).
    shape: tuple[int, int, int]
    qtype: GGMLQuantizationType


class GGUFExpertStack(OffloadedExpertStack):
    """A projection's experts in a ``.gguf`` file.

    An expert is one contiguous byte range of the stack. ``plain_cast_dtype`` is
    the dtype plain experts are cast to; None keeps their file dtype.
    """

    def __init__(
        self, location: GGUFMoEInfo, plain_cast_dtype: mx.Dtype | None
    ) -> None:
        self.num_experts = location.shape[0]
        self._location = location
        self._plain_cast_dtype = plain_cast_dtype
        self._read_bytes = location.nbytes // self.num_experts
        # Decoding expert 0 checks the stack's blocks. Affine qtypes are
        # repacked when decoded, so a decoded expert exceeds its file bytes.
        with location.path.open("rb") as file:
            file.seek(location.offset)
            _, self.expert_bytes = self.decode(0, [file.read(self._read_bytes)])

    def byte_ranges_in_file(self, expert: int) -> list[ByteRange]:
        offset = self._location.offset + expert * self._read_bytes
        return [ByteRange(self._location.path, offset, self._read_bytes)]

    def decode(self, expert: int, raws: list[bytes]) -> tuple[GGUFExpertPart, int]:
        data = np.frombuffer(raws[0], dtype=np.uint8)
        shape = self._location.shape[1:]
        qtype = self._location.qtype
        part: GGUFExpertPart
        if qtype not in PLAIN_NUMPY_DTYPES:
            # Lazy: a miss's repack runs in the forward that uses it, not as
            # its own GPU round trip.
            part = decode_quant_tensor(data, shape, qtype, evaluate=False)
        else:
            weight = decode_plain_tensor(data, shape, qtype)
            if self._plain_cast_dtype is not None:
                weight = weight.astype(self._plain_cast_dtype)
            part = {"weight": weight}
        return part, _nbytes(part)

    def assemble(self, replaced: nn.Module, parts: list[GGUFExpertPart]) -> nn.Module:
        # A projection's experts share one qtype, so all parts are one kind.
        if isinstance(parts[0], dict):
            return stack_arrays(replaced, cast(list[dict[str, mx.array]], parts))
        quant = cast(list[GGUFQuantTensor], parts)
        return GGUFSwitchLinear(_concatenate(quant), len(quant))


def _arrays(tensor: GGUFQuantTensor) -> dict[str, mx.array]:
    return {
        field.name: value
        for field in dataclasses.fields(tensor)
        if isinstance(value := getattr(tensor, field.name), mx.array)
    }


def _nbytes(part: GGUFExpertPart) -> int:
    arrays = part if isinstance(part, dict) else _arrays(part)
    return sum(array.nbytes for array in arrays.values())


def _concatenate(parts: list[GGUFQuantTensor]) -> GGUFQuantTensor:
    """One tensor whose rows are ``parts``' rows in order, as experts are stacked.

    The non-array fields (the qtype) are the same for every part.
    """
    first = parts[0]
    return dataclasses.replace(
        first,
        **{
            name: mx.concatenate([_arrays(part)[name] for part in parts])
            for name in _arrays(first)
        },
    )
