# SPDX-License-Identifier: Apache-2.0
"""GGUF MXFP4 tensors repacked into MLX's native ``mxfp4`` layout.

A GGUF MXFP4 block is 17 bytes for 32 weights: one E8M0 scale byte ``e`` and
sixteen bytes whose low nibbles hold elements 0..15 and high nibbles elements
16..31. Each nibble indexes llama.cpp's doubled E2M1 table
``{0, 1, 2, 3, 4, 6, 8, 12}`` (sign in bit 3) against a halved scale
``2**(e - 128)``, which is the same value as the OCP E2M1 code against
``2**(e - 127)``. MLX's ``mxfp4`` stores the same codes, eight per ``uint32``
in element order, with the same E8M0 byte per 32 weights, so the repack only
moves nibbles and is lossless.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

_BLOCK_BYTES = 17
_GROUP_SIZE = 32
_MODE = "mxfp4"


_REPACK_ROWS = 4096


def repack_mxfp4_blocks(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``(rows, n_blocks * 17)`` GGUF bytes into MLX ``(weight, scales)``.

    Works through ``_REPACK_ROWS`` rows at a time so the uint32 intermediates of
    a 2.4 GB expert stack stay small.
    """
    rows, row_bytes = blocks.shape
    n_blocks = row_bytes // _BLOCK_BYTES
    weight = np.empty((rows, n_blocks * 4), np.uint32)
    scales = np.empty((rows, n_blocks), np.uint8)
    shifts = 4 * np.arange(8, dtype=np.uint32)
    for start in range(0, rows, _REPACK_ROWS):
        stop = min(start + _REPACK_ROWS, rows)
        grouped = np.asarray(blocks[start:stop]).reshape(stop - start, n_blocks, -1)
        scales[start:stop] = grouped[..., 0]
        qs = grouped[..., 1:]
        codes = np.concatenate([qs & 0x0F, qs >> 4], axis=-1)  # element order
        codes = codes.reshape(stop - start, -1, 8).astype(np.uint32) << shifts
        weight[start:stop] = np.bitwise_or.reduce(codes, axis=-1)
    return weight, scales


@dataclass(frozen=True, eq=False)
class GGUFMXFP4Tensor:
    """An MXFP4 weight ``(out, in)``, or a stack of experts flattened to rows."""

    qweight: mx.array
    scales: mx.array

    @classmethod
    def from_raw_blocks(
        cls, block_data: np.ndarray, logical_shape: tuple[int, int]
    ) -> GGUFMXFP4Tensor:
        out_features, in_features = logical_shape
        if in_features % _GROUP_SIZE:
            raise ValueError(
                f"MXFP4 rows need a multiple of {_GROUP_SIZE} columns, "
                f"got {in_features}"
            )
        expected = in_features // _GROUP_SIZE * _BLOCK_BYTES
        blocks = np.asarray(block_data, dtype=np.uint8).reshape(out_features, -1)
        if blocks.shape[1] != expected:
            raise ValueError(
                f"MXFP4 row of {in_features} weights needs {expected} bytes, "
                f"got {blocks.shape[1]}"
            )
        weight, scales = repack_mxfp4_blocks(blocks)
        return cls(qweight=mx.array(weight), scales=mx.array(scales))

    @property
    def out_features(self) -> int:
        return self.qweight.shape[0]

    @property
    def in_features(self) -> int:
        return self.scales.shape[1] * _GROUP_SIZE

    def matmul(self, x: mx.array) -> mx.array:
        out = mx.quantized_matmul(
            x,
            self.qweight,
            scales=self.scales,
            transpose=True,
            group_size=_GROUP_SIZE,
            bits=4,
            mode=_MODE,
        )
        return out.astype(x.dtype)

    def gather_matmul(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        num_experts: int,
        sorted_indices: bool = False,
    ) -> mx.array:
        def by_expert(array: mx.array) -> mx.array:
            return array.reshape(num_experts, -1, array.shape[-1])

        out = mx.gather_qmm(
            x,
            by_expert(self.qweight),
            scales=by_expert(self.scales),
            rhs_indices=indices,
            transpose=True,
            group_size=_GROUP_SIZE,
            bits=4,
            mode=_MODE,
            sorted_indices=sorted_indices,
        )
        return out.astype(x.dtype)

    def embedding(self, ids: mx.array, output_dtype: mx.Dtype) -> mx.array:
        rows = mx.dequantize(
            self.qweight[ids],
            self.scales[ids],
            group_size=_GROUP_SIZE,
            bits=4,
            mode=_MODE,
        )
        return rows.astype(output_dtype)

    def eval_arrays(self) -> None:
        mx.eval(self.qweight, self.scales)
