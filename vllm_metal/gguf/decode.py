# SPDX-License-Identifier: Apache-2.0
"""Build MLX tensors from the bytes of a GGUF tensor."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

from vllm_metal.gguf.mlx_native import AFFINE_GGUF_TYPES, GGUFMLXQuantizedTensor
from vllm_metal.gguf.raw_block import GGUFRawBlockTensor

GGUFQuantTensor = GGUFMLXQuantizedTensor | GGUFRawBlockTensor

# Plain qtype -> numpy dtype that reads its bytes. numpy has no bfloat16, so
# BF16 lanes are reinterpreted in MLX.
PLAIN_NUMPY_DTYPES = {
    GGMLQuantizationType.F32: np.float32,
    GGMLQuantizationType.F16: np.float16,
    GGMLQuantizationType.BF16: np.uint16,
}


def decode_quant_tensor(
    data: np.ndarray,
    shape: tuple[int, int],
    qtype: GGMLQuantizationType,
    *,
    evaluate: bool = True,
) -> GGUFQuantTensor:
    """A quantized ``(out, in)`` tensor from its raw block bytes."""
    if qtype in AFFINE_GGUF_TYPES:
        return GGUFMLXQuantizedTensor.from_raw_blocks(
            data, shape, qtype, evaluate=evaluate
        )
    return GGUFRawBlockTensor.from_raw_blocks(data, shape, qtype)


def decode_plain_tensor(
    data: np.ndarray, shape: tuple[int, ...], qtype: GGMLQuantizationType
) -> mx.array:
    """A plain F32/F16/BF16 tensor in its file dtype."""
    array = mx.array(data.view(PLAIN_NUMPY_DTYPES[qtype]).reshape(shape))
    if qtype == GGMLQuantizationType.BF16:
        return array.view(mx.bfloat16)
    return array


def decode_dequantized_tensor(
    data: np.ndarray, shape: tuple[int, ...], qtype: GGMLQuantizationType
) -> mx.array:
    """A quantized tensor dequantized to float32, as gguf-py defines its blocks."""
    return mx.array(dequantize(data, qtype).reshape(shape))
