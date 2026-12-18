# SPDX-License-Identifier: Apache-2.0
"""GGUF block-quantized weights on the PyTorch MPS backend.

Mirrors the op contract of ``vllm-gguf-plugin`` (``ggml_dequantize``,
``ggml_mul_mat_vec_a8``, ``ggml_mul_mat_a8``) so its GGUF linear method can
run on MPS, where neither its CUDA kernels nor its Triton fallback exist.

A weight is GGUF's raw block bytes as a ``uint8`` ``[rows, row_bytes]``
tensor; each row holds ``cols / block_size`` consecutive blocks and may be
padded past them. Matmuls dequantize the weight to the activation dtype for
one GEMM and drop the dense copy, so only the packed bytes stay resident.
"""

from __future__ import annotations

from functools import cache

import torch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

# Types decoded by kernels_v2/gguf_dequant.metal.
MPS_DEQUANT_TYPES: frozenset[GGMLQuantizationType] = frozenset(
    (
        GGMLQuantizationType.Q8_0,
        GGMLQuantizationType.Q2_K,
        GGMLQuantizationType.Q3_K,
        GGMLQuantizationType.Q4_K,
        GGMLQuantizationType.Q5_K,
        GGMLQuantizationType.Q6_K,
    )
)

_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}
# Elements each kernel thread decodes; every supported block size is a multiple.
_ELEMENTS_PER_THREAD = 8


@cache
def _library():
    from vllm_metal.metal import _read_v2_metal_source

    return torch.mps.compile_shader(_read_v2_metal_source("gguf_dequant.metal"))


def ggml_dequantize(
    weight: torch.Tensor,
    quant_type: int,
    m: int,
    n: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode the first ``n`` columns of ``m`` rows of raw GGUF blocks.

    Returns a new dense ``[m, n]`` tensor of ``dtype`` (default float16) on
    ``weight``'s device.
    """
    qtype = GGMLQuantizationType(quant_type)
    if qtype not in MPS_DEQUANT_TYPES:
        raise NotImplementedError(
            f"GGUF {qtype.name} dequantization is not supported on MPS"
        )
    dtype = dtype or torch.float16
    if dtype not in _DTYPE_NAMES:
        raise ValueError(
            f"GGUF dequantization outputs float32/float16/bfloat16, not {dtype}"
        )
    block_size, type_size = GGML_QUANT_SIZES[qtype]
    if weight.device.type != "mps" or weight.dtype != torch.uint8 or weight.dim() != 2:
        raise ValueError("GGUF weights must be a 2-D uint8 tensor on MPS")
    if weight.stride(1) != 1:
        raise ValueError("GGUF weight rows must be contiguous bytes")
    # The kernel reads each block's fp16 scales in place, so blocks must stay
    # 2-byte aligned: every supported block size is even, rows must be too.
    if weight.storage_offset() % 2 or weight.stride(0) % 2:
        raise ValueError(
            "GGUF weight rows must start at even byte offsets, got storage offset "
            f"{weight.storage_offset()} and row stride {weight.stride(0)}"
        )
    if m < 0 or m > weight.shape[0] or n < 0 or n % block_size:
        raise ValueError(
            f"Invalid GGUF {qtype.name} shape ({m}, {n}) for weight {tuple(weight.shape)}"
        )
    if n // block_size * type_size > weight.shape[1]:
        raise ValueError(
            f"GGUF {qtype.name} rows of {n} elements need {n // block_size * type_size} "
            f"bytes, but the weight has {weight.shape[1]}"
        )
    out = torch.empty((m, n), dtype=dtype, device=weight.device)
    if out.numel() == 0:
        return out
    kernel = getattr(
        _library(), f"gguf_dequant_{qtype.name.lower()}_{_DTYPE_NAMES[dtype]}"
    )
    kernel(
        out, weight, m, n, weight.stride(0), threads=out.numel() // _ELEMENTS_PER_THREAD
    )
    return out


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    """``x @ dequantize(weight)[:row].T`` in ``x``'s dtype.

    Unlike the CUDA op, activations stay in floating point; the ``a8`` name
    is kept for the plugin's dispatch.
    """
    block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(quant_type)]
    cols = weight.shape[1] // type_size * block_size
    dense = ggml_dequantize(weight, quant_type, row, cols, x.dtype)
    return x @ dense[:, : x.shape[-1]].T


# Small batches take the same path until a fused matrix-vector kernel exists.
ggml_mul_mat_vec_a8 = ggml_mul_mat_a8
