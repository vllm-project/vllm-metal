# SPDX-License-Identifier: Apache-2.0
"""GGUF dequantization and matmul on the PyTorch MPS backend."""

import gguf
import numpy as np
import pytest
import torch
from gguf.quants import dequantize, quantize

from tests.gguf_kquant_fixtures import build_kquant_blocks
from vllm_metal.pytorch_backend.gguf_ops import (
    MPS_DEQUANT_TYPES,
    ggml_dequantize,
    ggml_mul_mat_a8,
    ggml_mul_mat_vec_a8,
)

QT = gguf.GGMLQuantizationType

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)

QTYPES = sorted(MPS_DEQUANT_TYPES)


def _blocks(qtype, rows, cols, seed=0):
    if qtype == QT.Q8_0:
        rng = np.random.default_rng(seed)
        return quantize(rng.standard_normal((rows, cols), np.float32), qtype)
    return build_kquant_blocks(rows, cols, qtype, seed)


def _round(ref, dtype):
    return torch.from_numpy(ref).to(dtype).float().numpy()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("qtype", QTYPES, ids=lambda q: q.name)
def test_dequantize_matches_gguf_reference(qtype, dtype):
    rows, cols = 7, 768
    raw = _blocks(qtype, rows, cols)
    ref = dequantize(raw, qtype).reshape(rows, cols)

    out = ggml_dequantize(torch.from_numpy(raw).to("mps"), qtype, rows, cols, dtype)

    assert out.dtype == dtype and out.shape == (rows, cols)
    # The kernel decodes in fp32 and rounds once, so even fp16/bf16 are exact.
    np.testing.assert_array_equal(out.float().cpu().numpy(), _round(ref, dtype))


@pytest.mark.parametrize("qtype", QTYPES, ids=lambda q: q.name)
def test_dequantize_strided_rows(qtype):
    """Padded rows and row slices, as the GGUF plugin's merged shards produce."""
    rows, cols = 6, 512
    raw = _blocks(qtype, rows, cols, seed=1)
    padded = np.zeros((rows, raw.shape[1] + 10), np.uint8)
    padded[:, : raw.shape[1]] = raw
    weight = torch.from_numpy(padded).to("mps")[1:5]
    ref = dequantize(raw[1:5], qtype).reshape(4, cols)

    out = ggml_dequantize(weight, qtype, 4, cols, torch.float32)

    np.testing.assert_array_equal(out.cpu().numpy(), ref)


@pytest.mark.parametrize("op", [ggml_mul_mat_a8, ggml_mul_mat_vec_a8])
def test_mul_mat_uses_dequantized_weight(op):
    rows, cols, qtype = 40, 512, QT.Q4_K
    raw = _blocks(qtype, rows, cols, seed=2)
    weight = torch.from_numpy(dequantize(raw, qtype).reshape(rows, cols))
    x = torch.randn(3, cols, dtype=torch.bfloat16)

    y = op(torch.from_numpy(raw).to("mps"), x.to("mps"), qtype, rows)

    assert y.dtype == torch.bfloat16 and y.shape == (3, rows)
    ref = x.float() @ weight.bfloat16().float().T
    torch.testing.assert_close(y.float().cpu(), ref, rtol=2e-2, atol=2e-2)


def test_dequantize_empty_rows():
    raw = torch.from_numpy(_blocks(QT.Q6_K, 2, 256)).to("mps")
    assert ggml_dequantize(raw, QT.Q6_K, 0, 256, torch.float16).shape == (0, 256)


def test_dequantize_rejects_unsupported_inputs():
    raw = torch.from_numpy(_blocks(QT.Q4_K, 2, 256)).to("mps")
    with pytest.raises(NotImplementedError, match="Q4_0"):
        ggml_dequantize(raw, QT.Q4_0, 2, 256)
    with pytest.raises(ValueError, match="need 288 bytes"):
        ggml_dequantize(raw, QT.Q4_K, 2, 512)
    with pytest.raises(ValueError, match="2-D uint8 tensor on MPS"):
        ggml_dequantize(raw.cpu(), QT.Q4_K, 2, 256)
    with pytest.raises(ValueError, match="outputs float32/float16/bfloat16"):
        ggml_dequantize(raw, QT.Q4_K, 2, 256, torch.int8)


@pytest.mark.parametrize("view", ["odd_stride", "odd_offset"])
def test_dequantize_rejects_misaligned_rows(view):
    """Blocks hold fp16 scales the kernel reads in place, so rows stay even."""
    raw = _blocks(QT.Q4_K, 2, 256)
    if view == "odd_stride":
        padded = np.zeros((2, raw.shape[1] + 1), np.uint8)
        padded[:, : raw.shape[1]] = raw
        weight = torch.from_numpy(padded).to("mps")
    else:
        padded = np.zeros((2, raw.shape[1] + 2), np.uint8)
        padded[:, 1 : 1 + raw.shape[1]] = raw
        weight = torch.from_numpy(padded).to("mps")[:, 1:]

    with pytest.raises(ValueError, match="even byte offsets"):
        ggml_dequantize(weight, QT.Q4_K, 2, 256)
