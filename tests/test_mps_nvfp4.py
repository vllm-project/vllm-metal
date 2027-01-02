# SPDX-License-Identifier: Apache-2.0
"""PyTorch-MPS W4A4 NVFP4 linear kernel tests."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    ref_nvfp4_quant,
    ref_nvfp4_quant_dequant,
)

from vllm_metal.pytorch_backend import nvfp4
from vllm_metal.pytorch_backend.nvfp4 import MPSNvFp4LinearKernel

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)


@pytest.fixture(scope="module")
def mps_tp1():
    created = not torch.distributed.is_initialized()
    if created:
        with _mps_vllm_context(torch.bfloat16):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29592",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
    nvfp4.install()
    yield
    if created:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.fixture
def mps_backend(monkeypatch):
    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")


@contextmanager
def _mps_vllm_context(dtype: torch.dtype):
    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(dtype=dtype, is_moe=False)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(cfg):
            yield
    finally:
        torch.set_default_dtype(prev)


def _pack_ref_nvfp4(
    t: torch.Tensor,
    inv_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and pack a tensor with upstream ref_nvfp4_quant."""
    q_f32, block_scale = ref_nvfp4_quant(t.float(), inv_global_scale, block_size=16)
    e2m1_mags = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=t.device, dtype=torch.float32
    )
    mag = torch.searchsorted(e2m1_mags, q_f32.abs()).to(torch.uint8)
    sign = (q_f32 < 0).to(torch.uint8) << 3
    codes = (mag | sign).reshape(t.shape[0], t.shape[1] // 2, 2)
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed, block_scale.to(torch.float8_e4m3fn)


def _quantize_nvfp4_tensor(
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global_scale = (t.abs().float().amax() / (6.0 * 448.0)).clamp_min(1e-12)
    packed, block_scale = _pack_ref_nvfp4(t, 1.0 / global_scale)
    return packed, block_scale, global_scale


def _nvfp4_exact_reference(x: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
    x_dq = ref_nvfp4_quant_dequant(
        x.reshape(-1, x.shape[-1]).float(), layer.input_global_scale_inv, block_size=16
    )
    w_dq = dequantize_to_dtype(
        layer.weight.data.view(torch.uint8),
        layer.weight_scale.data,
        layer.weight_global_scale,
        torch.float32,
        block_size=16,
        swizzle=False,
    )
    return (x_dq @ w_dq.t()).reshape(*x.shape[:-1], w_dq.shape[0])


def _assert_rel_l2(
    actual: torch.Tensor, expected: torch.Tensor, max_error: float
) -> None:
    assert actual.device.type == "mps"
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < max_error, f"relative L2 error too high: {error:.4f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_modelopt_nvfp4_matches_reference(mps_tp1, mps_backend, dtype):
    # Large K exercises float16 overflow if global scales were applied after cast.
    out_dim, in_dim = 128, 2048
    torch.manual_seed(0)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=dtype) * 0.05
    b = torch.randn(out_dim, device="mps", dtype=dtype) * 0.05
    # 3D input exercises multi-dim activation reshaping and the M > 4 MPP kernel.
    x = torch.randn(2, 7, in_dim, device="mps", dtype=dtype) * 2.0
    # Zero 16-element block exercises the scale_f32 == 0 guard against 0/0 NaNs.
    x[0, 0, :16] = 0

    qw, w_scale, w_gs = _quantize_nvfp4_tensor(w)
    x_gs = (x.abs().float().amax() / (6.0 * 448.0)).clamp_min(1e-12)

    qcfg = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )

    with _mps_vllm_context(dtype):
        layer = ReplicatedLinear(
            input_size=in_dim,
            output_size=out_dim,
            bias=True,
            params_dtype=dtype,
            quant_config=qcfg,
        ).to("mps")
        assert isinstance(layer.quant_method.kernel, MPSNvFp4LinearKernel)
        layer.weight.data.copy_(qw)
        layer.weight_scale.data.copy_(w_scale)
        layer.weight_scale_2.data.copy_(w_gs.reshape_as(layer.weight_scale_2))
        layer.input_scale.data.copy_(x_gs.reshape_as(layer.input_scale))
        layer.bias.data.copy_(b)
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

        exact = _nvfp4_exact_reference(x, layer) + b.float()

    expected = torch.nn.functional.linear(x.float(), w.float(), b.float())
    assert actual.dtype == dtype
    _assert_rel_l2(actual, exact, max_error=0.01)
    _assert_rel_l2(actual, expected, max_error=0.20)


def test_compressed_tensors_nvfp4_fused_qkv_matches_reference(mps_tp1, mps_backend):
    head_size, num_heads, num_kv_heads = 32, 4, 2
    hidden = num_heads * head_size
    widths = [hidden, num_kv_heads * head_size, num_kv_heads * head_size]
    torch.manual_seed(3)
    shards = [
        torch.randn(w, hidden, device="mps", dtype=torch.bfloat16) * 0.05
        for w in widths
    ]
    full_w = torch.cat(shards, dim=0)
    # Single-token input exercises the M <= 4 few-rows decode kernel.
    x = torch.randn(1, hidden, device="mps", dtype=torch.bfloat16) * 1.5

    # Share one global scale across fused Q/K/V partitions, matching exported checkpoints.
    w_gs = (full_w.abs().float().amax() / (6.0 * 448.0)).clamp_min(1e-12)
    x_gs = (x.abs().float().amax() / (6.0 * 448.0)).clamp_min(1e-12)

    qcfg = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "kv_cache_scheme": None,
            "ignore": [],
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "targets": ["Linear"],
                    "weights": {
                        "type": "float",
                        "num_bits": 4,
                        "group_size": 16,
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "type": "float",
                        "num_bits": 4,
                        "group_size": 16,
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "dynamic": "local",
                    },
                }
            },
        }
    )

    with _mps_vllm_context(torch.bfloat16):
        layer = QKVParallelLinear(
            hidden_size=hidden,
            head_size=head_size,
            total_num_heads=num_heads,
            total_num_kv_heads=num_kv_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=qcfg,
        ).to("mps")
        assert isinstance(layer.scheme.kernel, MPSNvFp4LinearKernel)
        for shard_id, shard in zip(("q", "k", "v"), shards, strict=True):
            qw, ws = _pack_ref_nvfp4(shard, 1.0 / w_gs)
            layer.weight_packed.weight_loader(layer.weight_packed, qw, shard_id)
            layer.weight_scale.weight_loader(layer.weight_scale, ws, shard_id)
            # Compressed-tensors stores global scales as divisors (1 / scale).
            layer.weight_global_scale.weight_loader(
                layer.weight_global_scale, (1.0 / w_gs).reshape(1), shard_id
            )
            layer.input_global_scale.weight_loader(
                layer.input_global_scale, (1.0 / x_gs).reshape(1), shard_id
            )
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

        exact = _nvfp4_exact_reference(x, layer)

    expected = torch.nn.functional.linear(x.float(), full_w.float())
    _assert_rel_l2(actual, exact, max_error=0.01)
    _assert_rel_l2(actual, expected, max_error=0.20)


def test_nvfp4_empty_batch_and_backend_gate(mps_tp1, mps_backend, monkeypatch):
    out_dim, in_dim = 64, 128
    qcfg = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    with _mps_vllm_context(torch.bfloat16):
        layer = ReplicatedLinear(
            input_size=in_dim,
            output_size=out_dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=qcfg,
        ).to("mps")
        layer.weight.data.zero_()
        layer.weight_scale.data.fill_(1.0)
        layer.weight_scale_2.data.fill_(1.0)
        layer.input_scale.data.fill_(1.0)
        layer.quant_method.process_weights_after_loading(layer)
        empty = torch.empty(0, in_dim, device="mps", dtype=torch.bfloat16)
        out, _ = layer(empty)
        assert out.shape == (0, out_dim)
        assert out.dtype == torch.bfloat16

    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mlx")
    assert not MPSNvFp4LinearKernel.is_supported()[0]


def test_nvfp4_midpoint_rounding_and_zero_block(mps_tp1, mps_backend):
    """Exact E2M1 rounding at FP16 half-ULP midpoints (e.g. 5.001953) and zero blocks."""
    dim = 32
    w = torch.eye(dim, device="mps", dtype=torch.bfloat16)
    qw, w_scale, w_gs = _quantize_nvfp4_tensor(w)

    # With input_global_scale_inv=197 and block amax=0.97265625, block scale is 32.0:
    # 0.8125 * 197 / 32 = 5.001953125 (half an FP16 ULP above 5.0, must round to 6.0).
    x = torch.zeros(1, dim, device="mps", dtype=torch.bfloat16)
    x[0, :8] = torch.tensor(
        [0.97265625, 0.8125, -0.8125, 0.40625, -0.40625, 0.203125, -0.203125, 0.0],
        device="mps",
        dtype=torch.bfloat16,
    )
    # Second 16-element block stays all zeros to exercise the zero-scale path directly.
    x_gs = torch.tensor(1.0 / 197.0, device="mps", dtype=torch.float32)

    qcfg = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    with _mps_vllm_context(torch.bfloat16):
        layer = ReplicatedLinear(
            input_size=dim,
            output_size=dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=qcfg,
        ).to("mps")
        layer.weight.data.copy_(qw)
        layer.weight_scale.data.copy_(w_scale)
        layer.weight_scale_2.data.copy_(w_gs.reshape_as(layer.weight_scale_2))
        layer.input_scale.data.copy_(x_gs.reshape_as(layer.input_scale))
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)
        exact = _nvfp4_exact_reference(x, layer)

    _assert_rel_l2(actual, exact, max_error=0.005)
    assert (actual[0, 16:] == 0).all()
