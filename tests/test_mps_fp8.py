# SPDX-License-Identifier: Apache-2.0
"""PyTorch-MPS W8A8 E4M3 FP8 linear kernel tests."""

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
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerTensorOnlineLinearMethod,
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
)

from vllm_metal.pytorch_backend import fp8
from vllm_metal.pytorch_backend.fp8 import MPSFp8LinearKernel

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)


@pytest.fixture(scope="module")
def mps_tp1():
    """Initialize a single-rank process group for vLLM linear layers."""
    created = not torch.distributed.is_initialized()
    if created:
        with _mps_vllm_context(torch.bfloat16):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29591",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
    fp8.install()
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


def _quantize_fp8_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (w.abs().float().amax() / 448.0).clamp_min(1e-12)
    qw = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return qw, scale


def _assert_fp8_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.device.type == "mps"
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.05, f"relative error too high: {error:.3f}"


@pytest.mark.parametrize(
    ("method_cls", "dtype", "shape"),
    [
        (Fp8PerTensorOnlineLinearMethod, torch.bfloat16, (128, 128)),
        (Fp8PtpcOnlineLinearMethod, torch.float16, (256, 256)),
    ],
    ids=["per-tensor-bf16", "per-channel-fp16"],
)
def test_online_fp8_matches_reference(mps_tp1, mps_backend, method_cls, dtype, shape):
    out_dim, in_dim = shape
    torch.manual_seed(0)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=dtype) * 0.05
    b = torch.randn(out_dim, device="mps", dtype=dtype) * 0.05
    # 3D input exercises Diffusion DiT [batch, seq, hidden] activation shape.
    x = torch.randn(2, 7, in_dim, device="mps", dtype=dtype) * 4.0

    with _mps_vllm_context(dtype):
        method = method_cls()
        layer = torch.nn.Module()
        layer.tp_size = 1
        layer.input_size = in_dim
        layer.output_size = out_dim
        method.create_weights(layer, in_dim, [out_dim], in_dim, out_dim, dtype)
        assert isinstance(method.fp8_linear, MPSFp8LinearKernel)
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        method.process_weights_after_loading(layer)
        actual = method.apply(layer, x, b)

    expected = torch.nn.functional.linear(x.float(), w.float(), b.float())
    assert actual.dtype == dtype
    _assert_fp8_close(actual, expected)


@pytest.mark.parametrize("activation_scheme", ["dynamic", "static"])
def test_offline_per_tensor_fused_qkv_requantizes_on_mps(
    mps_tp1, mps_backend, activation_scheme
):
    """Fused QKV shards with distinct scales trigger _C::static_scaled_fp8_quant."""
    head_size, num_heads, num_kv_heads = 32, 4, 2
    hidden = num_heads * head_size
    widths = [hidden, num_kv_heads * head_size, num_kv_heads * head_size]
    torch.manual_seed(2)
    shards = [
        torch.randn(w, hidden, device="mps", dtype=torch.float32) * scale
        for w, scale in zip(widths, (0.02, 0.05, 0.08), strict=True)
    ]
    x = torch.randn(5, hidden, device="mps", dtype=torch.bfloat16)

    with _mps_vllm_context(torch.bfloat16):
        layer = QKVParallelLinear(
            hidden_size=hidden,
            head_size=head_size,
            total_num_heads=num_heads,
            total_num_kv_heads=num_kv_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme=activation_scheme,
            ),
        ).to("mps")
        for shard_id, shard in zip(("q", "k", "v"), shards, strict=True):
            qw, s = _quantize_fp8_tensor(shard)
            layer.weight.weight_loader(layer.weight, qw, shard_id)
            layer.weight_scale.weight_loader(layer.weight_scale, s.reshape(1), shard_id)
            if activation_scheme == "static":
                act_s = (x.abs().float().amax() / 448.0).clamp_min(1e-12).reshape(1)
                layer.input_scale.weight_loader(layer.input_scale, act_s, shard_id)
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), torch.cat(shards, dim=0))
    _assert_fp8_close(actual, expected)


def test_offline_modelopt_per_channel_matches_reference(mps_tp1, mps_backend):
    out_dim, in_dim = 128, 128
    torch.manual_seed(4)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=torch.float32) * 0.05
    scale = (w.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    qw = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    x = torch.randn(6, in_dim, device="mps", dtype=torch.bfloat16)

    qcfg = ModelOptFp8Config(
        quant_method="FP8_PER_CHANNEL_PER_TOKEN",
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method=None,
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
        layer.weight.data.copy_(qw)
        layer.weight_scale.data.copy_(scale.reshape_as(layer.weight_scale))
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), w)
    _assert_fp8_close(actual, expected)


@pytest.mark.parametrize(
    ("weight_key", "act_key", "shape"),
    [
        (kFp8Static128BlockSym, kFp8DynamicTokenSym, (256, 256)),
        (kFp8StaticTensorSym, kFp8DynamicTokenSym, (128, 128)),
        (kFp8StaticTensorSym, kFp8DynamicTensorSym, (128, 12)),
    ],
    ids=["block128", "mixed-token-tensor", "unaligned-k"],
)
def test_can_implement_rejects_unsupported_scaled_mm_configs(
    weight_key, act_key, shape
):
    cfg = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_key,
        activation_quant_key=act_key,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=shape,
    )
    assert not MPSFp8LinearKernel.can_implement(cfg)[0]
