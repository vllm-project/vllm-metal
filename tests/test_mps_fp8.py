# SPDX-License-Identifier: Apache-2.0
"""PyTorch-MPS weight-only FP8 linear kernel and configuration tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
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
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
    Fp8PerTensorOnlineLinearMethod,
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
    kFp8DynamicTensorSym,
)

from vllm_metal.pytorch_backend import fp8
from vllm_metal.pytorch_backend.fp8 import MPSFp8LinearKernel
from vllm_metal.pytorch_backend.worker import configure_mps

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)


@pytest.fixture(scope="module")
def mps_tp1():
    """Initialize a single-rank process group for vLLM linear layers."""
    if not torch.distributed.is_initialized():
        with set_current_vllm_config(_vllm_config(torch.bfloat16)):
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
    destroy_model_parallel()
    destroy_distributed_environment()


@pytest.fixture
def mps_backend(monkeypatch):
    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")


def _vllm_config(dtype: torch.dtype) -> VllmConfig:
    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(dtype=dtype, is_moe=False)
    return cfg


def _quantize_fp8_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (w.abs().float().amax() / 448.0).clamp_min(1e-12)
    qw = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return qw, scale


def _assert_fp8_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.device.type == "mps"
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), expected.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity too low: {cos:.6f}"


@pytest.mark.parametrize(
    ("method_cls", "dtype", "shape", "with_bias"),
    [
        (Fp8PerTensorOnlineLinearMethod, torch.bfloat16, (128, 128), True),
        (Fp8PerTensorOnlineLinearMethod, torch.float16, (192, 128), False),
        (Fp8PtpcOnlineLinearMethod, torch.bfloat16, (256, 256), False),
        (Fp8PerBlockOnlineLinearMethod, torch.float16, (256, 256), False),
    ],
    ids=["per-tensor-bf16", "per-tensor-fp16", "per-channel-bf16", "per-block-fp16"],
)
def test_online_fp8_matches_reference(
    mps_tp1, mps_backend, method_cls, dtype, shape, with_bias
):
    out_dim, in_dim = shape
    torch.manual_seed(0)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=dtype) * 0.05
    b = torch.randn(out_dim, device="mps", dtype=dtype) * 0.05 if with_bias else None
    # 3D input exercises Diffusion DiT [batch, seq, hidden] activation shape.
    x = torch.randn(2, 7, in_dim, device="mps", dtype=dtype) * 4.0

    with set_current_vllm_config(_vllm_config(dtype)):
        method = method_cls()
        layer = torch.nn.Module()
        layer.tp_size = 1
        layer.input_size = in_dim
        layer.output_size = out_dim
        method.create_weights(layer, in_dim, [out_dim], in_dim, out_dim, dtype)
        assert isinstance(method.fp8_linear, MPSFp8LinearKernel)
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        method.process_weights_after_loading(layer)
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.shape == (out_dim, in_dim)
        actual = method.apply(layer, x, b)

    expected = torch.nn.functional.linear(
        x.float(), w.float(), b.float() if b is not None else None
    )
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

    with set_current_vllm_config(_vllm_config(torch.bfloat16)):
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
                act_s = torch.tensor([0.25], device="mps", dtype=torch.float32)
                layer.input_scale.weight_loader(layer.input_scale, act_s, shard_id)
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), torch.cat(shards, dim=0))
    _assert_fp8_close(actual, expected)


@pytest.mark.parametrize(
    ("dtype", "out_dim", "in_dim"),
    [(torch.bfloat16, 384, 128), (torch.float16, 320, 192)],
    ids=["rect-bf16", "ragged-fp16"],
)
def test_offline_block128_fp8_matches_reference(
    mps_tp1, mps_backend, dtype, out_dim, in_dim
):
    torch.manual_seed(3)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=torch.float32) * 0.05
    nb, kb = (out_dim + 127) // 128, (in_dim + 127) // 128
    padded = torch.zeros((nb * 128, kb * 128), dtype=torch.float32, device="mps")
    padded[:out_dim, :in_dim] = w
    blocks = padded.view(nb, 128, kb, 128)
    scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    qw = (
        (blocks / scale.view(nb, 1, kb, 1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(nb * 128, kb * 128)[:out_dim, :in_dim]
        .contiguous()
    )
    x = torch.randn(4, in_dim, device="mps", dtype=dtype)

    with set_current_vllm_config(_vllm_config(dtype)):
        layer = ReplicatedLinear(
            input_size=in_dim,
            output_size=out_dim,
            bias=True,
            params_dtype=dtype,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            ),
        ).to("mps")
        layer.weight.data.copy_(qw)
        layer.weight_scale_inv.data.copy_(scale)
        layer.bias.data.normal_(0, 0.05)
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), w, layer.bias.float())
    _assert_fp8_close(actual, expected)


@pytest.mark.parametrize(
    ("scheme", "dtype"),
    [("modelopt", torch.bfloat16), ("compressed-tensors", torch.float16)],
)
def test_offline_per_channel_fp8_configs_match_reference(
    mps_tp1, mps_backend, scheme, dtype
):
    out_dim, in_dim = 128, 128
    torch.manual_seed(4)
    w = torch.randn(out_dim, in_dim, device="mps", dtype=torch.float32) * 0.05
    scale = (w.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    qw = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    x = torch.randn(6, in_dim, device="mps", dtype=dtype)

    if scheme == "modelopt":
        qcfg = ModelOptFp8Config(
            quant_method="FP8_PER_CHANNEL_PER_TOKEN",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=None,
            exclude_modules=[],
        )
    else:
        qcfg = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "quantization_status": "compressed",
                "kv_cache_scheme": None,
                "ignore": [],
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "type": "float",
                            "num_bits": 8,
                            "strategy": "channel",
                            "symmetric": True,
                            "dynamic": False,
                        },
                        "input_activations": {
                            "type": "float",
                            "num_bits": 8,
                            "strategy": "token",
                            "symmetric": True,
                            "dynamic": True,
                        },
                    }
                },
            }
        )

    with set_current_vllm_config(_vllm_config(dtype)):
        layer = ReplicatedLinear(
            input_size=in_dim,
            output_size=out_dim,
            bias=False,
            params_dtype=dtype,
            quant_config=qcfg,
        ).to("mps")
        layer.weight.data.copy_(qw)
        layer.weight_scale.data.copy_(scale.reshape_as(layer.weight_scale))
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), w)
    _assert_fp8_close(actual, expected)


def test_fp16_avoids_overflow_and_subnormal_scale_loss(mps_tp1, mps_backend):
    """FP16 matmul must dequantize weights before GEMM with FP32 scales."""
    out_dim, in_dim = 256, 256
    torch.manual_seed(5)
    # Large activations * unscaled FP8 (448) would overflow FP16 (max 65504),
    # while small weight scale (~2e-6) is subnormal in FP16.
    w = torch.randn(out_dim, in_dim, device="mps", dtype=torch.float32) * 2e-4
    qw, scale = _quantize_fp8_tensor(w)
    x = torch.randn(4, in_dim, device="mps", dtype=torch.float16) * 20.0

    with set_current_vllm_config(_vllm_config(torch.float16)):
        layer = ReplicatedLinear(
            input_size=in_dim,
            output_size=out_dim,
            bias=False,
            params_dtype=torch.float16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True, activation_scheme="dynamic"
            ),
        ).to("mps")
        layer.weight.data.copy_(qw)
        layer.weight_scale.data.copy_(scale.reshape_as(layer.weight_scale))
        layer.quant_method.process_weights_after_loading(layer)
        actual, _ = layer(x)

    expected = torch.nn.functional.linear(x.float(), qw.float() * scale)
    _assert_fp8_close(actual, expected)


def test_static_scaled_fp8_quant_handles_zero_scale_and_rejects_grouped(mps_tp1):
    zeros = torch.zeros((4, 8), device="mps", dtype=torch.bfloat16)
    out = torch.empty((4, 8), device="mps", dtype=torch.float8_e4m3fn)
    torch.ops._C.static_scaled_fp8_quant(
        out, zeros, torch.zeros(1, device="mps", dtype=torch.float32), None
    )
    assert torch.equal(out.float().cpu(), torch.zeros((4, 8)))

    with pytest.raises(NotImplementedError, match="per-tensor"):
        torch.ops._C.static_scaled_fp8_quant(
            out, zeros, torch.ones(4, device="mps", dtype=torch.float32), [-1, 1]
        )


def test_kernel_isolation_and_strict_scheme_contract(mps_tp1, monkeypatch):
    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mlx")
    assert not MPSFp8LinearKernel.is_supported()[0]

    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
    assert MPSFp8LinearKernel.is_supported() == (True, None)

    e5m2_key = QuantKey(
        dtype=torch.float8_e5m2,
        scale=ScaleDesc(torch.float32, static=True, group_shape=GroupShape.PER_TENSOR),
        symmetric=True,
    )
    bad_cfg = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=e5m2_key,
        activation_quant_key=kFp8DynamicTensorSym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(64, 64),
    )
    assert not MPSFp8LinearKernel.can_implement(bad_cfg)[0]

    monkeypatch.setattr("vllm.envs.VLLM_STRICT_QUANT_SCHEME", True)
    with (
        set_current_vllm_config(_vllm_config(torch.bfloat16)),
        pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"),
    ):
        ReplicatedLinear(
            input_size=64,
            output_size=64,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True, activation_scheme="dynamic"
            ),
        )


@pytest.mark.parametrize(
    ("quantization", "is_moe", "hf_qcfg", "allowed"),
    [
        ("fp8", False, None, True),
        ("fp8_per_tensor", False, None, True),
        ("fp8_per_channel", False, None, True),
        ("fp8_per_block", False, None, True),
        ("modelopt", False, None, True),
        (
            "compressed-tensors",
            False,
            {
                "format": "float-quantized",
                "kv_cache_scheme": None,
                "config_groups": {
                    "g0": {
                        "weights": {
                            "type": "float",
                            "num_bits": 8,
                            "strategy": "channel",
                        }
                    }
                },
            },
            True,
        ),
        ("fp8", True, None, False),
        ("fbgemm_fp8", False, None, False),
        ("awq", False, None, False),
        (
            "compressed-tensors",
            False,
            {
                "format": "float-quantized",
                "kv_cache_scheme": {"type": "float", "num_bits": 8},
                "config_groups": {
                    "g0": {
                        "weights": {
                            "type": "float",
                            "num_bits": 8,
                            "strategy": "channel",
                        }
                    }
                },
            },
            False,
        ),
        (
            "compressed-tensors",
            False,
            {
                "format": "pack-quantized",
                "config_groups": {
                    "g0": {
                        "weights": {
                            "type": "int",
                            "num_bits": 4,
                            "strategy": "group",
                        }
                    }
                },
            },
            False,
        ),
    ],
)
def test_configure_mps_quantization_policy(quantization, is_moe, hf_qcfg, allowed):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            get_head_size=lambda: 128,
            hf_text_config=SimpleNamespace(layer_types=None),
            hf_config=SimpleNamespace(quantization_config=hf_qcfg),
            is_diffusion=False,
            is_mm_prefix_lm=False,
            has_inner_state=False,
            is_hybrid=False,
            is_moe=is_moe,
            use_mla=False,
            quantization=quantization,
            runner_type="generate",
            dtype=torch.bfloat16,
            enforce_eager=False,
        ),
        cache_config=SimpleNamespace(block_size=16, mamba_ssm_cache_dtype="auto"),
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
        lora_config=None,
        kv_transfer_config=None,
        additional_config={},
        speculative_config=None,
        scheduler_config=SimpleNamespace(async_scheduling=None),
        compilation_config=CompilationConfig(),
    )
    if allowed:
        configure_mps(cfg)
    else:
        with pytest.raises(NotImplementedError):
            configure_mps(cfg)


def test_omni_diffusion_hook_installs_mps_fp8():
    pytest.importorskip("vllm_omni")
    import vllm_omni.platforms  # noqa: F401
    from vllm.model_executor.kernels.linear import _POSSIBLE_FP8_KERNELS
    from vllm.platforms.interface import PlatformEnum

    from vllm_metal.pytorch_backend.omni_platform import MPSOmniPlatform

    MPSOmniPlatform.init_diffusion_worker_vllm_config(None)
    assert MPSFp8LinearKernel in _POSSIBLE_FP8_KERNELS[PlatformEnum.OOT]
