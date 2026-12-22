# SPDX-License-Identifier: Apache-2.0
"""PyTorch-MPS weight-only NVFP4 linear kernel and Metal shader tests."""

from __future__ import annotations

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
from vllm.model_executor.kernels.linear import _POSSIBLE_NVFP4_KERNELS
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.utils import nvfp4_emulation_utils as emu
from vllm.platforms.interface import PlatformEnum

from vllm_metal.pytorch_backend import bindings, nvfp4
from vllm_metal.pytorch_backend.nvfp4 import (
    MPSNvFp4LinearKernel,
    dequantize_nvfp4_weight,
)
from vllm_metal.pytorch_backend.worker import configure_mps

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)

_E2M1_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _vllm_config(dtype: torch.dtype) -> VllmConfig:
    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(dtype=dtype, is_moe=False)
    return cfg


def _ct_nvfp4_config() -> CompressedTensorsConfig:
    return CompressedTensorsConfig.from_config(
        {
            "format": "nvfp4-pack-quantized",
            "quant_method": "compressed-tensors",
            "global_compression_ratio": None,
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": {
                        "num_bits": 4,
                        "type": "float",
                        "symmetric": True,
                        "dynamic": "local",
                        "strategy": "tensor_group",
                        "group_size": 16,
                    },
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "symmetric": True,
                        "dynamic": False,
                        "strategy": "tensor_group",
                        "group_size": 16,
                    },
                }
            },
            "ignore": ["lm_head"],
        }
    )


def _modelopt_nvfp4_config() -> ModelOptNvFp4Config:
    return ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True, quant_method="NVFP4"
    )


def _quantize_nvfp4(
    w: torch.Tensor, *, global_scale_encode: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_f32 = w.float().cpu()
    if global_scale_encode is None:
        amax = w_f32.abs().max().clamp_min(1e-12)
        global_scale_encode = (448.0 * 6.0) / amax
    q_vals, block_scale_f32 = emu.ref_nvfp4_quant(
        w_f32, global_scale_encode.float(), block_size=16
    )
    pos = _E2M1_TABLE[:8]
    idx = (q_vals.abs().unsqueeze(-1) - pos).abs().argmin(dim=-1).to(torch.uint8)
    sign = (q_vals < 0).to(torch.uint8) << 3
    codes = idx | sign
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    block_scale = block_scale_f32.to(torch.float8_e4m3fn)
    return packed.contiguous(), block_scale.contiguous(), global_scale_encode


def _assert_relative_l2(
    actual: torch.Tensor, expected: torch.Tensor, max_error: float
) -> None:
    assert actual.device.type == "mps"
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < max_error, f"relative L2 error too high: {error:.5f}"


@pytest.fixture(scope="module")
def mps_tp1():
    """Initialize a single-rank process group for vLLM linear layers."""
    initialized_here = not torch.distributed.is_initialized()
    if initialized_here:
        with set_current_vllm_config(_vllm_config(torch.bfloat16)):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29592",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
    bindings.install()
    yield
    if initialized_here:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.fixture
def mps_backend(monkeypatch):
    monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_metal_dequant_exact_all_e2m1_and_e4m3fn_codes(dtype):
    """Verify every E2M1 code against every OCP E4M3FN byte (incl. subnormals/NaN)."""
    # 8 packed bytes cover all 16 E2M1 codes (lo/hi nibbles) in one 16-element group.
    codes_lo = torch.arange(0, 16, 2, dtype=torch.uint8)
    codes_hi = torch.arange(1, 16, 2, dtype=torch.uint8)
    one_group = (codes_lo | (codes_hi << 4)).unsqueeze(0)  # (1, 8)
    finite_bytes = torch.tensor(
        [b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8
    )
    packed = one_group.repeat(len(finite_bytes), 1).to("mps")
    scale = finite_bytes.view(torch.float8_e4m3fn).unsqueeze(1).to("mps")
    global_scale = torch.tensor(0.375, dtype=torch.float32, device="mps")

    actual = dequantize_nvfp4_weight(packed, scale, global_scale, dtype).cpu()
    expected = (
        _E2M1_TABLE.unsqueeze(0) * (scale.cpu().float() * global_scale.cpu().float())
    ).to(dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    nan_scale = (
        torch.tensor([0x7F, 0xFF], dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .unsqueeze(1)
        .to("mps")
    )
    nan_out = dequantize_nvfp4_weight(
        one_group.repeat(2, 1).to("mps"), nan_scale, global_scale, dtype
    )
    assert torch.isnan(nan_out).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", [(0, 16), (1, 16), (319, 48), (384, 128)])
def test_metal_dequant_ragged_and_empty_shapes(dtype, shape):
    """Verify bounds handling for single-group, ragged-N, and empty weights."""
    out_features, in_features = shape
    torch.manual_seed(7)
    packed = torch.randint(
        0, 256, (out_features, in_features // 2), dtype=torch.uint8, device="mps"
    )
    scale_u8 = torch.randint(
        0, 127, (out_features, in_features // 16), dtype=torch.uint8, device="mps"
    )
    scale = scale_u8.view(torch.float8_e4m3fn)
    global_scale = torch.tensor(0.125, dtype=torch.float32, device="mps")

    actual = dequantize_nvfp4_weight(packed, scale, global_scale, dtype).cpu()
    if out_features == 0:
        assert actual.shape == (0, in_features)
        assert actual.dtype == dtype
        return
    expected = emu.dequantize_to_dtype(
        packed.cpu(),
        scale.cpu(),
        global_scale.cpu(),
        dtype=dtype,
        block_size=16,
        swizzle=False,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("scheme", ["modelopt", "compressed-tensors"])
@pytest.mark.parametrize("layer_kind", ["replicated", "qkv", "merged"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.parametrize("x_shape", [(4, 64), (2, 5, 64)], ids=["2d", "3d"])
def test_nvfp4_linear_matches_reference(
    mps_tp1, mps_backend, scheme, layer_kind, dtype, with_bias, x_shape
):
    """Exercise ModelOpt and CT NVFP4 linear paths across shapes and dtypes."""
    torch.manual_seed(42)
    quant_cfg = _modelopt_nvfp4_config() if scheme == "modelopt" else _ct_nvfp4_config()
    with set_current_vllm_config(_vllm_config(dtype)):
        if layer_kind == "replicated":
            layer = ReplicatedLinear(
                64, 48, bias=with_bias, params_dtype=dtype, quant_config=quant_cfg
            )
            out_features = 48
        elif layer_kind == "qkv":
            layer = QKVParallelLinear(
                64, 16, 4, 2, bias=with_bias, params_dtype=dtype, quant_config=quant_cfg
            )
            out_features = 128
        else:
            layer = MergedColumnParallelLinear(
                64,
                [32, 48],
                bias=with_bias,
                params_dtype=dtype,
                quant_config=quant_cfg,
            )
            out_features = 80

        kernel = (
            layer.quant_method.kernel if scheme == "modelopt" else layer.scheme.kernel
        )
        assert isinstance(kernel, MPSNvFp4LinearKernel)
        layer = layer.to("mps")
        # Construct a weight whose exact NVFP4 representation gives clean parity
        # while verifying scale direction for both schemes.
        w_init = torch.randn(out_features, 64, dtype=dtype)
        packed, block_scale, gs_encode = _quantize_nvfp4(w_init)
        bias_cpu = torch.randn(out_features, dtype=dtype) * 0.1 if with_bias else None
        with torch.no_grad():
            if scheme == "modelopt":
                layer.weight.copy_(packed.to("mps"))
                layer.weight_scale_2.fill_(float((1.0 / gs_encode).item()))
                layer.input_scale.fill_(1.0)
            else:
                layer.weight_packed.copy_(packed.to("mps"))
                layer.weight_global_scale.fill_(float(gs_encode.item()))
                layer.input_global_scale.fill_(1.0)
            layer.weight_scale.copy_(block_scale.to("mps"))
            if bias_cpu is not None:
                layer.bias.copy_(bias_cpu.to("mps"))
        layer.quant_method.process_weights_after_loading(layer)
        x = torch.randn(*x_shape, device="mps", dtype=dtype)
        actual = layer(x)[0]

    w_deq = emu.dequantize_to_dtype(
        packed,
        block_scale,
        1.0 / gs_encode,
        dtype=dtype,
        block_size=16,
        swizzle=False,
    )
    expected = torch.nn.functional.linear(
        x.cpu().float(),
        w_deq.float(),
        bias_cpu.float() if bias_cpu is not None else None,
    ).to("mps")
    assert actual.dtype == dtype
    _assert_relative_l2(actual, expected, max_error=0.05)


@pytest.mark.parametrize("scheme", ["modelopt", "compressed-tensors"])
def test_nvfp4_fused_qkv_distinct_global_scales_runs(mps_tp1, mps_backend, scheme):
    """Fused QKV shards with distinct global scales collapse without custom ops."""
    dtype = torch.bfloat16
    quant_cfg = _modelopt_nvfp4_config() if scheme == "modelopt" else _ct_nvfp4_config()
    with set_current_vllm_config(_vllm_config(dtype)):
        layer = QKVParallelLinear(
            64, 16, 4, 2, bias=False, params_dtype=dtype, quant_config=quant_cfg
        ).to("mps")
        with torch.no_grad():
            if scheme == "modelopt":
                layer.weight.fill_(0x21)
                layer.weight_scale_2.copy_(
                    torch.tensor([0.1, 0.05, 0.025], device="mps")
                )
                layer.input_scale.copy_(torch.tensor([0.1, 0.05, 0.025], device="mps"))
                expected_wgs = 0.1
            else:
                layer.weight_packed.fill_(0x21)
                layer.weight_global_scale.copy_(
                    torch.tensor([10.0, 20.0, 40.0], device="mps")
                )
                layer.input_global_scale.copy_(
                    torch.tensor([10.0, 20.0, 40.0], device="mps")
                )
                expected_wgs = 0.025
            layer.weight_scale.fill_(1.0)
        layer.quant_method.process_weights_after_loading(layer)
        x = torch.randn(2, 64, device="mps", dtype=dtype)
        out = layer(x)[0]
    assert layer.weight_global_scale.item() == pytest.approx(expected_wgs)
    assert out.shape == (2, 128)
    assert torch.isfinite(out).all()


def test_nvfp4_rejected_under_strict_quant_scheme(mps_tp1, mps_backend, monkeypatch):
    """Weight-only NVFP4 must fail loudly when VLLM_STRICT_QUANT_SCHEME=1."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    with (
        set_current_vllm_config(_vllm_config(torch.bfloat16)),
        pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME=1"),
    ):
        ReplicatedLinear(
            64,
            32,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=_modelopt_nvfp4_config(),
        )


def _configure_mps_fixture(quantization: str | None, *, is_moe: bool = False):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(),
            get_head_size=lambda: 64,
            is_diffusion=False,
            is_mm_prefix_lm=False,
            has_inner_state=False,
            use_mla=False,
            quantization=quantization,
            is_moe=is_moe,
            runner_type="generate",
            dtype=torch.bfloat16,
            is_hybrid=False,
            is_encoder_decoder=False,
            use_fp64_gumbel=False,
        ),
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto", block_size=16),
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
        lora_config=None,
        kv_transfer_config=None,
        additional_config={},
        speculative_config=None,
        scheduler_config=SimpleNamespace(async_scheduling=False),
        compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
    )


@pytest.mark.parametrize("quantization", ["modelopt_fp4", "compressed-tensors"])
def test_configure_mps_accepts_dense_nvfp4(quantization):
    config = _configure_mps_fixture(quantization, is_moe=False)
    configure_mps(config)
    assert config.model_config.enforce_eager is True


@pytest.mark.parametrize(
    ("quantization", "is_moe"),
    [
        ("modelopt_fp4", True),
        ("compressed-tensors", True),
        ("awq", False),
        ("gguf", False),
        ("fp8", False),
    ],
)
def test_configure_mps_rejects_moe_and_unsupported_quantizations(quantization, is_moe):
    config = _configure_mps_fixture(quantization, is_moe=is_moe)
    with pytest.raises(NotImplementedError, match="dense NVFP4"):
        configure_mps(config)


def test_bindings_install_registers_mps_nvfp4(mps_tp1):
    assert MPSNvFp4LinearKernel in _POSSIBLE_NVFP4_KERNELS[PlatformEnum.OOT]


def test_omni_diffusion_hook_installs_mps_nvfp4():
    pytest.importorskip("vllm_omni")
    import vllm_omni.platforms  # noqa: F401

    from vllm_metal.pytorch_backend.omni_platform import MPSOmniPlatform

    MPSOmniPlatform.init_diffusion_worker_vllm_config(None)
    assert MPSNvFp4LinearKernel in _POSSIBLE_NVFP4_KERNELS[PlatformEnum.OOT]


def test_nvfp4_install_is_idempotent(mps_tp1):
    nvfp4.install()
    count = _POSSIBLE_NVFP4_KERNELS[PlatformEnum.OOT].count(MPSNvFp4LinearKernel)
    assert count == 1
