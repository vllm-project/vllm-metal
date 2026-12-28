# SPDX-License-Identifier: Apache-2.0
"""W4A4 NVFP4 linear execution on PyTorch-MPS via ``F.scaled_mm``."""

from __future__ import annotations

import torch
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4 import (
    NvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms.interface import PlatformEnum

import vllm_metal.envs as envs

_NVFP4_BLOCK_SIZE = 16
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_NVFP4_SCALE_RECIPES = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
_NVFP4_SWIZZLES = [SwizzleType.NO_SWIZZLE, SwizzleType.NO_SWIZZLE]
_installed = False


def _quantize_nvfp4(
    x: torch.Tensor,
    inv_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    x_blocks = x.reshape(m, k // _NVFP4_BLOCK_SIZE, _NVFP4_BLOCK_SIZE)
    x_abs = x_blocks.abs()
    scale_f8 = (
        (
            inv_global_scale
            * (x_abs.amax(dim=-1, keepdim=True).float() * (1.0 / _E2M1_MAX))
        )
        .clamp(max=_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    scale_f32 = scale_f8.float()
    inv_scale = torch.where(scale_f32 > 0, inv_global_scale / scale_f32, 0.0)
    abs_scaled = (x_abs.float() * inv_scale).clamp(max=_E2M1_MAX)
    # Map [0, 1) -> [1, 2) and [1, 6] -> [2, 12] in normal FP32 so E2M1 codes
    # 0..7 land at uniform 2^22 bit steps from 0x3F800000 (avoids Metal FP32
    # subnormal FTZ and FP16 midpoint double-rounding).
    u = (abs_scaled + abs_scaled.clamp_min(1.0)).view(torch.int32)
    mag = (u - 0x3F600001 + ((u >> 22) & 1)) >> 22
    codes = (mag.to(torch.uint8) | ((x_blocks < 0).to(torch.uint8) << 3)).reshape(
        m, k // 2, 2
    )
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed, scale_f8.squeeze(-1)


class MPSNvFp4LinearKernel(NvFp4LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        del compute_capability
        if envs.VLLM_METAL_BACKEND != "mps":
            return False, "requires VLLM_METAL_BACKEND=mps."
        if not torch.backends.mps.is_available():
            return False, "PyTorch MPS is not available."
        return True, None

    @classmethod
    def can_implement(cls, c: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        del c
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight
        weight_scale = layer.weight_scale
        assert isinstance(weight, torch.Tensor)
        assert isinstance(weight_scale, torch.Tensor)
        if not weight.is_contiguous():
            replace_parameter(layer, "weight", weight.data.contiguous())
        if not weight_scale.is_contiguous():
            replace_parameter(layer, "weight_scale", weight_scale.data.contiguous())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        assert isinstance(output_size, int)
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], output_size))

        inv_global_scale = layer.input_global_scale_inv
        input_global_scale = layer.input_global_scale
        weight = layer.weight
        weight_scale = layer.weight_scale
        weight_global_scale = layer.weight_global_scale
        assert isinstance(inv_global_scale, torch.Tensor)
        assert isinstance(input_global_scale, torch.Tensor)
        assert isinstance(weight, torch.Tensor)
        assert isinstance(weight_scale, torch.Tensor)
        assert isinstance(weight_global_scale, torch.Tensor)

        x_packed, x_scale = _quantize_nvfp4(
            x.reshape(-1, x.shape[-1]), inv_global_scale
        )
        out = scaled_mm(
            x_packed.view(torch.float4_e2m1fn_x2),
            weight.view(torch.float4_e2m1fn_x2).t(),
            scale_a=[x_scale, input_global_scale.reshape(1)],
            scale_recipe_a=_NVFP4_SCALE_RECIPES,
            swizzle_a=_NVFP4_SWIZZLES,
            scale_b=[weight_scale, weight_global_scale.reshape(1)],
            scale_recipe_b=_NVFP4_SCALE_RECIPES,
            swizzle_b=_NVFP4_SWIZZLES,
            bias=bias,
            output_dtype=x.dtype,
        )
        return out.view((*x.shape[:-1], output_size))


def install() -> None:
    global _installed
    if _installed:
        return
    register_linear_kernel(MPSNvFp4LinearKernel, PlatformEnum.OOT, "nvfp4")
    _installed = True
