# SPDX-License-Identifier: Apache-2.0
"""Weight-only NVFP4 linear execution on PyTorch-MPS."""

from __future__ import annotations

from functools import cache
from typing import cast

import torch
from torch.nn.functional import linear
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4.base import (
    NvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import replace_parameter
from vllm.platforms.interface import PlatformEnum

import vllm_metal.envs as envs

_installed = False
_GROUP_SIZE = 16


@cache
def _nvfp4_library():
    from vllm_metal.metal.build import prepare_metallib

    path = prepare_metallib(
        "nvfp4_kern", build_from_source=envs.VLLM_METAL_BUILD_FROM_SOURCE
    )
    return torch.mps.load_metallib(path)


@cache
def _nvfp4_kernel(dtype: torch.dtype):
    library = _nvfp4_library()
    name = "nvfp4_dequant_fp16" if dtype == torch.float16 else "nvfp4_dequant_bf16"
    return library, getattr(library, name)


def dequantize_nvfp4_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed unswizzled NVFP4 weights into contiguous ``dtype``."""
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"NVFP4 dequantization requires fp16 or bf16, got {dtype}.")
    if weight.device.type != "mps":
        raise ValueError(f"NVFP4 weight must be on MPS, got {weight.device}.")
    if (
        weight_scale.device != weight.device
        or weight_global_scale.device != weight.device
    ):
        raise ValueError("NVFP4 weight, scale, and global scale must share a device.")
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError(
            f"Expected 2D NVFP4 weight and scale, got {tuple(weight.shape)} and "
            f"{tuple(weight_scale.shape)}."
        )
    if weight.dtype != torch.uint8:
        raise ValueError(f"NVFP4 weight must be uint8, got {weight.dtype}.")
    if weight_scale.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"NVFP4 block scale must be float8_e4m3fn, got {weight_scale.dtype}."
        )
    out_features, packed_in = weight.shape
    in_features = packed_in * 2
    if in_features % _GROUP_SIZE != 0:
        raise ValueError(
            f"NVFP4 input dimension must be divisible by {_GROUP_SIZE}, "
            f"got {in_features}."
        )
    expected_scale_shape = (out_features, in_features // _GROUP_SIZE)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"NVFP4 block scale shape {tuple(weight_scale.shape)} does not match "
            f"expected {expected_scale_shape}."
        )
    if weight_global_scale.numel() != 1:
        raise ValueError(
            "NVFP4 global scale must contain 1 element, got "
            f"{weight_global_scale.numel()}."
        )
    if out_features == 0 or in_features == 0:
        return torch.empty(
            (out_features, in_features), dtype=dtype, device=weight.device
        )

    packed = weight.contiguous()
    scale_bytes = weight_scale.contiguous().view(torch.uint8)
    global_scale = weight_global_scale.to(dtype=torch.float32).reshape(1).contiguous()
    output = torch.empty((out_features, in_features), dtype=dtype, device=weight.device)
    total_groups = out_features * (in_features // _GROUP_SIZE)
    _, kernel = _nvfp4_kernel(dtype)
    kernel(
        packed,
        scale_bytes,
        global_scale,
        output,
        total_groups,
        threads=(total_groups, 1, 1),
        group_size=(256, 1, 1),
    )
    return output


class MPSNvFp4LinearKernel(NvFp4LinearKernel):
    """Weight-only NVFP4 linear kernel backed by a prebuilt Metal shader."""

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
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        del activation_quant_key
        return None

    @classmethod
    def can_implement(cls, c: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        del c
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = cast(torch.Tensor, layer.weight)
        weight_scale = cast(torch.Tensor, layer.weight_scale)
        weight_global_scale = cast(torch.Tensor, layer.weight_global_scale)
        if not weight.is_contiguous():
            replace_parameter(layer, "weight", weight.contiguous())
        if not weight_scale.is_contiguous():
            replace_parameter(layer, "weight_scale", weight_scale.contiguous())
        if (
            weight_global_scale.dtype != torch.float32
            or not weight_global_scale.is_contiguous()
        ):
            replace_parameter(
                layer,
                "weight_global_scale",
                weight_global_scale.to(dtype=torch.float32).contiguous(),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        deq_weight = dequantize_nvfp4_weight(
            cast(torch.Tensor, layer.weight),
            cast(torch.Tensor, layer.weight_scale),
            cast(torch.Tensor, layer.weight_global_scale),
            x.dtype,
        )
        return linear(x, deq_weight, bias)


def install() -> None:
    """Register the MPS weight-only NVFP4 linear kernel."""
    global _installed
    if _installed:
        return
    register_linear_kernel(MPSNvFp4LinearKernel, PlatformEnum.OOT, "nvfp4")
    _installed = True
