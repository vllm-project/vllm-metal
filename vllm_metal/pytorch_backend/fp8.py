# SPDX-License-Identifier: Apache-2.0
"""W8A8 E4M3 FP8 linear execution on PyTorch-MPS via ``F.scaled_mm``."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn.functional import ScalingType, scaled_mm
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms.interface import PlatformEnum

import vllm_metal.envs as envs

# ModelOpt marks per-channel weights as PER_TOKEN (1, -1); CT and online PTPC
# use PER_CHANNEL (-1, 1).
_PER_CHANNEL_SHAPES = (GroupShape.PER_CHANNEL, GroupShape.PER_TOKEN)
_installed = False


def _scaling_type(c: FP8ScaledMMLinearLayerConfig) -> ScalingType | None:
    act_gs = c.activation_quant_key.scale.group_shape
    w_gs = c.weight_quant_key.scale.group_shape
    if act_gs == GroupShape.PER_TENSOR and w_gs == GroupShape.PER_TENSOR:
        return ScalingType.TensorWise
    if act_gs == GroupShape.PER_TOKEN and w_gs in _PER_CHANNEL_SHAPES:
        return ScalingType.RowWise
    return None


class MPSFp8LinearKernel(FP8ScaledMMLinearKernel):
    """W8A8 E4M3 FP8 linear kernel backed by PyTorch MPS ``F.scaled_mm``."""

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
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if _scaling_type(c) is None:
            return (
                False,
                "MPS scaled_mm supports per-tensor or per-token/per-channel W8A8 only.",
            )
        n, k = c.weight_shape
        if n % 16 != 0 or k % 16 != 0:
            return (
                False,
                f"MPS scaled_mm requires N and K divisible by 16, got {(n, k)}.",
            )
        return True, None

    def __init__(
        self, c: FP8ScaledMMLinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        super().__init__(c, layer_param_names)
        recipe = _scaling_type(c)
        assert recipe is not None
        self.recipe = recipe

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,  # noqa: N803
        B: torch.Tensor,  # noqa: N803
        out_dtype: torch.dtype,
        As: torch.Tensor,  # noqa: N803
        Bs: torch.Tensor,  # noqa: N803
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        if self.recipe == ScalingType.RowWise:
            scale_a = As.reshape(-1, 1)
            scale_b = Bs.reshape(1, -1)
        else:
            scale_a = As.reshape(1)
            scale_b = Bs.reshape(1)
        out = scaled_mm(
            A,
            B,
            scale_a=scale_a,
            scale_recipe_a=self.recipe,
            scale_b=scale_b,
            scale_recipe_b=self.recipe,
            bias=bias,
            output_dtype=out_dtype,
        )
        return out.view(*output_shape)


def _static_scaled_fp8_quant(
    out: torch.Tensor,
    inp: torch.Tensor,
    scale: torch.Tensor,
    group_shape: Sequence[int] | None = None,
) -> None:
    if scale.numel() != 1 or (
        group_shape is not None and tuple(group_shape) != (-1, -1)
    ):
        raise NotImplementedError(
            "MPS static_scaled_fp8_quant supports per-tensor scaling only; "
            f"got scale.shape={tuple(scale.shape)}, group_shape={group_shape!r}."
        )
    finfo = torch.finfo(out.dtype)
    scale_f32 = scale.to(device=inp.device, dtype=torch.float32).reshape(())
    inv_scale = torch.where(
        scale_f32 > 0, scale_f32.reciprocal(), torch.zeros_like(scale_f32)
    )
    out.copy_((inp.float() * inv_scale).clamp_(-finfo.max, finfo.max).to(out.dtype))


def install() -> None:
    """Register the MPS FP8 linear kernel and static FP8 quant op."""
    global _installed
    if _installed:
        return
    import vllm._custom_ops  # noqa: F401

    register_linear_kernel(MPSFp8LinearKernel, PlatformEnum.OOT, "fp8")
    torch.library.impl("_C::static_scaled_fp8_quant", "MPS")(_static_scaled_fp8_quant)
    _installed = True
