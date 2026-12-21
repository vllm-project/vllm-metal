# SPDX-License-Identifier: Apache-2.0
"""Weight-only FP8 linear execution on PyTorch-MPS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch.nn.functional import linear
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    process_fp8_weight_block_strategy,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms.interface import PlatformEnum

import vllm_metal.envs as envs

# Cap the FP32 temporary buffer during per-tensor online quantization (~64 MiB).
_QUANT_CHUNK_ELEMS = 16 * 1024 * 1024
_PER_CHANNEL_GROUP_SHAPES = (GroupShape.PER_CHANNEL, GroupShape.PER_TOKEN)

_installed = False


def _is_2d_block(group_shape: GroupShape) -> bool:
    return group_shape.row > 0 and group_shape.col > 0


def _dequantize_block_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_shape: tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    n, k = weight.shape
    bn, bk = block_shape
    deq_dtype = dtype if dtype == torch.bfloat16 else torch.float32
    row_idx = torch.arange(n, device=weight.device) // bn
    col_idx = torch.arange(k, device=weight.device) // bk
    expanded_scale = (
        scale.to(deq_dtype).index_select(0, row_idx).index_select(1, col_idx)
    )
    w = weight.to(deq_dtype).mul_(expanded_scale)
    return w if w.dtype == dtype else w.to(dtype)


class MPSFp8LinearKernel(FP8ScaledMMLinearKernel):
    """Weight-only E4M3 FP8 linear kernel for PyTorch-MPS."""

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
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        w_key = c.weight_quant_key
        if w_key.dtype != torch.float8_e4m3fn:
            return False, f"MPS FP8 only supports float8_e4m3fn, got {w_key.dtype}."
        if not w_key.symmetric:
            return False, "MPS FP8 requires symmetric weight quantization."
        if w_key.scale.dtype != torch.float32:
            return (
                False,
                f"MPS FP8 requires float32 scales, got {w_key.scale.dtype}.",
            )
        gs = w_key.scale.group_shape
        if (
            gs != GroupShape.PER_TENSOR
            and gs not in _PER_CHANNEL_GROUP_SHAPES
            and not _is_2d_block(gs)
        ):
            return False, f"Unsupported MPS FP8 weight group shape: {gs}."
        return True, None

    def __init__(
        self, c: FP8ScaledMMLinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        super().__init__(c, layer_param_names)
        gs = c.weight_quant_key.scale.group_shape
        self.block_shape: tuple[int, int] | None = (
            (gs.row, gs.col) if _is_2d_block(gs) else None
        )

    @staticmethod
    def _block_scale_name(layer: torch.nn.Module) -> str:
        if getattr(layer, "weight_scale_inv", None) is not None:
            return "weight_scale_inv"
        return "weight_scale"

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = cast(torch.Tensor, layer.weight)
        if self.block_shape is not None:
            scale_name = self._block_scale_name(layer)
            weight, weight_scale = process_fp8_weight_block_strategy(
                weight, cast(torch.Tensor, getattr(layer, scale_name))
            )
            replace_parameter(layer, "weight", weight.data)
            replace_parameter(layer, scale_name, weight_scale.data)
            return
        # Upstream non-block FP8 loaders transpose weights to (K, N) for
        # scaled_mm; restore the zero-copy (N, K) view for F.linear.
        replace_parameter(layer, "weight", weight.data.t())
        if hasattr(layer, "processed_weight_dims"):
            del layer.processed_weight_dims

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = cast(torch.Tensor, layer.weight)
        if self.block_shape is not None:
            scale = cast(torch.Tensor, getattr(layer, self._block_scale_name(layer)))
            deq_weight = _dequantize_block_weight(
                weight, scale, self.block_shape, x.dtype
            )
            return linear(x, deq_weight, bias)
        scale = cast(torch.Tensor, layer.weight_scale)
        if x.dtype == torch.bfloat16:
            # BF16 shares FP32's exponent range, so scaling the [*, N] output
            # avoids an [N, K] scale multiply without risking overflow.
            out = linear(x, weight.to(x.dtype))
            out = out * scale.reshape(-1).to(out.dtype)
            if bias is not None:
                out = out + bias
            return out
        # Unscaled FP8 weights reach 448 and can overflow FP16 matmuls;
        # dequantize in FP32 to avoid overflow and FP16 subnormal loss.
        deq_weight = (weight.float() * scale.reshape(-1, 1)).to(x.dtype)
        return linear(x, deq_weight, bias)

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
        raise NotImplementedError("MPSFp8LinearKernel overrides apply_weights")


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
    chunk_rows = max(1, _QUANT_CHUNK_ELEMS // max(inp.shape[-1], 1))
    for start in range(0, inp.shape[0], chunk_rows):
        rows = slice(start, start + chunk_rows)
        out[rows].copy_(
            (inp[rows].float() * inv_scale).clamp_(-finfo.max, finfo.max).to(out.dtype)
        )


def install() -> None:
    """Register the MPS FP8 linear kernel and static FP8 quant op."""
    global _installed
    if _installed:
        return
    import vllm._custom_ops  # noqa: F401

    register_linear_kernel(MPSFp8LinearKernel, PlatformEnum.OOT, "fp8")
    register_linear_kernel(MPSFp8LinearKernel, PlatformEnum.OOT, "fp8_block")
    torch.library.impl("_C::static_scaled_fp8_quant", "MPS")(_static_scaled_fp8_quant)
    _installed = True
