# SPDX-License-Identifier: Apache-2.0
"""Adapt standard MLX-LM and MLX-VLM expert layers to grouped projections."""

from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from vllm_metal.metal import get_ops


class PackedWeights(NamedTuple):
    """[experts, outputs, packed inputs] with per-group scales."""

    weight: mx.array
    scales: mx.array
    bits: int
    group_size: int
    mode: str
    offsets: mx.array | None  # Affine group biases or NVFP4 absmax per expert.

    @property
    def lane_width(self) -> int:
        # Match the vector kernel's reduction order for fully aligned rows.
        pack = 32 // self.bits
        return 2 * pack if self.weight.shape[-1] % 64 == 0 else pack


def _supports(layer: nn.Module) -> bool:
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear as VLMLinear
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    if (
        type(layer)
        not in (QuantizedSwitchLinear, VLMLinear, ScaledQuantizedSwitchLinear)
        or layer.weight.dtype != mx.uint32
        or layer.weight.ndim != 3
        or layer.scales.ndim != 3
        or layer.scales.shape[:2] != layer.weight.shape[:2]
        or not layer.input_dims
        or not layer.output_dims
        or layer.output_dims % 8
        or layer.weight.shape[-1] * 32 != layer.input_dims * layer.bits
        or "pre_quant_scale" in layer
        or getattr(layer, "_quantize_activations", False)
    ):
        return False
    if "bias" in layer and layer.bias.shape != layer.weight.shape[:2]:
        return False
    scale = getattr(layer, "global_scale", None)
    if scale is not None and (
        layer.mode != "nvfp4" or scale.size not in (1, layer.num_experts)
    ):
        return False
    if layer.mode == "affine":
        return (
            layer.bits == 4
            and layer.group_size in (32, 64, 128)
            and layer.scales.dtype in (mx.bfloat16, mx.float16)
            and layer.biases is not None
            and layer.biases.dtype == layer.scales.dtype
            and layer.biases.shape == layer.scales.shape
        )
    return (
        (layer.mode, layer.bits, layer.group_size)
        in (("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16))
        and layer.scales.dtype == mx.uint8
        and layer.biases is None
    )


def _packed(linear: nn.Module) -> PackedWeights:
    offsets = linear.get("biases")
    if linear.mode == "nvfp4":
        # MLX-LM stores the expert absmax directly. MLX-VLM may instead
        # store a multiplier or divisor applied to the dequantized weight.
        scale = getattr(linear, "global_scale", None)
        if scale is None:
            scale = mx.array(2688.0, mx.float32)
        else:
            scale = scale.astype(mx.float32)
            if "weight_global_scale" in linear:
                scale = 2688.0 / scale
            elif "weight_scale_2" in linear:
                scale = 2688.0 * scale
        offsets = mx.contiguous(
            mx.broadcast_to(scale.reshape(-1), (linear.num_experts,))
        )
    return PackedWeights(
        linear.weight,
        linear.scales,
        linear.bits,
        linear.group_size,
        linear.mode,
        offsets,
    )


def _projections(mlp: nn.Module) -> tuple[nn.Module, ...]:
    if "gate_proj" in mlp:
        return mlp.up_proj, mlp.gate_proj, mlp.down_proj
    return mlp.fc1, mlp.fc2


def _compatible(mlp: nn.Module) -> bool:
    layers = _projections(mlp)
    if not all(_supports(layer) for layer in layers):
        return False
    up, down = layers[0], layers[-1]
    return all(
        layer.num_experts == down.num_experts
        and layer.output_dims == down.input_dims
        and layer.input_dims == up.input_dims
        for layer in layers[:-1]
    )


def grouped_experts(
    mlp: nn.Module,
    x: mx.array,
    indices: mx.array,
    weights: tuple[PackedWeights, ...],
) -> mx.array:
    """Reuse one set of route tiles and return outputs in the original slot order."""
    layers = _projections(mlp)
    ops = get_ops()
    # All projections share tiles and must fit 32 activation values per lane.
    rows = min(4, 32 // max(w.lane_width for w in weights))
    up, down = weights[0], weights[-1]
    gate = weights[1] if len(weights) == 3 else None
    tiles = ops.pack_expert_tiles(indices.reshape(-1), up.weight.shape[0], rows)

    def project(
        x: mx.array, w: PackedWeights, gate: PackedWeights | None = None
    ) -> list[mx.array]:
        return ops.grouped_projection(
            x,
            tiles,
            w.weight,
            w.scales,
            w.bits,
            w.group_size,
            w.mode == "affine",
            1 if x.shape[0] == indices.size else indices.shape[-1],
            rows,
            offsets=w.offsets,
            w2=None if gate is None else gate.weight,
            scales2=None if gate is None else gate.scales,
            offsets2=None if gate is None else gate.offsets,
        )

    def add_bias(y: mx.array, layer: nn.Module) -> mx.array:
        # Round each product before adding the learned bias.
        return y + layer.bias[indices.flatten()] if "bias" in layer else y

    x = x.reshape(-1, x.shape[-1])
    # Gate and up have equal dimensions but can use different quantization.
    if gate is not None and (gate.mode != up.mode or gate.group_size != up.group_size):
        projected = project(x, up) + project(x, gate)
    else:
        projected = project(x, up, gate)
    hidden = mlp.activation(
        *(add_bias(y, layer) for y, layer in zip(projected, layers[:-1], strict=True))
    )
    (out,) = project(hidden, down)
    return add_bias(out, layers[-1]).reshape(*indices.shape, out.shape[-1])


class GroupedExperts(nn.Module):
    """Keep the original model's masking, training and matrix paths."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        from mlx_vlm.models.linear import DECODE_BLOCK_SIZE
        from mlx_vlm.models.switch_layers import SwitchGLU as VLMSwitchGLU

        self.inner = mlp
        self._decode_block_size = DECODE_BLOCK_SIZE if type(mlp) is VLMSwitchGLU else 1
        layers = _projections(mlp)
        # Keep packed views outside the module parameter tree.
        object.__setattr__(self, "_packed", tuple(map(_packed, layers)))
        self._experts = layers[0].num_experts
        self._inputs = layers[0].input_dims
        # Affine scales and learned biases can promote the result.
        allowed = {mx.bfloat16, mx.float16}
        for layer in layers:
            if layer.mode == "affine":
                allowed.intersection_update({layer.scales.dtype})
            if "bias" in layer:
                allowed.intersection_update({layer.bias.dtype})
        self._dtypes = tuple(allowed)
        self.train(mlp.training)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "inner" not in self:
                raise
            return getattr(self.inner, name)

    def _uses_matrix(self, x: mx.array, indices: mx.array) -> bool:
        # Both libraries sort at 64 routes. MLX changes reduction order
        # for sorted gather_qmm at four routes per available expert.
        routes = indices.size
        if x.ndim == 3 and 1 < x.shape[1] <= self._decode_block_size:
            # MLX-VLM checks each position separately on short decode blocks.
            routes //= x.shape[1]
        return routes >= 64 and routes >= 4 * self._experts

    def __call__(
        self, x: mx.array, indices: mx.array, weights=None, shared=None, residual=None
    ) -> mx.array:
        combine = weights is not None or shared is not None or residual is not None
        if (
            not self.training
            and x.dtype in self._dtypes
            and x.ndim >= 2
            and x.shape[:-1] == indices.shape[:-1]
            and x.shape[-1] == self._inputs
            # One threadgroup needs a thread for each route or expert.
            and indices.shape[-1] < indices.size <= 1024
            and 0 < self._experts <= 1024
            and not self._uses_matrix(x, indices)
        ):
            routed = grouped_experts(self.inner, x, indices, self._packed)
            if combine:
                return self.inner._combine(routed, weights, shared, residual)
            return routed
        if combine:
            return self.inner(x, indices, weights, shared, residual)
        return self.inner(x, indices)


def install_grouped_experts(model: nn.Module) -> None:
    if (
        not isinstance(model, nn.Module)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return
    from mlx_lm.models import switch_layers as lm
    from mlx_vlm.models import switch_layers as vlm

    supported = (lm.SwitchGLU, lm.SwitchMLP, vlm.SwitchGLU, vlm.SwitchMLP)
    modules = model.named_modules()
    wrapped = {id(m.inner) for _, m in modules if isinstance(m, GroupedExperts)}
    replacements = [
        (name, GroupedExperts(module))
        for name, module in modules
        if type(module) in supported
        and id(module) not in wrapped
        and not module.training
        and _compatible(module)
    ]
    if replacements:
        model.update_modules(tree_unflatten(replacements))
