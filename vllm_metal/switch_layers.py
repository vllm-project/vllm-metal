# SPDX-License-Identifier: Apache-2.0
"""Group short batches for quantized MLX-LM and MLX-VLM switch layers."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from vllm_metal.metal import get_ops

# Packing uses one thread per route or expert, whichever is larger.
_MAX_PACK_THREADS = 1024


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


def _offsets(linear: nn.Module) -> mx.array | None:
    if linear.mode != "nvfp4":
        return linear.get("biases")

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
    return mx.contiguous(mx.broadcast_to(scale.reshape(-1), (linear.num_experts,)))


def _lane_width(layer: nn.Module) -> int:
    # Match the vector kernel's reduction order for fully aligned rows.
    pack = 32 // layer.bits
    return 2 * pack if layer.weight.shape[-1] % 64 == 0 else pack


class _Projection:
    """One Metal call for a single projection or a compatible up/gate pair."""

    def __init__(self, tile_rows: int, layer: nn.Module, gate: nn.Module | None = None):
        self.tile_rows = tile_rows
        self.weight = layer.weight
        self.scales = layer.scales
        self.bits = layer.bits
        self.group_size = layer.group_size
        self.affine = layer.mode == "affine"
        self.offsets = _offsets(layer)
        self.gate_weight = gate.weight if gate is not None else None
        self.gate_scales = gate.scales if gate is not None else None
        self.gate_offsets = _offsets(gate) if gate is not None else None
        self.biases = [
            (i, proj.bias)
            for i, proj in enumerate((layer, gate))
            if proj is not None and "bias" in proj
        ]

    def __call__(
        self, x: mx.array, tiles: mx.array, routes: mx.array, rows_per_input: int
    ) -> list[mx.array]:
        outputs = get_ops().grouped_projection(
            x,
            tiles,
            self.weight,
            self.scales,
            self.bits,
            self.group_size,
            self.affine,
            rows_per_input,
            self.tile_rows,
            offsets=self.offsets,
            w2=self.gate_weight,
            scales2=self.gate_scales,
            offsets2=self.gate_offsets,
        )
        # Round each product before adding the learned bias.
        for i, bias in self.biases:
            outputs[i] = outputs[i] + bias[routes]
        return outputs


def _supported_projections(mlp: nn.Module) -> tuple[nn.Module, ...] | None:
    if "gate_proj" in mlp:
        layers = (mlp.up_proj, mlp.gate_proj, mlp.down_proj)
    else:
        layers = (mlp.fc1, mlp.fc2)
    if not all(_supports(layer) for layer in layers):
        return None
    up, down = layers[0], layers[-1]
    if not 0 < down.num_experts <= _MAX_PACK_THREADS:
        return None
    if not all(
        layer.num_experts == down.num_experts
        and layer.output_dims == down.input_dims
        and layer.input_dims == up.input_dims
        for layer in layers[:-1]
    ):
        return None
    return layers


class GroupedExperts(nn.Module):
    """Keep the original model's masking, training and matrix paths."""

    def __init__(self, mlp: nn.Module, layers: tuple[nn.Module, ...]) -> None:
        super().__init__()
        from mlx_vlm.models.linear import DECODE_BLOCK_SIZE
        from mlx_vlm.models.switch_layers import SwitchGLU as VLMSwitchGLU

        self.inner = mlp
        self._decode_block_size = DECODE_BLOCK_SIZE if type(mlp) is VLMSwitchGLU else 1
        up, down = layers[0], layers[-1]
        gate = layers[1] if len(layers) == 3 else None
        self._experts = up.num_experts
        self._inputs = up.input_dims
        # Both libraries sort at 64 routes. Sorted gather_qmm changes
        # reduction order at four routes per available expert.
        self._matrix_routes = max(64, 4 * self._experts)
        # All projections share tiles and must fit 32 activation values per lane.
        self._tile_rows = min(4, 32 // max(map(_lane_width, layers)))
        self._separate_gate = None
        if gate is not None and (
            gate.mode != up.mode or gate.group_size != up.group_size
        ):
            self._separate_gate = _Projection(self._tile_rows, gate)
            gate = None
        self._up = _Projection(self._tile_rows, up, gate)
        self._down = _Projection(self._tile_rows, down)

        # Affine scales and learned biases can promote the result.
        allowed = {mx.bfloat16, mx.float16}
        for layer in layers:
            if layer.mode == "affine":
                allowed.intersection_update({layer.scales.dtype})
            if "bias" in layer:
                allowed.intersection_update({layer.bias.dtype})
        self._dtypes = frozenset(allowed)
        self.train(mlp.training)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "inner" not in self:
                raise
            return getattr(self.inner, name)

    def _can_group(self, x: mx.array, indices: mx.array) -> bool:
        if (
            self.training
            or x.dtype not in self._dtypes
            or x.ndim < 2
            or x.shape[:-1] != indices.shape[:-1]
            or x.shape[-1] != self._inputs
            or indices.size <= indices.shape[-1]  # No reuse within a single token.
            or indices.size > _MAX_PACK_THREADS
        ):
            return False
        routes = indices.size
        if x.ndim == 3 and 1 < x.shape[1] <= self._decode_block_size:
            # MLX-VLM checks each position separately on short decode blocks.
            routes //= x.shape[1]
        return routes < self._matrix_routes

    def _grouped(self, x: mx.array, indices: mx.array) -> mx.array:
        """Reuse one set of tiles and return outputs in the original slot order."""
        routes = indices.reshape(-1)
        tiles = get_ops().pack_expert_tiles(routes, self._experts, self._tile_rows)
        x = x.reshape(-1, self._inputs)
        top_k = indices.shape[-1]
        projected = self._up(x, tiles, routes, top_k)
        if self._separate_gate is not None:
            projected.extend(self._separate_gate(x, tiles, routes, top_k))
        hidden = self.inner.activation(*projected)
        (out,) = self._down(hidden, tiles, routes, 1)
        return out.reshape(*indices.shape, out.shape[-1])

    def __call__(
        self, x: mx.array, indices: mx.array, weights=None, shared=None, residual=None
    ) -> mx.array:
        combine = weights is not None or shared is not None or residual is not None
        if not self._can_group(x, indices):
            if combine:
                return self.inner(x, indices, weights, shared, residual)
            return self.inner(x, indices)

        routed = self._grouped(x, indices)
        if combine:
            return self.inner._combine(routed, weights, shared, residual)
        return routed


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
    replacements = []
    for name, module in modules:
        if type(module) not in supported or id(module) in wrapped or module.training:
            continue
        layers = _supported_projections(module)
        if layers is not None:
            replacements.append((name, GroupedExperts(module, layers)))
    if replacements:
        model.update_modules(tree_unflatten(replacements))
