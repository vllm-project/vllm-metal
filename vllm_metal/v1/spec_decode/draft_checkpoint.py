# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Z Lab
# Copyright (c) 2026 vLLM Metal contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Shared checkpoint validation and loading for DFlash and DSpark.

Extracted from the MIT-licensed loader in dflash.py.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.quantization.checkpoint import transform_quantized_weights
from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears
from safetensors import safe_open

# Full-attention Qwen3 semantics shared by DFlash and DSpark checkpoints.
COMMON_DRAFT_OPTIONS: Mapping[str, Any] = {
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "use_sliding_window": False,
    "sliding_window": None,
    "rope_scaling": None,
    "quantization": None,
    "quantization_config": None,
    "is_causal": False,
    "input_embedding_scale": 1.0,
    "output_multiplier": 1.0,
    "final_logit_softcapping": None,
}


def default_rope_theta(raw: Mapping[str, Any], name: str) -> Any:
    """Return rope_theta from a config that may nest it in rope_parameters."""
    rope = raw.get("rope_parameters")
    if rope is None:
        rope = {}
    if not isinstance(rope, dict) or set(rope) - {"rope_type", "rope_theta"}:
        raise ValueError(f"{name} requires full default RoPE")
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"{name} requires full default RoPE")
    if (
        "rope_theta" in raw
        and "rope_theta" in rope
        and raw["rope_theta"] != rope["rope_theta"]
    ):
        raise ValueError(f"Conflicting {name} rope_theta values")
    return rope.get("rope_theta", raw.get("rope_theta"))


def speculators_layout(
    raw: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    algorithm: str,
    architectures: Sequence[str],
    options: Mapping[str, Any],
    name: str,
) -> tuple[dict[str, Any], tuple[int | None, ...], bool]:
    """Validate the Qwen3 Speculators layout shared by DFlash and DSpark.

    Returns the top-level fields merged with the transformer backbone and target
    geometry, each layer's block-anchored prefix window, and whether sliding
    layers are causal inside a block.
    """
    backbone = raw.get("transformer_layer_config")
    metadata = raw.get("speculators_config")
    if (
        raw.get("architectures") not in [[arch] for arch in architectures]
        or not isinstance(backbone, Mapping)
        or backbone.get("model_type") != "qwen3"
        or not isinstance(metadata, Mapping)
        or metadata.get("algorithm") != algorithm
    ):
        raise ValueError(f"Expected a Qwen3 Speculators {name} checkpoint")
    if raw.get("draft_vocab_size") != backbone.get("vocab_size"):
        raise ValueError(f"Speculators {name} requires the full target vocabulary")
    if raw.get("target_hidden_size") not in (None, backbone.get("hidden_size")):
        raise ValueError(f"Speculators {name} requires matching target hidden size")
    for source in (raw, backbone):
        for option, expected in options.items():
            if option not in {"use_sliding_window", "sliding_window"} and (
                source.get(option, expected) != expected
            ):
                raise ValueError(f"Unsupported {name} {option}: {source[option]!r}")
    layers = backbone.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != backbone.get("num_hidden_layers")
        or any(kind not in ("full_attention", "sliding_attention") for kind in layers)
    ):
        raise ValueError(f"Speculators {name} requires explicit attention layer types")
    sliding = "sliding_attention" in layers
    window = backbone.get("sliding_window")
    if sliding and (type(window) is not int or window < 1):
        raise ValueError(f"Speculators {name} requires a positive sliding window")
    if backbone.get("use_sliding_window", sliding) is not sliding:
        raise ValueError(f"Conflicting Speculators {name} sliding-window settings")
    non_causal = raw.get("sliding_window_non_causal", False)
    if type(non_causal) is not bool:
        raise ValueError(f"{name} sliding_window_non_causal must be a boolean")
    # Speculators' transformer_layer_config.is_causal overrides the sliding flag.
    if backbone.get("is_causal") is False:
        non_causal = True
    taps = raw.get("aux_hidden_state_layer_ids")
    count = target.get("num_hidden_layers")
    if (
        type(count) is not int
        or not isinstance(taps, list)
        or not taps
        or any(type(i) is not int or not 1 <= i < count for i in taps)
    ):
        raise ValueError(
            f"Speculators {name} requires interior target hidden-state taps"
        )
    # Speculators uses hidden-state tuple indices directly, unlike the decoder
    # indices of z-lab and DeepSpec checkpoints.
    merged = {
        **raw,
        **backbone,
        "num_target_layers": count,
        "target_layer_ids": [i - 1 for i in taps],
    }
    windows = tuple(window if kind == "sliding_attention" else None for kind in layers)
    return merged, windows, not non_causal


def validate_anchor_metadata(anchors: mx.array, *, name: str = "Block draft") -> None:
    """Check shape/dtype without reading token values; safe during compilation."""
    if (
        anchors.ndim != 1
        or anchors.size < 1
        or not mx.issubdtype(anchors.dtype, mx.integer)
    ):
        raise ValueError(f"{name} anchors must be a nonempty integer vector")


def validate_anchors(
    anchors: mx.array, vocab_size: int, *, name: str = "Block draft"
) -> None:
    """Synchronously validate external anchor token IDs against vocab_size."""
    validate_anchor_metadata(anchors, name=name)
    # Python integers avoid narrowing the vocabulary bound. Check wide IDs
    # before the block embedding converts them, so overflow cannot hide invalid IDs.
    min_anchor = cast(int, anchors.min().item())
    max_anchor = cast(int, anchors.max().item())
    if min_anchor < 0 or max_anchor >= vocab_size:
        raise ValueError(f"{name} anchor token is outside the target vocabulary")


def validate_num_draft_tokens(
    num_draft_tokens: int,
    block_size: int,
    *,
    extra_slots: int = 0,
    name: str = "Block draft",
) -> None:
    if (
        type(num_draft_tokens) is not int
        or not 1 <= num_draft_tokens <= block_size - extra_slots
    ):
        raise ValueError(
            f"{name} num_draft_tokens must fit the trained block_size ({block_size})"
        )


def load_draft_weights(
    model: nn.Module,
    path: Path,
    *,
    model_name: str,
    weight_file: str | None = None,
    strip_prefix: str = "",
    skip: frozenset[str] = frozenset(),
    key_map: Callable[[str], str] | None = None,
) -> None:
    """Load one unsharded checkpoint, preserving its uniform floating precision.

    Config and target compatibility must be validated by the caller first.
    ``strip_prefix`` removes a model-side namespace when deriving checkpoint names;
    DSpark's shared backbone is nested under ``backbone.`` only in the model.
    ``skip`` names checkpoint tensors the model deliberately does not own.
    ``weight_file`` selects one named file instead of requiring a single file.
    ``key_map`` normalizes checkpoint tensor names into model parameter keys.
    """
    if weight_file is not None:
        candidate = path / weight_file
        if not candidate.is_file():
            raise ValueError(f"{model_name} checkpoint is missing {weight_file}")
        files = [candidate]
    else:
        files = [_single_checkpoint_file(path, model_name)]
    parameters = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    names = {name.removeprefix(strip_prefix): name for name, _ in parameters}
    if len(names) != len(parameters):
        raise ValueError(f"{model_name} checkpoint tensor names collide after renaming")
    expected = {
        name.removeprefix(strip_prefix): tuple(t.shape) for name, t in parameters
    }
    remap = (lambda key: key) if key_map is None else key_map
    raw_to_mapped: dict[str, str] = {}
    seen_mapped: set[str] = set()
    # Check headers before evaluating any checkpoint or randomly initialized weight.
    with safe_open(files[0], framework="numpy") as stream:
        for raw_name in stream.keys():
            if raw_name in skip:
                continue
            mapped_name = remap(raw_name)
            if mapped_name in seen_mapped:
                raise ValueError(
                    f"{model_name} checkpoint tensor names collide after renaming"
                )
            seen_mapped.add(mapped_name)
            raw_to_mapped[raw_name] = mapped_name
        if seen_mapped != expected.keys():
            raise ValueError(
                f"{model_name} checkpoint tensor names do not match the model"
            )
        dtypes = set()
        for raw_name, mapped_name in raw_to_mapped.items():
            tensor = stream.get_slice(raw_name)
            dtypes.add(tensor.get_dtype())
            if tuple(tensor.get_shape()) != expected[
                mapped_name
            ] or tensor.get_dtype() not in {
                "F16",
                "BF16",
                "F32",
            }:
                raise ValueError(
                    f"Invalid {model_name} tensor shape or dtype: {raw_name}"
                )
        if len(dtypes) != 1:
            raise ValueError(
                f"{model_name} qualification requires uniform checkpoint precision"
            )
    weights = cast(dict[str, mx.array], mx.load(files[0]))
    model.load_weights(
        [
            (names[raw_to_mapped[raw_name]], value)
            for raw_name, value in weights.items()
            if raw_name in raw_to_mapped
        ],
        strict=True,
    )
    _evaluate_finite(model, model_name)


def load_nvfp4_draft_weights(
    model: nn.Module,
    path: Path,
    *,
    model_name: str,
    quantization: Mapping[str, Any],
    skip: frozenset[str],
    key_map: Callable[[str], str],
) -> None:
    """Load a ModelOpt NVFP4 checkpoint whose other tensors share one precision.

    mlx-vlm converts each packed linear to MLX's NVFP4 layout and keeps its
    per-tensor scale, which ``ScaledQuantizedLinear`` applies to the output.
    The strict load checks names and shapes against the quantized model.
    """
    file = _single_checkpoint_file(path, model_name)
    stored = {
        key: value
        for key, value in cast(dict[str, mx.array], mx.load(str(file))).items()
        if key not in skip
    }
    weights = {key_map(key): value for key, value in stored.items()}
    if len(weights) != len(stored):
        raise ValueError(f"{model_name} checkpoint tensor names collide after renaming")
    packed = {
        key.removesuffix(".weight_scale_2")
        for key in weights
        if key.endswith(".weight_scale_2")
    }
    dtypes = {
        value.dtype
        for key, value in weights.items()
        if key.rpartition(".")[0] not in packed
    }
    if len(dtypes) != 1 or not mx.issubdtype(next(iter(dtypes)), mx.floating):
        raise ValueError(
            f"{model_name} qualification requires uniform checkpoint precision"
        )
    weights, nvfp4 = transform_quantized_weights(weights, dict(quantization))
    if nvfp4 is None:
        raise ValueError(f"{model_name} checkpoint packs no NVFP4 linear")
    nn.quantize(model, **nvfp4, class_predicate=lambda name, _: name in packed)
    replace_scaled_quantized_linears(model, weights)
    model.load_weights(list(weights.items()), strict=True)
    _evaluate_finite(model, model_name)


def _single_checkpoint_file(path: Path, model_name: str) -> Path:
    files = sorted(path.glob("*.safetensors"))
    index = path / "model.safetensors.index.json"
    # Meta's DFlash-2 assistants ship an index that names their one file.
    if len(files) != 1 or (
        index.exists()
        and set(json.loads(index.read_text()).get("weight_map", {}).values())
        != {files[0].name}
    ):
        raise ValueError(
            f"{model_name} qualification requires one unsharded safetensors file"
        )
    return files[0]


def _evaluate_finite(model: nn.Module, model_name: str) -> None:
    model.eval()
    mx.eval(model.parameters())
    parameters = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    floats = [t for _, t in parameters if mx.issubdtype(t.dtype, mx.floating)]
    # Packed weights are integers, so check them dequantized to cover their scales.
    packed = [
        mx.dequantize(
            m["weight"],
            m["scales"],
            m.get("biases"),
            group_size=m.group_size,
            bits=m.bits,
            mode=m.mode,
        )
        for _, m in model.named_modules()
        if "scales" in m
    ]
    if not all(bool(mx.all(mx.isfinite(t))) for t in floats + packed):
        raise ValueError(f"{model_name} checkpoint contains non-finite weights")


# Quantization schemes for draft_lm_head_quantization: (group_size, bits, mode).
DRAFT_LM_HEAD_QUANT_PARAMS: Mapping[str, tuple[int, int, str]] = {
    "nvfp4": (16, 4, "nvfp4"),
    "fp8": (32, 8, "mxfp8"),
}
# NVFP4 stores per-group scales in E4M3 (min normal 2^-6). Rescaling weights so
# amax maps to 6 * 16 keeps E4M3 group scales in full normal precision (1024x
# range) before undoing the per-tensor scale on the logits.
_NVFP4_TARGET_AMAX = 6.0 * 16.0


class _ScaledDraftQuantizedLinear(nn.QuantizedLinear):
    """QuantizedLinear with a per-tensor output scale for NVFP4 dynamic range."""

    def __init__(self, base: nn.QuantizedLinear, output_scale: mx.array) -> None:
        nn.Module.__init__(self)
        self.group_size = base.group_size
        self.bits = base.bits
        self.mode = base.mode
        self.weight = base.weight
        self.scales = base.scales
        if "biases" in base:
            self.biases = base.biases
        if "bias" in base:
            self.bias = base.bias
        self.output_scale = output_scale
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        # Rescaled unnormalized logits can exceed FP16's 65504 ceiling before
        # output_scale is applied; BF16 provides FP32 exponent range at 16-bit
        # quantized_matmul speed.
        matmul_x = x.astype(mx.bfloat16) if x.dtype == mx.float16 else x
        out = mx.quantized_matmul(
            matmul_x,
            self.weight,
            scales=self.scales,
            biases=self.get("biases"),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        out = (out.astype(mx.float32) * self.output_scale).astype(x.dtype)
        if "bias" in self:
            out = out + self.bias
        return out


def quantize_draft_lm_head(
    source: Any,
    quantization: str,
    *,
    name: str = "Draft",
) -> nn.QuantizedLinear:
    """Build a private quantized copy of an unquantized floating-point lm_head.

    The target's own head is left untouched so verification keeps full precision.
    Accepts ``nn.Linear``, ``nn.Embedding``, or a bound ``embed_tokens.as_linear``.
    """
    params = DRAFT_LM_HEAD_QUANT_PARAMS.get(quantization)
    if params is None:
        supported = ", ".join(sorted(DRAFT_LM_HEAD_QUANT_PARAMS))
        raise ValueError(
            f"Unsupported draft_lm_head_quantization {quantization!r}; "
            f"supported values: {supported}"
        )
    group_size, bits, mode = params

    module: Any = source
    if (
        callable(source)
        and getattr(source, "__name__", None) == "as_linear"
        and isinstance(getattr(source, "__self__", None), nn.Embedding)
    ):
        module = source.__self__

    if type(module) is nn.Linear:
        weight = module.weight
        linear = module
    elif type(module) is nn.Embedding:
        weight = module.weight
        linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        linear.weight = weight
    else:
        raise NotImplementedError(
            f"{name} draft_lm_head_quantization={quantization!r} requires an "
            f"unquantized floating-point lm_head, got {type(module).__name__}"
        )

    if weight.ndim != 2 or not mx.issubdtype(weight.dtype, mx.floating):
        raise ValueError(
            f"{name} draft_lm_head_quantization={quantization!r} requires a 2-D "
            f"floating-point weight, got shape={weight.shape}, dtype={weight.dtype}"
        )
    if weight.shape[1] % group_size != 0:
        raise ValueError(
            f"{name} draft_lm_head_quantization={quantization!r} requires hidden size "
            f"divisible by {group_size}, got {weight.shape[1]}"
        )

    if mode == "nvfp4":
        amax = float(mx.max(mx.abs(weight.astype(mx.float32))).item())
        scale_val = amax / _NVFP4_TARGET_AMAX if amax > 0.0 else 1.0
        output_scale = mx.array(scale_val, dtype=mx.float32)
        scaled = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        scaled.weight = (weight.astype(mx.float32) / output_scale).astype(weight.dtype)
        if "bias" in linear:
            scaled.bias = linear.bias
        base = nn.QuantizedLinear.from_linear(
            scaled, group_size=group_size, bits=bits, mode=mode
        )
        quantized: nn.QuantizedLinear = _ScaledDraftQuantizedLinear(base, output_scale)
    else:
        quantized = nn.QuantizedLinear.from_linear(
            linear, group_size=group_size, bits=bits, mode=mode
        )
    mx.eval(quantized.parameters())
    return quantized
