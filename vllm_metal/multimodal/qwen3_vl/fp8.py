# SPDX-License-Identifier: Apache-2.0
"""Load Qwen block-FP8 vision checkpoints with the text runner's BF16 weights."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.compat import prepare_qwen35_weights
from vllm_metal.config import MultimodalMode
from vllm_metal.utils import indexed_shard_names

logger = init_logger(__name__)


def qwen_fp8_loader(
    hf_config: Any, *, mode: MultimodalMode
) -> Literal["mlx-lm", "mlx-vlm-bf16", "mlx-vlm-mxfp8"] | None:
    """Resolve the loader for the Qwen wrappers, including explicit user choices."""
    model_type = getattr(hf_config, "model_type", None)
    if model_type not in {"qwen3_5", "qwen3_5_moe", "qwen3_6", "qwen3_6_moe"}:
        return None
    quant = getattr(hf_config, "quantization_config", None)
    if quant is None:
        text_config = getattr(hf_config, "text_config", None)
        quant = getattr(text_config, "quantization_config", None)
    method = (
        quant.get("quant_method")
        if isinstance(quant, dict)
        else getattr(quant, "quant_method", None)
    )
    if method != "fp8":
        return None
    if mode == "text-only":
        return "mlx-lm"
    if mode == "multimodal-native":
        return "mlx-vlm-mxfp8"

    from mlx_vlm.fp8 import make_quantization_config

    if (
        isinstance(quant, dict)
        and model_type in {"qwen3_5", "qwen3_5_moe"}
        and quant.get("scale_key", "weight_scale_inv") == "weight_scale_inv"
        and make_quantization_config({"quantization_config": quant}) is not None
    ):
        return "mlx-vlm-bf16"
    return "mlx-lm"


def vlm_shard_paths(model_path: Path, *, native: bool) -> list[Path]:
    """Match the selected loader's fallback without relaxing shard path checks."""
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        try:
            names = indexed_shard_names(index)
        except (json.JSONDecodeError, OSError) as exc:
            if not native:
                raise
            logger.warning("MLX-VLM ignored unreadable index %s: %s", index, exc)
        else:
            shards = [model_path / name for name in names]
            # MLX-VLM 0.8.5 ignores missing files. Our BF16 loader requires
            # every declared shard, even when other weights are present.
            if native:
                shards = [path for path in shards if path.exists()]
            if shards:
                return shards
    return sorted(
        path
        for path in model_path.glob("*.safetensors")
        if not path.name.endswith("consolidated.safetensors")
    )


def _read_weights(shards: list[Path]) -> dict[str, mx.array]:
    weights: dict[str, mx.array] = {}
    for shard in shards:
        tensors = cast(dict[str, mx.array], mx.load(str(shard)))
        for name, value in tensors.items():
            # Both Qwen sanitizers discard the separate MTP draft weights.
            if "mtp." in name:
                continue
            if name in weights:
                raise ValueError(f"Duplicate weight {name!r} in {shard}")
            weights[name] = value

    for name, value in weights.items():
        if name.endswith(".weight_scale_inv") and not mx.issubdtype(
            value.dtype, mx.floating
        ):
            raise ValueError(f"Expected a floating-point FP8 scale for {name!r}")
        if value.dtype == mx.uint8 and not (
            name.endswith(".weight") and f"{name}_scale_inv" in weights
        ):
            raise ValueError(
                f"Missing weight_scale_inv or unsupported FP8 key {name!r}"
            )
    return weights


def load_qwen_block_fp8(
    model_path: Path, *, lazy: bool, config_overrides: Mapping[str, Any] | None = None
) -> tuple[Any, list[Path]]:
    """Bypass MLX-VLM's MXFP8 requantization until it supports BF16 restoration."""
    from mlx_vlm import utils as vlm

    shards = vlm_shard_paths(model_path, native=False)
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {model_path}")
    config = vlm.load_config(model_path)
    if config_overrides:
        config.update(config_overrides)
    arch, _ = vlm.get_model_and_args(config=config, model_path=model_path)
    model = arch.Model(arch.ModelConfig.from_dict(config))
    weights = prepare_qwen35_weights(
        _read_weights(shards),
        mx,
        num_experts=model.config.text_config.num_experts
        if config["model_type"] == "qwen3_5_moe"
        else 0,
    )
    weights = model.vision_tower.sanitize(model.sanitize(weights))
    # MLX-VLM 0.8.5 evaluates one layer at a time only with a progress observer.
    model = vlm.load_model_weights(
        model, config, weights, model_path, lazy=lazy, progress_callback=logger.debug
    )
    return model, shards
