# SPDX-License-Identifier: Apache-2.0
"""Shared encoder checkpoint loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import torch

from vllm_metal.hub import HubCache
from vllm_metal.tensor_bridge import TORCH_TO_MLX_DTYPE, torch_to_mlx
from vllm_metal.utils import indexed_shard_names


def load_encoder_checkpoint(model: Any, model_config: Any, hub: HubCache) -> Path:
    """Load the encoder weights and return the resolved checkpoint directory."""
    target_dtype = TORCH_TO_MLX_DTYPE[model_config.dtype]
    model_path = encoder_model_path(model_config, hub)
    weights = model.sanitize(load_encoder_weights(model_path))
    weights = {
        name: value.astype(target_dtype)
        if mx.issubdtype(value.dtype, mx.floating)
        else value
        for name, value in weights.items()
    }
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model_path


def encoder_model_path(model_config: Any, hub: HubCache) -> Path:
    model_path = Path(model_config.model)
    if model_path.exists():
        return model_path
    snapshot = hub.snapshot(
        model_config.model,
        revision=model_config.revision,
        allow_patterns=["config.json", "sparse_linear.pt"],
    )
    # Hub snapshot directories are named for their resolved commit.
    return hub.weights(
        str(model_config.model),
        allow_patterns=["*.safetensors", "pytorch_model*.bin"],
        revision=snapshot.name,
    )


def load_encoder_weights(model_path: Path) -> dict[str, mx.array]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_files = []
        for shard in indexed_shard_names(index_path):
            if (
                shard.is_absolute()
                or ".." in shard.parts
                or shard.suffix != ".safetensors"
            ):
                raise ValueError(f"Invalid safetensors shard {shard} in {index_path}")
            weight_files.append(model_path / shard)
    else:
        weight_files = sorted(model_path.glob("model*.safetensors"))
        if not weight_files:
            weight_files = sorted(model_path.glob("*.safetensors"))
        if not weight_files:
            weight_files = sorted(model_path.glob("pytorch_model*.bin"))
    if not weight_files:
        raise FileNotFoundError(f"No supported encoder weights found in {model_path}.")

    weights: dict[str, mx.array] = {}
    for weight_file in weight_files:
        weights.update(load_encoder_weight_file(weight_file))
    return weights


def load_encoder_weight_file(weight_file: Path) -> dict[str, mx.array]:
    if weight_file.suffix in (".bin", ".pt"):
        state_dict = torch.load(weight_file, map_location="cpu", weights_only=True)
        return {
            name: torch_to_mlx(value)
            for name, value in state_dict.items()
            if isinstance(value, torch.Tensor)
        }
    return cast(dict[str, mx.array], mx.load(str(weight_file)))
