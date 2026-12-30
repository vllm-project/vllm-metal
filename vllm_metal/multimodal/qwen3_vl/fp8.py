# SPDX-License-Identifier: Apache-2.0
"""Identify the Qwen FP8 shards used for disk KV caching."""

from __future__ import annotations

import json
from pathlib import Path

from vllm.logger import init_logger

from vllm_metal.utils import indexed_shard_names

logger = init_logger(__name__)


def vlm_shard_paths(model_path: Path) -> list[Path]:
    """Match the selected loader's fallback without relaxing shard path checks."""
    index = model_path / "model.safetensors.index.json"
    try:
        names = indexed_shard_names(index) if index.is_file() else []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("MLX-VLM ignored unreadable index %s: %s", index, exc)
        names = []

    shards = [model_path / name for name in names]
    shards = [path for path in shards if path.exists()]
    if shards:
        return shards

    return sorted(
        path
        for path in model_path.glob("*.safetensors")
        if not path.name.endswith("consolidated.safetensors")
    )
