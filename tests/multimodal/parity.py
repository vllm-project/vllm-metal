# SPDX-License-Identifier: Apache-2.0
"""Local checkpoints for vision parity tests."""

from pathlib import Path

import pytest


def local_checkpoint(model_id: str) -> Path:
    """Resolve the requested checkpoint offline when its test runs."""
    from huggingface_hub.errors import LocalEntryNotFoundError
    from mlx_vlm.utils import get_model_path

    try:
        path = get_model_path(model_id, local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip(f"Checkpoint unavailable locally. Run `hf download {model_id}`.")
    if not any(weight.is_file() for weight in path.glob("*.safetensors")):
        pytest.skip(f"No safetensors weights in {path}")
    return path
