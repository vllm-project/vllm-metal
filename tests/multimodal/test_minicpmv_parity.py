# SPDX-License-Identifier: Apache-2.0
"""End-to-end parity: the MiniCPM-V adapter path vs ``mlx_vlm.Model.__call__``.

Marked ``slow`` — opt in with ``pytest -m slow``.  Skips when the model is
not pre-pulled into the HF cache; pre-pull locally with::

    hf download openbmb/MiniCPM-V-4.7-1B

Override via ``MINICPMV_PARITY_MODEL`` env var.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
from PIL import Image
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.minicpmv import MiniCPMVMultimodalAdapter

MODEL_ID = os.environ.get("MINICPMV_PARITY_MODEL", "openbmb/MiniCPM-V-4.7-1B")


def _model_in_cache(model_id: str) -> bool:
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        info = scan_cache_dir()
    except CacheNotFound:
        return False
    for repo in info.repos:
        if repo.repo_id != model_id:
            continue
        for rev in repo.revisions:
            if rev.size_on_disk > 100 * 1024 * 1024:
                return True
    return False


if not _model_in_cache(MODEL_ID):
    pytest.skip(
        f"{MODEL_ID} not in HF cache; pre-pull with `hf download {MODEL_ID}`",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def loaded():
    from mlx_vlm import load
    from transformers import AutoConfig

    model, processor = load(MODEL_ID)
    return model, processor, AutoConfig.from_pretrained(MODEL_ID)


def _image_inputs(model, processor) -> dict[str, Any]:
    """'describe the image' + one deterministic wide image, so it is sliced."""
    from mlx_vlm.prompt_utils import apply_chat_template

    rng = np.random.default_rng(0)
    image = Image.fromarray((rng.random((480, 900, 3)) * 255).astype(np.uint8))
    prompt = apply_chat_template(
        processor, model.config, "describe the image", num_images=1
    )
    return processor(text=[prompt], images=[image], return_tensors="np")


def _vllm_feature(
    inputs: dict[str, Any], is_image: np.ndarray, mode: str
) -> MultiModalFeatureSpec:
    """Pack mlx-vlm's slices the way vLLM's processor delivers them.

    vLLM zero-pads every slice of an image to the widest one:
    ``(slices, 3, patch, max_width)``.
    """
    slices = [np.asarray(s) for s in inputs["pixel_values"][0]]
    width = max(s.shape[-1] for s in slices)
    pixels = np.zeros((len(slices), *slices[0].shape[:2], width), dtype=np.float32)
    for i, s in enumerate(slices):
        pixels[i, :, :, : s.shape[-1]] = s
    use_vit_merger = mode != "4x"

    config = MultiModalFieldConfig.batched("image")
    elems = {
        "pixel_values": torch.from_numpy(pixels)[None],
        "tgt_sizes": torch.from_numpy(np.asarray(inputs["tgt_sizes"][0]))[None],
        "use_vit_merger": torch.tensor([[use_vit_merger]]),
    }
    data = MultiModalKwargsItem(
        {key: config.build_elems(key, value)[0] for key, value in elems.items()}
    )
    image_rows = np.where(is_image)[0]
    start, end = int(image_rows[0]), int(image_rows[-1]) + 1
    return MultiModalFeatureSpec(
        data=data,
        modality="image",
        identifier="img-0",
        mm_position=PlaceholderRange(
            offset=start,
            length=end - start,
            is_embed=torch.from_numpy(is_image[start:end].copy()),
        ),
    )


def _mlx_vlm_kwargs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: mx.array(value) if isinstance(value, np.ndarray) else value
        for key, value in inputs.items()
        if key not in ("input_ids", "attention_mask")
    }


@pytest.fixture(scope="module")
def case(loaded) -> dict[str, Any]:
    model, processor, hf_config = loaded
    inputs = _image_inputs(model, processor)
    ids = np.asarray(inputs["input_ids"])[0]
    is_image = ids == int(hf_config.image_token_id)
    # mlx-vlm's 4.6 processor leaves the mode to the model config.
    mode = inputs.get("downsample_mode", model.config.downsample_mode)
    return {
        "model": model,
        "inputs": inputs,
        "ids": ids,
        "mode": mode,
        "feature": _vllm_feature(inputs, is_image, mode),
        "adapter": MiniCPMVMultimodalAdapter.from_loaded_model(model, hf_config),
    }


@pytest.mark.slow
def test_padded_vllm_slices_encode_to_mlx_vlm_rows(case) -> None:
    """Trimming vLLM's padded slices feeds the tower exactly mlx-vlm's slices."""
    model, inputs = case["model"], case["inputs"]

    [encoded] = case["adapter"].encode_multimodal([case["feature"]])
    [expected] = model.get_vision_embedding(
        inputs["pixel_values"],
        inputs["tgt_sizes"],
        downsample_mode=case["mode"],
    )

    assert encoded.hidden_states.shape == expected.shape
    assert float(mx.max(mx.abs(encoded.hidden_states - expected)).item()) <= 1e-3


@pytest.mark.slow
def test_positions_and_call_lm_match_mlx_vlm_forward(case) -> None:
    """Given mlx-vlm's merged embeddings, the adapter reproduces its forward.

    mlx-vlm adds the vision rows as a bf16 delta (``x + (rows - x)``) where
    vLLM writes them, so the merge itself differs by one bf16 step per value;
    feeding both paths mlx-vlm's embeddings isolates positions and ``call_lm``.
    """
    model, inputs, adapter = case["model"], case["inputs"], case["adapter"]
    input_ids = mx.array(inputs["input_ids"])
    kwargs = _mlx_vlm_kwargs(inputs)

    reference: Any = model(input_ids, **kwargs)
    reference_logits = getattr(reference, "logits", reference)
    mx.eval(reference_logits)
    # mlx-vlm's positions from that forward; on 4.7 the adapter's come from
    # vLLM's canvas M-RoPE, an independent implementation of mlx-vlm's
    # CanvasRoPE.
    reference_positions = model.language_model._position_ids
    reference_delta = int(model.language_model._rope_deltas.reshape(-1)[0].item())
    pixel_values = kwargs.pop("pixel_values")
    embeds = model.get_input_embeddings(input_ids, pixel_values, **kwargs).inputs_embeds

    positions, delta = adapter.get_mrope_input_positions(
        case["ids"].tolist(), [case["feature"]]
    )
    out: Any = adapter.call_lm(input_ids, embeds, None, positions)
    logits = getattr(out, "logits", out)
    mx.eval(logits)

    assert mx.array_equal(positions, reference_positions.astype(positions.dtype)).item()
    assert delta == reference_delta
    assert float(mx.max(mx.abs(logits - reference_logits)).item()) <= 1e-3
