# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0 multimodal adapter for vLLM Metal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
from vllm_metal.multimodal.text_backbone import (
    resolve_backbone_embed_tokens,
    resolve_text_backbone,
)
from vllm_metal.tensor_bridge import torch_to_mlx

# Upstream's canvas M-RoPE token names -> the config.json keys that pin them.
_CANVAS_ID_KEYS = {
    "im_start_id": "image_start_id",
    "im_end_id": "image_end_id",
    "slice_start_id": "slice_start_id",
    "slice_end_id": "slice_end_id",
    "newline_id": "newline_id",
}


@dataclass(frozen=True)
class MiniCPMVVisionEncodeResult:
    """Merged vision rows for one image, thumbnail first."""

    hidden_states: mx.array
    deepstack_visual_embeds: None = None


class MiniCPMVMultimodalAdapter:
    """MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0 on mlx-vlm's modules.

    vLLM's processor cuts each image into a thumbnail plus slices, mlx-vlm's
    ``get_vision_embedding`` encodes and merges them, and the language model is
    mlx-vlm's Qwen3.5 text model, called as on the ``qwen3_vl`` path.
    """

    forward_ready = True
    requires_explicit_positions = False
    text_path_selective_logits_ok = True

    def __init__(self, model: Any, hf_config: Any) -> None:
        self._model = model
        self._language_model = model.language_model
        self._backbone = resolve_text_backbone(self._language_model, owner="mlx_vlm")
        self._embed_tokens = resolve_backbone_embed_tokens(
            self._backbone, owner="mlx_vlm"
        )
        self._patch_size = int(model.config.vision_config.patch_size)
        # Upstream's get_mrope_input_positions reads these two from its
        # receiver. Released 4.7 checkpoints pin the canvas ids in config.json.
        mrope_mode = str(getattr(hf_config, "mrope_mode", None) or "")
        self._uses_canvas_mrope = (
            bool(getattr(hf_config, "uses_mrope_canvas", False))
            or "canvas" in mrope_mode.lower()
        )
        self._canvas_special_ids = (
            {
                name: int(getattr(hf_config, key))
                for name, key in _CANVAS_ID_KEYS.items()
            }
            if self._uses_canvas_mrope
            else None
        )

    def text_model(self) -> Any:
        return self._language_model

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        return self._embed_tokens(input_ids)

    def encode_multimodal(
        self, features: list[MultiModalFeatureSpec]
    ) -> list[MiniCPMVVisionEncodeResult]:
        outputs = []
        for feature in features:
            data = feature.data
            # vLLM's multimodal cache hands these tensors to every later request
            # with this image; copy so MLX never writes into the cached pixels.
            pixel_values = torch_to_mlx(data["pixel_values"].data, copy=True)
            tgt_sizes = np.asarray(data["tgt_sizes"].data, dtype=np.int32)
            # vLLM pads every slice to the widest one; the tower reads h * w
            # patches per slice.
            widths = tgt_sizes[:, 0] * tgt_sizes[:, 1] * self._patch_size
            slices = [
                pixel_values[i, :, :, :width] for i, width in enumerate(widths.tolist())
            ]
            mode = "16x" if bool(data["use_vit_merger"].data) else "4x"
            (rows,) = self._model.get_vision_embedding(
                [slices], [tgt_sizes], downsample_mode=mode
            )
            outputs.append(MiniCPMVVisionEncodeResult(hidden_states=rows))
        return outputs

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[mx.array, int]:
        """Upstream's positions: canvas M-RoPE on 4.7, sequential on 4.6 and OCR."""
        from vllm.model_executor.models.minicpmv4_7 import (
            MiniCPMV4_7ForConditionalGeneration,
        )

        torch_positions, delta = (
            MiniCPMV4_7ForConditionalGeneration.get_mrope_input_positions(
                self, input_tokens, mm_features
            )
        )
        positions = mx.array(torch_positions.contiguous().numpy(), dtype=mx.int32)
        return positions[:, None, :], int(delta)

    def call_lm(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> Any:
        del visual_pos_masks, deepstack_visual_embeds  # MiniCPM-V has no DeepStack.
        return self._language_model(
            input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            position_ids=position_ids,
        )

    def call_lm_hidden_states(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> mx.array:
        del visual_pos_masks, deepstack_visual_embeds
        return self._backbone(
            input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            position_ids=position_ids,
        )
