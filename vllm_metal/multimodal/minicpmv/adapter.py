# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0 multimodal adapter for vLLM Metal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
import torch
from vllm.multimodal.inputs import MultiModalKwargsItem

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
from vllm_metal.multimodal.text_backbone import (
    resolve_backbone_embed_tokens,
    resolve_text_backbone,
)
from vllm_metal.tensor_bridge import torch_to_mlx

# Upstream's canvas position names -> the config.json keys that pin them.
_CANVAS_SPECIAL_ID_KEYS: dict[str, str] = {
    "im_start_id": "image_start_id",
    "im_end_id": "image_end_id",
    "slice_start_id": "slice_start_id",
    "slice_end_id": "slice_end_id",
    "newline_id": "newline_id",
}

# Patches per image token: two 2x2 merges in 16x mode, one in 4x mode.
_PATCHES_PER_TOKEN = {"16x": 16, "4x": 4}


@dataclass(frozen=True)
class MiniCPMVVisionEncodeResult:
    """Merged vision rows for one MiniCPM-V image, thumbnail first."""

    hidden_states: mx.array
    deepstack_visual_embeds: None = None


class MiniCPMVMultimodalAdapter:
    """Model-owned multimodal helpers for MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0.

    vLLM's processor cuts each image into a thumbnail plus slices; mlx-vlm's
    ``get_vision_embedding`` encodes and merges them.  The language model is
    mlx-vlm's Qwen3.5 (or Qwen3.5-MoE) text model.
    """

    forward_ready: bool = True

    requires_explicit_positions: bool = False
    """The Qwen3.5 language model applies RoPE from the paged context, as on
    the qwen3_vl path, so text-only batches keep the plain text path."""

    text_path_selective_logits_ok: bool = True
    """``text_model()`` is the very object the runner profiles for the
    split backbone/head path."""

    def __init__(
        self,
        *,
        model: Any,
        language_model: Any,
        embed_tokens_fn: Any,
        backbone: Any,
        patch_size: int,
        canvas_special_ids: dict[str, int] | None = None,
    ) -> None:
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        self._model = model
        self._language_model = language_model
        self._embed_tokens_fn = embed_tokens_fn
        self._backbone = backbone
        self._patch_size = patch_size
        # Upstream's get_mrope_input_positions reads these two from its
        # receiver; without canvas it returns sequential positions.
        self._uses_canvas_mrope = canvas_special_ids is not None
        self._canvas_special_ids = canvas_special_ids

    @classmethod
    def from_loaded_model(cls, model: Any, hf_config: Any) -> MiniCPMVMultimodalAdapter:
        """Create an adapter from an mlx-vlm MiniCPM-V / MiniCPM-OCR composite."""
        for part in ("vision_tower", "vit_merger", "merger", "language_model"):
            if getattr(model, part, None) is None:
                raise RuntimeError(
                    f"model.{part} missing; mlx_vlm version drift detected. "
                    "Expected the MiniCPM-V composite."
                )
        if not callable(getattr(model, "get_vision_embedding", None)):
            raise RuntimeError(
                "model.get_vision_embedding missing; mlx_vlm version drift detected."
            )
        language_model = model.language_model
        backbone = resolve_text_backbone(language_model, owner="mlx_vlm")
        if not callable(backbone):
            raise RuntimeError(
                "language_model.model is not callable; mlx_vlm version "
                "drift detected. Expected the Qwen3.5 text backbone."
            )
        return cls(
            model=model,
            language_model=language_model,
            embed_tokens_fn=resolve_backbone_embed_tokens(backbone, owner="mlx_vlm"),
            backbone=backbone,
            patch_size=int(model.config.vision_config.patch_size),
            canvas_special_ids=cls._canvas_special_ids_from(hf_config),
        )

    @staticmethod
    def _canvas_special_ids_from(hf_config: Any) -> dict[str, int] | None:
        """Structural token ids for 4.7's canvas positions; None without canvas.

        Upstream falls back to the tokenizer when config.json lacks them; the
        adapter has no tokenizer, so a canvas checkpoint must pin all five.
        """
        mrope_mode = getattr(hf_config, "mrope_mode", None)
        uses_canvas = bool(getattr(hf_config, "uses_mrope_canvas", False)) or (
            mrope_mode is not None and "canvas" in str(mrope_mode).lower()
        )
        if not uses_canvas:
            return None
        ids = {
            name: getattr(hf_config, key, None)
            for name, key in _CANVAS_SPECIAL_ID_KEYS.items()
        }
        missing = sorted(
            _CANVAS_SPECIAL_ID_KEYS[n] for n, v in ids.items() if v is None
        )
        if missing:
            raise ValueError(
                f"MiniCPM-V canvas positions need {missing} in the model config."
            )
        return {name: int(value) for name, value in ids.items()}

    def text_model(self) -> Any:
        return self._language_model

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        return self._embed_tokens_fn(input_ids)

    def encode_multimodal(
        self,
        features: list[MultiModalFeatureSpec],
    ) -> list[MiniCPMVVisionEncodeResult]:
        """Encode each image's thumbnail and slices into language-model rows."""
        outputs: list[MiniCPMVVisionEncodeResult] = []
        for feature in features:
            if feature.modality != "image":
                raise ValueError(
                    f"Feature {feature.identifier!r}: encode_multimodal only "
                    f"supports image features; got modality={feature.modality!r}."
                )
            data = self._require_data(feature)
            try:
                slices, tgt_sizes = self._slices(data)
                mode = self._downsample_mode(data)
            except ValueError as exc:
                raise ValueError(f"Feature {feature.identifier!r}: {exc}") from exc
            (rows,) = self._model.get_vision_embedding(
                [slices], [tgt_sizes], downsample_mode=mode
            )
            outputs.append(MiniCPMVVisionEncodeResult(hidden_states=rows))
        return outputs

    def _slices(self, data: MultiModalKwargsItem) -> tuple[list[mx.array], np.ndarray]:
        """Trim vLLM's padded slices to their patch-packed widths.

        vLLM pads every slice of an image to the widest one, giving
        ``(n_slices, 3, patch, max_width)``; the tower reads ``h * w`` patches
        per slice from ``tgt_sizes``.
        """
        pixel_values = self._as_mlx(data["pixel_values"].data)
        tgt_sizes = self._tgt_sizes(data)
        if pixel_values.ndim != 4 or tuple(pixel_values.shape[1:3]) != (
            3,
            self._patch_size,
        ):
            raise ValueError(
                "pixel_values must have shape (slices, 3, "
                f"{self._patch_size}, width); got {tuple(pixel_values.shape)}"
            )
        if pixel_values.shape[0] != tgt_sizes.shape[0]:
            raise ValueError(
                f"pixel_values has {pixel_values.shape[0]} slices but tgt_sizes "
                f"has {tgt_sizes.shape[0]}"
            )
        widths = tgt_sizes[:, 0] * tgt_sizes[:, 1] * self._patch_size
        if int(widths.max()) > pixel_values.shape[3]:
            raise ValueError(
                f"tgt_sizes {tgt_sizes.tolist()} exceed the pixel_values width "
                f"{pixel_values.shape[3]}"
            )
        slices = [pixel_values[i, :, :, : int(w)] for i, w in enumerate(widths)]
        return slices, tgt_sizes

    @staticmethod
    def _tgt_sizes(data: MultiModalKwargsItem) -> np.ndarray:
        value = data["tgt_sizes"].data
        if isinstance(value, torch.Tensor):
            value = value.cpu().numpy()
        tgt_sizes = np.asarray(value, dtype=np.int32)
        if tgt_sizes.ndim != 2 or tgt_sizes.shape[1] != 2 or len(tgt_sizes) == 0:
            raise ValueError(
                f"tgt_sizes must have shape (slices, 2); got {tgt_sizes.shape}"
            )
        if (tgt_sizes <= 0).any():
            raise ValueError(f"tgt_sizes must be positive; got {tgt_sizes.tolist()}")
        return tgt_sizes

    @staticmethod
    def _downsample_mode(data: MultiModalKwargsItem) -> str:
        """``16x`` runs the merger inside the encoder; vLLM sets the flag per image."""
        flag = data["use_vit_merger"].data
        values = flag.reshape(-1).tolist() if hasattr(flag, "reshape") else [flag]
        if len(values) != 1:
            raise ValueError(f"use_vit_merger must hold one flag; got {values}")
        return "16x" if bool(values[0]) else "4x"

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        """Return ``((3, 1, seq_len) int32 positions, mrope_position_delta)``.

        Delegates to upstream vLLM's MiniCPM-V 4.7 method: canvas positions
        for 4.7, sequential positions with delta 0 for 4.6 and OCR 1.0.
        """
        if not input_tokens:
            return mx.zeros((3, 1, 0), dtype=mx.int32), 0

        features = sorted(mm_features, key=lambda f: f.mm_position.offset)
        self._validate_features(features)

        from vllm.model_executor.models.minicpmv4_7 import (
            MiniCPMV4_7ForConditionalGeneration,
        )

        torch_positions, delta = (
            MiniCPMV4_7ForConditionalGeneration.get_mrope_input_positions(
                self, input_tokens, features
            )
        )
        if self._uses_canvas_mrope and features:
            sequential = torch.arange(len(input_tokens)).expand(3, -1)
            if torch.equal(torch_positions.to(sequential.dtype), sequential):
                # Upstream logs a warning and falls back to sequential
                # positions when the canvas inputs do not line up.
                raise RuntimeError(
                    "MiniCPM-V canvas positions fell back to sequential "
                    "positions; the image markers in the prompt do not match "
                    "tgt_sizes."
                )
        positions = mx.array(torch_positions.contiguous().numpy(), dtype=mx.int32)
        return positions[:, None, :], int(delta)

    def _validate_features(self, features: list[MultiModalFeatureSpec]) -> None:
        """Check each image's slice grids imply its placeholder's embed count."""
        for feature in features:
            if feature.modality == "video":
                raise NotImplementedError(
                    f"Feature {feature.identifier!r}: MiniCPM-V video input is "
                    "not yet supported."
                )
            if feature.modality != "image":
                raise ValueError(
                    f"Feature {feature.identifier!r}: Unsupported modality: "
                    f"{feature.modality}"
                )
            data = self._require_data(feature)
            try:
                tgt_sizes = self._tgt_sizes(data)
                per_token = _PATCHES_PER_TOKEN[self._downsample_mode(data)]
            except ValueError as exc:
                raise ValueError(f"Feature {feature.identifier!r}: {exc}") from exc
            patches = tgt_sizes[:, 0] * tgt_sizes[:, 1]
            if (patches % per_token).any():
                raise ValueError(
                    f"Feature {feature.identifier!r}: tgt_sizes "
                    f"{tgt_sizes.tolist()} are not divisible into "
                    f"{per_token}-patch tokens."
                )
            num_tokens = int((patches // per_token).sum())
            num_embeds = feature.mm_position.get_num_embeds()
            if num_tokens != num_embeds:
                raise ValueError(
                    f"Feature {feature.identifier!r}: tgt_sizes imply "
                    f"{num_tokens} image embeddings, got "
                    f"mm_position.get_num_embeds()={num_embeds}"
                )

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
        """Invoke the language model with runner-built embeds and positions."""
        del visual_pos_masks
        self._reject_deepstack(deepstack_visual_embeds)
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
        """:meth:`call_lm` without the output head: the backbone's final hidden states."""
        del visual_pos_masks
        self._reject_deepstack(deepstack_visual_embeds)
        return self._backbone(
            input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            position_ids=position_ids,
        )

    @staticmethod
    def _reject_deepstack(deepstack_visual_embeds: Any | None) -> None:
        if deepstack_visual_embeds is not None:
            raise RuntimeError("MiniCPM-V does not expose deepstack visual residuals.")

    @staticmethod
    def _require_data(feature: MultiModalFeatureSpec) -> MultiModalKwargsItem:
        if feature.data is None:
            raise ValueError(
                f"Feature {feature.identifier!r}: image feature data is required."
            )
        return feature.data

    @staticmethod
    def _as_mlx(value: Any) -> Any:
        # vLLM's multimodal cache hands the same tensors to every later request
        # with this image; copy so MLX never writes into the cached pixels.
        if isinstance(value, torch.Tensor):
            return torch_to_mlx(value, copy=True)
        return value
