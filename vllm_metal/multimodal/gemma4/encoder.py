# SPDX-License-Identifier: Apache-2.0
"""Shared Gemma 4 and EmbeddingGemma 2 multimodal tower encoding."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import torch
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem

from vllm_metal.tensor_bridge import torch_to_mlx


class Gemma4MediaEncoder:
    def __init__(
        self,
        towers: Any,
        *,
        pixel_dtype: mx.Dtype | None = None,
        trim_audio_padding: bool = False,
    ) -> None:
        self._towers = towers
        self._pixel_dtype = pixel_dtype
        self._trim_audio_padding = trim_audio_padding

    def validate_feature(
        self, feature: MultiModalFeatureSpec, *, require_data: bool
    ) -> None:
        supported: list[str] = []
        if self._towers.vision_tower is not None:
            supported.extend(("image", "video"))
        if self._towers.audio_tower is not None:
            supported.append("audio")
        if feature.modality not in supported:
            raise ValueError(
                f"Feature {feature.identifier!r}: Gemma 4 encoder supports "
                f"{', '.join(supported)} features on this checkpoint; got "
                f"modality={feature.modality!r}."
            )
        if require_data and feature.data is None:
            raise ValueError(
                f"Feature {feature.identifier!r}: feature.data is required for "
                f"{feature.modality} encoding."
            )

    def encode(self, feature: MultiModalFeatureSpec) -> mx.array:
        self.validate_feature(feature, require_data=True)
        assert feature.data is not None
        if feature.modality == "audio":
            projected = self._encode_audio(feature.data)
        elif feature.modality == "video":
            projected = self._encode_video(feature.data)
        else:
            projected = self._encode_image(feature.data)
        if projected.ndim == 3:
            projected = projected[0]
        expected = feature.mm_position.get_num_embeds()
        if feature.modality == "audio" and int(projected.shape[0]) > expected:
            # The processor caps placeholders for clips beyond the audio limit.
            projected = projected[:expected]
        if projected.ndim != 2 or int(projected.shape[0]) != expected:
            raise ValueError(
                f"Feature {feature.identifier!r}: {feature.modality} tower "
                f"produced {int(projected.shape[0])} rows for {expected} "
                "placeholder embeddings; the processor and the encoder "
                f"disagree on this {feature.modality}."
            )
        return projected

    def _encode_image(self, data: MultiModalKwargsItem) -> mx.array:
        pixels = self._as_mlx(data["pixel_values"].data)
        if self._pixel_dtype is not None:
            pixels = pixels.astype(self._pixel_dtype)
        positions = self._as_mlx(data["pixel_position_ids"].data)
        return self._towers.embed_vision(self._towers.vision_tower(pixels, positions))

    def _encode_video(self, data: MultiModalKwargsItem) -> mx.array:
        pixels = self._as_mlx(data["pixel_values_videos"].data)
        positions = self._as_mlx(data["pixel_position_ids_videos"].data)
        tower = self._towers.vision_tower
        frames, patches = int(pixels.shape[0]), int(pixels.shape[1])
        # Float32 video uses roughly twice the activation memory of a bf16
        # profiled image, so cap each evaluated chunk at half its patch budget.
        per_chunk = max(1, int(tower.max_patches) // (2 * max(patches, 1)))
        rows: list[mx.array] = []
        for start in range(0, frames, per_chunk):
            end = min(start + per_chunk, frames)
            chunk = self._towers.embed_vision(
                tower(pixels[start:end], positions[start:end])
            )
            mx.eval(chunk)
            rows.append(chunk[0] if chunk.ndim == 3 else chunk)
        return mx.concatenate(rows, axis=0)

    def _encode_audio(self, data: MultiModalKwargsItem) -> mx.array:
        mel = self._as_mlx(data["input_features_padded"].data)[None]
        valid = self._as_mlx(data["input_features_mask"].data).astype(mx.bool_)[None]
        encodings, padding = self._towers.audio_tower(mel, ~valid)
        projected = self._towers.embed_audio(encodings)
        if self._trim_audio_padding:
            return projected[0, : int((~padding[0]).sum().item())]
        return projected

    @staticmethod
    def _as_mlx(value: Any) -> mx.array:
        # Copies keep MLX buffer donation from mutating vLLM's cached inputs.
        if isinstance(value, torch.Tensor):
            return torch_to_mlx(value, copy=True)
        return mx.array(value)
