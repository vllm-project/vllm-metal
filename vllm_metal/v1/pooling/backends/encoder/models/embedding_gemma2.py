# SPDX-License-Identifier: Apache-2.0
"""mlx-vlm EmbeddingGemma 2 integration for encoder pooling."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import mlx.core as mx
import torch
from mlx_vlm.models.embedding_gemma2 import Model, ModelConfig
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_metal.hub import DEFAULT_HUB_CACHE, HubCache
from vllm_metal.tensor_bridge import torch_to_mlx
from vllm_metal.v1.pooling.backends.encoder.models.adapter import MLXVLMEncoderAdapter
from vllm_metal.v1.pooling.backends.encoder.models.loading import (
    load_encoder_checkpoint,
)
from vllm_metal.v1.pooling.backends.encoder.runtime import (
    EncoderEmbeddingPooler,
    MetalEncoderPoolingBackend,
)
from vllm_metal.v1.pooling.contract import (
    EncoderPoolingOutput,
    EncoderPoolingRequest,
    LoadedEncoderBackend,
    PoolingCapabilities,
)
from vllm_metal.v1.pooling.validation import PoolingConfigView


def supports_embedding_gemma2_encoder(model_config: Any) -> bool:
    return model_config.hf_config.model_type == "embedding_gemma2"


class EmbeddingGemma2PoolingBackend(MetalEncoderPoolingBackend):
    capabilities = PoolingCapabilities(
        execution_kind="encoder",
        requires_paged_attention=False,
        uses_kv_cache=False,
        supports_chunked_requests=False,
        supports_multimodal=True,
    )

    def __init__(self, config: PoolingConfigView, model: Model) -> None:
        super().__init__(
            config,
            MLXVLMEncoderAdapter(model),
            EncoderEmbeddingPooler(config, supports_multimodal=True),
        )
        self._model = model
        self._media_cache: dict[str, mx.array] = {}

    @staticmethod
    def _tensor(value: Any) -> mx.array:
        if not isinstance(value, torch.Tensor):
            raise TypeError("EmbeddingGemma 2 expects processed media tensors.")
        return torch_to_mlx(value, copy=True)

    def _encode_feature(self, feature: MultiModalFeatureSpec) -> mx.array:
        if feature.data is None:
            raise ValueError(
                f"Missing data for multimodal feature {feature.identifier!r}."
            )
        data = feature.data
        if feature.modality == "image":
            result = self._model.get_image_features(
                self._tensor(data["pixel_values"].data),
                self._tensor(data["pixel_position_ids"].data),
            )
        elif feature.modality == "video":
            pixels = self._tensor(data["pixel_values_videos"].data)
            positions = self._tensor(data["pixel_position_ids_videos"].data)
            tower = self._model.vision_tower
            if tower is None:
                raise ValueError("Video inputs require a vision tower.")
            # Keep each call to half the tower's patch budget; evaluating each
            # chunk before continuing bounds activation memory for long videos.
            patch_budget_per_chunk = int(tower.max_patches) // 2
            frames_per_chunk = max(1, patch_budget_per_chunk // max(pixels.shape[1], 1))
            chunks = []
            for start in range(0, pixels.shape[0], frames_per_chunk):
                end = start + frames_per_chunk
                chunk = self._model.get_video_features(
                    pixels[start:end], positions[start:end]
                )
                mx.eval(chunk)
                chunks.append(chunk)
            result = mx.concatenate(chunks, axis=0)
        elif feature.modality == "audio":
            result = self._model.get_audio_features(
                self._tensor(data["input_features_padded"].data)[None],
                self._tensor(data["input_features_mask"].data)[None],
            )
            # The processor caps placeholders for audio longer than the model limit.
            result = result[: feature.mm_position.get_num_embeds()]
        else:
            raise ValueError(f"Unsupported multimodal feature {feature.modality!r}.")
        expected = feature.mm_position.get_num_embeds()
        if result.ndim != 2 or result.shape[0] != expected:
            raise ValueError(
                f"Feature {feature.identifier!r} produced shape {result.shape}; "
                f"expected {expected} embedding rows."
            )
        mx.eval(result)
        return result

    def pool_scheduler_output(
        self, scheduler_output: SchedulerOutput, model_config: object
    ) -> tuple[EncoderPoolingOutput, ...]:
        requests = self._requests_from_scheduler_output(scheduler_output, model_config)
        for identifier in scheduler_output.free_encoder_mm_hashes:
            self._media_cache.pop(identifier, None)
        requests_by_id = {request.req_id: request for request in requests}
        for req_id, indices in scheduler_output.scheduled_encoder_inputs.items():
            request = requests_by_id[req_id]
            for index in indices:
                feature = request.mm_features[index]
                if feature.identifier not in self._media_cache:
                    self._media_cache[feature.identifier] = self._encode_feature(
                        feature
                    )
        return tuple(
            EncoderPoolingOutput(request.req_id, self._pool_request(request))
            for request in requests
        )

    def _pool_request(self, request: EncoderPoolingRequest) -> torch.Tensor:
        if not request.mm_features:
            return super()._pool_request(request)
        ids = mx.array([request.token_ids], dtype=mx.int32)
        mask = mx.ones(ids.shape, dtype=mx.int32)
        config = self._model.config
        token_ids = {
            "image": config.image_token_id,
            "audio": config.audio_token_id,
            "video": config.video_token_id,
        }
        media_mask = (ids == config.image_token_id) | (ids == config.audio_token_id)
        media_mask = media_mask | (ids == config.video_token_id)
        text_ids = mx.where(media_mask, config.text_config.pad_token_id, ids)
        embeddings = self._model.language_model.embed_tokens(text_ids)
        embeddings *= mx.array(
            config.text_config.hidden_size**0.5, dtype=embeddings.dtype
        )
        for modality, token_id in token_ids.items():
            features = sorted(
                (f for f in request.mm_features if f.modality == modality),
                key=lambda f: f.mm_position.offset,
            )
            positions: list[int] = []
            rows = []
            for feature in features:
                position = feature.mm_position
                selected = (
                    [True] * position.length
                    if position.is_embed is None
                    else position.is_embed.tolist()
                )
                positions.extend(
                    position.offset + i
                    for i, is_embed in enumerate(selected)
                    if is_embed
                )
                if feature.identifier not in self._media_cache:
                    raise RuntimeError(
                        f"Encoder cache missing multimodal feature {feature.identifier!r}."
                    )
                rows.append(self._media_cache[feature.identifier])
            actual = [
                i for i, token in enumerate(request.token_ids) if token == token_id
            ]
            if positions != actual:
                raise ValueError(
                    f"{modality} placeholders do not match feature positions."
                )
            if rows:
                embeddings = self._scatter_features(
                    embeddings, ids, token_id, mx.concatenate(rows, axis=0)
                )
        if any(feature.modality not in token_ids for feature in request.mm_features):
            raise ValueError(
                "Unsupported multimodal feature in EmbeddingGemma 2 request."
            )
        hidden_states = self._model.language_model(embeddings, mask)
        return self._pooler.pool_one(hidden_states, request)

    @staticmethod
    def _scatter_features(
        embeddings: mx.array,
        input_ids: mx.array,
        token_id: int,
        features: mx.array,
    ) -> mx.array:
        mask = input_ids == token_id
        count = int(mask.sum().item())
        if count != features.shape[0]:
            raise ValueError(
                f"Media token count ({count}) does not match "
                f"feature count ({features.shape[0]})."
            )
        if count == 0:
            return embeddings
        indices = mx.maximum(mx.cumsum(mask.reshape(-1)) - 1, 0)
        aligned = features[indices].reshape(embeddings.shape)
        return mx.where(mask[..., None], aligned.astype(embeddings.dtype), embeddings)


def load_embedding_gemma2_backend(
    model_config: Any,
    hub: HubCache = DEFAULT_HUB_CACHE,
) -> LoadedEncoderBackend:
    config = model_config.hf_config.to_dict()
    if (
        model_config.quantization is not None
        or config.get("quantization") is not None
        or config.get("quantization_config") is not None
    ):
        raise NotImplementedError(
            "Metal EmbeddingGemma 2 encoder pooling does not support quantization yet."
        )

    pooling_config = PoolingConfigView(model_config)
    if pooling_config.is_text_only:
        config.update(vision_config=None, audio_config=None)
    args = ModelConfig.from_dict(config)
    model = Model(args)
    load_encoder_checkpoint(model, model_config, hub)

    encoder = MLXVLMEncoderAdapter(model)
    pooling_backend = (
        MetalEncoderPoolingBackend(pooling_config, encoder)
        if pooling_config.is_text_only
        else EmbeddingGemma2PoolingBackend(pooling_config, model)
    )
    return LoadedEncoderBackend(
        model=encoder,
        model_args=asdict(args.text_config),
        pooling_backend=pooling_backend,
    )
