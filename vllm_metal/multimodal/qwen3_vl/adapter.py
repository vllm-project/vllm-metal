# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL multimodal adapter for vLLM Metal."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, NamedTuple

import mlx.core as mx
import numpy as np
import torch
from vllm.model_executor.models.utils import WeightsMapper
from vllm.multimodal.inputs import MultiModalKwargsItem, PlaceholderRange
from vllm.multimodal.video_prune import evs, vidcom2

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
from vllm_metal.multimodal.text_backbone import (
    resolve_backbone_embed_tokens,
    resolve_text_backbone,
)
from vllm_metal.tensor_bridge import torch_to_mlx
from vllm_metal.v1.lora.model_manager import EncoderLoRATarget


@dataclass(frozen=True)
class Qwen3VLVisionEncodeResult:
    """Vision tower output for one Qwen3-VL multimodal feature."""

    hidden_states: mx.array
    deepstack_visual_embeds: Sequence[mx.array] | None
    mrope_positions: mx.array | None = None
    """``(3, placeholder_len)`` M-RoPE positions of a pruned video, counted
    from its placeholder's first token; ``None`` keeps the positions of
    :meth:`Qwen3VLMultimodalAdapter.get_mrope_input_positions`."""


_PRUNING_METHODS = {"evs": evs, "vidcom2": vidcom2}


@dataclass(frozen=True)
class Qwen3VLVideoPruning:
    """Video token pruning settings from ``--video-pruning-rate``."""

    method: str
    rate: float
    tokenizer: Any
    """Tokenizes the per-frame timestamps that delimit the kept rows."""

    def __post_init__(self) -> None:
        if self.method not in _PRUNING_METHODS:
            raise ValueError(
                f"Unknown video pruning method {self.method!r}; expected one of "
                f"{sorted(_PRUNING_METHODS)}."
            )
        if self.tokenizer is None:
            raise ValueError(
                "Video token pruning needs the tokenizer to lay out each "
                "frame's timestamp tokens; it is unavailable with "
                "--skip-tokenizer-init."
            )

    @classmethod
    def from_model_config(cls, model_config: Any) -> Qwen3VLVideoPruning | None:
        multimodal_config = getattr(model_config, "multimodal_config", None)
        if multimodal_config is None:
            return None
        spec = multimodal_config.get_video_pruning_spec()
        if spec is None:
            return None
        from vllm.tokenizers import cached_tokenizer_from_config

        method, rate = spec
        return cls(
            method=method,
            rate=rate,
            tokenizer=cached_tokenizer_from_config(model_config),
        )

    def retained_tokens(self, tokens_per_frame: int, num_frames: int) -> int:
        """Video tokens kept per video; vLLM sizes the placeholder with it."""
        return _PRUNING_METHODS[self.method].compute_retained_tokens_count(
            tokens_per_frame=tokens_per_frame, num_frames=num_frames, q=self.rate
        )

    def retention_mask(
        self, embeds: torch.Tensor, grid_thw: tuple[int, int, int], merge_size: int
    ) -> np.ndarray:
        mask = _PRUNING_METHODS[self.method].compute_retention_mask(
            embeds, grid_thw, spatial_merge_size=merge_size, q=self.rate
        )
        return mask.cpu().numpy()


class _VisionTokenIds(NamedTuple):
    """Token ids that delimit each video frame in a Qwen3-VL prompt."""

    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int


# Feature keys for each modality the vision tower encodes.
_PIXEL_KEYS = {
    "image": ("pixel_values", "image_grid_thw"),
    "video": ("pixel_values_videos", "video_grid_thw"),
}


class Qwen3VLMultimodalAdapter:
    """Model-owned multimodal helpers for the Qwen3-VL execution path."""

    forward_ready: bool = True
    """Runner gate for the multimodal forward path; False forces the runner
    to reject mm requests rather than invoke an incomplete adapter."""

    requires_explicit_positions: bool = False
    """Qwen3-VL attention applies RoPE from the paged context
    (``apply_packed_rope`` + ``ctx.offsets``), so text-only batches are
    safe on the plain text path."""

    supports_video_pruning: ClassVar[Literal[True]] = True
    """Serves ``--video-pruning-rate`` (``SupportsVideoPruning``)."""

    text_path_selective_logits_ok: bool = True
    """``text_model()`` is the very object the runner profiles for the
    split backbone/head path."""

    _SUPPORTED_EMBEDS_KWARGS: tuple[str, ...] = (
        "inputs_embeds",
        "input_embeddings",
    )

    _DEEPSTACK_KWARGS: tuple[str, ...] = (
        "visual_pos_masks",
        "deepstack_visual_embeds",
    )

    def __init__(
        self,
        *,
        spatial_merge_size: int,
        vision_tower: Any | None = None,
        language_model: Any | None = None,
        embeds_kwarg: str | None = None,
        embed_tokens_fn: Callable[[Any], Any] | None = None,
        supports_deepstack: bool = False,
        backbone: Any | None = None,
        backbone_embeds_kwarg: str | None = None,
        vision_token_ids: _VisionTokenIds | None = None,
        video_pruning: Qwen3VLVideoPruning | None = None,
    ) -> None:
        if spatial_merge_size <= 0:
            raise ValueError(
                f"spatial_merge_size must be positive, got {spatial_merge_size}"
            )
        self._spatial_merge_size = spatial_merge_size
        self._vision_tower = vision_tower
        self._language_model = language_model
        self._embeds_kwarg = embeds_kwarg
        self._embed_tokens_fn = embed_tokens_fn
        self._supports_deepstack = supports_deepstack
        self._backbone = backbone
        self._backbone_embeds_kwarg = backbone_embeds_kwarg
        self._vision_token_ids = vision_token_ids
        self._video_pruning = video_pruning

    # HF checkpoint names -> the module names the runner wraps for LoRA: the
    # language model's own tree, and the vision tower under ``visual.``.
    lora_weights_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.": "model.",
        }
    )

    def text_model(self) -> Any:
        """Return the loaded Qwen3-VL language model."""
        return self._language_model

    def lora_encoder_target(self) -> EncoderLoRATarget:
        """Expose the vision tower and merger to tower/connector LoRA."""
        if self._vision_tower is None:
            raise RuntimeError("vision_tower not loaded; cannot attach LoRA to it.")
        return EncoderLoRATarget(module=self._vision_tower, prefix="visual.")

    @classmethod
    def from_loaded_model(
        cls,
        model: Any,
        hf_config: Any,
        *,
        model_config: Any | None = None,
    ) -> Qwen3VLMultimodalAdapter:
        """Create an adapter from an mlx-vlm Qwen3-VL/Qwen3.5 composite.

        Video token ids come from vLLM's ``hf_config``: mlx-vlm's config
        defaults for them differ from some checkpoints'.  Video pruning
        settings come from vLLM's ``model_config``, when given.
        """
        vision_tower = model.vision_tower
        language_model = model.language_model
        spatial_merge_size = int(model.config.vision_config.spatial_merge_size)
        embeds_kwarg = cls._detect_embeds_kwarg(language_model)
        backbone = resolve_text_backbone(language_model, owner="mlx_vlm")
        if not callable(backbone):
            raise RuntimeError(
                "language_model.model is not callable; mlx_vlm version "
                "drift detected.  Expected the headless Qwen3-VL backbone."
            )
        embed_tokens_fn = cls._resolve_embed_tokens(language_model)
        backbone_embeds_kwarg = cls._detect_embeds_kwarg(backbone)
        supports_deepstack = cls._detect_deepstack_kwargs(language_model)
        return cls(
            spatial_merge_size=spatial_merge_size,
            vision_tower=vision_tower,
            language_model=language_model,
            embeds_kwarg=embeds_kwarg,
            embed_tokens_fn=embed_tokens_fn,
            supports_deepstack=supports_deepstack,
            backbone=backbone,
            backbone_embeds_kwarg=backbone_embeds_kwarg,
            vision_token_ids=_VisionTokenIds(
                video_token_id=int(hf_config.video_token_id),
                vision_start_token_id=int(hf_config.vision_start_token_id),
                vision_end_token_id=int(hf_config.vision_end_token_id),
            ),
            video_pruning=Qwen3VLVideoPruning.from_model_config(model_config),
        )

    @classmethod
    def _resolve_embed_tokens(cls, language_model: Any) -> Callable[[Any], Any]:
        """Return a callable for ``language_model.model.embed_tokens`` or raise."""
        return resolve_backbone_embed_tokens(
            resolve_text_backbone(language_model, owner="mlx_vlm"), owner="mlx_vlm"
        )

    @classmethod
    def _detect_embeds_kwarg(cls, language_model: Any) -> str:
        """Return the embeds keyword accepted by ``language_model.__call__``.

        Sniffing at load time turns a rename (``inputs_embeds`` →
        ``input_embeddings``) into a clear init-time error rather than
        silently wrong attention.
        """
        try:
            sig = inspect.signature(language_model.__call__)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot inspect language_model.__call__ signature: {exc}"
            ) from exc
        params = set(sig.parameters)
        for candidate in cls._SUPPORTED_EMBEDS_KWARGS:
            if candidate in params:
                return candidate
        raise RuntimeError(
            "The sniffed callable accepts none of "
            f"{cls._SUPPORTED_EMBEDS_KWARGS}; mlx_vlm version drift detected. "
            f"Got parameters: {sorted(params)}"
        )

    @classmethod
    def _detect_deepstack_kwargs(cls, language_model: Any) -> bool:
        """Return True iff the LM declares both deepstack params explicitly.

        Only the explicit form counts; a LM with just ``**kwargs`` would
        silently absorb the arrays without injecting deepstack residuals.
        """
        try:
            sig = inspect.signature(language_model.__call__)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot inspect language_model.__call__ signature: {exc}"
            ) from exc
        explicit = {
            name
            for name, param in sig.parameters.items()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        return all(kw in explicit for kw in cls._DEEPSTACK_KWARGS)

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        """Return the language model's input embeddings for ``input_ids``.

        Construct via :meth:`from_loaded_model` so the embedding is checked
        at load time; manually built instances must pass ``embed_tokens_fn``.
        """
        if self._embed_tokens_fn is None:
            raise RuntimeError(
                "embed_tokens_fn not resolved; construct via "
                "Qwen3VLMultimodalAdapter.from_loaded_model so the language "
                "model embedding path is sniffed at load time."
            )
        return self._embed_tokens_fn(input_ids)

    def encode_multimodal(
        self,
        features: list[MultiModalFeatureSpec],
    ) -> list[Qwen3VLVisionEncodeResult]:
        """Run the vision tower per feature; return one result per feature.

        Calls ``vision_tower`` directly rather than ``mlx_vlm.Model.__call__``
        so the LM is not re-entered through the top-level VLM dispatch.
        ``deepstack_visual_embeds`` may be ``None`` when the tower does not
        expose per-layer residuals.
        """
        if self._vision_tower is None:
            raise RuntimeError(
                "vision_tower not loaded; encode_multimodal unavailable. "
                "Construct via Qwen3VLMultimodalAdapter.from_loaded_model."
            )

        # Match the cast that mlx_vlm.Model.get_input_embeddings performs
        # before invoking the tower: vLLM's multimodal pipeline supplies
        # pixel_values in fp32, but the loaded MLX vision tower may carry
        # fp16/bf16 weights, so we align dtypes once per encode batch.
        target_dtype = self._vision_tower.patch_embed.proj.weight.dtype

        outputs: list[Qwen3VLVisionEncodeResult] = []
        for feature in features:
            keys = _PIXEL_KEYS.get(feature.modality)
            if keys is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: encode_multimodal only "
                    "supports image and video features; got "
                    f"modality={feature.modality!r}."
                )
            pixel_key, grid_key = keys
            if feature.data is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: feature.data is required "
                    "for vision encoding."
                )

            pixel_values = self._as_mlx(
                self._feature_value(feature.data, pixel_key)
            ).astype(target_dtype)
            # vLLM delivers per-feature grid_thw as a 1D ``(3,)`` row, but
            # the mlx_vlm vision tower indexes ``grid_thw[i, 1:]`` and reads
            # ``grid_thw.shape[0]``; reshape back to ``(1, 3)``.
            grid_thw = self._as_mlx(
                self._feature_value(feature.data, grid_key)
            ).reshape(1, 3)

            hidden_states, deepstack_visual_embeds = self._vision_tower(
                pixel_values,
                grid_thw,
            )
            result = Qwen3VLVisionEncodeResult(
                hidden_states=hidden_states,
                deepstack_visual_embeds=deepstack_visual_embeds,
            )
            if feature.modality == "video" and self._video_pruning is not None:
                result = self._prune_video(feature, result)
            outputs.append(result)

        return outputs

    def _prune_video(
        self,
        feature: MultiModalFeatureSpec,
        encoded: Qwen3VLVisionEncodeResult,
    ) -> Qwen3VLVisionEncodeResult:
        """Keep the rows vLLM's video pruning keeps, laid out like vLLM's model.

        vLLM's processor sizes the placeholder for the kept rows but puts them
        all in the first frame, and marks every placeholder token as an
        embedding.  Like vLLM's Qwen3-VL ``embed_multimodal``, the result
        covers the whole placeholder: each frame's timestamp and delimiter
        embeddings around that frame's kept rows, deepstack residuals that are
        zero off the video rows, and the unpruned positions of what is kept.
        """
        pruning = self._video_pruning
        ids = self._vision_token_ids
        assert pruning is not None
        if ids is None:
            raise NotImplementedError(
                f"Feature {feature.identifier!r}: video needs the model's "
                "frame token ids; construct the adapter with from_loaded_model."
            )
        assert feature.data is not None
        t, h, w = self._grid_thw(feature.data, "video_grid_thw")
        merge = self._spatial_merge_size
        rows_per_frame = (h // merge) * (w // merge)

        hidden_states = encoded.hidden_states
        deepstack_layers = list(encoded.deepstack_visual_embeds or ())
        # vLLM's vision tower returns the deepstack features concatenated after
        # the merger output, and scores frame similarity on all of it.
        scored = (
            mx.concatenate([hidden_states, *deepstack_layers], axis=-1)
            if deepstack_layers
            else hidden_states
        )
        keep = pruning.retention_mask(
            torch.from_numpy(np.array(scored.astype(mx.float32))), (t, h, w), merge
        )
        timestamps = self._feature_value(feature.data, "timestamps")
        # The pruned layout is the unpruned one without the dropped rows.
        full_ids = self._video_token_layout([rows_per_frame] * t, timestamps)
        kept_tokens = np.asarray(full_ids) != ids.video_token_id
        kept_tokens[~kept_tokens] = keep
        token_ids = np.asarray(full_ids)[kept_tokens].tolist()
        if len(token_ids) != feature.mm_position.length:
            raise ValueError(
                f"Feature {feature.identifier!r}: pruned video lays out "
                f"{len(token_ids)} tokens, but its placeholder holds "
                f"{feature.mm_position.length}."
            )

        is_video = np.asarray(token_ids) == ids.video_token_id
        video_slots = mx.array(np.flatnonzero(is_video))
        kept_rows = mx.array(np.flatnonzero(keep))

        embeds = self._embed_marker_tokens(mx.array(token_ids)[None])[0]
        embeds[video_slots] = hidden_states[kept_rows].astype(embeds.dtype)

        deepstack = None
        if encoded.deepstack_visual_embeds is not None:
            deepstack = []
            for layer in encoded.deepstack_visual_embeds:
                residual = mx.zeros((len(token_ids), layer.shape[-1]), layer.dtype)
                residual[video_slots] = layer[kept_rows]
                deepstack.append(residual)

        # Unpruned positions of the full layout, minus the dropped rows.
        full_positions, _ = self._qwen3_vl_cls()._get_mrope_input_positions(
            input_tokens=full_ids,
            mm_features=[
                MultiModalFeatureSpec(
                    data=feature.data,
                    modality="video",
                    identifier=feature.identifier,
                    mm_position=PlaceholderRange(offset=0, length=len(full_ids)),
                )
            ],
            config=self._mrope_config(),
        )
        positions = full_positions.numpy()[:, kept_tokens]

        return Qwen3VLVisionEncodeResult(
            hidden_states=embeds,
            deepstack_visual_embeds=deepstack,
            mrope_positions=mx.array(positions, dtype=mx.int32),
        )

    def _embed_marker_tokens(self, input_ids: mx.array) -> mx.array:
        """Embed a pruned video's timestamp and delimiter tokens.

        The result is cached per video and reused across requests and steps,
        so it must not depend on any request's LoRA: with ``--enable-lora``
        the embedding's LoRA routing still holds the previous step's tokens
        while encoders run.  Use the base embedding under the LoRA wrapper.
        """
        from vllm_metal.v1.lora.layers import MLXEmbeddingWithLoRA

        layer = getattr(self._backbone, "embed_tokens", None)
        if isinstance(layer, MLXEmbeddingWithLoRA):
            return layer.base_layer(input_ids)
        return self.embed_tokens(input_ids)

    def _video_token_layout(
        self,
        tokens_per_frame: list[int],
        timestamps: Sequence[float] | torch.Tensor,
    ) -> list[int]:
        """Token ids vLLM's Qwen3-VL processor emits for one video."""
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

        pruning = self._video_pruning
        ids = self._vision_token_ids
        assert pruning is not None and ids is not None
        return Qwen3VLMultiModalProcessor.get_video_repl(
            tokens_per_frame=tokens_per_frame,
            timestamps=timestamps,
            tokenizer=pruning.tokenizer,
            vision_start_token_id=ids.vision_start_token_id,
            vision_end_token_id=ids.vision_end_token_id,
            video_token_id=ids.video_token_id,
        ).full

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
        """Invoke ``language_model`` with runner-built embeds and positions.

        Calls ``language_model`` directly rather than through the top-level
        ``mlx_vlm.Model.__call__``.  Deepstack kwargs are forwarded when
        the LM declares both as explicit parameters.  Receiving non-None
        ``deepstack_visual_embeds`` on a LM without those parameters is a
        mlx-vlm signature mismatch and raises rather than silently running
        with incomplete vision residuals.
        """
        if self._language_model is None:
            raise RuntimeError(
                "language_model not loaded; call_lm unavailable. "
                "Construct via Qwen3VLMultimodalAdapter.from_loaded_model."
            )
        if self._embeds_kwarg is None:
            raise RuntimeError(
                "embeds_kwarg not detected; construct via "
                "Qwen3VLMultimodalAdapter.from_loaded_model so the language "
                "model signature is sniffed at load time."
            )
        return self._language_model(
            input_ids,
            cache=cache,
            position_ids=position_ids,
            **{self._embeds_kwarg: inputs_embeds},
            **self._deepstack_kwargs(visual_pos_masks, deepstack_visual_embeds),
        )

    def _deepstack_kwargs(
        self,
        visual_pos_masks: Any | None,
        deepstack_visual_embeds: Any | None,
    ) -> dict[str, Any]:
        """Deepstack kwargs for the LM call, gated on the sniffed signature."""
        if self._supports_deepstack:
            return {
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
            }
        if deepstack_visual_embeds is not None:
            raise RuntimeError(
                "deepstack_visual_embeds were produced by the vision tower "
                "but language_model.__call__ does not declare "
                f"{self._DEEPSTACK_KWARGS} as explicit parameters; mlx-vlm "
                "signature mismatch.  Refusing to drop deepstack residuals "
                "silently."
            )
        return {}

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
        """:meth:`call_lm` without the output head: the backbone's final hidden states.

        ``language_model.__call__`` forwards the runner-built ``position_ids``
        to ``language_model.model`` unchanged, so calling the backbone
        directly skips only the ``lm_head`` projection.
        """
        if (
            self._backbone is None
            or not callable(self._backbone)
            or self._backbone_embeds_kwarg is None
        ):
            raise RuntimeError(
                "backbone not resolved; call_lm_hidden_states unavailable. "
                "Construct via Qwen3VLMultimodalAdapter.from_loaded_model so "
                "the language model backbone is sniffed at load time."
            )
        return self._backbone(
            input_ids,
            cache=cache,
            position_ids=position_ids,
            **{self._backbone_embeds_kwarg: inputs_embeds},
            **self._deepstack_kwargs(visual_pos_masks, deepstack_visual_embeds),
        )

    @staticmethod
    def _as_mlx(value: Any) -> Any:
        """Return ``value`` as an MLX array, converting from torch when needed.

        Upstream vLLM's multimodal preprocessor stages ``MultiModalKwargsItem``
        fields as torch tensors; vision_tower expects ``mx.array``.
        """
        # vLLM's multimodal cache hands the same tensors to every later request
        # with this image, and the pixels arrive in the model dtype. A cast
        # between fp16 and bf16 (--dtype float16 against a bf16 tower) keeps
        # the item size, so on a shared import MLX may write the cast into the
        # donated input buffer and overwrite the cached pixels.
        if isinstance(value, torch.Tensor):
            return torch_to_mlx(value, copy=True)
        return value

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        """Return ``((3, 1, seq_len) int32 positions, mrope_position_delta)``.

        Delegates to upstream vLLM's Qwen3-VL M-RoPE helper, materialises
        the batch axis, and returns an MLX array shaped for ``call_lm``.
        """
        if not input_tokens:
            return mx.zeros((3, 1, 0), dtype=mx.int32), 0

        self._validate_features(mm_features, input_tokens)

        torch_positions, mrope_position_delta = (
            self._qwen3_vl_cls()._get_mrope_input_positions(
                input_tokens=input_tokens,
                mm_features=mm_features,
                config=self._mrope_config(),
            )
        )
        llm_positions = torch_positions.cpu().numpy()
        positions = mx.array(llm_positions, dtype=mx.int32)
        return positions[:, None, :], int(mrope_position_delta)

    def _validate_features(
        self,
        features: list[MultiModalFeatureSpec],
        input_tokens: list[int],
    ) -> None:
        """Validate the image and video feature shapes the adapter accepts."""
        for feature in sorted(features, key=lambda feature: feature.mm_position.offset):
            modality = feature.modality
            keys = _PIXEL_KEYS.get(modality)
            if keys is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: Unsupported modality: {modality}"
                )
            if modality == "video" and self._vision_token_ids is None:
                raise NotImplementedError(
                    f"Feature {feature.identifier!r}: video needs the model's "
                    "frame token ids; construct the adapter with from_loaded_model."
                )
            if feature.data is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: {modality} feature data is "
                    f"required to read {keys[1]}."
                )

            try:
                t, h, w = self._grid_thw(feature.data, keys[1])
            except ValueError as exc:
                raise ValueError(f"Feature {feature.identifier!r}: {exc}") from exc
            if modality == "image" and t != 1:
                raise ValueError(
                    f"Feature {feature.identifier!r}: Multi-frame images are "
                    f"not yet supported, got t={t}"
                )

            llm_grid_h = h // self._spatial_merge_size
            llm_grid_w = w // self._spatial_merge_size
            if modality == "video" and self._video_pruning is not None:
                self._validate_pruned_video(
                    feature, input_tokens, llm_grid_h * llm_grid_w, t
                )
                continue
            num_grid_tokens = t * llm_grid_h * llm_grid_w
            num_embeds = feature.mm_position.get_num_embeds()
            if num_embeds != num_grid_tokens:
                raise ValueError(
                    f"Feature {feature.identifier!r}: {keys[1]} implies "
                    f"{num_grid_tokens} multimodal embeddings, got "
                    f"mm_position.get_num_embeds()={num_embeds}"
                )

    def _validate_pruned_video(
        self,
        feature: MultiModalFeatureSpec,
        input_tokens: list[int],
        tokens_per_frame: int,
        num_frames: int,
    ) -> None:
        """Check the placeholder holds the rows video pruning keeps."""
        assert self._video_pruning is not None and self._vision_token_ids is not None
        position = feature.mm_position
        # The encode result covers the whole placeholder, markers included.
        if position.is_embed is not None and not bool(position.is_embed.all()):
            raise ValueError(
                f"Feature {feature.identifier!r}: a pruned video's placeholder "
                "must be embedded whole, but its is_embed mask leaves "
                f"{int((~position.is_embed).sum())} tokens to the text embedding."
            )
        placeholder = input_tokens[position.offset : position.offset + position.length]
        num_video_tokens = placeholder.count(self._vision_token_ids.video_token_id)
        expected = self._video_pruning.retained_tokens(tokens_per_frame, num_frames)
        if num_video_tokens != expected:
            raise ValueError(
                f"Feature {feature.identifier!r}: video pruning keeps "
                f"{expected} video tokens, but the placeholder holds "
                f"{num_video_tokens}."
            )

    def _mrope_config(self) -> SimpleNamespace:
        """Build the minimal config read by Qwen3-VL's M-RoPE helper."""
        # The frame token ids are only read for video; without them the adapter
        # rejects video in _validate_features, so sentinels are never read.
        ids = self._vision_token_ids or _VisionTokenIds(-1, -1, -1)
        return SimpleNamespace(
            video_token_id=ids.video_token_id,
            vision_start_token_id=ids.vision_start_token_id,
            vision_end_token_id=ids.vision_end_token_id,
            vision_config=SimpleNamespace(
                spatial_merge_size=self._spatial_merge_size,
            ),
        )

    @staticmethod
    @cache
    def _qwen3_vl_cls():
        from vllm.model_executor.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,
        )

        return Qwen3VLForConditionalGeneration

    @classmethod
    def _grid_thw(cls, data: MultiModalKwargsItem, key: str) -> tuple[int, int, int]:
        values = cls._feature_value(data, key).tolist()
        if len(values) != 3:
            raise ValueError(f"{key} must contain exactly 3 values, got {values}.")
        t, h, w = values
        return int(t), int(h), int(w)

    @staticmethod
    def _feature_value(data: MultiModalKwargsItem, key: str) -> Any:
        return data[key].data
