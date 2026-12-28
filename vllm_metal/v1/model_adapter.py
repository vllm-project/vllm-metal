# SPDX-License-Identifier: Apache-2.0
"""Model-specific compatibility adapter for MetalModelRunner."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    Self,
    cast,
    runtime_checkable,
)

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.hub import DEFAULT_HUB_CACHE, HubCache

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_metal.distributed import PipelineGroup
    from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
    from vllm_metal.patches.aux_hidden_states import AuxHiddenStateCapture

logger = init_logger(__name__)

BackboneMode = Literal["native", "pooling_multimodal", "text_sidecar", "text_only"]
"""How a multimodal checkpoint is served.

- ``native``: the mlx-vlm composite runs both towers for the families
  ``build_multimodal_adapter`` has an adapter for; other checkpoints load the
  same way with their media inputs refused.
- ``pooling_multimodal``: an encoder pooling backend owns the checkpoint's
  multimodal towers (EmbeddingGemma 2).
- ``text_sidecar``: the mlx_lm text model serves text, a
  :class:`Gemma4VisionSidecar` serves images (Gemma 4).
- ``text_only``: ``multimodal_config`` is cleared and images are refused.
"""

_GEMMA4_MODEL_TYPES = frozenset({"gemma4", "gemma4_unified"})
# Mode selection probes the checkpoint and builds the HF processor, and a
# process asks more than once (platform normalization, then the load
# request).  A server resolves one model, so a few recent keys suffice.
_BACKBONE_MODE_CACHE_SIZE = 16
_backbone_mode_cache: OrderedDict[tuple[Any, ...], BackboneMode] = OrderedDict()


def reset_backbone_mode_cache() -> None:
    """Forget cached mode decisions (tests)."""
    _backbone_mode_cache.clear()


def _probe_processor(model_config: Any) -> None:
    """Build the HF processor the way vLLM will; raises when it cannot."""
    from vllm.transformers_utils.processor import cached_processor_from_config

    cached_processor_from_config(model_config)


def _resolve_cached_snapshot(model_config: Any, hub: HubCache) -> Path | None:
    """Resolve a fully cached Hugging Face snapshot for a repo id, offline.

    Returns ``None`` on a cache miss, while offline, or when ``model_config.model``
    is not a Hugging Face repo id at all -- any exception from
    ``huggingface_hub`` falls back rather than propagating, since this is only
    a best-effort activation check for the sidecar.
    """
    try:
        resolved = hub.snapshot(
            model_config.model,
            revision=getattr(model_config, "revision", None),
            local_files_only=True,
        )
    except Exception:  # cache miss, offline, or not a repo id: fall back
        return None
    return resolved if resolved.is_dir() else None


def _local_checkpoint_dir(
    model_config: Any, hub: HubCache = DEFAULT_HUB_CACHE
) -> Path | None:
    from vllm_metal.utils import get_model_download_path

    path = Path(
        get_model_download_path(
            model_config.model, revision=getattr(model_config, "revision", None)
        )
    )
    if path.is_dir():
        return path
    return _resolve_cached_snapshot(model_config, hub)


def _has_vision_weights(model_path: Path) -> bool:
    from vllm_metal.multimodal.gemma4.sidecar import has_vision_weights

    return has_vision_weights(model_path)


def _gemma4_text_only_reason(
    model_config: Any, speculative_config: Any, hub: HubCache
) -> str | None:
    """Why a Gemma 4 checkpoint must stay text-only, or ``None`` for the sidecar."""
    hf_config = getattr(model_config, "hf_config", None)
    if speculative_config is not None:
        return "speculative decoding is configured; vision needs a plain decode path"
    quantization_config = getattr(hf_config, "quantization_config", None)
    quant_method = (
        quantization_config.get("quant_method")
        if isinstance(quantization_config, dict)
        else getattr(quantization_config, "quant_method", None)
    )
    if quant_method == "awq":
        return "vision needs a safetensors checkpoint (AWQ)"
    checkpoint = _local_checkpoint_dir(model_config, hub)
    if checkpoint is None:
        return (
            "vision needs a local checkpoint directory or a fully cached "
            f"Hugging Face repo, got {model_config.model!r}"
        )
    try:
        has_vision = _has_vision_weights(checkpoint)
    except Exception as exc:
        return f"could not inspect the checkpoint for vision weights: {exc}"
    if not has_vision:
        return "no vision weights in the checkpoint"
    try:
        _probe_processor(model_config)
    except Exception as exc:
        return f"HF processor failed to build: {exc}"
    return None


@dataclass(frozen=True, slots=True)
class TargetModelForwardOutput:
    """Target-model forward output needed by sampling and speculative decode."""

    logits: mx.array
    # Final backbone states and selected intermediate states retain all rows,
    # even when logits_indices selects a subset for vocabulary projection.
    hidden_states: mx.array | None = None
    aux_hidden_states: tuple[mx.array, ...] = ()


@dataclass(frozen=True)
class IntermediateForwardOutput:
    """Projection-free forward output for a no-sample intermediate step."""

    hidden_states: mx.array


class MultimodalEncodeResult(Protocol):
    """Adapter-owned vision output for one multimodal feature."""

    hidden_states: mx.array
    deepstack_visual_embeds: Sequence[mx.array] | None
    mrope_positions: mx.array | None
    """``(3, placeholder_len)`` M-RoPE positions of the feature's placeholder,
    counted from its first token, or ``None``.  The runner shifts them to
    follow the token before the placeholder and uses them in place of the
    positions from ``get_mrope_input_positions`` (video token pruning)."""


@runtime_checkable
class SupportsVideoPruning(Protocol):
    """A native multimodal adapter that serves ``--video-pruning-rate``.

    It reads the pruning settings from vLLM's model config, returns encode
    results that cover each pruned video's whole placeholder, and sets their
    ``mrope_positions``.  ``DefaultModelAdapter.supports_video_pruning``
    checks the family's adapter class against this protocol.
    """

    supports_video_pruning: ClassVar[Literal[True]]

    @classmethod
    def from_loaded_model(
        cls, model: Any, hf_config: Any, *, model_config: Any | None = None
    ) -> Self: ...


class MultimodalRuntimeAdapter(Protocol):
    """Model-owned behavior needed for native multimodal execution.

    Optional members are not declared below: the runner reads each with
    ``getattr`` and a default, so an adapter defines only the ones it
    changes.

    - ``supplies_segment_positions: bool`` (default ``True``): whether the
      runner hands this adapter's per-segment positions to the paged
      attention context (``ctx.segment_positions``).  True for M-RoPE models
      whose attention reads caller-supplied positions.  False for models
      with plain 1-D RoPE driven by ``ctx.offsets``: their mlx_lm
      ``rope(x, offset=)`` modules reject caller-supplied positions, and
      keeping the context field ``None`` preserves the batched decode RoPE
      path.  ``call_lm`` still receives ``position_ids`` either way.
    - ``text_path_selective_logits_ok: bool`` (default ``False``): whether
      text-only batches may use selective logits (``logits_indices``).  Only
      adapters whose ``text_model()`` is the same object the runner profiles
      with ``supports_selective_logits`` may set it.
    - ``call_lm_hidden_states(...)`` (default absent): :meth:`call_lm` with the
      same arguments but without the output head, returning the final hidden
      states ``text_model()``'s head projects.  With it, the multimodal forward
      projects only the rows the sampler reads, under the same gate as the
      text path.
    - ``profile_features() -> list[MultiModalFeatureSpec]`` (default: no
      encoder profiling): one feature of the largest encoder input, which
      ``MetalModelRunner.profile_run`` encodes so the measured allocator
      overhead covers the vision tower.
    - ``lora_weights_mapper: WeightsMapper`` (default ``None``): rewrites PEFT
      adapter module names from the HF checkpoint layout to the names of the
      wrapped MLX modules. Without it the LoRA manager maps the HF text-model
      prefix onto the wrapped tree (``peft_loader.default_weights_mapper``).
    - ``lora_encoder_target() -> EncoderLoRATarget`` (default absent): the
      vision tower and connector that ``--enable-tower-connector-lora``
      adapts.  Without it the flag is rejected.
    - ``bidirectional_layer_kinds: frozenset[str]`` (default empty): the layer
      kinds (``"sliding"``, ``"full"``) on which the rows of an image block
      attend to the whole block, not only causally.  Gemma 4 sets
      ``{"sliding"}`` when its checkpoint asks for
      ``use_bidirectional_attention == "vision"``; empty keeps image tokens
      causal.
    """

    forward_ready: bool
    """Whether scheduled multimodal encoder inputs may be executed.

    ``MetalModelRunner`` fails fast on scheduled encoder inputs when this
    is ``False``, so a new adapter can land closed without disturbing the
    model already in production.
    """

    requires_explicit_positions: bool
    """Whether text-only batches must also run the multimodal forward.

    True for models whose language model derives rotary embeddings from
    model-level position state: on the paged text path the runner supplies
    zero-offset caches and no ``position_ids``, so the LM would re-derive
    every position from 0.  Routing through ``call_lm`` keeps positions
    explicit on every batch.
    """

    def text_model(self) -> Any:
        """Return the callable language model for text-only VLM execution."""

    def embed_tokens(self, input_ids: Any) -> Any:
        """Return the language model's input embeddings for ``input_ids``.

        Returns an MLX array of shape ``(batch, seq_len, hidden)``.
        """

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[Any, int]:
        """Return ``((3, 1, seq_len) positions, mrope_position_delta)``.

        The runner stashes ``mrope_position_delta`` on ``RequestState`` so
        decode positions stay correct.
        """

    def encode_multimodal(
        self,
        features: list[MultiModalFeatureSpec],
    ) -> Sequence[MultimodalEncodeResult]:
        """Run the model's vision tower; return one result per feature in order.

        Results may carry optional deepstack visual embeds for models whose
        language model injects vision residuals in intermediate layers.
        """

    def call_lm(
        self,
        input_ids: Any,
        inputs_embeds: Any,
        cache: list[Any],
        position_ids: Any,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> Any:
        """Invoke the language model with runner-built embeds and positions.

        ``visual_pos_masks`` and ``deepstack_visual_embeds`` are forwarded
        only when the language model declares both as explicit parameters;
        adapters omit them otherwise to avoid silently dropping the arrays
        into a ``**kwargs`` catch-all.
        """


class ModelAdapter(Protocol):
    """Model-specific hooks used by runner and cache orchestration."""

    def generation_model_provider(
        self, hf_config: Any, *, is_multimodal: bool
    ) -> Literal["mlx-lm", "mlx-vlm"]:
        """Choose model definitions independently of accepted input modalities."""

    def longrope_overrides(self, model_config: ModelConfig) -> dict[str, Any]:
        """Return the mlx-lm config that loads LongRoPE's short factors.

        Empty above the original context length, or when both lists are the same.
        ``max_model_len`` decides once, as in upstream vLLM, because cached KV keeps
        the rotation it was written with.
        """

    def multimodal_backbone_mode(
        self, model_config: ModelConfig, *, speculative_config: Any | None = None
    ) -> BackboneMode:
        """Decide how a multimodal checkpoint is served (see ``BackboneMode``)."""

    def sidecar_checkpoint_dir(self, model_config: ModelConfig) -> Path | None:
        """Local checkpoint directory the ``text_sidecar`` mode loads from.

        The directory ``multimodal_backbone_mode`` accepted: a local path, or
        the snapshot of a fully cached Hugging Face repo.  ``None`` when it no
        longer resolves.
        """

    def normalize_model_config(
        self, model_config: ModelConfig, *, speculative_config: Any | None = None
    ) -> None:
        """Apply model-specific normalisations to ``model_config`` in place.

        Called early during platform setup so the engine sees a consistent
        view of the model before constructing input processors, etc.
        """

    def supports_video_pruning(self, hf_config: Any) -> bool:
        """Whether the native adapter for ``hf_config`` serves video pruning."""

    def resolve_max_head_dim(
        self, args: dict[str, Any], head_dim: int | None
    ) -> int | None:
        """Resolve the head dimension used for cache sizing."""

    def require_uniform_kv_heads(
        self, args: dict[str, Any], num_kv_heads: int | None
    ) -> None:
        """Raise when paged attention cannot support the model's KV layout."""

    def text_model(self, model: Any) -> Any:
        """Return the callable model used for text-only execution."""

    def supports_intermediate_forward(self, model: Any) -> bool:
        """Whether :meth:`intermediate_forward` can run *model*."""

    def intermediate_forward(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
    ) -> IntermediateForwardOutput:
        """Run *model* without the output projection (cache writes only)."""

    def target_forward(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
        aux_capture: AuxHiddenStateCapture | None = None,
    ) -> TargetModelForwardOutput:
        """Run the target text model and optionally retain target hidden states.

        ``logits_indices`` requests logits for those input rows only, and is
        valid only when :meth:`supports_selective_logits` returned ``True``.
        ``aux_capture`` returns selected pre-final-norm states in input-row
        order, independently of ``collect_hidden_states`` and ``logits_indices``.
        Captures require the packed text path and one state per input token;
        forward optimizations that drop hidden-state rows must be disabled.
        """

    def supports_selective_logits(self, model: Any) -> bool:
        """Whether ``target_forward`` may honour ``logits_indices`` for ``model``."""

    def project_logits(
        self,
        model: Any,
        hidden_states: mx.array,
        *,
        logits_indices: mx.array | None = None,
    ) -> mx.array:
        """Apply ``model``'s output head; needs ``supports_selective_logits``."""

    def target_input_embeddings(self, model: Any, input_ids: mx.array) -> mx.array:
        """Return target/backbone-dim token embeddings for ``input_ids``."""

    def extract_logits(self, model_output: Any) -> mx.array:
        """Extract logits from raw model output."""

    def apply_pipeline_split(
        self, model: Any, pp: PipelineGroup
    ) -> tuple[int, int] | None:
        """Slice ``model`` in place to the pipeline stage owned by ``pp``.

        Returns the local ``(start, end)`` layer span (``None`` for a
        singleton group).
        """

    def build_multimodal_adapter(
        self,
        model: Any,
        hf_config: Any,
        *,
        sidecar: Any | None = None,
        model_config: Any | None = None,
    ) -> MultimodalRuntimeAdapter | None:
        """Return a model-owned multimodal adapter for native VLM execution.

        ``sidecar`` is the loaded :class:`Gemma4VisionSidecar` on the
        ``text_sidecar`` path and ``None`` otherwise.  ``model_config`` is
        vLLM's model config, read for serving options such as video pruning.
        """

    def build_yoco_cache_mapping(
        self, args: dict[str, Any]
    ) -> tuple[int, dict[int, int]] | None:
        """Build YOCO layer→cache_idx mapping, or None if not applicable."""

    def build_per_layer_kv_shapes(
        self,
        args: dict[str, Any],
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[list[int], list[int]] | None:
        """Return per-layer ``(kv_heads, head_dim)`` lists, or None for uniform."""

    def build_sliding_window_per_layer(
        self, args: dict[str, Any], num_layers: int, *, model: Any = None
    ) -> list[int] | None:
        """Return per-layer sliding window sizes, or None for no enforcement."""


# Models/configs that vLLM flags as multimodal but auto mode serves text-only.
# gemma4: mlx_vlm forward path produces garbled output vs mlx_lm.
# muse_glimmer: no multimodal adapter, so image requests must stop at the frontend.
# Qwen3.5/Qwen3.6 wrappers expose a multimodal config. FP8 stays on mlx_lm
# because mlx-vlm does not sanitize `*_weight_scale_inv`; other wrappers stay
# native only when an adapter supports them.
_TEXT_BACKBONE_OVERRIDE_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_6ForConditionalGeneration",
        "Qwen3_6MoeForConditionalGeneration",
    }
)
# Mistral 3 text models that mlx_lm's mistral3 wrapper loads. mistral4 text is
# MLA, which that wrapper does not load, so it keeps the native path.
_MISTRAL3_TEXT_BACKBONE_TEXT_TYPES: frozenset[str] = frozenset(
    {"mistral", "ministral3"}
)
_TEXT_BACKBONE_OVERRIDE_MODEL_TYPES: frozenset[str] = _GEMMA4_MODEL_TYPES | {
    "muse_glimmer"
}
# Multimodal families that mlx-vlm builds even when served text-only, so one
# library serves each model. The text-only path keeps the language model.
MLX_VLM_TEXT_ONLY_MODEL_TYPES: frozenset[str] = frozenset(
    {"inkling2_loop", "muse_glimmer"}
)
# mlx-vlm's qwen3_5_moe shares qwen3_5's multimodal adapter contract.
_QWEN3_VL_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen3_vl"}
)
_QWEN3_VL_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
    }
)
_PADDLEOCR_VL_MODEL_TYPES: frozenset[str] = frozenset({"paddleocr_vl"})
_PADDLEOCR_VL_ARCHITECTURES: frozenset[str] = frozenset(
    {"PaddleOCRVLForConditionalGeneration"}
)
# Both spellings are in the wild: Transformers registers ``lfm2_vl`` and the
# LFM2.5-VL-3B and 1.6B checkpoints use it, while the 450M MLX conversions
# declare ``lfm2-vl``.  Transformers rejects the hyphen, so those checkpoints
# fail before this dispatch, but accept it here so the set describes the
# family rather than one conversion.
_LFM2_VL_MODEL_TYPES: frozenset[str] = frozenset({"lfm2_vl", "lfm2-vl"})
_LFM2_VL_ARCHITECTURES: frozenset[str] = frozenset({"Lfm2VlForConditionalGeneration"})
# d1 checkpoints also declare ``lfm3_vl`` but add decision heads, so match the
# generative architecture only.
_LFM3_VL_ARCHITECTURES: frozenset[str] = frozenset({"Lfm3VlForConditionalGeneration"})
# Families ``build_multimodal_adapter`` has a native adapter for.
_NativeMultimodalFamily = Literal[
    "qwen3_vl", "paddleocr_vl", "lfm3_audio", "lfm3_vl", "lfm2_vl"
]


def _native_adapter_class(family: _NativeMultimodalFamily | None) -> type | None:
    """The adapter class ``build_multimodal_adapter`` builds for ``family``."""
    if family == "qwen3_vl":
        from vllm_metal.multimodal.qwen3_vl import Qwen3VLMultimodalAdapter

        return Qwen3VLMultimodalAdapter
    if family == "paddleocr_vl":
        from vllm_metal.multimodal.paddleocr_vl import PaddleOCRVLMultimodalAdapter

        return PaddleOCRVLMultimodalAdapter
    if family == "lfm3_audio":
        from vllm_metal.multimodal.lfm3_audio import Lfm3AudioMultimodalAdapter

        return Lfm3AudioMultimodalAdapter
    if family == "lfm3_vl":
        from vllm_metal.multimodal.lfm3_vl import Lfm3VlMultimodalAdapter

        return Lfm3VlMultimodalAdapter
    if family == "lfm2_vl":
        from vllm_metal.multimodal.lfm2_vl import Lfm2VlMultimodalAdapter

        return Lfm2VlMultimodalAdapter
    return None


_NATIVE_MM_RULES: dict[
    _NativeMultimodalFamily,
    tuple[frozenset[str], frozenset[str]],
] = {
    "qwen3_vl": (_QWEN3_VL_MODEL_TYPES, _QWEN3_VL_ARCHITECTURES),
    "paddleocr_vl": (_PADDLEOCR_VL_MODEL_TYPES, _PADDLEOCR_VL_ARCHITECTURES),
    "lfm3_audio": (
        frozenset(),
        frozenset({"Lfm3AudioForConditionalGeneration"}),
    ),
    "lfm3_vl": (frozenset(), _LFM3_VL_ARCHITECTURES),
    "lfm2_vl": (_LFM2_VL_MODEL_TYPES, _LFM2_VL_ARCHITECTURES),
}


def mlx_lm_overrides(model_config: ModelConfig) -> dict[str, Any]:
    """Select requested settings without replacing MLX checkpoint metadata."""
    requested = model_config.hf_overrides
    if not requested:
        return {}
    if callable(requested):
        raise NotImplementedError("Callable hf_overrides are not supported by MLX-LM")

    hf = model_config.hf_config
    # MLX-LM shallowly updates config.json, so a partial subconfig would erase siblings.
    if requested.keys() & hf.sub_configs.keys():
        raise NotImplementedError("MLX-LM only supports top-level hf_overrides")

    resolved = hf.to_dict()
    overrides = {key: resolved.get(key, value) for key, value in requested.items()}
    rope = resolved.get("rope_parameters")
    if rope and requested.keys() & {"rope_parameters", "rope_scaling", "rope_theta"}:
        _apply_mlx_rope_overrides(overrides, rope)
    return overrides


def _apply_mlx_rope_overrides(overrides: dict[str, Any], rope: dict[str, Any]) -> None:
    """Llama reads legacy fields and Qwen3 prefers them over rope_parameters."""
    # A scaling-only override must leave the checkpoint's theta in place.
    theta = overrides.get("rope_theta", rope.get("rope_theta"))
    if theta is not None:
        overrides["rope_theta"] = theta
        overrides["rope_parameters"] = {**rope, "rope_theta": theta}
    if "rope_type" in rope:
        if theta is None:
            overrides.pop("rope_parameters", None)
        kind = rope["rope_type"]
        overrides["rope_scaling"] = (
            None if kind == "default" else {**rope, "type": kind}
        )


class DefaultModelAdapter(ModelAdapter):
    """Default adapter implementation for known model quirks."""

    def __init__(self, hub: HubCache = DEFAULT_HUB_CACHE) -> None:
        self._hub = hub

    def generation_model_provider(
        self, hf_config: Any, *, is_multimodal: bool
    ) -> Literal["mlx-lm", "mlx-vlm"]:
        model_type = getattr(hf_config, "model_type", None)
        if (
            is_multimodal
            or model_type == "lfm3"
            or model_type in MLX_VLM_TEXT_ONLY_MODEL_TYPES
        ):
            return "mlx-vlm"
        return "mlx-lm"

    def longrope_overrides(self, model_config: ModelConfig) -> dict[str, Any]:
        rope = getattr(model_config.hf_text_config, "rope_parameters", None) or {}
        if (
            rope.get("rope_type") != "longrope"
            or rope["short_factor"] == rope["long_factor"]
            or model_config.max_model_len > rope["original_max_position_embeddings"]
        ):
            return {}
        # SCAFFOLDING: remove the swap once the pinned mlx-lm has use_short_factor
        # (ml-explore/mlx-lm#2208); until then it only reads long_factor.
        return {
            "rope_scaling": {
                **rope,
                "type": rope["rope_type"],
                "long_factor": rope["short_factor"],
                "long_mscale": rope.get("short_mscale"),
            }
        }

    def _multimodal_mode(self) -> str:
        from vllm_metal.config import get_config

        return get_config().multimodal_mode

    def _matches_auto_text_backbone_override(self, hf_config: Any) -> bool:
        """Return True for known multimodal checkpoints served text-only.

        Gemma4: mlx_vlm forward currently produces garbled output; remove this
        override once mlx_vlm Gemma4 parity is fixed upstream.

        Mistral 3: no multimodal adapter yet. It serves text on mlx_lm, the
        backbone ``tools/check_parity.py`` uses as its reference.

        Muse Glimmer: no multimodal adapter yet. It serves the language model
        of mlx-vlm's composite (``MLX_VLM_TEXT_ONLY_MODEL_TYPES``).

        Qwen3.5/Qwen3.6 conditional-generation wrappers: these configs are
        marked multimodal even when served text-only, and the FP8 family fails
        under mlx_vlm.load() on `*_weight_scale_inv` tensors, so it routes
        through the mlx_lm text loader instead.  MLX affine checkpoints used to
        need the same treatment because mlx_vlm left their mRoPE state unset;
        the pinned mlx-vlm floor (>=0.6.8) drives them correctly, so they keep
        the native multimodal path.
        """
        if hf_config is None:
            return False

        model_type_from_hf = hf_config.model_type
        if model_type_from_hf in _TEXT_BACKBONE_OVERRIDE_MODEL_TYPES:
            return True
        if model_type_from_hf == "mistral3":
            text_config = getattr(hf_config, "text_config", None)
            text_type = getattr(text_config, "model_type", None)
            return text_type in _MISTRAL3_TEXT_BACKBONE_TEXT_TYPES

        architectures_from_hf = tuple(hf_config.architectures or ())
        # d3 decision checkpoints keep a vision tower the pooling runner cannot
        # serve yet (#1296): score the text backbone instead.
        if "D3ForSequenceClassification" in architectures_from_hf:
            return True
        has_text_backbone_architecture = any(
            arch in _TEXT_BACKBONE_OVERRIDE_ARCHITECTURES
            for arch in architectures_from_hf
        )
        if not has_text_backbone_architecture:
            return False

        if self._has_fp8_quantization_config(hf_config):
            return True

        # MLX affine wrappers stay native only when their family has an adapter.
        return (
            self._has_mlx_quantized_weights(hf_config)
            and self._native_multimodal_family(hf_config) is None
        )

    def supports_video_pruning(self, hf_config: Any) -> bool:
        """Whether the native adapter for ``hf_config`` prunes video tokens."""
        adapter_cls = _native_adapter_class(self._native_multimodal_family(hf_config))
        return (
            isinstance(adapter_cls, SupportsVideoPruning)
            and adapter_cls.supports_video_pruning is True
        )

    def _native_multimodal_family(
        self, hf_config: Any
    ) -> _NativeMultimodalFamily | None:
        """Return the family whose native adapter serves ``hf_config``, if any."""
        model_type = getattr(hf_config, "model_type", "")
        architectures = getattr(hf_config, "architectures", ()) or ()

        for family, (model_types, arch_names) in _NATIVE_MM_RULES.items():
            if model_type in model_types or arch_names.intersection(architectures):
                return family

        return None

    def _has_mlx_quantized_weights(self, hf_config: Any) -> bool:
        mlx_quantization_from_hf = getattr(hf_config, "quantization", None)
        return (
            isinstance(mlx_quantization_from_hf, dict)
            and "bits" in mlx_quantization_from_hf
        )

    def _has_fp8_quantization_config(self, hf_config: Any) -> bool:
        quantization_config_from_hf = getattr(hf_config, "quantization_config", None)
        if isinstance(quantization_config_from_hf, dict):
            return quantization_config_from_hf.get("quant_method") == "fp8"
        return getattr(quantization_config_from_hf, "quant_method", None) == "fp8"

    def should_force_text_backbone(self, hf_config: Any) -> bool:
        """Whether the current serve mode should use the text-only path.

        ``multimodal-native`` disables compatibility overrides. ``auto`` uses
        the compatibility allowlist.
        """
        multimodal_mode = self._multimodal_mode()
        if multimodal_mode == "multimodal-native":
            return False
        return self._matches_auto_text_backbone_override(hf_config)

    def multimodal_backbone_mode(
        self, model_config: ModelConfig, *, speculative_config: Any | None = None
    ) -> BackboneMode:
        multimodal_config = model_config.multimodal_config
        if multimodal_config is not None and multimodal_config.language_model_only:
            return "text_only"
        hf_config = getattr(model_config, "hf_config", None)
        mode_env = self._multimodal_mode()
        if mode_env == "text-only":
            return "text_only"
        if (
            getattr(hf_config, "model_type", None) == "embedding_gemma2"
            and model_config.runner_type == "pooling"
        ):
            return "pooling_multimodal"
        if mode_env == "multimodal-native":
            return "native"
        # A .gguf carries only the text model; mmproj weights ship as their own file.
        if model_config.quantization == "gguf":
            return "text_only"
        if getattr(hf_config, "model_type", None) not in _GEMMA4_MODEL_TYPES:
            return (
                "text_only" if self.should_force_text_backbone(hf_config) else "native"
            )

        key = (
            self._hub.cache_dir,
            str(getattr(model_config, "model", "")),
            getattr(model_config, "revision", None),
            bool(getattr(model_config, "trust_remote_code", False)),
            json.dumps(
                getattr(model_config, "mm_processor_kwargs", None),
                sort_keys=True,
                default=str,
            ),
            speculative_config is not None,
            mode_env,
        )
        cached = _backbone_mode_cache.get(key)
        if cached is not None:
            _backbone_mode_cache.move_to_end(key)
            return cached
        reason = _gemma4_text_only_reason(model_config, speculative_config, self._hub)
        mode: BackboneMode
        if reason is None:
            mode = "text_sidecar"
        else:
            logger.warning(
                "Metal: Gemma 4 vision disabled, serving text-only: %s", reason
            )
            mode = "text_only"
        _backbone_mode_cache[key] = mode
        if len(_backbone_mode_cache) > _BACKBONE_MODE_CACHE_SIZE:
            _backbone_mode_cache.popitem(last=False)
        return mode

    def sidecar_checkpoint_dir(self, model_config: ModelConfig) -> Path | None:
        return _local_checkpoint_dir(model_config, self._hub)

    def normalize_model_config(
        self, model_config: ModelConfig, *, speculative_config: Any | None = None
    ) -> None:
        """Apply the checkpoint's backbone mode to ``model_config`` in place.

        When the resolved mode is ``text_only``, leaving ``multimodal_config``
        populated causes vLLM to eagerly initialize multimodal processors
        that the compatibility path intentionally bypasses; clearing it makes
        ``is_multimodal_model`` ``False`` so the input processor skips that
        setup. When the mode is ``text_sidecar`` (Gemma 4), the config is
        kept but audio is turned off unless the checkpoint has an audio
        encoder, and video is turned off on prefix-LM checkpoints, so the
        frontend rejects inputs the sidecar cannot serve. ``native`` keeps the
        config but turns off every modality and ``--enable-mm-embeds`` when no
        native adapter serves the checkpoint, so the frontend rejects inputs
        the runner cannot serve. :meth:`multimodal_backbone_mode` is the
        single source of truth for which mode applies.
        """
        if model_config.multimodal_config is None:
            return
        hf_config = getattr(model_config, "hf_config", None)
        mode = self.multimodal_backbone_mode(
            model_config, speculative_config=speculative_config
        )
        if mode == "text_only":
            multimodal_mode = self._multimodal_mode()
            model_config.multimodal_config = None
            logger.info(
                "Metal: forcing text-only backbone for model_type=%s "
                "(multimodal_mode=%s, cleared multimodal_config)",
                getattr(hf_config, "model_type", "unknown"),
                multimodal_mode,
            )
            return
        if mode == "text_sidecar":
            # Only E2B/E4B carry an audio encoder; the processor and the
            # sidecar both follow ``audio_config``.
            keep_audio = getattr(hf_config, "audio_config", None) is not None
            # Video frames go through the image tower. Prefix-LM checkpoints
            # (26B/31B) disable chunked multimodal input, so a whole video
            # (up to 32 frames of 70 soft tokens plus boi/eoi and a timestamp)
            # would have to fit one prefill step; they stay image-only.
            keep_video = not getattr(model_config, "is_mm_prefix_lm", False)
            self._restrict_modalities(
                model_config.multimodal_config,
                keep_image=True,
                keep_audio=keep_audio,
                keep_video=keep_video,
            )
            logger.info(
                "Metal: Gemma 4 encoder sidecar support: "
                "image=True, audio=%s, video=%s",
                keep_audio,
                keep_video,
            )
            return
        if mode == "pooling_multimodal":
            self._restrict_modalities(
                model_config.multimodal_config,
                keep_image=getattr(hf_config, "vision_config", None) is not None,
                keep_audio=getattr(hf_config, "audio_config", None) is not None,
                keep_video=getattr(hf_config, "vision_config", None) is not None,
            )
            if model_config.multimodal_config.enable_mm_embeds:
                raise NotImplementedError(
                    "Metal EmbeddingGemma 2 does not support precomputed "
                    "multimodal embeddings."
                )
            return
        if self._native_multimodal_family(hf_config) is None:
            self._restrict_modalities(
                model_config.multimodal_config,
                keep_image=False,
                keep_audio=False,
                keep_video=False,
            )
            # vLLM lets embeddings past a 0 limit when --enable-mm-embeds is set.
            if model_config.multimodal_config.enable_mm_embeds:
                logger.warning(
                    "Metal: multimodal embedding inputs are unsupported for this "
                    "model; overriding --enable-mm-embeds with False"
                )
                model_config.multimodal_config.enable_mm_embeds = False
            logger.warning(
                "Metal: no native multimodal adapter for model_type=%s "
                "(architectures=%s, multimodal_mode=%s); image, video and "
                "audio inputs are refused",
                getattr(hf_config, "model_type", "unknown"),
                getattr(hf_config, "architectures", None),
                self._multimodal_mode(),
            )

    @staticmethod
    def _restrict_modalities(
        multimodal_config: Any,
        *,
        keep_image: bool,
        keep_audio: bool,
        keep_video: bool,
    ) -> None:
        """Set the limits of modalities Metal cannot serve to 0 so the
        frontend rejects them (idempotent)."""
        from vllm.config.multimodal import (
            AudioDummyOptions,
            BaseDummyOptions,
            ImageDummyOptions,
            VideoDummyOptions,
        )

        refused: list[tuple[str, type]] = []
        if not keep_image:
            refused.append(("image", ImageDummyOptions))
        if not keep_video:
            refused.append(("video", VideoDummyOptions))
        if not (keep_image or keep_video):
            # Kimi-K2.5 takes images and videos as one ``vision_chunk`` modality.
            refused.append(("vision_chunk", BaseDummyOptions))
        if not keep_audio:
            refused.append(("audio", AudioDummyOptions))
        limits = multimodal_config.limit_per_prompt
        for modality, options_cls in refused:
            current = limits.get(modality)
            if current is not None and int(getattr(current, "count", 0)) > 0:
                logger.warning(
                    "Metal: %s inputs are unsupported for this model; "
                    "overriding --limit-mm-per-prompt %s=%s with 0",
                    modality,
                    modality,
                    current.count,
                )
            limits[modality] = options_cls(count=0)

    def resolve_max_head_dim(
        self, args: dict[str, Any], head_dim: int | None
    ) -> int | None:
        """Handle Gemma4 variable head dims (sliding vs full attention)."""
        global_head_dim = args.get("global_head_dim")
        if global_head_dim and head_dim:
            return max(int(head_dim), int(global_head_dim))
        return head_dim

    def require_uniform_kv_heads(
        self, args: dict[str, Any], num_kv_heads: int | None
    ) -> None:
        """Reject configs with mismatched KV head counts under the uniform path.

        Called from :meth:`vllm_metal.v1.cache_policy.ModelCachePolicy.\
validate_paged_attention_support` only when ``kv_heads_per_layer`` has
        NOT been populated.  Models whose adapter populates per-layer shapes
        via :meth:`build_per_layer_kv_shapes` (Gemma4 26B/31B) handle
        mismatched KV counts layer-by-layer and skip this check.  Any other
        config with ``num_global_key_value_heads != num_key_value_heads``
        silently falls back to the scalar uniform path with wrong cache
        sizing, so fail fast here instead.
        """
        global_kv_heads = args.get("num_global_key_value_heads")
        if (
            global_kv_heads
            and num_kv_heads
            and int(global_kv_heads) != int(num_kv_heads)
        ):
            raise ValueError(
                f"Paged attention does not support variable KV head count "
                f"without per-layer shape support: "
                f"num_key_value_heads={num_kv_heads}, "
                f"num_global_key_value_heads={global_kv_heads}."
            )

    def text_model(self, model: Any) -> Any:
        """Return VLM text sub-model to avoid pixel_values/mask requirements."""
        if hasattr(model, "language_model"):
            return model.language_model
        return model

    def supports_intermediate_forward(self, model: Any) -> bool:
        """Whether :meth:`intermediate_forward` can run *model*.

        A capability probe for the runner to resolve once at load time; the
        full-logits forward is the working default whenever it is ``False``.
        """
        return self._transformer_body(model) is not None

    def intermediate_forward(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
    ) -> IntermediateForwardOutput:
        """Run *model*'s transformer body without the output projection.

        For a prefill chunk that samples nothing, the KV/GDN cache writes
        are the real output; skipping the vocab projection over the chunk
        is pure dead-compute elimination.
        """
        body = self._transformer_body(model)
        if body is None:
            raise ValueError(
                f"{type(model).__name__} has no resolvable transformer body; "
                "callers must gate on supports_intermediate_forward()."
            )
        return IntermediateForwardOutput(hidden_states=body(input_ids, cache=cache))

    def _transformer_body(self, model: Any) -> Any | None:
        backbone = self._target_backbone(model)
        return backbone if callable(backbone) else None

    def target_forward(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
        aux_capture: AuxHiddenStateCapture | None = None,
    ) -> TargetModelForwardOutput:
        """Run native execution with optional, separately returned auxiliary states."""
        kwargs = {
            "cache": cache,
            "collect_hidden_states": collect_hidden_states,
            "logits_indices": logits_indices,
        }
        if aux_capture is None:
            return self._target_forward(model, input_ids, **kwargs)
        output, auxiliary = aux_capture.run(
            self._target_forward, model, input_ids, **kwargs
        )
        auxiliary = tuple(self._flatten_target_hidden_states(h) for h in auxiliary)
        if any(h.shape[0] != input_ids.size for h in auxiliary):
            raise ValueError(
                "Auxiliary capture requires one state per input token; "
                "disable forward optimizations that drop hidden-state rows."
            )
        return replace(output, aux_hidden_states=auxiliary)

    def _target_forward(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
    ) -> TargetModelForwardOutput:
        """Run the target model and return logits plus optional hidden states.

        ``logits_indices`` projects the head outside the model's own
        ``__call__``, so callers must gate it on
        :meth:`supports_selective_logits`; this method trusts them.
        """
        if logits_indices is None and not collect_hidden_states:
            output = model(input_ids, cache=cache)
            return TargetModelForwardOutput(
                logits=self.extract_logits(output),
                hidden_states=None,
            )

        hidden_states = self._forward_target_hidden_states(
            model,
            input_ids,
            cache=cache,
        )
        flat_hidden_states = self._flatten_target_hidden_states(hidden_states)
        # The hidden states stay row-major over ALL input rows, so the drafter's
        # `target_hidden_row` keeps indexing the packed layout.
        return TargetModelForwardOutput(
            logits=self.project_logits(
                model, hidden_states, logits_indices=logits_indices
            ),
            hidden_states=flat_hidden_states if collect_hidden_states else None,
        )

    def project_logits(
        self,
        model: Any,
        hidden_states: mx.array,
        *,
        logits_indices: mx.array | None = None,
    ) -> mx.array:
        """Apply *model*'s output head to final hidden states, or to selected rows."""
        if logits_indices is None:
            return self._compute_target_logits(model, hidden_states)
        flat_hidden_states = self._flatten_target_hidden_states(hidden_states)
        selected_hidden_states = mx.take(flat_hidden_states, logits_indices, axis=0)
        # `[None]` restores the leading batch axis the callers' `logits[0, row]`
        # indexing expects.
        return self._compute_target_logits(model, selected_hidden_states[None])

    def supports_selective_logits(self, model: Any) -> bool:
        """Whether the split backbone/head path reproduces this model's head.

        No ``mlx_lm`` model exposes a ``compute_logits`` contract, and some scale
        the head output inside their own ``__call__`` (Cohere's ``logit_scale``,
        Granite's ``logits_scaling``), which `_compute_target_logits` would not
        reproduce — a silent wrong-logits bug rather than a crash. Rather than
        keep a model allowlist in sync with ``mlx_lm``, probe the loaded object
        for bit-exact agreement on one row.

        Resolved once after load, before any ``PagedAttentionContext`` is
        installed. Models with a cache factory get independent empty caches
        for the two forwards; their bare backbone may require cache metadata
        even for the first token.
        """
        probe_ids = mx.zeros((1, 1), dtype=mx.int32)
        try:
            make_cache = getattr(self.text_model(model), "make_cache", None)
            reference = self.extract_logits(
                model(probe_ids, cache=make_cache() if make_cache is not None else None)
            )
            hidden_states = self._forward_target_hidden_states(
                model, probe_ids, cache=None
            )
            split = self._compute_target_logits(model, hidden_states)
            mx.eval(reference, split)
            # array_equal is False on a shape mismatch, so this covers both.
            matches = bool(mx.array_equal(reference, split).item())
        except Exception:
            # A wrapper the split path cannot drive (extra forward argument,
            # missing backbone, unexpected output container).
            matches = False

        if not matches:
            logger.info(
                "Metal: %s output head is not reproducible outside its forward; "
                "using full logits.",
                type(model).__name__,
            )
        return matches

    def target_input_embeddings(self, model: Any, input_ids: mx.array) -> mx.array:
        """Return target/backbone-dim token embeddings for Gemma4 MTP feedback."""
        backbone = self._target_backbone(model)
        embed_tokens = getattr(backbone, "embed_tokens", None)
        if embed_tokens is None:
            raise NotImplementedError(
                "Gemma4 MTP assistant drafting requires a target text model "
                "with `model.embed_tokens` so sampled target tokens can be "
                "embedded in backbone hidden size."
            )
        embeddings = embed_tokens(input_ids)
        embed_scale = getattr(backbone, "embed_scale", 1)
        return embeddings * embed_scale

    def extract_logits(self, model_output: Any) -> mx.array:
        """Extract logits from mlx-lm arrays or mlx-vlm model outputs."""
        if isinstance(model_output, TargetModelForwardOutput):
            return model_output.logits
        if hasattr(model_output, "logits"):
            return model_output.logits
        return model_output

    def _forward_target_hidden_states(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        cache: Any | None,
    ) -> mx.array:
        backbone = self._target_backbone(model)
        if backbone is None:
            raise NotImplementedError(
                "Target hidden states require a text model with a `model` "
                "backbone; this model output does not expose hidden states."
            )
        if cache is None:
            # Profiling and the head probe call the bare backbone without the
            # full-model wrapper that normally supplies its native cache.
            make_cache = getattr(self.text_model(model), "make_cache", None)
            if make_cache is not None:
                cache = make_cache()
        return backbone(input_ids, cache=cache)

    def _compute_target_logits(self, model: Any, hidden_states: mx.array) -> mx.array:
        text_model = self.text_model(model)
        if hasattr(text_model, "compute_logits"):
            return text_model.compute_logits(hidden_states)

        if getattr(text_model, "model_type", None) == "inkling2_loop_text":
            # Keep the upstream FP32 head, vocabulary truncation, and softcap.
            return text_model._logits_from_norm(hidden_states)

        args = getattr(text_model, "args", None)
        tie_word_embeddings = bool(
            getattr(text_model, "tie_word_embeddings", False)
            or getattr(args, "tie_word_embeddings", False)
        )
        if tie_word_embeddings:
            logits = self._compute_tied_embedding_logits(text_model, hidden_states)
            return self._apply_target_logit_postprocessing(text_model, logits)

        lm_head = getattr(text_model, "lm_head", None)
        if lm_head is not None:
            logits = lm_head(hidden_states)
            return self._apply_target_logit_postprocessing(text_model, logits)

        # Some Gemma4-compatible MLX loaders expose tied embedding projection
        # without setting tie_word_embeddings on the wrapper; try that shape
        # explicitly, then fail inside _compute_tied_embedding_logits if absent.
        logits = self._compute_tied_embedding_logits(text_model, hidden_states)
        return self._apply_target_logit_postprocessing(text_model, logits)

    def _compute_tied_embedding_logits(
        self, model: Any, hidden_states: mx.array
    ) -> mx.array:
        backbone = self._target_backbone(model)
        embed_tokens = getattr(backbone, "embed_tokens", None)
        as_linear = getattr(embed_tokens, "as_linear", None)
        if as_linear is None:
            raise NotImplementedError(
                "Target hidden states require either `lm_head` or tied "
                "`model.embed_tokens.as_linear` logits projection."
            )
        return as_linear(hidden_states)

    def _flatten_target_hidden_states(self, hidden_states: mx.array) -> mx.array:
        ndim = len(hidden_states.shape)
        if ndim == 2:
            return hidden_states
        if ndim == 3 and hidden_states.shape[0] == 1:
            return hidden_states[0]
        raise ValueError(
            "Target hidden states must be row-major [num_tokens, hidden_size] "
            "or single-batch [1, num_tokens, hidden_size]."
        )

    def _apply_target_logit_postprocessing(
        self, model: Any, logits: mx.array
    ) -> mx.array:
        # Muse Glimmer scales its logits before the softcap, and its text model
        # keeps both values on ``args``.
        args = getattr(model, "args", None)
        multiplier = getattr(args, "output_multiplier", None)
        if multiplier is not None:
            logits = logits * multiplier
        softcap = getattr(
            model,
            "final_logit_softcapping",
            getattr(args, "final_logit_softcapping", None),
        )
        if softcap is None:
            return logits
        return mx.tanh(logits / softcap) * softcap

    def _target_backbone(self, model: Any) -> Any | None:
        return getattr(self.text_model(model), "model", None)

    def apply_pipeline_split(
        self, model: Any, pp: PipelineGroup
    ) -> tuple[int, int] | None:
        """Slice the text backbone in place to the stage owned by ``pp``.

        Delegates to :func:`vllm_metal.distributed.apply_pipeline_split`, which
        operates on the ``.model`` backbone of the object it is handed. Passing
        ``self.text_model(model)`` reuses the same backbone resolution as
        :meth:`_target_backbone` so VLM text sub-models are sliced correctly.
        Returns the local ``(start, end)`` layer span (``None`` for a
        singleton group, where the split is a no-op).
        """
        from vllm_metal.distributed import apply_pipeline_split

        return apply_pipeline_split(self.text_model(model), pp)

    def build_multimodal_adapter(
        self,
        model: Any,
        hf_config: Any,
        *,
        sidecar: Any | None = None,
        model_config: Any | None = None,
    ) -> MultimodalRuntimeAdapter | None:
        """Build the native multimodal adapter for supported model families."""
        if sidecar is not None:
            from vllm_metal.multimodal.gemma4 import Gemma4MultimodalAdapter

            text_config = getattr(hf_config, "text_config", None) or hf_config
            return cast(
                MultimodalRuntimeAdapter,
                Gemma4MultimodalAdapter.from_loaded(
                    model,
                    sidecar,
                    bidirectional_attention=getattr(
                        text_config, "use_bidirectional_attention", None
                    ),
                ),
            )
        family = self._native_multimodal_family(hf_config)
        if family == "qwen3_vl":
            from vllm_metal.multimodal.qwen3_vl import Qwen3VLMultimodalAdapter

            return cast(
                MultimodalRuntimeAdapter,
                Qwen3VLMultimodalAdapter.from_loaded_model(
                    model, hf_config, model_config=model_config
                ),
            )

        if family == "paddleocr_vl":
            from vllm_metal.multimodal.paddleocr_vl import (
                PaddleOCRVLMultimodalAdapter,
            )

            return cast(
                MultimodalRuntimeAdapter,
                PaddleOCRVLMultimodalAdapter.from_loaded_model(model),
            )

        if family == "lfm3_audio":
            from vllm_metal.multimodal.lfm3_audio import Lfm3AudioMultimodalAdapter

            return cast(
                MultimodalRuntimeAdapter,
                Lfm3AudioMultimodalAdapter.from_loaded_model(model),
            )

        if family == "lfm3_vl":
            from vllm_metal.multimodal.lfm3_vl import Lfm3VlMultimodalAdapter

            return cast(
                MultimodalRuntimeAdapter,
                Lfm3VlMultimodalAdapter.from_loaded_model(model),
            )

        if family == "lfm2_vl":
            from vllm_metal.multimodal.lfm2_vl import Lfm2VlMultimodalAdapter

            return cast(
                MultimodalRuntimeAdapter,
                Lfm2VlMultimodalAdapter.from_loaded_model(model),
            )

        return None

    def build_yoco_cache_mapping(
        self, args: dict[str, Any]
    ) -> tuple[int, dict[int, int]] | None:
        """Build the layer→cache_idx mapping for YOCO KV sharing.

        Gemma4's "You Only Cache Once" architecture only caches K/V for
        the first ``N - num_kv_shared_layers`` layers.  Shared layers
        reuse the cache of the most recent unique layer of the same
        attention type (sliding or full).

        Follows the same logic as mlx_lm's ``Gemma4TextModel.previous_kvs``
        mapping.

        Returns:
            ``(num_unique_cache_layers, {layer_idx: cache_idx})`` or
            ``None`` if the model does not use KV sharing.
        """
        num_layers = args.get("num_hidden_layers", 0)
        num_shared = args.get("num_kv_shared_layers", 0)
        if not num_shared or not num_layers:
            return None

        layer_types: list[str] = args.get("layer_types", [])
        if len(layer_types) != num_layers:
            return None

        num_unique = num_layers - num_shared

        # Map each attention type to the LAST unique layer of that type,
        # matching mlx_lm's ``kvs_by_type`` logic.
        type_to_cache_idx: dict[str, int] = {}
        for i in range(num_unique):
            type_to_cache_idx[layer_types[i]] = i

        mapping: dict[int, int] = {}
        for i in range(num_layers):
            if i < num_unique:
                mapping[i] = i
            else:
                mapping[i] = type_to_cache_idx[layer_types[i]]

        return num_unique, mapping

    def build_per_layer_kv_shapes(
        self,
        args: dict[str, Any],
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[list[int], list[int]] | None:
        """Return per-layer ``(kv_heads, head_dim)`` lists for Gemma4, else None.

        Gemma4 26B/31B mix sliding attention (``num_key_value_heads``,
        ``head_dim``) with full attention (``num_global_key_value_heads``,
        ``global_head_dim``), exposed via ``layer_types``.  Other models use
        a uniform KV shape across every layer, in which case this returns
        ``None`` and the cache path falls back to the scalar
        ``num_kv_heads`` / ``head_dim`` fields on the runner.

        Edge case: some Gemma4 checkpoints (e.g. ``gemma-4-E2B``) override
        only ``global_head_dim`` while reusing the sliding-layer KV-head
        count for full-attention layers.  In that case
        ``num_global_key_value_heads`` is absent and the full-attention
        KV-head count falls back to ``num_kv_heads`` — collapsing to a
        uniform layout would cause full-attention layers to write into
        under-sized cache slots.

        Args:
            args: Flattened model-config mapping.
            num_layers: Total number of transformer layers.
            num_kv_heads: Resolved sliding-layer KV-head count.
            head_dim: Resolved sliding-layer head_dim (pre max-with-global).

        Returns:
            ``(kv_heads_per_layer, head_dim_per_layer)`` of length
            ``num_layers``, or ``None`` when the model is uniform.

        Raises:
            ValueError: If a ``layer_types`` entry is neither
                ``"sliding_attention"`` nor ``"full_attention"``.  Unknown
                types surface loudly here instead of silently falling back
                to full-attention shapes.
        """
        layer_types = args.get("layer_types") or []
        global_head_dim = args.get("global_head_dim")
        if len(layer_types) != num_layers or not global_head_dim:
            return None

        global_kv_heads = args.get("num_global_key_value_heads")
        full_kv_heads = (
            int(global_kv_heads) if global_kv_heads is not None else int(num_kv_heads)
        )
        full_head_dim = int(global_head_dim)
        sliding_kv_heads = int(num_kv_heads)
        sliding_head_dim = int(head_dim)

        kv_heads_per_layer: list[int] = []
        head_dim_per_layer: list[int] = []
        for i, layer_type in enumerate(layer_types):
            if layer_type == "sliding_attention":
                kv_heads_per_layer.append(sliding_kv_heads)
                head_dim_per_layer.append(sliding_head_dim)
            elif layer_type == "full_attention":
                kv_heads_per_layer.append(full_kv_heads)
                head_dim_per_layer.append(full_head_dim)
            else:
                raise ValueError(
                    f"Unsupported Gemma4 layer_type at index {i}: "
                    f"{layer_type!r}.  Expected one of "
                    f"{{'sliding_attention', 'full_attention'}}."
                )
        return kv_heads_per_layer, head_dim_per_layer

    def build_sliding_window_per_layer(
        self, args: dict[str, Any], num_layers: int, *, model: Any = None
    ) -> list[int] | None:
        """Return model-authoritative per-layer sliding window sizes.

        mlx-lm's ``make_cache`` already decides which layers rotate and by how
        much (``RotatingKVCache`` versus ``KVCache``), so read it from the
        loaded ``model``. Models that share KV between layers build caches for
        the owning layers only; their explicit ``layer_types`` cover every
        layer and are used instead. Full-attention layers use ``-1``. Models
        without a ``sliding_window``, or without either source, return
        ``None``, keeping window enforcement disabled everywhere.
        """
        sliding_window = args.get("sliding_window")
        if not sliding_window:
            return None

        windows = self._sliding_windows_from_cache_factory(model, num_layers)
        if windows is not None:
            return windows

        layer_types = args.get("layer_types")
        if layer_types is None or len(layer_types) != num_layers:
            return None

        sw = int(sliding_window)
        return [sw if lt == "sliding_attention" else -1 for lt in layer_types]

    def _sliding_windows_from_cache_factory(
        self, model: Any, num_layers: int
    ) -> list[int] | None:
        """Per-layer windows from the model's own cache factory, else ``None``."""
        make_cache = (
            getattr(self.text_model(model), "make_cache", None)
            if model is not None
            else None
        )
        if make_cache is None:
            return None
        # TODO: Contribute a per-layer attention-layout API to mlx-lm, then
        # read that metadata here instead of inferring it from KV cache classes.
        from mlx_lm.models import cache as lm_cache
        from mlx_vlm.models import cache as vlm_cache

        rotating_cache_types = (
            lm_cache.RotatingKVCache,
            vlm_cache.RotatingKVCache,
        )
        full_cache_types = (lm_cache.KVCache, vlm_cache.KVCache)

        caches = make_cache()
        if len(caches) != num_layers:
            return None
        windows: list[int] = []
        for cache in caches:
            if isinstance(cache, rotating_cache_types) and cache.keep == 0:
                windows.append(int(cache.max_size))
            elif isinstance(cache, full_cache_types):
                windows.append(-1)
            else:
                return None
        return windows
