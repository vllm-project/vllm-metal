# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 multimodal adapter: encoder sidecar on the mlx_lm text backbone.

The language model is the mlx_lm ``gemma4.Model`` that vllm-metal serves
for text; ``vision_tower`` and ``embed_vision`` (plus ``audio_tower`` and
``embed_audio`` on E2B/E4B) come from :class:`Gemma4VisionSidecar`.  Video
frames are images to the same vision tower, as in vLLM and HF.  mlx_lm
multiplies ``input_embeddings`` by ``embed_scale`` inside its forward, so this
adapter hands the runner *raw* token embeddings and image/video/audio features
pre-divided by that scale: after the model's multiplication the text carries
its usual scale and the encoder rows are back at the values the embedders
produced, exactly like ``mlx_vlm.Model.get_input_embeddings``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
import torch
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.gemma4.encoder import Gemma4MediaEncoder
from vllm_metal.multimodal.gemma4.sidecar import Gemma4VisionSidecar
from vllm_metal.multimodal.text_backbone import (
    resolve_backbone_embed_tokens,
    resolve_text_backbone,
)

logger = init_logger(__name__)


def _factor_near_sqrt(n: int) -> tuple[int, int]:
    """Split ``n`` into ``(a, b)`` with ``a`` the largest divisor of ``n`` that
    is ``<= sqrt(n)`` (e.g. 280 -> (14, 20))."""
    a = math.isqrt(n)
    while a > 1 and n % a != 0:
        a -= 1
    return a, n // a


@dataclass(frozen=True)
class Gemma4VisionEncodeResult:
    """Projected image/video/audio embeddings for one feature, pre-divided by embed_scale."""

    hidden_states: mx.array
    deepstack_visual_embeds: Sequence[mx.array] | None = None


class Gemma4MultimodalAdapter:
    """``MultimodalRuntimeAdapter`` for Gemma 4 on the text backbone."""

    forward_ready: bool = True
    requires_explicit_positions: bool = False
    supplies_segment_positions: bool = False
    """Gemma 4 uses plain 1-D RoPE from ``ctx.offsets``; mlx_lm ``rope``
    modules reject caller-supplied positions."""
    text_path_selective_logits_ok: bool = True
    """``text_model()`` is the very object the runner profiles for the
    split backbone/head path."""

    def __init__(
        self,
        *,
        text_model: Any,
        backbone: Any,
        sidecar: Gemma4VisionSidecar,
        embed_dtype: mx.Dtype,
        bidirectional_layer_kinds: frozenset[str] = frozenset(),
        max_image_soft_tokens: int | None = None,
    ) -> None:
        self._text_model = text_model
        self._backbone = backbone
        self._sidecar = sidecar
        self._encoder = Gemma4MediaEncoder(sidecar, pixel_dtype=sidecar.pixel_dtype)
        self._embed_dtype = embed_dtype
        if max_image_soft_tokens is not None:
            tower_default = getattr(sidecar.vision_tower, "default_output_length", None)
            if tower_default is not None and max_image_soft_tokens > int(tower_default):
                logger.info(
                    "Metal: Gemma 4 profiling sizes the maximal image at %d "
                    "soft tokens from mm_processor_kwargs (tower default %d); "
                    "the processor admits images up to that size",
                    max_image_soft_tokens,
                    int(tower_default),
                )
        # ``None`` keeps the tower default; ``profile_features`` resolves it
        # from the tower itself.
        self._max_image_soft_tokens = max_image_soft_tokens
        self.bidirectional_layer_kinds = bidirectional_layer_kinds
        """Layer kinds ("sliding", "full") whose image-block rows attend
        bidirectionally (HF: only sliding layers when
        ``use_bidirectional_attention == "vision"``)."""
        # mlx_lm multiplies bf16 embeddings by the python float ``embed_scale``;
        # MLX casts that scalar to the array dtype first (bf16(53.066) == 53.0
        # for the 26B model), so divide by the same rounded value.
        self._embed_scale_rounded = float(
            mx.array(float(backbone.embed_scale), dtype=embed_dtype).item()
        )
        self._pad_token_id = int(
            getattr(getattr(backbone, "config", None), "pad_token_id", 0) or 0
        )

    @classmethod
    def from_loaded(
        cls,
        text_model: Any,
        sidecar: Gemma4VisionSidecar,
        *,
        bidirectional_attention: str | None,
        max_image_soft_tokens: int | None = None,
    ) -> Gemma4MultimodalAdapter:
        """Resolve the mlx_lm backbone at load time; drift raises here.

        ``bidirectional_attention`` is the HF ``text_config.use_bidirectional_attention``
        value; the mlx_lm ``ModelArgs`` do not carry it.
        """
        if bidirectional_attention == "vision":
            kinds = frozenset({"sliding"})
        elif bidirectional_attention is None:
            kinds = frozenset()
            logger.info(
                "Metal: Gemma 4 checkpoint has no use_bidirectional_attention; "
                "image tokens attend causally"
            )
        else:
            raise RuntimeError(
                "Gemma 4 vision sidecar: use_bidirectional_attention="
                f"{bidirectional_attention!r} is not supported (only 'vision' or None)"
            )
        language_model = getattr(text_model, "language_model", None)
        backbone = resolve_text_backbone(language_model, owner="mlx-lm")
        embed_tokens = resolve_backbone_embed_tokens(backbone, owner="mlx-lm")
        if not hasattr(backbone, "embed_scale"):
            raise RuntimeError(
                "Gemma4TextModel.embed_scale missing; mlx-lm version drift detected."
            )
        probe = embed_tokens(mx.zeros((1, 1), dtype=mx.int32))
        return cls(
            text_model=text_model,
            backbone=backbone,
            sidecar=sidecar,
            embed_dtype=probe.dtype,
            bidirectional_layer_kinds=kinds,
            max_image_soft_tokens=max_image_soft_tokens,
        )

    @property
    def embed_scale_rounded(self) -> float:
        return self._embed_scale_rounded

    def text_model(self) -> Any:
        return self._text_model

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        """Raw token embeddings; the mlx_lm forward applies ``embed_scale``."""
        return self._backbone.embed_tokens(input_ids)

    def encode_multimodal(
        self, features: list[MultiModalFeatureSpec]
    ) -> list[Gemma4VisionEncodeResult]:
        outputs: list[Gemma4VisionEncodeResult] = []
        for feature in features:
            projected = self._encoder.encode(feature)
            scaled = (projected.astype(mx.float32) / self._embed_scale_rounded).astype(
                self._embed_dtype
            )
            outputs.append(Gemma4VisionEncodeResult(hidden_states=scaled))
        return outputs

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        """Plain sequential positions, broadcast to the ``(3, 1, L)`` M-RoPE shape."""
        for feature in mm_features:
            self._encoder.validate_feature(feature, require_data=False)
        seq_len = len(input_tokens)
        if seq_len == 0:
            return mx.zeros((3, 1, 0), dtype=mx.int32), 0
        positions = mx.arange(seq_len, dtype=mx.int32)
        return mx.broadcast_to(positions[None, None, :], (3, 1, seq_len)), 0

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
        """Run the mlx_lm model on runner-built embeddings.

        ``position_ids`` is unused: RoPE comes from the paged context.
        """
        del position_ids
        input_ids = self._lm_input_ids(
            input_ids, visual_pos_masks, deepstack_visual_embeds
        )
        return self._text_model(input_ids, cache=cache, input_embeddings=inputs_embeds)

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
        del position_ids
        input_ids = self._lm_input_ids(
            input_ids, visual_pos_masks, deepstack_visual_embeds
        )
        return self._backbone(input_ids, cache=cache, input_embeddings=inputs_embeds)

    def _lm_input_ids(
        self,
        input_ids: mx.array,
        visual_pos_masks: Any | None,
        deepstack_visual_embeds: Any | None,
    ) -> mx.array:
        if deepstack_visual_embeds is not None:
            raise RuntimeError(
                "Gemma 4 has no deepstack residuals; refusing to drop "
                "deepstack_visual_embeds silently."
            )
        if visual_pos_masks is None:
            return input_ids
        # HF looks up per-layer inputs (E2B/E4B) with pad ids at image positions.
        return mx.where(visual_pos_masks, self._pad_token_id, input_ids)

    def profile_features(self) -> list[MultiModalFeatureSpec]:
        """One maximal image feature for ``profile_run``, sized from the loaded tower.

        The geometry (patch count, patch dim, pooled grid) is derived from
        ``self._sidecar.vision_tower`` rather than hardcoded, so the profiled
        input always matches the checkpoint actually loaded. mlx-vlm's
        ``VisionPooler`` bins patches into a pooling grid *by position*
        (``kernel_idx = floor(x / k) + (max_x // k) * floor(y / k)``, ``k =
        pooling_kernel_size``); both grid dimensions must be exact multiples
        of ``k`` or patches from different bins alias into the same output
        row, silently pooling to fewer than the expected number of rows. Real
        images never hit this: ``Gemma4ImageProcessor`` always pads both
        dimensions to a multiple of ``patch_size * pooling_kernel_size``.

        ``max_soft_tokens`` from ``mm_processor_kwargs`` raises the accepted
        image size above the tower default (that value reaches the processor
        only, never the loaded tower), so the profiled image is sized from
        ``self._max_image_soft_tokens`` when the caller supplies one — the
        largest image the request path admits — rather than the tower's
        ``default_output_length``.
        """
        tower = self._sidecar.vision_tower
        k = int(tower.pooling_kernel_size)
        patch = int(tower.patch_size)
        num_embeds = (
            self._max_image_soft_tokens
            if self._max_image_soft_tokens is not None
            else int(tower.default_output_length)
        )
        if num_embeds == int(tower.default_output_length):
            num_patches = int(tower.max_patches)
        else:
            # ``max_soft_tokens`` reaches the processor but never the loaded
            # tower, so the raised patch budget scales with k**2 exactly the
            # way the processor derives it from max_soft_tokens.
            num_patches = num_embeds * k * k
        a, b = _factor_near_sqrt(num_embeds)
        rows, cols = a * k, b * k
        if rows * cols != num_patches:
            raise RuntimeError(
                f"Gemma 4 vision tower geometry mismatch: a pooled grid of "
                f"{a}x{b} cells at pooling_kernel_size={k} needs {rows * cols} "
                f"patches, but the tower reports max_patches={num_patches} "
                f"(default_output_length={num_embeds})."
            )
        patch_dim = 3 * patch * patch
        grid_y, grid_x = np.mgrid[0:rows, 0:cols]
        positions = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1).astype(np.int64)
        field = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        pixels_elem = field.build_elems(
            "pixel_values",
            torch.zeros((1, num_patches, patch_dim), dtype=torch.float32),
        )[0]
        positions_elem = field.build_elems(
            "pixel_position_ids", torch.from_numpy(positions)[None]
        )[0]
        item = MultiModalKwargsItem(
            {"pixel_values": pixels_elem, "pixel_position_ids": positions_elem}
        )
        return [
            MultiModalFeatureSpec(
                data=item,
                modality="image",
                identifier="gemma4-profile-image",
                mm_position=PlaceholderRange(offset=0, length=num_embeds),
            )
        ]
