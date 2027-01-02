# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen3.5-4B multimodal helpers and adapter capabilities."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem
from vllm.multimodal.video_prune import evs, vidcom2

from vllm_metal.multimodal import (
    MultiModalFeatureSpec,
    PlaceholderRange,
    merge_multimodal_embeddings,
)
from vllm_metal.multimodal.mrope import place_encoder_mrope_positions
from vllm_metal.multimodal.qwen3_vl import (
    Qwen3VLMultimodalAdapter,
    Qwen3VLVideoPruning,
)
from vllm_metal.multimodal.qwen3_vl.adapter import _VisionTokenIds
from vllm_metal.tensor_bridge import torch_to_mlx

# Qwen3-VL's mm_features-driven helper reads image sequence length and media
# offsets from mm_features; the concrete token ids are irrelevant in these
# focused image-only tests.
_TEXT_TOKEN_ID = 1
_IMAGE_PLACEHOLDER_TOKEN_ID = 2
_SPATIAL_MERGE_SIZE = 2
_IMAGE_GRID_THW_2X2 = (1, 4, 4)
_IMAGE_TOKEN_COUNT_2X2 = 4


def _adapter(spatial_merge_size: int = _SPATIAL_MERGE_SIZE) -> Qwen3VLMultimodalAdapter:
    return Qwen3VLMultimodalAdapter(spatial_merge_size=spatial_merge_size)


def _grid_item(
    *,
    key: str,
    modality: str,
    grid_thw: tuple[int, ...],
) -> MultiModalKwargsItem:
    field_config = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
    field_elem = field_config.build_elems(key, torch.tensor([grid_thw]))[0]
    return MultiModalKwargsItem({key: field_elem})


def _feature(
    *,
    offset: int,
    length: int,
    grid_thw: tuple[int, ...] = _IMAGE_GRID_THW_2X2,
    modality: str = "image",
) -> MultiModalFeatureSpec:
    field_modality = "video" if modality == "video" else "image"
    key = "video_grid_thw" if modality == "video" else "image_grid_thw"
    return MultiModalFeatureSpec(
        data=_grid_item(key=key, modality=field_modality, grid_thw=grid_thw),
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _single_image_tokens(*, text_before: int, text_after: int) -> list[int]:
    return (
        [_TEXT_TOKEN_ID] * text_before
        + [_IMAGE_PLACEHOLDER_TOKEN_ID] * _IMAGE_TOKEN_COUNT_2X2
        + [_TEXT_TOKEN_ID] * text_after
    )


class TestQwen3VLMultimodalAdapterValidation:
    def test_invalid_spatial_merge_size_raises(self) -> None:
        with pytest.raises(ValueError, match="spatial_merge_size must be positive"):
            _adapter(spatial_merge_size=0)

    @pytest.mark.parametrize(
        ("feature", "error_type", "match"),
        [
            pytest.param(
                _feature(
                    offset=0,
                    length=_IMAGE_TOKEN_COUNT_2X2,
                    grid_thw=(1, 4),
                ),
                ValueError,
                "image_grid_thw must contain exactly 3",
                id="bad-grid-shape",
            ),
            pytest.param(
                _feature(
                    offset=0,
                    length=_IMAGE_TOKEN_COUNT_2X2 - 1,
                ),
                ValueError,
                "image_grid_thw implies 4",
                id="embed-count-mismatch",
            ),
            pytest.param(
                _feature(
                    offset=0,
                    length=_IMAGE_TOKEN_COUNT_2X2,
                    modality="video",
                ),
                NotImplementedError,
                "frame token ids",
                id="video-without-frame-token-ids",
            ),
            pytest.param(
                _feature(
                    offset=0,
                    length=_IMAGE_TOKEN_COUNT_2X2,
                    modality="image_embeds",
                ),
                ValueError,
                "Unsupported modality: image_embeds",
                id="unsupported-modality",
            ),
        ],
    )
    def test_invalid_image_features_raise(
        self,
        feature: MultiModalFeatureSpec,
        error_type: type[Exception],
        match: str,
    ) -> None:
        tokens = [_IMAGE_PLACEHOLDER_TOKEN_ID] * _IMAGE_TOKEN_COUNT_2X2

        with pytest.raises(error_type, match=match) as exc_info:
            _adapter().get_mrope_input_positions(tokens, [feature])
        assert feature.identifier in str(exc_info.value)


class TestQwen3VLMultimodalAdapterPositions:
    def test_empty_positions_carry_batch_axis(self) -> None:
        positions, delta = _adapter().get_mrope_input_positions([], [])

        assert positions.shape == (3, 1, 0)
        assert delta == 0

    def test_text_only_positions(self) -> None:
        positions, delta = _adapter().get_mrope_input_positions(
            [_TEXT_TOKEN_ID] * 4,
            [],
        )
        assert positions.shape == (3, 1, 4)
        assert positions.tolist() == [[[0, 1, 2, 3]]] * 3
        assert delta == 0

    @pytest.mark.parametrize(
        ("text_before", "text_after", "expected_rows", "expected_delta"),
        [
            pytest.param(
                0,
                6,
                [
                    [0, 0, 0, 0, 2, 3, 4, 5, 6, 7],
                    [0, 0, 1, 1, 2, 3, 4, 5, 6, 7],
                    [0, 1, 0, 1, 2, 3, 4, 5, 6, 7],
                ],
                -2,
                id="image-at-start",
            ),
            pytest.param(
                2,
                2,
                [
                    [0, 1, 2, 2, 2, 2, 4, 5],
                    [0, 1, 2, 2, 3, 3, 4, 5],
                    [0, 1, 2, 3, 2, 3, 4, 5],
                ],
                -2,
                id="image-in-middle",
            ),
            pytest.param(
                4,
                0,
                [
                    [0, 1, 2, 3, 4, 4, 4, 4],
                    [0, 1, 2, 3, 4, 4, 5, 5],
                    [0, 1, 2, 3, 4, 5, 4, 5],
                ],
                -2,
                id="image-at-end",
            ),
        ],
    )
    def test_single_image_positions(
        self,
        text_before: int,
        text_after: int,
        expected_rows: list[list[int]],
        expected_delta: int,
    ) -> None:
        tokens = _single_image_tokens(
            text_before=text_before,
            text_after=text_after,
        )
        feature = _feature(
            offset=text_before,
            length=_IMAGE_TOKEN_COUNT_2X2,
        )

        positions, delta = _adapter().get_mrope_input_positions(tokens, [feature])

        assert positions.shape == (3, 1, len(tokens))
        assert positions.tolist() == [[row] for row in expected_rows]
        assert delta == expected_delta

    def test_video_positions_place_each_frame_on_its_own_grid(self) -> None:
        """Two 2x2 frames with timestamp text between them: each frame gets
        grid positions, and the delimiters and timestamps between frames stay
        sequential text, as upstream vLLM lays a Qwen3-VL video out."""
        text, timestamp, video, start, end = 1, 6, 3, 4, 5
        frame = [timestamp, start, video, video, video, video, end]
        tokens = [text, text] + frame + frame + [text]
        is_embed = torch.tensor([t == video for t in frame + frame])
        feature = MultiModalFeatureSpec(
            data=_grid_item(key="video_grid_thw", modality="video", grid_thw=(2, 4, 4)),
            modality="video",
            identifier="video-2",
            mm_position=PlaceholderRange(
                offset=2, length=len(frame) * 2, is_embed=is_embed
            ),
        )
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_token_ids=_VisionTokenIds(
                video_token_id=video,
                vision_start_token_id=start,
                vision_end_token_id=end,
            ),
        )

        positions, delta = adapter.get_mrope_input_positions(tokens, [feature])

        assert positions.tolist() == [
            [[0, 1, 2, 3, 4, 4, 4, 4, 6, 7, 8, 9, 9, 9, 9, 11, 12]],
            [[0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 9, 10, 10, 11, 12]],
            [[0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 10, 9, 10, 11, 12]],
        ]
        assert delta == 13 - len(tokens)

    def test_multi_image_positions_preserve_feature_offsets(self) -> None:
        tokens = (
            [_TEXT_TOKEN_ID]
            + [_IMAGE_PLACEHOLDER_TOKEN_ID] * _IMAGE_TOKEN_COUNT_2X2
            + [_TEXT_TOKEN_ID]
            + [_IMAGE_PLACEHOLDER_TOKEN_ID] * _IMAGE_TOKEN_COUNT_2X2
            + [_TEXT_TOKEN_ID]
        )
        features = [
            _feature(offset=6, length=_IMAGE_TOKEN_COUNT_2X2),
            _feature(offset=1, length=_IMAGE_TOKEN_COUNT_2X2),
        ]

        positions, delta = _adapter().get_mrope_input_positions(tokens, features)

        assert positions.shape == (3, 1, len(tokens))
        assert positions.tolist() == [
            [[0, 1, 1, 1, 1, 3, 4, 4, 4, 4, 6]],
            [[0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6]],
            [[0, 1, 2, 1, 2, 3, 4, 5, 4, 5, 6]],
        ]
        assert delta == -4


class _RecordingVisionTower:
    """Records its calls and returns deterministic ``(hidden, deepstack)`` pairs.

    Exposes ``patch_embed.proj.weight.dtype`` so the adapter's input-dtype
    cast — mirroring ``mlx_vlm.Model.get_input_embeddings`` — has a real
    target to read.
    """

    def __init__(
        self,
        hidden_factory: Any | None = None,
        deepstack_factory: Any | None = None,
        *,
        weight_dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.calls: list[tuple[Any, Any]] = []
        self._hidden_factory = hidden_factory or (
            lambda call_idx: mx.full((4, 8), float(call_idx), dtype=mx.float32)
        )
        self._deepstack_factory = deepstack_factory or (lambda call_idx: None)
        # ``mlx_vlm.Model.get_input_embeddings`` reads
        # ``vision_tower.patch_embed.proj.weight.dtype``; mirror that path.
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=mx.zeros((1,), dtype=weight_dtype))
        )

    def __call__(self, pixel_values: Any, grid_thw: Any) -> tuple[mx.array, Any]:
        self.calls.append((pixel_values, grid_thw))
        call_idx = len(self.calls) - 1
        return self._hidden_factory(call_idx), self._deepstack_factory(call_idx)


def _vision_feature(
    *,
    offset: int = 0,
    length: int = _IMAGE_TOKEN_COUNT_2X2,
    grid_thw: tuple[int, ...] = _IMAGE_GRID_THW_2X2,
    pixel_rows: int | None = None,
    modality: str = "image",
) -> MultiModalFeatureSpec:
    """Build a feature with both ``pixel_values`` and ``image_grid_thw`` fields."""
    if pixel_rows is None:
        pixel_rows = length
    field_config = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
    grid_elem = field_config.build_elems("image_grid_thw", torch.tensor([grid_thw]))[0]
    pixel_elem = field_config.build_elems(
        "pixel_values", torch.zeros((1, pixel_rows, 8), dtype=torch.float32)
    )[0]
    data = MultiModalKwargsItem(
        {"image_grid_thw": grid_elem, "pixel_values": pixel_elem}
    )
    return MultiModalFeatureSpec(
        data=data,
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


class TestQwen3VLMultimodalAdapterEncodeMultimodal:
    def test_calls_vision_tower_and_preserves_deepstack(self) -> None:
        deepstack = [mx.full((4, 8), 9.0, dtype=mx.float32)]
        tower = _RecordingVisionTower(deepstack_factory=lambda _: deepstack)
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )
        feature = _vision_feature()

        outputs = adapter.encode_multimodal([feature])

        assert len(outputs) == 1
        assert outputs[0].hidden_states.shape == (4, 8)
        assert outputs[0].hidden_states.tolist() == [[0.0] * 8] * 4
        assert outputs[0].deepstack_visual_embeds is deepstack
        assert len(tower.calls) == 1

    def test_returns_one_output_per_feature(self) -> None:
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )
        features = [
            _vision_feature(offset=0),
            _vision_feature(offset=10),
        ]

        outputs = adapter.encode_multimodal(features)

        assert len(outputs) == 2
        assert outputs[0].hidden_states.tolist()[0][0] == 0.0
        assert outputs[1].hidden_states.tolist()[0][0] == 1.0
        assert len(tower.calls) == 2

    def test_passes_mlx_arrays_to_vision_tower(self) -> None:
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )

        adapter.encode_multimodal([_vision_feature()])

        pixel_values, grid_thw = tower.calls[0]
        assert isinstance(pixel_values, mx.array)
        assert isinstance(grid_thw, mx.array)

    def test_reshapes_grid_thw_to_two_dim_for_vision_tower(self) -> None:
        """vLLM batched fields deliver ``(3,)``; tower indexes ``grid_thw[:, 1:]``."""
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )

        adapter.encode_multimodal([_vision_feature(grid_thw=_IMAGE_GRID_THW_2X2)])

        _, grid_thw = tower.calls[0]
        assert grid_thw.shape == (1, 3)
        assert grid_thw.tolist() == [list(_IMAGE_GRID_THW_2X2)]

    @pytest.mark.parametrize(
        "weight_dtype",
        [mx.float16, mx.bfloat16, mx.float32],
    )
    def test_casts_pixel_values_to_vision_tower_weight_dtype(
        self,
        weight_dtype: mx.Dtype,
    ) -> None:
        tower = _RecordingVisionTower(weight_dtype=weight_dtype)
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )

        adapter.encode_multimodal([_vision_feature()])

        pixel_values, _ = tower.calls[0]
        assert pixel_values.dtype == weight_dtype

    def test_encodes_video_feature_from_video_fields(self) -> None:
        """Video frames go through the same tower, read from the video keys."""
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )
        field_config = MultiModalFieldConfig.batched("video", keep_on_cpu=True)
        data = MultiModalKwargsItem(
            {
                "video_grid_thw": field_config.build_elems(
                    "video_grid_thw", torch.tensor([(2, 4, 4)])
                )[0],
                "pixel_values_videos": field_config.build_elems(
                    "pixel_values_videos", torch.ones((1, 32, 8), dtype=torch.float32)
                )[0],
            }
        )
        feature = MultiModalFeatureSpec(
            data=data,
            modality="video",
            identifier="video-0",
            mm_position=PlaceholderRange(offset=0, length=8),
        )

        outputs = adapter.encode_multimodal([feature])

        assert len(outputs) == 1
        pixel_values, grid_thw = tower.calls[0]
        assert pixel_values.shape == (32, 8)
        assert mx.all(pixel_values == 1).item()
        assert grid_thw.tolist() == [[2, 4, 4]]

    def test_raises_on_unsupported_modality(self) -> None:
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )
        feature = _vision_feature()
        feature = MultiModalFeatureSpec(
            data=feature.data,
            modality="audio",
            identifier=feature.identifier,
            mm_position=feature.mm_position,
        )

        with pytest.raises(ValueError, match="image and video features") as exc_info:
            adapter.encode_multimodal([feature])
        assert feature.identifier in str(exc_info.value)

    def test_raises_when_vision_tower_is_none(self) -> None:
        adapter = Qwen3VLMultimodalAdapter(spatial_merge_size=_SPATIAL_MERGE_SIZE)

        with pytest.raises(RuntimeError, match="vision_tower not loaded"):
            adapter.encode_multimodal([_vision_feature()])

    def test_raises_on_missing_feature_data(self) -> None:
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
        )
        feature = MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier="image-0",
            mm_position=PlaceholderRange(offset=0, length=4),
        )

        with pytest.raises(ValueError, match="feature.data is required") as exc_info:
            adapter.encode_multimodal([feature])
        assert feature.identifier in str(exc_info.value)


_TINY_PATCH_SIZE = 4


def _cached_image_feature(
    pixel_dtype: torch.dtype, offset: int = 0
) -> MultiModalFeatureSpec:
    """One image as vLLM's multimodal cache holds it (Qwen2-VL field layout)."""
    grid = torch.tensor([_IMAGE_GRID_THW_2X2])
    pixels = torch.rand(
        (int(grid.prod()), 3 * 2 * _TINY_PATCH_SIZE**2),
        generator=torch.Generator().manual_seed(0),
    )
    pixel_field = MultiModalFieldConfig.flat_from_sizes("image", grid.prod(-1))
    grid_field = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
    item = MultiModalKwargsItem(
        {
            "pixel_values": pixel_field.build_elems(
                "pixel_values", pixels.to(pixel_dtype)
            )[0],
            "image_grid_thw": grid_field.build_elems("image_grid_thw", grid)[0],
        }
    )
    return MultiModalFeatureSpec(
        data=item,
        modality="image",
        identifier="image-cached",
        mm_position=PlaceholderRange(offset=offset, length=_IMAGE_TOKEN_COUNT_2X2),
    )


class TestEncodeLeavesCachedInputsIntact:
    @pytest.mark.parametrize(
        "pixel_dtype",
        # vLLM delivers pixels in the model dtype: bf16 under --dtype auto,
        # fp16 under --dtype float16, while the tower keeps its bf16 weights.
        [torch.bfloat16, torch.float16],
        ids=["dtype-auto", "dtype-float16"],
    )
    def test_reencoding_a_cached_item_gives_the_same_rows(
        self, pixel_dtype: torch.dtype
    ) -> None:
        # vLLM hands the same item to every later request with this image,
        # and a request re-encodes it once the encoder cache has evicted the
        # output.  Casting fp16 pixels for the bf16 tower keeps the item size,
        # so MLX may run the cast in place of a donated input buffer.
        from mlx_vlm.models.qwen3_vl.config import VisionConfig
        from mlx_vlm.models.qwen3_vl.vision import VisionModel

        tower = VisionModel(
            VisionConfig(
                depth=1,
                hidden_size=16,
                intermediate_size=32,
                out_hidden_size=16,
                num_heads=2,
                patch_size=_TINY_PATCH_SIZE,
                num_position_embeddings=16,
                deepstack_visual_indexes=[0],
            )
        )
        tower.set_dtype(mx.bfloat16)  # mlx-community towers ship bf16 weights
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE, vision_tower=tower
        )
        feature = _cached_image_feature(pixel_dtype)
        assert feature.data is not None
        pixels = feature.data["pixel_values"].data
        grid = feature.data["image_grid_thw"].data
        original_pixels, original_grid = pixels.clone(), grid.clone()

        [first] = adapter.encode_multimodal([feature])
        mx.eval(first.hidden_states, first.deepstack_visual_embeds)
        [second] = adapter.encode_multimodal([feature])
        mx.eval(second.hidden_states, second.deepstack_visual_embeds)

        assert torch.equal(pixels, original_pixels)
        assert torch.equal(grid, original_grid)
        assert mx.array_equal(first.hidden_states, second.hidden_states).item()


class _RecordingLanguageModel:
    """Captures call kwargs for ``call_lm`` assertions.

    Mirrors mlx_vlm 0.4.x's ``LanguageModel.__call__`` shape: ``inputs_embeds``
    is a named parameter so signature sniffing finds it.  ``self.model.embed_tokens``
    mirrors the bottom-level embedding callable the real LM exposes.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.embed_calls: list[mx.array] = []

        def _embed(input_ids: mx.array) -> mx.array:
            self.embed_calls.append(input_ids)
            return input_ids

        self.model = _RecordingBackbone(embed_tokens=_embed)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
    ) -> str:
        self.calls.append(
            {
                "inputs": inputs,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
            }
        )
        return "lm-output"


class _LegacyLanguageModel:
    """LM that uses the older ``input_embeddings`` keyword."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(embed_tokens=lambda input_ids: input_ids)

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
    ) -> str:
        return "legacy-output"


class _UnknownLanguageModel:
    """LM that exposes neither supported embeds keyword."""

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> str:
        return "no-embeds"


class _DeepstackLanguageModel:
    """Mirrors mlx_vlm 0.5.x Qwen3-VL ``LanguageModel.__call__``.

    Declares ``visual_pos_masks`` and ``deepstack_visual_embeds`` as named
    parameters so the deepstack detector flips to True.  Records the kwargs
    each call receives.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.model = _RecordingBackbone()

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> str:
        self.calls.append(
            {
                "inputs": inputs,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
            }
        )
        return "deepstack-output"


class _RecordingBackbone:
    """Headless ``language_model.model`` stub for ``call_lm_hidden_states``.

    Declares ``inputs_embeds`` (and the deepstack pair) as named parameters
    so ``_detect_embeds_kwarg`` sniffs it the same way as the real inner
    model, and records the kwargs each call receives.
    """

    def __init__(self, embed_tokens: Any | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.embed_tokens = (
            embed_tokens if embed_tokens is not None else (lambda input_ids: input_ids)
        )

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> str:
        self.calls.append(
            {
                "inputs": inputs,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
            }
        )
        return "hidden-states"


class _KwargsOnlyLanguageModel:
    """LM with ``inputs_embeds`` plus ``**kwargs`` — qwen3_5 0.4.x shape.

    Catches deepstack-named kwargs into the catch-all rather than via
    explicit parameters, so ``_detect_deepstack_kwargs`` should return
    False and the adapter must omit deepstack kwargs entirely.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.model = SimpleNamespace(embed_tokens=lambda input_ids: input_ids)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
        **kwargs: Any,
    ) -> str:
        self.calls.append(
            {
                "inputs": inputs,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
                "extra": dict(kwargs),
            }
        )
        return "kwargs-only-output"


class TestQwen3VLMultimodalAdapterDetectEmbedsKwarg:
    def test_detects_inputs_embeds(self) -> None:
        kwarg = Qwen3VLMultimodalAdapter._detect_embeds_kwarg(_RecordingLanguageModel())
        assert kwarg == "inputs_embeds"

    def test_detects_input_embeddings(self) -> None:
        kwarg = Qwen3VLMultimodalAdapter._detect_embeds_kwarg(_LegacyLanguageModel())
        assert kwarg == "input_embeddings"

    def test_raises_on_drift(self) -> None:
        with pytest.raises(RuntimeError, match="mlx_vlm version drift"):
            Qwen3VLMultimodalAdapter._detect_embeds_kwarg(_UnknownLanguageModel())


class TestQwen3VLMultimodalAdapterDetectDeepstackKwargs:
    def test_detects_explicit_deepstack_params(self) -> None:
        assert (
            Qwen3VLMultimodalAdapter._detect_deepstack_kwargs(_DeepstackLanguageModel())
            is True
        )

    def test_rejects_kwargs_catch_all(self) -> None:
        assert (
            Qwen3VLMultimodalAdapter._detect_deepstack_kwargs(
                _KwargsOnlyLanguageModel()
            )
            is False
        )

    def test_rejects_lm_missing_both_params(self) -> None:
        assert (
            Qwen3VLMultimodalAdapter._detect_deepstack_kwargs(_RecordingLanguageModel())
            is False
        )

    def test_rejects_when_only_one_param_present(self) -> None:
        class _PartialDeepstackLM:
            def __call__(
                self,
                inputs: mx.array,
                inputs_embeds: mx.array | None = None,
                visual_pos_masks: Any | None = None,
            ) -> None:
                return None

        assert (
            Qwen3VLMultimodalAdapter._detect_deepstack_kwargs(_PartialDeepstackLM())
            is False
        )


class TestQwen3VLMultimodalAdapterCallLm:
    def test_passes_sniffed_kwarg_to_language_model(self) -> None:
        lm = _RecordingLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
        )
        input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
        inputs_embeds = mx.zeros((1, 3, 8), dtype=mx.float32)
        position_ids = mx.zeros((3, 1, 3), dtype=mx.int32)

        output = adapter.call_lm(input_ids, inputs_embeds, [None], position_ids)

        assert output == "lm-output"
        assert len(lm.calls) == 1
        call = lm.calls[0]
        assert "inputs_embeds" in call
        assert call["inputs_embeds"] is inputs_embeds
        assert call["position_ids"] is position_ids
        assert call["cache"] == [None]

    def test_routes_through_legacy_input_embeddings_kwarg(self) -> None:
        captured: dict[str, Any] = {}

        class _Capture:
            def __call__(
                self,
                inputs: mx.array,
                input_embeddings: mx.array | None = None,
                cache: list[Any] | None = None,
                position_ids: mx.array | None = None,
            ) -> None:
                captured["input_embeddings"] = input_embeddings

        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=_Capture(),
            embeds_kwarg="input_embeddings",
        )
        inputs_embeds = mx.zeros((1, 1, 8), dtype=mx.float32)

        adapter.call_lm(
            mx.array([[1]], dtype=mx.int32),
            inputs_embeds,
            [None],
            mx.zeros((3, 1, 1), dtype=mx.int32),
        )

        assert captured["input_embeddings"] is inputs_embeds

    def test_raises_when_language_model_missing(self) -> None:
        adapter = Qwen3VLMultimodalAdapter(spatial_merge_size=_SPATIAL_MERGE_SIZE)

        with pytest.raises(RuntimeError, match="language_model not loaded"):
            adapter.call_lm(
                mx.array([[1]], dtype=mx.int32),
                mx.zeros((1, 1, 8), dtype=mx.float32),
                [None],
                mx.zeros((3, 1, 1), dtype=mx.int32),
            )

    def test_raises_when_embeds_kwarg_not_detected(self) -> None:
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=_RecordingLanguageModel(),
        )

        with pytest.raises(RuntimeError, match="embeds_kwarg not detected"):
            adapter.call_lm(
                mx.array([[1]], dtype=mx.int32),
                mx.zeros((1, 1, 8), dtype=mx.float32),
                [None],
                mx.zeros((3, 1, 1), dtype=mx.int32),
            )

    def test_omits_deepstack_kwargs_when_unsupported_and_none(self) -> None:
        lm = _KwargsOnlyLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=False,
        )

        adapter.call_lm(
            mx.array([[1, 2, 3]], dtype=mx.int32),
            mx.zeros((1, 3, 8), dtype=mx.float32),
            [None],
            mx.zeros((3, 1, 3), dtype=mx.int32),
            visual_pos_masks=mx.array([[True, False, True]]),
            deepstack_visual_embeds=None,
        )

        assert len(lm.calls) == 1
        assert lm.calls[0]["extra"] == {}

    def test_raises_when_unsupported_lm_receives_deepstack_residuals(self) -> None:
        lm = _KwargsOnlyLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=False,
        )

        with pytest.raises(RuntimeError, match="deepstack_visual_embeds were produced"):
            adapter.call_lm(
                mx.array([[1, 2, 3]], dtype=mx.int32),
                mx.zeros((1, 3, 8), dtype=mx.float32),
                [None],
                mx.zeros((3, 1, 3), dtype=mx.int32),
                visual_pos_masks=mx.array([[True, False, True]]),
                deepstack_visual_embeds=[mx.zeros((1, 2, 8))],
            )
        assert lm.calls == []

    def test_forwards_deepstack_kwargs_when_supported(self) -> None:
        lm = _DeepstackLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=True,
        )
        visual_pos_masks = mx.array([[True, False, True]])
        deepstack_visual_embeds = [mx.zeros((1, 2, 8))]

        adapter.call_lm(
            mx.array([[1, 2, 3]], dtype=mx.int32),
            mx.zeros((1, 3, 8), dtype=mx.float32),
            [None],
            mx.zeros((3, 1, 3), dtype=mx.int32),
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )

        assert len(lm.calls) == 1
        call = lm.calls[0]
        assert call["visual_pos_masks"] is visual_pos_masks
        assert call["deepstack_visual_embeds"] is deepstack_visual_embeds

    def test_passes_none_deepstack_kwargs_when_supported_and_unset(self) -> None:
        lm = _DeepstackLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=True,
        )

        adapter.call_lm(
            mx.array([[1]], dtype=mx.int32),
            mx.zeros((1, 1, 8), dtype=mx.float32),
            [None],
            mx.zeros((3, 1, 1), dtype=mx.int32),
        )

        assert len(lm.calls) == 1
        assert lm.calls[0]["visual_pos_masks"] is None
        assert lm.calls[0]["deepstack_visual_embeds"] is None


class TestQwen3VLMultimodalAdapterCallLmHiddenStates:
    def test_calls_backbone_without_head(self) -> None:
        lm = _RecordingLanguageModel()
        backbone = _RecordingBackbone()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            backbone=backbone,
            backbone_embeds_kwarg="inputs_embeds",
        )
        input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
        inputs_embeds = mx.zeros((1, 3, 8), dtype=mx.float32)
        position_ids = mx.zeros((3, 1, 3), dtype=mx.int32)

        output = adapter.call_lm_hidden_states(
            input_ids, inputs_embeds, [None], position_ids
        )

        assert output == "hidden-states"
        assert lm.calls == []
        assert len(backbone.calls) == 1
        call = backbone.calls[0]
        assert call["inputs_embeds"] is inputs_embeds
        assert call["position_ids"] is position_ids
        assert call["cache"] == [None]

    def test_forwards_deepstack_kwargs_when_supported(self) -> None:
        lm = _DeepstackLanguageModel()
        backbone = _RecordingBackbone()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=True,
            backbone=backbone,
            backbone_embeds_kwarg="inputs_embeds",
        )
        visual_pos_masks = mx.array([[True, False, True]])
        deepstack_visual_embeds = [mx.zeros((1, 2, 8))]

        adapter.call_lm_hidden_states(
            mx.array([[1, 2, 3]], dtype=mx.int32),
            mx.zeros((1, 3, 8), dtype=mx.float32),
            [None],
            mx.zeros((3, 1, 3), dtype=mx.int32),
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )

        call = backbone.calls[0]
        assert call["visual_pos_masks"] is visual_pos_masks
        assert call["deepstack_visual_embeds"] is deepstack_visual_embeds

    def test_raises_when_unsupported_lm_receives_deepstack_residuals(self) -> None:
        lm = _KwargsOnlyLanguageModel()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=lm,
            embeds_kwarg="inputs_embeds",
            supports_deepstack=False,
            backbone=_RecordingBackbone(),
            backbone_embeds_kwarg="inputs_embeds",
        )

        with pytest.raises(RuntimeError, match="deepstack_visual_embeds were produced"):
            adapter.call_lm_hidden_states(
                mx.array([[1, 2, 3]], dtype=mx.int32),
                mx.zeros((1, 3, 8), dtype=mx.float32),
                [None],
                mx.zeros((3, 1, 3), dtype=mx.int32),
                visual_pos_masks=mx.array([[True, False, True]]),
                deepstack_visual_embeds=[mx.zeros((1, 2, 8))],
            )

    def test_raises_when_backbone_not_resolved(self) -> None:
        adapter = Qwen3VLMultimodalAdapter(spatial_merge_size=_SPATIAL_MERGE_SIZE)

        with pytest.raises(RuntimeError, match="backbone not resolved"):
            adapter.call_lm_hidden_states(
                mx.array([[1]], dtype=mx.int32),
                mx.zeros((1, 1, 8), dtype=mx.float32),
                [None],
                mx.zeros((3, 1, 1), dtype=mx.int32),
            )

    def test_raises_when_backbone_missing_or_not_callable(self) -> None:
        args = (
            mx.array([[1]], dtype=mx.int32),
            mx.ones((1, 1, 8), dtype=mx.float32),
            [None],
            mx.zeros((3, 1, 1), dtype=mx.int32),
        )
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=_RecordingLanguageModel(),
            embeds_kwarg="inputs_embeds",
        )

        with pytest.raises(RuntimeError, match="backbone not resolved"):
            adapter.call_lm_hidden_states(*args)

        not_callable = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            language_model=_RecordingLanguageModel(),
            embeds_kwarg="inputs_embeds",
            backbone=SimpleNamespace(),
            backbone_embeds_kwarg="inputs_embeds",
        )

        with pytest.raises(RuntimeError, match="backbone not resolved"):
            not_callable.call_lm_hidden_states(*args)


# vLLM's hf_config carries the checkpoint's frame token ids.
_HF_CONFIG = SimpleNamespace(
    video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054
)


class TestQwen3VLMultimodalAdapterFromLoadedModel:
    def test_reads_frame_token_ids_from_hf_config(self) -> None:
        """mlx-vlm's config defaults differ from the checkpoint's ids, so the
        adapter must take them from vLLM's hf_config."""

        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()
                vision_start_token_id = 248045
                vision_end_token_id = 248046

            config = _Config()
            vision_tower = _RecordingVisionTower()
            language_model = _RecordingLanguageModel()

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(_LoadedModel(), _HF_CONFIG)

        assert adapter._vision_token_ids == (248057, 248053, 248054)

    def test_sniffs_embeds_kwarg_from_language_model(self) -> None:
        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()

            config = _Config()
            vision_tower = _RecordingVisionTower()
            language_model = _RecordingLanguageModel()

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(_LoadedModel(), _HF_CONFIG)

        assert adapter._embeds_kwarg == "inputs_embeds"
        assert adapter._spatial_merge_size == 2

    def test_embed_tokens_uses_module_replaced_after_load(self) -> None:
        """LoRA setup wraps ``embed_tokens`` after the adapter is built; image
        prefill must embed through the wrapper, not the module seen at load."""
        language_model = _RecordingLanguageModel()

        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()

            config = _Config()
            vision_tower = _RecordingVisionTower()

        loaded = _LoadedModel()
        loaded.language_model = language_model

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(loaded, _HF_CONFIG)
        language_model.model.embed_tokens = lambda input_ids: input_ids * 10
        input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)

        out = adapter.embed_tokens(input_ids)

        assert out.tolist() == [[10, 20, 30]]
        assert language_model.embed_calls == []

    def test_detects_no_deepstack_on_qwen3_5_style_lm(self) -> None:
        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()

            config = _Config()
            vision_tower = _RecordingVisionTower()
            language_model = _RecordingLanguageModel()

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(_LoadedModel(), _HF_CONFIG)

        assert adapter._supports_deepstack is False

    def test_detects_deepstack_on_qwen3_vl_style_lm(self) -> None:
        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()

            config = _Config()
            vision_tower = _RecordingVisionTower()
            language_model = _DeepstackLanguageModel()

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(_LoadedModel(), _HF_CONFIG)

        assert adapter._supports_deepstack is True

    def test_requires_callable_backbone(self) -> None:
        # ``language_model.model`` must be the callable headless backbone:
        # the runner routes hidden-state calls to it, so a non-module shape
        # must fail at load rather than on the first request.
        class _LoadedModel:
            class _Config:
                class _VisionConfig:
                    spatial_merge_size = 2

                vision_config = _VisionConfig()

            config = _Config()
            vision_tower = _RecordingVisionTower()
            language_model = _LegacyLanguageModel()

        with pytest.raises(RuntimeError, match="not callable"):
            Qwen3VLMultimodalAdapter.from_loaded_model(_LoadedModel(), _HF_CONFIG)


class TestQwen3VLMultimodalAdapterResolveEmbedTokens:
    def test_returns_callable_for_inner_embed_tokens(self) -> None:
        language_model = _RecordingLanguageModel()
        input_ids = mx.array([[1, 2]], dtype=mx.int32)

        resolved = Qwen3VLMultimodalAdapter._resolve_embed_tokens(language_model)
        resolved(input_ids)

        assert len(language_model.embed_calls) == 1
        assert language_model.embed_calls[0] is input_ids

    def test_raises_when_inner_model_missing(self) -> None:
        class _NoInner:
            def __call__(self, *args: object, **kwargs: object) -> None:
                return None

        with pytest.raises(RuntimeError, match="language_model.model attribute"):
            Qwen3VLMultimodalAdapter._resolve_embed_tokens(_NoInner())

    def test_raises_when_embed_tokens_missing(self) -> None:
        bad = SimpleNamespace(model=SimpleNamespace())

        with pytest.raises(RuntimeError, match="embed_tokens missing"):
            Qwen3VLMultimodalAdapter._resolve_embed_tokens(bad)

    def test_raises_when_embed_tokens_not_callable(self) -> None:
        bad = SimpleNamespace(model=SimpleNamespace(embed_tokens="not-a-callable"))

        with pytest.raises(RuntimeError, match="not callable"):
            Qwen3VLMultimodalAdapter._resolve_embed_tokens(bad)


class TestQwen3VLMultimodalAdapterEmbedTokens:
    def test_forwards_to_resolved_callable(self) -> None:
        recorded: list[mx.array] = []

        def _embed(input_ids: mx.array) -> mx.array:
            recorded.append(input_ids)
            return input_ids + 1

        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            embed_tokens_fn=_embed,
        )
        input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)

        out = adapter.embed_tokens(input_ids)

        assert mx.allclose(out, input_ids + 1).item()
        assert len(recorded) == 1
        assert recorded[0] is input_ids

    def test_raises_when_not_resolved(self) -> None:
        adapter = Qwen3VLMultimodalAdapter(spatial_merge_size=_SPATIAL_MERGE_SIZE)

        with pytest.raises(RuntimeError, match="embed_tokens_fn not resolved"):
            adapter.embed_tokens(mx.array([[1]], dtype=mx.int32))


class TestAdapterCapabilities:
    def test_requires_explicit_positions_defaults_false(self) -> None:
        # Qwen3-VL applies RoPE inside attention from the paged context
        # (apply_packed_rope + ctx.offsets), so text-only batches stay on
        # the plain text path.
        assert Qwen3VLMultimodalAdapter.requires_explicit_positions is False

    def test_text_path_selective_logits_flag(self) -> None:
        # ``text_model()`` returns the very object the runner's
        # ``supports_selective_logits`` probe exercises, so text-only
        # batches may select rows — the gate ``call_lm_hidden_states``
        # rides on.
        assert Qwen3VLMultimodalAdapter.text_path_selective_logits_ok is True

        from vllm_metal.v1.model_runner import text_path_selective_logits_allowed

        adapter = Qwen3VLMultimodalAdapter(spatial_merge_size=2)
        assert text_path_selective_logits_allowed(True, adapter) is True


class _TimestampTokenizer:
    """Tokenizes ``"<X.X seconds>"`` into two ids, as a real tokenizer splits it."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        seconds = float(text.strip("<>").split()[0])
        return [100 + round(seconds * 10), 99]


_PRUNE_TEXT, _PRUNE_VIDEO, _PRUNE_START, _PRUNE_END = 1, 3, 4, 5
_PRUNE_GRID_THW = (4, 4, 4)  # four frames of 2x2 merged rows each
_PRUNE_TIMESTAMPS = (0.5, 1.5, 2.5, 3.5)
# Frame 0 always stays; the other frames keep only the rows that change.
_PRUNE_CHANGED_ROWS = {4, 9, 11, 14}
_PRUNE_KEEP = np.array([i < 4 or i in _PRUNE_CHANGED_ROWS for i in range(16)])


def _pruning_video_hidden() -> mx.array:
    """Each frame repeats the one before except the changed rows, which EVS
    keeps because they differ from the same row of the previous frame."""
    rng = np.random.default_rng(0)
    hidden = rng.standard_normal((16, 8)).astype(np.float32)
    for row in range(4, 16):
        if row not in _PRUNE_CHANGED_ROWS:
            hidden[row] = hidden[row - 4]
    return mx.array(hidden)


def _video_layout(
    tokens_per_frame: list[int], timestamps: tuple[float, ...] = _PRUNE_TIMESTAMPS
) -> list[int]:
    from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

    return Qwen3VLMultiModalProcessor.get_video_repl(
        tokens_per_frame=tokens_per_frame,
        timestamps=list(timestamps),
        tokenizer=_TimestampTokenizer(),
        vision_start_token_id=_PRUNE_START,
        vision_end_token_id=_PRUNE_END,
        video_token_id=_PRUNE_VIDEO,
    ).full


def _pruning_video_feature(
    *,
    offset: int,
    length: int,
    is_embed: torch.Tensor | None = None,
    grid_thw: tuple[int, int, int] = _PRUNE_GRID_THW,
    timestamps: tuple[float, ...] = _PRUNE_TIMESTAMPS,
    identifier: str = "video-pruned",
) -> MultiModalFeatureSpec:
    field_config = MultiModalFieldConfig.batched("video", keep_on_cpu=True)
    data = MultiModalKwargsItem(
        {
            "video_grid_thw": field_config.build_elems(
                "video_grid_thw", torch.tensor([grid_thw])
            )[0],
            "pixel_values_videos": field_config.build_elems(
                "pixel_values_videos", torch.zeros((1, 64, 8), dtype=torch.float32)
            )[0],
            "timestamps": field_config.build_elems(
                "timestamps", torch.tensor([timestamps])
            )[0],
        }
    )
    return MultiModalFeatureSpec(
        data=data,
        modality="video",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length, is_embed=is_embed),
    )


def _id_embedding(ids: mx.array) -> mx.array:
    return mx.broadcast_to(ids[..., None].astype(mx.float32), (*ids.shape, 8))


def _pruning_adapter(
    rate: float | None,
    hidden: mx.array | None = None,
    *,
    deepstack: bool | Literal["empty"] = True,
    method: str = "evs",
    vision_tower: Any | None = None,
    backbone: Any | None = None,
    embed_tokens_fn: Any | None = None,
) -> Qwen3VLMultimodalAdapter:
    if hidden is None:
        hidden = _pruning_video_hidden()
    deepstack_layers: list[mx.array] | None
    if deepstack == "empty":
        # Qwen3.5's tower returns no deepstack features.
        deepstack_layers = []
    else:
        deepstack_layers = [hidden * 10] if deepstack else None
    return Qwen3VLMultimodalAdapter(
        spatial_merge_size=_SPATIAL_MERGE_SIZE,
        vision_tower=vision_tower
        or _RecordingVisionTower(
            hidden_factory=lambda _: hidden,
            deepstack_factory=lambda _: deepstack_layers,
        ),
        backbone=backbone,
        embed_tokens_fn=embed_tokens_fn or _id_embedding,
        vision_token_ids=_VisionTokenIds(
            video_token_id=_PRUNE_VIDEO,
            vision_start_token_id=_PRUNE_START,
            vision_end_token_id=_PRUNE_END,
        ),
        video_pruning=(
            None
            if rate is None
            else Qwen3VLVideoPruning(
                method=method, rate=rate, tokenizer=_TimestampTokenizer()
            )
        ),
    )


class TestQwen3VLVideoPruning:
    """``--video-pruning-rate`` (EVS) on the native Qwen3-VL path."""

    def _pruned_prompt(self) -> tuple[list[int], MultiModalFeatureSpec]:
        # vLLM's processor sizes the placeholder for the 8 kept rows and puts
        # them all in the first frame.
        lumped = _video_layout([8, 0, 0, 0])
        tokens = [_PRUNE_TEXT] * 3 + lumped + [_PRUNE_TEXT] * 2
        return tokens, _pruning_video_feature(offset=3, length=len(lumped))

    def test_encode_lays_kept_rows_out_frame_by_frame(self) -> None:
        """Each frame's kept rows sit between that frame's own timestamp and
        delimiters, as vLLM's Qwen3-VL ``embed_multimodal`` lays them out."""
        _, feature = self._pruned_prompt()
        hidden = _pruning_video_hidden()

        (result,) = _pruning_adapter(0.5).encode_multimodal([feature])

        layout = _video_layout([4, 1, 2, 1])
        assert result.hidden_states.shape == (len(layout), 8)
        is_video = np.array(layout) == _PRUNE_VIDEO
        rows = np.array(result.hidden_states)
        np.testing.assert_array_equal(rows[is_video], np.array(hidden)[_PRUNE_KEEP])
        np.testing.assert_array_equal(
            rows[~is_video][:, 0], np.array(layout)[~is_video]
        )
        (deepstack,) = result.deepstack_visual_embeds
        deepstack_rows = np.array(deepstack)
        np.testing.assert_array_equal(
            deepstack_rows[is_video], np.array(hidden * 10)[_PRUNE_KEEP]
        )
        assert not deepstack_rows[~is_video].any()

    def test_positions_match_the_unpruned_video_minus_dropped_rows(self) -> None:
        """EVS keeps every surviving token's unpruned M-RoPE position, so the
        text after the video and the decode offset match the unpruned prompt."""
        full = _video_layout([4, 4, 4, 4])
        full_tokens = [_PRUNE_TEXT] * 3 + full + [_PRUNE_TEXT] * 2
        full_feature = _pruning_video_feature(
            offset=3, length=len(full), is_embed=torch.tensor(full) == _PRUNE_VIDEO
        )
        full_positions, _ = _pruning_adapter(None).get_mrope_input_positions(
            full_tokens, [full_feature]
        )
        keep = np.array(full_tokens) != _PRUNE_VIDEO
        keep[~keep] = _PRUNE_KEEP
        expected = np.array(full_positions)[:, 0, keep]

        tokens, feature = self._pruned_prompt()
        adapter = _pruning_adapter(0.5)
        outputs = {feature.identifier: adapter.encode_multimodal([feature])[0]}
        prompt_positions, prompt_delta = adapter.get_mrope_input_positions(
            tokens, [feature]
        )
        positions, delta = place_encoder_mrope_positions(
            prompt_positions, [feature], outputs
        )

        np.testing.assert_array_equal(np.array(positions)[:, 0, :], expected)
        assert delta == expected.max() + 1 - len(tokens)
        # Without the encoder output (a prefix-cache hit) the text after the
        # video, and so the decode offset, already agree.
        tail = feature.mm_position.offset + feature.mm_position.length
        np.testing.assert_array_equal(
            np.array(prompt_positions)[:, 0, tail:], expected[:, tail:]
        )
        assert prompt_delta == delta

    @pytest.mark.parametrize(
        ("frames", "rows", "cols", "rate", "seed"),
        [
            (1, 1, 1, 0.5, 0),
            (2, 2, 2, 0.5, 1),
            (3, 3, 3, 0.05, 2),
            (4, 2, 3, 0.25, 3),
            (4, 3, 3, 0.75, 4),
            (5, 1, 3, 0.9, 5),
            (6, 2, 2, 0.4, 6),
            (6, 3, 2, 0.6, 7),
        ],
    )
    def test_kept_positions_are_unpruned_positions_minus_dropped_rows(
        self, frames: int, rows: int, cols: int, rate: float, seed: int
    ) -> None:
        """Across grids and rates: every kept token keeps its unpruned M-RoPE
        position, the text after the video follows the unpruned video, and the
        first frame pair is always kept whole."""
        grid = (frames, rows * _SPATIAL_MERGE_SIZE, cols * _SPATIAL_MERGE_SIZE)
        per_frame = rows * cols
        timestamps = tuple(0.5 + i for i in range(frames))
        rng = np.random.default_rng(seed)
        # Some rows repeat the frame before, as on a mostly static screen.
        hidden_np = rng.standard_normal((frames * per_frame, 8)).astype(np.float32)
        repeat = rng.random(frames * per_frame) < 0.5
        for row in range(per_frame, frames * per_frame):
            if repeat[row]:
                hidden_np[row] = hidden_np[row - per_frame]
        hidden = mx.array(hidden_np)

        full = _video_layout([per_frame] * frames, timestamps)
        full_tokens = [_PRUNE_TEXT] * 3 + full + [_PRUNE_TEXT] * 2
        full_feature = _pruning_video_feature(
            offset=3,
            length=len(full),
            is_embed=torch.tensor(full) == _PRUNE_VIDEO,
            grid_thw=grid,
            timestamps=timestamps,
        )
        full_positions, _ = _pruning_adapter(
            None, hidden, deepstack=False
        ).get_mrope_input_positions(full_tokens, [full_feature])

        kept = evs.compute_retained_tokens_count(per_frame, frames, rate)
        lumped = _video_layout([kept] + [0] * (frames - 1), timestamps)
        tokens = [_PRUNE_TEXT] * 3 + lumped + [_PRUNE_TEXT] * 2
        feature = _pruning_video_feature(
            offset=3, length=len(lumped), grid_thw=grid, timestamps=timestamps
        )
        # No deepstack, so the test scores frames on exactly what the adapter
        # does; repeated rows tie, and ties must break the same way.
        adapter = _pruning_adapter(rate, hidden, deepstack=False)
        (result,) = adapter.encode_multimodal([feature])
        prompt_positions, prompt_delta = adapter.get_mrope_input_positions(
            tokens, [feature]
        )
        positions, delta = place_encoder_mrope_positions(
            prompt_positions, [feature], {feature.identifier: result}
        )

        keep = evs.compute_retention_mask(
            torch.from_numpy(hidden_np), grid, _SPATIAL_MERGE_SIZE, rate
        ).numpy()
        assert keep[:per_frame].all()
        assert keep.sum() == kept
        keep_tokens = np.array(full_tokens) != _PRUNE_VIDEO
        keep_tokens[~keep_tokens] = keep
        expected = np.array(full_positions)[:, 0, keep_tokens]
        np.testing.assert_array_equal(np.array(positions)[:, 0, :], expected)
        assert delta == prompt_delta == expected.max() + 1 - len(tokens)
        is_video = (
            np.array(
                _video_layout(
                    keep.reshape(frames, per_frame).sum(axis=1).tolist(), timestamps
                )
            )
            == _PRUNE_VIDEO
        )
        np.testing.assert_array_equal(
            np.array(result.hidden_states)[is_video], hidden_np[keep]
        )

    def test_scores_frames_on_deepstack_features_too(self) -> None:
        """vLLM scores frame similarity on the tower output with its deepstack
        features concatenated, so a row that only changes there is kept."""
        hidden = mx.zeros((16, 8)) + mx.arange(8, dtype=mx.float32)
        changed = np.zeros((16, 8), dtype=np.float32)
        changed[6:] = np.eye(8, dtype=np.float32)[0] * 5  # row 6 onwards
        changed[7:] = 0  # only row 6 differs from its row in the frame before
        deepstack = hidden + mx.array(changed)
        adapter = _pruning_adapter(0.6875)  # keeps 5 of 16 rows
        adapter._vision_tower = _RecordingVisionTower(
            hidden_factory=lambda _: hidden, deepstack_factory=lambda _: [deepstack]
        )
        lumped = _video_layout([5, 0, 0, 0])
        feature = _pruning_video_feature(offset=0, length=len(lumped))

        (result,) = adapter.encode_multimodal([feature])

        layout = np.array(_video_layout([4, 1, 0, 0]))
        (residual,) = result.deepstack_visual_embeds
        np.testing.assert_array_equal(
            np.array(residual)[layout == _PRUNE_VIDEO],
            np.array(deepstack)[[0, 1, 2, 3, 6]],
        )

    def test_rejects_a_placeholder_sized_for_another_rate(self) -> None:
        tokens, feature = self._pruned_prompt()

        with pytest.raises(ValueError, match="keeps 4 video tokens"):
            _pruning_adapter(0.75).get_mrope_input_positions(tokens, [feature])

    def test_rejects_encoding_into_a_placeholder_of_another_size(self) -> None:
        _, feature = self._pruned_prompt()
        short = _pruning_video_feature(offset=3, length=feature.mm_position.length - 1)

        with pytest.raises(ValueError, match="placeholder holds"):
            _pruning_adapter(0.5).encode_multimodal([short])

    def test_images_keep_their_rows_when_video_pruning_is_on(self) -> None:
        tower = _RecordingVisionTower()
        adapter = Qwen3VLMultimodalAdapter(
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            vision_tower=tower,
            video_pruning=Qwen3VLVideoPruning(
                method="evs", rate=0.5, tokenizer=_TimestampTokenizer()
            ),
        )

        (result,) = adapter.encode_multimodal([_vision_feature()])

        assert result.hidden_states.shape == (4, 8)
        assert result.mrope_positions is None

    @staticmethod
    def _kept_positions(
        full_tokens: list[int], features: list[MultiModalFeatureSpec], keep: np.ndarray
    ) -> np.ndarray:
        """Unpruned prompt positions without the video rows pruning drops."""
        full_positions, _ = _pruning_adapter(None).get_mrope_input_positions(
            full_tokens, features
        )
        kept = np.array(full_tokens) != _PRUNE_VIDEO
        kept[~kept] = keep
        return np.array(full_positions)[:, 0, kept]

    def test_vidcom2_keeps_the_rows_vllm_vidcom2_keeps(self) -> None:
        hidden = _pruning_video_hidden()
        kept = vidcom2.compute_retained_tokens_count(
            tokens_per_frame=4, num_frames=4, q=0.5
        )
        lumped = _video_layout([kept, 0, 0, 0])
        tokens = [_PRUNE_TEXT] * 3 + lumped + [_PRUNE_TEXT] * 2
        feature = _pruning_video_feature(offset=3, length=len(lumped))
        adapter = _pruning_adapter(0.5, method="vidcom2")

        (result,) = adapter.encode_multimodal([feature])
        prompt_positions, _ = adapter.get_mrope_input_positions(tokens, [feature])
        positions, _ = place_encoder_mrope_positions(
            prompt_positions, [feature], {feature.identifier: result}
        )

        scored = torch.from_numpy(np.concatenate([np.array(hidden)] * 2, axis=-1))
        scored[:, 8:] *= 10
        keep = vidcom2.compute_retention_mask(
            scored, _PRUNE_GRID_THW, spatial_merge_size=_SPATIAL_MERGE_SIZE, q=0.5
        ).numpy()
        assert keep.sum() == kept
        layout = _video_layout(keep.reshape(4, 4).sum(axis=1).tolist())
        is_video = np.array(layout) == _PRUNE_VIDEO
        assert np.array(result.hidden_states)[is_video].tolist() == (
            np.array(hidden)[keep].tolist()
        )
        full = _video_layout([4, 4, 4, 4])
        full_tokens = [_PRUNE_TEXT] * 3 + full + [_PRUNE_TEXT] * 2
        full_feature = _pruning_video_feature(
            offset=3, length=len(full), is_embed=torch.tensor(full) == _PRUNE_VIDEO
        )
        np.testing.assert_array_equal(
            np.array(positions)[:, 0, :],
            self._kept_positions(full_tokens, [full_feature], keep),
        )

    def test_a_tower_without_deepstack_features_scores_the_merger_output(
        self,
    ) -> None:
        """Qwen3.5's tower returns an empty deepstack list."""
        hidden = _pruning_video_hidden()
        _, feature = self._pruned_prompt()

        (result,) = _pruning_adapter(0.5, deepstack="empty").encode_multimodal(
            [feature]
        )

        keep = evs.compute_retention_mask(
            torch.from_numpy(np.array(hidden)),
            _PRUNE_GRID_THW,
            spatial_merge_size=_SPATIAL_MERGE_SIZE,
            q=0.5,
        ).numpy()
        layout = _video_layout(keep.reshape(4, 4).sum(axis=1).tolist())
        is_video = np.array(layout) == _PRUNE_VIDEO
        assert np.array(result.hidden_states)[is_video].tolist() == (
            np.array(hidden)[keep].tolist()
        )
        assert result.deepstack_visual_embeds == []

    def test_an_image_and_two_videos_each_keep_their_positions(self) -> None:
        """Positions follow the unpruned prompt across several features, and a
        video without a cached output (a prefix-cache hit, or a chunk that
        already passed it) keeps the prompt layout."""
        hidden = _pruning_video_hidden()
        lumped = _video_layout([8, 0, 0, 0])
        full = _video_layout([4, 4, 4, 4])
        image_len = _IMAGE_TOKEN_COUNT_2X2

        def prompt(video: list[int]) -> tuple[list[int], list[MultiModalFeatureSpec]]:
            first = 2 + image_len + 1
            second = first + len(video) + 2
            tokens = (
                [_PRUNE_TEXT] * 2
                + [_PRUNE_TEXT] * image_len
                + [_PRUNE_TEXT]
                + video
                + [_PRUNE_TEXT] * 2
                + video
                + [_PRUNE_TEXT] * 2
            )
            is_embed = torch.tensor(video) == _PRUNE_VIDEO if video == full else None
            features = [
                _vision_feature(offset=2),
                _pruning_video_feature(
                    offset=first,
                    length=len(video),
                    is_embed=is_embed,
                    identifier="video-a",
                ),
                _pruning_video_feature(
                    offset=second,
                    length=len(video),
                    is_embed=is_embed,
                    identifier="video-b",
                ),
            ]
            return tokens, features

        full_tokens, full_features = prompt(full)
        expected = self._kept_positions(
            full_tokens, full_features, np.concatenate([_PRUNE_KEEP] * 2)
        )

        tokens, features = prompt(lumped)
        tower = _RecordingVisionTower(
            hidden_factory=lambda i: hidden if i else mx.ones((image_len, 8)),
            deepstack_factory=lambda i: [hidden * 10] if i else None,
        )
        adapter = _pruning_adapter(0.5, vision_tower=tower)
        outputs = dict(
            zip(
                (feature.identifier for feature in features),
                adapter.encode_multimodal(features),
                strict=True,
            )
        )
        assert outputs["image-2"].mrope_positions is None
        prompt_positions, _ = adapter.get_mrope_input_positions(tokens, features)

        positions, delta = place_encoder_mrope_positions(
            prompt_positions, features, outputs
        )
        np.testing.assert_array_equal(np.array(positions)[:, 0, :], expected)
        assert delta == expected.max() + 1 - len(tokens)

        # Only the second video's output is cached: the first keeps the prompt
        # layout, and everything from the second video on is still exact.
        del outputs["video-a"]
        positions, _ = place_encoder_mrope_positions(
            prompt_positions, features, outputs
        )
        start = features[2].mm_position.offset
        np.testing.assert_array_equal(
            np.array(positions)[:, 0, start:], expected[:, start:]
        )

    def test_marker_embeddings_skip_the_lora_wrapper(self) -> None:
        """Encoder outputs are cached across requests and steps, so the
        markers must not go through LoRA routing set up for another step."""
        from mlx import nn
        from vllm.lora.layers import LoRAMapping

        from vllm_metal.v1.lora.layers import MLXEmbeddingWithLoRA
        from vllm_metal.v1.lora.punica_wrapper import PunicaWrapperMLX

        _, feature = self._pruned_prompt()
        layout = mx.array(_video_layout(_PRUNE_KEEP.reshape(4, 4).sum(axis=1).tolist()))
        base = nn.Embedding(256, 8)
        punica = PunicaWrapperMLX(max_loras=1)
        embed_tokens = MLXEmbeddingWithLoRA(
            base,
            max_loras=1,
            max_lora_rank=2,
            dtype=mx.float32,
            punica_wrapper=punica,
        )
        embed_tokens.set_lora(0, mx.ones((2, 256)), mx.ones((8, 2)))
        # Routing left over from the previous step: every token on adapter 1.
        stale_step = LoRAMapping(
            index_mapping=(1,) * layout.shape[0], prompt_mapping=(1,)
        )
        punica.update_metadata(stale_step, lora_index_to_id=[1])
        assert not punica.no_lora
        backbone = SimpleNamespace(embed_tokens=embed_tokens)
        adapter = _pruning_adapter(0.5, backbone=backbone, embed_tokens_fn=embed_tokens)

        (result,) = adapter.encode_multimodal([feature])

        markers = np.array(layout) != _PRUNE_VIDEO
        np.testing.assert_array_equal(
            np.array(result.hidden_states)[markers], np.array(base(layout))[markers]
        )

    def test_rejects_an_unknown_pruning_method(self) -> None:
        with pytest.raises(ValueError, match="Unknown video pruning method 'topk'"):
            Qwen3VLVideoPruning(
                method="topk", rate=0.5, tokenizer=_TimestampTokenizer()
            )

    def test_rejects_pruning_without_a_tokenizer(self) -> None:
        with pytest.raises(ValueError, match="skip-tokenizer-init"):
            Qwen3VLVideoPruning(method="evs", rate=0.5, tokenizer=None)

    def test_loading_with_skip_tokenizer_init_fails_up_front(self) -> None:
        """``--skip-tokenizer-init`` leaves no tokenizer, so model load stops
        instead of the first pruned video failing."""
        from vllm.config import MultiModalConfig

        model_config = SimpleNamespace(
            multimodal_config=MultiModalConfig(video_pruning_rate=0.5),
            skip_tokenizer_init=True,
        )

        with pytest.raises(ValueError, match="skip-tokenizer-init"):
            Qwen3VLVideoPruning.from_model_config(model_config)

    def test_rejects_a_placeholder_that_is_not_embedded_whole(self) -> None:
        tokens, feature = self._pruned_prompt()
        lumped = _video_layout([8, 0, 0, 0])
        partial = _pruning_video_feature(
            offset=3,
            length=len(lumped),
            is_embed=torch.tensor(lumped) == _PRUNE_VIDEO,
        )

        with pytest.raises(ValueError, match="embedded whole"):
            _pruning_adapter(0.5).get_mrope_input_positions(tokens, [partial])


_TINY_VOCAB = 64
_TINY_IMAGE_TOKEN_ID = 60
_TINY_VISION_START_TOKEN_ID = 61
_TINY_VISION_END_TOKEN_ID = 62
_TINY_VIDEO_TOKEN_ID = 63


def _tiny_qwen3_5_moe_model() -> Any:
    """A random-weight mlx-vlm Qwen3.5/3.6 MoE composite."""
    from mlx_vlm.models.qwen3_5_moe import Model, ModelConfig
    from mlx_vlm.models.qwen3_5_moe.config import TextConfig, VisionConfig

    mx.random.seed(0)
    model = Model(
        ModelConfig(
            model_type="qwen3_5_moe",
            text_config=TextConfig(
                model_type="qwen3_5_moe_text",
                hidden_size=32,
                # The fourth layer exercises full-attention M-RoPE after GDN.
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_value_heads=2,
                linear_num_key_heads=1,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_conv_kernel_dim=4,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=16,
                shared_expert_intermediate_size=16,
                rms_norm_eps=1e-6,
                vocab_size=_TINY_VOCAB,
                max_position_embeddings=128,
                rope_parameters={
                    "type": "default",
                    "mrope_section": [2, 1, 1],
                    "rope_theta": 10000,
                    "partial_rotary_factor": 0.5,
                },
            ),
            vision_config=VisionConfig(
                depth=1,
                hidden_size=16,
                intermediate_size=32,
                out_hidden_size=32,
                num_heads=2,
                patch_size=_TINY_PATCH_SIZE,
                num_position_embeddings=16,
            ),
            image_token_id=_TINY_IMAGE_TOKEN_ID,
            video_token_id=_TINY_VIDEO_TOKEN_ID,
            vision_start_token_id=_TINY_VISION_START_TOKEN_ID,
            vision_end_token_id=_TINY_VISION_END_TOKEN_ID,
            vocab_size=_TINY_VOCAB,
        )
    )
    mx.eval(model.parameters())
    return model


class TestQwen3VLMultimodalAdapterOnQwen35Moe:
    def test_image_prompt_logits_match_mlx_vlm_forward(self) -> None:
        model = _tiny_qwen3_5_moe_model()
        tokens = (
            [_TEXT_TOKEN_ID, _TINY_VISION_START_TOKEN_ID]
            + [_TINY_IMAGE_TOKEN_ID] * _IMAGE_TOKEN_COUNT_2X2
            + [_TINY_VISION_END_TOKEN_ID, _TEXT_TOKEN_ID, _TEXT_TOKEN_ID]
        )
        input_ids = mx.array([tokens], dtype=mx.int32)
        is_image = input_ids[0] == _TINY_IMAGE_TOKEN_ID
        feature = _cached_image_feature(torch.float32, offset=2)
        assert feature.data is not None

        adapter = Qwen3VLMultimodalAdapter.from_loaded_model(model, model.config)
        [encoded] = adapter.encode_multimodal([feature])
        inputs_embeds = merge_multimodal_embeddings(
            adapter.embed_tokens(input_ids), [encoded.hidden_states], is_image
        )
        positions, _ = adapter.get_mrope_input_positions(tokens, [feature])
        got = adapter.call_lm(
            input_ids,
            inputs_embeds,
            cache=[None] * len(model.language_model.model.layers),
            position_ids=positions,
        ).logits

        ref = model(
            input_ids,
            pixel_values=torch_to_mlx(feature.data["pixel_values"].data),
            image_grid_thw=mx.array([_IMAGE_GRID_THW_2X2]),
        ).logits

        assert got.shape == (1, len(tokens), _TINY_VOCAB)
        assert mx.allclose(got, ref, atol=1e-5).item()
