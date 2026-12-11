# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0 multimodal adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
import torch
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.minicpmv import MiniCPMVMultimodalAdapter

_PATCH = 14
_TEXT = 10
_PAD = 1000
# MiniCPM-V 4.7 config.json structural token keys, with stand-in ids.
_CANVAS_IDS = {
    "image_start_id": 1001,
    "image_end_id": 1002,
    "slice_start_id": 1003,
    "slice_end_id": 1004,
    "newline_id": 1005,
}


class _RecordingLM:
    """Language model, or its headless backbone, recording each call."""

    def __init__(self, backbone: Any | None = None) -> None:
        self.model = backbone
        self.embed_tokens = lambda input_ids: input_ids + 1
        self.calls: list[dict[str, Any]] = []

    def __call__(self, input_ids, *, inputs_embeds, cache, position_ids) -> Any:
        self.calls.append(
            {
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
            }
        )
        return mx.zeros((1, input_ids.shape[1], 4))


class _RecordingModel:
    """mlx-vlm MiniCPM-V composite stub; the tower emits one row per token."""

    def __init__(self) -> None:
        self.backbone = _RecordingLM()
        self.language_model = _RecordingLM(self.backbone)
        self.vision_tower = self.vit_merger = self.merger = object()
        self.config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=_PATCH))
        self.calls: list[dict[str, Any]] = []

    def get_vision_embedding(self, pixel_values, tgt_sizes, downsample_mode=None):
        self.calls.append(
            {
                "slices": pixel_values[0],
                "tgt_sizes": tgt_sizes[0],
                "mode": downsample_mode,
            }
        )
        per_token = 16 if downsample_mode == "16x" else 4
        sizes = tgt_sizes[0]
        return [mx.ones((int((sizes[:, 0] * sizes[:, 1]).sum()) // per_token, 8))]


def _adapter(*, canvas: bool = False, model: Any | None = None):
    hf_config = SimpleNamespace(
        **(dict(mrope_mode="canvas", **_CANVAS_IDS) if canvas else {})
    )
    return MiniCPMVMultimodalAdapter.from_loaded_model(
        model or _RecordingModel(), hf_config
    )


def _feature(
    tgt_sizes: tuple[tuple[int, int], ...] = ((4, 4), (4, 8)),
    *,
    use_vit_merger: bool = True,
    pixel_slices: int | None = None,
    offset: int = 0,
    num_embeds: int | None = None,
    modality: str = "image",
) -> MultiModalFeatureSpec:
    """One image as vLLM delivers it: slices zero-padded to the widest one."""
    sizes = torch.tensor(tgt_sizes)
    width = int((sizes[:, 0] * sizes[:, 1]).max()) * _PATCH
    n = pixel_slices or len(tgt_sizes)
    pixels = torch.arange(n * 3 * _PATCH * width, dtype=torch.float32)
    config = MultiModalFieldConfig.batched("image")
    elems = {
        "pixel_values": pixels.reshape(1, n, 3, _PATCH, width),
        "tgt_sizes": sizes[None],
        "use_vit_merger": torch.tensor([[use_vit_merger]]),
    }
    if num_embeds is None:
        num_embeds = int((sizes[:, 0] * sizes[:, 1]).sum()) // (
            16 if use_vit_merger else 4
        )
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {key: config.build_elems(key, value)[0] for key, value in elems.items()}
        ),
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(offset=offset, length=num_embeds),
    )


class TestEncode:
    def test_trims_padded_slices_to_their_patch_widths(self) -> None:
        model = _RecordingModel()
        feature = _feature(((2, 2), (2, 4)))

        _adapter(model=model).encode_multimodal([feature])

        [call] = model.calls
        assert [tuple(s.shape) for s in call["slices"]] == [(3, 14, 56), (3, 14, 112)]
        pixels = feature.data["pixel_values"].data
        assert mx.array_equal(call["slices"][0], mx.array(pixels[0, :, :, :56].numpy()))

    @pytest.mark.parametrize(("flag", "mode"), [(True, "16x"), (False, "4x")])
    def test_downsample_mode_follows_use_vit_merger(
        self, flag: bool, mode: str
    ) -> None:
        model = _RecordingModel()

        _adapter(model=model).encode_multimodal([_feature(use_vit_merger=flag)])

        assert model.calls[0]["mode"] == mode

    @pytest.mark.parametrize(
        ("feature", "match"),
        [
            (_feature(pixel_slices=1), "pixel_values has 1 slices but tgt_sizes has 2"),
            (_feature(modality="video"), "only supports image features"),
        ],
    )
    def test_rejects_malformed_features(self, feature, match: str) -> None:
        with pytest.raises(ValueError, match=match) as exc_info:
            _adapter().encode_multimodal([feature])
        assert feature.identifier in str(exc_info.value)


class TestPositions:
    def test_empty_positions_carry_batch_axis(self) -> None:
        positions, delta = _adapter().get_mrope_input_positions([], [])

        assert positions.shape == (3, 1, 0)
        assert delta == 0

    def test_one_d_models_get_sequential_positions(self) -> None:
        # MiniCPM-V 4.6 and MiniCPM-OCR 1.0 configs carry no canvas mode.
        feature = _feature(offset=2)
        tokens = [_TEXT, _TEXT] + [_PAD] * 6 + [_TEXT]

        positions, delta = _adapter().get_mrope_input_positions(tokens, [feature])

        expected = mx.broadcast_to(
            mx.arange(len(tokens))[None, None, :], (3, 1, len(tokens))
        )
        assert mx.array_equal(positions, expected).item()
        assert delta == 0

    def test_canvas_positions_compress_image_rows(self) -> None:
        # Thumbnail grid 4x4 and one 4x8 slice -> 1 and 2 tokens in 16x mode.
        ids = _CANVAS_IDS
        tokens = [_TEXT, _TEXT, ids["image_start_id"], _PAD, ids["image_end_id"]] + [
            ids["slice_start_id"],
            _PAD,
            _PAD,
            ids["slice_end_id"],
            _TEXT,
        ]
        feature = _feature(offset=2, num_embeds=3)

        positions, delta = _adapter(canvas=True).get_mrope_input_positions(
            tokens, [feature]
        )

        assert positions.shape == (3, 1, len(tokens))
        assert positions[:, 0, :2].tolist() == [[0, 1]] * 3
        assert delta == int(positions.max().item()) + 1 - len(tokens)

    def test_canvas_fallback_to_sequential_positions_raises(self) -> None:
        # No image/slice markers: upstream cannot build the canvas.
        tokens = [_TEXT] + [_PAD] * 3 + [_TEXT]

        with pytest.raises(RuntimeError, match="fell back to sequential"):
            _adapter(canvas=True).get_mrope_input_positions(
                tokens, [_feature(offset=1)]
            )

    @pytest.mark.parametrize(
        ("feature", "error_type", "match"),
        [
            (_feature(num_embeds=5), ValueError, "tgt_sizes imply 3 image embeddings"),
            (_feature(((3, 3),)), ValueError, "not divisible into 16-patch tokens"),
            (_feature(modality="video"), NotImplementedError, "video input"),
            (_feature(modality="audio"), ValueError, "Unsupported modality: audio"),
        ],
    )
    def test_invalid_features_raise(self, feature, error_type, match: str) -> None:
        with pytest.raises(error_type, match=match) as exc_info:
            _adapter().get_mrope_input_positions([_TEXT] * 8, [feature])
        assert feature.identifier in str(exc_info.value)


class TestLoad:
    def test_requires_the_mlx_vlm_composite(self) -> None:
        model = _RecordingModel()
        model.vit_merger = None

        with pytest.raises(RuntimeError, match="model.vit_merger missing"):
            _adapter(model=model)

    def test_canvas_config_must_pin_structural_ids(self) -> None:
        hf_config = SimpleNamespace(mrope_mode="canvas", **_CANVAS_IDS)
        del hf_config.newline_id

        with pytest.raises(ValueError, match="newline_id"):
            MiniCPMVMultimodalAdapter.from_loaded_model(_RecordingModel(), hf_config)


class TestCallLm:
    def test_call_lm_forwards_embeds_and_positions(self) -> None:
        model = _RecordingModel()
        embeds = mx.ones((1, 2, 8))
        positions = mx.zeros((3, 1, 2), dtype=mx.int32)
        cache = [object()]

        _adapter(model=model).call_lm(mx.array([[1, 2]]), embeds, cache, positions)

        [call] = model.language_model.calls
        assert call["inputs_embeds"] is embeds
        assert call["position_ids"] is positions
        assert call["cache"] is cache

    def test_hidden_states_skip_the_head(self) -> None:
        model = _RecordingModel()

        _adapter(model=model).call_lm_hidden_states(
            mx.array([[1]]), mx.ones((1, 1, 8)), [], mx.zeros((3, 1, 1), dtype=mx.int32)
        )

        assert len(model.backbone.calls) == 1
        assert model.language_model.calls == []

    def test_rejects_deepstack(self) -> None:
        with pytest.raises(RuntimeError, match="deepstack"):
            _adapter().call_lm(
                mx.array([[1]]),
                mx.ones((1, 1, 8)),
                [],
                mx.zeros((3, 1, 1), dtype=mx.int32),
                deepstack_visual_embeds=[mx.ones((1, 8))],
            )


def test_processing_loads_transformers_processor_by_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mlx-vlm's import-time AutoProcessor patch must not reach vLLM's processing."""
    import transformers
    from vllm.model_executor.models.minicpmv4_6 import MiniCPMV4_6ProcessingInfo
    from vllm.model_executor.models.minicpmv4_7 import MiniCPMV4_7ProcessingInfo

    from vllm_metal.compat import ensure_minicpmv_transformers_processor

    monkeypatch.setattr(
        MiniCPMV4_6ProcessingInfo,
        "get_hf_processor",
        MiniCPMV4_6ProcessingInfo.get_hf_processor,
    )
    requested: list[type] = []
    ctx = SimpleNamespace(
        get_hf_config=lambda: SimpleNamespace(model_type="minicpmv4_7"),
        get_merged_mm_kwargs=lambda kwargs: {},
        get_hf_processor=lambda typ, **kwargs: (
            requested.append(typ) or SimpleNamespace(image_processor=None)
        ),
    )

    ensure_minicpmv_transformers_processor("minicpmv4_7")
    MiniCPMV4_7ProcessingInfo(ctx).get_hf_processor()

    assert requested == [transformers.MiniCPMV4_7Processor]
