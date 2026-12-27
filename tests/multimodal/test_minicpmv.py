# SPDX-License-Identifier: Apache-2.0
"""Tests for the MiniCPM-V 4.6 / 4.7 and MiniCPM-OCR 1.0 multimodal adapter."""

from __future__ import annotations

from types import SimpleNamespace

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


class _Model:
    """mlx-vlm MiniCPM-V composite stub that records vision calls."""

    def __init__(self) -> None:
        self.language_model = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=lambda ids: ids)
        )
        self.config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=_PATCH))
        self.calls: list[tuple[list[mx.array], str]] = []

    def get_vision_embedding(self, pixel_values, tgt_sizes, downsample_mode):
        self.calls.append((pixel_values[0], downsample_mode))
        return [mx.zeros((1, 8))]


def _adapter(model: _Model | None = None, *, canvas: bool = False):
    hf_config = SimpleNamespace(
        **(dict(mrope_mode="canvas", **_CANVAS_IDS) if canvas else {})
    )
    return MiniCPMVMultimodalAdapter(model or _Model(), hf_config)


def _image(
    tgt_sizes: tuple[tuple[int, int], ...],
    *,
    use_vit_merger: bool = True,
    offset: int = 0,
) -> MultiModalFeatureSpec:
    """One image as vLLM delivers it: slices zero-padded to the widest one."""
    sizes = torch.tensor(tgt_sizes)
    width = int((sizes[:, 0] * sizes[:, 1]).max()) * _PATCH
    pixels = torch.arange(len(tgt_sizes) * 3 * _PATCH * width, dtype=torch.float32)
    elems = {
        "pixel_values": pixels.reshape(1, len(tgt_sizes), 3, _PATCH, width),
        "tgt_sizes": sizes[None],
        "use_vit_merger": torch.tensor([[use_vit_merger]]),
    }
    config = MultiModalFieldConfig.batched("image")
    per_token = 16 if use_vit_merger else 4
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {key: config.build_elems(key, value)[0] for key, value in elems.items()}
        ),
        modality="image",
        identifier=f"image-{offset}",
        mm_position=PlaceholderRange(
            offset=offset, length=int((sizes[:, 0] * sizes[:, 1]).sum()) // per_token
        ),
    )


@pytest.mark.parametrize(("use_vit_merger", "mode"), [(True, "16x"), (False, "4x")])
def test_encode_trims_padded_slices(use_vit_merger: bool, mode: str) -> None:
    model = _Model()
    feature = _image(((2, 2), (2, 4)), use_vit_merger=use_vit_merger)

    _adapter(model).encode_multimodal([feature])

    [(slices, called_mode)] = model.calls
    assert called_mode == mode
    assert [tuple(s.shape) for s in slices] == [(3, _PATCH, 56), (3, _PATCH, 112)]
    pixels = feature.data["pixel_values"].data
    assert mx.array_equal(slices[0], mx.array(pixels[0, :, :, :56].numpy()))


@pytest.mark.parametrize("canvas", [True, False])
def test_positions_follow_the_checkpoint_rope(canvas: bool) -> None:
    # A 4x4 thumbnail and one 4x8 slice: 1 and 2 tokens in 16x mode.
    ids = _CANVAS_IDS
    tokens = [_TEXT, _TEXT, ids["image_start_id"], _PAD, ids["image_end_id"]]
    tokens += [ids["slice_start_id"], _PAD, _PAD, ids["slice_end_id"], _TEXT]
    feature = _image(((4, 4), (4, 8)), offset=2)

    positions, delta = _adapter(canvas=canvas).get_mrope_input_positions(
        tokens, [feature]
    )

    sequential = mx.broadcast_to(mx.arange(len(tokens)), (3, 1, len(tokens)))
    assert positions.shape == (3, 1, len(tokens))
    # 4.7's canvas M-RoPE packs image rows into fewer positions than tokens;
    # 4.6 and OCR 1.0 keep 1-D positions.
    assert mx.array_equal(positions, sequential).item() is not canvas
    assert delta == int(positions.max().item()) + 1 - len(tokens)
    assert (delta < 0) is canvas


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
