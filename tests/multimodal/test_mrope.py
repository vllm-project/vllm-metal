# SPDX-License-Identifier: Apache-2.0
"""Tests for placing encoder-supplied M-RoPE positions."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.mrope import place_encoder_mrope_positions


def _feature(identifier: str, *, offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="video",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _prompt_positions(seq_len: int) -> mx.array:
    return mx.broadcast_to(mx.arange(seq_len, dtype=mx.int32), (3, 1, seq_len))


def test_features_without_encoder_positions_keep_the_prompt_layout() -> None:
    """A placeholder an earlier chunk finished, or a prefix-cache hit, has no
    cached output; its positions are not read this step."""
    positions = _prompt_positions(4)
    feature = _feature("vid-0", offset=1, length=2)
    outputs = {"img-0": SimpleNamespace(mrope_positions=None)}

    placed, delta = place_encoder_mrope_positions(positions, [feature], outputs)

    assert placed is positions
    assert delta is None


def test_placeholder_at_the_prompt_start_counts_from_zero() -> None:
    feature = _feature("vid-0", offset=0, length=2)
    outputs = {"vid-0": SimpleNamespace(mrope_positions=mx.array([[0, 2]] * 3))}

    placed, delta = place_encoder_mrope_positions(
        _prompt_positions(3), [feature], outputs
    )

    assert placed[:, 0, :].tolist() == [[0, 2, 2]] * 3
    assert delta == 0


def test_rejects_positions_that_do_not_cover_the_placeholder() -> None:
    feature = _feature("vid-0", offset=1, length=3)
    outputs = {"vid-0": SimpleNamespace(mrope_positions=mx.zeros((3, 2)))}

    with pytest.raises(ValueError, match=r"expected \(3, 3\)"):
        place_encoder_mrope_positions(_prompt_positions(5), [feature], outputs)
