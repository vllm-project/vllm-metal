# SPDX-License-Identifier: Apache-2.0
"""M-RoPE position helpers for multimodal placeholders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec

if TYPE_CHECKING:
    from vllm_metal.v1.model_adapter import MultimodalEncodeResult


def place_encoder_mrope_positions(
    positions: mx.array,
    features: Sequence[MultiModalFeatureSpec],
    encoder_outputs: Mapping[str, MultimodalEncodeResult],
) -> tuple[mx.array, int | None]:
    """Put encoder-supplied positions into each feature's placeholder.

    ``positions`` is the ``(3, 1, seq_len)`` prompt layout.  An encoder output
    with ``mrope_positions`` replaces its placeholder's positions, counted on
    from the token before the placeholder, as vLLM's
    ``recompute_mrope_positions`` does after video pruning.  Positions after
    the placeholder already follow the unpruned video, so they stay.  Features
    without a cached output (a prefix-cache hit, or a placeholder an earlier
    chunk finished) keep the prompt layout, which this step does not read.

    Returns the positions and the new ``mrope_position_delta``, or ``None``
    for the delta when no placeholder changed.
    """
    placed: np.ndarray | None = None
    for feature in features:
        output = encoder_outputs.get(feature.identifier)
        if output is None or output.mrope_positions is None:
            continue
        if placed is None:
            # Unpruned features never reach here, so their prefill skips the copy.
            placed = np.array(positions[:, 0, :])
        feature_positions = output.mrope_positions
        start = feature.mm_position.offset
        length = feature.mm_position.length
        if tuple(feature_positions.shape) != (3, length):
            raise ValueError(
                f"Feature {feature.identifier!r}: encoder positions have shape "
                f"{tuple(feature_positions.shape)}, expected (3, {length})."
            )
        base = int(placed[:, start - 1].max()) + 1 if start > 0 else 0
        placed[:, start : start + length] = np.array(feature_positions) + base

    if placed is None:
        return positions, None
    seq_len = placed.shape[1]
    delta = int(placed.max()) + 1 - seq_len
    return mx.array(placed, dtype=positions.dtype)[:, None, :], delta
