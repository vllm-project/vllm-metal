# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-V multimodal adapter exports."""

from __future__ import annotations

from vllm_metal.multimodal.minicpmv.adapter import (
    MiniCPMVMultimodalAdapter,
    MiniCPMVVisionEncodeResult,
)

__all__ = ["MiniCPMVMultimodalAdapter", "MiniCPMVVisionEncodeResult"]
