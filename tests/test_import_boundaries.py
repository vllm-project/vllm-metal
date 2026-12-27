# SPDX-License-Identifier: Apache-2.0
"""Leaf modules must stay importable without pulling in the runner or worker."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_leaf_import_boundaries() -> None:
    """Check all three cold-import boundaries in one clean interpreter."""
    code = textwrap.dedent(
        """
        import sys

        import vllm_metal.attention.impls.mm_prefix

        if any(
            name in sys.modules
            for name in (
                "mlx.core",
                "torch",
                "vllm_metal.attention.impls.sdpa",
                "vllm_metal.v1.model_runner",
                "vllm_metal.v1.worker",
            )
        ):
            raise SystemExit("mm_prefix imported a non-leaf module")

        import vllm_metal.attention.impls.bidi_prefill

        for name in (
            "vllm_metal.attention.impls.sdpa",
            "vllm_metal.v1.model_runner",
            "vllm_metal.v1.worker",
        ):
            if name in sys.modules:
                raise SystemExit(f"bidi_prefill imported {name}")

        import vllm_metal.multimodal.embeddings
        import vllm_metal.multimodal.gemma4
        import vllm_metal.multimodal.gemma4.adapter
        import vllm_metal.multimodal.gemma4.geometry
        import vllm_metal.multimodal.gemma4.sidecar
        import vllm_metal.multimodal.qwen3_vl
        import vllm_metal.multimodal.qwen3_vl.adapter
        import vllm_metal.v1.mm.encoder_cache

        if "vllm_metal.v1.worker" in sys.modules:
            raise SystemExit("multimodal helpers imported vllm_metal.v1.worker")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
