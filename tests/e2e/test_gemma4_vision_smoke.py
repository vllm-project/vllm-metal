# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 image and text requests through the real paged engine."""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import pytest
from PIL import Image
from vllm import LLM, SamplingParams

from tools.gemma4_tiny_checkpoint import build_tiny_checkpoint

pytestmark = [
    pytest.mark.slow,
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("VLLM_METAL_E2E", "1") != "1", reason="e2e disabled"
    ),
]

IMAGE_SIZES = [(1, 1), (900, 3), (3, 900), (224, 224), (300, 200), (4096, 4096)]


@pytest.fixture(autouse=True)
def mlx_engine_environment(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")


@pytest.fixture(scope="module")
def vision_checkpoint(tmp_path_factory) -> Path:
    return build_tiny_checkpoint(tmp_path_factory.mktemp("gemma4-vision"))


def serve_requests(
    checkpoint: Path, image_batches: list[list[tuple[int, int]]], expected_path: str
) -> None:
    """Check generation and the selected path inside an isolated engine process."""
    logs = io.StringIO()
    logging.getLogger("vllm_metal").addHandler(logging.StreamHandler(logs))
    llm = LLM(
        model=str(checkpoint),
        max_model_len=2048,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.3,
        limit_mm_per_prompt={"image": 2},
        enable_prefix_caching=True,
    )
    sampling_params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)

    for sizes in image_batches:
        content = [
            {"type": "image_pil", "image_pil": Image.new("RGB", size, "red")}
            for size in sizes
        ]
        content.append({"type": "text", "text": "Describe the input."})
        outputs = llm.chat(
            [{"role": "user", "content": content}], sampling_params=sampling_params
        )

        assert len(outputs) == 1
        assert len(outputs[0].outputs[0].token_ids) == sampling_params.max_tokens
    assert expected_path in logs.getvalue()


@pytest.mark.parametrize(
    ("attention_path", "expected_path"),
    [
        pytest.param("kernel", "Metal: mm_prefix ranges", id="tiled"),
        pytest.param(
            "recompute", "Metal: bidirectional image attention:", id="recompute"
        ),
    ],
)
def test_image_requests_use_the_selected_attention_path(
    vision_checkpoint, run_in_spawn_process, monkeypatch, attention_path, expected_path
) -> None:
    monkeypatch.setenv("VLLM_METAL_MM_PREFIX_PATH", attention_path)
    image_batches = [[size] for size in IMAGE_SIZES] + [[(224, 224), (300, 200)], []]

    run_in_spawn_process(
        serve_requests, vision_checkpoint, image_batches, expected_path, timeout=600
    )


def test_text_only_checkpoint_generates_tokens(tmp_path, run_in_spawn_process) -> None:
    checkpoint = build_tiny_checkpoint(tmp_path / "text", with_vision=False)

    run_in_spawn_process(
        serve_requests, checkpoint, [[]], "forcing text-only backbone", timeout=600
    )
