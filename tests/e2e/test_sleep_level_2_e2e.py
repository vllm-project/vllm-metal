# SPDX-License-Identifier: Apache-2.0
"""End-to-end sleep level 2: release weights, reload, preserve tokens."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest

# Must be set before vLLM imports the engine.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.environ.get("SLEEP_TEST_MODEL", "")


@pytest.mark.slow
@pytest.mark.skipif(
    not MODEL or not Path(MODEL).exists(),
    reason="set SLEEP_TEST_MODEL to a local MLX checkpoint",
)
def test_sleep_level_2_reloads_weights() -> None:
    llm = LLM(
        model=MODEL,
        enable_sleep_mode=True,
        max_model_len=4096,
        gpu_memory_utilization=0.5,
    )
    try:
        params = SamplingParams(temperature=0.0, max_tokens=8)
        baseline = list(llm.generate(["Hello"], params)[0].outputs[0].token_ids)

        for _ in range(2):
            llm.sleep(level=2)
            assert llm.llm_engine.model_executor.is_sleeping
            llm.wake_up(tags=["weights"])
            llm.collective_rpc("reload_weights")
            llm.wake_up(tags=["kv_cache"])
            assert not llm.llm_engine.model_executor.is_sleeping

            out = list(llm.generate(["Hello"], params)[0].outputs[0].token_ids)
            assert out == baseline
    finally:
        del llm
        gc.collect()
