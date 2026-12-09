# SPDX-License-Identifier: Apache-2.0
"""End-to-end correctness of align-mode prefix caching on hybrid GDN models.

``tools/hybrid_apc_parity_matrix.py --quick`` compares cache-off/on greedy
tokens across block edges, divergent suffixes, repeats, and a batch.
It asserts align mode, matching block sizes, and a real block-aligned prefix hit.
Both modes use a 544-token prefill cap to control shape-dependent rounding;
run the tool directly for the full diagnostic matrix.

Not in CI — requires local Qwen3.5-0.8B weights.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "hybrid_apc_parity_matrix.py"


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("VLLM_METAL_E2E", "1") != "1",
    reason="e2e disabled",
)
def test_hybrid_align_prefix_caching_is_lossless_and_hits() -> None:
    result = subprocess.run(
        [sys.executable, str(TOOL), "--quick"],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0 and "PARITY PASS" in result.stdout, (
        f"parity gate failed (exit {result.returncode}):\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    )


@pytest.mark.slow
def test_mps_hybrid_prefix_restore_preserves_batched_generation(tmp_path):
    """Exercise real MPS state initialization, chunk boundaries and cache hits."""
    import json
    import random
    import urllib.request

    from tests.e2e.test_kv_offload_e2e import _counters
    from tools.check_parity import http_generate, serving
    from tools.parity_utils import parity_report

    model = os.environ.get("QWEN35_MODEL_PATH")
    assert model, "set QWEN35_MODEL_PATH to unquantized Qwen3.5-0.8B"
    rows = []
    for seed, length in ((10, 513), (20, 769)):
        rng = random.Random(seed)
        rows.append(
            {
                "prompt": f"seed {seed}",
                "input_ids": [rng.randrange(1000, 100000) for _ in range(length)],
            }
        )
    env = dict(os.environ, VLLM_METAL_BACKEND="mps", PYTORCH_ENABLE_MPS_FALLBACK="0")
    reference = None
    reports = []
    for caching in (False, True):
        with serving(
            model,
            max_model_len=1024,
            max_num_seqs=2,
            gpu_memory_utilization=0.35,
            prefix_caching=caching,
            log_path=tmp_path / f"prefix-{caching}.log",
            env=env,
            extra_args=["--max-num-batched-tokens", "128"],
        ) as url:
            first = http_generate(url, model, rows, 16, top_k=5, batch_size=2)
            if reference is None:
                reference = first
                continue
            reports.append(parity_report(reference, first, max_tokens=16, top_k=5))
            before = _counters(url)
            with urllib.request.urlopen(
                url.removesuffix("/v1") + "/health_generate", timeout=30
            ) as response:
                assert response.status == 200
            restored = http_generate(url, model, rows, 16, top_k=5, batch_size=2)
            after = _counters(url)
            assert after["local_cache_hit"] - before["local_cache_hit"] >= 512
            reports.append(parity_report(reference, restored, max_tokens=16, top_k=5))
    (tmp_path / "parity.json").write_text(json.dumps(reports, indent=2))
    assert all(report["passed"] for report in reports), reports
