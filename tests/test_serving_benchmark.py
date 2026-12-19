# SPDX-License-Identifier: Apache-2.0
"""Check the fixed workload used by the weekly and PR benchmarks."""

import json
from contextlib import nullcontext
from unittest.mock import patch

import pytest

from tools.benchmark import serving_benchmark as bench


def run_benchmark(tmp_path, lengths):
    output = tmp_path / "pr"
    result = {
        "num_prompts": 8,
        "failed": 0,
        "completed": len(lengths),
        "output_lens": lengths,
        "total_output_tokens": sum(lengths),
        "median_ttft_ms": 100,
        "median_tpot_ms": 10,
        "output_throughput": 75.5,
    }

    def write_result(*args, **kwargs):
        (output / "result.json").write_text(json.dumps(result))

    with (
        patch.object(bench, "serving", return_value=nullcontext("http://localhost/v1")),
        patch.object(bench.subprocess, "run", side_effect=write_result),
    ):
        bench.run(str(tmp_path), output, 8589934592)


@pytest.mark.parametrize(
    "lengths",
    [[2] * 8, [128] * 7, [127, 129] + [128] * 6],
    ids=["short", "missing-request", "correct-total-wrong-lengths"],
)
def test_incomplete_workload_fails_and_hides_throughput(tmp_path, lengths):
    with pytest.raises(SystemExit, match="Expected") as error:
        run_benchmark(tmp_path, lengths)

    summary = bench.summarize(tmp_path, title="test")
    assert str(error.value) in summary
    assert "| 75.5 |" not in summary


def test_complete_workload_reports_throughput(tmp_path):
    run_benchmark(tmp_path, [128] * 8)
    assert "| 75.5 |" in bench.summarize(tmp_path, title="test")
