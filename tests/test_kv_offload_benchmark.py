# SPDX-License-Identifier: Apache-2.0
"""KV offload serving benchmark checks."""

import json
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from tools.benchmark import kv_offload_benchmark as bench


@pytest.mark.parametrize(
    ("workload", "phase"),
    [("no_reuse", ""), ("spill_revisit", ".pass1"), ("restart", ".warm")],
)
def test_failed_requests_reject_the_sample(monkeypatch, tmp_path, workload, phase):
    # vllm bench serve can exit successfully even when a request failed.
    tag = f"{workload}-on-r0"
    failed_file = f"{tag}{phase}.json"
    calls = set()

    def run(cmd, **kwargs):
        path = Path(cmd[cmd.index("--result-filename") + 1])
        calls.add(path.name)
        failed = int(path.name == failed_file)
        result = {"completed": 2 - failed, "failed": failed, "median_ttft_ms": 100.0}
        path.write_text(json.dumps(result))
        return CompletedProcess(cmd, 0, stdout="", stderr="")

    server = Namespace(port=8000, max_tokens_cached=100000)
    monkeypatch.setattr(bench, "total_ram_gb", lambda: 32)
    monkeypatch.setattr(bench, "ServerProcess", lambda *args: nullcontext(server))
    monkeypatch.setattr(bench, "subprocess", Namespace(run=run))
    out = tmp_path / "report.json"
    status = bench.main(
        [
            "--model=offline",
            "--kv-cache-tokens=100000",
            f"--workload={workload}",
            "--num-prompts=2",
            "--repeats=1",
            "--no-disk-tier",
            f"--out={out}",
        ]
    )

    report = json.loads(out.read_text())
    assert status == 1
    assert len(report["failures"]) == 1
    assert "1 of 2 requests failed" in report["failures"][0]["error"]
    assert report["samples"][workload]["off"]
    assert not report["samples"][workload]["on"]
    assert workload not in report["summary"]
    if phase:
        assert f"{tag}.json" not in calls


@pytest.mark.parametrize("ram", [16, 24, 32, 64, 128, 256])
def test_default_fraction_does_not_warn_on_any_mac_size(monkeypatch, ram):
    monkeypatch.setattr(bench, "total_ram_gb", lambda: ram)

    assert bench.preflight_memory(Namespace(memory_fraction=0.8)) == []


@pytest.mark.parametrize("ram", [16, 24, 32, 64, 128])
def test_full_fraction_still_warns(monkeypatch, ram):
    monkeypatch.setattr(bench, "total_ram_gb", lambda: ram)

    warnings = bench.preflight_memory(Namespace(memory_fraction=1.0))

    assert len(warnings) == 1
    assert warnings[0].startswith("--memory-fraction 1.0 projects to")
