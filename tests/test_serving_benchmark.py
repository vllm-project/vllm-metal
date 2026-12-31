# SPDX-License-Identifier: Apache-2.0
"""Fail the decode regression gate only when the slowdown clears the tolerance."""

import json

import pytest

from tools.benchmark.serving_benchmark import check


def write_run(directory, tpot_ms, *, failed=0):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "median_tpot_ms": tpot_ms,
                "median_ttft_ms": 100.0,
                "output_throughput": 10.0,
                "num_prompts": 8,
                "failed": failed,
            }
        )
    )
    return directory


def test_pr_arm_within_tolerance_passes(tmp_path):
    main = write_run(tmp_path / "main", 16.0)
    pr = write_run(tmp_path / "pr", 17.4)
    summary = tmp_path / "summary.md"

    assert (
        check(
            main,
            pr_dir=pr,
            baseline=None,
            model="qwen3-0.6b",
            tolerance=0.10,
            output=summary,
        )
        == 0
    )
    assert "| main | 16.00 | 1.000 |" in summary.read_text()
    assert "pass" in summary.read_text()


def test_pr_arm_past_tolerance_fails(tmp_path):
    main = write_run(tmp_path / "main", 16.0)
    pr = write_run(tmp_path / "pr", 17.8)
    summary = tmp_path / "summary.md"

    assert (
        check(
            main,
            pr_dir=pr,
            baseline=None,
            model="qwen3-0.6b",
            tolerance=0.10,
            output=summary,
        )
        == 1
    )
    text = summary.read_text()
    assert "The PR is +11.3% against main" in text
    assert "merge `main` into it" in text


def test_scheduled_run_compares_against_the_recorded_limit(tmp_path):
    main = write_run(tmp_path / "main", 12.6)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"models": {"qwen35-0.8b": {"tpot_p50_ms": 12.33}}}))

    assert (
        check(
            main,
            pr_dir=None,
            baseline=baseline,
            model="qwen35-0.8b",
            tolerance=0.10,
            output=None,
        )
        == 0
    )

    write_run(tmp_path / "main", 14.0)
    summary = tmp_path / "summary.md"
    assert (
        check(
            main,
            pr_dir=None,
            baseline=baseline,
            model="qwen35-0.8b",
            tolerance=0.10,
            output=summary,
            report_only=True,
        )
        == 0
    )
    assert "**regression** (report only)" in summary.read_text()


def test_model_without_a_recorded_limit_is_an_error(tmp_path):
    main = write_run(tmp_path / "main", 12.6)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"models": {}}))

    with pytest.raises(SystemExit, match="no entry for qwen35-0.8b"):
        check(
            main,
            pr_dir=None,
            baseline=baseline,
            model="qwen35-0.8b",
            tolerance=0.10,
            output=None,
        )


def test_failed_requests_are_not_a_measurement(tmp_path):
    main = write_run(tmp_path / "main", 16.0, failed=3)

    with pytest.raises(SystemExit, match=r"3 of 8 requests failed"):
        check(
            main,
            pr_dir=None,
            baseline=tmp_path / "unused.json",
            model="qwen3-0.6b",
            tolerance=0.10,
            output=None,
        )
