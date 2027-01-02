# SPDX-License-Identifier: Apache-2.0
import json
import os
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import parity
import pytest


@pytest.fixture
def event(monkeypatch, tmp_path):
    payload = {
        "issue": {"number": 42, "pull_request": {}},
        "comment": {
            "body": "/ci parity",
            "user": {"login": "reviewer"},
            "author_association": "MEMBER",
        },
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(payload))
    for key, value in {
        "GITHUB_REPOSITORY": parity.REPOSITORY,
        "GITHUB_EVENT_NAME": "issue_comment",
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_SHA": "main-sha",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "123",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "PARITY_TESTED_SHA": "pr-sha",
    }.items():
        monkeypatch.setenv(key, value)


def test_read_only_user_cannot_launch_pr_code(event, monkeypatch):
    api = Mock(return_value={"permission": "read"})
    monkeypatch.setattr(parity, "github_api", api)
    assert parity.start() is None
    api.assert_called_once_with("collaborators/reviewer/permission")


def test_captured_fork_sha_and_original_check_are_used(event, monkeypatch):
    pr = {
        "state": "open",
        "head": {"sha": "pr-sha", "repo": {"full_name": "contributor/fork"}},
    }
    api = Mock(side_effect=[{"permission": "maintain"}, pr, {"id": 99}, pr, {}])
    monkeypatch.setattr(parity, "github_api", api)
    target = parity.start()
    assert target["repository"] == "contributor/fork"
    assert target["sha"] == "pr-sha"
    assert api.call_args.kwargs["data"]["head_sha"] == "pr-sha"

    pr["head"]["sha"] = "newer-pr-sha"
    parity.finish(target["check_id"], "failure")
    assert api.call_args.args == ("check-runs/99",)
    assert api.call_args.kwargs["data"]["conclusion"] == "failure"


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ({"head": {"sha": "a" * 40}}, "Up to date at report time."),
        ({"head": {"sha": "b" * 40}}, "Outdated"),
        (urllib.error.URLError("unavailable"), "Freshness unknown"),
    ],
)
def test_report_preserves_result_and_shows_freshness(
    event, monkeypatch, tmp_path, head, expected
):
    monkeypatch.setenv("PARITY_TESTED_SHA", "a" * 40)
    api = Mock(side_effect=[head, {}])
    monkeypatch.setattr(parity, "github_api", api)
    parity.finish("99", "success")
    assert api.call_args_list[0].args == ("pulls/42",)
    assert api.call_args.args == ("check-runs/99",)
    data = api.call_args.kwargs["data"]
    assert data["conclusion"] == "success"
    summary = data["output"]["summary"]
    assert f"Tested commit: `{'a' * 40}`" in summary
    assert expected in summary
    if isinstance(head, dict):
        assert f"Current PR head: `{head['head']['sha']}`" in summary
    assert summary in (tmp_path / "summary.md").read_text()


def test_nightly_report_does_not_fetch_pr_head(event, monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("PARITY_TESTED_SHA", "main-sha")
    api = Mock()
    monkeypatch.setattr(parity, "github_api", api)
    parity.finish("99", "success")
    assert api.call_count == 1
    assert api.call_args.args == ("check-runs/99",)
    assert (
        "Tested commit: `main-sha`" in api.call_args.kwargs["data"]["output"]["summary"]
    )


@pytest.mark.parametrize("event_name", ["schedule", "workflow_dispatch"])
def test_nightly_uses_event_sha_and_does_not_run_in_forks(
    event, monkeypatch, event_name
):
    api = Mock()
    monkeypatch.setattr(parity, "github_api", api)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    assert parity.resolve_target() == {
        "repository": parity.REPOSITORY,
        "sha": "main-sha",
        "key": "nightly",
    }
    monkeypatch.setenv("GITHUB_REPOSITORY", "contributor/fork")
    assert parity.start() is None
    api.assert_not_called()


@pytest.mark.parametrize(
    ("command", "check"), [("bench", "Benchmark"), ("test", "Self-hosted test")]
)
def test_comment_starts_only_its_own_check(event, monkeypatch, command, check):
    event_path = Path(os.environ["GITHUB_EVENT_PATH"])
    payload = json.loads(event_path.read_text())
    payload["comment"]["body"] = f"/ci {command}"
    event_path.write_text(json.dumps(payload))
    pr = {
        "state": "open",
        "head": {"sha": "pr-sha", "repo": {"full_name": "contributor/fork"}},
    }
    api = Mock(side_effect=[{"permission": "write"}, pr, {"id": 7}])
    monkeypatch.setattr(parity, "github_api", api)
    assert all(
        parity.start(other) is None for other in parity.COMMANDS.keys() - {command}
    )
    target = parity.start(command)
    assert (target["repository"], target["sha"]) == ("contributor/fork", "pr-sha")
    assert api.call_args.kwargs["data"]["name"] == check


def test_summary_preserves_parity_counts_and_missing_batches(tmp_path):
    (tmp_path / "speculative").mkdir()
    report = {"counts": {"EXACT": 30, "TOP_K_MATCH": 9, "FAIL": 1}, "passed": False}
    (tmp_path / "speculative/summary.json").write_text(
        json.dumps({"comparisons": {"target-vs-mtp-b1": report}})
    )
    (tmp_path / "speculative/mtp-b1.json").write_text(
        json.dumps({"stats": {"masked_verifications": 6}})
    )
    text = parity.summarize(
        tmp_path, model="Qwen/Qwen3.5-0.8B", revision="rev", sha="head"
    )
    assert "MTP B=1 suppressed the winning period on 6 verification rows" in text
    assert "Commit: `head`" in text and "Checkpoint revision: `rev`" in text
    assert "| Engine target → MTP | 1 | 30 | 9 | 1 | FAIL |" in text
    assert "| Engine target → MTP | 2 | — | — | — | Missing |" in text
    assert "same-model" not in text


def test_summary_distinguishes_dense_and_gguf_http_parity(tmp_path):
    (tmp_path / "gguf").mkdir()
    for folder, exact in [(tmp_path, 40), (tmp_path / "gguf", 24)]:
        report = {
            "counts": {"EXACT": exact, "TOP_K_MATCH": 40 - exact, "FAIL": 0},
            "passed": True,
        }
        (folder / "batch-1.json").write_text(json.dumps({"comparison": report}))

    text = parity.summarize(
        tmp_path, model="Qwen/Qwen3.5-0.8B", revision="rev", sha="head"
    )
    assert "| Native → HTTP target | 1 | 40 | 0 | 0 | PASS |" in text
    assert "| Native → HTTP GGUF Q6_K (top-8) | 1 | 24 | 16 | 0 | PASS |" in text
    assert "| Native → HTTP GGUF Q6_K (top-8) | 2 | — | — | — | Missing |" in text


@pytest.mark.parametrize("passed", [True, False])
def test_summary_exposes_acceptance_failure_and_incomplete_suite(tmp_path, passed):
    case = tmp_path / "acceptance/test_same_model0"
    case.mkdir(parents=True)
    (case.parent / "test_same_modelcurrent").symlink_to(case, target_is_directory=True)
    (case / "metrics.json").write_text(
        json.dumps(
            {
                "kind": "same-model",
                "batch_size": 1,
                "phases": {
                    "cold": {
                        "before": {
                            "num_drafts": 2,
                            "num_draft_tokens": 6,
                            "num_accepted_tokens": 6,
                            "per_position": [2, 2, 2],
                        },
                        "after": {
                            "num_drafts": 4,
                            "num_draft_tokens": 12,
                            "num_accepted_tokens": 11,
                            "per_position": [4, 4, 3],
                        },
                        "passed": passed,
                    }
                },
            }
        )
    )
    (tmp_path / "acceptance.xml").write_text(
        '<testsuites><testsuite tests="1" failures="1" errors="0" skipped="0" /></testsuites>'
    )
    text = parity.summarize(
        tmp_path, model="Qwen/Qwen3-0.6B", revision="rev", sha="head"
    )
    status = "PASS" if passed else "FAIL"
    assert (
        f"| same-model | 1 | cold | 2 | 5 / 6 | 83.33% | 3.50 | 100.0 / 100.0 / 50.0 | {status} |"
        in text
    )
    assert "| same-model | 1 | cached | — | — | — | — | — | Missing |" in text
    assert "| controlled | 2 | cached | — | — | — | — | — | Missing |" in text
    assert "Acceptance suite: 1 tests, 1 failures, 0 errors, 0 skipped." in text
    assert "| Native → same-model draft | 1 | — | — | — | Missing |" in text
    assert "| disk after restart | — | — | — | — | Missing |" in text
    assert "KV offload suite: missing JUnit result" in text


def test_summary_reports_each_kv_offload_restore(tmp_path):
    case = tmp_path / "kv-offload/test_restores0"
    case.mkdir(parents=True)
    (case.parent / "test_restorescurrent").symlink_to(case, target_is_directory=True)
    rows = [
        {
            "restore": "host pool",
            "restored_tokens": 992,
            "recomputed_tokens": 11,
            "disk_read_bytes": 0,
            "output": "EXACT",
            "passed": True,
        },
        {
            "restore": "disk after restart",
            "restored_tokens": 992,
            "recomputed_tokens": 11,
            "disk_read_bytes": 113_770_496,
            "output": "FAIL",
            "passed": False,
        },
    ]
    (case / "restores.json").write_text(
        json.dumps({"probe_tokens": 1003, "device_blocks": 192, "restores": rows})
    )
    (tmp_path / "kv-offload.xml").write_text(
        '<testsuites><testsuite tests="1" failures="1" errors="0" skipped="0" /></testsuites>'
    )
    text = parity.summarize(
        tmp_path, model="Qwen/Qwen3-0.6B", revision="rev", sha="head"
    )
    assert "| host pool | 992 | 11 | 0.0 | EXACT | PASS |" in text
    assert "| disk after restart | 992 | 11 | 108.5 | FAIL | FAIL |" in text
    assert "a 1003-token probe evicted from a 192-block device cache" in text
    assert "KV offload suite: 1 tests, 1 failures, 0 errors, 0 skipped." in text


def test_summary_marks_a_missing_kv_offload_restore(tmp_path):
    case = tmp_path / "kv-offload/test_restores0"
    case.mkdir(parents=True)
    row = {
        "restore": "host pool",
        "restored_tokens": 992,
        "recomputed_tokens": 11,
        "disk_read_bytes": 0,
        "output": "EXACT",
        "passed": True,
    }
    (case / "restores.json").write_text(json.dumps({"restores": [row]}))
    (tmp_path / "kv-offload.xml").write_text("<testsuites><testsuite")
    text = parity.summarize(
        tmp_path, model="Qwen/Qwen3-0.6B", revision="rev", sha="head"
    )
    assert "| host pool | 992 | 11 | 0.0 | EXACT | PASS |" in text
    assert "| disk after restart | — | — | — | — | Missing |" in text
    assert "KV offload suite: unreadable JUnit result" in text


def test_summary_rejects_duplicate_kv_offload_results(tmp_path):
    for name in ("first", "retry"):
        case = tmp_path / "kv-offload" / name
        case.mkdir(parents=True)
        (case / "restores.json").write_text(json.dumps({"restores": []}))
    with pytest.raises(ValueError, match="Duplicate KV offload results"):
        parity.summarize(tmp_path, model="Qwen/Qwen3-0.6B", revision="rev", sha="head")


def test_summary_does_not_choose_between_duplicate_attempts(tmp_path):
    for name in ("first", "retry"):
        case = tmp_path / "acceptance" / name
        case.mkdir(parents=True)
        (case / "metrics.json").write_text(
            json.dumps({"kind": "controlled", "batch_size": 1, "phases": {}})
        )
    with pytest.raises(ValueError, match="Duplicate acceptance results"):
        parity.summarize(tmp_path, model="Qwen/Qwen3-0.6B", revision="rev", sha="head")
