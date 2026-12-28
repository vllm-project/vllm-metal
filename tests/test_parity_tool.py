# SPDX-License-Identifier: Apache-2.0

import io
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from tools.check_parity import (
    check_parity,
    compare_results,
    http_generate,
    http_result,
    main,
    serving,
)
from tools.parity_utils import parity_report


class TestParityTool:
    @staticmethod
    def _result(tokens, candidates):
        return {
            "prompt": "test prompt",
            "tokens": tokens,
            "text": str(tokens),
            "top_logprobs": [
                [
                    {"id": token, "text": str(token), "rank": rank, "logprob": -rank}
                    for rank, token in enumerate(step, start=1)
                ]
                for step in candidates
            ],
        }

    def test_exact_mode_rejects_different_tokens(self):
        ref = self._result([1, 2], [])
        assert compare_results([ref], [ref], max_tokens=2)
        got = self._result([1, 3], [])
        assert not compare_results([ref], [got], max_tokens=2)

    def test_top_k_accepts_first_divergence_only(self, capsys):
        ref = self._result([1, 5, 8], [[1], [5, 6]])
        got = self._result([1, 6, 9], [[1], [6, 5]])
        assert compare_results([ref], [got], max_tokens=3, top_k=2)
        output = capsys.readouterr().out
        assert output.startswith("TOP_K_MATCH")
        assert "remaining continuation not compared" in output

    def test_top_k_requires_mutual_membership_within_requested_rank(self):
        ref = self._result([1, 5], [[1], [5, 6]])
        # The sampled token can be returned outside the requested top-K.
        got = self._result([1, 6], [[1], [6, 7, 5]])
        assert not compare_results([ref], [got], max_tokens=2, top_k=2)

    def test_incomplete_generation_cannot_pass_top_k(self):
        ref = self._result([1], [[1, 6]])
        got = self._result([6], [[6, 1]])
        assert not compare_results([ref], [got], max_tokens=2, top_k=2)

    def test_report_keeps_exact_tolerant_and_failed_counts_separate(self):
        ref = self._result([1, 5], [[1], [5, 6]])
        near = self._result([1, 6], [[1], [6, 5]])
        wrong = self._result([1, 7], [[1], [7, 8]])
        report = parity_report([ref] * 3, [ref, near, wrong], max_tokens=2, top_k=2)
        assert not report["passed"]
        assert report["counts"] == {"EXACT": 1, "TOP_K_MATCH": 1, "FAIL": 1}
        assert [r["first_divergence"] for r in report["results"]] == [None, 1, 1]

    def test_top_k_one_still_rejects_divergent_choices(self):
        ref = self._result([1, 5], [[1], [5, 6]])
        got = self._result([1, 6], [[1], [6, 5]])
        assert not compare_results([ref], [got], max_tokens=2, top_k=1)

    @pytest.mark.parametrize("outputs", [[], [{}]])
    def test_missing_pairs_cannot_pass(self, outputs):
        with pytest.raises(ValueError, match="nonempty"):
            parity_report([], outputs, max_tokens=2, top_k=5)

    def test_different_input_ids_cannot_pass(self):
        ref = {**self._result([1], []), "input_ids": [10]}
        got = {**ref, "input_ids": [20]}
        with pytest.raises(ValueError, match="different token IDs"):
            parity_report([ref], [got], max_tokens=1)

    def test_missing_divergence_logprobs_cannot_pass(self):
        ref = self._result([1, 5], [[1], [5, 6]])
        got = self._result([1, 6], [])
        with pytest.raises(ValueError, match="Missing logprobs"):
            parity_report([ref], [got], max_tokens=2, top_k=2)

    def test_http_logprobs_exclude_sampled_token_outside_top_k(self):
        choice = {
            "token_ids": [6],
            "text": "six",
            "logprobs": {
                "top_logprobs": [{"token_id:6": -3, "token_id:1": -1, "token_id:5": -2}]
            },
        }
        got = http_result(choice, top_k=2)
        assert {entry["id"] for entry in got["top_logprobs"][0]} == {1, 5}

    @pytest.mark.parametrize(
        ("batch_size", "expected_prompts"),
        [(1, [[10], [20], [30]]), (2, [[[10], [20]], [30]])],
    )
    def test_http_prompt_batches_keep_reference_order(
        self, monkeypatch, batch_size, expected_prompts
    ):
        sent = []

        def respond(request, timeout):
            assert request.full_url == "http://localhost:8000/v1/completions"
            payload = json.loads(request.data)
            assert payload["ignore_eos"] and payload["return_token_ids"]
            assert payload["return_tokens_as_token_ids"]
            assert payload["temperature"] == 0
            assert payload["repetition_penalty"] == 1.0
            assert payload["presence_penalty"] == payload["frequency_penalty"] == 0.0
            assert payload["top_k"] == -1 and payload["top_p"] == 1.0
            sent.append(payload["prompt"])
            prompts = payload["prompt"]
            if isinstance(prompts[0], int):
                prompts = [prompts]
            choices = [
                {
                    "index": i,
                    "prompt_token_ids": ids,
                    "token_ids": [ids[0] + 1],
                    "text": str(ids[0] + 1),
                    "logprobs": {"top_logprobs": [{f"token_id:{ids[0] + 1}": -1}]},
                }
                for i, ids in enumerate(prompts)
            ]
            return io.BytesIO(json.dumps({"choices": choices[::-1]}).encode())

        monkeypatch.setattr("urllib.request.urlopen", respond)
        results = http_generate(
            "http://localhost:8000/v1/",
            "model",
            [{"input_ids": [10]}, {"input_ids": [20]}, {"input_ids": [30]}],
            max_tokens=1,
            top_k=1,
            batch_size=batch_size,
        )
        assert sent == expected_prompts
        assert [result["tokens"] for result in results] == [[11], [21], [31]]

    @pytest.mark.parametrize("indices", [[0], [0, 0]])
    def test_http_rejects_missing_or_duplicate_choices(self, monkeypatch, indices):
        choices = [
            {"index": i, "prompt_token_ids": [1], "token_ids": [2], "text": "two"}
            for i in indices
        ]
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda *args, **kwargs: io.BytesIO(
                json.dumps({"choices": choices}).encode()
            ),
        )
        with pytest.raises(ValueError):
            http_generate(
                "http://localhost/v1",
                "model",
                [{"input_ids": [1]}] * 2,
                1,
                batch_size=2,
            )

    def test_http_rejects_changed_input_ids(self, monkeypatch):
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda *args, **kwargs: io.BytesIO(
                b'{"choices": [{"index": 0, "prompt_token_ids": [99]}]}'
            ),
        )
        with pytest.raises(ValueError, match="input token IDs"):
            http_generate("http://localhost/v1", "model", [{"input_ids": [1]}], 1)

    @pytest.mark.parametrize(
        "backend,spec",
        [
            ("mlx", None),
            ("mps", None),
            (
                "mps",
                {"method": "eagle3", "model": "draft", "num_speculative_tokens": 3},
            ),
        ],
        ids=["mlx", "mps", "mps-eagle3"],
    )
    def test_canonical_flow_reuses_reference_and_server(
        self, monkeypatch, tmp_path, backend, spec
    ):
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)
        monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        events = []
        row = {**self._result([2], [[2, 3]]), "input_ids": [1]}

        def generate_reference(command, **kwargs):
            path = Path(command[command.index("--generate-reference") + 1])
            assert json.loads(path.read_text()) == ["test prompt"]
            path.write_text(json.dumps([row]))
            events.append("reference exited")

        @contextmanager
        def server(
            model,
            max_model_len,
            max_num_seqs,
            gpu_memory_utilization,
            log_path,
            env,
            additional_config,
            trust_remote_code,
            speculative_config=None,
            extra_args=None,
        ):
            assert speculative_config == spec
            assert extra_args == ["--max-logprobs", "32"]
            assert not trust_remote_code
            assert max_num_seqs == 2
            assert gpu_memory_utilization == 0.65
            assert env["VLLM_METAL_BACKEND"] == backend
            if backend == "mps":
                assert env["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
            assert additional_config is None
            events.append("server started")
            yield "http://localhost/v1"
            events.append("server stopped")

        def generate(base_url, model, reference, max_tokens, top_k, batch_size):
            assert top_k == 32
            events.append(f"batch size {batch_size}")
            return [self._result([3], [[3, 2]])]

        monkeypatch.setattr("subprocess.run", generate_reference)
        monkeypatch.setattr("tools.check_parity.serving", server)
        monkeypatch.setattr("tools.check_parity.http_generate", generate)
        assert check_parity(
            str(tmp_path),
            ["test prompt"],
            1,
            top_k=32,
            output_dir=tmp_path,
            speculative_config=spec,
        )
        assert events == [
            "reference exited",
            "server started",
            "batch size 1",
            "batch size 2",
            "server stopped",
        ]
        report = json.loads((tmp_path / "batch-2.json").read_text())
        assert report["comparison"]["counts"] == {
            "EXACT": 0,
            "TOP_K_MATCH": 1,
            "FAIL": 0,
        }

    def test_trust_remote_code_reaches_reference_and_server(
        self, tmp_path, monkeypatch
    ) -> None:
        commands = []
        trusted = []
        row = {**self._result([2], []), "input_ids": [1]}

        def generate_reference(command, **kwargs):
            commands.append(command)
            path = Path(command[command.index("--generate-reference") + 1])
            path.write_text(json.dumps([row]))

        @contextmanager
        def server(*args, speculative_config=None, extra_args=None):
            assert speculative_config is None
            trusted.append(args[-1])
            yield "http://localhost/v1"

        monkeypatch.setattr("subprocess.run", generate_reference)
        monkeypatch.setattr("tools.check_parity.serving", server)
        monkeypatch.setattr("tools.check_parity.http_generate", lambda *args: args[2])

        assert check_parity(
            str(tmp_path),
            ["test prompt"],
            1,
            batch_sizes=(1,),
            output_dir=tmp_path,
            trust_remote_code=True,
            reference_backend="mlx-vlm",
        )
        assert "--trust-remote-code" in commands[0]
        assert commands[0][commands[0].index("--reference-backend") + 1] == "mlx-vlm"
        assert trusted == [True]

    def test_reference_model_reaches_reference_and_server_tokenizer(
        self, tmp_path, monkeypatch
    ) -> None:
        # The Hugging Face cache links each file name to an extensionless blob.
        blob = tmp_path / "blob"
        blob.write_bytes(b"")
        gguf = tmp_path / "model.gguf"
        gguf.symlink_to(blob)
        dense = tmp_path / "dense"
        dense.mkdir()
        commands = []
        servers = []
        row = {**self._result([2], []), "input_ids": [1]}

        def generate_reference(command, **kwargs):
            commands.append(command)
            path = Path(command[command.index("--generate-reference") + 1])
            path.write_text(json.dumps([row]))

        @contextmanager
        def server(model, *args, speculative_config=None, extra_args=None):
            servers.append((model, extra_args))
            yield "http://localhost/v1"

        monkeypatch.setattr("subprocess.run", generate_reference)
        monkeypatch.setattr("tools.check_parity.serving", server)
        monkeypatch.setattr("tools.check_parity.http_generate", lambda *args: args[2])

        assert check_parity(
            str(gguf),
            ["test prompt"],
            1,
            batch_sizes=(1,),
            output_dir=tmp_path,
            reference_model=str(dense),
        )
        assert commands[0][commands[0].index("--model") + 1] == str(dense)
        assert servers == [(str(gguf), ["--tokenizer", str(dense)])]

    @pytest.mark.parametrize(
        "option",
        [["--trust-remote-code"], ["--reference-model", "dense"]],
        ids=["trust-remote-code", "reference-model"],
    )
    def test_unsupported_options_are_rejected_with_speculative_method(
        self, monkeypatch, capsys, option
    ) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "check_parity.py",
                "--model",
                "target",
                "--method",
                "draft_model",
                "--draft",
                "draft",
                *option,
            ],
        )

        with pytest.raises(SystemExit) as exc:
            main()

        assert exc.value.code == 2
        assert f"{option[0]} cannot be combined with --method" in (
            capsys.readouterr().err
        )


@pytest.mark.parametrize(
    "prefix_caching,flag",
    [(False, "--no-enable-prefix-caching"), (True, "--enable-prefix-caching")],
)
def test_serving_sets_prefix_caching_and_appends_args(
    monkeypatch, tmp_path, prefix_caching, flag
):
    commands = []

    class Exited:
        pid = 12345

        def __init__(self, command, **kwargs):
            commands.append(command)

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("subprocess.Popen", Exited)
    monkeypatch.setattr("os.killpg", lambda pid, sig: None)
    extra = ["--kv-offloading-size", "1"]
    with (
        pytest.raises(RuntimeError, match="exited during startup"),
        serving(
            "model",
            64,
            1,
            0.5,
            tmp_path / "log",
            {},
            prefix_caching=prefix_caching,
            extra_args=extra,
        ),
    ):
        pass
    [command] = commands
    assert flag in command
    assert ("--no-enable-prefix-caching" in command) != prefix_caching
    assert command[-2:] == extra


def test_serving_leaves_unset_memory_utilization_to_vllm(monkeypatch, tmp_path):
    commands = []

    class Exited:
        pid = 12345

        def __init__(self, command, **kwargs):
            commands.append(command)

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("subprocess.Popen", Exited)

    def only_exited_processes(pid, sig):
        raise PermissionError  # as macOS does; must not hide the startup error

    monkeypatch.setattr("os.killpg", only_exited_processes)
    with (
        pytest.raises(RuntimeError, match="exited during startup"),
        serving("model", 64, 1, None, tmp_path / "log", {}),
    ):
        pass
    [command] = commands
    assert "--gpu-memory-utilization" not in command
