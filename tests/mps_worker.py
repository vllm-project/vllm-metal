# SPDX-License-Identifier: Apache-2.0
"""One fresh worker for the MPS integration checks.

These checks must register the Metal overrides before optional libraries load,
but they do not need a new interpreter per parameter.  Keep one spawned child
alive and dispatch labelled checks to it, reusing the setup and import cost.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

_ENV_OVERRIDES = {
    "VLLM_METAL_BACKEND": "mps",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}
_READY_TIMEOUT_S = 120
_REQUEST_TIMEOUT_S = 300


def _capture(check, *args):
    """Run one check and return its traceback, or None on success."""
    try:
        check(*args)
    except Exception:
        return traceback.format_exc()
    return None


def _worker_main(connection, env_overrides):
    os.environ.update(env_overrides)

    from tests import test_mps_backend as mps
    from tests import test_native_sampling as native

    checks = {
        "prompt_logprobs": mps._check_prompt_logprobs,
        "eagle3": mps._check_eagle3_draft_decode_inputs,
        "seeded_sampling": mps._check_seeded_sampling,
        "mrv2_sampling": mps._check_mrv2_sampling_filters,
        "sampling_filter": mps._check_mps_sampling_filter_on_padded_rows,
        "native_sampler": native._check_mps_sampler_against_upstream,
    }

    # This check documents that it runs in a fresh worker, before other
    # kernels are loaded.  It must therefore be the first work in the child.
    chunked = {
        logprobs: _capture(mps._check_chunked_verification, logprobs)
        for logprobs in (None, 5)
    }
    try:
        connection.send(None)  # ready
        while True:
            request = connection.recv()
            if request is None:
                break
            name, args = request
            if name == "chunked_verification":
                error = chunked[args[0]]
            else:
                error = _capture(checks[name], *args)
            connection.send(error)
    except EOFError:
        pass
    finally:
        connection.close()


class MPSWorker:
    """Parent-side handle for the shared fresh worker."""

    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_worker_main,
            args=(child, dict(_ENV_OVERRIDES)),
            name="mps-worker",
        )
        self._process.start()
        child.close()
        try:
            self._receive(_READY_TIMEOUT_S)
        except Exception:
            self.close()
            raise

    def _receive(self, timeout):
        if not self._connection.poll(timeout):
            raise AssertionError(
                "MPS worker did not answer within "
                f"{timeout}s; exitcode={self._process.exitcode}"
            )
        try:
            return self._connection.recv()
        except EOFError as exc:
            raise AssertionError(
                f"MPS worker exited early; exitcode={self._process.exitcode}"
            ) from exc

    def _request(self, name, *args) -> None:
        self._connection.send((name, args))
        error = self._receive(_REQUEST_TIMEOUT_S)
        if error is not None:
            raise AssertionError(f"MPS worker check {name!r} failed:\n{error}")

    def run(self, name, *args) -> None:
        self._request(name, *args)

    def chunked_result(self, logprobs) -> None:
        self._request("chunked_verification", logprobs)

    def close(self) -> None:
        if self._process.is_alive():
            try:
                self._connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            self._process.join(timeout=10)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=10)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=10)
        self._connection.close()
