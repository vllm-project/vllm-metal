# SPDX-License-Identifier: Apache-2.0
"""Run the MPS integration checks in one fresh spawn worker."""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

_ENV = {
    "VLLM_METAL_BACKEND": "mps",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}
_TIMEOUT_S = 300


def _serve(connection):
    os.environ.update(_ENV)
    while (request := connection.recv()) is not None:
        check, args = request
        try:
            check(*args)
        except Exception:
            connection.send(traceback.format_exc())
        else:
            connection.send(None)


class MPSWorker:
    """Parent-side handle for the shared fresh worker."""

    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_serve, args=(child,))
        self._process.start()
        child.close()
        self._closed = False

    def run(self, check, *args) -> None:
        if self._closed:
            raise AssertionError("the shared MPS worker is closed")
        self._connection.send((check, args))
        if not self._connection.poll(_TIMEOUT_S):
            self.close()
            raise AssertionError(f"{check.__name__} timed out")
        try:
            error = self._connection.recv()
        except EOFError as exc:
            self.close()
            raise AssertionError(
                f"{check.__name__}: MPS worker exited (exitcode={self._process.exitcode})"
            ) from exc
        if error is not None:
            raise AssertionError(f"{check.__name__} failed:\n{error}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.is_alive():
            self._process.kill()
        self._process.join()
        self._connection.close()
