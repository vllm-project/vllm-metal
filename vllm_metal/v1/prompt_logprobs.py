# SPDX-License-Identifier: Apache-2.0
"""Prompt logprobs accounting and tensor construction for the Metal runner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import mlx.core as mx
import torch
from vllm.v1.outputs import LogprobsTensors

from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.sampling import Sampler

_LOGITS_LOGPROBS_MODES = ("raw_logits", "processed_logits")


@dataclass(frozen=True, slots=True)
class PromptLogprobsWindow:
    """Which rows of one prefill chunk produce prompt logprobs.

    The chunk forwards prompt positions ``[start_pos, start_pos + num_tokens)``.
    The row at position ``p`` predicts prompt token ``p + 1``, so the first
    ``num_logits`` rows of the chunk score prompt tokens
    ``[start_pos + 1, start_pos + 1 + num_logits)``; the row that predicts the
    first sampled token is not a prompt logprob.  ``completes`` is True when
    this chunk reaches the end of the prompt, which is when the accumulated
    tensors are handed to the engine.
    """

    start_pos: int
    num_logits: int
    completes: bool

    @property
    def first_target(self) -> int:
        return self.start_pos + 1


def prompt_logprobs_window(
    start_pos: int, num_tokens: int, prompt_len: int
) -> PromptLogprobsWindow:
    """Mirror of vLLM's ``_get_prompt_logprobs_dict`` chunk accounting."""
    num_remaining = prompt_len - (start_pos + 1)
    if num_tokens <= num_remaining:
        # A chunk with more prompt tokens to come; every row scores a prompt
        # token.  The == case has nothing left to score afterwards but the
        # engine still expects delivery on the completing step.
        return PromptLogprobsWindow(start_pos, num_tokens, completes=False)
    return PromptLogprobsWindow(start_pos, max(num_remaining, 0), completes=True)


class PromptLogprobsAccumulator:
    """Per-request ``LogprobsTensors`` filled one prefill chunk at a time."""

    def __init__(self, *, prompt_len: int, num_logprobs: int) -> None:
        if prompt_len < 1:
            raise ValueError("prompt_len must be at least 1")
        self.prompt_len = prompt_len
        self.num_logprobs = num_logprobs
        self.tensors = LogprobsTensors.empty_cpu(prompt_len - 1, num_logprobs + 1)

    def fill(self, window: PromptLogprobsWindow, chunk: LogprobsTensors) -> None:
        """Copy one chunk's rows into positions ``window.start_pos ...``."""
        start = window.start_pos
        end = start + window.num_logits
        self.tensors.logprob_token_ids[start:end].copy_(chunk.logprob_token_ids)
        self.tensors.logprobs[start:end].copy_(chunk.logprobs)
        self.tensors.selected_token_ranks[start:end].copy_(chunk.selected_token_ranks)


class PromptLogprobsTracker:
    """Keep partial scores across preemption and deliver them once per request.

    ``_active`` maps request IDs to (num_logprobs, scoring_start_pos).
    """

    def __init__(self) -> None:
        self._active: dict[str, tuple[int, int]] = {}
        self._in_progress: dict[str, PromptLogprobsAccumulator] = {}

    def register(
        self, req_id: str, num_logprobs: int, *, scoring_start_pos: int = 0
    ) -> None:
        """Track top-K scores starting with the token at ``scoring_start_pos + 1``."""
        self._active[req_id] = (num_logprobs, scoring_start_pos)

    def wants(self, req_id: str) -> bool:
        """Whether *req_id* still needs prompt logprobs."""
        return req_id in self._active

    def wants_any(self, req_ids: Iterable[str]) -> bool:
        """Whether any request still needs prompt logprobs."""
        return any(req_id in self._active for req_id in req_ids)

    def observe_chunk(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        start_pos: int,
        num_tokens: int,
        chunk_logits: mx.array,
        logprobs_mode: str,
    ) -> LogprobsTensors | None:
        """Score one prefill chunk's logits rows against the prompt.

        ``prompt_token_ids`` spans the full prompt. The chunk has ``num_tokens`` rows
        starting at ``start_pos``. Row ``i`` scores the next prompt position,
        ``start_pos + i + 1``. With two four-token chunks and
        ``scoring_start_pos=3``, the first score is for P4.

        ```text
        Chunk start_pos | i | Prompt row | Vocab IDs 0 ... V-1 | Target | Buffer row
               0        | 0 |     0      |       . ... .       | skip   |     -
               0        | 1 |     1      |       . ... .       | skip   |     -
               0        | 2 |     2      |       . ... .       | skip   |     -
               0        | 3 |     3      |       . ... .       | P4     |     0
               4        | 0 |     4      |       . ... .       | P5     |     1
               4        | 1 |     5      |       . ... .       | P6     |     2
               4        | 2 |     6      |       . ... .       | P7     |     3
               4        | 3 |     7      |       . ... .       | gen    |     -
        ```
        """
        num_logprobs, scoring_start_pos = self._active[req_id]

        # Start reading chunk_logits at chunk_offset. With 16 cached tokens
        # and scoring_start_pos=19, skip only rows 16..18 of the full prompt.
        chunk_offset = max(scoring_start_pos - start_pos, 0)
        if chunk_offset >= num_tokens:  # The whole chunk precedes scoring.
            return None

        # The window counts from scoring_start_pos. Rows 3..6 score P4..P7.
        window_start = start_pos + chunk_offset - scoring_start_pos
        window_len = num_tokens - chunk_offset
        scoring_prompt_len = len(prompt_token_ids) - scoring_start_pos

        window = prompt_logprobs_window(
            start_pos=window_start,
            num_tokens=window_len,
            prompt_len=scoring_prompt_len,
        )
        accumulator = self._in_progress.get(req_id)
        if accumulator is None:
            accumulator = PromptLogprobsAccumulator(
                prompt_len=scoring_prompt_len,
                num_logprobs=_resolve_num_logprobs(
                    num_logprobs, int(chunk_logits.shape[-1])
                ),
            )
            self._in_progress[req_id] = accumulator
        if window.num_logits > 0:
            target = scoring_start_pos + window.first_target  # Full prompt index.
            targets = prompt_token_ids[target : target + window.num_logits]
            chunk = gather_prompt_logprobs(
                chunk_logits[chunk_offset : chunk_offset + window.num_logits],
                targets,
                accumulator.num_logprobs,
                logprobs_mode=logprobs_mode,
            )
            accumulator.fill(window, chunk)
        if not window.completes:
            return None
        del self._in_progress[req_id]
        self._active.pop(req_id, None)
        return accumulator.tensors

    def discard(self, req_ids: set[str] | list[str]) -> None:
        """Drop prompt-logprobs state for finished or aborted requests."""
        for req_id in req_ids:
            self._active.pop(req_id, None)
            self._in_progress.pop(req_id, None)


def _resolve_num_logprobs(num_logprobs: int, vocab_size: int) -> int:
    return vocab_size if num_logprobs == -1 else num_logprobs


def gather_prompt_logprobs(
    logits_rows: mx.array,
    target_token_ids: list[int],
    num_logprobs: int,
    logprobs_mode: str = "raw_logprobs",
) -> LogprobsTensors:
    """Score ``target_token_ids`` against ``logits_rows`` (one row per target).

    Uses vLLM's own ``Sampler.compute_logprobs`` / ``gather_logprobs`` so the
    returned tensors carry the same layout as the sampled-token logprobs:
    column 0 is the target token, the rest are the top-``num_logprobs``
    alternatives, and ``selected_token_ranks`` holds the target's 1-based rank.

    In the ``observe_chunk`` example, ``K = num_logprobs``. Each ``logprobs[i, j]``
    scores ``logprob_token_ids[i, j]``. A target in the top K appears twice.

    ```text
    Prompt row | Column 0 | Column 1 | Column 2 | ... | Column K
    Position 3 |    P4    |  Top 1   |  Top 2   | ... |  Top K
    Position 4 |    P5    |  Top 1   |  Top 2   | ... |  Top K
    Position 5 |    P6    |  Top 1   |  Top 2   | ... |  Top K
    Position 6 |    P7    |  Top 1   |  Top 2   | ... |  Top K
    ```
    """
    if logits_rows.ndim != 2 or logits_rows.shape[0] != len(target_token_ids):
        raise ValueError(
            "logits_rows must be (num_targets, vocab); got shape "
            f"{tuple(logits_rows.shape)} for {len(target_token_ids)} targets"
        )
    mx.eval(logits_rows)
    logits = mlx_to_torch(logits_rows.astype(mx.float32), device="cpu")
    scores = (
        logits
        if logprobs_mode in _LOGITS_LOGPROBS_MODES
        else Sampler.compute_logprobs(logits)
    )
    targets = torch.tensor(target_token_ids, dtype=torch.int64)
    return Sampler.gather_logprobs(scores, num_logprobs, targets)
