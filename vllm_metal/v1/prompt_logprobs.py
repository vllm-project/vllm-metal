# SPDX-License-Identifier: Apache-2.0
"""Prompt logprobs accounting and tensor construction for the Metal runner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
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


@dataclass
class _PromptRequest:
    # How many top tokens to return alongside the actual one (prompt_logprobs).
    # 0 keeps just the actual token, -1 keeps the whole vocabulary, and
    # None skips this output.
    num_logprobs: int | None

    # With prompt_logprob_start=3, we use row 3 to score the token at position 4.
    scoring_start_pos: int

    # If the caller passes [3, 7] as the first row of prompt_logprob_token_ids,
    # we read vocabulary columns 3 and 7 from the first scored row (row 3 above).
    requested_token_ids: np.ndarray | None

    # When prompt_logprobs is set, we build RequestOutput.prompt_logprobs
    # one chunk at a time. For each row we keep the actual next token's
    # score and rank, plus the top K token IDs and their scores.
    accumulator: PromptLogprobsAccumulator | None = None

    # With prompt_logprob_token_ids, we fill RequestOutput.prompt_token_id_logprobs
    # in the same shape and order as requested_token_ids. At [i, j] we store
    # the score for requested_token_ids[i, j], or -inf for padding (-1).
    token_id_scores: torch.Tensor | None = None

    def fill_token_id_scores(
        self, window: PromptLogprobsWindow, scores: torch.Tensor
    ) -> None:
        """Gather the requested vocabulary columns for this chunk's rows."""
        assert self.requested_token_ids is not None

        # Allocate once, when the first scored chunk arrives. Earlier chunks
        # may fall entirely before scoring_start_pos.
        if self.token_id_scores is None:
            if window.start_pos != 0:
                raise RuntimeError("Missing initial prompt token ID scores")
            self.token_id_scores = scores.new_empty(self.requested_token_ids.shape)
        rows = slice(window.start_pos, window.start_pos + window.num_logits)
        ids = torch.tensor(
            self.requested_token_ids[rows], dtype=torch.long, device="cpu"
        )
        # gather needs a valid column index. Read column 0 for padding (-1),
        # then replace those scores with -inf.
        dest = self.token_id_scores[rows]
        torch.gather(scores, 1, ids.clamp_min(0), out=dest)
        dest.masked_fill_(ids < 0, -torch.inf)


class PromptLogprobsTracker:
    """Keep partial scores across preemption and deliver them once per request."""

    def __init__(self) -> None:
        self._active: dict[str, _PromptRequest] = {}

    def register(
        self,
        req_id: str,
        num_logprobs: int | None,
        *,
        scoring_start_pos: int = 0,
        requested_token_ids: np.ndarray | None = None,
    ) -> None:
        """Track top-K and/or explicit IDs from prompt row ``scoring_start_pos``.

        Re-registering an active ``req_id`` after preemption during prefill
        preserves the original scoring settings and all scores collected so far.
        """
        self._active.setdefault(
            req_id, _PromptRequest(num_logprobs, scoring_start_pos, requested_token_ids)
        )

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
    ) -> tuple[LogprobsTensors | None, torch.Tensor | None] | None:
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
        request = self._active[req_id]
        scoring_start_pos = request.scoring_start_pos

        # Start reading chunk_logits at chunk_offset. With 16 cached tokens
        # and scoring_start_pos=19, skip only rows 16..18 of the full prompt.
        chunk_offset = max(scoring_start_pos - start_pos, 0)
        if chunk_offset >= num_tokens:  # The whole chunk precedes scoring.
            return None

        # Both output buffers start at scoring_start_pos. In the example
        # above, prompt rows 3..6 score P4..P7 and fill buffer rows 0..3.
        window_start = start_pos + chunk_offset - scoring_start_pos
        # Count the last prompt row when checking whether prefill is done.
        # The window excludes it from num_logits because it predicts generation.
        window_len = num_tokens - chunk_offset
        scoring_prompt_len = len(prompt_token_ids) - scoring_start_pos

        window = prompt_logprobs_window(
            start_pos=window_start,
            num_tokens=window_len,
            prompt_len=scoring_prompt_len,
        )
        if request.num_logprobs is not None and request.accumulator is None:
            request.accumulator = PromptLogprobsAccumulator(
                prompt_len=scoring_prompt_len,
                num_logprobs=_resolve_num_logprobs(
                    request.num_logprobs, int(chunk_logits.shape[-1])
                ),
            )
        if window.num_logits > 0:
            # A request can ask for either output or both. Score the whole
            # vocabulary once so both paths can use the same rows.
            scores = compute_prompt_scores(
                chunk_logits[chunk_offset : chunk_offset + window.num_logits],
                logprobs_mode,
            )

            # For prompt_logprobs, row p predicts the token at p + 1.
            # Keep that token's score and rank along with the model's top K.
            if request.accumulator is not None:
                target = scoring_start_pos + window.first_target
                targets = prompt_token_ids[target : target + window.num_logits]
                chunk = gather_prompt_logprobs(
                    scores, targets, request.accumulator.num_logprobs
                )
                request.accumulator.fill(window, chunk)

            # For prompt_logprob_token_ids, look up each ID in the original
            # score row. The caller can ask for tokens outside the top K
            # or skip top K altogether.
            if request.requested_token_ids is not None:
                request.fill_token_id_scores(window, scores)
        if not window.completes:
            return None
        del self._active[req_id]
        top_k = request.accumulator.tensors if request.accumulator is not None else None
        return top_k, request.token_id_scores

    def discard(self, req_ids: set[str] | list[str]) -> None:
        """Drop prompt-logprobs state for finished or aborted requests."""
        for req_id in req_ids:
            self._active.pop(req_id, None)


def _resolve_num_logprobs(num_logprobs: int, vocab_size: int) -> int:
    return vocab_size if num_logprobs == -1 else num_logprobs


def compute_prompt_scores(
    logits_rows: mx.array, logprobs_mode: str = "raw_logprobs"
) -> torch.Tensor:
    """Return one float32 vocabulary row per scored prompt position.

    A request can ask for the actual next token and top K, specific token
    IDs, or both. We convert the MLX rows to PyTorch once so both paths
    can pick their columns from the same CPU tensor.

    In logits mode, return the logits directly. In logprobs mode, apply
    log-softmax once over the full vocabulary before selecting any columns.
    """
    mx.eval(logits_rows)
    logits = mlx_to_torch(logits_rows.astype(mx.float32), device="cpu")
    if logprobs_mode in _LOGITS_LOGPROBS_MODES:
        return logits
    return Sampler.compute_logprobs(logits)


def gather_prompt_logprobs(
    scores: torch.Tensor, target_token_ids: list[int], num_logprobs: int
) -> LogprobsTensors:
    """Gather the target and top-K candidates from each vocabulary row.

    vLLM's ``Sampler.gather_logprobs`` preserves the sampled-token layout:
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
    if scores.ndim != 2 or scores.shape[0] != len(target_token_ids):
        raise ValueError(
            "scores must be (num_targets, vocab); got shape "
            f"{tuple(scores.shape)} for {len(target_token_ids)} targets"
        )
    targets = torch.tensor(target_token_ids, dtype=torch.int64)
    return Sampler.gather_logprobs(scores, num_logprobs, targets)
