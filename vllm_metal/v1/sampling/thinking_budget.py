# SPDX-License-Identifier: Apache-2.0
"""Per-request thinking-token budgets (``thinking_token_budget``).

Mirrors vLLM 0.35's Model Runner V2 ``ThinkingBudgetState``
(vllm/v1/worker/gpu/sample/thinking_budget.py), computed on the host from the
request's committed token ids instead of in a Triton kernel:

* The markers come from ``vllm_config.reasoning_config``: the start and the
  natural end of reasoning (the reasoning parser's strings, e.g. ``<think>``
  and ``</think>`` for ``qwen3``) and the sequence forced when the budget runs
  out (``reasoning_end_str``, the natural end by default).
* The whole sequence, prompt included, is searched for the last start and the
  last natural end marker. A request is thinking when a start marker comes
  after the last natural end; a chat template that closes the think block in
  the prompt (``enable_thinking: false``) therefore never forces anything.
* The reasoning tokens are those after the last start marker, counting the
  token about to be sampled's predecessors only: with ``effective_len`` tokens
  so far, ``effective_len - (last_start + len(start))``. Once that reaches
  the budget, the next forced-end token is forced: the first one, or the one
  after the longest prefix of the forced-end sequence the tail already holds.
  A budget of 0 forces the end right after the start marker.
* Upstream forces by writing ``1e9`` into the token's logit after logit bias,
  penalties and bad words and before temperature/top-k/top-p/min-p, so the
  forced token is always the one sampled; the native paths here replace the
  sampled id, and the torch sampler gets the same ``1e9`` write through
  :class:`ForcedTokenLogits` so its logprobs match too.

Per-request scan state (:class:`ThinkingScanCache`) lives on the request's
state and only ever scans newly committed tokens, so a step costs O(new tokens)
per budgeted row and nothing for rows without a budget.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig

# The decode pipeline's placeholder for a token still on the device.
_PENDING_TOKEN = -1
# Written into a forced token's logit, as upstream's kernel does.
FORCED_TOKEN_LOGIT = 1.0e9


class ThinkingBudgetState(Protocol):
    """Hook the vendored sampler drives (``apply_logits_processors``)."""

    def has_tracked_requests(self) -> bool: ...

    def update_state(
        self,
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None,
        repeat_indices: torch.Tensor | None = None,
    ) -> None: ...

    def apply_to_logits(
        self,
        logits: torch.Tensor,
        predict_bonus_token: bool,
        spec_token_ids: list[list[int]] | None,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class ThinkingMarkers:
    """Token-id sequences that delimit reasoning, from ``ReasoningConfig``."""

    start: tuple[int, ...]
    natural_end: tuple[int, ...]
    forced_end: tuple[int, ...]

    @classmethod
    def from_reasoning_config(
        cls, reasoning_config: ReasoningConfig | None
    ) -> ThinkingMarkers | None:
        """Markers of an initialized reasoning config, else ``None``.

        Upstream disables budgets unless all three sequences are non-empty.
        """
        if reasoning_config is None or not reasoning_config.enabled:
            return None
        start = reasoning_config.reasoning_start_token_ids or []
        end = reasoning_config.reasoning_end_token_ids or []
        natural_end = reasoning_config.natural_reasoning_end_token_ids or []
        if not (start and end and natural_end):
            return None
        return cls(tuple(start), tuple(natural_end), tuple(end))


@dataclass
class ThinkingScanCache:
    """Last marker positions over a request's committed tokens.

    ``scan_pos`` is where the next incremental scan starts; positions before
    it were scanned already. Only the relative order of the two positions
    matters, as in upstream's cache.
    """

    scan_pos: int = 0
    last_start: int = -1
    last_end: int = -1
    scanned: bool = False


def _matches_at(tokens: Sequence[int], pos: int, marker: Sequence[int]) -> bool:
    for j, token_id in enumerate(marker):
        if tokens[pos + j] != token_id:
            return False
    return True


def _last_match(array: np.ndarray, marker: Sequence[int]) -> int:
    """Start of the last occurrence of ``marker`` in ``array``, or -1."""
    n = array.shape[0] - len(marker) + 1
    if n <= 0:
        return -1
    hits = array[:n] == marker[0]
    for j in range(1, len(marker)):
        hits &= array[j : n + j] == marker[j]
    found = np.flatnonzero(hits)
    return int(found[-1]) if found.size else -1


def _committed_len(token_ids: Sequence[int]) -> int:
    """Length of the resolved prefix (the pipeline may hold one placeholder)."""
    n = len(token_ids)
    while n and token_ids[n - 1] == _PENDING_TOKEN:
        n -= 1
    return n


def _update_cache(
    markers: ThinkingMarkers,
    token_ids: Sequence[int],
    total_len: int,
    cache: ThinkingScanCache,
) -> None:
    """Advance ``cache`` over ``token_ids[:total_len]``."""
    if cache.scan_pos > total_len:
        # History got shorter than what was scanned: start over.
        cache.scan_pos, cache.last_start, cache.last_end = 0, -1, -1
        cache.scanned = False
    start, end = markers.start, markers.natural_end
    if not cache.scanned:
        # Cold scan of the whole history (prompt included), vectorized: it
        # runs once per request.
        array = np.asarray(token_ids[:total_len], dtype=np.int64)
        cache.last_start = _last_match(array, start)
        cache.last_end = _last_match(array, end)
        cache.scanned = True
    else:
        for i in range(cache.scan_pos, total_len):
            if i + len(start) <= total_len and _matches_at(token_ids, i, start):
                cache.last_start = i
            if i + len(end) <= total_len and _matches_at(token_ids, i, end):
                cache.last_end = i
    # Re-scan the last few positions next time: a marker may straddle them.
    cache.scan_pos = max(0, total_len - (max(len(start), len(end)) - 1))


def forced_thinking_token(
    markers: ThinkingMarkers,
    budget: int | None,
    token_ids: Sequence[int],
    cache: ThinkingScanCache,
    extra_token_ids: Sequence[int] = (),
) -> int | None:
    """Token the next sample must be, or ``None`` when sampling is free.

    ``token_ids`` is the request's committed history (prompt and outputs);
    ``extra_token_ids`` are tokens assumed to follow it (speculative drafts),
    which are searched but not cached. Same decision as upstream's
    ``_thinking_budget_kernel``.
    """
    if budget is None:
        return None
    total_len = _committed_len(token_ids)
    if total_len != len(token_ids):
        raise ValueError(
            "forced_thinking_token needs resolved token ids; the decode "
            "pipeline still holds a placeholder for this request."
        )
    _update_cache(markers, token_ids, total_len, cache)
    last_start, last_end = cache.last_start, cache.last_end
    effective_len = total_len + len(extra_token_ids)
    if extra_token_ids:
        # Markers ending inside the drafts: only the last few committed
        # tokens can take part in one.
        offset = max(0, total_len - max(len(markers.start), len(markers.natural_end)))
        tokens = [*token_ids[offset:], *extra_token_ids]
        for marker, is_start in ((markers.start, True), (markers.natural_end, False)):
            lo = max(0, total_len - len(marker) + 1)
            for i in range(lo, effective_len - len(marker) + 1):
                if _matches_at(tokens, i - offset, marker):
                    if is_start:
                        last_start = i
                    else:
                        last_end = i
    if last_start < 0 or last_start <= last_end:
        return None
    if effective_len - (last_start + len(markers.start)) < budget:
        return None
    return _next_forced_end_token(markers.forced_end, token_ids, extra_token_ids)


def _next_forced_end_token(
    forced_end: Sequence[int],
    token_ids: Sequence[int],
    extra_token_ids: Sequence[int],
) -> int:
    """The forced-end token after the longest prefix already at the tail."""
    tail = [*token_ids[-len(forced_end) :], *extra_token_ids][-len(forced_end) :]
    prefix_len = 0
    for length in range(1, min(len(forced_end) - 1, len(tail)) + 1):
        if list(tail[len(tail) - length :]) == list(forced_end[:length]):
            prefix_len = length
    return forced_end[prefix_len]


def budget_may_force_next(
    markers: ThinkingMarkers,
    budget: int | None,
    token_ids: Sequence[int],
    cache: ThinkingScanCache,
) -> bool:
    """Whether a sample built now, one token ahead of the host, may be forced.

    The decode pipeline builds a step's sample before the previous step's
    token is known: ``token_ids`` may end with that token's placeholder, or
    the previous token may already be resolved. The answer is conservative
    for both: ``True`` unless no possible value of one unseen token can make
    the next sample a forced one, so a pipelined row never needs forcing.
    """
    if budget is None:
        return False
    total_len = _committed_len(token_ids)
    _update_cache(markers, token_ids, total_len, cache)
    if cache.last_start < 0 or cache.last_start <= cache.last_end:
        # Not thinking: the unseen token may open a think block, after which
        # the count is 0, so only a budget of 0 forces.
        return budget <= 0
    # Thinking: the unseen token may be one more reasoning token.
    return total_len + 1 - (cache.last_start + len(markers.start)) >= budget


class ForcedTokenLogits:
    """:class:`ThinkingBudgetState` for one torch sampler call.

    Rows are this call's batch rows; the forced ids were decided on the host
    before sampling.
    """

    def __init__(self, forced_token_ids: Sequence[int | None]) -> None:
        self._rows = [i for i, t in enumerate(forced_token_ids) if t is not None]
        self._token_ids = [t for t in forced_token_ids if t is not None]

    def has_tracked_requests(self) -> bool:
        return bool(self._rows)

    def update_state(
        self,
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None,
        repeat_indices: torch.Tensor | None = None,
    ) -> None:
        """No-op: the forced ids are fixed for this call."""

    def apply_to_logits(
        self,
        logits: torch.Tensor,
        predict_bonus_token: bool,
        spec_token_ids: list[list[int]] | None,
    ) -> torch.Tensor:
        logits[self._rows, self._token_ids] = FORCED_TOKEN_LOGIT
        return logits
