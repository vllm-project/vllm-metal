# SPDX-License-Identifier: Apache-2.0
"""MLX gathering for sampled-token logprobs."""

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from vllm.v1.outputs import LogprobsLists

# Amortize chunk reduction/gather for large vocabularies when sorting all
# logits would dominate the small number of requested alternatives.
_CHUNKED_TOPK_MIN_VOCAB_SIZE = 4096
_CHUNK_SIZE = 256
_CHUNKED_TOPK_MIN_SORT_REDUCTION = 4


@dataclass(frozen=True)
class NativeLogprobs:
    token_ids: mx.array
    scores: mx.array
    ranks: mx.array

    def tolists(self) -> LogprobsLists:
        mx.eval(self.token_ids, self.scores, self.ranks)
        return LogprobsLists(
            np.array(self.token_ids),
            np.array(self.scores),
            np.array(self.ranks),
        )


def _topk_token_ids(values: mx.array, k: int) -> mx.array:
    batch_size, vocab_size = values.shape
    full_vocab = vocab_size // _CHUNK_SIZE * _CHUNK_SIZE
    if (
        vocab_size < _CHUNKED_TOPK_MIN_VOCAB_SIZE
        or k * _CHUNK_SIZE > full_vocab // _CHUNKED_TOPK_MIN_SORT_REDUCTION
    ):
        return mx.argsort(-values, axis=-1)[:, :k].astype(mx.int32)

    chunks = values[:, :full_vocab].reshape(batch_size, -1, _CHUNK_SIZE)
    chunk_maxima = mx.max(chunks, axis=-1)
    chunk_ids = mx.argsort(-chunk_maxima, axis=-1)[:, :k].astype(mx.int32)
    candidate_ids = (
        chunk_ids[:, :, None] * _CHUNK_SIZE
        + mx.arange(_CHUNK_SIZE, dtype=mx.int32)[None, None, :]
    ).reshape(batch_size, -1)
    # Keep the partial final chunk in the candidate set.
    if full_vocab < vocab_size:
        tail = mx.broadcast_to(
            mx.arange(full_vocab, vocab_size, dtype=mx.int32)[None, :],
            (batch_size, vocab_size - full_vocab),
        )
        candidate_ids = mx.concatenate([candidate_ids, tail], axis=-1)
    candidates = mx.take_along_axis(values, candidate_ids, axis=-1)
    order = mx.argsort(-candidates, axis=-1)[:, :k]
    return mx.take_along_axis(candidate_ids, order, axis=-1)


def gather_native_logprobs(
    logits: mx.array,
    target_token_ids: mx.array,
    num_logprobs: int | Sequence[int],
    *,
    logits_mode: bool = False,
    requested_token_ids: dict[int, list[int]] | None = None,
) -> NativeLogprobs:
    """Gather target plus top-k or specifically requested token scores.

    Specific IDs override top-k on their row. Short rows are padded with
    token 0 and -inf scores. Tied top-k IDs need not match Torch's order.
    """
    batch_size, vocab_size = logits.shape
    counts = (
        [num_logprobs] * batch_size
        if isinstance(num_logprobs, int)
        else list(num_logprobs)
    )
    requested = requested_token_ids or {}
    top_k = max((n for row, n in enumerate(counts) if row not in requested), default=0)
    if min(counts, default=0) < 0 or top_k > vocab_size:
        raise ValueError("num_logprobs must be between zero and the vocabulary size")

    widths = [
        len(requested[row]) if row in requested else n for row, n in enumerate(counts)
    ]
    width = max(widths, default=0)
    values = logits.astype(mx.float32)
    if not logits_mode:
        # Stable log-softmax while preserving small score differences when
        # all logits share a large offset.
        shifted = values - mx.max(values, axis=-1, keepdims=True)
        values = shifted - mx.logsumexp(shifted, axis=-1, keepdims=True)

    top_ids = (
        _topk_token_ids(values, top_k)
        if top_k
        else mx.zeros((batch_size, 0), dtype=mx.int32)
    )
    alternatives = mx.pad(top_ids, [(0, 0), (0, width - top_k)])
    for row, ids in requested.items():
        alternatives[row] = mx.array(ids + [0] * (width - len(ids)), dtype=mx.int32)
    ids = mx.concatenate(
        [target_token_ids.astype(mx.int32)[:, None], alternatives], axis=-1
    )
    scores = mx.take_along_axis(values, ids, axis=-1)
    valid = mx.arange(width + 1)[None, :] <= mx.array(widths)[:, None]
    scores = mx.where(valid, scores, -mx.inf)
    ids = mx.where(valid, ids, 0)
    # vLLM ranks ties inclusively by counting every score >= the target score.
    ranks = mx.sum(values >= scores[:, :1], axis=-1).astype(mx.int32)
    return NativeLogprobs(ids, scores, ranks)
