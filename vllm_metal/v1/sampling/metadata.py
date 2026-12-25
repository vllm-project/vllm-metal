# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored from vllm b46907cce0f7 (== v0.33.0), Apache-2.0:
# vllm/v1/sample/metadata.py,
# which vllm-project/vllm#63373 removes. Local modifications:
#   * LogitsProcessors type comes from vllm_metal.v1.logits_processors.
#   * Unused spec_token_ids and thinking_budget_state_holder fields omitted.
#   * Replay carries only the token to emit on this step for each traced row.

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vllm_metal.v1.logits_processors import LogitsProcessors


@dataclass
class SamplingMetadata:
    temperature: torch.Tensor | None
    all_greedy: bool
    all_random: bool

    top_p: torch.Tensor | None
    top_k: torch.Tensor | None

    generators: dict[int, torch.Generator]

    # None means no logprobs, 0 means sampled token logprobs only
    max_num_logprobs: int | None

    no_penalties: bool
    prompt_token_ids: torch.Tensor | None
    frequency_penalties: torch.Tensor
    presence_penalties: torch.Tensor
    repetition_penalties: torch.Tensor

    output_token_ids: list[list[int]]

    # `allowed_token_ids_mask` is a 2D bool tensor of shape (max batch size,
    # vocab size).
    allowed_token_ids_mask: torch.Tensor | None

    # req_index -> bad_words_token_ids
    bad_words_token_ids: dict[int, list[list[int]]]

    # Loaded logits processors
    logitsprocs: LogitsProcessors

    # Specific token IDs to compute logprobs for (more efficient than full vocab)
    # When set, logprobs are computed only for these token IDs using gather
    # req_index -> list of token IDs to get logprobs for
    logprob_token_ids: dict[int, list[int]] | None = None

    # Each key is a row in the current batch. Its value is the next token ID
    # to force from that request's trace_decode_token_ids.
    # For example, {1: 9} changes [42, 68, 33] to [42, 9, 33].
    # If logprobs are requested, we look up token 9's score for row 1.
    trace_token_ids: dict[int, int] = field(default_factory=dict)
