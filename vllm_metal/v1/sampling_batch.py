# SPDX-License-Identifier: Apache-2.0
"""Sampling batch ownership and token sampling for the Metal runners.

Pure functions: logits in, token IDs out.  No model runner state accessed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import mlx.core as mx
import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsLists, LogprobsTensors, SamplerOutput

from vllm_metal.metal import get_ops
from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.logits_processors import (
    BatchMinPLogitsProcessor,
    BatchUpdate,
    LogitsProcessor,
    LogitsProcessors,
)
from vllm_metal.v1.sampling import Sampler, SamplingMetadata
from vllm_metal.v1.sampling.builtin_logits_processors import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm_metal.v1.sampling.torch_utils import make_tensor_with_pad

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import RequestState

GREEDY_TEMPERATURE_EPS = 1e-5
_EMPTY_LOGITSPROCS = LogitsProcessors()


def params_allow_plain_argmax(params: SamplingParams, output_length: int) -> bool:
    """Whether argmax alone suffices after any grammar mask is applied."""
    return (
        params.temperature < GREEDY_TEMPERATURE_EPS
        and output_length >= params.min_tokens
        and params.top_k <= 0
        and params.top_p == 1.0
        and params.frequency_penalty == 0.0
        and params.presence_penalty == 0.0
        and params.repetition_penalty == 1.0
        and params.num_logprobs is None
        and not params.allowed_token_ids
        and not params.bad_words_token_ids
        and not params.logit_bias
    )


@dataclass(frozen=True, slots=True)
class SamplingContext:
    """Dependencies shared by the sampling calls in one runner step."""

    sampler: Sampler
    vocab_size: int
    next_engine_rng_key: Callable[[], mx.array] | None = None
    allow_native_random: bool = True

    def can_use_native_random(
        self,
        params: Sequence[SamplingParams],
        output_lengths: Sequence[int],
        *,
        generator_rows: Iterable[int],
    ) -> bool:
        """Check native random eligibility without consuming an RNG key."""
        # Seed-derived keys replace request generators. Only Torch can honor
        # an explicit generator on a row without a seed.
        return (
            self.allow_native_random
            and self.next_engine_rng_key is not None
            and all(
                0 <= i < len(params) and params[i].seed is not None
                for i in generator_rows
            )
            and SamplingBatch.params_allow_native_random(params, output_lengths)
        )

    def sampling_keys(
        self,
        params: Sequence[SamplingParams],
        output_lengths: Sequence[int],
    ) -> Iterator[tuple[mx.array, int]]:
        """Yield the key and Gumbel position together for each row."""
        engine_key = None
        for i, (sp, length) in enumerate(zip(params, output_lengths, strict=True)):
            if sp.temperature < GREEDY_TEMPERATURE_EPS:
                # The batched Gumbel kernel ignores the key for greedy rows.
                yield mx.random.key(0), 0
                continue
            if sp.seed is not None:
                # The key already encodes the output position, independent of row.
                yield native_sampling_key(sp.seed, length), 0
                continue
            if engine_key is None:
                if self.next_engine_rng_key is None:
                    raise ValueError("Unseeded sampling requires an engine key.")
                engine_key = self.next_engine_rng_key()
            # Rows sharing one engine key need distinct Gumbel positions.
            yield engine_key, i

    def make_decode_batch(
        self, decode_reqs: Sequence[tuple[str, RequestState]]
    ) -> SamplingBatch:
        """Align sampling histories and generators with the selected decode rows."""
        return SamplingBatch(
            [state.sampling_params for _, state in decode_reqs],
            token_histories=[
                (state.token_ids, state.prompt_len) for _, state in decode_reqs
            ],
            vocab_size=self.vocab_size,
            generators={
                i: state.generator
                for i, (_, state) in enumerate(decode_reqs)
                if state.generator is not None
            },
        )


@dataclass(frozen=True, slots=True)
class SamplingDistribution:
    """Filtered native logits and remaining temperatures."""

    _values: mx.array
    _temperatures: tuple[float, ...]

    def sample(self, keys: Iterable[tuple[mx.array, int]]) -> mx.array:
        """Draw once per row using its key and Gumbel position."""
        row_keys, row_positions = zip(*keys, strict=True)
        if len(row_keys) != self._values.shape[0]:
            raise ValueError("Expected one sampling key per distribution row.")
        seeds = mx.stack(row_keys).view(mx.int64).reshape(-1)
        positions = mx.array(row_positions, dtype=mx.int64)
        temperatures = mx.array(self._temperatures, dtype=mx.float32)
        return get_ops().gumbel_sample(self._values, seeds, positions, temperatures)


@dataclass(frozen=True)
class _SamplingResult:
    """Keep native draws lazy until a caller needs Python token IDs."""

    tokens: mx.array | list[int]
    logprobs: LogprobsLists | None = None

    @property
    def token_array(self) -> mx.array:
        """Keep MLX tokens lazy so draft steps can run asynchronously."""
        if isinstance(self.tokens, list):
            return mx.array(self.tokens, dtype=mx.int32)
        return self.tokens

    @cached_property
    def token_ids(self) -> list[int]:
        if isinstance(self.tokens, list):
            return self.tokens
        return cast(list[int], self.tokens.tolist())


class SamplingBatch:
    """Sampling-side state for one step of one batch.

    Each history is a (token_ids, prompt_len) pair. Tokens may be appended
    after construction, but the existing prefix must remain stable until
    sampling finishes.
    """

    # The torch sampler always runs on CPU. ``Tensor.exponential_()`` on MPS
    # can return exact zeros, and the Gumbel-style ``probs.div(q).argmax()``
    # in vLLM's sampler maps a zero draw to an inf/NaN row whose argmax picks
    # an arbitrary vocab id (issue #622).
    SAMPLER_DEVICE: ClassVar[torch.device] = torch.device("cpu")

    def __init__(
        self,
        sampling_params_list: Sequence[SamplingParams],
        *,
        token_histories: Sequence[tuple[list[int], int]],
        vocab_size: int,
        generators: dict[int, torch.Generator] | None = None,
    ) -> None:
        batch_size = len(sampling_params_list)
        if len(token_histories) != batch_size:
            raise ValueError(
                f"Expected {batch_size} token histories, got {len(token_histories)}."
            )

        # Capture both boundaries before the runner appends the next token.
        self._histories: list[tuple[list[int], int, int]] = []
        for token_ids, prompt_len in token_histories:
            end = len(token_ids)
            if not 0 <= prompt_len <= end:
                raise ValueError(f"Invalid prompt_len={prompt_len} for {end} tokens.")
            self._histories.append((token_ids, prompt_len, end))

        self.sampling_params_list = list(sampling_params_list)
        self.vocab_size = vocab_size
        self.generators = {} if generators is None else generators

    @staticmethod
    def merge_logprobs_rows(
        rows: Sequence[LogprobsLists | None],
    ) -> LogprobsLists | None:
        """Merge per-request sample logprobs from sampling calls."""
        present_rows = [row for row in rows if row is not None]
        if not present_rows:
            return None

        max_width = max(row.logprob_token_ids.shape[1] for row in present_rows)
        token_rows: list[np.ndarray] = []
        logprob_rows: list[np.ndarray] = []
        rank_rows: list[np.ndarray] = []

        for row in rows:
            if row is None:
                token_rows.append(np.zeros((1, max_width), dtype=np.int32))
                logprob_rows.append(
                    np.full((1, max_width), float("-inf"), dtype=np.float32)
                )
                rank_rows.append(np.zeros((1,), dtype=np.int32))
                continue

            token_ids = row.logprob_token_ids
            logprobs = row.logprobs
            if token_ids.shape[1] < max_width:
                pad_width = max_width - token_ids.shape[1]
                token_ids = np.pad(
                    token_ids,
                    ((0, 0), (0, pad_width)),
                    mode="constant",
                    constant_values=0,
                )
                logprobs = np.pad(
                    logprobs,
                    ((0, 0), (0, pad_width)),
                    mode="constant",
                    constant_values=float("-inf"),
                )

            token_rows.append(token_ids.astype(np.int32, copy=False))
            logprob_rows.append(logprobs.astype(np.float32, copy=False))
            rank_rows.append(row.sampled_token_ranks.astype(np.int32, copy=False))

        return LogprobsLists(
            logprob_token_ids=np.concatenate(token_rows, axis=0),
            logprobs=np.concatenate(logprob_rows, axis=0),
            sampled_token_ranks=np.concatenate(rank_rows, axis=0),
            cu_num_generated_tokens=None,
        )

    @property
    def output_lengths(self) -> list[int]:
        return [end - prompt_len for _, prompt_len, end in self._histories]

    @cached_property
    def prompt_token_id_lists(self) -> list[list[int]]:
        return [token_ids[:prompt_len] for token_ids, prompt_len, _ in self._histories]

    @cached_property
    def output_token_id_lists(self) -> list[list[int]]:
        return [
            token_ids[prompt_len:end] for token_ids, prompt_len, end in self._histories
        ]

    @staticmethod
    def params_allow_native_greedy(
        sampling_params_list: Sequence[SamplingParams],
        output_lengths: Sequence[int] | None = None,
    ) -> bool:
        """Whether every row can use native greedy sampling.

        Missing output lengths count as zero generated tokens per row.
        """
        if output_lengths is None:
            output_lengths = [0] * len(sampling_params_list)
        return all(
            params_allow_plain_argmax(params, length)
            for params, length in zip(sampling_params_list, output_lengths, strict=True)
        )

    @staticmethod
    def params_allow_native_random(
        sampling_params_list: Sequence[SamplingParams],
        output_lengths: Sequence[int] | None = None,
    ) -> bool:
        """Whether the native MLX sampler supports *sampling_params_list*.

        Requests must use plain temperature/top-k/top-p/min-p sampling; the
        mask is built per row, so rows may mix greedy (temperature 0) with
        random sampling and differ in top-k/top-p/min-p. Requests with sample
        logprobs, structured outputs, or ``logit_bias`` stay on the torch path.
        ``output_lengths`` is as in :meth:`params_allow_native_greedy`.
        Sync and deferred seeded keys use the row's output length before
        sampling (see :func:`native_sampling_key`).
        """
        if not sampling_params_list:
            return False
        return not SamplingBatch._min_tokens_pending(
            sampling_params_list, output_lengths
        ) and all(
            sp.frequency_penalty == 0.0
            and sp.presence_penalty == 0.0
            and sp.repetition_penalty == 1.0
            and sp.num_logprobs is None
            and sp.structured_outputs is None
            and not sp.allowed_token_ids
            and not sp.bad_words_token_ids
            and not sp.logit_bias
            for sp in sampling_params_list
        )

    @staticmethod
    def _min_tokens_pending(
        sampling_params_list: Sequence[SamplingParams],
        output_lengths: Sequence[int] | None,
    ) -> bool:
        """Whether any row still needs vLLM's min-tokens processor.

        The processor masks stop tokens only while a row has generated fewer
        than ``min_tokens``, so rows past the minimum can sample natively
        again. ``None`` counts every row as having generated nothing.
        """
        if output_lengths is None:
            output_lengths = [0] * len(sampling_params_list)
        return any(
            output_length < sampling_params.min_tokens
            for sampling_params, output_length in zip(
                sampling_params_list, output_lengths, strict=True
            )
        )

    @classmethod
    def native_sample_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        *,
        sampling_ctx: SamplingContext,
        output_lengths: Sequence[int],
        generator_rows: Iterable[int],
    ) -> mx.array | None:
        """Build lazy native tokens, or return None if the batch needs Torch.

        ``output_lengths`` holds the tokens already generated per row. Each
        seeded row draws from :func:`native_sampling_key` instead of the shared
        step key.

        The caller owns evaluation. The context advances the engine counter
        only when an unseeded random row needs a draw.
        Custom Torch generators require fallback only for random draws.
        """
        if cls.params_allow_native_greedy(sampling_params_list, output_lengths):
            return mlx_greedy_tokens(logits_2d)

        if not sampling_ctx.can_use_native_random(
            sampling_params_list, output_lengths, generator_rows=generator_rows
        ):
            return None

        keys = sampling_ctx.sampling_keys(sampling_params_list, output_lengths)
        return cls._native_distribution(logits_2d, sampling_params_list).sample(keys)

    @staticmethod
    def _apply_min_p_mask(
        scaled_logits: mx.array,
        min_p: Sequence[float],
    ) -> mx.array:
        """Mask logits below ``max(row) + log(min_p)`` in log space.

        Matches vLLM's ``min_p`` kernel without sorting or computing softmax.
        Rows with ``min_p <= 0`` stay untouched.
        """
        max_logits = mx.max(scaled_logits, axis=-1, keepdims=True)
        min_p_values = mx.array(min_p, dtype=mx.float32)[:, None]
        threshold = max_logits + mx.log(min_p_values)
        return mx.where(
            (min_p_values > 0) & (scaled_logits < threshold), -mx.inf, scaled_logits
        )

    @staticmethod
    def _filter_candidate_logits(
        logits: mx.array,
        top_k: Sequence[int],
        top_p: Sequence[float],
        min_p: Sequence[float],
        temperatures: Sequence[float] | None = None,
    ) -> mx.array:
        """Per-row temperature/top-k/min-p/top-p masking in vocabulary order.

        Dispatches the shared Metal ``sampling_filter`` kernel without sorting
        the vocabulary or materializing an intermediate float32 copy. Returns
        lazy float32 logits in original vocabulary order with masked entries
        set to ``-inf``.
        """
        temps = temperatures if temperatures is not None else [1.0] * len(top_k)
        return get_ops().sampling_filter(
            logits,
            mx.array(temps, dtype=mx.float32),
            mx.array(top_k, dtype=mx.int32),
            mx.array(top_p, dtype=mx.float32),
            mx.array(min_p, dtype=mx.float32),
        )

    @classmethod
    def _native_distribution(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
    ) -> SamplingDistribution:
        """Prepare the filtered logits for a lazy native draw."""
        vocab_size = logits_2d.shape[1]
        # The Gumbel kernel needs exactly zero to skip noise for greedy rows.
        temperatures = tuple(
            0.0 if sp.temperature < GREEDY_TEMPERATURE_EPS else sp.temperature
            for sp in sampling_params_list
        )
        top_k: list[int] = []
        top_p: list[float] = []
        min_p: list[float] = []
        for sp, temp in zip(sampling_params_list, temperatures, strict=True):
            if temp == 0.0:
                top_k.append(0)
                top_p.append(1.0)
                min_p.append(0.0)
            else:
                # A top_k at or above the vocabulary disables top-k; the
                # kernel takes int32, which a larger request value overflows.
                top_k.append(sp.top_k if 0 < sp.top_k < vocab_size else 0)
                top_p.append(sp.top_p)
                min_p.append(sp.min_p)
        needs_min_p = any(m > 0.0 for m in min_p)
        needs_filter = any(0 < k or p != 1.0 for k, p in zip(top_k, top_p, strict=True))
        if needs_filter:
            values = cls._filter_candidate_logits(
                logits_2d, top_k, top_p, min_p, temperatures=temperatures
            )
        elif needs_min_p:
            # Filters consume scaled logits. Preserve zero for the final greedy draw.
            scales = mx.array(
                [t if t != 0 else 1.0 for t in temperatures], dtype=mx.float32
            )
            scaled = logits_2d.astype(mx.float32) / scales[:, None]
            values = cls._apply_min_p_mask(scaled, min_p)
        else:
            return SamplingDistribution(logits_2d.astype(mx.float32), temperatures)
        return SamplingDistribution(
            values, tuple(1.0 if t else 0.0 for t in temperatures)
        )

    @cached_property
    def all_greedy(self) -> bool:
        return all(
            sp.temperature < GREEDY_TEMPERATURE_EPS for sp in self.sampling_params_list
        )

    @cached_property
    def all_random(self) -> bool:
        return not self.all_greedy and all(
            sp.temperature >= GREEDY_TEMPERATURE_EPS for sp in self.sampling_params_list
        )

    @cached_property
    def no_top_p(self) -> bool:
        return all(sp.top_p == 1.0 for sp in self.sampling_params_list)

    @cached_property
    def no_top_k(self) -> bool:
        return all(sp.top_k <= 0 for sp in self.sampling_params_list)

    @cached_property
    def no_penalties(self) -> bool:
        return all(
            sp.frequency_penalty == 0.0
            and sp.presence_penalty == 0.0
            and sp.repetition_penalty == 1.0
            for sp in self.sampling_params_list
        )

    def _make_temperature(self) -> torch.Tensor | None:
        if self.all_greedy:
            return None

        return torch.tensor(
            [
                sampling_params.temperature
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_top_p(self) -> torch.Tensor | None:
        if self.no_top_p:
            return None

        return torch.tensor(
            [sampling_params.top_p for sampling_params in self.sampling_params_list],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_top_k(self) -> torch.Tensor | None:
        if self.no_top_k:
            return None

        # Match vLLM's per-row convention: top_k <= 0 (or >= vocab_size)
        # disables top-k, and the sentinel is vocab_size, not 0. The PyTorch
        # top-k path computes a gather index of vocab_size - top_k, so a 0
        # sentinel indexes out of bounds (issue #646). GPUInputBatch and the
        # v1 sampler states normalize the same way.
        return torch.tensor(
            [
                sampling_params.top_k
                if 0 < sampling_params.top_k < self.vocab_size
                else self.vocab_size
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.int32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_prompt_token_ids(self) -> torch.Tensor | None:
        if self.no_penalties:
            return None

        return make_tensor_with_pad(
            self.prompt_token_id_lists,
            pad=self.vocab_size,
            device=self.SAMPLER_DEVICE,
            dtype=torch.int64,
            pin_memory=False,
        )

    def _make_penalty_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build per-request penalty tensors.

        When the batch has no penalties, the vLLM ``Sampler`` and
        ``RejectionSampler`` short-circuit on ``no_penalties=True`` before
        touching these tensors, so we can return zero-length placeholders and
        avoid allocating ``batch_size`` tensors three times every step.
        """
        if self.no_penalties:
            empty = torch.empty(0, dtype=torch.float32, device=self.SAMPLER_DEVICE)
            return empty, empty, empty

        frequency_penalties = torch.tensor(
            [
                sampling_params.frequency_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        presence_penalties = torch.tensor(
            [
                sampling_params.presence_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        repetition_penalties = torch.tensor(
            [
                sampling_params.repetition_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        return frequency_penalties, presence_penalties, repetition_penalties

    def _make_allowed_token_ids_mask(self) -> torch.Tensor | None:
        """Build allowed_token_ids_mask from SamplingParams.

        Mask convention: True -> disallowed.
        Unconstrained request keeps all-False rows so they can sample any token.
        """
        if not any(sp.allowed_token_ids for sp in self.sampling_params_list):
            return None
        mask = torch.zeros(
            len(self.sampling_params_list),
            self.vocab_size,
            dtype=torch.bool,
            device=self.SAMPLER_DEVICE,
        )
        for i, sp in enumerate(self.sampling_params_list):
            if sp.allowed_token_ids:
                mask[i] = True
                mask[i, sp.allowed_token_ids] = False
        return mask

    def _make_bad_words_token_ids(self) -> dict[int, list[list[int]]]:
        """Build bad_words_token_ids from SamplingParams."""
        result: dict[int, list[list[int]]] = {}
        for i, sp in enumerate(self.sampling_params_list):
            if sp.bad_words_token_ids:
                result[i] = sp.bad_words_token_ids
        return result

    def _split_logprob_requests(
        self,
    ) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
        """Split rows into specific-token requests and top-k requests.

        A row that sets ``logprob_token_ids`` counts only as specific-token,
        matching vLLM, which prefers the specific IDs over ``logprobs``.
        """
        token_ids_by_row: dict[int, list[int]] = {}
        topk_requests = []
        for i, params in enumerate(self.sampling_params_list):
            if params.logprob_token_ids:
                token_ids_by_row[i] = params.logprob_token_ids
            elif (k := params.logprobs) is not None:
                topk_requests.append((i, self.vocab_size if k == -1 else k))
        return token_ids_by_row, topk_requests

    @property
    def mixes_topk_and_specific_logprobs(self) -> bool:
        """Whether rows asking for top-k logprobs share the batch with rows
        asking for specific token IDs.

        Such a batch needs :meth:`gather_mixed_logprobs` after sampling.
        """
        token_ids_by_row, topk_requests = self._split_logprob_requests()
        return bool(token_ids_by_row) and any(
            num_logprobs > 0 for _, num_logprobs in topk_requests
        )

    def _make_logprob_args(self) -> tuple[int | None, dict[int, list[int]] | None]:
        """Build mutually exclusive logprob arguments for vLLM's sampler.

        vLLM's compatibility sampler treats any ``logprob_token_ids`` mapping
        as a batch-wide override of ``max_num_logprobs``. A batch that
        :attr:`mixes_topk_and_specific_logprobs` asks for the full-vocab
        logprobs (``-1``) instead; :meth:`gather_mixed_logprobs` then picks
        each row's token IDs from them, so top-k rows rank the values
        ``--logprobs-mode`` selects.
        """
        if self.mixes_topk_and_specific_logprobs:
            return -1, None
        token_ids_by_row, topk_requests = self._split_logprob_requests()
        if not token_ids_by_row:
            return max((k for _, k in topk_requests), default=None), None
        for i, _ in topk_requests:
            token_ids_by_row[i] = []
        return None, token_ids_by_row

    def gather_mixed_logprobs(
        self,
        sampler: Sampler,
        output: SamplerOutput,
    ) -> LogprobsTensors:
        """Gather per-row logprobs for a batch that mixes both request types.

        ``output`` comes from sampling with ``max_num_logprobs=-1``, so its
        logprobs are the full-vocab tensor: raw or processed, per the
        sampler's logprobs mode.
        """
        if output.logprobs_tensors is None:
            raise RuntimeError(
                "Sampler returned no logprobs for a mixed logprobs batch."
            )
        logprobs = output.logprobs_tensors.logprobs
        sampled = output.sampled_token_ids[:, 0]
        specific_ids, topk_requests = self._split_logprob_requests()
        max_topk = max(num_logprobs for _, num_logprobs in topk_requests)
        topk_token_ids = torch.topk(logprobs, max_topk, dim=-1).indices
        token_ids_by_row: dict[int, list[int] | torch.Tensor] = dict(specific_ids)
        for i, num_logprobs in topk_requests:
            token_ids_by_row[i] = topk_token_ids[i, :num_logprobs]
        tensors = sampler.gather_specific_token_logprobs(
            logprobs, token_ids_by_row, sampled.long()
        )
        if tensors is None:
            raise RuntimeError(
                "Sampler gathered no logprobs for a mixed logprobs batch."
            )
        return tensors

    def _make_logitsprocs(self) -> LogitsProcessors:
        processors: list[LogitsProcessor] = []
        min_p_vals = [sp.min_p for sp in self.sampling_params_list]
        if any(min_p > 0.0 for min_p in min_p_vals):
            processors.append(
                BatchMinPLogitsProcessor(
                    torch.tensor(
                        min_p_vals,
                        dtype=torch.float32,
                        device=self.SAMPLER_DEVICE,
                    )
                )
            )
        builtin_processor_classes = [
            processor_cls
            for processor_cls, needed in (
                (
                    LogitBiasLogitsProcessor,
                    any(sp.logit_bias for sp in self.sampling_params_list),
                ),
                (
                    MinTokensLogitsProcessor,
                    self._min_tokens_pending(
                        self.sampling_params_list, self.output_lengths
                    ),
                ),
            )
            if needed
        ]
        if builtin_processor_classes:
            # Rebuild processor state for this step. Neither logit bias nor
            # min_tokens reads prompt IDs, so leave the prompt unmaterialized.
            batch_update = BatchUpdate(
                batch_size=len(self.sampling_params_list),
                removed=(),
                added=[
                    (i, params, None, self.output_token_id_lists[i])
                    for i, params in enumerate(self.sampling_params_list)
                ],
                moved=(),
            )
            for processor_cls in builtin_processor_classes:
                processor = processor_cls(None, self.SAMPLER_DEVICE, False)
                processor.update_state(batch_update)
                processors.append(processor)
        if not processors:
            return _EMPTY_LOGITSPROCS
        return LogitsProcessors(processors)

    def make_sampling_metadata(self) -> SamplingMetadata:
        """Create vLLM ``SamplingMetadata`` for this batch."""
        (
            frequency_penalties,
            presence_penalties,
            repetition_penalties,
        ) = self._make_penalty_tensors()
        max_num_logprobs, logprob_token_ids = self._make_logprob_args()

        return SamplingMetadata(
            temperature=self._make_temperature(),
            all_greedy=self.all_greedy,
            all_random=self.all_random,
            top_p=self._make_top_p(),
            top_k=self._make_top_k(),
            generators=self.generators,
            max_num_logprobs=max_num_logprobs,
            prompt_token_ids=self._make_prompt_token_ids(),
            output_token_ids=self.output_token_id_lists,
            frequency_penalties=frequency_penalties,
            presence_penalties=presence_penalties,
            repetition_penalties=repetition_penalties,
            no_penalties=self.no_penalties,
            allowed_token_ids_mask=self._make_allowed_token_ids_mask(),
            bad_words_token_ids=self._make_bad_words_token_ids(),
            logitsprocs=self._make_logitsprocs(),
            logprob_token_ids=logprob_token_ids,
        )


# ---------------------------------------------------------------------------
# Pure sampling functions
# ---------------------------------------------------------------------------


def create_request_generator(
    sampling_params: SamplingParams,
) -> torch.Generator | None:
    """Create a per-request generator for seeded sampling.

    vLLM uses a per-request generator only when an explicit seed is provided.
    For unseeded sampling, vLLM relies on the global RNG state.
    """
    if sampling_params.seed is None:
        return None
    if sampling_params.temperature < GREEDY_TEMPERATURE_EPS:
        return None
    generator = torch.Generator(device=SamplingBatch.SAMPLER_DEVICE)
    generator.manual_seed(sampling_params.seed)
    return generator


def native_sampling_key(
    seed: int, step: int, *, domain: Literal["seed", "engine"] = "seed"
) -> mx.array:
    """Stateless MLX key from a seed and zero-based sampling position.

    Seeded rows use the request seed and output length; unseeded rows share
    the engine seed and runner's native sampling counter in the "engine"
    domain. The default "seed" domain preserves seeded request keys.
    """
    digest = hashlib.blake2b(
        f"vllm-metal-{domain}:{int(seed)}:{int(step)}".encode(),
        digest_size=8,
    ).digest()
    return mx.random.key(int.from_bytes(digest, "little"))


def mlx_greedy_tokens(logits_2d: mx.array) -> mx.array:
    """Lazy native-greedy token ids for pre-sliced 2D logits.

    Pure graph construction — callers own evaluation, which lets the decode
    pipeline submit the argmax asynchronously and defer the sync one step.
    """
    return mx.argmax(logits_2d, axis=-1)


def sample_from_logits(
    logits_2d: mx.array,
    batch: SamplingBatch,
    sampling_ctx: SamplingContext,
) -> _SamplingResult:
    """Sample from ``(batch_size, vocab)`` logits or a single request's vector.

    Prefer native MLX sampling and fall back to the vLLM Torch sampler for
    unsupported batches, including requests for sample logprobs.

    The bridged tensor aliases ``logits_2d``, so a penalized call rewrites the
    caller's array; callers pass logits they do not read again.
    """
    if batch.vocab_size != sampling_ctx.vocab_size:
        raise ValueError(
            f"Sampling batch vocab_size {batch.vocab_size} does not match "
            f"context vocab_size {sampling_ctx.vocab_size}."
        )
    if logits_2d.ndim == 1:
        logits_2d = logits_2d[None, :]
    batch_size = len(batch.sampling_params_list)
    if (
        logits_2d.ndim != 2
        or logits_2d.shape[0] != batch_size
        or logits_2d.shape[1] < batch.vocab_size
    ):
        raise ValueError(
            f"Expected {batch_size} logits rows with at least {batch.vocab_size} "
            f"vocabulary entries each, got shape {logits_2d.shape}."
        )
    if logits_2d.shape[1] > batch.vocab_size:
        logits_2d = logits_2d[:, : batch.vocab_size]
    tokens = SamplingBatch.native_sample_tokens(
        logits_2d,
        batch.sampling_params_list,
        sampling_ctx=sampling_ctx,
        output_lengths=batch.output_lengths,
        generator_rows=batch.generators.keys(),
    )
    if tokens is not None:
        return _SamplingResult(tokens)

    mx.eval(logits_2d)
    logits_torch = mlx_to_torch(
        logits_2d.astype(mx.float32), device=SamplingBatch.SAMPLER_DEVICE
    )
    metadata = batch.make_sampling_metadata()
    output = sampling_ctx.sampler.forward(logits_torch, metadata)
    logprobs_tensors = (
        batch.gather_mixed_logprobs(sampling_ctx.sampler, output)
        if batch.mixes_topk_and_specific_logprobs
        else output.logprobs_tensors
    )
    logprobs = logprobs_tensors.tolists() if logprobs_tensors is not None else None
    return _SamplingResult(output.sampled_token_ids[:, 0].tolist(), logprobs)


def sample_decode_tokens(
    logits: mx.array,
    decode_reqs: Sequence[tuple[str, RequestState]],
    num_decode: int,
    sampling_ctx: SamplingContext,
) -> _SamplingResult:
    """Sample one token per decode request from evaluated logits.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        decode_reqs: ``(req_id, RequestState)`` pairs for decode requests.
        num_decode: Number of decode requests (prefix of the token dimension).
        sampling_ctx: Sampling dependencies for this step.
    Returns:
        Sampled token IDs and optional logprobs, one row per decode request.
    """
    if not decode_reqs:
        return _SamplingResult([])

    decode_logits = logits[0, :num_decode, :]  # (num_decode, vocab)

    batch = sampling_ctx.make_decode_batch(decode_reqs)
    return sample_from_logits(decode_logits, batch, sampling_ctx)


def sample_prefill_tokens(
    logits: mx.array,
    prefill_reqs: list,
    cu_seqlens: list[int],
    num_decode: int,
    sampling_ctx: SamplingContext,
) -> _SamplingResult:
    """Sample from the last logit position of each completed prefill.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        prefill_reqs: List of ``PrefillRequest`` objects.
        cu_seqlens: Cumulative sequence lengths for logit position lookup.
        num_decode: Number of decode requests (offset into cu_seqlens).
        sampling_ctx: Sampling dependencies for this step.
    Returns:
        Sampled token IDs and optional logprobs, aligned to ``prefill_reqs``.
        Intermediate chunks have an unused zero token placeholder; they must
        not consume RNG state or emit sample logprobs.
    """
    final_indices = [
        i for i, pr in enumerate(prefill_reqs) if pr.prompt_len is not None
    ]
    if not final_indices:
        return _SamplingResult([0] * len(prefill_reqs))
    final_reqs = [prefill_reqs[i] for i in final_indices]

    last_logits = mx.stack(
        [logits[0, cu_seqlens[num_decode + j + 1] - 1, :] for j in final_indices]
    )
    batch = SamplingBatch(
        [pr.sampling_params for pr in final_reqs],
        token_histories=[
            (
                pr.full_prompt_token_ids
                if pr.full_prompt_token_ids is not None
                else pr.token_ids,
                pr.prompt_len,
            )
            for pr in final_reqs
        ],
        vocab_size=sampling_ctx.vocab_size,
        generators={
            j: pr.generator
            for j, pr in enumerate(final_reqs)
            if pr.generator is not None
        },
    )
    result = sample_from_logits(last_logits, batch, sampling_ctx)
    if len(final_reqs) == len(prefill_reqs):
        return result

    # Restore the packed prefill order consumed by postprocessing and the
    # drafter. Only completed rows own actual sampled tokens and logprobs.
    token_ids = [0] * len(prefill_reqs)
    logprobs_rows: list[LogprobsLists | None] = [None] * len(prefill_reqs)
    for sampled_index, prefill_index in enumerate(final_indices):
        token_ids[prefill_index] = result.token_ids[sampled_index]
        if result.logprobs is not None:
            logprobs_rows[prefill_index] = result.logprobs.slice_request(
                sampled_index, 1
            )
    return _SamplingResult(token_ids, SamplingBatch.merge_logprobs_rows(logprobs_rows))
