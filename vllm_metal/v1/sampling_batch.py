# SPDX-License-Identifier: Apache-2.0
"""Sampling batch ownership and token sampling for the Metal runners.

Pure functions: logits in, token IDs out.  No model runner state accessed.
"""

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar, Literal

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

GREEDY_TEMPERATURE_EPS = 1e-5
_EMPTY_LOGITSPROCS = LogitsProcessors()


@dataclass(frozen=True)
class _SamplingResult:
    """Sampled token ids plus optional vLLM logprobs rows."""

    token_ids: list[int]
    logprobs: LogprobsLists | None = None


LogitsProcessorFn = Callable[[mx.array], mx.array]
_StopSpan = tuple[int, int, bool, frozenset[int]]


# Only the pending spans determine the device buffers. Reuse them across
# steps without retaining requests, logits, or their changing output lengths.
@lru_cache(maxsize=64)
def _stop_mask(spans: tuple[_StopSpan, ...]) -> LogitsProcessorFn:
    return get_ops().make_stop_token_mask(
        [(row, width, grammar, tuple(ids)) for row, width, grammar, ids in spans]
    )


def min_tokens_mask(
    requests: Iterable[tuple[SamplingParams, int]],
    row_counts: Sequence[int] | None = None,
) -> LogitsProcessorFn | None:
    """Mask the pending prefix of each request, including any bonus row."""
    spans: list[_StopSpan] = []
    row = 0
    for i, (sp, length) in enumerate(requests):
        width = 1 if row_counts is None else row_counts[i]
        if length < sp.min_tokens and sp.all_stop_token_ids:
            pending = min(width, sp.min_tokens - length)
            spans.append(
                (
                    row,
                    pending,
                    sp.structured_outputs is not None,
                    frozenset(sp.all_stop_token_ids),
                )
            )
        row += width
    return _stop_mask(tuple(spans)) if spans else None


@dataclass(frozen=True, slots=True)
class NativeSamplingPlan:
    """One routing decision for a sub-batch, before submitting any GPU work."""

    params: Sequence[SamplingParams]
    greedy: bool
    has_min_tokens: bool

    @classmethod
    def select(
        cls, params: Sequence[SamplingParams], *, allow_random: bool = True
    ) -> "NativeSamplingPlan | None":
        """Return None when the whole sub-batch needs the reference sampler."""
        if not params:
            return None
        greedy = True
        has_min_tokens = False
        for sp in params:
            if (
                sp.frequency_penalty != 0.0
                or sp.presence_penalty != 0.0
                or sp.repetition_penalty != 1.0
                or sp.num_logprobs is not None
                or sp.allowed_token_ids
                or sp.bad_words_token_ids
                or sp.logit_bias
            ):
                return None
            # Greedy grammar rows already have the runner's bitmask applied.
            if sp.temperature >= GREEDY_TEMPERATURE_EPS:
                if not allow_random or sp.structured_outputs is not None:
                    return None
                greedy = False
            has_min_tokens |= sp.min_tokens > 0
        return cls(params, greedy, has_min_tokens)

    def sample(
        self,
        logits: mx.array,
        *,
        output_lengths: Sequence[int],
        next_native_rng_key: Callable[[], mx.array] | None,
        row_counts: Sequence[int] | None = None,
    ) -> mx.array:
        """Each request owns a window starting at its pre-draw output length."""
        params = self.params
        if len(output_lengths) != len(params):
            raise ValueError("expected one output length per request")
        if row_counts is not None and (
            len(row_counts) != len(params) or min(row_counts) <= 0
        ):
            raise ValueError("expected one positive window width per request")
        num_rows = len(params) if row_counts is None else sum(row_counts)
        if logits.ndim != 2 or logits.shape[0] != num_rows:
            raise ValueError("sampling windows must cover the packed logits")
        if self.has_min_tokens:
            mask = min_tokens_mask(zip(params, output_lengths, strict=True), row_counts)
            if mask is not None:
                logits = mask(logits)
        if self.greedy:
            return mlx_greedy_tokens(logits)

        # Only random draws need per-position filter parameters and keys.
        if row_counts is not None:
            params = [
                sp
                for sp, width in zip(params, row_counts, strict=True)
                for _ in range(width)
            ]
            output_lengths = [
                length + offset
                for length, width in zip(output_lengths, row_counts, strict=True)
                for offset in range(width)
            ]
        row_keys = None
        if any(sp.seed is not None for sp in params):
            row_keys = [
                None if sp.seed is None else native_sampling_key(sp.seed, n)
                for sp, n in zip(params, output_lengths, strict=True)
            ]
        needs_engine_key = any(
            sp.seed is None and sp.temperature >= GREEDY_TEMPERATURE_EPS
            for sp in params
        )
        assert next_native_rng_key is not None
        return SamplingBatch._native_random_tokens(
            logits,
            params,
            next_native_rng_key() if needs_engine_key else None,
            row_keys=row_keys,
        )


class SamplingBatch:
    """Sampling-side state for one step of one batch."""

    # The torch sampler always runs on CPU. ``Tensor.exponential_()`` on MPS
    # can return exact zeros, and the Gumbel-style ``probs.div(q).argmax()``
    # in vLLM's sampler maps a zero draw to an inf/NaN row whose argmax picks
    # an arbitrary vocab id (issue #622).
    SAMPLER_DEVICE: ClassVar[torch.device] = torch.device("cpu")

    def __init__(
        self,
        sampling_params_list: Sequence[SamplingParams],
        prompt_token_id_lists: Sequence[list[int]],
        output_token_id_lists: Sequence[list[int]],
        *,
        vocab_size: int,
        generators: dict[int, torch.Generator] | None = None,
    ) -> None:
        batch_size = len(sampling_params_list)
        if len(prompt_token_id_lists) != batch_size:
            raise ValueError(
                "Expected prompt token ids for each request in the batch "
                f"(len(prompt_token_id_lists)={len(prompt_token_id_lists)} "
                f"!= batch_size={batch_size})."
            )
        if len(output_token_id_lists) != batch_size:
            raise ValueError(
                "Expected output token ids for each request in the batch "
                f"(len(output_token_id_lists)={len(output_token_id_lists)} "
                f"!= batch_size={batch_size})."
            )

        self.sampling_params_list = list(sampling_params_list)
        self.prompt_token_id_lists = list(prompt_token_id_lists)
        self.output_token_id_lists = list(output_token_id_lists)
        self.vocab_size = vocab_size
        self.generators = {} if generators is None else generators
        self.all_greedy = all(
            sampling_params.temperature < GREEDY_TEMPERATURE_EPS
            for sampling_params in self.sampling_params_list
        )
        self.all_random = not self.all_greedy and all(
            sampling_params.temperature >= GREEDY_TEMPERATURE_EPS
            for sampling_params in self.sampling_params_list
        )
        self.no_top_p = all(
            sampling_params.top_p == 1.0
            for sampling_params in self.sampling_params_list
        )
        self.no_top_k = all(
            sampling_params.top_k <= 0 for sampling_params in self.sampling_params_list
        )
        self.no_penalties = all(
            sampling_params.frequency_penalty == 0.0
            and sampling_params.presence_penalty == 0.0
            and sampling_params.repetition_penalty == 1.0
            for sampling_params in self.sampling_params_list
        )

    @property
    def needs_logprobs(self) -> bool:
        return any(
            sampling_params.num_logprobs is not None
            for sampling_params in self.sampling_params_list
        )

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
        return [len(token_ids) for token_ids in self.output_token_id_lists]

    def generators_are_seeded(self) -> bool:
        """Whether every torch generator belongs to a seeded row.

        Seeded rows get their generator from :func:`create_request_generator`;
        on the native path the seed-derived MLX key replaces it. Any other
        generator is an explicit caller RNG that only torch can honor.
        """
        return all(
            0 <= i < len(self.sampling_params_list)
            and self.sampling_params_list[i].seed is not None
            for i in self.generators
        )

    def can_use_native_greedy(self) -> bool:
        return (
            NativeSamplingPlan.select(self.sampling_params_list, allow_random=False)
            is not None
        )

    @classmethod
    def native_sample_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        *,
        next_native_rng_key: Callable[[], mx.array] | None,
        output_lengths: Sequence[int],
        row_counts: Sequence[int] | None = None,
    ) -> mx.array:
        """Lazy draw for paths that already required native eligibility."""
        plan = NativeSamplingPlan.select(
            sampling_params_list, allow_random=next_native_rng_key is not None
        )
        if plan is None:
            raise RuntimeError("Expected a native sampling batch — gate desync.")
        return plan.sample(
            logits_2d,
            output_lengths=output_lengths,
            row_counts=row_counts,
            next_native_rng_key=next_native_rng_key,
        )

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
    def _native_random_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        key: mx.array | None,
        *,
        row_keys: Sequence[mx.array | None] | None = None,
    ) -> mx.array:
        """Lazy per-row temperature/top-k/top-p/min-p token ids.

        Rows with an entry in ``row_keys`` (seeded requests) draw over their
        own row with an MLX key derived from the seed and output position.
        Draws are reproducible for identical logits, sampling params, seed
        and position. End-to-end tokens also require a compatible execution
        environment and batching: batch shape can change logits numerics,
        and native and torch-fallback paths use different random streams.
        Other rows share one batched draw with ``key``. Its derivation is
        stateless, but the runner keeps a global counter, so unseeded draws
        depend on scheduling, sub-batch order and batch composition and are
        reproducible only for a fixed request schedule.
        ``key`` may be ``None`` if no unseeded row needs a random draw.
        Greedy rows use zero temperature and break ties by vocabulary ID.
        """
        vocab_size = logits_2d.shape[1]
        temperatures: list[float] = []
        top_k: list[int] = []
        top_p: list[float] = []
        min_p: list[float] = []
        for sp in sampling_params_list:
            if sp.temperature < GREEDY_TEMPERATURE_EPS:
                temperatures.append(0.0)
                top_k.append(0)
                top_p.append(1.0)
                min_p.append(0.0)
            else:
                temperatures.append(sp.temperature)
                # A top_k at or above the vocabulary disables top-k; the
                # kernel takes int32, which a larger request value overflows.
                top_k.append(sp.top_k if 0 < sp.top_k < vocab_size else 0)
                top_p.append(sp.top_p)
                min_p.append(sp.min_p)
        # Keep request-key ownership above the lazy primitive. Seeded rows use
        # their own key; unseeded rows retain their position in the batch draw.
        fallback_key = key if key is not None else mx.zeros((2,), dtype=mx.uint32)
        row_keys = row_keys if row_keys is not None else [None] * len(temperatures)
        keys = mx.stack([k if k is not None else fallback_key for k in row_keys])
        seeds = keys.view(mx.int64).reshape(-1)
        positions = mx.array(
            [0 if k is not None else i for i, k in enumerate(row_keys)], dtype=mx.int64
        )
        needs_min_p = any(m > 0.0 for m in min_p)
        needs_filter = any(0 < k or p != 1.0 for k, p in zip(top_k, top_p, strict=True))
        if needs_filter:
            values = cls._filter_candidate_logits(
                logits_2d, top_k, top_p, min_p, temperatures=temperatures
            )
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        elif needs_min_p:
            # Filters consume scaled logits. Preserve zero for the final greedy draw.
            scales = mx.array(
                [t if t != 0 else 1.0 for t in temperatures], dtype=mx.float32
            )
            scaled = logits_2d.astype(mx.float32) / scales[:, None]
            values = cls._apply_min_p_mask(scaled, min_p)
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        else:
            values = logits_2d.astype(mx.float32)
        return get_ops().gumbel_sample(
            values,
            seeds,
            positions,
            mx.array(temperatures, dtype=mx.float32),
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
                    any(
                        length < sp.min_tokens
                        for sp, length in zip(
                            self.sampling_params_list, self.output_lengths, strict=True
                        )
                    ),
                ),
            )
            if needed
        ]
        if builtin_processor_classes:
            # These vendored vLLM processors track rows of a persistent batch; adding
            # every row rebuilds that state for this step's batch.
            batch_update = BatchUpdate(
                batch_size=len(self.sampling_params_list),
                removed=(),
                added=list(
                    zip(
                        range(len(self.sampling_params_list)),
                        self.sampling_params_list,
                        self.prompt_token_id_lists,
                        self.output_token_id_lists,
                        strict=True,
                    )
                ),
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
    sampler: Sampler,
    *,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample tokens from pre-sliced 2D logits ``(batch_size, vocab)``.

    Single entry point for all sampling paths. Chooses native MLX greedy
    when possible, or eligible native random sampling with a live ``next_native_rng_key``.
    Otherwise bridges to the vLLM torch sampler on
    ``SamplingBatch.SAMPLER_DEVICE``. Requests that need sample logprobs must
    use the vLLM sampler so ``ModelRunnerOutput`` can satisfy the OpenAI
    serving contract.

    The bridged tensor aliases ``logits_2d``, so a penalized call rewrites the
    caller's array; callers pass logits they do not read again.
    """
    plan = NativeSamplingPlan.select(
        batch.sampling_params_list,
        allow_random=next_native_rng_key is not None and batch.generators_are_seeded(),
    )
    if plan is not None:
        tokens = plan.sample(
            logits_2d,
            next_native_rng_key=next_native_rng_key,
            output_lengths=batch.output_lengths,
        )
        mx.eval(tokens)
        return _SamplingResult(tokens.tolist())

    mx.eval(logits_2d)
    logits_torch = mlx_to_torch(
        logits_2d.astype(mx.float32), device=SamplingBatch.SAMPLER_DEVICE
    )
    metadata = batch.make_sampling_metadata()
    output = sampler.forward(logits_torch, metadata)
    logprobs_tensors = (
        batch.gather_mixed_logprobs(sampler, output)
        if batch.mixes_topk_and_specific_logprobs
        else output.logprobs_tensors
    )
    logprobs = logprobs_tensors.tolists() if logprobs_tensors is not None else None
    return _SamplingResult(output.sampled_token_ids[:, 0].tolist(), logprobs)


def sample_decode_tokens(
    logits: mx.array,
    decode_reqs: list[tuple[str, object]],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample one token per decode request from evaluated logits.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        decode_reqs: ``(req_id, RequestState)`` pairs for decode requests.
        num_decode: Number of decode requests (prefix of the token dimension).
        sampler: vLLM Sampler instance.
        vocab_size: Model vocabulary size.
    Returns:
        Sampled token IDs and optional logprobs, one row per decode request.
    """
    if not decode_reqs:
        return _SamplingResult([])

    decode_logits = logits[0, :num_decode, :]  # (num_decode, vocab)

    sampling_params_list = [state.sampling_params for _, state in decode_reqs]
    prompt_token_ids_list = [
        state.token_ids[: state.prompt_len] for _, state in decode_reqs
    ]
    output_tokens_list = [
        state.token_ids[state.prompt_len :] for _, state in decode_reqs
    ]
    generators = {
        i: state.generator
        for i, (_, state) in enumerate(decode_reqs)
        if state.generator is not None
    }

    batch = SamplingBatch(
        sampling_params_list,
        prompt_token_ids_list,
        output_tokens_list,
        vocab_size=vocab_size,
        generators=generators,
    )
    return sample_from_logits(
        decode_logits, batch, sampler, next_native_rng_key=next_native_rng_key
    )


def sample_prefill_tokens(
    logits: mx.array,
    prefill_reqs: list,
    cu_seqlens: list[int],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample from the last logit position of each completed prefill.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        prefill_reqs: List of ``PrefillRequest`` objects.
        cu_seqlens: Cumulative sequence lengths for logit position lookup.
        num_decode: Number of decode requests (offset into cu_seqlens).
        sampler: vLLM Sampler instance.
        vocab_size: Model vocabulary size.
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

    prompt_token_id_lists: list[list[int]] = []
    output_token_id_lists: list[list[int]] = []
    for pr in final_reqs:
        token_ids = (
            pr.full_prompt_token_ids
            if pr.full_prompt_token_ids is not None
            else pr.token_ids
        )
        prompt_len = pr.prompt_len if pr.prompt_len is not None else len(token_ids)
        prompt_token_id_lists.append(token_ids[:prompt_len])
        output_token_id_lists.append(token_ids[prompt_len:])

    last_logits = mx.stack(
        [logits[0, cu_seqlens[num_decode + j + 1] - 1, :] for j in final_indices]
    )
    batch = SamplingBatch(
        [pr.sampling_params for pr in final_reqs],
        prompt_token_id_lists,
        output_token_id_lists,
        vocab_size=vocab_size,
        generators={
            j: pr.generator
            for j, pr in enumerate(final_reqs)
            if pr.generator is not None
        },
    )
    result = sample_from_logits(
        last_logits, batch, sampler, next_native_rng_key=next_native_rng_key
    )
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
