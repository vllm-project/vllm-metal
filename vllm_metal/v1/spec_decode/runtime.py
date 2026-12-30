# SPDX-License-Identifier: Apache-2.0
"""Speculative decode ownership for the Metal paged target path."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import mlx.core as mx
import msgspec
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_metal.v1.sampling_batch import GREEDY_TEMPERATURE_EPS, SamplingBatch
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.qwen_mtp import is_qwen_mtp

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

    from vllm_metal.v1.model_runner import RequestState
    from vllm_metal.v1.spec_decode.proposer import ProposeContext


_GREEDY = SamplingParams(temperature=0.0)


def _min_tokens_satisfied(params: SamplingParams) -> SamplingParams:
    """Copy of ``params`` whose minimum counts as already reached.

    Verification replicates the min-tokens processor's stop-token masking on
    the logits itself, so the native sampler must not refuse a row for a
    pending minimum that has already been masked for.
    """
    if not params.min_tokens:
        return params
    return msgspec.structs.replace(params, min_tokens=0)


def is_supported_hybrid_spec_method(
    speculative_config: SpeculativeConfig | None,
) -> bool:
    """Whether ``speculative_config`` uses a proposer validated on hybrid targets."""
    if speculative_config is None:
        return False
    return speculative_config.method == "ngram" or is_qwen_mtp(speculative_config)


class _PagedDecodeStateLike(Protocol):
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]


class _SpecDecodeRequestStateLike(Protocol):
    sampling_params: Any
    generated_tokens: int


class _SpecDecodePrefillLike(Protocol):
    req_id: str
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]
    start_pos: int


@dataclass(frozen=True, slots=True)
class PagedDecodeSegment:
    """Logits-row metadata for one paged decode request.

    ``input_token_ids`` is the target-model verification span:
    ``[last_token, *draft_token_ids]``. Each input token produces one logits
    row; draft rows verify scheduled draft tokens, and the final row is the
    bonus token if all drafts are accepted.
    """

    req_id: str
    input_token_ids: tuple[int, ...]
    start_row: int
    num_query_tokens: int
    draft_token_ids: tuple[int, ...]
    cache_start_pos: int
    block_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.start_row < 0:
            raise ValueError("start_row must be non-negative")
        if self.num_query_tokens != len(self.input_token_ids):
            raise ValueError("num_query_tokens must match input_token_ids")
        if self.num_query_tokens != len(self.draft_token_ids) + 1:
            raise ValueError(
                "num_query_tokens must include one bonus row after draft tokens"
            )


class SpeculativeDecodeController:
    """Owns Metal's current target-side speculative decode contract.

    ``next_native_rng_key`` is the runner's native sampling key source. Without
    one, native sampling is off and only greedy requests are drafted.
    """

    def __init__(
        self, next_native_rng_key: Callable[[], mx.array] | None = None
    ) -> None:
        self._next_native_rng_key = next_native_rng_key

    @staticmethod
    def active_spec_decode_tokens(
        scheduler_output: SchedulerOutput,
    ) -> dict[str, tuple[int, ...]]:
        """Drop uniform-width placeholder drafts for newly admitted requests.

        Synchronous scheduling can pad drafts with -1 when admitting a request
        to a decode batch. Other negative IDs and mismatched token accounting
        still reach the sentinel guards.
        """
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_scheduled = scheduler_output.num_scheduled_tokens
        return {
            req_id: tuple(tokens)
            for req_id, tokens in spec_tokens.items()
            if not (
                tokens
                and all(token_id == -1 for token_id in tokens)
                and num_scheduled.get(req_id) == 1 + len(tokens)
            )
        }

    def validate_supported(
        self,
        scheduler_output: SchedulerOutput,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        *,
        is_hybrid: bool,
        use_async_scheduling: bool = False,
        speculative_config: SpeculativeConfig | None = None,
        hybrid_family: str | None = None,
        hybrid_supports_spec_decode: bool | None = None,
    ) -> None:
        """Fail fast for unsupported or inconsistent scheduler handoffs."""
        # Metal proposers return drafts synchronously via take_draft_token_ids().
        if use_async_scheduling and speculative_config is not None:
            raise NotImplementedError(
                "Speculative decoding on Metal requires synchronous scheduling "
                "so take_draft_token_ids() can hand drafts back to the "
                "scheduler. Use --no-async-scheduling."
            )

        spec_tokens = self.active_spec_decode_tokens(scheduler_output)
        if not spec_tokens:
            return

        active_spec_tokens = {
            req_id: tuple(tokens) for req_id, tokens in spec_tokens.items() if tokens
        }

        # Families without verify-span rollback (mamba2, KDA, shortconv) would
        # corrupt recurrent state on partial accepts; reject unvalidated pairs.
        if active_spec_tokens and is_hybrid:
            family_supported = (
                hybrid_supports_spec_decode
                if hybrid_supports_spec_decode is not None
                else (hybrid_family is None or hybrid_family == "gdn")
            )
            if not family_supported:
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    "Metal is implemented for the GDN state family only; "
                    f"this target's state family is {hybrid_family!r}."
                )
            if not is_supported_hybrid_spec_method(speculative_config):
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    "Metal supports the ngram method and Qwen3.5 MTP only "
                    "(draft-model, other MTP, and block drafts are not "
                    "validated on hybrid GDN targets yet)."
                )

        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        if not active_spec_tokens:
            return

        request_by_id = dict(decode_reqs)
        draft_reqs: list[tuple[str, _SpecDecodeRequestStateLike]] = []
        for req_id, draft_token_ids in active_spec_tokens.items():
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )

            expected_num_scheduled = len(draft_token_ids) + 1
            actual_num_scheduled = scheduler_output.num_scheduled_tokens.get(req_id)
            if actual_num_scheduled != expected_num_scheduled:
                raise ValueError(
                    "Speculative decode scheduler handoff has inconsistent "
                    f"token accounting for {req_id!r}: expected "
                    f"{expected_num_scheduled}, got {actual_num_scheduled}"
                )
            draft_reqs.append((req_id, request_by_id[req_id]))

        self._validate_sampling(draft_reqs)

    def build_decode_segments(
        self,
        decode_reqs: Sequence[tuple[str, _PagedDecodeStateLike]],
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None,
        paged_request_seq_lens: Mapping[str, int],
    ) -> tuple[PagedDecodeSegment, ...]:
        """Build row-span metadata for paged decode requests."""
        spec_tokens = scheduled_spec_decode_tokens or {}
        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        segments: list[PagedDecodeSegment] = []
        start_row = 0

        for req_id, state in decode_reqs:
            token_ids = tuple(state.token_ids)
            block_ids = tuple(tuple(group) for group in state.block_ids)
            draft_token_ids = tuple(spec_tokens.get(req_id, ()))
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )
            last_token = token_ids[-1] if token_ids else 0
            input_token_ids = (last_token, *draft_token_ids)
            cache_start_pos = paged_request_seq_lens.get(req_id, len(token_ids) - 1)

            segment = PagedDecodeSegment(
                req_id=req_id,
                input_token_ids=input_token_ids,
                start_row=start_row,
                num_query_tokens=len(input_token_ids),
                draft_token_ids=draft_token_ids,
                cache_start_pos=cache_start_pos,
                block_ids=block_ids,
            )
            segments.append(segment)
            start_row += segment.num_query_tokens

        return tuple(segments)

    def verify(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
    ) -> list[list[int]]:
        """Sample the target at every window row and accept matching drafts.

        Every returned token is the target's own sample for its position, so
        drafting does not bias a request's output.
        """
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")

        if not decode_segments:
            return []

        for (req_id, _), segment in zip(decode_reqs, decode_segments, strict=True):
            if req_id != segment.req_id:
                raise ValueError(
                    "Speculative decode verification received mismatched request "
                    f"metadata: {req_id!r} != {segment.req_id!r}"
                )

        self._validate_sampling(decode_reqs)

        rows: list[int] = []
        row_params: list[SamplingParams] = []
        output_lengths: list[int] = []
        # (row of the gathered logits, stop token ids) still below min_tokens.
        pending_stop: list[tuple[int, list[int]]] = []
        for (_, state), segment in zip(decode_reqs, decode_segments, strict=True):
            num_rows = segment.num_query_tokens
            rows += range(segment.start_row, segment.start_row + num_rows)
            params = state.sampling_params
            # A greedy request may carry a grammar. The logits already have its
            # mask, but the native random check would refuse the batch.
            is_greedy = params.temperature < GREEDY_TEMPERATURE_EPS
            min_tokens = params.min_tokens or 0
            stop_ids = sorted(params.all_stop_token_ids) if min_tokens > 0 else []
            for j in range(num_rows):
                output_length = state.generated_tokens + j
                output_lengths.append(output_length)
                if stop_ids and output_length < min_tokens:
                    pending_stop.append((len(row_params), stop_ids))
                    row_params.append(
                        _GREEDY if is_greedy else _min_tokens_satisfied(params)
                    )
                else:
                    row_params.append(_GREEDY if is_greedy else params)
        # Index both axes at once: `logits[0]` alone copies the whole step.
        # Undrafted rows between windows need a gather.
        is_contiguous = rows == list(range(rows[0], rows[0] + len(rows)))
        row_index = slice(rows[0], rows[-1] + 1) if is_contiguous else mx.array(rows)
        verify_logits = logits[0, row_index]
        for row, stop_ids in pending_stop:
            # Below min_tokens the sampler masks stop tokens to -inf — a masking
            # that is not argmax-invariant — so replicate it on the verify rows
            # and sample with the minimum already satisfied. verify_logits is a
            # fresh slice or gather: the sampler's logits for non-draft rows
            # are untouched.
            verify_logits[row, stop_ids] = -float("inf")
        target_tokens = SamplingBatch.native_sample_tokens(
            verify_logits,
            row_params,
            next_native_rng_key=self._next_native_rng_key,
            output_lengths=output_lengths,
        )
        mx.eval(target_tokens)
        flat_target_tokens: list[int] = target_tokens.tolist()  # type: ignore[assignment]

        sampled_token_ids: list[list[int]] = []
        first_row = 0
        for segment in decode_segments:
            row_tokens = flat_target_tokens[
                first_row : first_row + segment.num_query_tokens
            ]
            first_row += segment.num_query_tokens
            for i, draft in enumerate(segment.draft_token_ids):
                if row_tokens[i] != draft:
                    row_tokens = row_tokens[: i + 1]
                    break
            sampled_token_ids.append(row_tokens)

        return sampled_token_ids

    def build_gemma4_mtp_draft_seeds(
        self,
        *,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
        cu_seqlens: Sequence[int],
        num_decode_segments: int,
    ) -> tuple[Gemma4MTPDraftSeed, ...]:
        """Build target-row seeds for one-token Gemma4 MTP drafts."""
        seeds: list[Gemma4MTPDraftSeed] = []
        for (req_id, state), segment, sampled_ids in zip(
            decode_reqs,
            decode_segments,
            decode_token_ids,
            strict=True,
        ):
            if not sampled_ids or not self.can_draft(state, sampled_ids):
                continue
            accepted_offset = len(sampled_ids) - 1
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=req_id,
                    token_id=sampled_ids[-1],
                    target_hidden_row=segment.start_row + accepted_offset,
                    target_position=segment.cache_start_pos + accepted_offset,
                    block_ids=segment.block_ids,
                )
            )

        for i, (prefill, token_id, result_mode) in enumerate(
            zip(prefill_reqs, prefill_token_ids, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate":
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self.can_draft(state, (token_id,)):
                continue
            prefill_end = cu_seqlens[num_decode_segments + i + 1]
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=prefill.req_id,
                    token_id=token_id,
                    target_hidden_row=prefill_end - 1,
                    target_position=prefill.start_pos + len(prefill.token_ids) - 1,
                    block_ids=tuple(tuple(group) for group in prefill.block_ids),
                )
            )

        return tuple(seeds)

    def can_draft(
        self,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
    ) -> bool:
        """Whether the request continues and its drafts can be verified.

        ``min_tokens`` does not block drafting: :meth:`verify` replicates the
        min-tokens processor's stop-token masking on pending rows, so drafting
        below the minimum stays exact.
        """
        # Sampling updates the output count before the scheduler retires a request.
        sampling_params = request_state.sampling_params
        max_tokens = sampling_params.max_tokens
        if max_tokens is not None and request_state.generated_tokens >= max_tokens:
            return False
        # Match the scheduler's token-stop rules, including ignore_eos. A stop
        # can occur before the last accepted token in a verification window.
        if sampling_params.eos_token_id in sampled_ids:
            return False
        if any(
            token in (sampling_params.stop_token_ids or ()) for token in sampled_ids
        ):
            return False
        return self._can_verify(request_state, min_tokens_masked=True)

    def draft_eligible_requests(
        self,
        ctx: ProposeContext,
    ) -> list[tuple[str, RequestState]]:
        """Filter ``ctx`` to requests eligible for drafting this step."""
        eligible: list[tuple[str, RequestState]] = []

        for (req_id, state), sampled_ids in zip(
            ctx.decode_reqs, ctx.decode_token_ids, strict=True
        ):
            if not sampled_ids:
                continue
            if not self.can_draft(state, sampled_ids):
                continue
            eligible.append((req_id, state))

        for i, (prefill, result_mode) in enumerate(
            zip(ctx.prefill_reqs, ctx.prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate":
                continue
            state = ctx.request_states.get(prefill.req_id)
            if state is None or not self.can_draft(state, (ctx.prefill_token_ids[i],)):
                continue
            eligible.append((prefill.req_id, state))

        return eligible

    def _can_verify(
        self,
        request_state: _SpecDecodeRequestStateLike,
        *,
        min_tokens_masked: bool = False,
    ) -> bool:
        """Whether native sampling covers the request's sampling parameters.

        ``min_tokens_masked`` means the caller replicates the min-tokens
        processor's stop-token masking on the logits itself, so a request
        still below its minimum needs no native refusal.
        """
        params = request_state.sampling_params
        if min_tokens_masked:
            params = _min_tokens_satisfied(params)
        sampling_params = [params]
        output_lengths = [request_state.generated_tokens]
        return SamplingBatch.params_allow_native_greedy(
            sampling_params, output_lengths
        ) or (
            self._next_native_rng_key is not None
            and SamplingBatch.params_allow_native_random(
                sampling_params, output_lengths
            )
        )

    def _validate_sampling(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
    ) -> None:
        for _, request_state in decode_reqs:
            if not self._can_verify(request_state, min_tokens_masked=True):
                raise NotImplementedError(
                    "Speculative decode verification on Metal supports greedy "
                    "requests and, with native sampling, temperature, top-k, "
                    "top-p and min-p. It does not support penalties, token "
                    "constraints, sample logprobs, or logit_bias."
                )


__all__ = [
    "PagedDecodeSegment",
    "SpeculativeDecodeController",
]
