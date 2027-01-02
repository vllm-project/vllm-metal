# SPDX-License-Identifier: Apache-2.0
"""Speculative decode ownership for the Metal paged target path."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import mlx.core as mx
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_metal.v1.sampling_batch import GREEDY_TEMPERATURE_EPS, NativeSamplingPlan
from vllm_metal.v1.spec_decode.mtp.qwen import is_qwen_mtp

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.sampling_params import SamplingParams

    from vllm_metal.v1.model_runner import RequestState
    from vllm_metal.v1.spec_decode.proposer import ProposeContext


_UNSUPPORTED_SAMPLING = (
    "Speculative decode verification on Metal supports greedy "
    "requests and, with native sampling, temperature, top-k, "
    "top-p and min-p. Verifying structured output requires greedy sampling. "
    "Penalties, token constraints, sample logprobs and logit_bias are unsupported."
)


def _can_verify_grammar(params: SamplingParams) -> bool:
    return (
        params.structured_outputs is None or params.temperature < GREEDY_TEMPERATURE_EPS
    )


def is_supported_hybrid_spec_method(
    speculative_config: SpeculativeConfig | None,
) -> bool:
    if speculative_config is None:
        return False
    return speculative_config.method == "ngram" or is_qwen_mtp(speculative_config)


class _PagedDecodeStateLike(Protocol):
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]


class _SpecDecodeRequestStateLike(Protocol):
    sampling_params: SamplingParams
    generated_tokens: int


@dataclass(frozen=True, slots=True)
class PagedDecodeSegment:
    """Each row predicts a draft token or the final bonus from [last_token, *drafts]."""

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
    """Without an RNG key source only greedy requests can draft."""

    def __init__(
        self, next_native_rng_key: Callable[[], mx.array] | None = None
    ) -> None:
        self._next_native_rng_key = next_native_rng_key

    def _can_verify(self, params: SamplingParams) -> bool:
        return _can_verify_grammar(params) and NativeSamplingPlan.supports(
            params, allow_random=self._next_native_rng_key is not None
        )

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
        hybrid_supports_spec_decode: bool = False,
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

        if is_hybrid and any(spec_tokens.values()):
            if not hybrid_supports_spec_decode:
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

        request_by_id = dict(decode_reqs)
        unexpected = spec_tokens.keys() - request_by_id.keys()
        if unexpected:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {sorted(unexpected)}"
            )

        for req_id, draft_token_ids in spec_tokens.items():
            if not draft_token_ids:
                continue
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
            if not self._can_verify(request_by_id[req_id].sampling_params):
                raise NotImplementedError(_UNSUPPORTED_SAMPLING)

    def build_decode_segments(
        self,
        decode_reqs: Sequence[tuple[str, _PagedDecodeStateLike]],
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None,
        paged_request_seq_lens: Mapping[str, int],
    ) -> tuple[PagedDecodeSegment, ...]:
        """Build packed rows from the validated scheduler handoff."""
        spec_tokens = scheduled_spec_decode_tokens or {}
        segments: list[PagedDecodeSegment] = []
        start_row = 0

        for req_id, state in decode_reqs:
            token_ids = state.token_ids
            block_ids = tuple(tuple(group) for group in state.block_ids)
            draft_token_ids = tuple(spec_tokens.get(req_id, ()))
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
        """Return matching target draws through the first correction or bonus."""
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")

        if not decode_segments:
            return []

        params = []
        for (req_id, state), segment in zip(decode_reqs, decode_segments, strict=True):
            if req_id != segment.req_id:
                raise ValueError(
                    "Speculative decode verification received mismatched request "
                    f"metadata: {req_id!r} != {segment.req_id!r}"
                )
            if not _can_verify_grammar(state.sampling_params):
                raise NotImplementedError(_UNSUPPORTED_SAMPLING)
            params.append(state.sampling_params)

        plan = NativeSamplingPlan.select(params, self._next_native_rng_key)
        if plan is None:
            raise NotImplementedError(_UNSUPPORTED_SAMPLING)

        # Undrafted requests can leave gaps between verification windows.
        first = decode_segments[0].start_row
        widths = [segment.num_query_tokens for segment in decode_segments]
        end = first
        for segment in decode_segments:
            if segment.start_row != end:
                indices = [
                    i
                    for seg in decode_segments
                    for i in range(seg.start_row, seg.start_row + seg.num_query_tokens)
                ]
                packed = logits[0, mx.array(indices)]
                break
            end += segment.num_query_tokens
        else:
            packed = logits[0, first:end]
        target_tokens = plan.sample(
            packed,
            output_lengths=[state.generated_tokens for _, state in decode_reqs],
            row_counts=widths,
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

    def draft_limit(
        self,
        state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
        limit: int,
    ) -> int:
        params = state.sampling_params
        # vLLM resolves max_tokens before scheduling. Reserve one correction or bonus.
        remaining = cast(int, params.max_tokens) - state.generated_tokens
        limit = min(limit, remaining - 1)
        if limit <= 0:
            return 0

        # A stop can precede the bonus token in the accepted window.
        if (
            params.eos_token_id in sampled_ids
            or not params.stop_token_ids_set.isdisjoint(sampled_ids)
        ):
            return 0
        if not self._can_verify(params):
            return 0
        return limit

    def draft_eligible_requests(
        self,
        ctx: ProposeContext,
    ) -> Iterator[tuple[str, RequestState, int]]:
        if ctx.num_speculative_tokens <= 0:
            return
        for req_id, state, sampled_ids in ctx.sampled_requests():
            limit = ctx.num_speculative_tokens
            if ctx.draft_caps is not None:
                limit = min(limit, ctx.draft_caps.get(req_id, limit))
            limit = self.draft_limit(state, sampled_ids, limit)
            if limit:
                yield req_id, state, limit


__all__ = [
    "PagedDecodeSegment",
    "SpeculativeDecodeController",
]
