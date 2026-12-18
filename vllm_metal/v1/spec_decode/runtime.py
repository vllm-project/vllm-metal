# SPDX-License-Identifier: Apache-2.0
"""Speculative decode ownership for the Metal paged target path."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import mlx.core as mx
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_metal import envs
from vllm_metal.v1.sampling_batch import (
    GREEDY_TEMPERATURE_EPS,
    SamplingBatch,
    native_sampling_key,
)
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.proposer import SparseDraftProbs

if TYPE_CHECKING:
    import torch
    from vllm.config.speculative import SpeculativeConfig

    from vllm_metal.v1.model_runner import RequestState
    from vllm_metal.v1.sampling import Sampler


class _PagedDecodeStateLike(Protocol):
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]


class _SpecDecodeRequestStateLike(Protocol):
    sampling_params: Any
    generated_tokens: int
    token_ids: list[int]
    prompt_len: int
    generator: torch.Generator | None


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

    @property
    def draft_verification_rows(self) -> tuple[int, ...]:
        return tuple(range(self.start_row, self.start_row + len(self.draft_token_ids)))

    @property
    def bonus_row(self) -> int:
        return self.start_row + len(self.draft_token_ids)


class SpeculativeDecodeController:
    """Owns Metal's current target-side speculative decode contract."""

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
    ) -> None:
        """Fail fast for unsupported or inconsistent scheduler handoffs."""
        # All three Metal proposers (draft-model, MTP, n-gram) hand drafts
        # back to the scheduler synchronously via take_draft_token_ids(), so
        # async scheduling is unsupported whenever SD is enabled.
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

        # Hybrid GDN targets verify n-gram drafts through packed decode spans:
        # full-attention layers take the extra query rows, the GDN layers run
        # their state scan over the span, and the acceptance fixup in gdn_spec
        # rolls partial accepts back to the accepted depth. The staging and
        # fixup live in the GDN state wrapper only — other hybrid state
        # families (mamba2, KDA, shortconv) have no rollback, so a partial
        # accept would silently corrupt their recurrent state — and the other
        # speculators are not validated on hybrid targets yet.
        if active_spec_tokens and is_hybrid:
            if hybrid_family is not None and hybrid_family != "gdn":
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    f"Metal is implemented for the GDN state family only; "
                    f"this target's state family is {hybrid_family!r}."
                )
            method = (
                speculative_config.method if speculative_config is not None else None
            )
            if method != "ngram":
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    "Metal supports the ngram method only (draft-model, MTP, "
                    "and block drafts are not validated on hybrid GDN "
                    "targets yet)."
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

        self.validate_draft_sampling(draft_reqs, speculative_config)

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
        *,
        draft_probs_by_req: Mapping[str, mx.array | SparseDraftProbs | None],
        sampler: Sampler,
        vocab_size: int,
        use_native_sampling: bool,
        next_engine_rng_key: Callable[[], mx.array],
    ) -> list[list[int]]:
        """Verify scheduled drafts and return results in request order."""
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")

        greedy_indices: list[int] = []
        sampled_indices: list[int] = []
        for index, (_, state) in enumerate(decode_reqs):
            if state.sampling_params.temperature >= GREEDY_TEMPERATURE_EPS:
                sampled_indices.append(index)
            else:
                greedy_indices.append(index)

        verified: list[list[int]] = [[] for _ in decode_reqs]
        for sampled, indices in ((False, greedy_indices), (True, sampled_indices)):
            if not indices:
                continue
            requests = [decode_reqs[index] for index in indices]
            segments = [decode_segments[index] for index in indices]
            if sampled:
                tokens = self.verify_sampled_drafts(
                    logits,
                    requests,
                    segments,
                    draft_probs_by_req=draft_probs_by_req,
                    sampler=sampler,
                    vocab_size=vocab_size,
                    use_native_sampling=use_native_sampling,
                    next_engine_rng_key=next_engine_rng_key,
                )
            else:
                tokens = self.verify_greedy(
                    logits, requests, segments, vocab_size=vocab_size
                )
            for index, token_ids in zip(indices, tokens, strict=True):
                verified[index] = token_ids
        return verified

    def verify_greedy(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        vocab_size: int,
    ) -> list[list[int]]:
        """Verify scheduled draft tokens with greedy target logits."""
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

        self.validate_draft_sampling(decode_reqs)

        num_decode_rows = max(
            segment.start_row + segment.num_query_tokens for segment in decode_segments
        )
        target_tokens = mx.argmax(logits[0, :num_decode_rows, :vocab_size], axis=-1)
        mx.eval(target_tokens)
        flat_target_tokens: list[int] = target_tokens.tolist()  # type: ignore[assignment]

        sampled_token_ids: list[list[int]] = []
        for segment in decode_segments:
            row_tokens = flat_target_tokens[
                segment.start_row : segment.start_row + segment.num_query_tokens
            ]
            output_ids: list[int] = []
            rejected = False

            for draft_index, draft_token_id in enumerate(segment.draft_token_ids):
                target_token_id = int(row_tokens[draft_index])
                if target_token_id == draft_token_id:
                    output_ids.append(draft_token_id)
                    continue

                output_ids.append(target_token_id)
                rejected = True
                break

            if not rejected:
                output_ids.append(int(row_tokens[len(segment.draft_token_ids)]))
            sampled_token_ids.append(output_ids)

        return sampled_token_ids

    def verify_sampled_drafts(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        draft_probs_by_req: Mapping[str, mx.array | SparseDraftProbs | None],
        sampler: Sampler,
        vocab_size: int,
        use_native_sampling: bool,
        next_engine_rng_key: Callable[[], mx.array] | None = None,
    ) -> list[list[int]]:
        """Verify random proposals using the ordinary decode distributions.

        Each request returns its accepted draft prefix and one correction or
        bonus token.
        """
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")
        if not decode_segments:
            return []
        if logits.ndim != 3 or logits.shape[0] != 1:
            raise ValueError("Expected packed target logits of shape [1, rows, vocab]")

        target_rows = []
        sampling_params = []
        prompts: list[list[int]] = []
        histories: list[list[int]] = []
        generators: dict[int, torch.Generator] = {}
        for (req_id, state), segment in zip(decode_reqs, decode_segments, strict=True):
            if req_id != segment.req_id:
                raise ValueError(
                    "Speculative decode verification received mismatched request "
                    f"metadata: {req_id!r} != {segment.req_id!r}"
                )
            if segment.bonus_row >= logits.shape[1]:
                raise ValueError(f"Missing target verification rows for {req_id!r}")
            if any(not 0 <= token < vocab_size for token in segment.draft_token_ids):
                raise ValueError(
                    f"Draft token outside the target vocabulary for {req_id!r}"
                )
            target_rows.append(logits[0, segment.start_row : segment.bonus_row + 1])
            sampling_params.extend([state.sampling_params] * segment.num_query_tokens)
            prompts.extend(
                [state.token_ids[: state.prompt_len]] * segment.num_query_tokens
            )
            if state.generator is not None:
                start = len(histories)
                generators.update(
                    dict.fromkeys(
                        range(start, start + segment.num_query_tokens), state.generator
                    )
                )
            # Each target row conditions on the committed output plus the
            # preceding drafts. This is also the history for logits processors.
            output = state.token_ids[state.prompt_len :]
            histories.extend(
                [*output, *segment.draft_token_ids[:i]]
                for i in range(segment.num_query_tokens)
            )

        sampling_batch = SamplingBatch(
            sampling_params,
            prompts,
            histories,
            vocab_size=vocab_size,
            generators=generators,
        )
        target_probs = sampling_batch.sampling_probabilities(
            mx.concatenate(target_rows, axis=0),
            sampler,
            use_native_sampling=use_native_sampling,
        )

        keys = self._next_sampling_key(decode_reqs, next_engine_rng_key)
        results = []
        start = 0
        for segment in decode_segments:
            end = start + segment.num_query_tokens
            draft_probs = None
            if segment.draft_token_ids:
                draft_probs = draft_probs_by_req.get(segment.req_id)
                if draft_probs is None:
                    raise ValueError(
                        f"Missing draft probabilities for request {segment.req_id!r}."
                    )
                width = len(segment.draft_token_ids)
                if isinstance(draft_probs, SparseDraftProbs):
                    ids_shape = draft_probs.token_ids.shape
                    if (
                        len(ids_shape) != 2
                        or ids_shape[0] != width
                        or draft_probs.probs.shape != ids_shape
                    ):
                        raise ValueError(
                            f"Sparse draft probabilities for {segment.req_id!r} have "
                            f"shape {ids_shape} / {draft_probs.probs.shape}, "
                            f"expected [{width}, candidates] for both."
                        )
                else:
                    expected = (width, target_probs.shape[-1])
                    if draft_probs.shape != expected:
                        raise ValueError(
                            f"Draft probabilities for {segment.req_id!r} have shape "
                            f"{draft_probs.shape}, expected {expected}"
                        )
            results.append(
                self._rejection_sample(
                    target_probs[start:end],
                    draft_probs,
                    segment.draft_token_ids,
                    next(keys),
                )
            )
            start = end

        mx.eval(*results)
        verified = []
        for segment, result in zip(decode_segments, results, strict=True):
            accepted, token_id = cast(list[int], result.tolist())
            verified.append([*segment.draft_token_ids[:accepted], token_id])
        return verified

    def draft_sampling_keys(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        next_engine_rng_key: Callable[[], mx.array] | None = None,
    ) -> Iterator[mx.array]:
        """Yield per-request sampling keys for draft proposal tokens."""
        return self._next_sampling_key(decode_reqs, next_engine_rng_key, domain="draft")

    @staticmethod
    def _next_sampling_key(
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        next_engine_rng_key: Callable[[], mx.array] | None,
        *,
        domain: Literal["draft", "rejection"] = "rejection",
    ) -> Iterator[mx.array]:
        """Yield keys in request order, splitting one engine key across unseeded rows."""
        unseeded_keys = None
        for _, state in decode_reqs:
            seed = state.sampling_params.seed
            if seed is not None:
                yield native_sampling_key(seed, state.generated_tokens, domain=domain)
                continue

            if unseeded_keys is None:
                if next_engine_rng_key is None:
                    raise ValueError(
                        f"Unseeded {domain} sampling requires an engine key."
                    )
                count = sum(req.sampling_params.seed is None for _, req in decode_reqs)
                unseeded_keys = iter(mx.random.split(next_engine_rng_key(), num=count))
            yield next(unseeded_keys)

    @staticmethod
    def _rejection_sample(
        target_probs: mx.array,
        draft_probs: mx.array | SparseDraftProbs | None,
        draft_token_ids: tuple[int, ...],
        key: mx.array,
    ) -> mx.array:
        """Return the accepted prefix length and the final sampled token."""
        accept_key, sample_key = mx.random.split(key)
        if draft_probs is None:
            token_id = mx.random.categorical(mx.log(target_probs[-1]), key=sample_key)
            return mx.stack((mx.array(0, dtype=token_id.dtype), token_id))

        width = len(draft_token_ids)
        positions = mx.arange(width)
        tokens = mx.array(draft_token_ids, dtype=mx.int32)
        p = target_probs[positions, tokens]
        u = mx.random.uniform(shape=(width,), key=accept_key)
        if isinstance(draft_probs, SparseDraftProbs):
            matches = draft_probs.token_ids == tokens[:, None]
            q = mx.sum(mx.where(matches, draft_probs.probs, 0.0), axis=-1)
            accepted = (q > 0) & ((p >= q) | (p > u * q))
            prefix_len = mx.min(mx.where(accepted, width, positions))
            target = target_probs[prefix_len]
            row = mx.minimum(prefix_len, width - 1)
            draft = (
                mx.zeros_like(target)
                .at[draft_probs.token_ids[row]]
                .add(draft_probs.probs[row].astype(target.dtype))
            )
        else:
            q = draft_probs[positions, tokens]
            accepted = (p >= q) | (p > u * q)
            prefix_len = mx.min(mx.where(accepted, width, positions))
            target = target_probs[prefix_len]
            draft = draft_probs[mx.minimum(prefix_len, width - 1)]
        residual = mx.maximum(target - draft, 0.0)
        # Float32 rounding can leave the residual with no positive mass.
        use_residual = (prefix_len < width) & mx.any(residual > 0)
        weights = mx.where(use_residual, residual, target)
        # Categorical sampling normalizes the positive residual implicitly.
        token_id = mx.random.categorical(mx.log(weights), key=sample_key)
        return mx.stack((prefix_len.astype(token_id.dtype), token_id))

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
        speculative_config: SpeculativeConfig | None = None,
        next_engine_rng_key: Callable[[], mx.array] | None = None,
    ) -> tuple[Gemma4MTPDraftSeed, ...]:
        """Build Gemma4 MTP seeds from the last committed target rows."""
        seeds: list[Gemma4MTPDraftSeed] = []
        sampled: dict[int, tuple[str, _SpecDecodeRequestStateLike]] = {}
        for (req_id, state), segment, sampled_ids in zip(
            decode_reqs,
            decode_segments,
            decode_token_ids,
            strict=True,
        ):
            if not sampled_ids or not self._can_draft(
                req_id, state, sampled_ids, speculative_config
            ):
                continue
            if state.sampling_params.temperature >= GREEDY_TEMPERATURE_EPS:
                sampled[len(seeds)] = (req_id, state)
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
            if state is None or not self._can_draft(
                prefill.req_id, state, (token_id,), speculative_config
            ):
                continue
            if state.sampling_params.temperature >= GREEDY_TEMPERATURE_EPS:
                sampled[len(seeds)] = (prefill.req_id, state)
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

        if sampled:
            keys = self._next_sampling_key(
                list(sampled.values()), next_engine_rng_key, domain="draft"
            )
            for i, (_, state) in sampled.items():
                seeds[i] = replace(
                    seeds[i],
                    temperature=state.sampling_params.temperature,
                    sampling_key=next(keys),
                )
        return tuple(seeds)

    def can_draft_greedy(
        self,
        req_id: str,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
    ) -> bool:
        """Whether a request may be drafted under greedy-only spec decode."""
        return self._can_draft(req_id, request_state, sampled_ids, None)

    def _can_draft(
        self,
        req_id: str,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
        speculative_config: SpeculativeConfig | None,
    ) -> bool:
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
        try:
            self.validate_draft_sampling([(req_id, request_state)], speculative_config)
        except NotImplementedError:
            return False
        return True

    def draft_eligible_requests(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
        *,
        speculative_config: SpeculativeConfig | None = None,
    ) -> Sequence[tuple[str, RequestState]]:
        """Filter ``ctx`` to requests eligible for drafting this step.

        Shared eligibility filter for block-draft, draft-model and n-gram
        proposers: skip decode rows that did not sample this step, skip
        finished requests or unsupported sampling settings, skip
        intermediate prefill chunks, and de-duplicate prefill rows whose
        ``req_id`` was already admitted through decode.

        Only proposers that can supply draft probabilities pass their
        speculative config. Other proposers keep greedy-only eligibility.

        Callers post-process the returned pairs (e.g. the draft-model
        proposer maps each to its per-step ingest plan and drops rows with
        no newly-committed tokens), but the eligibility decisions live here
        so the proposers cannot drift out of sync.
        """
        eligible: list[tuple[str, RequestState]] = []
        seen: set[str] = set()

        for (req_id, state), sampled_ids in zip(
            decode_reqs, decode_token_ids, strict=True
        ):
            if not sampled_ids:
                continue
            if not self._can_draft(req_id, state, sampled_ids, speculative_config):
                continue
            eligible.append((req_id, state))  # type: ignore[arg-type]
            seen.add(req_id)

        for i, (prefill, result_mode) in enumerate(
            zip(prefill_reqs, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate" or prefill.req_id in seen:
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self._can_draft(
                prefill.req_id, state, (prefill_token_ids[i],), speculative_config
            ):
                continue
            eligible.append((prefill.req_id, state))  # type: ignore[arg-type]

        return eligible

    @staticmethod
    def validate_draft_sampling(
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        speculative_config: SpeculativeConfig | None = None,
    ) -> None:
        for _, request_state in decode_reqs:
            sampling_params = request_state.sampling_params
            if (
                sampling_params.temperature >= GREEDY_TEMPERATURE_EPS
                and speculative_config is not None
                and speculative_config.draft_sample_method == "probabilistic"
                and speculative_config.rejection_sample_method == "standard"
            ):
                if sampling_params.seed is None and not envs.VLLM_METAL_NATIVE_SAMPLING:
                    raise NotImplementedError(
                        "Probabilistic drafting requires an explicit request seed "
                        "or VLLM_METAL_NATIVE_SAMPLING=1."
                    )
                if (
                    sampling_params.num_logprobs is not None
                    or sampling_params.structured_outputs is not None
                ):
                    raise NotImplementedError(
                        "Probabilistic draft verification does not support "
                        "sample logprobs or structured outputs."
                    )
                continue

            unsupported = (
                sampling_params.temperature >= GREEDY_TEMPERATURE_EPS
                or sampling_params.top_k > 0
                or sampling_params.top_p != 1.0
                or sampling_params.frequency_penalty != 0.0
                or sampling_params.presence_penalty != 0.0
                or sampling_params.repetition_penalty != 1.0
                or sampling_params.num_logprobs is not None
                or bool(sampling_params.allowed_token_ids)
                or bool(sampling_params.bad_words_token_ids)
                or bool(sampling_params.logit_bias)
                or request_state.generated_tokens < sampling_params.min_tokens
            )
            if unsupported:
                raise NotImplementedError(
                    "Speculative decode verification on Metal currently "
                    "supports greedy sampling only (temperature=0, no "
                    "penalties, constraints, logprobs, or logit_bias, and "
                    "not before a request reaches min_tokens)."
                )


__all__ = [
    "PagedDecodeSegment",
    "SpeculativeDecodeController",
]
