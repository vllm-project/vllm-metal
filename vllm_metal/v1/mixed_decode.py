# SPDX-License-Identifier: Apache-2.0
"""Admission and synchronization for greedy decode alongside cached prefills."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_metal.attention.runtime.families.gdn import GDN_FAMILY, GDN_STATE_KIND
from vllm_metal.attention.runtime.families.qwen4 import QWEN4_FAMILY
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.sampling_batch import SamplingBatch

if TYPE_CHECKING:
    import mlx.core as mx
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.v1.model_runner import (
        MetalModelRunner,
        PrefillRequest,
        RequestState,
        _ExecutionBatch,
    )

# Amortize one outstanding forward over the final prompt chunks.
_MIXED_DRAIN_CHUNKS = 32


def is_qwen4_text_path(runner: MetalModelRunner) -> bool:
    """Only adapter-free Qwen4 text uses the model probed for selective logits."""
    plan = runner.hybrid_runtime_plan
    return (
        plan is not None
        and plan.family == QWEN4_FAMILY
        and not runner._supports_mm_inputs
        and runner._multimodal_adapter is None
    )


def bounded_qsa_completion(
    ctx: PagedAttentionContext | None, eligible: bool, prefills: list[PrefillRequest]
) -> bool:
    """Report whether a bounded QSA chunk synchronized a completing forward."""
    if ctx is None or ctx.qsa_step_plan is None or not eligible:
        return False
    if not any(prompt.prompt_len is not None for prompt in prefills):
        return False
    return any(
        chunk.evaluate
        for group in ctx.qsa_step_plan.score_batches
        for chunk in group.chunks
    )


def _progressive_keys(runner: MetalModelRunner) -> list[mx.array] | None:
    """Only standard SDPA and GDN key caches support progressive waits."""
    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
    from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime

    runtime = runner._paged_attention_runtime
    if not isinstance(
        runtime, (HybridPagedAttentionRuntime, SDPAPagedAttentionRuntime)
    ):
        return None
    if isinstance(runtime, HybridPagedAttentionRuntime):
        plan = runner.hybrid_runtime_plan
        if plan is None or plan.family != GDN_FAMILY:
            return None
    cache = runtime.kv_cache
    if not isinstance(cache, MetalPagedKVCache) or cache.turboquant:
        return None
    return cache.key_caches if len(cache.key_caches) >= 2 else None


@dataclass(frozen=True, slots=True, kw_only=True)
class MixedDecodePlan:
    """Synchronization for an admitted mixed step. The gate owns rejections."""

    wait_index: int | None = None
    finish_prefill: bool = False

    def marker_after_forward(self, runner: MetalModelRunner) -> mx.array | None:
        """Resolve the planned layer only after forward replaces the KV handles."""
        if self.wait_index is None:
            return None
        keys = _progressive_keys(runner)
        if keys is None or self.wait_index >= len(keys):
            raise RuntimeError("Mixed decode lost KV wait layer during forward")
        return keys[self.wait_index]


def needs_gdn_flush(runner: MetalModelRunner, batch: _ExecutionBatch) -> bool:
    """Check an actual mixed batch after the runner has released old slots."""
    if not runner._decode_pipeline.step_eligible:
        return False
    if not batch.paged_prefill_entries or not batch.paged_decode_reqs:
        return False
    plan = runner.hybrid_runtime_plan
    return plan is not None and plan.family == GDN_FAMILY


def _is_fresh_request(
    runner: MetalModelRunner, step: SchedulerOutput, new: NewRequestData
) -> bool:
    return (
        new.req_id not in runner._request_states
        and new.req_id not in runner._awaiting_readmission
        and new.req_id not in step.scheduled_cached_reqs.req_ids
        and new.num_computed_tokens == 0
        and new.replay_start == 0
    )


def _plain_text_prompt(new: NewRequestData) -> bool:
    # A token mask can mark placeholder IDs, so only admit unmasked prompts.
    return (
        not new.mm_features
        and new.prompt_embeds is None
        and new.prompt_is_token_ids is None
        and new.lora_request is None
        and new.pooling_params is None
    )


def _complete_prompt_fits(step: SchedulerOutput, new: NewRequestData) -> bool:
    return (
        bool(new.prompt_token_ids)
        and new.prompt_len == len(new.prefill_token_ids)
        and step.num_scheduled_tokens.get(new.req_id) == new.prompt_len
    )


def _can_sample_new_prompt(params: SamplingParams | None) -> bool:
    return (
        params is not None
        and params.prompt_logprobs is None
        and params.structured_outputs is None
        and SamplingBatch.params_allow_native_greedy([params], [0])
    )


def _admission_allowed(runner: MetalModelRunner, step: SchedulerOutput) -> bool:
    """At most one complete, new text prompt may join a pending decode."""
    if runner.vllm_config.cache_config.enable_prefix_caching:
        return False
    if not step.scheduled_new_reqs:
        return True
    if len(step.scheduled_new_reqs) != 1 or not runner._decode_pipeline.has_pending:
        return False
    if runner._is_vlm or is_qwen4_text_path(runner):
        return False
    new = step.scheduled_new_reqs[0]
    return (
        _is_fresh_request(runner, step, new)
        and _plain_text_prompt(new)
        and _complete_prompt_fits(step, new)
        and _can_sample_new_prompt(new.sampling_params)
    )


def _plain_cached_request(
    runner: MetalModelRunner, req_id: str, state: RequestState
) -> bool:
    return (
        state.lora_id is None
        and state.pooling_params is None
        and state.mrope_position_delta is None
        and not runner._is_mm_request(req_id)
        and not runner._prompt_logprobs_tracker.wants(req_id)
    )


def _can_sample_prefill(state: RequestState, start: int, count: int) -> bool:
    # Check the eventual sample even on intermediate chunks. Falling back on
    # the last chunk would stall the preceding decode for a whole forward.
    return (
        0 <= start <= len(state.token_ids) - count
        and state.sampling_params is not None
        and SamplingBatch.params_allow_native_greedy(
            [state.sampling_params], [len(state.token_ids) - state.prompt_len]
        )
    )


def _supported_runtime(runner: MetalModelRunner, *, qwen4: bool) -> bool:
    if runner._is_vlm and not qwen4:
        return False
    plan = runner.hybrid_runtime_plan
    if plan is None:
        return True
    if plan.family != GDN_FAMILY and not qwen4:
        return False
    return plan.state_kind(GDN_STATE_KIND) is not None


def _progressive_plan(
    runner: MetalModelRunner, remaining: int
) -> MixedDecodePlan | None:
    chunk = runner.scheduler_config.long_prefill_token_threshold
    if chunk <= 0:
        return None
    keys = _progressive_keys(runner)
    if keys is None:
        return None
    if remaining == 0:
        return MixedDecodePlan(finish_prefill=True)

    # Layers approximate progress because writes can share a backing region.
    window = _MIXED_DRAIN_CHUNKS * chunk
    depth = len(keys) * (window - remaining) // window
    return MixedDecodePlan(wait_index=depth - 1 if depth > 0 else None)


def plan_mixed_decode(
    runner: MetalModelRunner, step: SchedulerOutput, num_decodes: int
) -> MixedDecodePlan | None:
    """Validate a mixed step and plan its wait before request state changes.

    Prefix caching rules out mixed steps. SDPA and GDN require one continuing
    prefill, a positive chunk threshold and a KV layout that supports
    progressive waits. A new prompt has no prior chunks to drain. Qwen4 uses
    QSA instead of progressive waits.
    """
    if not num_decodes or not _admission_allowed(runner, step):
        return None
    qwen4 = is_qwen4_text_path(runner)
    if not _supported_runtime(runner, qwen4=qwen4):
        return None

    cached = step.scheduled_cached_reqs
    if not qwen4 and len(cached.req_ids) != num_decodes + 1:
        return None

    remaining = None
    for idx, req_id in enumerate(cached.req_ids):
        state = runner._request_states[req_id]
        count = step.num_scheduled_tokens[req_id]
        if not _plain_cached_request(runner, req_id, state) or count <= 0:
            return None
        if state.generated_tokens:
            if count != 1:
                return None
            continue
        start = cached.num_computed_tokens[idx]
        if not _can_sample_prefill(state, start, count):
            return None
        if qwen4:
            continue
        # A restart has no prior chunk. Replayed output shifts the final drain
        # beyond the original prompt boundary.
        if start == 0 or len(state.token_ids) != state.prompt_len:
            return None
        remaining = state.prompt_len - start - count

    if qwen4:
        return MixedDecodePlan()
    if remaining is None:
        raise RuntimeError("Mixed decode expected a continuing cached prefill")
    return _progressive_plan(runner, remaining)
