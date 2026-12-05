# SPDX-License-Identifier: Apache-2.0
"""Draft-model speculative decoding proposer for the Metal paged path.

A :class:`DraftModelProposer` drafts with a separate full model
(``method="draft_model"``). Its KV-cache group is registered and sized
alongside the target's groups. The scheduler owns its entire block table,
including speculative lookahead slots reserved by ``num_lookahead_tokens``.
Prefix-cache admission, sharing, eviction, and per-request cache-read rules
therefore apply to the draft cache too.

Lookahead writes may share a partially filled block with committed KV.
Ingest replaces rejected speculative slots with committed KV before
prefix-cache reuse.
K=0 remains eager with prefix caching. Deferred unwritten KV is allowed
only when prefix caching is disabled, so it cannot become a shared cache hit.

**Why every active row ingests, not just drafting-eligible ones.** The
scheduler advances a request's ``num_computed_tokens`` and marks the
draft cache's blocks "cached" based on its own per-step bookkeeping,
trusting that whatever it scheduled, the worker actually computed -- for
*every* registered group, uniformly, every step. But
``SpeculativeDecodeController.draft_eligible_requests`` intentionally
excludes unsupported sampling requests and intermediate prefill chunks from
*drafting*. If those rows also skipped *ingest*, the scheduler would believe
their draft cache blocks hold real KV when they never did, and a later,
unrelated request whose prompt happens to hash-match that prefix could be
handed those blocks as a "cache hit" -- silent data corruption, not just a
missed optimization. So ``propose()`` ingests every decode and prefill row
(chunked or not, greedy or not) to keep the draft cache's physical KV
in sync with the scheduler within the draft model's context limit, and only
*drafts* (produces returned token ids and runs extra lookahead steps) for the
eligible subset. Ingest stops at the draft model's context limit; cached
positions beyond it are never read by this proposer.

Each step: ingest advances every row's committed KV to ``committed_len``,
then ``num_speculative_tokens - 1`` single-token decode steps run for
drafting rows only. Drafts are handed back via ``take_draft_token_ids`` and
verified by the target on the next scheduled decode step.

**Skipping already-valid speculative KV (#482, direction 2).** The
lookahead draft steps write KV for drafts ``d1..d(K-1)`` at positions
``[committed_len, committed_len + K - 1)``. When the next round's committed
tokens match those drafts (greedy acceptance is a prefix, so accepted drafts
keep their identities), that KV is exactly what the ingest would recompute
-- so the ingest skips it (``_speculative_kv_valid_through``), shrinking the
steady-state K+1-token ingest to 2 rows on full acceptance. A position is
skipped only when its committed token equals the recorded drafted token AND
the scheduler's block table still maps the position to the
same physical block the speculative write landed in. The last committed
token is always re-ingested: its logits predict this round's first draft token.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakValueDictionary

import mlx.core as mx
from mlx_lm.utils import load_model as mlx_lm_load_model
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

from vllm_metal import envs
from vllm_metal.attention.context import (
    OffsetCache,
    clear_context,
    prepare_unified,
)
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.metal.constants import PA_WINDOW_MAX_HEAD_SIZE
from vllm_metal.utils import get_model_download_path, resolve_mlx_lm_model_path
from vllm_metal.v1.mlx_lm_paths import mlx_lm_compatible_model_path
from vllm_metal.v1.proposer import (
    _DECODE_INGEST_MAX_TOKENS,
    NoOwnKVProposer,
    validate_scheduler_blocks,
)
from vllm_metal.v1.sampling_batch import (
    GREEDY_TEMPERATURE_EPS,
    native_sampling_key,
    slice_logits_to_vocab,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from vllm.config import ParallelConfig
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_adapter import ModelAdapter
    from vllm_metal.v1.model_runner import (
        MetalModelRunner,
        PrefillRequest,
        RequestState,
    )
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

logger = init_logger(__name__)

# The ingest's head-bound reason, built once: it is read on every propose.
_INGEST_HEAD_MISMATCH = (
    f"the draft head size exceeds the window mode's {PA_WINDOW_MAX_HEAD_SIZE}"
)


@dataclass(frozen=True, slots=True)
class DraftDims:
    num_layers: int
    num_kv_heads: int
    head_dim: int


@dataclass(frozen=True, slots=True)
class _DraftPlan:
    """One request's drafting plan for the current step."""

    req_id: str
    block_ids: list[int]
    committed_len: int
    # Effective start of this step's ingest forward: the position whose KV
    # is not already valid in the draft cache (either never written, or
    # written speculatively last round with a token/block that no longer
    # matches -- see _speculative_kv_valid_through).
    draft_seq_len: int
    ingest_tokens: list[int]
    is_drafting: bool


@dataclass(slots=True)
class _SampledDraftRow:
    """One sampled request's proposal in the current drafting round."""

    req_id: str
    state: RequestState
    step_logits: list[mx.array] = field(default_factory=list)
    logits: mx.array = field(init=False, repr=False)
    draft_token_ids: tuple[int, ...] = field(init=False, repr=False)


# Splitting the backbone and output head has no measurable advantage for tiny
# projections; the gather and extra dispatch can cost as much as the rows it
# removes. Start selecting once the packed ingest reaches one full decode
# window, where the avoided vocabulary projection is material.
_SELECTIVE_LOGITS_MIN_ROWS = 16


class DraftModelProposer(NoOwnKVProposer):
    """:class:`vllm_metal.v1.proposer.MetalProposer` backed by a separate model."""

    def __init__(
        self,
        *,
        model: Any,
        block_size: int,
        max_model_len: int,
        vocab_size: int,
        num_layers: int,
        controller: SpeculativeDecodeController,
        extract_logits: Callable[[Any], mx.array],
        min_speculative_tokens: int = 1,
        model_adapter: ModelAdapter | None = None,
        selective_logits_supported: bool = False,
        merge_ingest_windows: bool = False,
        allow_deferred_zero_k_ingest: bool = False,
        spec_config: SpeculativeConfig | None = None,
    ) -> None:
        self._model = model
        self._block_size = block_size
        self._max_model_len = max_model_len
        self._vocab_size = vocab_size
        self._min_speculative_tokens = min_speculative_tokens
        # RequestState survives preemption, but a reused ID gets a new state.
        # Weak references also release completed requests when a cleanup-only
        # scheduler step finishes them without calling propose().
        self._context_limit_logged: WeakValueDictionary[str, RequestState] = (
            WeakValueDictionary()
        )
        self._num_context_limit_fallback_requests = 0
        self._controller = controller
        self._extract_logits = extract_logits
        self._model_adapter = model_adapter
        self._selective_logits_supported = selective_logits_supported
        self._allow_deferred_zero_k_ingest = allow_deferred_zero_k_ingest
        self._spec_config = spec_config
        # Raw logits by draft position, paired with the proposal the scheduler sees.
        self._draft_logits_by_req: dict[str, tuple[tuple[int, ...], mx.array]] = {}
        # Structural half of the ingest window gate (see `build`); the
        # operator half (VLLM_METAL_SPEC_VERIFY_WINDOW) is read per call
        # like the runner's `merge_verify_windows` property.  The same
        # env governs the target's verify layout and this ingest layout;
        # each side still applies its own structural gate, so an
        # ineligible target does not block an eligible draft (or vice
        # versa).
        self._merge_ingest_windows = merge_ingest_windows
        # Resolve once during drafter construction so invalid values fail before serving.
        self._ingest_chunk = envs.VLLM_METAL_SPEC_INGEST_CHUNK
        # Stateless RoPE/mask shims for the draft forward (one per layer). The
        # real per-request offsets come from the paged context, so these carry
        # no state — allocate once and reuse across steps, not per propose().
        self._offset_caches = [OffsetCache(0) for _ in range(num_layers)]
        # Committed positions actually written into the draft cache, per
        # request. Self-tracked so it only advances when we actually ran a
        # forward pass; seeded from the scheduler's cache-hit boundary the
        # first time a request is seen (see _make_decode_plan), so a
        # resubmitted/shared prefix skips re-ingest (#482).
        self._draft_seq_lens: dict[str, int] = {}
        # Speculative KV written by past lookahead draft steps, per request:
        # position -> (block_id, drafted token). Lets the next round's ingest
        # skip re-ingesting accepted drafts whose KV the lookahead already
        # wrote (#482 direction 2). Entries are replaced wholesale each time
        # a request drafts, and survive non-drafting rounds in between --
        # each position is re-validated against the current committed tokens
        # and block table before use, so staleness can only cost performance,
        # never correctness.
        self._spec_kv_writes: dict[str, dict[int, tuple[int, int]]] = {}
        # Scheduler-owned KV-cache group for committed tokens and lookahead.
        # Unknown at construction time -- the engine decides kv_cache_config
        # after weights load -- so bind_paged_cache() sets both once the
        # shared storage exists.
        self._scheduler_group_index: int | None = None
        self._dims: DraftDims | None = None
        self._draft_model_name: str | None = None

    # -- construction --------------------------------------------------------

    @classmethod
    def build(
        cls,
        *,
        speculative_config: SpeculativeConfig,
        parallel_config: ParallelConfig,
        controller: SpeculativeDecodeController,
        model_adapter: ModelAdapter,
        max_model_len: int,
        vocab_size: int,
        max_num_seqs: int,
        block_size: int,
        allow_deferred_zero_k_ingest: bool,
    ) -> DraftModelProposer:
        """Load draft weights without binding the paged cache."""
        model, dims = _load_draft_model(speculative_config, parallel_config)
        # The capability probe uses isolated native caches and must run before
        # patch_model() installs attention wrappers that require a paged
        # context. Unsupported model heads retain the full-logits fallback.
        selective_logits_supported = model_adapter.supports_selective_logits(model)
        min_speculative_tokens = speculative_config.num_speculative_tokens
        schedule = speculative_config.num_speculative_tokens_per_batch_size
        if schedule:
            widths = build_dynamic_sd_schedule_lookup(
                schedule, max_num_seqs, speculative_config.num_speculative_tokens
            )
            min_speculative_tokens = min((k for k in widths[1:] if k > 0), default=0)
        proposer = cls(
            model=model,
            block_size=block_size,
            max_model_len=max_model_len,
            vocab_size=vocab_size,
            num_layers=dims.num_layers,
            controller=controller,
            min_speculative_tokens=min_speculative_tokens,
            extract_logits=model_adapter.extract_logits,
            model_adapter=model_adapter,
            selective_logits_supported=selective_logits_supported,
            # Mirror of the runner's `merge_verify_windows` structural
            # conditions, reduced to what can arise here: this proposer
            # patches drafts through `SDPAPagedAttentionRuntime`, so the
            # runner's MLA-native-decode and GDN-pure-decode arms are
            # vacuous, and `_load_draft_model` resolves one uniform
            # head_dim.  Only the decode kernel's head bound remains.
            merge_ingest_windows=dims.head_dim <= PA_WINDOW_MAX_HEAD_SIZE,
            allow_deferred_zero_k_ingest=allow_deferred_zero_k_ingest,
            spec_config=speculative_config,
        )
        proposer._dims = dims
        proposer._draft_model_name = speculative_config.draft_model_config.model
        logger.info(
            "Draft model weights loaded for speculative decoding: %s "
            "(layers=%d, kv_heads=%d, head_dim=%d, selective_logits=%s)",
            proposer._draft_model_name,
            dims.num_layers,
            dims.num_kv_heads,
            dims.head_dim,
            selective_logits_supported,
        )
        mismatch = proposer._ingest_window_mismatch()
        if mismatch is None:
            logger.info(
                "Metal: draft-model committed-token ingest uses the window layout"
            )
        else:
            logger.info(
                "Metal: draft-model committed-token ingest uses the expanded "
                "per-token layout (%s)",
                mismatch,
            )
        return proposer

    def bind_paged_cache(
        self,
        *,
        storage: KVCacheStorage,
        kv_cache_config: KVCacheConfig,
        dtype: mx.Dtype,
        target_max_model_len: int,
    ) -> None:
        """Bind the draft KV views from the target's shared storage.

        The ``draft_layers.*`` group that ``ModelCachePolicy._draft_layer_specs``
        registered lives in the same vLLM allocation as the target's layers;
        this resolves its views, group index, and block size, and patches the
        draft model's attention. Weights stay put.
        """
        dims = self._dims
        if dims is None:
            raise RuntimeError(
                "DraftModelProposer.bind_paged_cache() requires build() first"
            )
        layer_names = tuple(
            f"draft_layers.{layer_idx}.self_attn"
            for layer_idx in range(dims.num_layers)
        )
        backend = SDPAPagedAttentionRuntime(block_size=self._block_size, dtype=dtype)
        backend.initialize_from_config(kv_cache_config, layer_names, storage=storage)
        group_indices = backend.kv_scheduler_group_indices()
        if len(group_indices) != 1:
            raise NotImplementedError(
                "draft-model speculative decoding requires all draft layers "
                "to share one scheduler KV cache group"
            )
        self._scheduler_group_index = group_indices[0]
        self._block_size = backend.kv_group_block_sizes()[0]
        # The engine may auto-fit the target limit after memory profiling.
        self._max_model_len = min(self._max_model_len, target_max_model_len)
        n_patched = backend.patch_model(self._model)
        logger.info(
            "Draft model KV bound to shared storage: %s "
            "(layers=%d, kv_heads=%d, head_dim=%d, patched=%d, "
            "scheduler_group=%d, selective_logits=%s)",
            self._draft_model_name,
            dims.num_layers,
            dims.num_kv_heads,
            dims.head_dim,
            n_patched,
            self._scheduler_group_index,
            self._selective_logits_supported,
        )

    def _ingest_window_mismatch(self) -> str | None:
        """Why committed-token ingest stays expanded, or ``None`` when it merges.

        The same switch as the target's verify windows, read per call; the
        structural half is the head bound resolved in ``build``.
        """
        if not envs.VLLM_METAL_SPEC_VERIFY_WINDOW:
            return "VLLM_METAL_SPEC_VERIFY_WINDOW is off"
        if not self._merge_ingest_windows:
            return _INGEST_HEAD_MISMATCH
        return None

    def get_stats(self) -> dict[str, int]:
        """Snapshot cumulative request fallbacks and the effective draft limits."""
        return {
            "num_context_limit_fallback_requests": (
                self._num_context_limit_fallback_requests
            ),
            "min_draft_tokens": self._min_speculative_tokens,
            "max_model_len": self._max_model_len,
        }

    # -- MetalProposer protocol ---------------------------------------------

    def needs_target_hidden_states(
        self,
        decode_segments: Any,
        *,
        has_final_prefill: bool,
    ) -> bool:
        # A standalone draft model consumes only token ids; it never reads the
        # target's hidden states (mirrors upstream pass_hidden_states_to_model=False).
        return False

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Include a cacheless draft forward in the measured peak.

        Must run before ``bind_paged_cache``: patched attention wrappers
        require a paged context that does not exist at profile time.
        """
        warmup = tokens
        if tokens.shape[1] > self._max_model_len:
            warmup = tokens[:, : self._max_model_len]
        num_tokens = int(warmup.shape[1])
        indices = None
        if (
            self._selective_logits_supported
            and num_tokens >= _SELECTIVE_LOGITS_MIN_ROWS
        ):
            num_logits = min(num_tokens, runner.scheduler_config.max_num_seqs)
            if num_logits < num_tokens:
                indices = mx.arange(
                    num_tokens - num_logits,
                    num_tokens,
                    dtype=mx.int32,
                )
        if indices is not None:
            assert self._model_adapter is not None
            logits = self._model_adapter.target_forward(
                self._model,
                warmup,
                cache=None,
                logits_indices=indices,
            ).logits
        else:
            logits = self._extract_logits(self._model(warmup, cache=None))
        mx.eval(logits)

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        num_speculative_tokens = ctx.num_speculative_tokens
        if self._scheduler_group_index is None:
            raise RuntimeError(
                "DraftModelProposer.propose() called before "
                "bind_paged_cache() -- initialize_kv_cache() must run "
                "before the first speculative decode step"
            )

        for req_id in ctx.finished_req_ids:
            self._context_limit_logged.pop(req_id, None)
            self._draft_logits_by_req.pop(req_id, None)
        if self._draft_logits_by_req:
            # The scheduler consumed or discarded old proposals for scheduled rows.
            for req_id, _ in ctx.decode_reqs:
                self._draft_logits_by_req.pop(req_id, None)
        self._prune_finished(ctx.request_states)
        if num_speculative_tokens <= 0 and self._allow_deferred_zero_k_ingest:
            # Remember where lazy K=0 catch-up must start without running MLX.
            # The speculative-write ledger is retained and validated before
            # any later reuse. Block ownership remains with the scheduler.
            for req_id, state in ctx.decode_reqs:
                self._draft_seq_lens.setdefault(req_id, state.num_computed_tokens)
            for prefill in ctx.prefill_reqs:
                self._draft_seq_lens.setdefault(prefill.req_id, prefill.start_pos)

            return None

        plans = self._collect_draft_plans(ctx, num_speculative_tokens)
        if not plans:
            return None

        # Ingest every active row.
        first_logits = self._ingest_and_draft_first(plans, self._offset_caches)

        # The draft cache now holds KV through committed_len for every
        # row that ingested this step, drafting or not.
        for plan in plans:
            self._draft_seq_lens[plan.req_id] = plan.committed_len

        drafting_plan_indices = [i for i, plan in enumerate(plans) if plan.is_drafting]
        if not drafting_plan_indices:
            return None

        drafting_plans = [plans[i] for i in drafting_plan_indices]
        drafting_indices = mx.array(drafting_plan_indices, dtype=mx.int32)
        first_logits = slice_logits_to_vocab(first_logits, self._vocab_size)
        sampled_rows = self._probabilistic_draft_rows(
            drafting_plans, ctx.request_states
        )

        # Step 1: select the first draft token from the final ingest logits.
        if sampled_rows:
            first_logits = mx.take(first_logits, drafting_indices, axis=0)
            first_tokens = self._sample_draft_tokens(
                first_logits, sampled_rows, draft_index=0
            )
        else:
            first_tokens = mx.take(
                mx.argmax(first_logits, axis=-1), drafting_indices, axis=0
            )

        draft_cols = [first_tokens]
        # Steps 2..K: single-token decode per drafting row.
        for draft_index in range(1, num_speculative_tokens):
            logits = self._draft_step(
                drafting_plans, draft_cols[-1], draft_index, self._offset_caches
            )
            logits = slice_logits_to_vocab(logits, self._vocab_size)

            draft_cols.append(
                self._sample_draft_tokens(logits, sampled_rows, draft_index=draft_index)
            )

        drafts = mx.stack(draft_cols, axis=1)  # [num_drafting, K]
        for sampled_row in sampled_rows.values():
            step_logits = sampled_row.step_logits
            if num_speculative_tokens == 1:
                # A singleton stack preserves the row's view into the batch buffer.
                # An array index makes take copy the row into its own buffer.
                sampled_row.logits = mx.take(
                    step_logits[0][None], mx.array([0], dtype=mx.int32), axis=0
                )
            else:
                sampled_row.logits = mx.stack(step_logits)
        mx.eval(drafts, *(sampled_row.logits for sampled_row in sampled_rows.values()))

        rows = cast(list[list[int]], drafts.tolist())
        # Pair sampled token IDs with their logits by draft row index, then
        # cache the proposal by request ID for the next verification step.
        for row_index, sampled_row in sampled_rows.items():
            sampled_row.draft_token_ids = tuple(rows[row_index])
            self._draft_logits_by_req[sampled_row.req_id] = (
                sampled_row.draft_token_ids,
                sampled_row.logits,
            )

        # Record the speculative KV this round's lookahead steps wrote, for
        # next round's ingest skip (see module docstring). Draft step i fed
        # row[i-1] at position committed_len + i - 1 for i in 1..K-1, writing
        # its KV there; the K-th draft's KV is never written (no step feeds
        # it before verification).
        for plan, row in zip(drafting_plans, rows, strict=True):
            writes: dict[int, tuple[int, int]] = {}
            for i in range(num_speculative_tokens - 1):
                position = plan.committed_len + i
                writes[position] = (
                    plan.block_ids[position // self._block_size],
                    int(row[i]),
                )
            self._spec_kv_writes[plan.req_id] = writes

        return DraftTokenIds(
            req_ids=[plan.req_id for plan in drafting_plans],
            draft_token_ids=[[int(token) for token in row] for row in rows],
        )

    def draft_probs_for(
        self, segment: PagedDecodeSegment, *, temperature: float = 1.0
    ) -> mx.array:
        """Return FP32 probabilities in [scheduled_drafts, vocab_size] order."""
        cached = self._draft_logits_by_req.get(segment.req_id)
        if cached is None:
            raise ValueError(f"Missing draft logits for request {segment.req_id!r}.")
        tokens, logits = cached

        width = len(segment.draft_token_ids)
        if tokens[:width] != segment.draft_token_ids:
            raise ValueError(
                f"Scheduled drafts for {segment.req_id!r} differ from the proposal."
            )

        return mx.softmax(logits[:width].astype(mx.float32) / temperature, axis=-1)

    def release_requests(self, req_ids: set[str]) -> None:
        # Invalidate KV for recompute without repeating the context-cap log.
        # Finished IDs and pruning reset that diagnostic separately.
        for req_id in req_ids:
            self._draft_seq_lens.pop(req_id, None)
            self._spec_kv_writes.pop(req_id, None)
            self._draft_logits_by_req.pop(req_id, None)

    # -- internals -----------------------------------------------------------

    def _prune_finished(self, request_states: Mapping[str, RequestState]) -> None:
        for req_id in set(self._context_limit_logged).difference(request_states):
            self._context_limit_logged.pop(req_id, None)
        for req_id in list(self._draft_seq_lens.keys()):
            if req_id not in request_states:
                del self._draft_seq_lens[req_id]
        for req_id in list(self._spec_kv_writes.keys()):
            if req_id not in request_states:
                del self._spec_kv_writes[req_id]
        for req_id in self._draft_logits_by_req.keys() - request_states.keys():
            del self._draft_logits_by_req[req_id]

    def _collect_draft_plans(
        self, ctx: ProposeContext, num_speculative_tokens: int
    ) -> list[_DraftPlan]:
        # Ingest runs for every active row, including requests that cannot draft.
        drafting_req_ids: set[str] = set()
        for req_id, state in self._controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
            speculative_config=self._spec_config,
        ):
            if num_speculative_tokens <= 0:
                continue
            # Apply upstream's input-fit bound per request: K positions beyond
            # the target's computed suffix (the final token was just sampled).
            input_len = len(state.token_ids) - 1
            if input_len + num_speculative_tokens <= self._max_model_len:
                drafting_req_ids.add(req_id)
            elif (
                self._min_speculative_tokens > 0
                and input_len + self._min_speculative_tokens > self._max_model_len
                and self._context_limit_logged.get(req_id) is not state
            ):
                # A smaller dynamic K may still fit after a temporary skip.
                # Report only when no configured positive width can fit again.
                logger.info(
                    "Draft-model context limit reached for request %r: "
                    "input_tokens=%d, min_draft_tokens=%d, max_model_len=%d. "
                    "Continuing with target-only decoding.",
                    req_id,
                    input_len,
                    self._min_speculative_tokens,
                    self._max_model_len,
                )
                self._context_limit_logged[req_id] = state
                self._num_context_limit_fallback_requests += 1
        plans: list[_DraftPlan] = []
        for req_id, state in ctx.decode_reqs:
            plan = self._make_decode_plan(
                req_id, state, num_speculative_tokens, drafting_req_ids
            )
            if plan is not None:
                plans.append(plan)

        seen = {plan.req_id for plan in plans}
        for prefill_index, (prefill, result_mode) in enumerate(
            zip(ctx.prefill_reqs, ctx.prefill_result_modes, strict=True)
        ):
            if prefill.req_id in seen:
                continue
            seen.add(prefill.req_id)
            if prefill.req_id in drafting_req_ids:
                # Target prefill already committed its first output token.
                # Ingest it so the first draft predicts the following token.
                prefill = prefill._replace(
                    token_ids=[*prefill.token_ids, ctx.prefill_token_ids[prefill_index]]
                )
            plan = self._make_prefill_plan(
                prefill, result_mode, num_speculative_tokens, drafting_req_ids
            )
            if plan is not None:
                plans.append(plan)
        return plans

    def _make_decode_plan(
        self,
        req_id: str,
        state: RequestState,
        num_speculative_tokens: int,
        drafting_req_ids: set[str],
    ) -> _DraftPlan | None:
        # state.token_ids already reflects this step's sampled token(s) by
        # the time propose() runs (mirrors the runner's own decode-state
        # update), so this is valid for decode -- unlike prefill, where
        # token_ids is pre-populated with the whole future prompt and
        # committed_len must come from the scheduled chunk instead (see
        # _make_prefill_plan).
        committed_len = min(len(state.token_ids), self._max_model_len)
        draft_seq_len = self._draft_seq_lens.setdefault(
            req_id, state.num_computed_tokens
        )
        if draft_seq_len >= committed_len:
            # No newly committed tokens to ingest (should not happen for an
            # accepted decode step); skip rather than emit an empty forward.
            return None
        is_drafting = req_id in drafting_req_ids
        assert self._scheduler_group_index is not None
        scheduler_block_ids = state.block_ids[self._scheduler_group_index]
        # Skip the leading accepted drafts whose KV the previous round's
        # lookahead steps already wrote (#482 direction 2); the walk stops at
        # the first position whose recorded token or block no longer matches
        # what is now committed. Capped one short of committed_len: the last
        # committed token's row must still run (its logits predict this
        # round's first draft token), so the ingest is never empty.
        draft_seq_len = min(
            self._speculative_kv_valid_through(
                req_id,
                state.token_ids,
                scheduler_block_ids,
                draft_seq_len,
                committed_len,
            ),
            committed_len - 1,
        )
        validate_scheduler_blocks(
            req_id,
            scheduler_block_ids,
            self._block_size,
            total_positions=committed_len
            + (max(num_speculative_tokens - 1, 0) if is_drafting else 0),
        )
        return _DraftPlan(
            req_id=req_id,
            block_ids=scheduler_block_ids,
            committed_len=committed_len,
            draft_seq_len=draft_seq_len,
            ingest_tokens=list(state.token_ids[draft_seq_len:committed_len]),
            is_drafting=is_drafting,
        )

    def _select_prefill_ingest_tokens(
        self,
        prefill: PrefillRequest,
        draft_seq_len: int,
        committed_len: int,
    ) -> list[int]:
        """Select the contiguous prefill range missing from the draft KV."""
        if draft_seq_len < prefill.start_pos:
            # K may have been zero for earlier prefill chunks. The packed
            # continuation carries the full original prompt, allowing
            # reconstruction before this chunk. Slice only through
            # committed_len because the full prompt may also contain future,
            # unscheduled prompt tokens.
            full_prompt_token_ids = prefill.full_prompt_token_ids
            if full_prompt_token_ids is None:
                raise RuntimeError(
                    "Cannot catch up deferred draft KV for request "
                    f"{prefill.req_id!r}: valid boundary {draft_seq_len} "
                    f"precedes prefill start {prefill.start_pos}, but "
                    "full_prompt_token_ids is missing"
                )
            catch_up_token_ids = list(full_prompt_token_ids)
            if committed_len > len(catch_up_token_ids):
                # A final prefill plan includes the target's just-sampled
                # output token after the prompt chunk (#721). Preserve it when
                # rebuilding an ingest range that starts in an older chunk.
                current_chunk_offset = len(catch_up_token_ids) - prefill.start_pos
                catch_up_token_ids.extend(prefill.token_ids[current_chunk_offset:])
            ingest_tokens = catch_up_token_ids[draft_seq_len:committed_len]
        else:
            chunk_offset = draft_seq_len - prefill.start_pos
            chunk_end = committed_len - prefill.start_pos
            ingest_tokens = list(prefill.token_ids[chunk_offset:chunk_end])

        expected_ingest_len = committed_len - draft_seq_len
        if len(ingest_tokens) != expected_ingest_len:
            raise RuntimeError(
                "Cannot catch up deferred draft KV for request "
                f"{prefill.req_id!r}: expected {expected_ingest_len} tokens "
                f"from position {draft_seq_len} through {committed_len}, got "
                f"{len(ingest_tokens)}"
            )
        return ingest_tokens

    def _make_prefill_plan(
        self,
        prefill: PrefillRequest,
        result_mode: str,
        num_speculative_tokens: int,
        drafting_req_ids: set[str],
    ) -> _DraftPlan | None:
        ingest_tokens = prefill.token_ids[
            : max(0, self._max_model_len - prefill.start_pos)
        ]
        if not ingest_tokens:
            return None
        req_id = prefill.req_id
        committed_len = prefill.start_pos + len(ingest_tokens)
        draft_seq_len = self._draft_seq_lens.setdefault(req_id, prefill.start_pos)

        if draft_seq_len >= committed_len:
            return None
        ingest_tokens = self._select_prefill_ingest_tokens(
            prefill, draft_seq_len, committed_len
        )

        is_drafting = result_mode != "intermediate" and req_id in drafting_req_ids
        assert self._scheduler_group_index is not None
        # The ingest includes the target's sampled token. Producing K drafts
        # then feeds only K-1 more tokens through the draft model.
        block_ids = prefill.block_ids[self._scheduler_group_index]
        validate_scheduler_blocks(
            req_id,
            block_ids,
            self._block_size,
            total_positions=committed_len
            + (max(num_speculative_tokens - 1, 0) if is_drafting else 0),
        )
        plan = _DraftPlan(
            req_id=req_id,
            block_ids=block_ids,
            committed_len=committed_len,
            draft_seq_len=draft_seq_len,
            ingest_tokens=ingest_tokens,
            is_drafting=is_drafting,
        )
        return plan

    def _speculative_kv_valid_through(
        self,
        req_id: str,
        token_ids: list[int],
        scheduler_block_ids: list[int],
        draft_seq_len: int,
        committed_len: int,
    ) -> int:
        """First position in ``[draft_seq_len, committed_len)`` whose committed
        KV is not already valid in the draft cache.

        Consults the speculative-write ledger from the last round that
        drafted this request. A position is skippable only when its committed
        token equals the recorded drafted token AND the position still maps
        to the same scheduler-owned committed block the speculative write
        landed in; anything else (rejected draft, re-allocated block table,
        no ledger) stops the walk, because the
        ingest forward must be one contiguous range of positions whose KV is
        valid up to its start.
        """
        writes = self._spec_kv_writes.get(req_id)
        if not writes:
            return draft_seq_len
        position = draft_seq_len
        while position < committed_len:
            write = writes.get(position)
            if write is None:
                break
            block_id, drafted_token = write
            block_index = position // self._block_size
            if (
                block_index >= len(scheduler_block_ids)
                or scheduler_block_ids[block_index] != block_id
                or token_ids[position] != drafted_token
            ):
                break
            position += 1
        return position

    def _ingest_and_draft_first(
        self, plans: list[_DraftPlan], offset_caches: list[OffsetCache]
    ) -> mx.array:
        # The steady-state ingest (K+1 committed tokens per accepted round)
        # rides the decode path as one single-query segment per token — the
        # same shape the target's verify rows use. Submitting it as a prefill
        # segment routes the whole forward to the tiled prefill kernel, which
        # reads the entire context regardless of query size: ~70 ms vs ~11 ms
        # per pass at an 8k prefix (#482, Problem 2). Large ingests (the
        # first-propose catch-up) stay on the tiled path, where it wins.
        if max(len(plan.ingest_tokens) for plan in plans) <= _DECODE_INGEST_MAX_TOKENS:
            packed: list[int] = []
            last_rows: list[int] = []
            for plan in plans:
                packed.extend(plan.ingest_tokens)
                last_rows.append(len(packed) - 1)
            input_ids = mx.array([packed], dtype=mx.int32)
            decode_specs = [
                (plan.block_ids, plan.draft_seq_len, len(plan.ingest_tokens))
                for plan in plans
            ]
            # Same opt-in as the target's verify path (#534): when the
            # operator sets VLLM_METAL_SPEC_VERIFY_WINDOW and the draft
            # fits the window kernel, keep each plan's ingest as ONE
            # merged segment so K/V block loads are shared across its
            # rows; otherwise the expanded per-token layout below is
            # bit-for-bit the pre-window behavior.
            prepare_unified(
                decode_specs,
                [],
                self._block_size,
                merge_verify_windows=self._ingest_window_mismatch() is None,
            )
            try:
                last = self._project_ingest_rows(
                    input_ids,
                    offset_caches,
                    last_rows,
                )
            finally:
                clear_context()

            return last

        # Cold ingest: a fresh prefix re-ingests the whole prompt into the
        # draft cache in one tiled prefill forward, stalling the engine for
        # the full prompt length (#482, direction 3). Run it in chunks so
        # each dispatch is bounded (default 1024 tokens, ~2 ms of draft-model
        # work) and the logits peak allocation scales with the chunk, not the
        # prompt. The chunk start maps to draft position
        # ``draft_seq_len + start``, and the final row of each plan's last
        # chunk is the last ingested token, whose logits predict the plan's
        # first draft token — identical to the single-forward path.
        max_len = max(len(plan.ingest_tokens) for plan in plans)
        chunk_size = self._ingest_chunk
        if chunk_size <= 0:
            chunk_size = max_len  # "0" restores the single-forward behavior
        final_rows: dict[int, mx.array] = {}
        for start in range(0, max_len, chunk_size):
            round_packed: list[int] = []
            prefill_specs: list[tuple[list[int], int, int]] = []
            final_row_indices: list[tuple[int, int]] = []
            for plan_index, plan in enumerate(plans):
                ingest_len = len(plan.ingest_tokens)
                end = min(start + chunk_size, ingest_len)
                if end <= start:
                    continue
                round_packed.extend(plan.ingest_tokens[start:end])
                prefill_specs.append(
                    (plan.block_ids, end - start, plan.draft_seq_len + start)
                )
                final_row_indices.append((plan_index, len(round_packed) - 1))
            input_ids = mx.array([round_packed], dtype=mx.int32)
            prepare_unified([], prefill_specs, self._block_size)
            try:
                selected = self._project_ingest_rows(
                    input_ids,
                    offset_caches,
                    [row for _, row in final_row_indices],
                )
            finally:
                clear_context()
            for selected_index, (plan_index, _) in enumerate(final_row_indices):
                final_rows[plan_index] = selected[selected_index]

        return mx.stack(
            [final_rows[plan_index] for plan_index in range(len(plans))], axis=0
        )

    def _project_ingest_rows(
        self,
        input_ids: mx.array,
        offset_caches: list[OffsetCache],
        row_indices: list[int],
    ) -> mx.array:
        """Return logits only for ingest rows that predict draft tokens."""
        indices = mx.array(row_indices, dtype=mx.int32)
        if (
            self._selective_logits_supported
            and input_ids.shape[1] >= _SELECTIVE_LOGITS_MIN_ROWS
            and len(row_indices) < input_ids.shape[1]
        ):
            assert self._model_adapter is not None
            output = self._model_adapter.target_forward(
                self._model,
                input_ids,
                cache=offset_caches,
                logits_indices=indices,
            )
            return output.logits[0]

        logits = self._extract_logits(self._model(input_ids, cache=offset_caches))
        return mx.take(logits[0], indices, axis=0)

    def _probabilistic_draft_rows(
        self,
        drafting_plans: Sequence[_DraftPlan],
        request_states: Mapping[str, RequestState],
    ) -> dict[int, _SampledDraftRow]:
        """Create temporary records for sampled draft rows."""
        spec = self._spec_config
        if (
            spec is None
            or spec.draft_sample_method != "probabilistic"
            or spec.rejection_sample_method != "standard"
        ):
            return {}

        sampled_rows: dict[int, _SampledDraftRow] = {}
        for row_index, plan in enumerate(drafting_plans):
            state = request_states[plan.req_id]
            if state.sampling_params.temperature >= GREEDY_TEMPERATURE_EPS:
                sampled_rows[row_index] = _SampledDraftRow(plan.req_id, state)
        return sampled_rows

    @staticmethod
    def _sample_draft_tokens(
        logits: mx.array,
        sampled_rows: Mapping[int, _SampledDraftRow],
        *,
        draft_index: int,
    ) -> mx.array:
        """Select one draft token per row, using batched argmax for greedy batches."""
        if not sampled_rows:
            return mx.argmax(logits, axis=-1)

        tokens = []
        for row_index, row in enumerate(logits):
            sampled_row = sampled_rows.get(row_index)
            if sampled_row is None:
                tokens.append(mx.argmax(row, axis=-1))
                continue
            state = sampled_row.state
            params = state.sampling_params
            key = (
                native_sampling_key(
                    params.seed, state.generated_tokens + draft_index, domain="draft"
                )
                if params.seed is not None
                else None
            )
            # Categorical sampling applies softmax to the same scaled logits
            # used by draft_probs_for() to recover q.
            token = mx.random.categorical(
                row.astype(mx.float32) / params.temperature, key=key
            )
            sampled_row.step_logits.append(row)
            tokens.append(token)
        return mx.stack(tokens)

    def _draft_step(
        self,
        plans: list[_DraftPlan],
        prev_tokens: mx.array,
        draft_index: int,
        offset_caches: list[OffsetCache],
    ) -> mx.array:
        # prev_tokens[i] sits at position committed_len_i + (draft_index - 1).
        decode_specs = [
            (plan.block_ids, plan.committed_len + draft_index - 1, 1) for plan in plans
        ]
        input_ids = prev_tokens[None, :].astype(mx.int32)

        prepare_unified(decode_specs, [], self._block_size)
        try:
            logits = self._extract_logits(self._model(input_ids, cache=offset_caches))
        finally:
            clear_context()

        return logits[0]


def resolve_draft_dims(
    speculative_config: SpeculativeConfig,
    parallel_config: ParallelConfig,
) -> DraftDims:
    """Resolve the draft model's cache shape from its HF config alone.

    Config-only and weight-free, so this can run early in the runner
    lifecycle (before ``determine_available_memory()``/``get_kv_cache_spec()``)
    to size a scheduler-visible KV-cache group for the draft model, well
    before its MLX weights are actually loaded in ``DraftModelProposer.build``.

    Delegates to ``ModelConfig``'s own accessors rather than re-deriving GQA
    head-count and head-size fallbacks from raw ``hf_config`` fields --
    ``get_head_size()``/``get_num_kv_heads()`` already handle those (and the
    MLA-becomes-MQA case).

    Raises :class:`NotImplementedError` if the draft model uses sliding-window
    or hybrid attention.  ``_draft_layer_specs`` unconditionally emits
    ``FullAttentionSpec`` for every draft layer, so a sliding-window draft
    would silently get the wrong spec and corrupt KV cache sizing.
    """
    draft_model_config = speculative_config.draft_model_config
    if draft_model_config is None:
        raise ValueError(
            "draft_model speculative decoding requires a draft_model_config"
        )
    _require_full_attention_draft(draft_model_config)
    return DraftDims(
        num_layers=draft_model_config.get_total_num_hidden_layers(),
        num_kv_heads=draft_model_config.get_num_kv_heads(parallel_config),
        head_dim=draft_model_config.get_head_size(),
    )


def _require_full_attention_draft(draft_model_config: Any) -> None:
    """Reject draft models that are not plain full-attention transformers.

    The scheduler-managed draft KV cache (``_draft_layer_specs``) registers
    every draft layer as a ``FullAttentionSpec``.  A draft model whose HF
    config declares sliding-window attention or mixed layer types (e.g.
    Gemma4's ``sliding_attention`` / ``full_attention`` hybrid) would be
    silently misrepresented, leading to incorrect KV cache sizing and
    potential data corruption.  Fail fast instead.
    """
    # 1) Global or per-model sliding window
    sliding_window = draft_model_config.get_sliding_window()
    if sliding_window is not None:
        raise NotImplementedError(
            f"Draft model has sliding_window={sliding_window}, but the "
            "draft KV cache only supports full-attention transformers. "
            "Sliding-window draft models are not supported."
        )
    # 2) Hybrid layer types (e.g. Gemma4 sliding_attention + full_attention)
    hf_text_config = getattr(draft_model_config, "hf_text_config", None)
    layer_types = (
        getattr(hf_text_config, "layer_types", None) if hf_text_config else None
    )
    if layer_types is not None:
        non_full = [lt for lt in layer_types if lt != "full_attention"]
        if non_full:
            raise NotImplementedError(
                f"Draft model has non-full-attention layer types "
                f"{set(non_full)}, but the draft KV cache only supports "
                "plain full-attention transformers."
            )


def _load_draft_model(
    speculative_config: SpeculativeConfig,
    parallel_config: ParallelConfig,
) -> tuple[Any, DraftDims]:
    dims = resolve_draft_dims(speculative_config, parallel_config)
    draft_model_config = speculative_config.draft_model_config
    assert draft_model_config is not None  # resolve_draft_dims already checked

    # Its own instance (patched to its own draft KV cache, so it must not alias
    # the target). AWQ / variable-head-dim drafts aren't handled here yet
    # (canonical loader: ModelLifecycle._load_generation_model).
    model_path = get_model_download_path(
        draft_model_config.model, revision=draft_model_config.revision
    )
    with mlx_lm_compatible_model_path(model_path) as compatible_path:
        resolved_path = resolve_mlx_lm_model_path(
            str(compatible_path), revision=draft_model_config.revision
        )
        model, _ = mlx_lm_load_model(resolved_path)

    return model, dims
