# SPDX-License-Identifier: Apache-2.0
"""Tests for the draft-model proposer's scheduler-owned block tables.

A stub draft model returns logits of the right shape, so ingest, drafting,
and the release path run through ``propose`` without loading any weights.
The block table is scheduler-assigned (as it would
be by a real KVCacheManager for the draft's registered KV-cache group, see
``cache_policy.ModelCachePolicy._draft_layer_specs``); these tests simulate
that assignment directly on ``RequestState.block_ids`` rather than driving a
real scheduler.
"""

from __future__ import annotations

import re
from math import sqrt
from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import pytest
from vllm.sampling_params import SamplingParams
from vllm.utils.math_utils import cdiv

from tests.stub_draft_model import VOCAB_SIZE, StubDraftModel
from tests.stub_runner import adopt_draft_group
from vllm_metal.attention.context import OffsetCache, get_context
from vllm_metal.v1 import draft_model_proposer
from vllm_metal.v1.draft_model_proposer import DraftDims, DraftModelProposer
from vllm_metal.v1.model_runner import PrefillRequest, RequestState
from vllm_metal.v1.proposer import ProposeContext
from vllm_metal.v1.spec_decode import SpeculativeDecodeController

BLOCK_SIZE = 16
SCHEDULER_GROUP_INDEX = 0
PROMPT_LEN = 20


class _CachelessDraftModel:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], object]] = []

    def __call__(self, input_ids: mx.array, cache=None) -> mx.array:
        self.calls.append((tuple(int(d) for d in input_ids.shape), cache))
        return mx.zeros((1, int(input_ids.shape[1]), VOCAB_SIZE), dtype=mx.float32)


def test_bind_paged_cache_initializes_backend(monkeypatch):
    model = _CachelessDraftModel()
    backend = Mock()
    backend.patch_model.return_value = 1
    runtime_cls = Mock(return_value=backend)
    monkeypatch.setattr(
        draft_model_proposer,
        "_load_draft_model",
        lambda *_: (model, DraftDims(1, 2, 64)),
    )
    monkeypatch.setattr(draft_model_proposer, "SDPAPagedAttentionRuntime", runtime_cls)

    proposer = DraftModelProposer.build(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model="draft"),
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=None,
        ),
        parallel_config=None,
        controller=SpeculativeDecodeController(),
        model_adapter=SimpleNamespace(
            supports_selective_logits=lambda _: False,
            extract_logits=lambda value: value,
        ),
        max_model_len=4096,
        vocab_size=VOCAB_SIZE,
        max_num_seqs=4,
        block_size=BLOCK_SIZE,
        allow_deferred_zero_k_ingest=False,
    )
    backend.kv_scheduler_group_indices.return_value = (3,)
    backend.kv_group_block_sizes.return_value = (32,)
    storage, config = Mock(), Mock()
    proposer.bind_paged_cache(
        storage=storage,
        kv_cache_config=config,
        dtype=mx.float16,
        target_max_model_len=2048,
    )

    runtime_cls.assert_called_once_with(block_size=BLOCK_SIZE, dtype=mx.float16)
    backend.initialize_from_config.assert_called_once_with(
        config, ("draft_layers.0.self_attn",), storage=storage
    )
    backend.patch_model.assert_called_once_with(model)
    assert proposer._scheduler_group_index == 3
    assert proposer._block_size == 32
    assert proposer._max_model_len == 2048


def test_profile_warmup_clips_to_draft_context_limit() -> None:
    model = _CachelessDraftModel()
    proposer = DraftModelProposer(
        model=model,
        block_size=BLOCK_SIZE,
        max_model_len=2,
        vocab_size=VOCAB_SIZE,
        num_layers=1,
        controller=SpeculativeDecodeController(),
        extract_logits=lambda output: output,
    )

    proposer.profile_warmup(SimpleNamespace(), mx.zeros((1, 8), dtype=mx.int32))

    assert model.calls == [((1, 2), None)]


def test_profile_warmup_selects_max_sequence_rows():
    model = _CachelessDraftModel()
    adapter = _SelectiveLogitsAdapter()
    proposer = DraftModelProposer(
        model=model,
        block_size=BLOCK_SIZE,
        max_model_len=4096,
        vocab_size=VOCAB_SIZE,
        num_layers=1,
        controller=SpeculativeDecodeController(),
        extract_logits=lambda output: output,
        model_adapter=adapter,
        selective_logits_supported=True,
    )
    runner = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=3))

    proposer.profile_warmup(runner, mx.zeros((1, 32), dtype=mx.int32))

    assert model.calls == [((1, 32), None)]
    assert adapter.logits_indices == [[29, 30, 31]]


@pytest.mark.parametrize("revision", [None, "release-tag", "a" * 40])
def test_draft_load_preserves_revision(monkeypatch, revision):
    dims, model = object(), object()
    config = SimpleNamespace(
        draft_model_config=SimpleNamespace(model="org/draft", revision=revision)
    )
    monkeypatch.setattr(draft_model_proposer, "resolve_draft_dims", lambda *_: dims)
    resolve_path = Mock(return_value="org/draft")
    load = Mock(return_value=(model, None))
    monkeypatch.setattr(draft_model_proposer, "get_model_download_path", resolve_path)
    download = Mock(return_value="cached-draft")
    monkeypatch.setattr(draft_model_proposer, "resolve_mlx_lm_model_path", download)
    monkeypatch.setattr(draft_model_proposer, "mlx_lm_load_model", load)

    assert draft_model_proposer._load_draft_model(config, None) == (model, dims)
    resolve_path.assert_called_once_with("org/draft", revision=revision)
    download.assert_called_once_with("org/draft", revision=revision)
    load.assert_called_once_with("cached-draft")


class _PositionEncodingDraftModel(StubDraftModel):
    """Logits keyed on each row's true KV position, read from the paged
    context (per-segment RoPE offsets + cu_seqlens) -- the same position
    signal the real attention gets -- so chunk boundaries and cross-plan
    packing order cannot leak into the logits.  Argmax at the row whose
    true position is p is p % VOCAB_SIZE.
    """

    def __call__(self, input_ids: mx.array, *, cache: list[OffsetCache]) -> mx.array:
        n = int(input_ids.shape[1])
        ctx = get_context()
        assert ctx is not None
        assert ctx.cu_seqlens is not None
        self.block_tables.append([list(block_ids) for block_ids in ctx.block_tables])
        self.input_lens.append(n)
        positions = [
            position
            for segment_index, (start, end) in enumerate(
                zip(ctx.cu_seqlens[:-1], ctx.cu_seqlens[1:], strict=True)
            )
            for position in range(
                ctx.offsets[segment_index],
                ctx.offsets[segment_index] + end - start,
            )
        ]
        assert len(positions) == n
        return mx.eye(VOCAB_SIZE)[mx.array(positions) % VOCAB_SIZE][None]


class _SelectiveLogitsAdapter:
    """Adapter stub that records which packed rows reach the output head."""

    def __init__(self) -> None:
        self.logits_indices: list[list[int]] = []

    def target_forward(
        self,
        model,
        input_ids: mx.array,
        *,
        cache,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
    ) -> SimpleNamespace:
        del collect_hidden_states
        assert logits_indices is not None
        self.logits_indices.append(logits_indices.tolist())
        logits = model(input_ids, cache=cache)
        selected = mx.take(logits[0], logits_indices, axis=0)
        return SimpleNamespace(logits=selected[None])


def _proposer(
    model: StubDraftModel,
    *,
    max_model_len: int = 4096,
    min_speculative_tokens: int = 1,
    allow_deferred_zero_k_ingest: bool = False,
    model_adapter=None,
    selective_logits_supported: bool | None = None,
) -> DraftModelProposer:
    if selective_logits_supported is None:
        selective_logits_supported = model_adapter is not None
    proposer = DraftModelProposer(
        model=model,
        block_size=BLOCK_SIZE,
        max_model_len=max_model_len,
        vocab_size=VOCAB_SIZE,
        min_speculative_tokens=min_speculative_tokens,
        num_layers=1,
        controller=SpeculativeDecodeController(),
        extract_logits=lambda output: output,
        model_adapter=model_adapter,
        selective_logits_supported=selective_logits_supported,
        allow_deferred_zero_k_ingest=allow_deferred_zero_k_ingest,
    )
    adopt_draft_group(proposer, SCHEDULER_GROUP_INDEX, max_model_len)
    return proposer


def _request_state(
    *,
    scheduler_block_ids: list[int],
    num_computed_tokens: int = 0,
    sampling_params: SamplingParams | None = None,
    token_ids: list[int] | None = None,
) -> RequestState:
    if token_ids is None:
        token_ids = list(range(PROMPT_LEN))
    return RequestState(
        token_ids=list(token_ids),
        prompt_len=len(token_ids),
        sampling_params=sampling_params or SamplingParams(temperature=0.0),
        block_ids=[list(scheduler_block_ids)],
        num_computed_tokens=num_computed_tokens,
    )


def _context(
    req_id: str,
    state: RequestState,
    request_states: dict[str, RequestState],
    *,
    num_speculative_tokens: int = 1,
) -> ProposeContext:
    return ProposeContext(
        target_hidden_states=None,
        decode_reqs=[(req_id, state)],
        decode_segments=[],
        decode_token_ids=[[state.token_ids[-1]]],
        prefill_reqs=[],
        prefill_token_ids=[],
        prefill_result_modes=[],
        request_states=request_states,
        cu_seqlens=[],
        num_decode_segments=1,
        num_speculative_tokens=num_speculative_tokens,
        finished_req_ids=set(),
    )


def _prefills_context(
    prefills: list[tuple[str, list[int]]],
    *,
    start_pos: int = 0,
    result_mode: str = "final",
    full_prompt_token_ids: list[int] | None = None,
    num_speculative_tokens: int = 1,
) -> ProposeContext:
    """Context whose requests are final-chunk prefills (greedy, drafting)."""
    prefill_reqs = [
        PrefillRequest(
            req_id=req_id,
            token_ids=list(token_ids),
            sampling_params=SamplingParams(temperature=0.0),
            block_ids=[
                list(
                    range(
                        cdiv(
                            start_pos + len(token_ids) + num_speculative_tokens,
                            BLOCK_SIZE,
                        )
                    )
                )
            ],
            generator=None,
            prompt_len=None,
            start_pos=start_pos,
            full_prompt_token_ids=full_prompt_token_ids,
        )
        for req_id, token_ids in prefills
    ]
    return ProposeContext(
        target_hidden_states=None,
        decode_reqs=[],
        decode_segments=[],
        decode_token_ids=[],
        prefill_reqs=prefill_reqs,
        prefill_token_ids=[42] * len(prefill_reqs),
        prefill_result_modes=[result_mode] * len(prefill_reqs),
        request_states={
            req_id: _request_state(scheduler_block_ids=[], token_ids=[*token_ids, 42])
            for req_id, token_ids in prefills
        },
        cu_seqlens=[],
        num_decode_segments=0,
        num_speculative_tokens=num_speculative_tokens,
        finished_req_ids=set(),
    )


def test_propose_before_bind_paged_cache_raises() -> None:
    model = StubDraftModel()
    proposer = DraftModelProposer(
        model=model,
        block_size=BLOCK_SIZE,
        max_model_len=4096,
        vocab_size=VOCAB_SIZE,
        num_layers=1,
        controller=SpeculativeDecodeController(),
        extract_logits=lambda output: output,
    )
    state = _request_state(scheduler_block_ids=[0, 1])
    with pytest.raises(RuntimeError, match="bind_paged_cache"):
        proposer.propose(_context("r1", state, {"r1": state}))


def test_blocks_come_from_scheduler_assignment() -> None:
    """The block table is exactly what the
    scheduler assigned on RequestState.block_ids, not a proposer-owned pool."""
    model = StubDraftModel()
    proposer = _proposer(model)
    state = _request_state(scheduler_block_ids=[1, 0])  # order matters
    drafts = proposer.propose(_context("r1", state, {"r1": state}))

    assert drafts is not None
    used = model.block_tables[0][0]
    assert used[:2] == [1, 0]


def test_probabilistic_drafts_use_the_cached_temperature_scaled_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logits = mx.log(mx.array([0.0, 3.0, 1.0, 0.0]))
    vocab_size = logits.size

    def model(input_ids: mx.array, *, cache: list[OffsetCache]) -> mx.array:
        return mx.broadcast_to(logits, (*input_ids.shape, vocab_size))

    def sample_at_quantile(logits: mx.array, *, key: mx.array | None) -> mx.array:
        # At this draw, only the temperature-scaled distribution selects token 2.
        return mx.sum(mx.cumsum(mx.softmax(logits)) <= 0.70)

    monkeypatch.setattr(mx.random, "categorical", sample_at_quantile)
    controller = SpeculativeDecodeController()
    proposer = DraftModelProposer(
        model=model,
        block_size=BLOCK_SIZE,
        max_model_len=BLOCK_SIZE,
        vocab_size=vocab_size,
        num_layers=1,
        controller=controller,
        extract_logits=lambda output: output,
        spec_config=SimpleNamespace(
            method="draft_model",
            draft_sample_method="probabilistic",
            rejection_sample_method="standard",
        ),
    )
    adopt_draft_group(proposer, SCHEDULER_GROUP_INDEX, BLOCK_SIZE)
    state = RequestState(
        token_ids=[0, 1],
        prompt_len=1,
        sampling_params=SamplingParams(temperature=2.0),
        generated_tokens=1,
        block_ids=[[0]],
    )
    ctx = _context("r1", state, {"r1": state})

    drafts = proposer.propose(ctx)

    assert drafts is not None
    assert drafts.draft_token_ids == [[2]]
    scheduled = dict(zip(drafts.req_ids, drafts.draft_token_ids, strict=True))
    (segment,) = controller.build_decode_segments(ctx.decode_reqs, scheduled, {})
    probs = proposer.draft_probs_for(segment, temperature=2.0)
    normalizer = 1.0 + sqrt(3.0)
    assert probs.shape == (1, vocab_size)
    assert probs.tolist()[0] == pytest.approx(
        [0.0, sqrt(3.0) / normalizer, 1.0 / normalizer, 0.0]
    )


@pytest.mark.parametrize("k", [1, 3, 0])
def test_lookahead_uses_only_scheduler_blocks_at_exact_boundary(k) -> None:
    model = StubDraftModel()
    proposer = _proposer(model)
    # The sampled token is already in state.token_ids; K=3 writes through
    # position 31, so a third block would exceed the scheduler's reservation.
    state = _request_state(scheduler_block_ids=[7, 2], token_ids=list(range(30)))
    drafts = proposer.propose(
        _context("r1", state, {"r1": state}, num_speculative_tokens=k)
    )
    assert (drafts is not None) == (k > 0)
    assert all(blocks == [7, 2] for call in model.block_tables for blocks in call)


def test_missing_scheduler_lookahead_fails_before_forward() -> None:
    model = StubDraftModel()
    proposer = _proposer(model)
    state = _request_state(scheduler_block_ids=[7], token_ids=list(range(16)))
    with pytest.raises(RuntimeError, match="scheduler supplied 1"):
        proposer.propose(_context("r1", state, {"r1": state}, num_speculative_tokens=3))
    assert not model.block_tables


@pytest.mark.parametrize(
    "target_end, expected_drafts", [(29, True), (30, False), (32, False), (35, False)]
)
@pytest.mark.parametrize("prefill", [False, True])
def test_context_limit_suppresses_drafts_but_ingests_valid_prefix(
    target_end, expected_drafts, prefill
) -> None:
    model = StubDraftModel()
    proposer = _proposer(model, max_model_len=32)
    if prefill:
        ctx = _prefills_context(
            [("r1", list(range(target_end)))], num_speculative_tokens=3
        )
    else:
        state = _request_state(
            scheduler_block_ids=[7, 2, 9], token_ids=list(range(target_end + 1))
        )
        ctx = _context("r1", state, {"r1": state}, num_speculative_tokens=3)
    drafts = proposer.propose(ctx)
    assert (drafts is not None) == expected_drafts
    # A non-drafting final prefill need not ingest its sampled token yet.
    expected_ingest = min(target_end + (not prefill or expected_drafts), 32)
    assert model.input_lens[0] == expected_ingest
    assert proposer._draft_seq_lens["r1"] == expected_ingest
    assert len(model.input_lens) == (3 if expected_drafts else 1)


def test_cache_hit_seeds_draft_seq_len_from_scheduler_boundary() -> None:
    """A resubmitted/shared prefix reported via num_computed_tokens must not
    be re-ingested -- this is #482's core fix."""
    model = StubDraftModel()
    proposer = _proposer(model)
    state = _request_state(
        scheduler_block_ids=[0, 1], num_computed_tokens=PROMPT_LEN - 1
    )
    drafts = proposer.propose(_context("r1", state, {"r1": state}))

    assert drafts is not None
    assert model.input_lens[0] == 1


def test_no_cache_hit_ingests_the_whole_committed_range() -> None:
    model = StubDraftModel()
    proposer = _proposer(model)
    state = _request_state(scheduler_block_ids=[0, 1], num_computed_tokens=0)
    drafts = proposer.propose(_context("r1", state, {"r1": state}))

    assert drafts is not None
    assert model.input_lens[0] == PROMPT_LEN


@pytest.mark.parametrize("temperature,max_tokens", [(1.0, 16), (0.0, 1)])
def test_ineligible_request_ingests_but_never_drafts(temperature, max_tokens) -> None:
    """Ineligible requests still ingest committed KV without running lookahead."""
    model = StubDraftModel()
    proposer = _proposer(model)
    state = _request_state(
        scheduler_block_ids=[0, 1],
        sampling_params=SamplingParams(temperature=temperature, max_tokens=max_tokens),
    )
    state.generated_tokens = 1
    drafts = proposer.propose(
        _context("r1", state, {"r1": state}, num_speculative_tokens=3)
    )

    assert drafts is None  # nothing to draft for
    assert len(model.block_tables) == 1  # but ingest still ran


def test_intermediate_prefill_chunk_ingests_without_drafting() -> None:
    """An intermediate (not-yet-final) prefill chunk must ingest its
    scheduled slice so the draft cache's committed KV stays in sync, but must not
    produce draft tokens (mirrors non-greedy: keep pace, never draft)."""
    model = StubDraftModel()
    proposer = _proposer(model)
    prefill = PrefillRequest(
        req_id="r1",
        token_ids=list(range(16)),
        sampling_params=SamplingParams(temperature=0.0),
        block_ids=[[0]],
        generator=None,
        prompt_len=None,
        start_pos=0,
        full_prompt_token_ids=None,
    )
    state = _request_state(scheduler_block_ids=[0])
    ctx = ProposeContext(
        target_hidden_states=None,
        decode_reqs=[],
        decode_segments=[],
        decode_token_ids=[],
        prefill_reqs=[prefill],
        prefill_token_ids=[],
        prefill_result_modes=["intermediate"],
        request_states={"r1": state},
        cu_seqlens=[],
        num_decode_segments=0,
        num_speculative_tokens=1,
        finished_req_ids=set(),
    )
    drafts = proposer.propose(ctx)

    assert drafts is None
    assert len(model.block_tables) == 1


def test_eager_zero_k_still_ingests() -> None:
    """Prefix-cache mode must materialize scheduler-publishable draft KV."""
    model = StubDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(
        _prefills_context(
            [("r1", list(range(8)))],
            result_mode="intermediate",
            num_speculative_tokens=0,
        )
    )

    assert drafts is None
    assert model.input_lens == [8]
    assert proposer._draft_seq_lens == {"r1": 8}


def test_lazy_zero_to_positive_k_catches_up_before_drafting() -> None:
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model, allow_deferred_zero_k_ingest=True)
    prompt = list(range(12))

    zero_k_drafts = proposer.propose(
        _prefills_context(
            [("r1", prompt[:4])],
            result_mode="intermediate",
            num_speculative_tokens=0,
        )
    )

    assert zero_k_drafts is None
    assert model.input_lens == []
    assert proposer._draft_seq_lens == {"r1": 0}

    drafts = proposer.propose(
        _prefills_context(
            [("r1", prompt[4:])],
            start_pos=4,
            full_prompt_token_ids=prompt,
        )
    )

    assert drafts is not None
    assert drafts.draft_token_ids == [[len(prompt) % VOCAB_SIZE]]
    assert model.input_lens == [len(prompt) + 1]
    assert proposer._draft_seq_lens == {"r1": len(prompt) + 1}


def test_lazy_positive_to_zero_k_preserves_boundary() -> None:
    """Keep the physical boundary when traced decode progress reports zero."""
    model = StubDraftModel()
    proposer = _proposer(model, allow_deferred_zero_k_ingest=True)

    initial_state = _request_state(
        scheduler_block_ids=[0, 1],
        token_ids=list(range(8)),
    )
    proposer.propose(_context("r1", initial_state, {"r1": initial_state}))
    assert proposer._draft_seq_lens == {"r1": 8}

    zero_k_state = _request_state(
        scheduler_block_ids=[0, 1],
        num_computed_tokens=0,
        token_ids=list(range(16)),
    )
    zero_k_drafts = proposer.propose(
        _context(
            "r1",
            zero_k_state,
            {"r1": zero_k_state},
            num_speculative_tokens=0,
        )
    )

    assert zero_k_drafts is None
    assert model.input_lens == [8]
    assert proposer._draft_seq_lens == {"r1": 8}

    resumed_state = _request_state(
        scheduler_block_ids=[0, 1],
        token_ids=list(range(PROMPT_LEN)),
    )
    proposer.propose(_context("r1", resumed_state, {"r1": resumed_state}))

    assert model.input_lens == [8, PROMPT_LEN - 8]
    assert proposer._draft_seq_lens == {"r1": PROMPT_LEN}


# -- Speculative-KV reuse (#482 direction 2) --------------------------------


def _draft_two_rounds(
    model: StubDraftModel,
    proposer: DraftModelProposer,
    *,
    second_round_tokens: list[int],
    second_round_blocks: list[int],
    num_speculative_tokens: int = 3,
    first_round_len: int = PROMPT_LEN,
    first_round_blocks: list[int] | None = None,
) -> None:
    """Round 1 drafts from a fresh prompt; round 2 re-proposes after the
    verifier committed ``second_round_tokens`` (drafts + bonus).

    The stub model argmaxes all-zeros logits to token 0, so every drafted
    token is 0: "accepted" round-2 tokens are 0s, "rejected" ones are not.

    Returns the index into ``model.input_lens`` of round 2's ingest forward
    (round 1 contributes one ingest plus K-1 single-token draft steps).
    """
    if first_round_blocks is None:
        first_round_blocks = [0, 1]
    state1 = _request_state(
        scheduler_block_ids=first_round_blocks,
        token_ids=list(range(first_round_len)),
    )
    assert (
        proposer.propose(
            _context(
                "r1",
                state1,
                {"r1": state1},
                num_speculative_tokens=num_speculative_tokens,
            )
        )
        is not None
    )
    round2_ingest_index = len(model.input_lens)
    state2 = _request_state(
        scheduler_block_ids=second_round_blocks,
        token_ids=list(range(first_round_len)) + second_round_tokens,
    )
    assert (
        proposer.propose(
            _context(
                "r1",
                state2,
                {"r1": state2},
                num_speculative_tokens=num_speculative_tokens,
            )
        )
        is not None
    )
    return round2_ingest_index


def test_full_acceptance_skips_reingest_of_drafted_kv() -> None:
    """On full acceptance the K-1 drafts whose KV the previous round's
    lookahead steps already wrote are not re-ingested: the steady-state
    K+1-token ingest shrinks to 2 rows (#482 direction 2)."""
    model = StubDraftModel()
    proposer = _proposer(model)

    ingest = _draft_two_rounds(
        model,
        proposer,
        second_round_tokens=[0, 0, 0, 5],  # drafts 0,0,0 accepted + bonus
        second_round_blocks=[0, 1],
    )

    assert model.input_lens[0] == PROMPT_LEN  # round 1: full prompt
    assert model.input_lens[ingest] == 2  # round 2: only d_K's slot + bonus


def test_rejected_draft_reingests_the_full_committed_range() -> None:
    """A rejected first draft means the committed token at that position
    differs from what the speculative KV was written with -- nothing may be
    skipped."""
    model = StubDraftModel()
    proposer = _proposer(model)

    ingest = _draft_two_rounds(
        model,
        proposer,
        second_round_tokens=[7, 0, 0, 5],  # first draft rejected
        second_round_blocks=[0, 1],
    )

    assert model.input_lens[ingest] == 4  # all K+1 newly committed tokens


def test_accepted_lookahead_kv_is_reused_across_block_boundary() -> None:
    model = StubDraftModel()
    proposer = _proposer(model)
    ingest = _draft_two_rounds(
        model,
        proposer,
        first_round_len=31,
        first_round_blocks=[0, 1, 5],
        second_round_tokens=[0, 0, 0, 5],
        second_round_blocks=[0, 1, 5],
    )
    assert model.input_lens[ingest] == 2


def test_reallocated_block_spec_kv_is_not_reused() -> None:
    """A scheduler re-allocation that swaps the committed block table's
    physical blocks (tokens still matching) must stop the walk: the
    speculative KV is not where the new table looks."""
    model = StubDraftModel()
    proposer = _proposer(model)

    ingest = _draft_two_rounds(
        model,
        proposer,
        second_round_tokens=[0, 0, 0, 5],  # full acceptance: tokens match
        second_round_blocks=[4, 7],  # but the scheduler remapped the blocks
    )

    # No position may be skipped: all 4 newly committed tokens re-ingest.
    assert model.input_lens[ingest] == 4


def test_partial_acceptance_never_produces_an_empty_ingest() -> None:
    """The skip is capped one short of committed_len: the last committed
    token's row must always run because its logits predict this round's
    first draft token."""
    model = StubDraftModel()
    proposer = _proposer(model)

    ingest = _draft_two_rounds(
        model,
        proposer,
        second_round_tokens=[0, 9],  # one draft accepted + bonus
        second_round_blocks=[0, 1],
    )

    assert model.input_lens[ingest] == 1


def test_spec_kv_ledger_cleared_on_release() -> None:
    """After release_requests, a request reusing the id cannot skip off a
    stale ledger -- its KV was never written."""
    model = StubDraftModel()
    proposer = _proposer(model)

    state1 = _request_state(scheduler_block_ids=[0, 1])
    assert (
        proposer.propose(
            _context("r1", state1, {"r1": state1}, num_speculative_tokens=3)
        )
        is not None
    )
    proposer.release_requests({"r1"})

    state2 = _request_state(
        scheduler_block_ids=[0, 1],
        num_computed_tokens=PROMPT_LEN,
        token_ids=list(range(PROMPT_LEN)) + [0, 0, 0, 5],
    )
    ingest = len(model.input_lens)
    assert (
        proposer.propose(
            _context("r1", state2, {"r1": state2}, num_speculative_tokens=3)
        )
        is not None
    )

    assert model.input_lens[ingest] == 4  # no skip: ledger gone


# -- Chunked cold ingest (#482 direction 3) ----------------------------------


def test_chunked_ingest_forwards_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A >16-token cold ingest runs one forward per chunk: a 20-token prompt
    plus the sampled token runs 16 then 5, and the predicted token comes from
    the sampled token's row (position 20), not a chunk boundary."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "16")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(_prefills_context([("r1", list(range(20)))]))

    assert model.input_lens == [16, 5]
    assert drafts is not None
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE]]


def test_ingest_chunk_exact_multiple_two_equal_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 31-token prompt plus its sampled token splits 16 / 16; the final
    row of the second round (position 31) predicts."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "16")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(_prefills_context([("r1", list(range(31)))]))

    assert model.input_lens == [16, 16]
    assert drafts is not None
    assert drafts.draft_token_ids == [[31 % VOCAB_SIZE]]


def test_ingest_chunk_larger_than_prompt_single_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chunk bigger than the ingest keeps the single-forward behavior."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "1024")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(_prefills_context([("r1", list(range(20)))]))

    assert model.input_lens == [21]
    assert drafts is not None
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE]]


def test_ingest_chunk_size_zero_single_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk "0" restores the pre-chunk single-forward behavior."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "0")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(_prefills_context([("r1", list(range(20)))]))

    assert model.input_lens == [21]
    assert drafts is not None
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE]]


@pytest.mark.parametrize(
    ("value", "message"),
    [("1k", "must be an integer, got '1k'"), ("-1", "must be at least 0")],
)
def test_bad_ingest_chunk_fails_when_the_proposer_is_built(
    monkeypatch: pytest.MonkeyPatch, value: str, message: str
) -> None:
    """A non-integer or negative chunk fails when the drafter is built at
    engine startup, not on the first cold ingest mid-request, and the error
    names it.  Only ``0`` means single-forward ingest."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", value)

    with pytest.raises(
        ValueError, match=re.escape(f"VLLM_METAL_SPEC_INGEST_CHUNK {message}")
    ):
        _proposer(_PositionEncodingDraftModel())


def test_small_ingest_ignores_chunk_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ingests at or below the decode threshold keep the single decode-path
    forward whatever the chunk size -- the knob only governs cold ingests."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "1")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(_prefills_context([("r1", list(range(15)))]))

    assert model.input_lens == [16]
    assert drafts is not None
    assert drafts.draft_token_ids == [[15 % VOCAB_SIZE]]


def test_mixed_chunk_lengths_share_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """21- and 26-token ingests with a 16-token chunk: round 0 carries both
    plans' first 16 tokens, round 1 the two tails; each plan predicts from
    its own sampled-token row (positions 20 and 25)."""
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "16")
    model = _PositionEncodingDraftModel()
    proposer = _proposer(model)

    drafts = proposer.propose(
        _prefills_context([("r1", list(range(20))), ("r2", list(range(25)))])
    )

    assert model.input_lens == [32, 15]
    assert drafts is not None
    assert drafts.req_ids == ["r1", "r2"]
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE], [25 % VOCAB_SIZE]]


def test_packed_ingest_projects_only_each_plans_last_row() -> None:
    model = _PositionEncodingDraftModel()
    adapter = _SelectiveLogitsAdapter()
    proposer = _proposer(model, model_adapter=adapter)

    drafts = proposer.propose(
        _prefills_context([("r1", list(range(7))), ("r2", list(range(8)))])
    )

    assert adapter.logits_indices == [[7, 16]]
    assert drafts is not None
    assert drafts.draft_token_ids == [[7], [8]]


def test_tiny_ingest_keeps_combined_model_forward() -> None:
    model = _PositionEncodingDraftModel()
    adapter = _SelectiveLogitsAdapter()
    proposer = _proposer(model, model_adapter=adapter)

    drafts = proposer.propose(_prefills_context([("r1", [0]), ("r2", [0])]))

    assert adapter.logits_indices == []
    assert drafts is not None
    assert drafts.draft_token_ids == [[1], [1]]


def test_unsupported_large_ingest_keeps_combined_model_forward() -> None:
    model = _PositionEncodingDraftModel()
    adapter = _SelectiveLogitsAdapter()
    proposer = _proposer(
        model,
        model_adapter=adapter,
        selective_logits_supported=False,
    )

    drafts = proposer.propose(_prefills_context([("r1", list(range(20)))]))

    assert model.input_lens == [21]
    assert adapter.logits_indices == []
    assert drafts is not None
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE]]


def test_chunked_ingest_selects_only_large_projection_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "16")
    model = _PositionEncodingDraftModel()
    adapter = _SelectiveLogitsAdapter()
    proposer = _proposer(model, model_adapter=adapter)

    drafts = proposer.propose(
        _prefills_context([("r1", list(range(20))), ("r2", list(range(25)))])
    )

    # The 32-row first round selects two rows. The 15-row tail stays on the
    # combined model forward because tiny head projections do not benefit.
    assert adapter.logits_indices == [[15, 31]]
    assert drafts is not None
    assert drafts.draft_token_ids == [[20 % VOCAB_SIZE], [25 % VOCAB_SIZE]]


# -- Sliding-window / hybrid draft rejection ---------------------------------


class _FakeModelConfig:
    """Minimal mock of ``vllm.config.ModelConfig`` for config-only checks."""

    def __init__(
        self,
        *,
        sliding_window: int | None = None,
        layer_types: list[str] | None = None,
    ) -> None:
        self._sliding_window = sliding_window
        # hf_text_config is where layer_types and sliding_window live
        self.hf_text_config = type("_HFConfig", (), {})()
        if layer_types is not None:
            self.hf_text_config.layer_types = layer_types

    def get_sliding_window(self) -> int | None:
        return self._sliding_window

    def get_total_num_hidden_layers(self) -> int:
        return 4

    def get_num_kv_heads(self, parallel_config: object) -> int:
        return 2

    def get_head_size(self) -> int:
        return 64


def test_sliding_window_draft_rejected() -> None:
    """A draft model with sliding_window must be rejected at config time."""
    from vllm_metal.v1.draft_model_proposer import _require_full_attention_draft

    cfg = _FakeModelConfig(sliding_window=4096)
    with pytest.raises(NotImplementedError, match="sliding_window=4096"):
        _require_full_attention_draft(cfg)


def test_hybrid_layer_types_draft_rejected() -> None:
    """A draft model with mixed layer types (e.g. Gemma4) must be rejected."""
    from vllm_metal.v1.draft_model_proposer import _require_full_attention_draft

    cfg = _FakeModelConfig(
        layer_types=["sliding_attention", "full_attention"] * 2,
    )
    with pytest.raises(NotImplementedError, match="non-full-attention layer types"):
        _require_full_attention_draft(cfg)


def test_full_attention_draft_accepted() -> None:
    """A plain full-attention draft model must pass the check."""
    from vllm_metal.v1.draft_model_proposer import _require_full_attention_draft

    # No sliding window, no layer_types at all (standard transformer)
    cfg_plain = _FakeModelConfig()
    _require_full_attention_draft(cfg_plain)  # should not raise

    # Explicit full_attention layer_types only
    cfg_explicit = _FakeModelConfig(
        layer_types=["full_attention"] * 4,
    )
    _require_full_attention_draft(cfg_explicit)  # should not raise


def test_scheduler_adoption_uses_target_limit_after_auto_fit() -> None:
    model = StubDraftModel()
    proposer = _proposer(model, max_model_len=4096)
    # The engine auto-fits the target limit after memory profiling;
    # bind_paged_cache passes it through (see its own unit test above).
    adopt_draft_group(proposer, 0, 32)
    state = _request_state(token_ids=list(range(31)), scheduler_block_ids=[0, 1])
    # The checkpoint's original limit would allow drafting into a third block.
    # The engine's final limit suppresses lookahead while retaining valid ingest.
    assert (
        proposer.propose(_context("r", state, {"r": state}, num_speculative_tokens=3))
        is None
    )
    assert model.input_lens == [31]
