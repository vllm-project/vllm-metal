# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 MTP drafting over scheduler-owned paged KV.

The invariant: however the committed tokens reach the drafter (prompt chunks,
verify spans with any acceptance, batched with other requests, or a prefix
hit on another request's blocks), its paged entries -- and so its drafts --
equal one dense pass of the MTP layer over the committed tokens.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch
from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
    Qwen3_5MTPDraftModel,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    ManagerConfig,
)

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.v1.spec_decode import PagedDecodeSegment
from vllm_metal.v1.spec_decode.proposer import ProposeContext
from vllm_metal.v1.spec_decode.qwen_mtp import QwenMTPProposer, is_qwen_mtp

HIDDEN = 64
HEAD_DIM = 64
VOCAB = 64
BLOCK_SIZE = 16
NUM_BLOCKS = 16
K = 3


def _drafter() -> Qwen3_5MTPDraftModel:
    mx.random.seed(0)
    config = Qwen3_5MTPConfig.from_dict(
        {
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": HIDDEN,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": HEAD_DIM,
                "vocab_size": VOCAB,
                "rms_norm_eps": 1e-6,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 1,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 512,
                "tie_word_embeddings": False,
                "mtp_num_hidden_layers": 1,
            }
        }
    )
    drafter = Qwen3_5MTPDraftModel(config)
    target = SimpleNamespace(
        embed_tokens=nn.Embedding(VOCAB, HIDDEN),
        lm_head=nn.Linear(HIDDEN, VOCAB, bias=False),
    )
    drafter.set_dtype(mx.float16)
    target.embed_tokens.set_dtype(mx.float16)
    target.lm_head.set_dtype(mx.float16)
    drafter.bind(target)
    mx.eval(drafter.parameters(), target.embed_tokens.parameters())
    mx.eval(target.lm_head.parameters())
    return drafter


def _storage() -> KVCacheStorage:
    """One scheduler group: a target attention layer and the MTP layer."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_DIM,
        dtype=torch.float16,
    )
    names = ["layers.3.self_attn", "mtp_layers.0.self_attn"]
    size = NUM_BLOCKS * spec.page_size_bytes
    storage = KVCacheStorage(
        KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_groups=[
                KVCacheGroup(
                    kv_cache_specs=dict.fromkeys(names, spec),
                    manager_config=ManagerConfig(
                        FullAttentionManager, FullAttentionManager.Params()
                    ),
                    block_size=BLOCK_SIZE,
                )
            ],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=len(names) * size,
                    layers=names,
                    layer_stride=size,
                    block_stride=spec.page_size_bytes,
                )
            ],
            kv_cache_layout="LBNHC",
        )
    )
    for tensor in storage.tensors.values():
        # Stale bytes in unwritten slots must never be read.
        tensor.fill_(float("nan"))
    return storage


class _Controller:
    """Greedy eligibility stand-in: every request may draft unless blocked."""

    def __init__(self) -> None:
        self.blocked: set[str] = set()

    def draft_eligible_requests(
        self,
        decode_reqs,
        decode_token_ids,
        prefill_reqs,
        prefill_token_ids,
        prefill_result_modes,
        request_states,
    ):
        eligible = [
            (req_id, state)
            for (req_id, state), sampled in zip(
                decode_reqs, decode_token_ids, strict=True
            )
            if sampled and req_id not in self.blocked
        ]
        eligible += [
            (prefill.req_id, request_states[prefill.req_id])
            for prefill, mode in zip(prefill_reqs, prefill_result_modes, strict=True)
            if mode != "intermediate" and prefill.req_id not in self.blocked
        ]
        return eligible


def _proposer(*, merge_verify_windows: bool = True, runner_groups=(0,)):
    drafter = _drafter()
    runner = SimpleNamespace(
        kv_cache_dtype=mx.float16,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        _paged_scheduler_group_indices=runner_groups,
        merge_verify_windows=merge_verify_windows,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    controller = _Controller()
    proposer = QwenMTPProposer(drafter=drafter, runner=runner, controller=controller)
    storage = _storage()
    proposer.bind_cache(storage, group_index=(0,), max_model_len=256)
    return proposer, drafter, controller, storage


def _request(token_ids, blocks, *, max_tokens=None, structured=False):
    """Request state: committed tokens so far and their block table."""
    return SimpleNamespace(
        token_ids=list(token_ids),
        block_ids=[list(blocks)],
        generated_tokens=0,
        sampling_params=SimpleNamespace(
            max_tokens=max_tokens,
            structured_outputs=object() if structured else None,
        ),
    )


def _ctx(
    *,
    states,
    hidden_rows,
    prefills=(),
    decodes=(),
    k=K,
    draft_caps=None,
):
    """Build one step's ProposeContext.

    ``prefills``: (req_id, start, end, sampled token or None if intermediate).
    ``decodes``: (req_id, start position, scheduled drafts, sampled tokens).
    ``hidden_rows`` maps each packed row to the target's hidden state at its
    position, in runner order: decode spans, then prefill chunks.
    """
    segments, decode_reqs, decode_token_ids = [], [], []
    # Runner layout: one packed segment per decode request, then per chunk.
    cu_seqlens = [0]
    for req_id, start, drafts, sampled in decodes:
        state = states[req_id]
        segments.append(
            PagedDecodeSegment(
                req_id=req_id,
                input_token_ids=(state.token_ids[start], *drafts),
                start_row=cu_seqlens[-1],
                num_query_tokens=len(drafts) + 1,
                draft_token_ids=tuple(drafts),
                cache_start_pos=start,
                block_ids=tuple(tuple(g) for g in state.block_ids),
            )
        )
        decode_reqs.append((req_id, state))
        decode_token_ids.append(list(sampled))
        cu_seqlens.append(cu_seqlens[-1] + len(drafts) + 1)
    prefill_reqs, prefill_token_ids, modes = [], [], []
    for req_id, start, end, sampled in prefills:
        state = states[req_id]
        prefill_reqs.append(
            SimpleNamespace(
                req_id=req_id,
                token_ids=state.token_ids[start:end],
                block_ids=state.block_ids,
                start_pos=start,
            )
        )
        prefill_token_ids.append(sampled if sampled is not None else 0)
        modes.append("intermediate" if sampled is None else "final")
        cu_seqlens.append(cu_seqlens[-1] + end - start)
    assert hidden_rows.shape[0] == cu_seqlens[-1]
    return ProposeContext(
        target_hidden_states=hidden_rows[None],
        decode_reqs=decode_reqs,
        decode_segments=segments,
        decode_token_ids=decode_token_ids,
        prefill_reqs=prefill_reqs,
        prefill_token_ids=prefill_token_ids,
        prefill_result_modes=modes,
        request_states=states,
        cu_seqlens=cu_seqlens,
        num_decode_segments=len(segments),
        num_speculative_tokens=k,
        finished_req_ids=set(),
        draft_caps=draft_caps,
    )


def _reference(drafter, tokens, hidden, k=K):
    """One dense pass over committed ``tokens``, then ``k`` greedy drafts.

    Returns the drafts and the dense K/V of the committed entries
    ``[n, kv_heads, head_dim]``, entry ``p`` pairing ``tokens[p + 1]`` with
    ``hidden[p]``.
    """
    cache = drafter.make_cache()
    n = len(tokens) - 1
    embed = drafter._input_embed(mx.array(tokens[1:], mx.int32)[None])
    out = drafter._forward_hidden(
        embed, hidden[:n][None], cache, mx.arange(n, dtype=mx.int32)[None]
    )
    keys, values = (x[0].transpose(1, 0, 2) for x in cache[0].state)
    h = out[:, -1:]
    drafts = []
    for step in range(k):
        token = mx.argmax(drafter._lm_head_fn(h), axis=-1).astype(mx.int32)
        drafts.append(int(token.item()))
        if step + 1 < k:
            h = drafter._forward_hidden(
                drafter._input_embed(token), h, cache, mx.array([[n + step]])
            )
    return drafts, keys, values


def _assert_entries(storage, blocks, keys, values):
    """The MTP layer's pages hold the dense pass's committed entries."""
    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache

    paged = MetalPagedKVCache.from_upstream(
        storage, ["mtp_layers.0.self_attn"], dtype=mx.float16
    )
    n = keys.shape[0]
    block = mx.array([blocks[p // BLOCK_SIZE] for p in range(n)])
    offset = mx.array([p % BLOCK_SIZE for p in range(n)])
    for cache, expected in (
        (paged.key_caches[0], keys),
        (paged.value_caches[0], values),
    ):
        got = cache[block, offset].astype(mx.float32)
        assert mx.allclose(got, expected.astype(mx.float32), atol=2e-2).item()


def _drafts_of(out):
    return dict(zip(out.req_ids, out.draft_token_ids, strict=True)) if out else {}


def _hidden(num_positions, seed):
    mx.random.seed(seed)
    return mx.random.normal((num_positions, HIDDEN)).astype(mx.float16)


PROMPT = [(7 * i + 3) % VOCAB for i in range(20)]


@pytest.mark.parametrize("merge_verify_windows", [True, False])
@pytest.mark.parametrize("accepted", [0, 1, K])
def test_chunked_prefill_and_verify_match_one_dense_pass(
    merge_verify_windows, accepted
):
    """Prompt chunks and a verify step leave the entries of one dense pass,
    including where a chunk boundary pairs a row with the next prompt token
    and where a verify step overwrites the previous round's draft entries."""
    proposer, drafter, _, storage = _proposer(merge_verify_windows=merge_verify_windows)
    hidden = _hidden(40, seed=1)
    blocks = [4, 9, 2]
    state = _request(PROMPT, blocks)
    states = {"r": state}

    out = proposer.propose(
        _ctx(states=states, prefills=[("r", 0, 12, None)], hidden_rows=hidden[:12])
    )
    assert out is None
    first = 33
    out = proposer.propose(
        _ctx(states=states, prefills=[("r", 12, 20, first)], hidden_rows=hidden[12:20])
    )
    drafts, keys, values = _reference(drafter, [*PROMPT, first], hidden)
    assert _drafts_of(out) == {"r": drafts}
    _assert_entries(storage, blocks, keys, values)

    # The target accepts ``accepted`` drafts, then samples a bonus token.
    state.token_ids.append(first)
    sampled = [*drafts[:accepted], 5]
    out = proposer.propose(
        _ctx(
            states=states,
            decodes=[("r", 20, drafts, sampled)],
            hidden_rows=hidden[20 : 20 + K + 1],
        )
    )
    drafts, keys, values = _reference(drafter, [*PROMPT, first, *sampled], hidden)
    assert _drafts_of(out) == {"r": drafts}
    _assert_entries(storage, blocks, keys, values)


def test_batched_requests_draft_as_if_alone():
    """Mixed decode and prefill requests share one MTP forward per step
    without reading each other's entries."""
    proposer, drafter, _, storage = _proposer()
    hidden_a, hidden_b = _hidden(40, seed=2), _hidden(40, seed=3)
    prompt_b = PROMPT[::-1][:13]
    states = {"a": _request(PROMPT, [1, 2]), "b": _request(prompt_b, [5, 6])}
    proposer.propose(
        _ctx(states=states, prefills=[("a", 0, 20, 11)], hidden_rows=hidden_a[:20])
    )
    first_drafts, _, _ = _reference(drafter, [*PROMPT, 11], hidden_a)
    states["a"].token_ids.append(11)

    # One step: a verifies its drafts while b prefills.
    sampled_a = [*first_drafts[:1], 8]
    out = proposer.propose(
        _ctx(
            states=states,
            decodes=[("a", 20, first_drafts, sampled_a)],
            prefills=[("b", 0, 13, 21)],
            hidden_rows=mx.concatenate([hidden_a[20 : 20 + K + 1], hidden_b[:13]]),
        )
    )
    drafts_a, keys_a, values_a = _reference(
        drafter, [*PROMPT, 11, *sampled_a], hidden_a
    )
    drafts_b, keys_b, values_b = _reference(drafter, [*prompt_b, 21], hidden_b)
    assert _drafts_of(out) == {"a": drafts_a, "b": drafts_b}
    _assert_entries(storage, [1, 2], keys_a, values_a)
    _assert_entries(storage, [5, 6], keys_b, values_b)


def test_prefix_cache_hit_drafts_from_cached_entries():
    """A request admitted on another's cached blocks drafts as if it had
    ingested the whole prompt: the hit's entries are already in the pages."""
    proposer, drafter, _, storage = _proposer()
    hidden = _hidden(40, seed=4)
    states = {"a": _request(PROMPT, [3, 7])}
    proposer.propose(
        _ctx(states=states, prefills=[("a", 0, 20, 11)], hidden_rows=hidden[:20])
    )

    # vLLM's one-token hash lookahead for MTP: a hit on block 3 (positions
    # 0..15) requires the same token at position 16.
    prompt_b = [*PROMPT[:17], 40, 41, 42]
    hidden_b = mx.concatenate([hidden[:16], _hidden(24, seed=5)])
    states["b"] = _request(prompt_b, [3, 12])
    out = proposer.propose(
        _ctx(states=states, prefills=[("b", 16, 20, 9)], hidden_rows=hidden_b[16:20])
    )
    drafts, keys, values = _reference(drafter, [*prompt_b, 9], hidden_b)
    assert _drafts_of(out) == {"b": drafts}
    _assert_entries(storage, [3, 12], keys, values)


def test_request_ineligible_at_admission_drafts_once_eligible():
    """Entries are written for every committed row, so a request that could
    not draft when its prompt finished (e.g. below min_tokens) drafts later."""
    proposer, drafter, controller, _ = _proposer()
    hidden = _hidden(40, seed=6)
    states = {"r": _request(PROMPT, [0, 1])}
    controller.blocked.add("r")
    out = proposer.propose(
        _ctx(states=states, prefills=[("r", 0, 20, 11)], hidden_rows=hidden[:20])
    )
    assert out is None

    controller.blocked.clear()
    states["r"].token_ids.append(11)
    out = proposer.propose(
        _ctx(states=states, decodes=[("r", 20, (), [17])], hidden_rows=hidden[20:21])
    )
    drafts, _, _ = _reference(drafter, [*PROMPT, 11, 17], hidden)
    assert _drafts_of(out) == {"r": drafts}


@pytest.mark.parametrize(
    ("request_kwargs", "draft_caps", "expected"),
    [
        ({}, {"r": 1}, 1),
        ({}, {"r": 0}, 0),
        ({"max_tokens": 3}, None, 2),
        ({"structured": True}, None, 0),
    ],
    ids=["align-cap", "zero-cap", "max-tokens", "structured-output"],
)
def test_draft_length_limits(request_kwargs, draft_caps, expected):
    proposer, drafter, _, _ = _proposer()
    hidden = _hidden(40, seed=7)
    states = {"r": _request(PROMPT, [0, 1], **request_kwargs)}
    out = proposer.propose(
        _ctx(
            states=states,
            prefills=[("r", 0, 20, 11)],
            hidden_rows=hidden[:20],
            draft_caps=draft_caps,
        )
    )
    drafts, _, _ = _reference(drafter, [*PROMPT, 11], hidden)
    assert _drafts_of(out).get("r", []) == drafts[:expected]


def test_drafts_stop_at_the_scheduled_lookahead_slots():
    """Draft step ``j`` writes position ``seed + j``; without lookahead blocks
    (e.g. withheld for an async KV load) the drafts stop at the table's end."""
    proposer, _, _, _ = _proposer()
    hidden = _hidden(40, seed=8)
    # Two blocks hold positions 0..31; the seed entry sits at 30.
    prompt = [(5 * i + 1) % VOCAB for i in range(31)]
    states = {"r": _request(prompt, [0, 1])}
    out = proposer.propose(
        _ctx(states=states, prefills=[("r", 0, 31, 11)], hidden_rows=hidden[:31])
    )
    assert len(_drafts_of(out)["r"]) == 2


def test_bind_cache_requires_a_target_attention_group():
    """The runner only tracks block tables of the target's attention groups."""
    with pytest.raises(NotImplementedError, match="target's attention"):
        _proposer(runner_groups=(1,))


@pytest.mark.parametrize(
    ("method", "model_type", "expected"),
    [
        ("mtp", "qwen3_5_mtp", True),
        ("mtp", "gemma4_assistant", False),
        ("ngram", "qwen3_5_mtp", False),
    ],
)
def test_is_qwen_mtp(method, model_type, expected):
    config = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type)
        ),
    )
    assert is_qwen_mtp(config) is expected
    assert is_qwen_mtp(None) is False


def test_hybrid_cache_planning_puts_mtp_kv_in_the_target_attention_group(
    monkeypatch,
):
    """vLLM's real grouping budgets the MTP layer with the target's attention
    layers, and hybrid cache setup binds the proposer to that group."""
    from vllm.config import AttentionConfig
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    from tests.stub_runner import (
        make_cache_config,
        make_gdn_hybrid_plan,
        make_stub_runner,
    )
    from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

    runner = make_stub_runner(
        is_hybrid=True,
        num_layers=8,
        hybrid_runtime_plan=make_gdn_hybrid_plan(
            8,
            [3, 7],
            conv_kernel_dim=4,
            conv_dim=128,
            num_v_heads=2,
            value_head_dim=32,
            key_head_dim=32,
        ),
        num_kv_heads=1,
        head_dim=HEAD_DIM,
        kv_cache_dtype=mx.float16,
        cache_config=make_cache_config(
            block_size=BLOCK_SIZE,
            mamba_block_size=BLOCK_SIZE,
            enable_prefix_caching=True,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, disable_hybrid_kv_cache_manager=False
        ),
    )
    runner.vllm_config.speculative_config = SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5_mtp")
        ),
    )
    proposer = QwenMTPProposer(drafter=_drafter(), runner=runner, controller=None)
    runner._drafter = proposer
    monkeypatch.setattr(HybridPagedAttentionRuntime, "patch_model", lambda *_: 0)

    engine_config = SimpleNamespace(
        cache_config=runner.cache_config,
        scheduler_config=runner.scheduler_config,
        kv_transfer_config=None,
        speculative_config=None,
        attention_config=AttentionConfig(),
    )
    groups = get_kv_cache_groups(engine_config, runner.get_kv_cache_layer_configs())
    config = get_kv_cache_config_from_groups(engine_config, groups, num_blocks=8)
    config.kv_cache_layout = engine_config.cache_config.kv_cache_layout
    (mtp_group,) = (
        group
        for group in config.kv_cache_groups
        if "mtp_layers.0.self_attn" in group.layer_names
    )
    assert {"layers.3.self_attn", "layers.7.self_attn"} <= set(mtp_group.layer_names)

    runner.initialize_kv_cache(config)
    assert runner._drafter is proposer
    assert proposer._storage is runner.paged_attention_runtime.storage
    target_group = config.kv_cache_groups.index(mtp_group)
    assert (
        runner._paged_scheduler_group_indices[proposer._block_ids_index] == target_group
    )
