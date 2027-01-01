# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch
from mlx_vlm.models.qwen3_5.config import TextConfig
from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
    Qwen3_5MTPDraftModel,
)
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config, make_gdn_hybrid_plan, make_stub_runner
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.model_runner import PrefillRequest, RequestState
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.spec_decode.mtp.qwen import (
    QwenMTPAdapter,
    build_qwen_mtp_proposer,
)
from vllm_metal.v1.spec_decode.proposer import PendingDraftTokens, ProposeContext
from vllm_metal.v1.spec_decode.target_dependent_ar import TargetDependentARProposer

BLOCK_SIZE = 16
NUM_BLOCKS = 12
HEAD_DIM = 64
NUM_HEADS = 2
NUM_KV_HEADS = 2
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM
VOCAB_SIZE = 64
MAX_MODEL_LEN = 128
K = 3
DTYPE = mx.bfloat16
TORCH_DTYPE = torch.bfloat16


def _drafter() -> Qwen3_5MTPDraftModel:
    text_config = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=HIDDEN_SIZE,
        intermediate_size=HIDDEN_SIZE * 2,
        linear_num_value_heads=NUM_HEADS,
        linear_num_key_heads=NUM_KV_HEADS,
        linear_key_head_dim=HEAD_DIM,
        linear_value_head_dim=HEAD_DIM,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=NUM_HEADS,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB_SIZE,
        num_key_value_heads=NUM_KV_HEADS,
        max_position_embeddings=MAX_MODEL_LEN,
        head_dim=HEAD_DIM,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 3, 3],
        },
    )
    drafter = Qwen3_5MTPDraftModel(Qwen3_5MTPConfig(text_config=text_config))
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)),
        lm_head=nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False),
    )
    drafter.bind(target)
    drafter.eval()
    target.model.embed_tokens.apply(lambda x: x.astype(DTYPE))
    target.lm_head.apply(lambda x: x.astype(DTYPE))
    drafter.apply(lambda x: x.astype(DTYPE))
    mx.eval(drafter.parameters(), target.model.embed_tokens.parameters())
    mx.eval(target.lm_head.parameters())
    return drafter


def _proposer() -> tuple[
    TargetDependentARProposer, Qwen3_5MTPDraftModel, KVCacheStorage
]:
    drafter = _drafter()
    reference = deepcopy(drafter)
    config = _grouping_config(BLOCK_SIZE, NUM_BLOCKS)
    config.cache_config.enable_prefix_caching = False
    config.cache_config.mamba_block_size = MAX_MODEL_LEN
    config.cache_config.mamba_page_size_padded = (
        2 * BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM * TORCH_DTYPE.itemsize
    )
    runner = make_stub_runner(
        is_hybrid=True,
        num_layers=4,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        kv_cache_dtype=DTYPE,
        cache_config=config.cache_config,
        hybrid_runtime_plan=make_gdn_hybrid_plan(
            4,
            [3],
            conv_kernel_dim=4,
            conv_dim=128,
            num_v_heads=4,
            value_head_dim=16,
            key_head_dim=16,
            state_dtypes=(TORCH_DTYPE, torch.float32),
        ),
    )
    runner.model_config.max_model_len = MAX_MODEL_LEN
    runner.vllm_config.speculative_config = SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5_mtp")
        ),
    )
    proposer = TargetDependentARProposer(
        adapter=QwenMTPAdapter(drafter),
        runner=runner,
    )
    runner._drafter = proposer
    layers = runner.get_kv_cache_layer_configs()
    assert layers["mtp_layers.0.self_attn"].is_draft
    assert layers["mtp_layers.0.self_attn"].spec == layers["layers.3.self_attn"].spec
    groups = get_kv_cache_groups(config, layers)
    cache = get_kv_cache_config_from_groups(config, groups, num_blocks=NUM_BLOCKS)
    cache.kv_cache_layout = "LBNHC"
    # The target is a stub. Bind the real MTP layer through the hybrid cache path.
    with patch.object(HybridPagedAttentionRuntime, "patch_model", return_value=0):
        runner.initialize_kv_cache(cache)
    return proposer, reference, runner.paged_attention_runtime.storage


def _request(
    token_ids: Sequence[int],
    blocks: Sequence[int],
    *,
    min_tokens: int = 0,
    max_tokens: int | None = None,
    generated_tokens: int = 1,
    structured: bool = False,
    stop_token_ids: Sequence[int] = (),
) -> RequestState:
    return RequestState(
        token_ids=list(token_ids),
        prompt_len=len(token_ids) - generated_tokens,
        block_ids=[list(blocks)],
        generated_tokens=generated_tokens,
        sampling_params=SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            stop_token_ids=list(stop_token_ids) or None,
            structured_outputs=(
                StructuredOutputsParams(json={"type": "object"}) if structured else None
            ),
        ),
    )


def _ctx(
    *,
    hidden: mx.array,
    requests: dict[str, RequestState],
    decode: Sequence[tuple[str, Sequence[int], list[int]]] = (),
    prefill: Sequence[tuple[str, int, Sequence[int], str, int]] = (),
    draft_caps: dict[str, int] | None = None,
) -> ProposeContext:
    decode_reqs = [(rid, requests[rid]) for rid, _, _ in decode]
    segments = SpeculativeDecodeController().build_decode_segments(
        decode_reqs, {rid: drafts for rid, drafts, _ in decode}, {}
    )
    cu_seqlens = [0]
    for segment, (rid, _, sampled) in zip(segments, decode, strict=True):
        cu_seqlens.append(cu_seqlens[-1] + segment.num_query_tokens)
        # The runner commits sampled tokens before handing the batch to the proposer.
        requests[rid].token_ids.extend(sampled)
        requests[rid].generated_tokens += len(sampled)

    prefill_reqs: list[PrefillRequest] = []
    prefill_token_ids: list[int] = []
    prefill_result_modes: list[str] = []
    for req_id, start_pos, chunk, mode, sampled in prefill:
        state = requests[req_id]
        prefill_reqs.append(
            PrefillRequest(
                req_id=req_id,
                token_ids=list(chunk),
                sampling_params=state.sampling_params,
                block_ids=state.block_ids,
                generator=None,
                prompt_len=None if mode == "intermediate" else state.prompt_len,
                start_pos=start_pos,
                full_prompt_token_ids=state.token_ids[: state.prompt_len],
            )
        )
        prefill_token_ids.append(sampled)
        prefill_result_modes.append(mode)
        cu_seqlens.append(cu_seqlens[-1] + len(chunk))

    return ProposeContext(
        target_hidden_states=hidden,
        decode_reqs=decode_reqs,
        decode_segments=segments,
        decode_token_ids=[sampled for _, _, sampled in decode],
        prefill_reqs=prefill_reqs,
        prefill_token_ids=prefill_token_ids,
        prefill_result_modes=prefill_result_modes,
        request_states=requests,
        cu_seqlens=cu_seqlens,
        num_decode_segments=len(segments),
        num_speculative_tokens=K,
        finished_req_ids=set(),
        draft_caps=draft_caps,
    )


def _reference(
    drafter: Qwen3_5MTPDraftModel,
    tokens: Sequence[int],
    hidden: mx.array,
    k: int = K,
) -> tuple[list[int], mx.array, mx.array]:
    cache = drafter.make_cache()
    shifted = mx.array([list(tokens[1:])], dtype=mx.int32)
    h = drafter._forward_hidden(
        drafter._input_embed(shifted) * drafter._input_embed_scale,
        hidden[None],
        cache,
        mx.arange(shifted.shape[1], dtype=mx.int32)[None],
    )
    keys, values = (x[0].transpose(1, 0, 2) for x in cache[0].state)
    cur = h[:, -1:, :]
    drafts: list[int] = []
    for step in range(k):
        tok = int(mx.argmax(drafter._lm_head_fn(cur[0, 0]), axis=-1).item())
        drafts.append(tok)
        if step + 1 < k:
            pos = mx.array([[shifted.shape[1] + step]], dtype=mx.int32)
            tok_arr = mx.array([[tok]], dtype=mx.int32)
            cur = drafter._forward_hidden(
                drafter._input_embed(tok_arr) * drafter._input_embed_scale,
                cur,
                cache,
                pos,
            )
    return drafts, keys, values


def _assert_entries(
    storage: KVCacheStorage,
    blocks: Sequence[int],
    keys: mx.array,
    values: mx.array,
) -> None:
    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache

    paged = MetalPagedKVCache.from_upstream(
        storage, ["mtp_layers.0.self_attn"], dtype=DTYPE
    )
    n = keys.shape[0]
    block = mx.array([blocks[p // BLOCK_SIZE] for p in range(n)])
    offset = mx.array([p % BLOCK_SIZE for p in range(n)])
    for cache, expected in (
        (paged.key_caches[0], keys),
        (paged.value_caches[0], values),
    ):
        got = cache[block, offset].astype(mx.float32)
        assert mx.allclose(
            got, expected.astype(mx.float32), atol=3e-2, rtol=1e-2
        ).item()


def _drafts_of(out: PendingDraftTokens | None) -> dict[str, list[int]]:
    assert isinstance(out, PendingDraftTokens)
    return dict(zip(out.req_ids, out.draft_token_ids, strict=True))


def _hidden(num_positions: int, seed: int) -> mx.array:
    return mx.random.normal(
        (num_positions, HIDDEN_SIZE), key=mx.random.key(seed)
    ).astype(DTYPE)


def test_chunked_prefill_and_verify_match_dense_reference() -> None:
    proposer, drafter, storage = _proposer()
    prompt = [5, 11, 23, 7, 19, 3, 29, 13, 17, 2]
    all_hidden = _hidden(24, seed=1)
    blocks = [0, 1, 2]

    req = _request(prompt, blocks, generated_tokens=0)
    assert (
        proposer.propose(
            _ctx(
                hidden=all_hidden[:6],
                requests={"r0": req},
                prefill=[("r0", 0, prompt[:6], "intermediate", 0)],
            )
        )
        is None
    )

    req.token_ids.append(31)
    req.generated_tokens = 1
    out = proposer.propose(
        _ctx(
            hidden=all_hidden[6:10],
            requests={"r0": req},
            prefill=[("r0", 6, prompt[6:], "final", 31)],
        )
    )
    drafts = _drafts_of(out)["r0"]
    ref_drafts, ref_k, ref_v = _reference(drafter, [*prompt, 31], all_hidden[:10])
    assert drafts == ref_drafts
    _assert_entries(storage, blocks, ref_k, ref_v)

    for accepted, bonus in [(1, 41), (K, 43), (0, 47)]:
        start = len(req.token_ids) - 1
        sampled = [*drafts[:accepted], bonus]
        out = proposer.propose(
            _ctx(
                hidden=all_hidden[start : start + K + 1],
                requests={"r0": req},
                decode=[("r0", drafts, sampled)],
            )
        )
        drafts = _drafts_of(out)["r0"]
        ref_drafts, ref_k, ref_v = _reference(
            drafter, req.token_ids, all_hidden[: len(req.token_ids) - 1]
        )
        assert drafts == ref_drafts
        _assert_entries(storage, blocks, ref_k, ref_v)


def test_mixed_decode_and_prefill_match_dense_with_different_caps() -> None:
    proposer, drafter, storage = _proposer()
    p0 = [4, 8, 12, 16, 20]
    p1 = [9, 18, 27, 36]
    h0 = _hidden(10, seed=2)
    h1 = _hidden(8, seed=3)

    r0 = _request([*p0, 25], [0, 1])
    out0 = proposer.propose(
        _ctx(hidden=h0[:5], requests={"r0": r0}, prefill=[("r0", 0, p0, "final", 25)])
    )
    d0 = _drafts_of(out0)["r0"]

    r1 = _request([*p1, 44], [2, 3])
    packed_hidden = mx.concatenate([h0[5:9], h1[:4]], axis=0)
    out = proposer.propose(
        _ctx(
            hidden=packed_hidden,
            requests={"r0": r0, "r1": r1},
            decode=[("r0", d0, [d0[0], 33])],
            prefill=[("r1", 0, p1, "final", 44)],
            draft_caps={"r0": 1, "r1": K},
        )
    )
    batched = _drafts_of(out)
    ref0, k0, v0 = _reference(drafter, r0.token_ids, h0[:7], k=1)
    ref1, k1, v1 = _reference(drafter, r1.token_ids, h1[:4])
    assert batched["r0"] == ref0
    assert batched["r1"] == ref1
    _assert_entries(storage, [0, 1], k0, v0)
    _assert_entries(storage, [2, 3], k1, v1)


def test_prefix_cache_hit_and_late_eligibility_use_committed_kv() -> None:
    proposer, drafter, storage = _proposer()
    shared = list(range(1, BLOCK_SIZE + 1))
    tail_a = [21, 22, 23]
    # vLLM's one-token MTP hash lookahead requires matching token at BLOCK_SIZE.
    tail_b = [tail_a[0], 32]
    h_shared = _hidden(BLOCK_SIZE, seed=5)
    h_a = _hidden(len(tail_a) + 1, seed=6)
    h_b = _hidden(len(tail_b), seed=7)

    # A grammar blocks drafting but the proposer still commits the KV.
    r0 = _request([*shared, *tail_a, 50], [0, 1], structured=True)
    assert (
        proposer.propose(
            _ctx(
                hidden=mx.concatenate([h_shared, h_a[: len(tail_a)]], axis=0),
                requests={"r0": r0},
                prefill=[("r0", 0, [*shared, *tail_a], "final", 50)],
            )
        )
        is None
    )

    r1 = _request([*shared, *tail_b, 55], [0, 2])
    out = proposer.propose(
        _ctx(
            hidden=h_b,
            requests={"r0": r0, "r1": r1},
            prefill=[("r1", BLOCK_SIZE, tail_b, "final", 55)],
        )
    )
    ref_b, k_b, v_b = _reference(
        drafter,
        [*shared, *tail_b, 55],
        mx.concatenate([h_shared, h_b], axis=0),
    )
    assert _drafts_of(out)["r1"] == ref_b
    _assert_entries(storage, [0, 2], k_b, v_b)

    r0.sampling_params.structured_outputs = None
    out_a = proposer.propose(
        _ctx(
            hidden=h_a[-1:],
            requests={"r0": r0},
            decode=[("r0", (), [51])],
        )
    )
    ref_a, k_a, v_a = _reference(
        drafter, r0.token_ids, mx.concatenate([h_shared, h_a], axis=0)
    )
    assert _drafts_of(out_a)["r0"] == ref_a
    _assert_entries(storage, [0, 1], k_a, v_a)


def test_min_tokens_masks_stop_tokens_in_drafts() -> None:
    """Below min_tokens the drafter masks stop tokens like the sampler does,
    so verification never has to reject a stop token the target suppressed."""
    drafter = _drafter()
    preferred = mx.zeros((VOCAB_SIZE,))
    preferred[5] = 10.0
    preferred[7] = 5.0
    object.__setattr__(
        drafter,
        "_lm_head_fn",
        lambda h: mx.broadcast_to(preferred, (h.shape[0], VOCAB_SIZE)),
    )
    with patch(f"{__name__}._drafter", return_value=drafter):
        proposer, _, _ = _proposer()
    prompt = [(7 * i + 3) % VOCAB_SIZE for i in range(20)] + [11]
    state = _request(
        prompt, [0, 1], min_tokens=3, generated_tokens=0, stop_token_ids=(5,)
    )
    out = proposer.propose(
        _ctx(
            hidden=_hidden(2, seed=7),
            requests={"short": _request(prompt, [2, 3]), "r0": state},
            decode=[("short", (), [17]), ("r0", (), [17])],
            draft_caps={"short": 1, "r0": K},
        )
    )

    # r0 moves to row zero on step two, then reaches its minimum on step three.
    assert _drafts_of(out) == {"short": [5], "r0": [7, 7, 5]}


@pytest.mark.parametrize(
    ("request_kwargs", "draft_caps", "num_blocks", "prompt_len", "expected"),
    [
        ({"max_tokens": 3}, None, 2, BLOCK_SIZE, 1),
        ({"structured": True}, None, 2, BLOCK_SIZE, 0),
        ({}, {"r0": 0}, 2, BLOCK_SIZE, 0),
        ({}, None, 1, BLOCK_SIZE, 1),
        ({}, None, MAX_MODEL_LEN // BLOCK_SIZE, MAX_MODEL_LEN - 2, 1),
    ],
    ids=["max_tokens", "structured", "zero_cap", "lookahead_writable", "model_limit"],
)
def test_draft_length_bounds(
    request_kwargs: dict,
    draft_caps: dict[str, int] | None,
    num_blocks: int,
    prompt_len: int,
    expected: int,
) -> None:
    proposer, _, _ = _proposer()
    prompt = [2] * prompt_len
    blocks = range(num_blocks)
    req = _request([*prompt, 40], blocks, **request_kwargs)
    out = proposer.propose(
        _ctx(
            hidden=_hidden(len(prompt), seed=9),
            requests={"r0": req},
            prefill=[("r0", 0, prompt, "final", 40)],
            draft_caps=draft_caps,
        )
    )
    if expected == 0:
        assert out is None
    else:
        assert len(_drafts_of(out)["r0"]) == expected


@pytest.mark.parametrize("field", ["hidden_size", "vocab_size"])
def test_rejects_mismatched_split_drafter(tmp_path, field) -> None:
    drafter = _drafter()
    runner = make_stub_runner(
        model_args={"hidden_size": HIDDEN_SIZE, "vocab_size": VOCAB_SIZE},
        model=SimpleNamespace(embed_tokens=drafter._input_embed),
    )
    runner.model_args[field] *= 2
    runner.vllm_config.speculative_config = SimpleNamespace(
        draft_load_config=None,
        draft_model_config=SimpleNamespace(
            model=str(tmp_path), revision=None, hf_token=None
        ),
    )
    with (
        patch(
            "mlx_vlm.speculative.drafters.load_drafter", return_value=(drafter, "mtp")
        ),
        pytest.raises(ValueError, match=field),
    ):
        build_qwen_mtp_proposer(runner)
