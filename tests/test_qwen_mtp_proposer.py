# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for TargetDependentARProposer and Qwen3.5 MTP adapter."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
)

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.v1.cache_policy import ModelCachePolicy
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
)
from vllm_metal.v1.spec_decode.proposer import PendingDraftTokens, ProposeContext
from vllm_metal.v1.spec_decode.qwen_mtp import (
    QwenMTPAdapter,
    _validate_target_dims,
)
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
    mx.random.seed(0)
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
        full_attention_interval=4,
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


def _storage(
    layer_names: Sequence[str] = ("layers.3.self_attn", "mtp_layers.0.self_attn"),
) -> KVCacheStorage:
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        dtype=TORCH_DTYPE,
    )
    names = list(layer_names)
    page_bytes = spec.page_size_bytes
    layer_bytes = NUM_BLOCKS * page_bytes
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(names) * layer_bytes,
                layers=names,
                block_stride=page_bytes,
                layer_stride=layer_bytes,
            )
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {name: FullAttentionManager.layer_config(spec) for name in names}
            )
        ],
        kv_cache_layout="LBNHC",
    )
    return KVCacheStorage(config)


def _proposer(
    *,
    merge_verify_windows: bool = True,
    runner_groups: tuple[int, ...] = (0,),
    ineligible: set[str] | None = None,
) -> tuple[TargetDependentARProposer, Qwen3_5MTPDraftModel, KVCacheStorage]:
    drafter = _drafter()
    storage = _storage()
    runner = SimpleNamespace(
        kv_cache_dtype=DTYPE,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        _paged_scheduler_group_indices=runner_groups,
        merge_verify_windows=merge_verify_windows,
    )
    blocked = ineligible if ineligible is not None else set()

    class _Controller(SpeculativeDecodeController):
        def can_draft(self, request_state, sampled_ids) -> bool:
            if getattr(request_state, "_req_id", None) in blocked:
                return False
            return super().can_draft(request_state, sampled_ids)

    proposer = TargetDependentARProposer(
        adapter=QwenMTPAdapter(drafter),
        runner=runner,  # type: ignore[arg-type]
        controller=_Controller(),
    )
    proposer.bind_cache(storage, group_index=(0,), max_model_len=MAX_MODEL_LEN)
    return proposer, drafter, storage


def _request(
    req_id: str,
    token_ids: Sequence[int],
    blocks: Sequence[int],
    *,
    max_tokens: int | None = None,
    generated_tokens: int = 1,
    structured: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        _req_id=req_id,
        token_ids=list(token_ids),
        block_ids=[list(blocks)],
        generated_tokens=generated_tokens,
        sampling_params=SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            structured_outputs=(
                StructuredOutputsParams(json={"type": "object"}) if structured else None
            ),
        ),
    )


def _ctx(
    *,
    hidden: mx.array,
    requests: dict[str, SimpleNamespace],
    decode: Sequence[tuple[str, int, Sequence[int], Sequence[int]]] = (),
    prefill: Sequence[tuple[str, int, Sequence[int], str, int]] = (),
    k: int = K,
    draft_caps: dict[str, int] | None = None,
) -> ProposeContext:
    decode_reqs: list[tuple[str, SimpleNamespace]] = []
    decode_segments: list[PagedDecodeSegment] = []
    decode_token_ids: list[list[int]] = []
    cu_seqlens = [0]
    for req_id, start_pos, drafts, sampled in decode:
        state = requests[req_id]
        span = (state.token_ids[start_pos], *drafts)
        decode_reqs.append((req_id, state))
        decode_segments.append(
            PagedDecodeSegment(
                req_id=req_id,
                input_token_ids=span,
                start_row=cu_seqlens[-1],
                num_query_tokens=len(span),
                draft_token_ids=tuple(drafts),
                cache_start_pos=start_pos,
                block_ids=tuple(tuple(g) for g in state.block_ids),
            )
        )
        decode_token_ids.append(list(sampled))
        cu_seqlens.append(cu_seqlens[-1] + len(span))

    prefill_reqs: list[SimpleNamespace] = []
    prefill_token_ids: list[int] = []
    prefill_result_modes: list[str] = []
    for req_id, start_pos, chunk, mode, sampled in prefill:
        state = requests[req_id]
        prefill_reqs.append(
            SimpleNamespace(
                req_id=req_id,
                token_ids=list(chunk),
                block_ids=[list(g) for g in state.block_ids],
                start_pos=start_pos,
            )
        )
        prefill_token_ids.append(sampled)
        prefill_result_modes.append(mode)
        cu_seqlens.append(cu_seqlens[-1] + len(chunk))

    return ProposeContext(
        target_hidden_states=hidden,
        decode_reqs=decode_reqs,  # type: ignore[arg-type]
        decode_segments=decode_segments,
        decode_token_ids=decode_token_ids,
        prefill_reqs=prefill_reqs,  # type: ignore[arg-type]
        prefill_token_ids=prefill_token_ids,
        prefill_result_modes=prefill_result_modes,
        request_states=requests,  # type: ignore[arg-type]
        cu_seqlens=cu_seqlens,
        num_decode_segments=len(decode_segments),
        num_speculative_tokens=k,
        finished_req_ids=set(),
        draft_caps=draft_caps,
    )


def _reference(
    drafter: Qwen3_5MTPDraftModel,
    tokens: Sequence[int],
    hidden: mx.array,
    k: int = K,
) -> tuple[list[int], mx.array, mx.array]:
    """Unpaged dense reference returning ``(drafts, committed_keys, committed_values)``."""
    fresh = _drafter()
    fresh.update(drafter.parameters())
    fresh.bind(
        SimpleNamespace(
            model=SimpleNamespace(embed_tokens=drafter._input_embed),
            lm_head=drafter._lm_head_fn,
        )
    )
    cache = fresh.make_cache()
    shifted = mx.array([list(tokens[1:])], dtype=mx.int32)
    h = fresh._forward_hidden(
        fresh._input_embed(shifted) * fresh._input_embed_scale,
        hidden[None],
        cache,
        mx.arange(shifted.shape[1], dtype=mx.int32)[None],
    )
    keys, values = (x[0].transpose(1, 0, 2) for x in cache[0].state)
    cur = h[:, -1:, :]
    drafts: list[int] = []
    for step in range(k):
        tok = int(mx.argmax(fresh._lm_head_fn(cur[0, 0]), axis=-1).item())
        drafts.append(tok)
        if step + 1 < k:
            pos = mx.array([[shifted.shape[1] + step]], dtype=mx.int32)
            tok_arr = mx.array([[tok]], dtype=mx.int32)
            cur = fresh._forward_hidden(
                fresh._input_embed(tok_arr) * fresh._input_embed_scale,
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
    """Assert paged MTP K/V entries match the dense reference directly."""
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


@pytest.mark.parametrize("merge_verify_windows", [True, False])
def test_chunked_prefill_and_verify_match_dense_reference(
    merge_verify_windows: bool,
) -> None:
    """Chunked prefill, partial accept, full accept, and zero accept match dense AR."""
    proposer, drafter, storage = _proposer(merge_verify_windows=merge_verify_windows)
    prompt = [5, 11, 23, 7, 19, 3, 29, 13, 17, 2]
    all_hidden = _hidden(24, seed=1)
    blocks = [0, 1, 2]

    # Intermediate chunk [0:6] writes shifted KV and returns None.
    req = _request("r0", prompt, blocks, generated_tokens=0)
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

    # Final chunk [6:10] samples token 31 -> drafts K tokens.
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

    # Partial accept (1 draft accepted + bonus 41; rejected drafts overwritten).
    req.token_ids.extend([drafts[0], 41])
    req.generated_tokens += 2
    out = proposer.propose(
        _ctx(
            hidden=all_hidden[10:14],
            requests={"r0": req},
            decode=[("r0", 10, drafts, [drafts[0], 41])],
        )
    )
    drafts = _drafts_of(out)["r0"]
    ref_drafts, ref_k, ref_v = _reference(drafter, req.token_ids, all_hidden[:12])
    assert drafts == ref_drafts
    _assert_entries(storage, blocks, ref_k, ref_v)

    # Full accept (all K drafts + bonus 43).
    req.token_ids.extend([*drafts, 43])
    req.generated_tokens += K + 1
    out = proposer.propose(
        _ctx(
            hidden=all_hidden[12 : 12 + K + 1],
            requests={"r0": req},
            decode=[("r0", 12, drafts, [*drafts, 43])],
        )
    )
    drafts = _drafts_of(out)["r0"]
    ref_drafts, ref_k, ref_v = _reference(
        drafter, req.token_ids, all_hidden[: 12 + K + 1]
    )
    assert drafts == ref_drafts
    _assert_entries(storage, blocks, ref_k, ref_v)

    # Zero accept (0 drafts accepted, correction token 47).
    pos = 12 + K + 1
    req.token_ids.append(47)
    req.generated_tokens += 1
    out = proposer.propose(
        _ctx(
            hidden=all_hidden[pos : pos + K + 1],
            requests={"r0": req},
            decode=[("r0", pos, drafts, [47])],
        )
    )
    ref_drafts, ref_k, ref_v = _reference(drafter, req.token_ids, all_hidden[: pos + 1])
    assert _drafts_of(out)["r0"] == ref_drafts
    _assert_entries(storage, blocks, ref_k, ref_v)


def test_batched_mixed_and_ragged_caps_match_standalone() -> None:
    """Mixed decode+prefill batch with heterogeneous draft caps matches solo runs."""
    proposer, drafter, storage = _proposer()
    p0 = [4, 8, 12, 16, 20]
    p1 = [9, 18, 27, 36]
    h0 = _hidden(10, seed=2)
    h1 = _hidden(8, seed=3)

    r0 = _request("r0", [*p0, 25], [0, 1])
    out0 = proposer.propose(
        _ctx(hidden=h0[:5], requests={"r0": r0}, prefill=[("r0", 0, p0, "final", 25)])
    )
    d0 = _drafts_of(out0)["r0"]

    # Step 2 mixes r0 decode (partial accept, capped to 1) with r1 prefill (k=3).
    r0.token_ids.extend([d0[0], 33])
    r0.generated_tokens += 2
    r1 = _request("r1", [*p1, 44], [2, 3])
    packed_hidden = mx.concatenate([h0[5:9], h1[:4]], axis=0)
    out = proposer.propose(
        _ctx(
            hidden=packed_hidden,
            requests={"r0": r0, "r1": r1},
            decode=[("r0", 5, d0, [d0[0], 33])],
            prefill=[("r1", 0, p1, "final", 44)],
            draft_caps={"r0": 1, "r1": K},
        )
    )
    batched = _drafts_of(out)
    ref0, k0, v0 = _reference(drafter, r0.token_ids, h0[:7], k=1)
    ref1, k1, v1 = _reference(drafter, r1.token_ids, h1[:4], k=K)
    assert batched["r0"] == ref0
    assert batched["r1"] == ref1
    _assert_entries(storage, [0, 1], k0, v0)
    _assert_entries(storage, [2, 3], k1, v1)


def test_prefix_cache_hit_and_late_eligibility_use_committed_kv() -> None:
    """A prefix hit reuses cached MTP blocks; an ineligible request still commits KV."""
    blocked = {"r0"}
    proposer, drafter, storage = _proposer(ineligible=blocked)
    shared = list(range(1, BLOCK_SIZE + 1))
    tail_a = [21, 22, 23]
    # vLLM's one-token MTP hash lookahead requires matching token at BLOCK_SIZE.
    tail_b = [tail_a[0], 32]
    h_shared = _hidden(BLOCK_SIZE, seed=5)
    h_a = _hidden(len(tail_a) + 1, seed=6)
    h_b = _hidden(len(tail_b), seed=7)

    # r0 is initially ineligible (e.g. min_tokens): ingests all rows, drafts none.
    r0 = _request("r0", [*shared, *tail_a, 50], [0, 1])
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

    # r1 reuses block 0 (prefix hit starting at BLOCK_SIZE) and drafts immediately.
    r1 = _request("r1", [*shared, *tail_b, 55], [0, 2])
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

    # Once r0 becomes eligible, its committed KV produces dense-equivalent drafts.
    blocked.clear()
    pos_a = BLOCK_SIZE + len(tail_a)
    r0.token_ids.append(51)
    r0.generated_tokens += 1
    out_a = proposer.propose(
        _ctx(
            hidden=h_a[len(tail_a) : len(tail_a) + 1],
            requests={"r0": r0},
            decode=[("r0", pos_a, (), [51])],
        )
    )
    ref_a, k_a, v_a = _reference(
        drafter, r0.token_ids, mx.concatenate([h_shared, h_a], axis=0)
    )
    assert _drafts_of(out_a)["r0"] == ref_a
    _assert_entries(storage, [0, 1], k_a, v_a)


@pytest.mark.parametrize(
    ("request_kwargs", "draft_caps", "blocks", "expected"),
    [
        ({"max_tokens": 3, "generated_tokens": 1}, None, [0, 1], 1),
        ({"structured": True}, None, [0, 1], 0),
        ({}, {"r0": 2}, [0, 1], 2),
        ({}, {"r0": 0}, [0, 1], 0),
        # Only 1 block (16 slots); position=15 leaves writable=1 slot.
        ({}, None, [0], 1),
    ],
    ids=["max_tokens", "structured", "cap_2", "cap_0", "lookahead_writable"],
)
def test_draft_length_bounds(
    request_kwargs: dict,
    draft_caps: dict[str, int] | None,
    blocks: list[int],
    expected: int,
) -> None:
    proposer, _, _ = _proposer()
    prompt = list(range(1, BLOCK_SIZE + 1))
    req = _request("r0", [*prompt, 40], blocks, **request_kwargs)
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


def test_bind_cache_requires_target_attention_group() -> None:
    drafter = _drafter()
    storage = _storage()
    runner = SimpleNamespace(
        kv_cache_dtype=DTYPE,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        _paged_scheduler_group_indices=(0,),
        merge_verify_windows=True,
    )
    proposer = TargetDependentARProposer(
        adapter=QwenMTPAdapter(drafter),
        runner=runner,  # type: ignore[arg-type]
        controller=SpeculativeDecodeController(),
    )
    with pytest.raises(NotImplementedError, match="target's attention"):
        proposer.bind_cache(storage, group_index=(1,), max_model_len=MAX_MODEL_LEN)


def test_validate_target_dims_rejects_mismatched_split_drafter() -> None:
    drafter = _drafter()
    with pytest.raises(ValueError, match="hidden_size"):
        _validate_target_dims(
            drafter,
            SimpleNamespace(model_args={"hidden_size": HIDDEN_SIZE * 2}),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="vocab_size"):
        _validate_target_dims(
            drafter,
            SimpleNamespace(
                model_args={"hidden_size": HIDDEN_SIZE, "vocab_size": VOCAB_SIZE * 2}
            ),  # type: ignore[arg-type]
        )


def test_hybrid_cache_policy_includes_mtp_layer_spec() -> None:
    """Hybrid cache planning emits mtp_layers.0.self_attn alongside target attention."""
    from vllm_metal.attention.runtime.families.gdn import build_gdn_hybrid_plan

    drafter = _drafter()
    plan = build_gdn_hybrid_plan(
        {
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
        },
        num_layers=4,
        state_dtypes=(TORCH_DTYPE, torch.float32),
    )
    runner = SimpleNamespace(
        _pooling_backend=None,
        inkling2_plan=None,
        kv_cache_dtype=DTYPE,
        cache_config=SimpleNamespace(
            block_size=BLOCK_SIZE,
            enable_prefix_caching=False,
            mamba_block_size=MAX_MODEL_LEN,
            mamba_page_size_padded=None,
        ),
        model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
        num_layers=4,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        kv_heads_per_layer=None,
        head_dim_per_layer=None,
        sliding_window_per_layer=None,
        _yoco_cache_mapping=None,
        is_mla=False,
        is_hybrid=True,
        hybrid_runtime_plan=plan,
        _draft_dims=None,
        _drafter=None,
    )
    runner._drafter = TargetDependentARProposer(
        adapter=QwenMTPAdapter(drafter),
        runner=runner,  # type: ignore[arg-type]
        controller=SpeculativeDecodeController(),
    )
    policy = ModelCachePolicy(runner, SimpleNamespace())  # type: ignore[arg-type]
    layer_configs = policy.get_kv_cache_layer_configs()

    assert "mtp_layers.0.self_attn" in layer_configs
    assert layer_configs["mtp_layers.0.self_attn"].is_draft is True
    assert layer_configs["mtp_layers.0.self_attn"].spec == (
        layer_configs["layers.3.self_attn"].spec
    )
