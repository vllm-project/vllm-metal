# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 DSpark paged adapter, proposer, and vLLM config."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel
from safetensors.numpy import save_file
from vllm.models.inkling2.configs import Inkling2DSparkConfig, Inkling2LoopMMConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

from tests.stub_runner import _grouping_config
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.inkling2 import Inkling2Plan
from vllm_metal.patches.inkling2_registry import MetalInkling2DSparkSpeculatorConfig
from vllm_metal.v1.block_draft_proposer import BlockDraftProposer
from vllm_metal.v1.inkling2_dspark import (
    Inkling2DSparkModel,
    inkling2_dspark_spec,
    load_inkling2_dspark,
    parse_inkling2_dspark_config,
)
from vllm_metal.v1.model_runner import RequestState
from vllm_metal.v1.proposer import ProposeContext
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController


def _tiny_raw_config(*, hidden_size: int = 128, intermediate_size: int = 256) -> dict:
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "quantization_config": {"quant_method": "modelopt"},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": hidden_size,
            "num_hidden_layers": 4,
            "vocab_size": 96,
            "unpadded_vocab_size": 80,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "swa_num_attention_heads": 2,
            "swa_num_key_value_heads": 1,
            "swa_head_dim": 128,
            "sliding_window_size": 8,
            "local_layer_ids": [0, 1, 3],
            "d_rel": 4,
            "rel_extent": 8,
            "log_scaling_n_floor": 16,
            "n_layers_per_attn_res_block": 1,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "intermediate_size": 64,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": 8,
                "is_varloop": False,
            },
        },
        "mtp_config": {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "max_position_embeddings": 64,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 8,
            "block_size": 6,
            "markov_rank": 16,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [1, 4, 7, 8],
        },
    }


def _keep_target_fp32(path: str) -> bool:
    return any(
        s in path
        for s in (
            ".query",
            "message_queries",
            "gate_weight",
            "e_score_correction_bias",
            "weight_scale_2",
        )
    )


@pytest.fixture
def tiny_inkling2_pair():
    mx.random.seed(7)
    raw = _tiny_raw_config()
    target_cfg = TextConfig.from_dict(raw["text_config"])
    target = LanguageModel(target_cfg)
    target.load_weights(
        [
            (
                name,
                (mx.random.normal(val.shape) * 0.08).astype(
                    mx.float32 if _keep_target_fp32(name) else mx.bfloat16
                ),
            )
            for name, val in tree_flatten(target.parameters())
        ]
    )
    target.eval()

    cfg = parse_inkling2_dspark_config(raw)
    draft = Inkling2DSparkModel(cfg)
    draft_weights = [
        (name, (mx.random.normal(val.shape) * 0.08).astype(mx.bfloat16))
        for name, val in tree_flatten(draft.parameters())
    ]
    draft.load_weights(draft_weights, strict=True)
    draft.eval()
    draft.bind(target)

    mx.eval(target.parameters(), draft.parameters())
    return raw, target, draft


def bind_to_inkling2_groups(proposer: BlockDraftProposer, raw: dict, dtype) -> int:
    """Bind the draft layers beside a tiny Inkling 2 target's scheduler groups."""
    plan = Inkling2Plan.from_config(TextConfig.from_dict(raw["text_config"]))
    configs = plan.cache_layer_configs(8, dtype)
    full = FullAttentionManager.config()
    for name, spec in proposer.kv_specs(8).items():
        configs[name] = KVCacheLayerConfig(full, spec, is_draft=True)
    grouping = _grouping_config(8, 256)
    kv_cfg = get_kv_cache_config_from_groups(
        grouping, get_kv_cache_groups(grouping, configs), num_blocks=256
    )
    kv_cfg.kv_cache_layout = "LBNHC"
    draft_groups = tuple(
        dict.fromkeys(
            idx
            for name in proposer.layer_names
            for idx, group in enumerate(kv_cfg.kv_cache_groups)
            if name in group.layer_names
        )
    )
    proposer.bind_cache(
        KVCacheStorage(kv_cfg), group_index=draft_groups, max_model_len=64
    )
    return len(kv_cfg.kv_cache_groups)


def propose_after_prefixes(
    proposer: BlockDraftProposer,
    num_groups: int,
    features_by_req: list[list[mx.array]],
    anchors: list[int],
    width: int,
):
    """Commit each request's prefix as one decode segment, then draft once."""
    req_ids = [f"r{i}" for i in range(len(anchors))]
    lengths = [feats[0].shape[1] for feats in features_by_req]
    states, segments, row = {}, [], 0
    for i, (req_id, length) in enumerate(zip(req_ids, lengths, strict=True)):
        blocks = [
            [1 + (i * num_groups + g) * 9 + b for b in range(9)]
            for g in range(num_groups)
        ]
        states[req_id] = RequestState(
            token_ids=[1] * length + [anchors[i]],
            prompt_len=length,
            block_ids=blocks,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=32),
            generated_tokens=1,
        )
        segments.append(
            PagedDecodeSegment(
                req_id=req_id,
                block_ids=blocks,
                cache_start_pos=0,
                start_row=row,
                num_query_tokens=length,
                input_token_ids=[1] * length,
                draft_token_ids=(1,) * (length - 1),
            )
        )
        row += length
    return proposer.propose(
        ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=tuple(
                mx.concatenate([feats[t][0] for feats in features_by_req], axis=0)
                for t in range(len(features_by_req[0]))
            ),
            decode_reqs=[(req_id, states[req_id]) for req_id in req_ids],
            decode_segments=segments,
            decode_token_ids=[[1] * length for length in lengths],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states=states,
            cu_seqlens=[0, *np.cumsum(lengths).tolist()],
            num_decode_segments=len(segments),
            num_speculative_tokens=width,
            finished_req_ids=set(),
        )
    )


def _features(cfg, lengths: list[int]) -> list[list[mx.array]]:
    return [
        [
            (mx.random.normal((1, length, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
            for _ in cfg.target_layer_ids
        ]
        for length in lengths
    ]


def test_paged_dspark_matches_mlx_vlm_reference(tiny_inkling2_pair):
    raw, target, draft = tiny_inkling2_pair
    cfg = draft.config
    # Prefix length 11 exceeds sliding_window_size=8 on local layers [0, 2]
    # while layer 1 attends over the full 11-token prefix + 6-token block.
    features_by_req = _features(cfg, [11, 6])
    anchors = [17, 42]
    for num_draft_tokens in (cfg.block_size - 1, 2):
        expected = []
        for anchor, feats in zip(anchors, features_by_req, strict=True):
            ids = draft.draft_block(
                anchor,
                mx.concatenate(feats, axis=-1),
                draft.make_cache(),
                num_draft_tokens + 1,
                lambda logits: mx.argmax(logits, axis=-1),
            )
            expected.append(np.array(ids)[0])
        proposer = BlockDraftProposer(
            inkling2_dspark_spec(draft, target_model=target),
            num_draft_tokens=num_draft_tokens,
            controller=SpeculativeDecodeController(),
        )
        num_groups = bind_to_inkling2_groups(proposer, raw, torch.bfloat16)
        proposed = propose_after_prefixes(
            proposer, num_groups, features_by_req, anchors, num_draft_tokens
        )
        assert proposed is not None and proposed.req_ids == ["r0", "r1"]
        for got, want in zip(proposed.draft_token_ids, expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_request_without_full_block_room_stays_target_only(tiny_inkling2_pair):
    """Inkling 2 drafts every trained block slot, even for a narrower K."""
    raw, target, draft = tiny_inkling2_pair
    cfg = draft.config
    proposer = BlockDraftProposer(
        inkling2_dspark_spec(draft, target_model=target),
        num_draft_tokens=2,
        controller=SpeculativeDecodeController(),
    )
    num_groups = bind_to_inkling2_groups(proposer, raw, torch.bfloat16)
    # 60 + K + 1 fits max_model_len=64, but the 6-slot block does not.
    proposed = propose_after_prefixes(
        proposer, num_groups, _features(cfg, [60, 11]), [17, 42], 2
    )
    assert proposed is not None and proposed.req_ids == ["r1"]
    assert proposer._valid_ends == {"r0": 60, "r1": 11}


def test_load_bundled_mtp_safetensors_and_profile(tmp_path: Path, tiny_inkling2_pair):
    raw, target, draft = tiny_inkling2_pair
    # Bundled checkpoints ship target shards beside the draft's mtp.safetensors.
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"unused")
    tensors = {
        name: np.array(val.astype(mx.float32)).astype(np.float16)
        for name, val in tree_flatten(draft.parameters())
    }
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    loaded = load_inkling2_dspark(tmp_path, target_config=raw)
    assert loaded.mask_embed.dtype == mx.float16
    spec = inkling2_dspark_spec(loaded, target_model=target)
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=3, controller=SpeculativeDecodeController()
    )
    proposer.profile(
        tuple(mx.zeros((4, 128), dtype=mx.float16) for _ in range(4)),
        max_num_seqs=2,
    )
    assert spec.capture_factory(target).layer_ids == (1, 4, 7, 8)


def test_vllm_dspark_config_reserves_full_block_lookahead():
    """The draft writes every trained block slot, so vLLM must reserve them."""
    draft_hf = Inkling2DSparkConfig.from_target(
        Inkling2LoopMMConfig(**_tiny_raw_config())
    )
    assert draft_hf.dspark_block_size == 5
    fake_spec = SimpleNamespace(
        num_speculative_tokens=2,
        prefill_context_kv_only=False,
        draft_model_config=SimpleNamespace(hf_config=draft_hf),
        enable_adaptive_verification=False,
    )
    config = MetalInkling2DSparkSpeculatorConfig(fake_spec)
    assert config.num_lookahead_tokens == 6


@pytest.mark.parametrize(
    "spec_quantization,draft_quantization,rejected",
    [
        (None, None, False),
        ("inkling2", "inkling2", False),
        ("fp8", "inkling2", True),
        (None, "fp8", True),
    ],
)
def test_bundled_draft_accepts_only_the_target_checkpoint_quantization(
    monkeypatch, spec_quantization, draft_quantization, rejected
):
    """vLLM copies the target's method onto a bundled draft; nothing else passes."""
    runner = _bundled_runner(
        spec_quantization=spec_quantization,
        draft_quantization=draft_quantization,
        target_quantization="inkling2",
    )
    _stop_at_checkpoint_loading(monkeypatch)
    with pytest.raises(NotImplementedError if rejected else _LoadingReachedError):
        BlockDraftProposer.build(runner)


class _NoWeightProjection(nn.Module):
    """Stands in for a GGUF projection, which exposes no ``weight``."""

    def __call__(self, x):
        return x


@pytest.mark.parametrize(
    "is_inkling2,lm_head,target_revision,draft_revision,error",
    [
        (True, _NoWeightProjection(), None, None, NotImplementedError),
        (True, nn.Linear(4, 4), "abc123", None, ValueError),
        (False, nn.Linear(4, 4), "abc123", None, ValueError),
        (True, nn.Linear(4, 4), "abc123", "abc123", None),
        (False, nn.Linear(4, 4), "abc123", "abc123", None),
    ],
)
def test_bundled_draft_checks_target_head_and_revision_before_loading(
    monkeypatch, is_inkling2, lm_head, target_revision, draft_revision, error
):
    runner = _bundled_runner(
        is_inkling2=is_inkling2,
        lm_head=lm_head,
        target_revision=target_revision,
        draft_revision=draft_revision,
    )
    _stop_at_checkpoint_loading(monkeypatch)
    with pytest.raises(error or _LoadingReachedError):
        BlockDraftProposer.build(runner)


class _LoadingReachedError(Exception):
    pass


def _stop_at_checkpoint_loading(monkeypatch):
    def checkpoint_path(*args, **kwargs):
        raise _LoadingReachedError

    monkeypatch.setattr(BlockDraftProposer, "_checkpoint_path", checkpoint_path)


def _bundled_runner(
    *,
    is_inkling2=True,
    spec_quantization=None,
    draft_quantization=None,
    target_quantization=None,
    lm_head=None,
    target_revision=None,
    draft_revision=None,
):
    """A runner whose DSpark draft ships inside its target checkpoint."""
    spec = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(
            model="inkling",
            hf_config=SimpleNamespace(),
            quantization=draft_quantization,
            revision=draft_revision,
        ),
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
        dspark_draft_topk=None,
        quantization=spec_quantization,
        kv_cache_dtype=None,
    )
    return SimpleNamespace(
        vllm_config=SimpleNamespace(speculative_config=spec, additional_config={}),
        model_config=SimpleNamespace(
            model="inkling", quantization=target_quantization, revision=target_revision
        ),
        inkling2_plan=object() if is_inkling2 else None,
        kv_cache_dtype=mx.bfloat16,
        _forward_model=SimpleNamespace(
            lm_head=lm_head if lm_head is not None else nn.Linear(4, 4)
        ),
    )


def test_target_check_compares_unpadded_vocabulary():
    """The runner rewrites the target's vocab_size to the unpadded size."""
    raw = _tiny_raw_config()
    text = raw["text_config"]
    runtime_args = {**text, "vocab_size": text["unpadded_vocab_size"]}
    parse_inkling2_dspark_config(raw, target_config=runtime_args)
    with pytest.raises(ValueError, match="unpadded_vocab_size"):
        parse_inkling2_dspark_config(
            raw,
            target_config={**runtime_args, "vocab_size": 79, "unpadded_vocab_size": 79},
        )
