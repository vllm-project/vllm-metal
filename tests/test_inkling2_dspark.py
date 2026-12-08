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
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.inkling2 import Inkling2Plan
from vllm_metal.compat import register_model_compat
from vllm_metal.patches.inkling2_config import (
    Inkling2LoopConfig,
    get_inkling2_dspark_config,
)
from vllm_metal.v1.block_draft_paged import BlockDraftPagedCache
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


def test_config_validation():
    raw = _tiny_raw_config()
    cfg = parse_inkling2_dspark_config(raw, target_config=raw)
    assert len(cfg.text_config.layer_indices) == 8

    bad_head = _tiny_raw_config()
    bad_head["mtp_config"]["markov_head_type"] = "vanilla"
    with pytest.raises(ValueError, match="Unsupported Inkling 2 mtp_config"):
        parse_inkling2_dspark_config(bad_head)

    bad_taps = _tiny_raw_config()
    bad_taps["mtp_config"]["target_layer_ids"] = [1, 4, 7]
    with pytest.raises(ValueError, match="target_layer_ids"):
        parse_inkling2_dspark_config(bad_taps)

    missing_vocab = _tiny_raw_config()
    del missing_vocab["text_config"]["vocab_size"]
    with pytest.raises(ValueError, match="vocab_size"):
        get_inkling2_dspark_config(Inkling2LoopConfig(**missing_vocab))


def test_paged_dspark_matches_mlx_vlm_reference(tiny_inkling2_pair):
    raw, target, draft = tiny_inkling2_pair
    cfg = draft.config
    num_taps = len(cfg.target_layer_ids)
    # Prefix length 11 exceeds sliding_window_size=8 on local layers [0, 2]
    # while layer 1 attends over the full 11-token prefix + 6-token block.
    lengths = [11, 6]
    features_by_req = [
        [
            (mx.random.normal((1, length, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
            for _ in range(num_taps)
        ]
        for length in lengths
    ]
    anchors = [17, 42]

    def sampler(logits: mx.array) -> mx.array:
        return mx.argmax(logits, axis=-1)

    for num_draft_tokens in (cfg.block_size - 1, 2):
        ref_rows = []
        for anchor, req_feats in zip(anchors, features_by_req, strict=True):
            packed_hidden = mx.concatenate(req_feats, axis=-1)
            cache = draft.make_cache()
            ids = draft.draft_block(
                anchor,
                packed_hidden,
                cache,
                cfg.block_size if num_draft_tokens == cfg.block_size - 1 else 3,
                sampler,
            )
            mx.eval(ids)
            ref_rows.append(np.array(ids)[0])

        plan = Inkling2Plan.from_config(TextConfig.from_dict(raw["text_config"]))
        specs = plan.cache_specs(8, torch.bfloat16)
        proposer = BlockDraftProposer(
            inkling2_dspark_spec(draft, target_model=target),
            num_draft_tokens=num_draft_tokens,
            controller=SpeculativeDecodeController(),
        )
        specs.update(proposer.kv_specs(8))
        grouping = _grouping_config(8, 256)
        groups = get_kv_cache_groups(grouping, specs)
        kv_cfg = get_kv_cache_config_from_groups(
            grouping,
            groups,
            256 * max(s.page_size_bytes for s in specs.values()) * len(specs),
        )
        kv_cfg.kv_cache_layout = "LBNHC"
        storage = KVCacheStorage(kv_cfg)
        draft_groups = tuple(
            dict.fromkeys(
                idx
                for name in proposer.layer_names
                for idx, g in enumerate(kv_cfg.kv_cache_groups)
                if name in g.layer_names
            )
        )
        proposer.bind_cache(
            storage,
            group_index=draft_groups[0] if len(draft_groups) == 1 else draft_groups,
            max_model_len=64,
        )
        assert isinstance(proposer.cache, BlockDraftPagedCache)

        packed_taps = tuple(
            mx.concatenate([features_by_req[0][t][0], features_by_req[1][t][0]], axis=0)
            for t in range(num_taps)
        )
        num_groups = len(kv_cfg.kv_cache_groups)
        req0_blocks = [[1 + g * 4 + b for b in range(3)] for g in range(num_groups)]
        req1_blocks = [[64 + g * 4 + b for b in range(3)] for g in range(num_groups)]
        req_states = {
            "r0": RequestState(
                token_ids=[1] * lengths[0] + [anchors[0]],
                prompt_len=lengths[0],
                block_ids=req0_blocks,
                sampling_params=SamplingParams(temperature=0.0, max_tokens=32),
                generated_tokens=1,
            ),
            "r1": RequestState(
                token_ids=[2] * lengths[1] + [anchors[1]],
                prompt_len=lengths[1],
                block_ids=req1_blocks,
                sampling_params=SamplingParams(temperature=0.0, max_tokens=32),
                generated_tokens=1,
            ),
        }
        decode_segments = [
            PagedDecodeSegment(
                req_id="r0",
                block_ids=req0_blocks,
                cache_start_pos=0,
                start_row=0,
                num_query_tokens=lengths[0],
                input_token_ids=[1] * lengths[0],
                draft_token_ids=(1,) * (lengths[0] - 1),
            ),
            PagedDecodeSegment(
                req_id="r1",
                block_ids=req1_blocks,
                cache_start_pos=0,
                start_row=lengths[0],
                num_query_tokens=lengths[1],
                input_token_ids=[2] * lengths[1],
                draft_token_ids=(2,) * (lengths[1] - 1),
            ),
        ]
        ctx = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=packed_taps,
            decode_reqs=[("r0", req_states["r0"]), ("r1", req_states["r1"])],
            decode_segments=decode_segments,
            decode_token_ids=[[1] * lengths[0], [2] * lengths[1]],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states=req_states,
            cu_seqlens=[0, lengths[0], lengths[0] + lengths[1]],
            num_decode_segments=2,
            num_speculative_tokens=num_draft_tokens,
            finished_req_ids=set(),
        )
        proposed = proposer.propose(ctx)
        assert proposed is not None
        assert proposed.req_ids == ["r0", "r1"]
        np.testing.assert_array_equal(proposed.draft_token_ids[0], ref_rows[0])
        np.testing.assert_array_equal(proposed.draft_token_ids[1], ref_rows[1])


def test_load_bundled_mtp_safetensors_and_profile(tmp_path: Path, tiny_inkling2_pair):
    raw, target, draft = tiny_inkling2_pair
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
    assert isinstance(loaded.layers[0].self_attn.q_proj, nn.Linear)

    spec = inkling2_dspark_spec(loaded, target_model=target)
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=3, controller=SpeculativeDecodeController()
    )
    proposer.profile(
        tuple(mx.zeros((4, 128), dtype=mx.float16) for _ in range(4)),
        max_num_seqs=2,
    )
    capture = spec.capture_factory(target)
    assert capture.layer_ids == (1, 4, 7, 8)


def test_vllm_dspark_config_compat_for_inkling2():
    register_model_compat()
    raw = _tiny_raw_config()
    hf_cfg = Inkling2LoopConfig(**raw)
    draft_hf = get_inkling2_dspark_config(hf_cfg)
    assert draft_hf.model_type == "inkling2_dspark"
    assert draft_hf.architectures == ["Inkling2DSparkModel"]
    assert draft_hf.quantization_config is None
    assert draft_hf.trained_block_size == 6
    assert draft_hf.block_size == 5
    assert draft_hf.sample_from_anchor is False

    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    fake_spec = SimpleNamespace(
        num_speculative_tokens=2,
        draft_model_config=SimpleNamespace(hf_config=draft_hf),
        enable_adaptive_verification=False,
    )
    spec_cfg = DSparkSpeculatorConfig(fake_spec)
    assert spec_cfg.num_lookahead_tokens == 6


@pytest.mark.parametrize(
    "draft_topk,additional_config",
    [
        (8, {}),
        (None, {"dspark_draft_quantization": "q4"}),
    ],
)
def test_inkling2_rejects_dspark_draft_topk_and_draft_quantization(
    draft_topk, additional_config
):
    runner = SimpleNamespace(
        inkling2_plan=object(),
        vllm_config=SimpleNamespace(
            additional_config=additional_config,
            speculative_config=SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(vocab_size=96),
                    quantization=None,
                ),
                enable_adaptive_verification=False,
                draft_sample_method="greedy",
                rejection_sample_method="standard",
                dspark_draft_topk=draft_topk,
                quantization=None,
                kv_cache_dtype=None,
            ),
        ),
    )
    with pytest.raises(NotImplementedError, match="Inkling 2 DSpark does not support"):
        BlockDraftProposer.build(runner)
