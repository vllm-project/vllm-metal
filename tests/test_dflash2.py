# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash2 paged BlockDraftSpec, anchor-first layout, and proposer gates."""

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
from mlx_lm.models import qwen3
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel
from safetensors.numpy import save_file
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config
from tests.test_inkling2_dspark import _keep_target_fp32, _tiny_raw_config
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.inkling2 import Inkling2Plan
from vllm_metal.compat import register_model_compat
from vllm_metal.v1.block_draft_proposer import BlockDraftProposer
from vllm_metal.v1.dflash2 import (
    DFlash2DraftModel,
    dflash2_spec,
    load_dflash2,
    parse_dflash2_config,
)
from vllm_metal.v1.model_runner import RequestState
from vllm_metal.v1.proposer import ProposeContext
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController


def _tiny_speculators_dflash2_raw(*, sample_from_anchor: bool = True) -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "speculators_model_type": "dflash2",
        "aux_hidden_state_layer_ids": [0, 5, 7, 8],
        "block_size": 6,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 96,
        "mask_token_id": 80,
        "sample_from_anchor": sample_from_anchor,
        "selector_rank": 16,
        "selector_top_k": 8,
        "sliding_window_non_causal": True,
        "speculators_config": {
            "algorithm": "dflash2",
            "default_proposal_method": "greedy",
            "proposal_methods": [{"proposal_type": "greedy", "speculative_tokens": 6}],
            "verifier": {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "name_or_path": "tiny-inkling2",
            },
        },
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 96,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": 8,
            "use_sliding_window": True,
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        },
    }


def _save_dflash2_checkpoint(
    tmp_path: Path, raw: dict, target_raw: dict, *, seed: int = 11
) -> DFlash2DraftModel:
    mx.random.seed(seed)
    meta = parse_dflash2_config(raw, target_config=target_raw)
    draft = DFlash2DraftModel(meta.config)
    tensors = {}
    for name, val in tree_flatten(draft.parameters()):
        arr = (
            np.random.default_rng(seed + len(tensors)).standard_normal(val.shape) * 0.08
        ).astype(np.float16)
        key = name.removesuffix(".weight") if "codebook.weight" in name else name
        tensors[key] = arr
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return load_dflash2(tmp_path, target_config=target_raw)


def _reference_dflash2_proposals(
    draft: DFlash2DraftModel,
    anchor: int,
    packed_hidden: mx.array,
    *,
    num_draft_tokens: int,
    sample_from_anchor: bool,
    proposal_vocab_size: int,
) -> np.ndarray:
    """Unpaged reference over mlx-vlm's DFlash2 layers + candidate selector."""
    cache = draft.make_cache()
    extra = 0 if sample_from_anchor else 1
    mask_count = num_draft_tokens + extra - 1
    anchor_arr = mx.array([[anchor]], dtype=mx.int32)
    inputs = (
        anchor_arr
        if mask_count == 0
        else mx.concatenate(
            [
                anchor_arr,
                mx.full(
                    (1, mask_count), int(draft.config.mask_token_id), dtype=mx.int32
                ),
            ],
            axis=1,
        )
    )
    hidden = draft._hidden(inputs, packed_hidden, cache)[
        :, extra : extra + num_draft_tokens
    ]
    logits = draft._logits(hidden)[..., :proposal_vocab_size]
    out = draft.candidate_selector.select(
        hidden,
        logits,
        mx.array([anchor], dtype=mx.int32),
        lambda s: mx.argmax(s, axis=-1),
    )
    mx.eval(out)
    return np.array(out)[0]


@pytest.mark.parametrize(
    ("sample_from_anchor", "widths"),
    [
        (True, (6, 5, 1)),
        (False, (5, 2)),
    ],
)
def test_paged_dflash2_matches_unpaged_mlx_vlm_on_inkling2(
    tmp_path: Path, sample_from_anchor: bool, widths: tuple[int, ...]
):
    target_raw = _tiny_raw_config()
    target_cfg = TextConfig.from_dict(target_raw["text_config"])
    mx.random.seed(19)
    target = LanguageModel(target_cfg)
    # Boost padded vocabulary rows (80..95, including mask_token_id=80) in lm_head
    # so any failure to mask unary proposals to unpadded_vocab_size=80 is caught.
    weights = []
    for name, val in tree_flatten(target.parameters()):
        tensor = (mx.random.normal(val.shape) * 0.08).astype(
            mx.float32 if _keep_target_fp32(name) else mx.float16
        )
        if name == "lm_head.weight":
            pad_boost = mx.concatenate(
                [mx.zeros((80, val.shape[1])), mx.ones((16, val.shape[1])) * 5.0],
                axis=0,
            ).astype(tensor.dtype)
            tensor = tensor + pad_boost
        weights.append((name, tensor))
    target.load_weights(weights)
    target.eval()
    mx.eval(target.parameters())

    raw = _tiny_speculators_dflash2_raw(sample_from_anchor=sample_from_anchor)
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    spec = dflash2_spec(draft, target_model=target)
    capture = spec.capture_factory(target)
    assert capture.layer_ids == (0, 5, 7, 8)

    # Prefix length 11 exceeds sliding_window=8 to exercise block-anchored SWA.
    lengths = [11, 5]
    num_taps = len(capture.layer_ids)
    features_by_req = [
        [
            (mx.random.normal((1, length, 128)) * 0.2).astype(mx.float16)
            for _ in range(num_taps)
        ]
        for length in lengths
    ]
    anchors = [13, 41]

    for width in widths:
        ref_rows = [
            _reference_dflash2_proposals(
                draft,
                anchor,
                mx.concatenate(req_feats, axis=-1),
                num_draft_tokens=width,
                sample_from_anchor=sample_from_anchor,
                proposal_vocab_size=80,
            )
            for anchor, req_feats in zip(anchors, features_by_req, strict=True)
        ]

        plan = Inkling2Plan.from_config(target_cfg)
        specs = plan.cache_specs(8, torch.float16)
        proposer = BlockDraftProposer(
            spec,
            num_draft_tokens=width,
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
        assert len(draft_groups) == 1
        proposer.bind_cache(storage, group_index=draft_groups[0], max_model_len=64)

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
            num_speculative_tokens=width,
            finished_req_ids=set(),
        )
        proposed = proposer.propose(ctx)
        assert proposed is not None
        assert all(max(tokens) < 80 for tokens in proposed.draft_token_ids)
        np.testing.assert_array_equal(proposed.draft_token_ids[0], ref_rows[0])
        np.testing.assert_array_equal(proposed.draft_token_ids[1], ref_rows[1])


def test_dflash2_mlx_lm_qwen3_capture_normalizes_final_tap(tmp_path: Path):
    qwen_args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=96,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=64,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    target = qwen3.Model(qwen_args)
    target.eval()
    mx.eval(target.parameters())

    raw = _tiny_speculators_dflash2_raw(sample_from_anchor=True)
    raw["aux_hidden_state_layer_ids"] = [0, 2, 4]
    target_cfg = {
        "model_type": "qwen3",
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "vocab_size": 96,
    }
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_cfg)
    spec = dflash2_spec(draft, target_model=target)
    capture = spec.capture_factory(target)
    tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
    _, taps = capture.run(target, tokens)
    assert len(taps) == 3
    expected_final = target.model(tokens)
    mx.eval(expected_final, *taps)
    np.testing.assert_allclose(
        np.array(taps[2].astype(mx.float32)),
        np.array(expected_final.astype(mx.float32)),
        atol=1e-5,
    )


def test_dflash_anchor_sampling_compat_and_proposer_option_rejection():
    register_model_compat()
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    for anchor_flag, expected in ((True, 8), (False, 9)):
        fake_spec = SimpleNamespace(
            num_speculative_tokens=8,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    dflash_config={"sample_from_anchor": anchor_flag}
                )
            ),
        )
        assert DFlash2SpeculatorConfig(fake_spec).num_lookahead_tokens == expected

    conflicting = SimpleNamespace(
        num_speculative_tokens=8,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                sample_from_anchor=False,
                dflash_config={"sample_from_anchor": True},
            )
        ),
    )
    with pytest.raises(ValueError, match="Conflicting sample_from_anchor"):
        _ = DFlash2SpeculatorConfig(conflicting).num_lookahead_tokens

    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(
                method="dflash",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
                    quantization=None,
                ),
                enable_adaptive_verification=False,
                draft_sample_method="probabilistic",
                rejection_sample_method="standard",
                quantization=None,
                kv_cache_dtype=None,
            )
        )
    )
    with pytest.raises(NotImplementedError, match="requires greedy drafting"):
        BlockDraftProposer.build(runner)


def test_dflash2_selector_softcap_mode_after_correction(tmp_path: Path):
    """after_correction must add bigram edges before softcapping unary logits."""
    target_cfg = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 128,
        "num_hidden_layers": 6,
        "loop_config": {"core_start": 1, "core_end": 5, "num_passes": 2},
        "vocab_size": 96,
        "unpadded_vocab_size": 88,
    }
    base_dflash_cfg = {
        "block_size": 4,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "final_logit_softcapping": 5.0,
        "mask_token_id": 80,
        "selector_rank": 16,
        "selector_top_k": 4,
        "target_layer_ids": [1, 5, 10],
    }

    def _raw_with_mode(mode: str) -> dict:
        return {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 96,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "is_causal": False,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": 8,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "dflash_config": {**base_dflash_cfg, "selector_softcap_mode": mode},
        }

    with pytest.raises(ValueError, match="selector_softcap_mode"):
        parse_dflash2_config(_raw_with_mode("invalid"), target_config=target_cfg)

    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    before_dir.mkdir()
    after_dir.mkdir()
    draft_before = _save_dflash2_checkpoint(
        before_dir, _raw_with_mode("before_correction"), target_cfg
    )
    draft_after = _save_dflash2_checkpoint(
        after_dir, _raw_with_mode("after_correction"), target_cfg
    )

    # Construct a head state where token 1 beats token 2 by +40 raw unary
    # logits, while the bigram edge favors token 2 by +2.0:
    # - before_correction squashes +40 vs +20 into ~5.00 vs ~4.99, flipping to 2;
    # - after_correction keeps 40 + 0 > 20 + 2, selecting token 1.
    class _FixedTarget(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            raw_emb = nn.Embedding(96, 128)
            self.embed_called = 0

            def _normed_embed(x: mx.array) -> mx.array:
                self.embed_called += 1
                return raw_emb(x)

            self.model = SimpleNamespace(embed_tokens=raw_emb, embed=_normed_embed)
            w = np.zeros((96, 128), dtype=np.float32)
            w[1, 0] = 40.0
            w[2, 0] = 20.0
            self.lm_head = nn.Linear(128, 96, bias=False)
            self.lm_head.weight = mx.array(w)

    fixed_target = _FixedTarget()
    for draft in (draft_before, draft_after):
        draft.norm.weight = mx.ones((128,), dtype=mx.float32)
        sel = draft.candidate_selector
        sel.hidden_projection.weight = mx.ones((16, 128), dtype=mx.float32)
        pred = np.zeros((96, 16), dtype=np.float32)
        succ = np.zeros((96, 16), dtype=np.float32)
        pred[7, 0] = 1.0
        succ[2, 0] = 2.0 / np.sqrt(128.0)
        sel.predecessor_codebook.weight = mx.array(pred)
        sel.successor_codebook.weight = mx.array(succ)

    spec_before = dflash2_spec(draft_before, target_model=fixed_target)
    spec_after = dflash2_spec(draft_after, target_model=fixed_target)

    state = np.zeros((1, 2, 128), dtype=np.float32)
    state[:, 1, 0] = np.sqrt(128.0)
    anchors = mx.array([7], dtype=mx.int32)
    tok_before = spec_before.head.decode(mx.array(state), anchors, num_draft_tokens=1)
    tok_after = spec_after.head.decode(mx.array(state), anchors, num_draft_tokens=1)
    mx.eval(tok_before, tok_after)
    assert int(tok_before[0, 0]) == 2
    assert int(tok_after[0, 0]) == 1

    # Native dflash_config checkpoints share target.model.embed (including
    # embed_norm when present), whereas Speculators checkpoints use raw embed_tokens.
    _ = spec_after.head.embed_block(anchors, 2)
    assert fixed_target.embed_called == 1
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    spec_draft = _save_dflash2_checkpoint(
        spec_dir, _tiny_speculators_dflash2_raw(sample_from_anchor=False), target_cfg
    )
    spec_speculators = dflash2_spec(spec_draft, target_model=fixed_target)
    _ = spec_speculators.head.embed_block(anchors, 2)
    assert fixed_target.embed_called == 1
