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
from vllm.models.inkling2.configs import Inkling2LoopMMConfig

from tests.test_inkling2_dspark import (
    _keep_target_fp32,
    _tiny_raw_config,
    bind_to_inkling2_groups,
    propose_after_prefixes,
)
from vllm_metal.v1.block_draft_proposer import BlockDraftProposer
from vllm_metal.v1.dflash2 import (
    DFlash2DraftModel,
    dflash2_spec,
    load_dflash2,
    parse_dflash2_config,
)
from vllm_metal.v1.spec_decode import SpeculativeDecodeController


def _tiny_speculators_dflash2_raw(
    *, sample_from_anchor: bool = True, sliding_window: int = 16
) -> dict:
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
            "sliding_window": sliding_window,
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


def _tiny_inkling2_target() -> tuple[dict, nn.Module]:
    target_raw = _tiny_raw_config()
    target = LanguageModel(TextConfig.from_dict(target_raw["text_config"]))
    mx.random.seed(19)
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
    return target_raw, target


def _tiny_native_dflash2_raw(*, sliding_window: int = 16) -> dict:
    """The native (mlx-vlm) checkpoint layout, as in incoai/Inkling-2-Mini-DFlash2."""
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
        "sliding_window": sliding_window,
        "use_sliding_window": True,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 6,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 80,
            "selector_rank": 16,
            "selector_top_k": 8,
            "target_layer_ids": [1, 4, 7, 8],
        },
    }


def _assert_paged_matches_mlx_vlm(
    spec, draft, target_raw, *, lengths, widths, sample_from_anchor
):
    features_by_req = [
        [
            (mx.random.normal((1, length, 128)) * 0.2).astype(mx.float16)
            for _ in range(4)
        ]
        for length in lengths
    ]
    anchors = [13, 41, 22][: len(lengths)]
    for width in widths:
        expected = [
            _reference_dflash2_proposals(
                draft,
                anchor,
                mx.concatenate(feats, axis=-1),
                num_draft_tokens=width,
                sample_from_anchor=sample_from_anchor,
                proposal_vocab_size=80,
            )
            for anchor, feats in zip(anchors, features_by_req, strict=True)
        ]
        proposer = BlockDraftProposer(
            spec, num_draft_tokens=width, controller=SpeculativeDecodeController()
        )
        num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
        proposed = propose_after_prefixes(
            proposer, num_groups, features_by_req, anchors, width
        )
        assert proposed is not None
        assert all(max(tokens) < 80 for tokens in proposed.draft_token_ids)
        for got, want in zip(proposed.draft_token_ids, expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_native_dflash2_matches_mlx_vlm_on_inkling2(tmp_path: Path):
    """Native ``dflash_config`` drafts match mlx-vlm below the sliding window."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)
    spec = dflash2_spec(draft, target_model=target)
    _assert_paged_matches_mlx_vlm(
        spec,
        draft,
        target_raw,
        lengths=(7, 5),
        widths=(5, 2),
        sample_from_anchor=False,
    )


@pytest.mark.parametrize(
    "raw", [_tiny_speculators_dflash2_raw(), _tiny_native_dflash2_raw()]
)
def test_parser_accepts_vllm_serialized_inkling2_target(raw):
    """vLLM 0.35 serializes the target as inkling2_model with an unpadded vocab_size."""
    target = Inkling2LoopMMConfig(**_tiny_raw_config()).to_dict()
    assert target["text_config"]["model_type"] == "inkling2_model"
    assert target["text_config"]["vocab_size"] == 80
    meta = parse_dflash2_config(raw, target_config=target)
    assert meta.proposal_vocab_size == 80
    assert max(meta.capture_layer_ids) == 8  # a loop visit past num_hidden_layers=4

    qwen = {"model_type": "qwen3", "hidden_size": 128, "num_hidden_layers": 12}
    assert (
        parse_dflash2_config(
            raw, target_config={**qwen, "vocab_size": 96, "padded_vocab_size": None}
        ).proposal_vocab_size
        == 96
    )
    assert (
        parse_dflash2_config(
            raw, target_config={**qwen, "padded_vocab_size": 96, "vocab_size": 80}
        ).proposal_vocab_size
        == 80
    )
    with pytest.raises(ValueError, match="window >= block_size"):
        parse_dflash2_config(
            _tiny_native_dflash2_raw(sliding_window=5), target_config=target
        )


def test_paged_dflash2_uses_per_query_sliding_window(tmp_path: Path):
    """DFlash2 disables block-anchored windows and ignores prefix rows older than W - 1."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_native_dflash2_raw(sliding_window=8), target_raw
    )
    spec = dflash2_spec(draft, target_model=target)
    assert spec.geometry.block_anchored_window is False

    mx.random.seed(31)
    feats = [
        (mx.random.normal((1, 12, 128)) * 0.25).astype(mx.float16) for _ in range(4)
    ]
    perturbed = [
        mx.concatenate(
            [(mx.random.normal((1, 5, 128)) * 5.0).astype(mx.float16), f[:, 5:, :]],
            axis=1,
        )
        for f in feats
    ]
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=5, controller=SpeculativeDecodeController()
    )
    num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
    proposed = propose_after_prefixes(
        proposer, num_groups, [feats, perturbed], [13, 13], 5
    )
    assert proposed is not None
    np.testing.assert_array_equal(
        proposed.draft_token_ids[0], proposed.draft_token_ids[1]
    )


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
    target_raw, target = _tiny_inkling2_target()
    raw = _tiny_speculators_dflash2_raw(sample_from_anchor=sample_from_anchor)
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    spec = dflash2_spec(draft, target_model=target)
    assert spec.capture_factory(target).layer_ids == (0, 5, 7, 8)

    # Stay below W = 16 where mlx-vlm's block-anchored W - 1 and per-query W agree.
    features_by_req = [
        [
            (mx.random.normal((1, length, 128)) * 0.2).astype(mx.float16)
            for _ in range(4)
        ]
        for length in (7, 5)
    ]
    anchors = [13, 41]
    for width in widths:
        expected = [
            _reference_dflash2_proposals(
                draft,
                anchor,
                mx.concatenate(feats, axis=-1),
                num_draft_tokens=width,
                sample_from_anchor=sample_from_anchor,
                proposal_vocab_size=80,
            )
            for anchor, feats in zip(anchors, features_by_req, strict=True)
        ]
        proposer = BlockDraftProposer(
            spec, num_draft_tokens=width, controller=SpeculativeDecodeController()
        )
        num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
        proposed = propose_after_prefixes(
            proposer, num_groups, features_by_req, anchors, width
        )
        assert proposed is not None
        assert all(max(tokens) < 80 for tokens in proposed.draft_token_ids)
        for got, want in zip(proposed.draft_token_ids, expected, strict=True):
            np.testing.assert_array_equal(got, want)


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


def test_anchor_first_checkpoints_reserve_k_lookahead_slots():
    """Anchor-first blocks write K slots; mask-only blocks write K + 1."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    for anchor_flag, expected in ((True, 8), (False, 9)):
        fake_spec = SimpleNamespace(
            num_speculative_tokens=8,
            prefill_context_kv_only=False,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    dflash_config={"sample_from_anchor": anchor_flag}
                )
            ),
        )
        assert DFlash2SpeculatorConfig(fake_spec).num_lookahead_tokens == expected


def test_dflash2_selector_softcap_mode_after_correction(tmp_path: Path):
    """after_correction must not cap unary logits before the bigram correction."""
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
