# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash2 paged BlockDraftSpec, anchor-first layout, and proposer gates."""

from __future__ import annotations

import json
from dataclasses import replace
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
from vllm.models.inkling2.configs import Inkling2LoopMMConfig
from vllm.sampling_params import SamplingParams

from tests.test_inkling2_dspark import (
    _keep_target_fp32,
    _tiny_raw_config,
    bind_to_inkling2_groups,
    propose_after_prefixes,
)
from vllm_metal.v1.model_runner import RequestState
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
)
from vllm_metal.v1.spec_decode.block_draft_proposer import BlockDraftProposer
from vllm_metal.v1.spec_decode.dflash2 import (
    DFlash2DraftModel,
    dflash2_spec,
    load_dflash2,
    parse_dflash2_config,
)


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
            "selector_softcap_mode": "after_correction",
            "final_logit_softcapping": 30.0,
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


def test_parser_accepts_vllm_serialized_inkling2_target():
    """vLLM 0.35 serializes the target as inkling2_model with an unpadded vocab_size."""
    target = Inkling2LoopMMConfig(**_tiny_raw_config()).to_dict()
    assert target["text_config"]["model_type"] == "inkling2_model"
    assert target["text_config"]["vocab_size"] == 80
    meta = parse_dflash2_config(_tiny_speculators_dflash2_raw(), target_config=target)
    assert meta.proposal_vocab_size == 80
    assert max(meta.capture_layer_ids) == 8  # a loop visit past num_hidden_layers=4


def test_paged_dflash2_uses_per_query_sliding_window(tmp_path: Path):
    """DFlash2 disables block-anchored windows and ignores prefix rows older than W - 1."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_native_dflash2_raw(sliding_window=8), target_raw
    )
    spec = dflash2_spec(draft, target_model=target)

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
    ("raw", "sample_from_anchor", "widths"),
    [
        (_tiny_speculators_dflash2_raw(sample_from_anchor=True), True, (6, 5, 1)),
        (_tiny_speculators_dflash2_raw(sample_from_anchor=False), False, (5, 2)),
        (_tiny_native_dflash2_raw(), False, (5, 2)),
    ],
    ids=["speculators_anchor_first", "speculators_mask_only", "native_mask_only"],
)
def test_paged_dflash2_matches_unpaged_mlx_vlm_on_inkling2(
    tmp_path: Path, raw: dict, sample_from_anchor: bool, widths: tuple[int, ...]
):
    """Below the sliding window, paged drafts match mlx-vlm for each layout."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    spec = dflash2_spec(draft, target_model=target)
    _assert_paged_matches_mlx_vlm(
        spec,
        draft,
        target_raw,
        lengths=(7, 5),
        widths=widths,
        sample_from_anchor=sample_from_anchor,
    )


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_draft_block_fits_the_lookahead_vllm_reserves(
    tmp_path: Path, sample_from_anchor: bool
):
    """vLLM reserves K slots for anchor-first blocks and K + 1 for mask-only."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    target_raw, target = _tiny_inkling2_target()
    raw = _tiny_speculators_dflash2_raw(sample_from_anchor=sample_from_anchor)
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    head = dflash2_spec(draft, target_model=target).head
    fake_spec = SimpleNamespace(
        num_speculative_tokens=5,
        prefill_context_kv_only=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                dflash_config={"sample_from_anchor": sample_from_anchor}
            )
        ),
    )
    reserved = DFlash2SpeculatorConfig(fake_spec).num_lookahead_tokens
    assert head.block_width(5) == reserved


def _propose_dflash2(
    spec,
    target_raw: dict,
    features_by_req: list[list[mx.array]],
    anchors: list[int],
    *,
    width: int,
    temperatures: list[float],
    seeds: list[int | None],
    probabilistic: bool,
):
    """Bind tiny DFlash2 draft layers and propose one batch."""
    draft_sample_method = "probabilistic" if probabilistic else "greedy"
    speculative_config = SimpleNamespace(
        draft_sample_method=draft_sample_method,
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
    )
    proposer = BlockDraftProposer(
        spec,
        num_draft_tokens=width,
        controller=SpeculativeDecodeController(),
        speculative_config=speculative_config,
    )
    num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
    return proposer, propose_after_prefixes(
        proposer,
        num_groups,
        features_by_req,
        anchors,
        width,
        sampling_params=[
            SamplingParams(temperature=temperature, max_tokens=32, seed=seed)
            for temperature, seed in zip(temperatures, seeds, strict=True)
        ],
    )


def test_sampled_dflash2_exposes_sparse_probabilities_and_keeps_greedy_rows(
    tmp_path: Path,
):
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)
    spec = dflash2_spec(draft, target_model=target)
    mx.random.seed(31)
    features = [
        [(mx.random.normal((1, 7, 128)) * 0.25).astype(mx.float16) for _ in range(4)],
        [(mx.random.normal((1, 5, 128)) * 0.25).astype(mx.float16) for _ in range(4)],
    ]

    proposer, proposed = _propose_dflash2(
        spec,
        target_raw,
        features,
        [13, 41],
        width=5,
        temperatures=[0.0, 0.8],
        seeds=[None, 123],
        probabilistic=True,
    )
    assert proposed is not None

    _, greedy = _propose_dflash2(
        spec,
        target_raw,
        features[:1],
        [13],
        width=5,
        temperatures=[0.0],
        seeds=[None],
        probabilistic=False,
    )
    assert greedy is not None
    assert proposed.draft_token_ids[0] == greedy.draft_token_ids[0]

    sampled_tokens = tuple(proposed.draft_token_ids[1])
    segment = PagedDecodeSegment(
        req_id="r1",
        input_token_ids=(41, *sampled_tokens),
        start_row=0,
        num_query_tokens=1 + len(sampled_tokens),
        draft_token_ids=sampled_tokens,
        cache_start_pos=5,
        block_ids=((0,),),
    )
    sparse = proposer.draft_probs_for(segment, temperature=0.8)
    assert sparse is not None
    assert sparse.token_ids.shape == sparse.probs.shape == (len(sampled_tokens), 8)
    mx.eval(sparse.token_ids, sparse.probs)
    np.testing.assert_allclose(
        np.array(sparse.probs.sum(axis=-1)), np.ones(len(sampled_tokens)), atol=1e-5
    )
    for position, token_id in enumerate(sampled_tokens):
        assert token_id in sparse.token_ids[position].tolist()
    assert int(sparse.token_ids.max()) < 80
    verified = SpeculativeDecodeController().verify_sampled_drafts(
        mx.zeros((1, 1 + len(sampled_tokens), 80), dtype=mx.float32),
        [
            (
                "r1",
                RequestState(
                    token_ids=[1] * 5 + [41],
                    prompt_len=5,
                    sampling_params=SamplingParams(
                        temperature=0.8, max_tokens=32, seed=123
                    ),
                    generated_tokens=1,
                    block_ids=[[0]],
                ),
            )
        ],
        [segment],
        draft_probs_by_req={"r1": sparse},
        sampler=Sampler(),
        vocab_size=80,
        use_native_sampling=True,
    )
    assert len(verified) == 1
    assert 1 <= len(verified[0]) <= 1 + len(sampled_tokens)
    assert all(0 <= token < 80 for token in verified[0])

    greedy_segment = PagedDecodeSegment(
        req_id="r0",
        input_token_ids=(13, *proposed.draft_token_ids[0]),
        start_row=0,
        num_query_tokens=1 + len(proposed.draft_token_ids[0]),
        draft_token_ids=tuple(proposed.draft_token_ids[0]),
        cache_start_pos=7,
        block_ids=((0,),),
    )
    assert proposer.draft_probs_for(greedy_segment, temperature=0.0) is None
    with pytest.raises(ValueError, match="temperature"):
        proposer.draft_probs_for(segment, temperature=0.5)
    prefix_tokens = sampled_tokens[:-1]
    prefix_probs = proposer.draft_probs_for(
        replace(
            segment,
            input_token_ids=(41, *prefix_tokens),
            num_query_tokens=1 + len(prefix_tokens),
            draft_token_ids=prefix_tokens,
        ),
        temperature=0.8,
    )
    assert prefix_probs is not None
    assert prefix_probs.probs.shape == (len(prefix_tokens), 8)
    wrong_tokens = ((sampled_tokens[0] + 1) % 80, *sampled_tokens[1:])
    with pytest.raises(ValueError, match="do not match"):
        proposer.draft_probs_for(
            replace(
                segment,
                input_token_ids=(41, *wrong_tokens),
                num_query_tokens=1 + len(wrong_tokens),
                draft_token_ids=wrong_tokens,
            ),
            temperature=0.8,
        )

    _, repeated = _propose_dflash2(
        spec,
        target_raw,
        features,
        [13, 41],
        width=5,
        temperatures=[0.0, 0.8],
        seeds=[None, 123],
        probabilistic=True,
    )
    assert repeated is not None
    assert repeated.draft_token_ids == proposed.draft_token_ids


def test_sampled_dflash2_probabilities_scale_with_temperature(tmp_path: Path):
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)
    spec = dflash2_spec(draft, target_model=target)
    mx.random.seed(41)
    feature = [
        (mx.random.normal((1, 7, 128)) * 0.25).astype(mx.float16) for _ in range(4)
    ]
    proposer, proposed = _propose_dflash2(
        spec,
        target_raw,
        [feature, feature],
        [13, 13],
        width=5,
        temperatures=[0.5, 2.0],
        seeds=[123, 123],
        probabilistic=True,
    )
    assert proposed is not None
    records = []
    for i, temperature in enumerate((0.5, 2.0)):
        tokens = tuple(proposed.draft_token_ids[i])
        segment = PagedDecodeSegment(
            req_id=f"r{i}",
            input_token_ids=(13, *tokens),
            start_row=0,
            num_query_tokens=1 + len(tokens),
            draft_token_ids=tokens,
            cache_start_pos=7,
            block_ids=((0,),),
        )
        sparse = proposer.draft_probs_for(segment, temperature=temperature)
        assert sparse is not None
        records.append(sparse)
    cold, hot = records
    np.testing.assert_array_equal(
        np.array(cold.token_ids[0]), np.array(hot.token_ids[0])
    )
    cold_prob = np.array(cold.probs[0], dtype=np.float64)
    hot_prob = np.array(hot.probs[0], dtype=np.float64)
    expected = hot_prob**4
    expected /= expected.sum()
    np.testing.assert_allclose(cold_prob, expected, atol=1e-6)


def test_probabilistic_sampling_gate_allows_only_dflash2():
    spec = SimpleNamespace(
        enable_adaptive_verification=False,
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(speculative_config=spec),
    )
    with pytest.raises(NotImplementedError, match="greedy drafting"):
        BlockDraftProposer._validate_sampling_options(runner, name="DFlash")
    BlockDraftProposer._validate_sampling_options(
        runner, name="DFlash", allow_probabilistic=True
    )
