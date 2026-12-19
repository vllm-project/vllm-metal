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
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel
from mlx_vlm.models.muse_glimmer import language as muse_glimmer_language
from safetensors.numpy import save_file
from vllm.models.inkling2.configs import Inkling2LoopMMConfig
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

from tests.stub_runner import _grouping_config
from tests.test_inkling2_dspark import (
    _keep_target_fp32,
    _tiny_raw_config,
    bind_to_inkling2_groups,
    propose_after_prefixes,
)
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.patches.aux_hidden_states import NativeBackboneCapture
from vllm_metal.v1.model_adapter import DefaultModelAdapter
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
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


def _tiny_muse_glimmer_target() -> tuple[dict, nn.Module]:
    text_config = {
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 96,
    }
    target = muse_glimmer_language.LanguageModel(
        muse_glimmer_language.TextConfig(**text_config)
    )
    target.set_dtype(mx.float16)
    mx.random.seed(19)
    target.load_weights(
        [
            (name, (mx.random.normal(val.shape) * 0.08).astype(mx.float16))
            for name, val in tree_flatten(target.parameters())
        ]
    )
    target.eval()
    mx.eval(target.parameters())
    target_raw = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {"model_type": "muse_glimmer_text", **text_config},
    }
    return target_raw, target


def _tiny_muse_glimmer_dflash2_raw() -> dict:
    raw = _tiny_native_dflash2_raw()
    raw["dflash_config"]["target_layer_ids"] = [0, 2]
    return raw


def _bind_draft_groups(proposer: BlockDraftProposer) -> int:
    full = FullAttentionManager.config()
    configs = {
        name: KVCacheLayerConfig(full, spec, is_draft=True)
        for name, spec in proposer.kv_specs(8).items()
    }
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


def test_draft_projects_through_a_parameterless_target_head(tmp_path: Path):
    """A GGUF target's lm_head holds no parameter leaves, so it reads as an empty
    module; the draft must still project through it, not the tied embeddings."""

    class _ParameterlessHead(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            object.__setattr__(self, "_inner", inner)

        def __call__(self, x: mx.array) -> mx.array:
            return self._inner(x)

    target_raw, target = _tiny_inkling2_target()
    target.lm_head = _ParameterlessHead(target.lm_head)
    assert not target.lm_head
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)

    dflash2_spec(draft, target_model=target)

    assert draft.lm_head is target.lm_head


def test_hidden_sink_target_capture_and_drafts(tmp_path: Path):
    """mlx-vlm Muse Glimmer exposes taps through hidden_sink; dflash2_spec must
    wire that capture and the proposer must draft from the captured features."""
    target_raw, target = _tiny_muse_glimmer_target()
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_muse_glimmer_dflash2_raw(), target_raw
    )
    spec = dflash2_spec(draft, target_model=target)
    capture = spec.capture_factory(target)
    assert isinstance(capture, NativeBackboneCapture)
    assert capture.layer_ids == (1, 3)

    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    captured = DefaultModelAdapter().target_forward(target, tokens, aux_capture=capture)
    mx.eval(captured.aux_hidden_states)
    features = [[hidden[None] for hidden in captured.aux_hidden_states]]
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=5, controller=SpeculativeDecodeController()
    )
    num_groups = _bind_draft_groups(proposer)
    proposed = propose_after_prefixes(proposer, num_groups, features, [13], 5)

    assert proposed is not None
    assert len(proposed.draft_token_ids) == 1
    assert len(proposed.draft_token_ids[0]) == 5
    assert all(0 <= token < 96 for token in proposed.draft_token_ids[0])
