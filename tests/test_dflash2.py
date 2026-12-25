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
from safetensors.numpy import save_file
from vllm.models.inkling2.configs import Inkling2LoopMMConfig

from tests.test_inkling2_dspark import (
    _keep_target_fp32,
    _tiny_raw_config,
    bind_to_inkling2_groups,
    propose_after_prefixes,
)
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


def test_draft_projects_through_a_gguf_target_head(tmp_path: Path):
    """A bias-free GGUF head keeps its blocks outside MLX's parameters; mlx-vlm
    still binds it as the draft's head, not the tied embeddings."""
    from tests.test_gguf_wrappers import _RecordingTensor
    from vllm_metal.gguf.wrappers import GGUFLinear

    target_raw, target = _tiny_inkling2_target()
    target.lm_head = GGUFLinear(_RecordingTensor(out_features=96, in_features=128))
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)

    dflash2_spec(draft, target_model=target)

    assert draft.lm_head is target.lm_head


def test_modelopt_nvfp4_draft_loads_and_drafts(tmp_path: Path):
    """Meta's NVFP4 assistant packs its linears as ModelOpt W4A16 NVFP4 beside a
    one-file index; each linear scales its output by its tensor scale. A NaN
    block scale is refused although the packed bytes are integers."""
    from safetensors.torch import save_file as save_torch

    target_raw, target = _tiny_inkling2_target()
    raw = {
        **_tiny_native_dflash2_raw(),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        },
    }
    draft = DFlash2DraftModel(
        parse_dflash2_config(raw, target_config=target_raw).config
    )
    tensors, dequantized = {}, {}
    for name, module in draft.named_modules():
        if isinstance(module, nn.Linear) and not name.startswith("candidate_selector"):
            q, scales = mx.quantize(
                module.weight / 0.5, group_size=16, bits=4, mode="nvfp4"
            )
            dequantized[name] = (
                mx.dequantize(q, scales, group_size=16, bits=4, mode="nvfp4") * 0.5
            )
            tensors[f"{name}.weight"] = torch.from_numpy(np.array(q).view(np.uint8))
            tensors[f"{name}.weight_scale"] = torch.from_numpy(np.array(scales)).view(
                torch.float8_e4m3fn
            )
            tensors[f"{name}.weight_scale_2"] = torch.tensor(0.5)
    for name, value in tree_flatten(draft.parameters()):
        if name.removesuffix(".weight") not in dequantized:
            key = name.removesuffix(".weight") if "codebook.weight" in name else name
            tensors[key] = torch.from_numpy(np.array(value.astype(mx.float16)))
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    save_torch(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )

    draft = load_dflash2(tmp_path, target_config=target_raw)

    x = mx.random.normal((3, 4 * 128)).astype(mx.float16)
    np.testing.assert_allclose(
        np.array(draft.fc(x)), np.array(x @ dequantized["fc"].T), atol=2e-2, rtol=2e-2
    )
    _assert_paged_matches_mlx_vlm(
        dflash2_spec(draft, target_model=target),
        draft,
        target_raw,
        lengths=(7, 5),
        widths=(5,),
        sample_from_anchor=False,
    )

    tensors["fc.weight_scale"].view(torch.uint8)[0, 0] = 0x7F  # E4M3 NaN
    save_torch(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load_dflash2(tmp_path, target_config=target_raw)


@pytest.mark.parametrize(
    ("quant", "expected_group", "expected_bits", "expected_mode"),
    [("nvfp4", 16, 4, "nvfp4"), ("fp8", 32, 8, "mxfp8")],
)
def test_quantize_draft_lm_head_linear_and_tied_embedding(
    quant: str, expected_group: int, expected_bits: int, expected_mode: str
):
    from vllm_metal.v1.spec_decode.draft_checkpoint import quantize_draft_lm_head

    mx.random.seed(0)
    lin = nn.Linear(64, 128, bias=False)
    lin.weight = (mx.random.normal((128, 64)) * 0.1).astype(mx.bfloat16)
    mx.eval(lin.weight)
    orig = np.array(lin.weight.astype(mx.float32))

    q_lin = quantize_draft_lm_head(lin, quant, name="DFlash2")
    assert isinstance(q_lin, nn.QuantizedLinear)
    assert (q_lin.group_size, q_lin.bits, q_lin.mode) == (
        expected_group,
        expected_bits,
        expected_mode,
    )
    # Target head weight remains untouched.
    np.testing.assert_array_equal(np.array(lin.weight.astype(mx.float32)), orig)

    emb = nn.Embedding(128, 64)
    emb.weight = lin.weight
    q_tied = quantize_draft_lm_head(emb.as_linear, quant, name="DFlash")
    assert isinstance(q_tied, nn.QuantizedLinear)
    assert (q_tied.group_size, q_tied.bits, q_tied.mode) == (
        expected_group,
        expected_bits,
        expected_mode,
    )

    x = mx.random.normal((2, 4, 64)).astype(mx.bfloat16)
    np.testing.assert_allclose(
        np.array(q_lin(x).astype(mx.float32)),
        np.array(q_tied(x).astype(mx.float32)),
        atol=0.0,
        rtol=0.0,
    )


def test_quantize_draft_lm_head_validation():
    from vllm_metal.v1.spec_decode.draft_checkpoint import quantize_draft_lm_head

    lin = nn.Linear(64, 128, bias=False)
    lin.weight = mx.zeros((128, 64), dtype=mx.bfloat16)
    q_existing = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)

    with pytest.raises(ValueError, match="Unsupported draft_lm_head_quantization"):
        quantize_draft_lm_head(lin, "int2")
    with pytest.raises(NotImplementedError, match="unquantized floating-point lm_head"):
        quantize_draft_lm_head(q_existing, "nvfp4")

    odd = nn.Linear(24, 64, bias=False)
    odd.weight = mx.zeros((64, 24), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_draft_lm_head(odd, "fp8")


@pytest.mark.parametrize("quant", ["nvfp4", "fp8"])
def test_draft_lm_head_quantization_preserves_target_logits(tmp_path: Path, quant: str):
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_speculators_dflash2_raw(), target_raw
    )
    x = mx.random.normal((2, 4, target_raw["text_config"]["hidden_size"])).astype(
        mx.bfloat16
    )
    logits_before = np.array(target.lm_head(x).astype(mx.float32))

    spec = dflash2_spec(draft, target_model=target, draft_lm_head_quantization=quant)
    assert isinstance(draft.lm_head, nn.QuantizedLinear)
    assert type(target.lm_head) is nn.Linear

    state = mx.random.normal((2, 5, spec.geometry.hidden_size)).astype(mx.bfloat16)
    anchors = mx.array([1, 2], dtype=mx.int32)
    tokens = spec.head.decode(state, anchors, num_draft_tokens=5)
    mx.eval(tokens)
    assert tokens.shape == (2, 5)
    assert tokens.dtype == mx.int32
    np.testing.assert_array_equal(
        np.array(target.lm_head(x).astype(mx.float32)), logits_before
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_quantize_draft_lm_head_nvfp4_small_weights(dtype):
    """Per-tensor NVFP4 rescaling avoids E4M3 underflow and FP16 overflow (eager & compiled)."""
    from vllm_metal.v1.spec_decode.draft_checkpoint import quantize_draft_lm_head

    mx.random.seed(0)
    for hidden, vocab, std in (
        (256, 512, 0.001),
        (2560, 512, 0.0005),
        (2560, 4096, 0.005),
    ):
        lin = nn.Linear(hidden, vocab, bias=False)
        lin.weight = (mx.random.normal((vocab, hidden)) * std).astype(dtype)
        mx.eval(lin.weight)

        q_lin = quantize_draft_lm_head(lin, "nvfp4", name="DFlash2")
        # Align inputs to weight rows so true top logits reach ~30 (which
        # overflows FP16 under mx.compile unless inputs are scaled before matmul).
        rows = lin.weight[:16].astype(mx.float32)
        row_norms_sq = mx.sum(rows * rows, axis=-1, keepdims=True)
        x = (rows * (30.0 / row_norms_sq)).astype(dtype)
        ref = x.astype(mx.float32) @ lin.weight.astype(mx.float32).T
        compiled = mx.compile(lambda inp, m=q_lin: m(inp))

        for forward in (q_lin, compiled):
            out = forward(x).astype(mx.float32)
            mx.eval(ref, out)
            assert bool(mx.all(mx.isfinite(out)))
            rel_err = float(mx.linalg.norm(out - ref) / mx.linalg.norm(ref))
            argmax_match = float(
                mx.mean(mx.argmax(out, axis=-1) == mx.argmax(ref, axis=-1))
            )
            assert rel_err < 0.15
            assert argmax_match == 1.0

    zeros = nn.Linear(256, 512, bias=False)
    zeros.weight = mx.zeros((512, 256), dtype=dtype)
    q_zero = quantize_draft_lm_head(zeros, "nvfp4", name="DFlash2")
    z_out = mx.compile(lambda inp: q_zero(inp))(
        mx.random.normal((2, 7, 256)).astype(dtype)
    )
    mx.eval(z_out)
    assert bool(mx.all(z_out == 0))
