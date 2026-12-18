# SPDX-License-Identifier: Apache-2.0
"""Paged BlockDraftSpec adapter over mlx-vlm's DFlash2 drafter."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.speculative.drafters.dflash2 import (
    DFlash2DraftModel,
)
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

from vllm_metal.metal import get_ops
from vllm_metal.patches.aux_hidden_states import (
    AuxHiddenStateCapture,
    NativeBackboneCapture,
    TargetAuxCapture,
    _Output,
    _resolve_native_capture_owner,
)
from vllm_metal.v1.spec_decode.block_draft_paged import (
    BlockDraftGeometry,
    BlockDraftSpec,
    ConcatLinearMixer,
)
from vllm_metal.v1.spec_decode.draft_checkpoint import (
    default_rope_theta,
    load_draft_weights,
    validate_anchor_metadata,
    validate_num_draft_tokens,
)

_DFLASH2_SKIP_KEYS = frozenset(
    {
        "embed_tokens.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.lm_head.weight",
    }
)
_CODEBOOK_KEYS = frozenset(
    {
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
)
_INKLING2_MODEL_TYPES = frozenset(
    {
        "inkling2",
        "inkling2_text",
        "inkling2_loop",
        "inkling2_loop_text",
        # vLLM's Inkling2ModelConfig, as serialized by to_dict().
        "inkling2_model",
    }
)


def _greedy_scores(scores: mx.array) -> mx.array:
    return mx.argmax(scores, axis=-1)


def is_dflash2_checkpoint(raw: Mapping[str, Any]) -> bool:
    """Return True when a draft checkpoint config declares DFlash2."""
    return (
        raw.get("architectures") == ["DFlash2DraftModel"]
        or raw.get("speculators_model_type") == "dflash2"
    )


def _sanitize_dflash2_key(key: str) -> str:
    normalized = key.removeprefix("model.")
    if normalized in _CODEBOOK_KEYS:
        return f"{normalized}.weight"
    return normalized


@dataclass(frozen=True)
class DFlash2SpecMetadata:
    """Validated DFlash2 draft and target-binding metadata."""

    config: DFlash2Config
    proposal_vocab_size: int
    capture_layer_ids: tuple[int, ...]
    num_target_layers: int
    context_windows: tuple[int | None, ...]
    causal_blocks: bool
    sample_from_anchor: bool
    is_speculators: bool = False


def _sampled_candidate_walk(
    model: DFlash2DraftModel,
    hidden: mx.array,
    logits: mx.array,
    anchors: mx.array,
    *,
    num_draft_tokens: int,
    temperatures: mx.array,
    seeds: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Sample the top-K transition walk and keep each step's sparse support."""
    selector = model.candidate_selector
    top_k = selector.top_k
    if top_k > logits.shape[-1]:
        raise ValueError("DFlash2 selector_top_k exceeds the proposal vocabulary")
    candidates = mx.argpartition(logits, -top_k, axis=-1)[..., -top_k:]
    unary = mx.take_along_axis(logits, candidates, axis=-1)
    projected = selector.hidden_projection(hidden)
    predecessor = anchors.reshape(-1)
    temperatures = temperatures.astype(mx.float32)
    sampled_rows = temperatures > 0
    tokens = []
    candidate_rows = []
    probability_rows = []
    for position in range(num_draft_tokens):
        candidate_ids = candidates[:, position]
        edges = mx.sum(
            selector.predecessor_codebook(predecessor)[:, None]
            * projected[:, position, None]
            * selector.successor_codebook(candidate_ids),
            axis=-1,
        )
        scores = unary[:, position] + edges
        # Keep the greedy path's argmax tie-breaking exactly as before.
        greedy = mx.take_along_axis(
            candidate_ids, mx.argmax(scores, axis=-1)[:, None], axis=-1
        )[:, 0]
        sampled = (
            get_ops()
            .gumbel_sample(
                scores.astype(mx.float32),
                seeds,
                mx.full(seeds.shape, position, dtype=mx.int64),
                temperatures,
                candidate_ids.astype(mx.uint32),
            )
            .astype(mx.int32)
        )
        selected = mx.where(sampled_rows, sampled, greedy.astype(mx.int32))
        safe_temperature = mx.where(
            sampled_rows, temperatures, mx.ones_like(temperatures)
        )
        probabilities = mx.softmax(
            scores.astype(mx.float32) / safe_temperature[:, None], axis=-1
        )
        probabilities = mx.where(
            sampled_rows[:, None], probabilities, mx.zeros_like(probabilities)
        )
        tokens.append(selected)
        candidate_rows.append(candidate_ids)
        probability_rows.append(probabilities)
        predecessor = selected
    return (
        mx.stack(tokens, axis=1),
        mx.stack(candidate_rows, axis=1),
        mx.stack(probability_rows, axis=1),
    )


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"DFlash2 {name} must be a positive integer")
    return value


def _validate_finite_positive(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"DFlash2 {name} must be finite and positive")
    return float(value)


def _resolve_sample_from_anchor(
    raw: Mapping[str, Any], nested: Mapping[str, Any] | None
) -> bool:
    top_val = raw.get("sample_from_anchor")
    nested_val = nested.get("sample_from_anchor") if nested is not None else None
    for val in (top_val, nested_val):
        if val is not None and type(val) is not bool:
            raise ValueError("DFlash2 sample_from_anchor must be a boolean")
    if top_val is not None and nested_val is not None and top_val != nested_val:
        raise ValueError("Conflicting DFlash2 sample_from_anchor values")
    return bool(nested_val if nested_val is not None else top_val)


def _inkling2_capture_depth(target_text: Mapping[str, Any]) -> int:
    num_layers = _validate_positive_int(
        target_text.get("num_hidden_layers"), "target num_hidden_layers"
    )
    loop = target_text.get("loop_config")
    if loop is None:
        return num_layers
    if not isinstance(loop, Mapping):
        raise ValueError("DFlash2 Inkling 2 target loop_config must be an object")
    start = loop.get("core_start")
    end = loop.get("core_end")
    passes = loop.get("num_passes")
    if (
        type(start) is not int
        or type(end) is not int
        or type(passes) is not int
        or not 0 <= start < end <= num_layers
        or passes < 1
    ):
        raise ValueError("Invalid Inkling 2 target loop_config")
    return num_layers + (end - start) * (passes - 1)


def parse_dflash2_config(
    raw: Mapping[str, Any], *, target_config: Mapping[str, Any]
) -> DFlash2SpecMetadata:
    """Parse and validate a Speculators or native DFlash2 checkpoint config."""
    is_speculators = (
        "speculators_model_type" in raw or "transformer_layer_config" in raw
    )
    dflash_sub: Mapping[str, Any] | None = None
    if is_speculators:
        backbone = raw.get("transformer_layer_config")
        spec_meta = raw.get("speculators_config")
        if (
            raw.get("architectures") != ["DFlash2DraftModel"]
            or raw.get("speculators_model_type") != "dflash2"
            or not isinstance(backbone, Mapping)
            or backbone.get("model_type") != "qwen3"
            or not isinstance(spec_meta, Mapping)
            or spec_meta.get("algorithm") != "dflash2"
        ):
            raise ValueError("Expected a Qwen3 Speculators DFlash2 checkpoint")
        if raw.get("draft_vocab_size") != backbone.get("vocab_size"):
            raise ValueError("Speculators DFlash2 requires the full target vocabulary")
        if raw.get("target_hidden_size") not in (None, backbone.get("hidden_size")):
            raise ValueError("Speculators DFlash2 requires matching target hidden size")
        sources: tuple[Mapping[str, Any], ...] = (raw, backbone)
        merged: dict[str, Any] = {**backbone, **raw}
        taps_raw = raw.get("aux_hidden_state_layer_ids")
        non_causal = raw.get("sliding_window_non_causal", True)
        if type(non_causal) is not bool:
            raise ValueError("DFlash2 sliding_window_non_causal must be a boolean")
        is_causal_backbone = backbone.get("is_causal")
        if is_causal_backbone is not None and type(is_causal_backbone) is not bool:
            raise ValueError("DFlash2 is_causal must be a boolean")
        causal_blocks = (
            bool(is_causal_backbone)
            if is_causal_backbone is not None
            else not non_causal
        )
        rope_source: Mapping[str, Any] = backbone
    else:
        dflash_raw = raw.get("dflash_config")
        if (
            raw.get("architectures") != ["DFlash2DraftModel"]
            or raw.get("model_type", "qwen3") != "qwen3"
            or not isinstance(dflash_raw, Mapping)
        ):
            raise ValueError("Expected a Qwen3 DFlash2DraftModel checkpoint")
        dflash_sub = dflash_raw
        sources = (raw, dflash_sub)
        merged = {**raw, **dflash_sub}
        taps_raw = dflash_sub.get("target_layer_ids")
        if "is_causal" in raw and raw["is_causal"] is not None:
            if type(raw["is_causal"]) is not bool:
                raise ValueError("DFlash2 is_causal must be a boolean")
            causal_blocks = raw["is_causal"]
        elif "causal" in dflash_sub and dflash_sub["causal"] is not None:
            if type(dflash_sub["causal"]) is not bool:
                raise ValueError("DFlash2 causal must be a boolean")
            causal_blocks = dflash_sub["causal"]
        else:
            non_causal = raw.get("sliding_window_non_causal", True)
            if type(non_causal) is not bool:
                raise ValueError("DFlash2 sliding_window_non_causal must be a boolean")
            causal_blocks = not non_causal
        rope_source = raw

    for source in sources:
        for key, expected in (
            ("hidden_act", "silu"),
            ("attention_bias", False),
            ("attention_dropout", 0.0),
            ("rope_scaling", None),
            ("quantization", None),
            ("quantization_config", None),
        ):
            if source.get(key, expected) != expected:
                raise ValueError(f"Unsupported DFlash2 {key}: {source[key]!r}")

    rope_theta = _validate_finite_positive(
        default_rope_theta(rope_source, "DFlash2"), "rope_theta"
    )
    rms_norm_eps = _validate_finite_positive(merged.get("rms_norm_eps"), "rms_norm_eps")
    hidden_size = _validate_positive_int(merged.get("hidden_size"), "hidden_size")
    intermediate_size = _validate_positive_int(
        merged.get("intermediate_size"), "intermediate_size"
    )
    num_hidden_layers = _validate_positive_int(
        merged.get("num_hidden_layers"), "num_hidden_layers"
    )
    num_attention_heads = _validate_positive_int(
        merged.get("num_attention_heads"), "num_attention_heads"
    )
    num_key_value_heads = _validate_positive_int(
        merged.get("num_key_value_heads"), "num_key_value_heads"
    )
    head_dim = _validate_positive_int(merged.get("head_dim"), "head_dim")
    vocab_size = _validate_positive_int(merged.get("vocab_size"), "vocab_size")
    max_position_embeddings = _validate_positive_int(
        merged.get("max_position_embeddings"), "max_position_embeddings"
    )
    block_size = _validate_positive_int(merged.get("block_size"), "block_size")
    conv_kernel_size = _validate_positive_int(
        merged.get("conv_kernel_size"), "conv_kernel_size"
    )
    conv_group_size = _validate_positive_int(
        merged.get("conv_group_size"), "conv_group_size"
    )
    selector_rank = _validate_positive_int(merged.get("selector_rank"), "selector_rank")
    selector_top_k = _validate_positive_int(
        merged.get("selector_top_k"), "selector_top_k"
    )
    if num_attention_heads % num_key_value_heads or head_dim % 2:
        raise ValueError("DFlash2 requires divisible GQA heads and an even head_dim")
    if hidden_size % conv_group_size:
        raise ValueError("DFlash2 hidden_size must be divisible by conv_group_size")

    sample_from_anchor = _resolve_sample_from_anchor(raw, dflash_sub)
    min_block = 1 if sample_from_anchor else 2
    if not min_block <= block_size <= max_position_embeddings:
        raise ValueError("DFlash2 block_size must fit the context and query layout")

    mask_token_id = merged.get("mask_token_id")
    if type(mask_token_id) is not int or not 0 <= mask_token_id < vocab_size:
        raise ValueError("DFlash2 mask_token_id must be in the draft vocabulary")

    input_embedding_scale = _validate_finite_positive(
        merged.get("input_embedding_scale", 1.0), "input_embedding_scale"
    )
    output_multiplier = _validate_finite_positive(
        merged.get("output_multiplier", 1.0), "output_multiplier"
    )
    softcap_raw = merged.get("final_logit_softcapping")
    final_logit_softcapping = (
        None
        if softcap_raw is None
        else _validate_finite_positive(softcap_raw, "final_logit_softcapping")
    )
    softcap_mode = merged.get("selector_softcap_mode", "before_correction")
    if softcap_mode not in ("before_correction", "after_correction"):
        raise ValueError(f"Unsupported DFlash2 selector_softcap_mode: {softcap_mode!r}")
    # A cap after the bigram correction preserves the greedy argmax.
    pre_softcap = (
        final_logit_softcapping if softcap_mode == "before_correction" else None
    )
    no_rope_raw = merged.get("no_rope_layers", [])
    if not isinstance(no_rope_raw, list) or any(
        type(i) is not int or not 0 <= i < num_hidden_layers for i in no_rope_raw
    ):
        raise ValueError("DFlash2 no_rope_layers must name valid draft layer indices")

    use_swa = bool(dflash_sub and dflash_sub.get("use_swa"))
    layer_types = merged.get("layer_types")
    if layer_types is None:
        layer_types = [
            "sliding_attention" if use_swa else "full_attention"
        ] * num_hidden_layers
    elif use_swa and "sliding_attention" not in layer_types:
        layer_types = ["sliding_attention"] * num_hidden_layers
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != num_hidden_layers
        or any(lt not in ("full_attention", "sliding_attention") for lt in layer_types)
    ):
        raise ValueError("DFlash2 requires explicit attention layer types")

    has_sliding = "sliding_attention" in layer_types
    sliding_window = (
        dflash_sub.get("swa_window_size", merged.get("sliding_window"))
        if dflash_sub is not None
        else merged.get("sliding_window")
    )
    if has_sliding and (type(sliding_window) is not int or sliding_window < block_size):
        raise ValueError(
            "DFlash2 sliding_attention layers require an integer window >= block_size"
        )
    if is_speculators:
        backbone_use_sw = raw["transformer_layer_config"].get(
            "use_sliding_window", has_sliding
        )
        if backbone_use_sw is not has_sliding:
            raise ValueError("Conflicting DFlash2 sliding-window settings")
    # Per-query window W: block position j sees W - 1 - j prefix rows plus the block.
    context_windows = tuple(
        int(sliding_window) if lt == "sliding_attention" else None for lt in layer_types
    )
    if causal_blocks and any(w is None for w in context_windows):
        raise ValueError(
            "Causal DFlash2 draft blocks require sliding-window attention on all layers"
        )

    nested_target = target_config.get("text_config")
    target_text = nested_target if isinstance(nested_target, Mapping) else target_config
    if target_text.get("hidden_size") != hidden_size:
        raise ValueError("DFlash2 target hidden_size mismatch")
    # vLLM configs that split padding store the padded size in padded_vocab_size
    # and rewrite vocab_size to the unpadded size; other configs serialize None.
    padded_vocab = target_text.get("padded_vocab_size")
    target_vocab = (
        target_text.get("vocab_size") if padded_vocab is None else padded_vocab
    )
    if target_vocab != vocab_size:
        raise ValueError("DFlash2 target vocab_size mismatch")
    unpadded_vocab = target_text.get("unpadded_vocab_size")
    if unpadded_vocab is None and padded_vocab is not None:
        unpadded_vocab = target_text.get("vocab_size")
    if unpadded_vocab is None:
        proposal_vocab_size = vocab_size
    else:
        if type(unpadded_vocab) is not int or not 0 < unpadded_vocab <= vocab_size:
            raise ValueError("Invalid target unpadded_vocab_size")
        proposal_vocab_size = unpadded_vocab
    if selector_top_k > proposal_vocab_size:
        raise ValueError("DFlash2 selector_top_k exceeds the target vocabulary")

    if (
        not isinstance(taps_raw, list)
        or not taps_raw
        or any(type(i) is not int for i in taps_raw)
        or len(set(taps_raw)) != len(taps_raw)
    ):
        raise ValueError("DFlash2 target hidden-state taps must be distinct integers")

    target_model_type = target_text.get("model_type") or target_config.get("model_type")
    if target_model_type in _INKLING2_MODEL_TYPES:
        capture_depth = _inkling2_capture_depth(target_text)
        if any(not 0 <= i <= capture_depth for i in taps_raw):
            raise ValueError("DFlash2 Inkling 2 tap index exceeds logical visit depth")
        capture_layer_ids = tuple(taps_raw)
    else:
        capture_depth = _validate_positive_int(
            target_text.get("num_hidden_layers"), "target num_hidden_layers"
        )
        if is_speculators:
            if any(not 0 <= i <= capture_depth for i in taps_raw):
                raise ValueError("DFlash2 Speculators tap index out of target range")
            capture_layer_ids = tuple(taps_raw)
        else:
            if any(not 0 <= i < capture_depth for i in taps_raw):
                raise ValueError("DFlash2 target_layer_ids out of target range")
            capture_layer_ids = tuple(i + 1 for i in taps_raw)

    mlx_cfg = DFlash2Config(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rope_scaling=None,
        block_size=block_size,
        runtime_block_size=None,
        mask_token_id=mask_token_id,
        target_layer_ids=list(range(len(capture_layer_ids))),
        layer_types=list(layer_types),
        sliding_window=int(sliding_window) if has_sliding else None,
        final_logit_softcapping=pre_softcap,
        input_embedding_scale=input_embedding_scale,
        output_multiplier=output_multiplier,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        is_causal=False,
        no_rope_layers=list(no_rope_raw),
    )
    return DFlash2SpecMetadata(
        config=mlx_cfg,
        proposal_vocab_size=proposal_vocab_size,
        capture_layer_ids=capture_layer_ids,
        num_target_layers=capture_depth,
        context_windows=context_windows,
        causal_blocks=causal_blocks,
        sample_from_anchor=sample_from_anchor,
        is_speculators=is_speculators,
    )


def load_dflash2(
    checkpoint_dir: str | Path, *, target_config: Mapping[str, Any]
) -> DFlash2DraftModel:
    """Validate target compatibility and load one unsharded DFlash2 checkpoint."""
    path = Path(checkpoint_dir)
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("DFlash2 config.json must contain an object")
    meta = parse_dflash2_config(raw, target_config=target_config)
    model = DFlash2DraftModel(meta.config)
    load_draft_weights(
        model,
        path,
        model_name="DFlash2",
        skip=_DFLASH2_SKIP_KEYS,
        key_map=_sanitize_dflash2_key,
    )
    object.__setattr__(model, "_vllm_metal_meta", meta)
    return model


class _MlxLmDFlash2Capture(AuxHiddenStateCapture):
    """Capture MLX-LM decoder taps, normalizing the final-layer tap."""

    def __init__(
        self,
        target: nn.Module,
        capture_layer_ids: tuple[int, ...],
        num_target_layers: int,
    ) -> None:
        super().__init__(target, capture_layer_ids)
        self._final_layer_id = num_target_layers
        self._final_norm = target.model.norm

    def run(
        self, forward: Callable[..., _Output], *args: Any, **kwargs: Any
    ) -> tuple[_Output, tuple[mx.array, ...]]:
        output, features = super().run(forward, *args, **kwargs)
        return output, tuple(
            self._final_norm(feature) if i == self._final_layer_id else feature
            for i, feature in zip(self.layer_ids, features, strict=True)
        )


class DFlash2BlockLayers:
    """Block-scoped grouped dynamic convolutions around paged draft attention."""

    def __init__(self, model: DFlash2DraftModel) -> None:
        self.model = model

    def project_context_kv(
        self, layer_idx: int, context: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array]:
        layer = self.model.layers[layer_idx]
        attn = layer.self_attn
        k = attn.k_norm(
            attn.k_proj(context).reshape(-1, attn.n_kv_heads, attn.head_dim)
        )
        if layer.use_rope:
            k = self.model.rope(k[:, :, None, :], offset=offsets)[:, :, 0, :]
        v = attn.v_proj(context).reshape(k.shape)
        return k, v

    def init_block_state(self, embeddings: mx.array) -> mx.array:
        return embeddings

    def begin_block_layer(
        self, layer_idx: int, state: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, mx.array]]:
        layer = self.model.layers[layer_idx]
        attn = layer.self_attn
        batch, width, _ = state.shape
        conv_x, attn_kernel = layer.attention_conv.prepare(layer.input_layernorm(state))
        q = attn.q_norm(
            attn.q_proj(conv_x).reshape(batch, width, attn.n_heads, attn.head_dim)
        ).transpose(0, 2, 1, 3)
        bk = attn.k_norm(
            attn.k_proj(conv_x).reshape(batch, width, attn.n_kv_heads, attn.head_dim)
        ).transpose(0, 2, 1, 3)
        bv = (
            attn.v_proj(conv_x)
            .reshape(batch, width, attn.n_kv_heads, attn.head_dim)
            .transpose(0, 2, 1, 3)
        )
        if layer.use_rope:
            q = self.model.rope(q, offset=offsets)
            bk = self.model.rope(bk, offset=offsets)
        q_rows = mx.contiguous(q.transpose(0, 2, 1, 3)).reshape(
            -1, attn.n_heads, attn.head_dim
        )
        k_rows = mx.contiguous(bk.transpose(0, 2, 1, 3)).reshape(
            -1, attn.n_kv_heads, attn.head_dim
        )
        v_rows = mx.contiguous(bv.transpose(0, 2, 1, 3)).reshape(
            -1, attn.n_kv_heads, attn.head_dim
        )
        return q_rows, k_rows, v_rows, (state, attn_kernel)

    def end_block_layer(
        self,
        layer_idx: int,
        saved_state: tuple[mx.array, mx.array],
        attn_out: mx.array,
    ) -> mx.array:
        layer = self.model.layers[layer_idx]
        residual, attn_kernel = saved_state
        h = residual + layer.attention_conv.finish(
            layer.self_attn.o_proj(attn_out), attn_kernel
        )
        mlp_in, mlp_kernel = layer.mlp_conv.prepare(layer.post_attention_layernorm(h))
        return h + layer.mlp_conv.finish(layer.mlp(mlp_in), mlp_kernel)


class CandidateSelectorProposalHead:
    """DFlash2 top-K unary + rank-R bilinear transition walk head."""

    needs_anchor_features = False
    supports_sampling = True
    tokens_kwargs: Mapping[str, Any] = {}

    def __init__(
        self,
        model: DFlash2DraftModel,
        *,
        proposal_vocab_size: int,
        sample_from_anchor: bool,
        activation_dtype: mx.Dtype,
    ) -> None:
        self.model = model
        self.proposal_vocab_size = proposal_vocab_size
        self.extra_slots = 0 if sample_from_anchor else 1
        self.activation_dtype = activation_dtype

    def block_width(self, num_draft_tokens: int) -> int:
        return num_draft_tokens + self.extra_slots

    def validate_options(self, **kwargs: Any) -> None:
        if kwargs:
            raise TypeError(f"Unexpected DFlash2 compile options: {sorted(kwargs)}")

    def embed_block(self, anchors: mx.array, num_draft_tokens: int) -> mx.array:
        cfg = self.model.config
        validate_num_draft_tokens(
            num_draft_tokens,
            cfg.block_size,
            extra_slots=self.extra_slots,
            name="DFlash2",
        )
        validate_anchor_metadata(anchors, name="DFlash2")
        if self.model.embed_tokens is None:
            raise RuntimeError("Bind target model before DFlash2 drafting")
        mask_count = num_draft_tokens + self.extra_slots - 1
        anchor_col = anchors.astype(mx.int32)[:, None]
        inputs = (
            anchor_col
            if mask_count == 0
            else mx.concatenate(
                [
                    anchor_col,
                    mx.full(
                        (anchors.shape[0], mask_count),
                        int(cfg.mask_token_id),
                        dtype=mx.int32,
                    ),
                ],
                axis=1,
            )
        )
        return self.model._embed_input_tokens(inputs).astype(self.activation_dtype)

    def decode(
        self,
        state: mx.array,
        anchors: mx.array,
        *,
        num_draft_tokens: int,
        temperatures: mx.array | None = None,
        seeds: mx.array | None = None,
    ) -> mx.array | tuple[mx.array, mx.array, mx.array]:
        if self.model.lm_head is None:
            raise RuntimeError("Bind target model before DFlash2 drafting")
        sliced = state[:, self.extra_slots : self.extra_slots + num_draft_tokens]
        hidden = self.model.norm(sliced)
        logits = self.model._logits(hidden)[..., : self.proposal_vocab_size]
        if temperatures is None and seeds is None:
            return self.model.candidate_selector.select(
                hidden, logits, anchors.reshape(-1), _greedy_scores
            ).astype(mx.int32)
        if temperatures is None or seeds is None:
            raise ValueError("DFlash2 sampling requires both temperatures and seeds")
        batch = anchors.reshape(-1).shape[0]
        if temperatures.shape != (batch,) or seeds.shape != (batch,):
            raise ValueError(
                "DFlash2 sampling needs one temperature and seed per request row"
            )
        return _sampled_candidate_walk(
            self.model,
            hidden,
            logits,
            anchors.reshape(-1),
            num_draft_tokens=num_draft_tokens,
            temperatures=temperatures,
            seeds=seeds,
        )

    def extract_tokens(
        self, output: mx.array | tuple[mx.array, mx.array, mx.array]
    ) -> mx.array:
        if isinstance(output, tuple):
            return output[0]
        return output

    def extract_sampling(
        self, output: mx.array | tuple[mx.array, mx.array, mx.array]
    ) -> tuple[mx.array, mx.array]:
        if not isinstance(output, tuple):
            raise TypeError("DFlash2 greedy proposals have no draft probabilities")
        return output[1], output[2]


def dflash2_spec(
    model: DFlash2DraftModel,
    *,
    target_model: nn.Module,
    metadata: DFlash2SpecMetadata | None = None,
) -> BlockDraftSpec:
    """Build a :class:`BlockDraftSpec` for an MLX-VLM DFlash2 model."""
    meta = metadata or getattr(model, "_vllm_metal_meta", None)
    if not isinstance(meta, DFlash2SpecMetadata):
        raise ValueError("DFlash2 model is missing validated DFlash2SpecMetadata")
    DFlashDraftModel.bind(model, target_model)
    if not meta.is_speculators:
        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        embed_fn = getattr(inner, "embed", None)
        if callable(embed_fn):
            model.embed_tokens = embed_fn
    cfg = meta.config
    activation_dtype = model.fc.weight.dtype

    def build_capture(target: nn.Module) -> TargetAuxCapture:
        if _resolve_native_capture_owner(target) is not None:
            return NativeBackboneCapture(target, meta.capture_layer_ids)
        return _MlxLmDFlash2Capture(
            target, meta.capture_layer_ids, meta.num_target_layers
        )

    return BlockDraftSpec(
        geometry=BlockDraftGeometry(
            name="DFlash2",
            hidden_size=cfg.hidden_size,
            vocab_size=meta.proposal_vocab_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            block_size=cfg.block_size,
            target_layer_ids=meta.capture_layer_ids,
            context_windows=meta.context_windows,
            causal_blocks=meta.causal_blocks,
            activation_dtype=activation_dtype,
            block_anchored_window=False,
        ),
        mixer=ConcatLinearMixer(
            model.fc, model.hidden_norm, num_layers=cfg.num_hidden_layers
        ),
        layers=DFlash2BlockLayers(model),
        head=CandidateSelectorProposalHead(
            model,
            proposal_vocab_size=meta.proposal_vocab_size,
            sample_from_anchor=meta.sample_from_anchor,
            activation_dtype=activation_dtype,
        ),
        capture_factory=build_capture,
    )
