# SPDX-License-Identifier: Apache-2.0
"""Paged BlockDraftSpec adapter over mlx-vlm's Inkling 2 DSpark drafter."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.speculative.drafters.inkling2_dspark import (
    Model as Inkling2DSparkModel,
)
from mlx_vlm.speculative.drafters.inkling2_dspark import (
    ModelConfig as Inkling2DSparkConfig,
)
from mlx_vlm.speculative.drafters.inkling2_dspark import (
    TextConfig,
)
from mlx_vlm.speculative.drafters.inkling2_dspark.split import Inkling2DSparkSplitter

from vllm_metal.patches.aux_hidden_states import NativeBackboneCapture
from vllm_metal.v1.spec_decode.draft_checkpoint import (
    load_draft_weights,
    quantize_draft_lm_head,
    validate_anchor_metadata,
)


def parse_inkling2_dspark_config(
    raw: Mapping[str, Any], *, target_config: Mapping[str, Any] | None = None
) -> Inkling2DSparkConfig:
    """Parse a bundled Inkling 2 or standalone DSpark config via mlx-vlm."""
    if raw.get("model_type") == "inkling2_dspark":
        cfg = Inkling2DSparkConfig.from_dict(dict(raw))
    else:
        text = Inkling2DSparkSplitter().read_text_config(dict(raw))
        cfg = Inkling2DSparkConfig(text_config=TextConfig.from_dict(text))
    if target_config is not None:
        nested = target_config.get("text_config")
        target_text = nested if isinstance(nested, Mapping) else target_config
        model_type = target_text.get("model_type")
        if model_type not in ("inkling2_text", "inkling2_loop_text") and not (
            not model_type
            and target_config.get("model_type") in ("inkling2", "inkling2_loop")
        ):
            raise ValueError("Inkling 2 DSpark requires an Inkling 2 text target")
        parsed_target = TextConfig.from_dict(dict(target_text))
        # Compare the tokenizer vocabulary: the runner and vLLM both rewrite
        # vocab_size to the unpadded size, while the stored config pads it.
        fields = (
            "hidden_size",
            "unpadded_vocab_size",
            "num_hidden_layers",
            "loop_config",
        )
        for field in fields:
            if field in target_text and getattr(parsed_target, field) != getattr(
                cfg.text_config, field
            ):
                raise ValueError(f"Inkling 2 DSpark target {field} mismatch")
    return cfg


def load_inkling2_dspark(
    checkpoint_dir: str | Path,
    *,
    target_config: Mapping[str, Any] | None = None,
) -> Inkling2DSparkModel:
    """Load mlx-vlm's Inkling 2 DSpark drafter from bundled or standalone weights."""
    path = Path(checkpoint_dir)
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Inkling 2 DSpark config.json must contain an object")
    cfg = parse_inkling2_dspark_config(raw, target_config=target_config)
    model = Inkling2DSparkModel(cfg)
    weight_file = "mtp.safetensors" if (path / "mtp.safetensors").is_file() else None
    load_draft_weights(
        model, path, model_name="Inkling 2 DSpark", weight_file=weight_file
    )
    return model


def mix_dflare_features(
    fuse_weight: mx.array,
    features: Sequence[mx.array],
    row: int,
    norm: nn.RMSNorm,
) -> mx.array:
    """Apply Inkling 2's DFlare softmax-weighted FP32 tap fusion + RMSNorm."""
    dtype = features[0].dtype
    alpha = mx.softmax(fuse_weight.astype(mx.float32), axis=-1).astype(dtype)[row]
    mixed = mx.zeros_like(features[0], dtype=mx.float32)
    for i, feat in enumerate(features):
        mixed = mixed + feat.astype(mx.float32) * alpha[i].astype(mx.float32)
    return norm(mixed).astype(dtype)


class DFlareMixer:
    """Per-layer DFlare softmax-weighted tap fusion."""

    def __init__(self, model: Inkling2DSparkModel) -> None:
        self.model = model

    def mix_contexts(self, features: Sequence[mx.array]) -> tuple[mx.array, ...]:
        return tuple(
            mix_dflare_features(self.model.fuse_weight, features, i, layer.dflare_norm)
            for i, layer in enumerate(self.model.layers)
        )


class Inkling2BlockLayers:
    """Split context/block KV projections and FP32 residual stream per layer."""

    def __init__(self, model: Inkling2DSparkModel) -> None:
        self.model = model

    def project_context_kv(
        self, layer_idx: int, context: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array]:
        attn = self.model.layers[layer_idx].self_attn
        k = attn.k_norm_ctx(
            attn.k_proj_ctx(context).reshape(-1, attn.kv_heads, attn.head_dim)
        )
        k = attn.rope(k[:, :, None, :], offset=offsets)[:, :, 0, :]
        v = attn.v_proj_ctx(context).reshape(k.shape)
        return k, v

    def init_block_state(
        self, embeddings: mx.array
    ) -> tuple[mx.array, mx.array | None]:
        return embeddings, None

    def begin_block_layer(
        self,
        layer_idx: int,
        state: tuple[mx.array, mx.array | None],
        offsets: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, mx.Dtype]]:
        layer = self.model.layers[layer_idx]
        attn = layer.self_attn
        x, residual = state
        dtype = x.dtype
        summed = (
            x
            if residual is None
            else x.astype(mx.float32) + residual.astype(mx.float32)
        )
        next_residual = summed.astype(dtype)
        normed = layer.input_layernorm(summed).astype(dtype)
        q = attn.rope(
            attn.q_norm(attn._heads(attn.q_proj(normed), attn.heads)), offset=offsets
        )
        bk = attn.rope(
            attn.k_norm(attn._heads(attn.k_proj(normed), attn.kv_heads)), offset=offsets
        )
        bv = attn._heads(attn.v_proj(normed), attn.kv_heads)
        q_rows = mx.contiguous(q.transpose(0, 2, 1, 3)).reshape(
            -1, attn.heads, attn.head_dim
        )
        k_rows = mx.contiguous(bk.transpose(0, 2, 1, 3)).reshape(
            -1, attn.kv_heads, attn.head_dim
        )
        v_rows = mx.contiguous(bv.transpose(0, 2, 1, 3)).reshape(
            -1, attn.kv_heads, attn.head_dim
        )
        return q_rows, k_rows, v_rows, (next_residual, dtype)

    def end_block_layer(
        self,
        layer_idx: int,
        saved_state: tuple[mx.array, mx.Dtype],
        attn_out: mx.array,
    ) -> tuple[mx.array, mx.array]:
        layer = self.model.layers[layer_idx]
        residual, dtype = saved_state
        post_sum = layer.self_attn.o_proj(attn_out).astype(
            mx.float32
        ) + residual.astype(mx.float32)
        mlp_out = layer.mlp(layer.post_attention_layernorm(post_sum).astype(dtype))
        return mlp_out, post_sum.astype(dtype)


class RNNMarkovProposalHead:
    """Full-block bidirectional draft pass + folded RNN-hidden Markov decoder."""

    extra_slots = 1
    needs_anchor_features = True
    tokens_kwargs: Mapping[str, Any] = {"return_logits": False}

    def __init__(
        self,
        model: Inkling2DSparkModel,
        *,
        lm_head: Callable[[mx.array], mx.array] | None = None,
    ) -> None:
        self.model = model
        self._lm_head = lm_head

    def block_width(self, num_draft_tokens: int) -> int:
        del num_draft_tokens
        return int(self.model.config.block_size)

    def validate_options(self, *, return_logits: bool = False, **kwargs: Any) -> None:
        del return_logits
        if kwargs:
            raise TypeError(f"Unexpected Inkling 2 DSpark options: {sorted(kwargs)}")

    def embed_block(self, anchors: mx.array, num_draft_tokens: int) -> mx.array:
        del num_draft_tokens
        target = self.model._target
        if target is None:
            raise RuntimeError("Bind target model before Inkling 2 DSpark drafting")
        validate_anchor_metadata(anchors, name="DSpark")
        dtype = self.model.mask_embed.dtype
        embed = target.model.embed(anchors[:, None]).astype(dtype)
        masks = mx.broadcast_to(
            self.model.mask_embed.astype(dtype),
            (anchors.shape[0], self.model.config.block_size - 1, embed.shape[-1]),
        )
        return mx.concatenate([embed, masks], axis=1)

    def decode(
        self,
        state: tuple[mx.array, mx.array | None],
        anchors: mx.array,
        *,
        num_draft_tokens: int,
        anchor_features: Sequence[mx.array] | None = None,
        return_logits: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        model = self.model
        target = model._target
        if target is None or anchor_features is None:
            raise RuntimeError(
                "Inkling 2 DSpark requires bound target and anchor_features"
            )
        x_raw, residual = state
        summed = (
            x_raw.astype(mx.float32)
            if residual is None
            else x_raw.astype(mx.float32) + residual.astype(mx.float32)
        )
        x = model.norm(summed).astype(x_raw.dtype)[:, 1 : num_draft_tokens + 1]
        project = self._lm_head if self._lm_head is not None else target.lm_head
        base = project(x).astype(x.dtype)
        anchor_taps = [f[:, -1, :] if f.ndim == 3 else f for f in anchor_features]
        f_rnn = mix_dflare_features(
            model.fuse_weight, anchor_taps, -1, model.markov_head.dflare_norm
        )[:, None, :]
        context = model.markov_head.context(x, f_rnn)
        rnn_state = mx.zeros(
            (anchors.shape[0], model.config.markov_rank), dtype=x.dtype
        )
        previous = anchors.astype(mx.int32)
        tokens, step_logits_all = [], []
        cap = model.config.final_logit_softcapping
        for i in range(num_draft_tokens):
            rnn_state, bias = model.markov_head.step(rnn_state, previous, context[:, i])
            logits = base[:, i] + bias
            if cap:
                logits = (cap * mx.tanh(logits.astype(mx.float32) / cap)).astype(
                    x.dtype
                )
            logits = logits[:, : model.config.unpadded_vocab_size]
            previous = mx.argmax(logits, axis=-1).astype(mx.int32)
            tokens.append(previous[:, None])
            if return_logits:
                step_logits_all.append(logits[:, None, :])
        token_ids = mx.concatenate(tokens, axis=1)
        if return_logits:
            return token_ids, mx.concatenate(step_logits_all, axis=1)
        return token_ids

    def extract_tokens(self, output: Any) -> mx.array:
        return output[0] if isinstance(output, tuple) else output


def inkling2_dspark_spec(
    model: Inkling2DSparkModel,
    *,
    target_model: nn.Module,
    draft_lm_head_quantization: str | None = None,
) -> Any:
    """Build a :class:`BlockDraftSpec` for mlx-vlm's Inkling 2 DSpark model."""
    from vllm_metal.v1.spec_decode.block_draft_paged import (
        BlockDraftGeometry,
        BlockDraftSpec,
    )

    model.bind(target_model)
    draft_lm_head: Callable[[mx.array], mx.array] | None = None
    if draft_lm_head_quantization is not None:
        target = model._target
        if target is None:
            raise RuntimeError("Bind target model before Inkling 2 DSpark drafting")
        draft_lm_head = quantize_draft_lm_head(
            target.lm_head, draft_lm_head_quantization, name="DSpark"
        )
    cfg = model.config
    windows = tuple(
        cfg.sliding_window_size if i in cfg.local_layer_ids else None
        for i in range(cfg.num_hidden_layers)
    )
    return BlockDraftSpec(
        geometry=BlockDraftGeometry(
            name="DSpark",
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.unpadded_vocab_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            block_size=cfg.block_size,
            target_layer_ids=tuple(cfg.target_layer_ids),
            context_windows=windows,
            causal_blocks=False,
            activation_dtype=model.mask_embed.dtype,
        ),
        mixer=DFlareMixer(model),
        layers=Inkling2BlockLayers(model),
        head=RNNMarkovProposalHead(model, lm_head=draft_lm_head),
        capture_factory=lambda target: NativeBackboneCapture(
            target, tuple(cfg.target_layer_ids)
        ),
    )
