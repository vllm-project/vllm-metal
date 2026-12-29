# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Z Lab
# Copyright (c) 2026 vLLM Metal contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Qwen3 DFlash checkpoint weights, target capture, and paged BlockDraftSpec.

Adapted from z-lab/dflash's model_mlx.py at 07ebd93db9f472af339b644bb70221ad8428328a.
The caller owns the target embedding, output projection, and captured features.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import MLP

from vllm_metal.patches.aux_hidden_states import AuxHiddenStateCapture, _Output
from vllm_metal.v1.spec_decode.block_draft_paged import (
    BlockDraftGeometry,
    BlockDraftSpec,
    ConcatLinearMixer,
)
from vllm_metal.v1.spec_decode.draft_checkpoint import (
    COMMON_DRAFT_OPTIONS,
    default_rope_theta,
    load_draft_weights,
    speculators_layout,
    validate_anchor_metadata,
    validate_anchors,
    validate_num_draft_tokens,
)


@dataclass(frozen=True)
class DFlashConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    num_target_layers: int
    max_position_embeddings: int
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    rms_norm_eps: float
    rope_theta: float

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name in {
                "target_layer_ids",
                "mask_token_id",
                "rms_norm_eps",
                "rope_theta",
            }:
                continue
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"DFlash {field.name} must be a positive integer")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("DFlash requires divisible GQA heads and an even head_dim")
        if self.block_size < 2 or self.block_size > self.max_position_embeddings:
            raise ValueError(
                "DFlash block_size must fit the context and include an anchor"
            )
        if (
            type(self.mask_token_id) is not int
            or not 0 <= self.mask_token_id < self.vocab_size
        ):
            raise ValueError("DFlash mask_token_id must be in the target vocabulary")
        if not self.target_layer_ids or any(
            type(i) is not int or not 0 <= i < self.num_target_layers
            for i in self.target_layer_ids
        ):
            raise ValueError("DFlash target_layer_ids must name target decoder outputs")
        for name in ("rms_norm_eps", "rope_theta"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"DFlash {name} must be finite and positive")

    @property
    def capture_layer_ids(self) -> tuple[int, ...]:
        """Bridge indices; DFlashTargetCapture normalizes the final-layer tap."""
        return tuple(i + 1 for i in self.target_layer_ids)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DFlashConfig:
        if (
            raw.get("architectures") != ["DFlashDraftModel"]
            or raw.get("model_type") != "qwen3"
        ):
            raise ValueError("Expected a z-lab Qwen3 DFlashDraftModel checkpoint")
        supported = {
            **COMMON_DRAFT_OPTIONS,
            "rope_parameters": None,
            "sample_from_anchor": False,
        }
        for name, expected in supported.items():
            if raw.get(name, expected) != expected:
                raise ValueError(f"Unsupported DFlash {name}: {raw[name]!r}")
        draft = raw.get("dflash_config")
        if not isinstance(draft, dict):
            raise ValueError("DFlash checkpoint requires dflash_config")
        for name, expected in {
            "input_embedding_scale": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "sample_from_anchor": False,
        }.items():
            if draft.get(name, expected) != expected:
                raise ValueError(f"Unsupported DFlash {name}")
        try:
            values = {
                f.name: raw[f.name]
                for f in fields(cls)
                if f.name not in {"target_layer_ids", "mask_token_id", "block_size"}
            }
            values.update(
                target_layer_ids=tuple(draft["target_layer_ids"]),
                mask_token_id=draft["mask_token_id"],
                block_size=draft.get("block_size", raw.get("block_size")),
            )
            config = cls(**values)
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Incomplete DFlash checkpoint configuration: {exc}"
            ) from exc
        if (
            "block_size" in draft
            and "block_size" in raw
            and draft["block_size"] != raw["block_size"]
        ):
            raise ValueError("Conflicting DFlash block_size values")
        if (
            raw.get("layer_types", ["full_attention"] * config.num_hidden_layers)
            != ["full_attention"] * config.num_hidden_layers
        ):
            raise ValueError("Only full-attention DFlash layers are supported")
        return config

    @classmethod
    def from_speculators(
        cls, raw: Mapping[str, Any], target: Mapping[str, Any]
    ) -> tuple[DFlashConfig, tuple[int | None, ...], bool]:
        """Return the config, per-layer prefix windows, and within-block causality."""
        merged, windows, causal_blocks = speculators_layout(
            raw,
            target,
            algorithm="dflash",
            architectures=("DFlashDraftModel",),
            options={**COMMON_DRAFT_OPTIONS, "sample_from_anchor": False},
            name="DFlash",
        )
        rope_theta = default_rope_theta(merged, "DFlash")
        try:
            values = {
                f.name: merged[f.name]
                for f in fields(cls)
                if f.name not in {"target_layer_ids", "rope_theta"}
            }
            config = cls(
                **values,
                target_layer_ids=tuple(merged["target_layer_ids"]),
                rope_theta=rope_theta,
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Incomplete DFlash checkpoint configuration: {exc}"
            ) from exc
        config.validate_target(target)
        return config, windows, causal_blocks

    def validate_target(self, target: Mapping[str, Any]) -> None:
        """Check structural compatibility; the checkpoint still determines pairing."""
        expected = {
            "model_type": "qwen3",
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "num_hidden_layers": self.num_target_layers,
        }
        for name, value in expected.items():
            if target.get(name) != value:
                raise ValueError(f"DFlash target {name} must be {value!r}")


class DFlashTargetCapture(AuxHiddenStateCapture):
    """Adapt native Qwen3 capture to DFlash's HF hidden-state tuple contract.

    The shared bridge always observes pre-norm decoder outputs. HF replaces
    its last hidden-state entry with the final normalized output, so only a
    checkpoint tap at target layer N-1 needs the target's final norm here.
    The target owns its parameters; captured features remain call-scoped.
    """

    def __init__(self, target: nn.Module, config: DFlashConfig) -> None:
        config.validate_target(vars(target.args))
        super().__init__(target, config.capture_layer_ids)
        self._final_layer_id = config.num_target_layers
        self._final_norm = target.model.norm

    def run(
        self, forward: Callable[..., _Output], *args: Any, **kwargs: Any
    ) -> tuple[_Output, tuple[mx.array, ...]]:
        output, features = super().run(forward, *args, **kwargs)
        return output, tuple(
            self._final_norm(feature) if i == self._final_layer_id else feature
            for i, feature in zip(self.layer_ids, features, strict=True)
        )


class _Attention(nn.Module):
    def __init__(self, config: DFlashConfig) -> None:
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(
            config.hidden_size, self.n_heads * config.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.n_kv_heads * config.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.n_kv_heads * config.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.n_heads * config.head_dim, config.hidden_size, bias=False
        )
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def project_block(
        self,
        x: mx.array,
        rope: nn.RoPE,
        offset: int | mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        batch, width, _ = x.shape
        q = self.q_norm(
            self.q_proj(x).reshape(batch, width, self.n_heads, -1)
        ).transpose(0, 2, 1, 3)
        bk = self.k_norm(
            self.k_proj(x).reshape(batch, width, self.n_kv_heads, -1)
        ).transpose(0, 2, 1, 3)
        bv = (
            self.v_proj(x)
            .reshape(batch, width, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        return rope(q, offset=offset), rope(bk, offset=offset), bv


class _DecoderLayer(nn.Module):
    def __init__(self, config: DFlashConfig) -> None:
        super().__init__()
        self.self_attn = _Attention(config)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


class DFlashModel(nn.Module):
    """Qwen3 block-draft weight container shared by DFlash and Qwen3 DSpark."""

    def __init__(
        self,
        config: DFlashConfig,
        *,
        context_windows: tuple[int | None, ...] | None = None,
        causal_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.context_windows = context_windows or (None,) * config.num_hidden_layers
        self.causal_blocks = causal_blocks
        self.fc = nn.Linear(
            len(config.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [_DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope = nn.RoPE(config.head_dim, traditional=False, base=config.rope_theta)

    def validate_anchors(self, anchors: mx.array) -> None:
        """Synchronously validate external token IDs before entering the draft loop."""
        validate_anchors(anchors, self.config.vocab_size, name="DFlash")


def load_dflash(path: str | Path, *, target_config: Mapping[str, Any]) -> DFlashModel:
    """Validate the target before loading a local, single-file z-lab or Speculators checkpoint."""
    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    if raw.get("speculators_model_type") == "dflash":
        config, windows, causal_blocks = DFlashConfig.from_speculators(
            raw, target_config
        )
        model = DFlashModel(
            config, context_windows=windows, causal_blocks=causal_blocks
        )
        # Speculators stores copies of the verifier's embedding and head but
        # uses the verifier's own at runtime, as DFlash does here.
        skip = frozenset({"embed_tokens.weight", "lm_head.weight"})
    else:
        config = DFlashConfig.from_dict(raw)
        config.validate_target(target_config)
        model = DFlashModel(config)
        skip = frozenset()
    load_draft_weights(model, path, model_name="DFlash", skip=skip)
    return model


class Qwen3BlockLayers:
    """Shared context/block K/V projections over Qwen3 block-draft layers."""

    def __init__(self, model: DFlashModel) -> None:
        self.model = model

    def project_context_kv(
        self, layer_idx: int, context: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array]:
        cfg = self.model.config
        attn = self.model.layers[layer_idx].self_attn
        k = attn.k_norm(
            attn.k_proj(context).reshape(-1, cfg.num_key_value_heads, cfg.head_dim)
        )
        # Treat packed tokens as a batch of one-token rows, allowing each
        # request's absolute position to be passed to native RoPE.
        k = self.model.rope(k[:, :, None, :], offset=offsets)[:, :, 0, :]
        v = attn.v_proj(context).reshape(k.shape)
        return k, v

    def init_block_state(self, embeddings: mx.array) -> mx.array:
        return embeddings

    def begin_block_layer(
        self, layer_idx: int, state: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        cfg = self.model.config
        layer = self.model.layers[layer_idx]
        x = layer.input_layernorm(state)
        q, bk, bv = layer.self_attn.project_block(x, self.model.rope, offsets)
        # Transpose/reshape may preserve head-major storage. The Metal
        # attention and scatter kernels require dense token rows.
        q_rows = mx.contiguous(q.transpose(0, 2, 1, 3)).reshape(
            -1, cfg.num_attention_heads, cfg.head_dim
        )
        k_rows = mx.contiguous(bk.transpose(0, 2, 1, 3)).reshape(
            -1, cfg.num_key_value_heads, cfg.head_dim
        )
        v_rows = mx.contiguous(bv.transpose(0, 2, 1, 3)).reshape(
            -1, cfg.num_key_value_heads, cfg.head_dim
        )
        return q_rows, k_rows, v_rows, state

    def end_block_layer(
        self, layer_idx: int, saved_state: mx.array, attn_out: mx.array
    ) -> mx.array:
        layer = self.model.layers[layer_idx]
        h = saved_state + layer.self_attn.o_proj(attn_out)
        return h + layer.mlp(layer.post_attention_layernorm(h))


class ParallelProposalHead:
    """DFlash parallel prediction head over slots ``1..K`` with borrowed target head."""

    extra_slots = 1
    needs_anchor_features = False
    tokens_kwargs: Mapping[str, Any] = {}

    def __init__(
        self,
        model: DFlashModel,
        *,
        embed: Callable[[mx.array], mx.array],
        project: Callable[[mx.array], mx.array],
    ) -> None:
        self.model = model
        self.embed = embed
        self.project = project

    def block_width(self, num_draft_tokens: int) -> int:
        return num_draft_tokens + 1

    def validate_options(self, **kwargs: Any) -> None:
        unknown = set(kwargs) - {"embed", "project"}
        if unknown:
            raise TypeError(f"Unexpected DFlash compile options: {sorted(unknown)}")

    def embed_block(
        self,
        anchors: mx.array,
        num_draft_tokens: int,
        *,
        embed: Callable[[mx.array], mx.array] | None = None,
    ) -> mx.array:
        cfg = self.model.config
        validate_num_draft_tokens(
            num_draft_tokens, cfg.block_size, extra_slots=1, name="DFlash"
        )
        validate_anchor_metadata(anchors, name="DFlash")
        inputs = mx.concatenate(
            [
                anchors.astype(mx.int64)[:, None],
                mx.full(
                    (anchors.shape[0], num_draft_tokens),
                    cfg.mask_token_id,
                    dtype=mx.int64,
                ),
            ],
            axis=1,
        )
        embed_fn = self.embed if embed is None else embed
        return embed_fn(inputs)

    def decode(
        self,
        state: mx.array,
        anchors: mx.array,
        *,
        num_draft_tokens: int,
        project: Callable[[mx.array], mx.array] | None = None,
    ) -> mx.array:
        project_fn = self.project if project is None else project
        # Slice before normalization, as in the reference. Normalization produces
        # contiguous rows for the borrowed head; a strided BF16 slice can select
        # a different quantized projection kernel for batched one-token drafts.
        logits = project_fn(self.model.norm(state[:, 1:]))
        if logits.shape != (
            anchors.shape[0],
            num_draft_tokens,
            self.model.config.vocab_size,
        ):
            raise ValueError("DFlash target projection has an incompatible vocabulary")
        return logits

    def extract_tokens(self, output: mx.array) -> mx.array:
        return mx.argmax(output, axis=-1)


def dflash_spec(
    model: DFlashModel,
    *,
    embed: Callable[[mx.array], mx.array] | None = None,
    project: Callable[[mx.array], mx.array] | None = None,
) -> BlockDraftSpec:
    """Build a :class:`BlockDraftSpec` for a Qwen3 DFlash model."""
    cfg = model.config

    def missing_borrowed(*_args: Any) -> mx.array:
        raise RuntimeError("DFlash proposal head requires borrowed embed and project")

    return BlockDraftSpec(
        geometry=BlockDraftGeometry(
            name="DFlash",
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            block_size=cfg.block_size,
            target_layer_ids=cfg.target_layer_ids,
            context_windows=model.context_windows,
            causal_blocks=model.causal_blocks,
            activation_dtype=model.fc.weight.dtype,
        ),
        mixer=ConcatLinearMixer(
            model.fc, model.hidden_norm, num_layers=cfg.num_hidden_layers
        ),
        layers=Qwen3BlockLayers(model),
        head=ParallelProposalHead(
            model,
            embed=missing_borrowed if embed is None else embed,
            project=missing_borrowed if project is None else project,
        ),
        capture_factory=lambda target: DFlashTargetCapture(target, cfg),
    )
