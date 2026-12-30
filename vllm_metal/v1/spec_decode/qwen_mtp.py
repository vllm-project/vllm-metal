# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 / Qwen3.6 / Qwen3.8 native MTP adapter (``method="mtp"``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_metal.attention.context import OffsetCache
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.compiled_mlp import CompiledMLPBlocks
from vllm_metal.hub import HubCache
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.spec_decode.target_dependent_ar import TargetDependentARProposer

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import MetalModelRunner

logger = init_logger(__name__)

QWEN_MTP_DRAFT_MODEL_TYPE = "qwen3_5_mtp"
# Keep prefill chunk lengths out of mx.compile's shape cache.
_MAX_COMPILED_ROWS = 16


def _uses_compiled(tensor: mx.array) -> bool:
    return tensor.shape[0] <= _MAX_COMPILED_ROWS and tensor.dtype in (
        mx.float16,
        mx.bfloat16,
    )


def is_qwen_mtp(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether the config asks for the Qwen3.5-family native MTP drafter."""
    if getattr(speculative_config, "method", None) != "mtp":
        return False
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    model_type = getattr(
        getattr(draft_model_config, "hf_config", None), "model_type", None
    )
    return model_type == QWEN_MTP_DRAFT_MODEL_TYPE


class QwenMTPAdapter:
    name = "Qwen3.5 MTP"

    def __init__(self, drafter: Any) -> None:
        self._drafter = drafter
        text_config = drafter.config.text_config
        self._num_kv_heads = int(text_config.num_key_value_heads)
        self._head_dim = int(text_config.head_dim)
        self._layer_names = tuple(
            f"mtp_layers.{i}.self_attn" for i in range(len(drafter.layers))
        )
        # RoPE shims only: per-request offsets come from the paged context.
        self._offset_caches = [OffsetCache(0) for _ in drafter.layers]
        self._compiled_fuse = mx.compile(self._fuse_inputs)
        self._compiled_greedy = mx.compile(self._greedy_eager)

    def kv_specs(self, block_size: int, dtype: mx.Dtype) -> dict[str, KVCacheSpec]:
        return {
            name: AttentionSpec(
                block_size=block_size,
                num_kv_heads=self._num_kv_heads,
                head_size=self._head_dim,
                dtype=MLX_TO_TORCH_DTYPE[dtype],
            )
            for name in self._layer_names
        }

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        dtype: mx.Dtype,
        block_size: int,
    ) -> int:
        runtime = SDPAPagedAttentionRuntime(block_size=block_size, dtype=dtype)
        runtime.initialize_from_config(
            storage.config, self._layer_names, storage=storage
        )
        runtime.patch_model(self._drafter)
        return runtime.kv_group_block_sizes()[0]

    def _fuse_inputs(self, ids: mx.array, hidden: mx.array) -> mx.array:
        drafter = self._drafter
        token_embed = drafter._input_embed(ids) * drafter._input_embed_scale
        return drafter.fc(
            mx.concatenate(
                [
                    drafter.pre_fc_norm_embedding(token_embed),
                    drafter.pre_fc_norm_hidden(hidden[None]),
                ],
                axis=-1,
            )
        )

    def _greedy_eager(self, logits_hidden: mx.array) -> mx.array:
        return mx.argmax(self._drafter._lm_head_fn(logits_hidden), axis=-1).astype(
            mx.int32
        )

    def forward_step(
        self,
        tokens: mx.array,
        hidden: mx.array,
    ) -> mx.array:
        drafter = self._drafter
        h = (
            self._compiled_fuse(tokens, hidden)
            if _uses_compiled(hidden)
            else self._fuse_inputs(tokens, hidden)
        )
        # Patched SDPA applies causal masking in the Metal kernel; skip mlx-vlm's mask build.
        for layer, layer_cache in zip(drafter.layers, self._offset_caches, strict=True):
            h = layer(h, mask=None, cache=layer_cache, position_ids=None)
        return drafter.norm(h)[0]

    def sample_greedy(
        self, logits_hidden: mx.array, mask: list[tuple[int, list[int]]] | None = None
    ) -> mx.array:
        if mask:
            # Below min_tokens the sampler suppresses stop tokens; draft the
            # same way so verification never rejects a stop token the target
            # would not have emitted. Eager only: the mask is data-dependent,
            # so it cannot go through the compiled greedy.
            logits = self._drafter._lm_head_fn(logits_hidden)
            for row, stop_ids in mask:
                logits[row, stop_ids] = -float("inf")
            return mx.argmax(logits, axis=-1).astype(mx.int32)
        if _uses_compiled(logits_hidden):
            return self._compiled_greedy(logits_hidden)
        return self._greedy_eager(logits_hidden)

    def profile_warmup(self, tokens: mx.array, max_num_seqs: int) -> None:
        drafter = self._drafter
        embed = drafter._input_embed(tokens) * drafter._input_embed_scale
        num_rows, hidden_size = embed.shape[1], embed.shape[2]
        hidden = mx.zeros((1, num_rows, hidden_size), dtype=embed.dtype)
        positions = mx.arange(num_rows, dtype=mx.int32)[None]
        mx.eval(drafter._forward_hidden(embed, hidden, None, positions))
        rows = mx.zeros((max_num_seqs, hidden_size), dtype=embed.dtype)
        mx.eval(self._greedy_eager(rows))


def _validate_target_dims(drafter: Any, runner: MetalModelRunner) -> None:
    """Check hidden/vocab dims against runner.model_args (mlx-lm omits ``target.config``)."""
    draft_text = drafter.config.text_config
    target_args = runner.model_args
    target_hidden = target_args.get("hidden_size")
    if target_hidden is not None and int(draft_text.hidden_size) != int(target_hidden):
        raise ValueError(
            "Qwen3.5 MTP drafter hidden_size does not match the target model: "
            f"drafter={draft_text.hidden_size}, target={target_hidden}."
        )
    target_vocab = target_args.get("vocab_size")
    if target_vocab is not None and int(draft_text.vocab_size) != int(target_vocab):
        raise ValueError(
            "Qwen3.5 MTP drafter vocab_size does not match the target model: "
            f"drafter={draft_text.vocab_size}, target={target_vocab}."
        )


def build_qwen_mtp_proposer(runner: MetalModelRunner) -> TargetDependentARProposer:
    """Load Qwen3.5 MTP weights before memory profiling and wrap in a proposer."""
    from mlx_vlm.speculative.drafters import (
        load_drafter,
        validate_drafter_compatibility,
    )

    from vllm_metal.config import get_config

    config = runner.vllm_config
    spec = config.speculative_config
    assert spec is not None and spec.draft_model_config is not None
    if get_config().turboquant:
        raise NotImplementedError("Qwen MTP on Metal does not support TurboQuant")

    draft = spec.draft_model_config
    path = HubCache.from_config(config, draft=True).snapshot(
        get_model_download_path(draft.model, revision=draft.revision),
        revision=draft.revision,
        allow_patterns=["*.json", "*.safetensors"],
    )
    drafter, kind = load_drafter(str(path), kind="mtp")
    validate_drafter_compatibility(runner.model, drafter, kind)
    _validate_target_dims(drafter, runner)
    drafter.bind(runner.model)
    CompiledMLPBlocks.install(drafter)
    logger.info(
        "Qwen MTP drafter loaded from %s (%d layer(s))",
        draft.model,
        len(drafter.layers),
    )
    return TargetDependentARProposer(
        adapter=QwenMTPAdapter(drafter),
        runner=runner,
        controller=runner._spec_decode_controller,
    )
