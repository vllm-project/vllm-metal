# SPDX-License-Identifier: Apache-2.0
"""Generic decoder pooling backend.

This module owns packed decoder execution, LAST-token embedding pooling and
STEP ``token_classify`` pooling. Model-family files provide only task-specific
poolers, for example Qwen3 reranker ``classify`` scoring.
"""

from __future__ import annotations

from typing import Any, NoReturn

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.pooling_params import PoolingParams
from vllm.tasks import PoolingTask
from vllm.tokenizers import cached_get_tokenizer

from vllm_metal.attention.context import OffsetCache
from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.pooling.contract import (
    EMBED_TASK,
    TOKEN_CLASSIFY_TASK,
    DecoderPooler,
    DecoderPoolingBatch,
    DecoderPoolingSpan,
    PoolingCapabilities,
)
from vllm_metal.v1.pooling.validation import PoolingConfigView


class DecoderModelView:
    """Access the MLX decoder model shape used by pooling."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.sequence_model = self._sequence_model()

    @property
    def has_sequence_model(self) -> bool:
        return self.sequence_model is not None

    def forward_packed(
        self,
        input_ids: mx.array,
        offset_caches: list[OffsetCache] | None,
    ) -> mx.array:
        assert self.sequence_model is not None
        if offset_caches is None:
            return self.sequence_model(input_ids)
        return self.sequence_model(input_ids, cache=offset_caches)

    def _sequence_model(self) -> Any | None:
        body = getattr(self.model, "model", None)
        return body if callable(body) else None


EMBED_POOLING_ARCH_SUFFIXES = ("ForCausalLM", "ForTextEncoding", "EmbeddingModel")


def is_embed_pooling_architecture(architectures: Any) -> bool:
    """True when the architecture list reads as a decoder embedding model.

    Shared between the LAST-token pooler support check and the load-time
    embedding-only compat scope, so both apply the same rule: pooling
    classify archs (for example Qwen3 rerankers) never count as embedding.
    """
    return any(
        str(architecture).endswith(EMBED_POOLING_ARCH_SUFFIXES)
        for architecture in architectures
    )


class LastTokenEmbeddingPooler:
    """Pool decoder hidden states into normalized LAST-token embeddings."""

    task: PoolingTask = EMBED_TASK

    def __init__(
        self,
        model_view: DecoderModelView,
        config: PoolingConfigView,
    ) -> None:
        self.model_view = model_view
        self.config = config

    def is_supported(self) -> bool:
        return (
            self.config.supports_decoder_embed_config
            and self.model_view.has_sequence_model
            and self._is_decoder_embedding()
        )

    def pool_one(
        self,
        hidden_states: mx.array,
        span: DecoderPoolingSpan,
    ) -> torch.Tensor:
        token_index = span.start_row + span.num_tokens - 1
        return self._pool_token(
            hidden_states, token_index, span.pooling_params.dimensions
        )

    def _pool_token(
        self, hidden_states: mx.array, token_index: int, dimensions: int | None
    ) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError(
                "Metal embed pooling expected hidden states with shape "
                f"[1, tokens, hidden], got {hidden_states.shape} "
                f"for model={self.config.label}."
            )
        if token_index < 0 or token_index >= hidden_states.shape[1]:
            raise ValueError(
                f"Metal embed pooling token index {token_index} is outside hidden "
                f"state shape {hidden_states.shape} for model={self.config.label}."
            )

        vector = hidden_states[0, token_index, :dimensions].astype(mx.float32)
        vector = self._normalize_vector(vector)
        tensor = mlx_to_torch(vector, device="cpu")
        return tensor.detach().clone()

    def _normalize_vector(self, vector: mx.array) -> mx.array:
        norm = mx.sqrt(mx.sum(vector * vector))
        norm = mx.maximum(norm, mx.array(1e-12, dtype=mx.float32))
        return vector / norm

    def _is_decoder_embedding(self) -> bool:
        return is_embed_pooling_architecture(self.config.architectures)


def apply_classify_head(
    logits: mx.array, pooling_params: PoolingParams, pooler_config: Any
) -> mx.array:
    """Apply upstream's logit calibration and ``PoolerClassify`` activation."""
    if pooler_config.logit_mean is not None:
        logits = logits - pooler_config.logit_mean
    if pooler_config.logit_sigma is not None:
        logits = logits / pooler_config.logit_sigma
    use_activation = pooling_params.use_activation
    if use_activation is None:
        use_activation = pooler_config.use_activation is not False
    if not use_activation:
        return logits
    if logits.shape[-1] < 2:
        return mx.sigmoid(logits)
    return mx.softmax(logits, axis=-1)


class StepTokenClassifyPooler:
    """Score STEP rows with the LM-head rows of ``classifier_from_token``.

    Serves ``--convert classify`` with ``method="no_post_processing"`` and
    STEP ``token_classify`` pooling, as upstream's ``StepPool`` and score layer
    do: every prompt row whose token is ``step_tag_id`` (every row when unset)
    gives one logit per classifier token.
    """

    task: PoolingTask = TOKEN_CLASSIFY_TASK

    def __init__(
        self,
        model: Any,
        model_view: DecoderModelView,
        config: PoolingConfigView,
        tokenizer: Any = None,
    ) -> None:
        self.config = config
        self.score_weight = (
            self._score_weight(model, model_view, tokenizer)
            if self._config_supported() and model_view.has_sequence_model
            else None
        )

    def is_supported(self) -> bool:
        return self.score_weight is not None

    def pool_one(
        self,
        hidden_states: mx.array,
        span: DecoderPoolingSpan,
    ) -> torch.Tensor:
        assert self.score_weight is not None
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError(
                "Metal token_classify pooling expected hidden states with shape "
                f"[1, tokens, hidden], got {hidden_states.shape} for model="
                f"{self.config.label}."
            )
        if span.start_pos != 0:
            # Startup refuses the options that split a prompt across steps,
            # so every prompt row must arrive in this span.
            raise RuntimeError(
                "Metal token_classify pooling needs every prompt row in one "
                f"step; the span starts at prompt position {span.start_pos} for "
                f"model={self.config.label}."
            )

        rows = hidden_states[0, span.start_row : span.start_row + span.num_tokens]
        step_tag_id = span.pooling_params.step_tag_id
        if step_tag_id is not None:
            positions = [
                i for i, tok in enumerate(span.token_ids) if tok == step_tag_id
            ]
            rows = rows[mx.array(positions, dtype=mx.int32)]
        logits = rows.astype(mx.float32) @ self.score_weight.T
        logits = apply_classify_head(
            logits, span.pooling_params, self.config.pooler_config
        )
        return mlx_to_torch(logits, device="cpu").detach().clone()

    def _config_supported(self) -> bool:
        hf_config = self.config.hf_config
        return (
            self.config.is_text_only
            and self.config.task in (None, TOKEN_CLASSIFY_TASK)
            and self.config.token_pooling_type == "STEP"
            and not self.config.chunked_processing_enabled
            and getattr(hf_config, "method", None) == "no_post_processing"
            and bool(getattr(hf_config, "classifier_from_token", None))
        )

    def _score_weight(
        self, model: Any, model_view: DecoderModelView, tokenizer: Any
    ) -> mx.array:
        model_config = self.config.model_config
        if tokenizer is None:
            tokenizer = cached_get_tokenizer(
                model_config.tokenizer,
                runner_type=model_config.runner_type,
                tokenizer_mode=model_config.tokenizer_mode,
                revision=model_config.tokenizer_revision,
                trust_remote_code=model_config.trust_remote_code,
            )
        tokens = list(self.config.hf_config.classifier_from_token)
        token_ids = [tokenizer.convert_tokens_to_ids(token) for token in tokens]
        missing = [t for t, i in zip(tokens, token_ids, strict=True) if i is None]
        if missing:
            raise ValueError(
                f"classifier_from_token has tokens outside the vocabulary: {missing} "
                f"for model={self.config.label}."
            )
        ids = mx.array(token_ids, dtype=mx.int32)

        # Same head as the MLX logits: tied embeddings or the text model's lm_head.
        text_model = getattr(model, "language_model", model)
        tied = getattr(text_model, "tie_word_embeddings", None)
        if tied is None:
            tied = getattr(
                getattr(text_model, "args", None), "tie_word_embeddings", False
            )
        if tied:
            assert model_view.sequence_model is not None
            weight = model_view.sequence_model.embed_tokens(ids)
        else:
            lm_head = getattr(text_model, "lm_head", None)
            if lm_head is None or getattr(lm_head, "weight", None) is None:
                raise NotImplementedError(
                    "Metal token_classify pooling reads classifier rows from tied "
                    "embeddings or an lm_head weight, and found neither for "
                    f"model={self.config.label}."
                )
            if isinstance(lm_head, nn.QuantizedLinear):
                biases = getattr(lm_head, "biases", None)
                weight = mx.dequantize(
                    lm_head.weight[ids],
                    lm_head.scales[ids],
                    None if biases is None else biases[ids],
                    group_size=lm_head.group_size,
                    bits=lm_head.bits,
                    mode=lm_head.mode,
                )
            else:
                weight = lm_head.weight[ids]
        return weight.astype(mx.float32)


class MetalDecoderPoolingBackend:
    """Concrete DecoderPoolingBackend for Metal decoder pooling."""

    capabilities = PoolingCapabilities(
        execution_kind="decoder",
        requires_paged_attention=True,
        uses_kv_cache=True,
        supports_chunked_requests=True,
    )

    def __init__(
        self,
        config: PoolingConfigView,
        model_view: DecoderModelView,
        poolers: tuple[DecoderPooler, ...],
    ) -> None:
        self.config = config
        self.model_view = model_view
        self.poolers_by_task = self._supported_poolers_by_task(poolers)

    def supported_tasks(self) -> tuple[PoolingTask, ...]:
        return tuple(self.poolers_by_task)

    def validate_params(self, pooling_params: PoolingParams) -> None:
        self.config.reject_unsupported_pooler_config()
        task = pooling_params.task or EMBED_TASK
        if task not in self.poolers_by_task:
            self._raise_unsupported_task(pooling_params.task)

    def profile_forward(self, input_ids: mx.array) -> mx.array:
        return self.forward_packed(input_ids, None)

    def forward_packed(
        self,
        input_ids: mx.array,
        offset_caches: list[OffsetCache] | None,
    ) -> mx.array:
        if not self.model_view.has_sequence_model:
            raise NotImplementedError(
                "Metal pooling requires an MLX model with a callable "
                f"'.model' transformer body; model={self.config.label}; "
                "runner='pooling'."
            )
        hidden_states = self.model_view.forward_packed(input_ids, offset_caches)
        if not hasattr(hidden_states, "shape") or not hasattr(hidden_states, "dtype"):
            raise ValueError(
                "Metal pooling expected MLX hidden states from model body; "
                f"got {type(hidden_states).__name__} for model={self.config.label}."
            )
        return hidden_states

    def pool_packed(
        self,
        hidden_states: mx.array,
        batch: DecoderPoolingBatch,
    ) -> tuple[torch.Tensor | None, ...]:
        outputs: list[torch.Tensor | None] = []
        for span in batch.spans:
            if not span.is_complete:
                outputs.append(None)
                continue
            outputs.append(self._pool_complete_span(hidden_states, span))
        return tuple(outputs)

    def _pool_complete_span(
        self,
        hidden_states: mx.array,
        span: DecoderPoolingSpan,
    ) -> torch.Tensor:
        task = span.pooling_params.task or EMBED_TASK
        pooler = self.poolers_by_task.get(task)
        if pooler is None:
            self._raise_unsupported_task(span.pooling_params.task)
        return pooler.pool_one(hidden_states, span)

    def _supported_poolers_by_task(
        self,
        poolers: tuple[DecoderPooler, ...],
    ) -> dict[PoolingTask, DecoderPooler]:
        poolers_by_task: dict[PoolingTask, DecoderPooler] = {}
        for pooler in poolers:
            if not pooler.is_supported():
                continue
            if pooler.task in poolers_by_task:
                raise RuntimeError(
                    "Metal pooling found multiple supported poolers for "
                    f"task={pooler.task!r} on model={self.config.label}."
                )
            poolers_by_task[pooler.task] = pooler
        return poolers_by_task

    def _raise_unsupported_task(self, task: PoolingTask | None) -> NoReturn:
        supported_tasks = ", ".join(repr(value) for value in self.supported_tasks())
        supported_hint = supported_tasks or "none"
        raise NotImplementedError(
            f"Metal pooling does not support task={task or EMBED_TASK!r} "
            f"for model={self.config.label}; supported tasks: {supported_hint}."
        )
