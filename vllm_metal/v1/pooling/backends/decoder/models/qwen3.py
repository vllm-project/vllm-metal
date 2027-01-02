# SPDX-License-Identifier: Apache-2.0
"""``classify`` pooling for rerankers that vLLM converts from a causal LM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import torch
from vllm.pooling_params import PoolingParams
from vllm.tasks import PoolingTask
from vllm.tokenizers import cached_get_tokenizer

from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.pooling.contract import CLASSIFY_TASK, DecoderPoolingSpan
from vllm_metal.v1.pooling.validation import PoolingConfigView

RERANKER_TASKS: tuple[PoolingTask | None, ...] = (None, CLASSIFY_TASK)
# vLLM's conversion methods and the number of classifier tokens Metal scores.
RERANKER_METHOD_TOKENS = {"from_2_way_softmax": 2, "no_post_processing": 1}


@dataclass(frozen=True, slots=True)
class ClassifierHead:
    token_ids: mx.array
    logits: Callable[[mx.array], mx.array]


@dataclass(frozen=True, slots=True)
class RerankerConfigView:
    config: PoolingConfigView

    @property
    def classifier_tokens(self) -> tuple[str, ...] | None:
        tokens = getattr(self.config.hf_config, "classifier_from_token", None)
        method = getattr(self.config.hf_config, "method", None)
        if not isinstance(tokens, (list, tuple)):
            return None
        if len(tokens) != RERANKER_METHOD_TOKENS.get(method):
            return None
        return tuple(str(token) for token in tokens)

    @property
    def is_supported(self) -> bool:
        return (
            self.config.is_text_only
            and self.config.converts_to_classifier
            and self.config.task in RERANKER_TASKS
            and self.config.uses_last_pooling
            and not self.config.chunked_processing_enabled
            and self.classifier_tokens is not None
        )


class RerankerPooler:
    """Score the LAST token with the LM-head logits of the classifier tokens."""

    task: PoolingTask = CLASSIFY_TASK

    def __init__(
        self,
        model: Any,
        sequence_model: Any | None,
        model_config: Any,
        tokenizer: Any = None,
    ) -> None:
        self.model = model
        self.config = PoolingConfigView(model_config)
        self.reranker_config = RerankerConfigView(self.config)
        if tokenizer is None and self.reranker_config.is_supported:
            tokenizer = cached_get_tokenizer(
                model_config.tokenizer,
                runner_type=model_config.runner_type,
                tokenizer_mode=model_config.tokenizer_mode,
                revision=model_config.tokenizer_revision,
                trust_remote_code=model_config.trust_remote_code,
            )
        self.tokenizer = tokenizer
        self.sequence_model = sequence_model
        self.classifier_head = self._classifier_head()

    def is_supported(self) -> bool:
        return self.reranker_config.is_supported and self.classifier_head is not None

    def pool_one(
        self,
        hidden_states: mx.array,
        span: DecoderPoolingSpan,
    ) -> torch.Tensor:
        token_index = span.start_row + span.num_tokens - 1
        return self._pool_token(hidden_states, token_index, span.pooling_params)

    def _pool_token(
        self,
        hidden_states: mx.array,
        token_index: int,
        pooling_params: PoolingParams,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError(
                "Metal classify pooling expected hidden states with shape "
                f"[1, tokens, hidden], got {hidden_states.shape} for model="
                f"{self.config.label}."
            )
        if token_index < 0 or token_index >= hidden_states.shape[1]:
            raise ValueError(
                f"Metal classify pooling token index {token_index} is outside hidden "
                f"state shape {hidden_states.shape} for model={self.config.label}."
            )

        assert self.classifier_head is not None

        vector = hidden_states[0, token_index, :].astype(mx.float32)
        vocab_logits = mx.squeeze(
            self.classifier_head.logits(vector).astype(mx.float32)
        )
        if vocab_logits.ndim != 1:
            raise ValueError(
                "Metal classify pooling expected classifier logits with shape "
                f"[vocab], got {vocab_logits.shape} for model={self.config.label}."
            )

        token_logits = vocab_logits[self.classifier_head.token_ids]
        # One token is its own score; two are (false, true).
        score = token_logits[-1]
        if token_logits.shape[0] == 2:
            score = score - token_logits[0]
        if self.config.pooler_config.logit_mean is not None:
            score = score - float(self.config.pooler_config.logit_mean)
        if self.config.pooler_config.logit_sigma is not None:
            score = score / float(self.config.pooler_config.logit_sigma)
        if self._classifier_use_activation(pooling_params):
            score = mx.sigmoid(score)

        tensor = mlx_to_torch(score.reshape((1,)), device="cpu")
        return tensor.detach().clone()

    def _word_embeddings_tied(self) -> bool | None:
        for source in (
            self.model,
            getattr(self.model, "args", None),
            self.config.hf_config,
        ):
            value = getattr(source, "tie_word_embeddings", None)
            if value is not None:
                return bool(value)
        return None

    def _tied_embedding_logits_fn(self) -> Any | None:
        if self.sequence_model is None:
            return None
        embed_tokens = getattr(self.sequence_model, "embed_tokens", None)
        as_linear = getattr(embed_tokens, "as_linear", None)
        return as_linear if callable(as_linear) else None

    def _classifier_logits_fn(self) -> Any | None:
        if self.sequence_model is None:
            return None

        lm_head = getattr(self.model, "lm_head", None)
        tied_embedding_logits = self._tied_embedding_logits_fn()
        tied = self._word_embeddings_tied()

        if tied is False:
            return lm_head if callable(lm_head) else None
        if tied is True:
            return tied_embedding_logits
        return None

    def _resolve_token_id(self, token: str) -> int | None:
        if self.tokenizer is None:
            return None

        convert = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            token_id = convert(token)
            if isinstance(token_id, int) and token_id >= 0:
                return token_id

        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            token_ids = encode(token, add_special_tokens=False)
            if isinstance(token_ids, list) and len(token_ids) == 1:
                return int(token_ids[0])

        return None

    def _classifier_token_ids(self) -> list[int] | None:
        tokens = self.reranker_config.classifier_tokens
        if tokens is None:
            return None
        token_ids = [self._resolve_token_id(token) for token in tokens]
        resolved = [token_id for token_id in token_ids if token_id is not None]
        return resolved if len(resolved) == len(tokens) else None

    def _classifier_head(self) -> ClassifierHead | None:
        token_ids = self._classifier_token_ids()
        logits_fn = self._classifier_logits_fn()
        if token_ids is None or logits_fn is None:
            return None
        return ClassifierHead(mx.array(token_ids, dtype=mx.int32), logits_fn)

    def _classifier_use_activation(self, pooling_params: PoolingParams) -> bool:
        if pooling_params.use_activation is not None:
            return pooling_params.use_activation
        return self.config.pooler_config.use_activation is not False
