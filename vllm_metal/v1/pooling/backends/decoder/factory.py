# SPDX-License-Identifier: Apache-2.0
"""Factory for the decoder pooling backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vllm_metal.v1.pooling.backends.decoder.models.d3 import (
    D3_READOUT_FILE,
    D3ReadoutPooler,
)
from vllm_metal.v1.pooling.backends.decoder.models.qwen3 import (
    RerankerPooler,
)
from vllm_metal.v1.pooling.backends.decoder.runtime import (
    DecoderModelView,
    LastTokenEmbeddingPooler,
    MetalDecoderPoolingBackend,
)
from vllm_metal.v1.pooling.contract import DecoderPoolingBackend
from vllm_metal.v1.pooling.validation import PoolingConfigView


def build_decoder_pooling_backend(
    model: Any,
    model_config: Any,
    tokenizer: Any = None,
    checkpoint_dir: Path | None = None,
) -> DecoderPoolingBackend:
    config = PoolingConfigView(model_config)
    model_view = DecoderModelView(model)
    d3_pooler = D3ReadoutPooler(model_config, checkpoint_dir=checkpoint_dir)
    poolers = (
        LastTokenEmbeddingPooler(model_view, config),
        RerankerPooler(
            model,
            model_view.sequence_model,
            model_config,
            tokenizer,
        ),
        d3_pooler,
    )
    if d3_pooler.d3_config.is_supported and d3_pooler.readout is None:
        # Without the readout the server would start and answer 501 on every
        # decision request; the checkpoint is unusable as served.
        raise ValueError(
            f"d3 checkpoint {config.label} is missing {D3_READOUT_FILE} in "
            f"{checkpoint_dir if checkpoint_dir is not None else '<unresolved>'}: "
            "the classify head cannot score prompts without it."
        )
    backend = MetalDecoderPoolingBackend(config, model_view, poolers)
    if config.converts_to_classifier and not backend.supported_tasks():
        # Without a task the server would start and answer 404 on /score.
        raise ValueError(
            f"Metal pooling cannot serve {config.label} with convert_type="
            "'classify'. It needs LAST pooling, an LM head, and "
            "classifier_from_token entries that are single tokens: two with "
            "method='from_2_way_softmax' or one with 'no_post_processing'; got "
            f"method={getattr(config.hf_config, 'method', None)!r}, "
            "classifier_from_token="
            f"{getattr(config.hf_config, 'classifier_from_token', None)!r}."
        )
    return backend
