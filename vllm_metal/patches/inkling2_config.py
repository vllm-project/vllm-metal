# SPDX-License-Identifier: Apache-2.0
"""Inkling Mini Hugging Face configs for vLLM versions before 0.35.

The model-compat hook imports this in every vLLM process, so it must not
import vLLM model code; the model classes live in ``inkling2_registry``.
"""

from __future__ import annotations

import copy

from transformers import PretrainedConfig


class Inkling2TextHfConfig(PretrainedConfig):
    model_type = "inkling2_loop_text"

    def __init__(self, model_type: str = "inkling2_loop_text", **kwargs):
        super().__init__(**kwargs)
        self.model_type = model_type


class Inkling2LoopConfig(PretrainedConfig):
    model_type = "inkling2_loop"
    sub_configs = {
        "text_config": Inkling2TextHfConfig,
        "vision_config": PretrainedConfig,
    }

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = (
            text_config
            if isinstance(text_config, PretrainedConfig)
            else Inkling2TextHfConfig(**(text_config or {}))
        )
        self.vision_config = (
            vision_config
            if isinstance(vision_config, PretrainedConfig)
            else PretrainedConfig(**(vision_config or {}))
        )


class Inkling2DSparkHfConfig(PretrainedConfig):
    model_type = "inkling2_dspark"

    def __init__(self, text_config=None, **kwargs):
        super().__init__(**kwargs)
        if isinstance(text_config, dict):
            self.text_config = PretrainedConfig(**text_config)
        elif text_config is not None:
            self.text_config = text_config


def get_inkling2_dspark_config(hf_config: PretrainedConfig) -> Inkling2DSparkHfConfig:
    """Derive vLLM's BF16 DSpark draft config from an Inkling 2 ``mtp_config``."""
    text = getattr(hf_config, "text_config", None) or hf_config
    mtp = getattr(hf_config, "mtp_config", None) or getattr(text, "mtp_config", None)
    if not isinstance(mtp, dict) or not mtp:
        raise ValueError("Inkling 2 DSpark requires a checkpoint with mtp_config")
    trained_block_size = int(mtp["block_size"])
    if trained_block_size < 2:
        raise ValueError("Inkling 2 DSpark requires block_size >= 2")
    draft_width = trained_block_size - 1
    text_dict = text.to_dict() if hasattr(text, "to_dict") else dict(vars(text))
    vocab_size = text_dict.get("vocab_size")
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("Inkling 2 DSpark requires a positive text_config.vocab_size")
    dtype = mtp.get("torch_dtype", text_dict.get("torch_dtype", "bfloat16"))
    return Inkling2DSparkHfConfig(
        architectures=["Inkling2DSparkModel"],
        text_config=text_dict,
        mtp_config=copy.deepcopy(mtp),
        quantization_config=None,
        trained_block_size=trained_block_size,
        block_size=draft_width,
        dspark_block_size=draft_width,
        sample_from_anchor=False,
        hidden_size=int(mtp["hidden_size"]),
        intermediate_size=int(mtp["intermediate_size"]),
        num_hidden_layers=int(mtp["num_hidden_layers"]),
        num_attention_heads=int(mtp["num_attention_heads"]),
        num_key_value_heads=int(mtp["num_key_value_heads"]),
        head_dim=int(mtp["head_dim"]),
        max_position_embeddings=int(mtp["max_position_embeddings"]),
        vocab_size=vocab_size,
        torch_dtype=dtype,
        dtype=dtype,
    )
