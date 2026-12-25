# SPDX-License-Identifier: Apache-2.0
"""Tiny checkpoint configs for tests that build real engine configs offline."""

TINY_QWEN3_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 256,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 256,
    "max_position_embeddings": 4096,
}

_PHI3_BASE = {
    "architectures": ["Phi3ForCausalLM"],
    "model_type": "phi3",
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 64,
    "pad_token_id": 0,
    "eos_token_id": 2,
    "rms_norm_eps": 1e-5,
    "initializer_range": 0.2,
    "max_position_embeddings": 64,
    "original_max_position_embeddings": 16,
}

_PHI3_FACTORS = {
    "short_factor": [1.0, 2.0] * 8,
    "long_factor": [4.0, 8.0] * 8,
}

TINY_PHI3_CONFIG = _PHI3_BASE | {
    "rope_scaling": {"type": "longrope", **_PHI3_FACTORS},
}

TINY_PHI3_MODERN_CONFIG = _PHI3_BASE | {
    "rope_parameters": {"rope_type": "longrope", **_PHI3_FACTORS},
}

TINY_PHIMOE_CONFIG = TINY_PHI3_CONFIG | {
    "architectures": ["PhiMoEForCausalLM"],
    "model_type": "phimoe",
    "rope_theta": 10000.0,
    "attention_bias": True,
    "lm_head_bias": True,
    "rope_scaling": {
        **TINY_PHI3_CONFIG["rope_scaling"],
        "original_max_position_embeddings": 16,
        "short_mscale": 1.5,
        "long_mscale": 1.25,
    },
}
