# SPDX-License-Identifier: Apache-2.0
"""Tests for block-FP8 preflight rejection before mlx-lm weight loading."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import SimpleNamespace

import mlx_lm.models
import mlx_lm.utils
import pytest

from vllm_metal.quant.awq_config import UnsupportedQuantizationConfigError
from vllm_metal.quant.fp8_config import (
    _MLX_LM_BLOCK_FP8_MODEL_TYPES,
    resolve_mlx_lm_model_type,
    validate_mlx_lm_block_fp8_support,
)

# Pinned mlx-lm models whose Model.sanitize references ``scale_inv`` for
# non-block-FP8 formats rather than 128x128 block-FP8 dequantization.
_MLX_LM_NON_BLOCK_FP8_SCALE_INV_MODELS: frozenset[str] = frozenset(
    {
        # Keeps e4m3 weights with per-tensor / per-row output_scale (Fp8Linear).
        "ministral3",
        # Loads MXFP8 (one E8M0 scale per 32 values), not 128x128 block-FP8.
        "minimax_m3_vl",
    }
)

# Pinned mlx-lm wrapper models that delegate ``Model.sanitize()`` to a
# block-FP8-capable language model rather than defining/inheriting it directly.
_MLX_LM_DELEGATED_BLOCK_FP8_MODELS: frozenset[str] = frozenset({"kimi_k25"})

# Architectures whose block-FP8 ``weight_scale_inv`` dequantization is added by
# ``vllm_metal.compat`` rather than implemented in pinned ``mlx-lm``.
_COMPAT_PATCHED_BLOCK_FP8_MODELS: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
    }
)

# Pinned mlx-lm modules that exit at import time when an optional package is
# missing (olmo calls sys.exit(1) without ai2-olmo / hf_olmo).
_MLX_LM_OPTIONAL_DEP_MODELS: frozenset[str] = frozenset({"olmo"})

_BLOCK_FP8_QC = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}


@pytest.mark.parametrize(
    ("model_type", "architectures", "expected_in_message"),
    [
        ("qwen3", ["Qwen3ForCausalLM"], "'qwen3'"),
        ("qwen3_moe", ["Qwen3MoeForCausalLM"], "'qwen3_moe'"),
        ("llama", ["LlamaForCausalLM"], "'llama'"),
        ("mistral", ["MistralForCausalLM"], "mapped to 'llama'"),
        ("ministral3", ["Mistral3ForConditionalGeneration"], "'ministral3'"),
        ("qwen3_next", ["Qwen3NextForCausalLM"], "'qwen3_next'"),
        ("glm4", ["Glm4ForCausalLM"], "'glm4'"),
    ],
)
def test_rejects_unsupported_block_fp8_architectures(
    model_type: str,
    architectures: list[str],
    expected_in_message: str,
) -> None:
    hf_config = SimpleNamespace(
        model_type=model_type,
        architectures=architectures,
        quantization_config=dict(_BLOCK_FP8_QC),
    )

    with pytest.raises(UnsupportedQuantizationConfigError) as excinfo:
        validate_mlx_lm_block_fp8_support(hf_config)

    assert isinstance(excinfo.value, ValueError)
    msg = str(excinfo.value)
    assert expected_in_message in msg
    assert "[128, 128]" in msg
    assert "MLX-quantized" in msg
    assert "bf16" in msg


def test_rejects_nested_text_config_block_fp8() -> None:
    hf_config = SimpleNamespace(
        model_type="qwen3_vl",
        architectures=["Qwen3VLForConditionalGeneration"],
        text_config=SimpleNamespace(
            model_type="qwen3",
            quantization_config=dict(_BLOCK_FP8_QC),
        ),
    )

    with pytest.raises(UnsupportedQuantizationConfigError, match="qwen3_vl"):
        validate_mlx_lm_block_fp8_support(hf_config)


def test_rejects_draft_block_fp8_and_labels_role() -> None:
    hf_config = SimpleNamespace(
        model_type="qwen3_moe",
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config=dict(_BLOCK_FP8_QC),
    )

    with pytest.raises(UnsupportedQuantizationConfigError) as excinfo:
        validate_mlx_lm_block_fp8_support(hf_config, is_draft=True)

    msg = str(excinfo.value)
    assert "draft model" in msg
    assert "qwen3_moe" in msg


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [
        ("deepseek_v3", None),
        ("kimi_k2", None),
        ("joyai_llm_flash", None),
        ("deepseek_v32", None),
        ("glm_moe_dsa", None),
        ("kimi_k25", None),
        ("mimo_v2_flash", None),
        ("minimax", None),
        ("minimax_m2", None),
        ("mistral4", None),
        ("qwen3_5", ["Qwen3_5ForConditionalGeneration"]),
        ("qwen3_5_moe", ["Qwen3_5MoeForConditionalGeneration"]),
    ],
)
def test_allows_supported_block_fp8_architectures(
    model_type: str,
    architectures: list[str] | None,
) -> None:
    hf_config = SimpleNamespace(
        model_type=model_type,
        architectures=architectures,
        quantization_config=dict(_BLOCK_FP8_QC),
    )

    validate_mlx_lm_block_fp8_support(hf_config)


def test_mistral3_wrapper_checks_delegated_text_model_type() -> None:
    allowed = SimpleNamespace(
        model_type="mistral3",
        text_config=SimpleNamespace(model_type="mistral4"),
        quantization_config=dict(_BLOCK_FP8_QC),
    )
    validate_mlx_lm_block_fp8_support(allowed)

    rejected = SimpleNamespace(
        model_type="mistral3",
        text_config=SimpleNamespace(model_type="ministral3"),
        quantization_config=dict(_BLOCK_FP8_QC),
    )
    with pytest.raises(UnsupportedQuantizationConfigError, match="mistral3"):
        validate_mlx_lm_block_fp8_support(rejected)


def test_allows_mxfp8_ue8m0_32x32_on_any_architecture() -> None:
    hf_config = SimpleNamespace(
        model_type="qwen3",
        quantization_config={
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
        },
    )

    validate_mlx_lm_block_fp8_support(hf_config)


@pytest.mark.parametrize(
    "quantization_config",
    [
        None,
        {"quant_method": "awq", "bits": 4, "group_size": 128},
        {"quant_method": "fp8"},
        {"quant_method": "fp8", "activation_scheme": "dynamic"},
        {"quant_method": "fp8", "weight_block_size": []},
    ],
)
def test_allows_non_block_fp8_and_other_quant_methods(
    quantization_config: dict[str, object] | None,
) -> None:
    hf_config = SimpleNamespace(
        model_type="qwen3",
        quantization_config=quantization_config,
    )

    validate_mlx_lm_block_fp8_support(hf_config)


def test_allows_custom_model_file_with_block_fp8() -> None:
    hf_config = SimpleNamespace(
        model_type="qwen3",
        model_file="custom_model.py",
        quantization_config=dict(_BLOCK_FP8_QC),
    )

    validate_mlx_lm_block_fp8_support(hf_config)


def test_skips_missing_hf_config() -> None:
    validate_mlx_lm_block_fp8_support(None)


def test_resolve_mlx_lm_model_type_applies_arch_and_model_remapping() -> None:
    assert resolve_mlx_lm_model_type("kimi_k2") == "deepseek_v3"
    assert (
        resolve_mlx_lm_model_type("bailing_hybrid", ["BailingMoeV3ForCausalLM"])
        == "bailing_moe_v3"
    )


def _discover_mlx_lm_scale_inv_models() -> set[str]:
    """Return pinned mlx-lm model modules whose Model.sanitize handles scale_inv."""
    discovered: set[str] = set()
    for module_info in pkgutil.iter_modules(mlx_lm.models.__path__):
        try:
            module = importlib.import_module(f"mlx_lm.models.{module_info.name}")
        except (ImportError, SystemExit):
            if module_info.name in _MLX_LM_OPTIONAL_DEP_MODELS:
                continue
            raise
        model_cls = getattr(module, "Model", None)
        if model_cls is None:
            continue
        sanitize = getattr(model_cls, "sanitize", None)
        if sanitize is None:
            continue
        # Unwrap vllm_metal.compat sanitize patches so test ordering cannot hide
        # or fabricate upstream mlx-lm handlers.
        while hasattr(sanitize, "_vllm_metal_original_sanitize"):
            sanitize = sanitize._vllm_metal_original_sanitize
        if "scale_inv" in inspect.getsource(sanitize):
            discovered.add(module_info.name)
    return discovered


def test_block_fp8_allowlist_matches_pinned_mlx_lm() -> None:
    """Fail when pinned mlx-lm changes block-FP8 sanitize or loader support."""
    from mlx_lm.models import deepseek_v3, kimi_k25, mistral3, mistral4

    upstream_handlers = _discover_mlx_lm_scale_inv_models()

    assert _MLX_LM_NON_BLOCK_FP8_SCALE_INV_MODELS <= upstream_handlers
    assert _MLX_LM_DELEGATED_BLOCK_FP8_MODELS.isdisjoint(upstream_handlers)
    assert _COMPAT_PATCHED_BLOCK_FP8_MODELS <= _MLX_LM_BLOCK_FP8_MODEL_TYPES
    assert _COMPAT_PATCHED_BLOCK_FP8_MODELS.isdisjoint(upstream_handlers)

    # Verify delegated wrapper contracts still hold in pinned mlx-lm.
    assert kimi_k25.DeepseekV3LM is deepseek_v3.Model
    assert "DeepseekV3LM.sanitize(" in inspect.getsource(kimi_k25.Model.sanitize)
    assert mistral3.mistral4 is mistral4
    assert '"mistral4"' in inspect.getsource(mistral3.Model.__init__)

    # Fail if pinned mlx-lm adds generic block-FP8 loading inside load_model().
    load_model_src = inspect.getsource(mlx_lm.utils.load_model)
    assert "weight_scale_inv" not in load_model_src
    assert load_model_src.count('quant_method == "fp8"') == 1

    expected_allowlist = (
        (upstream_handlers - _MLX_LM_NON_BLOCK_FP8_SCALE_INV_MODELS)
        | _MLX_LM_DELEGATED_BLOCK_FP8_MODELS
        | _COMPAT_PATCHED_BLOCK_FP8_MODELS
    )
    assert _MLX_LM_BLOCK_FP8_MODEL_TYPES == expected_allowlist
