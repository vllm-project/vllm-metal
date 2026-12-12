# SPDX-License-Identifier: Apache-2.0
"""Tests for Metal LoRA adapter loading helpers."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx_lm.models.switch_layers import SwitchGLU
from vllm.lora.layers import LoRAMapping
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData

import vllm_metal.v1.model_runner as model_runner_mod
from tests.stub_runner import make_stub_runner
from vllm_metal.v1.lora import layers as layers_mod
from vllm_metal.v1.lora import model_manager as model_manager_mod
from vllm_metal.v1.lora import peft_loader as peft_loader_mod
from vllm_metal.v1.lora import punica_wrapper as punica_mod
from vllm_metal.v1.lora import runtime as runtime_mod
from vllm_metal.v1.lora import worker_manager as worker_manager_mod


# PunicaWrapperMLX.add_lora_linear
def test_punica_add_lora_linear_no_lora_is_a_passthrough() -> None:
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=2, max_loras=1
    )
    mapping = LoRAMapping(index_mapping=(0, 0), prompt_mapping=(0,))
    wrapper.update_metadata(mapping, lora_index_to_id=[None])

    x = mx.array(np.ones((2, 3), dtype=np.float32))
    y = mx.array(np.full((2, 4), 5.0, dtype=np.float32))
    a_stacked = mx.array(np.ones((2, 1, 3), dtype=np.float32))
    b_stacked = mx.array(np.ones((2, 4, 1), dtype=np.float32))

    out = wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0)
    np.testing.assert_array_equal(np.array(out), np.array(y))


def test_punica_contiguous_run_uses_actual_adapter_rank() -> None:
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=1, max_batches=1, max_loras=1
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=(7,), prompt_mapping=(7,), is_prefill=True),
        lora_index_to_id=[7],
    )
    a_stacked = mx.array(
        np.array([[[1.0], [100.0], [100.0], [100.0]]], dtype=np.float32)
    )
    b_stacked = mx.array(np.array([[[1.0, 100.0, 100.0, 100.0]]], dtype=np.float32))

    out = wrapper.add_lora_linear(
        mx.zeros((1, 1), dtype=mx.float32),
        mx.ones((1, 1), dtype=mx.float32),
        a_stacked,
        b_stacked,
        scale=1.0,
        lora_ranks=[1],
    )

    np.testing.assert_array_equal(np.array(out), [[1.0]])


def test_punica_contiguous_prefill_rank_zero_is_passthrough() -> None:
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=2, max_batches=1, max_loras=1
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=(7, 7), prompt_mapping=(7,), is_prefill=True),
        lora_index_to_id=[7],
    )

    y = mx.ones((2, 1), dtype=mx.float32)
    out = wrapper.add_lora_linear(
        y,
        mx.ones((2, 1), dtype=mx.float32),
        mx.ones((1, 1, 1), dtype=mx.float32),
        mx.ones((1, 1, 1), dtype=mx.float32),
        scale=1.0,
        lora_ranks=[0],
    )

    assert out is y


def test_punica_handles_fragmented_routing() -> None:
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=80, max_batches=80, max_loras=2
    )
    index_mapping = tuple(11 if i % 2 == 0 else 22 for i in range(80))
    wrapper.update_metadata(
        LoRAMapping(
            index_mapping=index_mapping,
            prompt_mapping=(11, 22),
            is_prefill=True,
        ),
        lora_index_to_id=[11, 22],
    )
    a_stacked = mx.array(np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32))
    b_stacked = mx.array(np.array([[[1.0]], [[10.0]]], dtype=np.float32))
    x = mx.array(np.ones((80, 2), dtype=np.float32))
    y = mx.zeros((80, 1), dtype=mx.float32)

    out = wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0)
    np.testing.assert_array_equal(
        np.array(out).flatten(),
        [1.0 if i % 2 == 0 else 10.0 for i in range(80)],
    )


def test_punica_decode_batch_does_not_gather_weights_per_row(monkeypatch) -> None:
    """Decode rows sharing an adapter run one matmul pair, not a weight copy
    per row: per-row gathers cost rows x (in + out) x rank on every wrapped
    layer and made LoRA decode at 48 requests 83% slower than the base model.
    """
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=4, max_loras=2
    )
    wrapper.update_metadata(
        LoRAMapping(
            index_mapping=(11, 11, 22, 11),
            prompt_mapping=(11, 11, 22, 11),
            is_prefill=False,
        ),
        lora_index_to_id=[11, 22],
    )
    a_stacked = mx.array(np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32))
    b_stacked = mx.array(np.array([[[1.0]], [[10.0]]], dtype=np.float32))
    gathered_rows: list[int] = []
    real_take = mx.take

    def spy_take(a, indices, axis=None):
        if axis == 0 and a.ndim == 3:
            gathered_rows.append(int(indices.shape[0]))
        return real_take(a, indices, axis=axis)

    monkeypatch.setattr(punica_mod.mx, "take", spy_take)

    out = wrapper.add_lora_linear(
        mx.zeros((4, 1)), mx.ones((4, 2)), a_stacked, b_stacked, scale=1.0
    )

    np.testing.assert_array_equal(np.array(out).flatten(), [1, 1, 10, 1])
    assert gathered_rows == []


def test_punica_mixed_decode_prefill_does_not_gather_weights_per_row(
    monkeypatch,
) -> None:
    """A decode row next to a prefill chunk must not copy LoRA weights per row.

    Per-row gathers cost rows x out x rank: for a 248k-vocab ``lm_head`` at rank
    64 a few 2k-token image prompts beside one decode asked Metal for a 180 GB
    buffer and killed the engine.
    """
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=5, max_batches=2, max_loras=2
    )
    wrapper.update_metadata(
        LoRAMapping(
            index_mapping=(11, 22, 22, 22, 22),
            prompt_mapping=(11, 22),
            is_prefill=False,
        ),
        lora_index_to_id=[11, 22],
    )
    a_stacked = mx.array(np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32))
    b_stacked = mx.array(np.array([[[1.0]], [[10.0]]], dtype=np.float32))
    gathered_rows: list[int] = []
    real_take = mx.take

    def spy_take(a, indices, axis=None):
        if axis == 0 and a.ndim == 3:
            gathered_rows.append(int(indices.shape[0]))
        return real_take(a, indices, axis=axis)

    monkeypatch.setattr(punica_mod.mx, "take", spy_take)

    out = wrapper.add_lora_linear(
        mx.zeros((5, 1)), mx.ones((5, 2)), a_stacked, b_stacked, scale=1.0
    )

    np.testing.assert_array_equal(np.array(out).flatten(), [1, 10, 10, 10, 10])
    assert gathered_rows == []


def test_punica_output_dtype_matches_base_for_all_routing_paths() -> None:
    routing_cases = (
        ((11, 22, 11, 22), False, np.float32),
        ((11, 11, 11, 11), True, np.float32),
        (tuple(11 if i % 2 == 0 else 22 for i in range(80)), True, np.float32),
    )

    for index_mapping, is_prefill, weight_dtype in routing_cases:
        a_stacked = mx.array(np.array([[[1.0]], [[2.0]]], dtype=weight_dtype))
        b_stacked = mx.array(np.array([[[3.0]], [[4.0]]], dtype=weight_dtype))
        x = mx.ones((len(index_mapping), 1), dtype=mx.float16)
        y = mx.zeros((len(index_mapping), 1), dtype=mx.float16)
        wrapper = punica_mod.PunicaWrapperMLX(
            max_num_batched_tokens=len(index_mapping),
            max_batches=len(index_mapping),
            max_loras=2,
        )
        wrapper.update_metadata(
            LoRAMapping(
                index_mapping=index_mapping,
                prompt_mapping=(11, 22),
                is_prefill=is_prefill,
            ),
            lora_index_to_id=[11, 22],
        )

        out = wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0)

        assert out.dtype == y.dtype


def test_punica_rejects_routing_row_count_mismatch() -> None:
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=2, max_batches=2, max_loras=1
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=(7, 7), prompt_mapping=(7,)),
        lora_index_to_id=[7],
    )

    with pytest.raises(ValueError, match="LoRA routing row count mismatch"):
        wrapper.add_lora_linear(
            mx.zeros((1, 1), dtype=mx.float32),
            mx.ones((1, 1), dtype=mx.float32),
            mx.ones((1, 1, 1), dtype=mx.float32),
            mx.ones((1, 1, 1), dtype=mx.float32),
            scale=1.0,
        )


@pytest.mark.parametrize(
    "index_mapping",
    [(11, 11, 22, 0), (11, 22, 11, 0)],
    ids=["contiguous", "fragmented"],
)
def test_punica_add_lora_embedding_looks_up_each_tokens_adapter(
    index_mapping: tuple[int, ...],
) -> None:
    """Each token adds column ``id`` of its own adapter's A, then that adapter's B."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 2, 5)).astype(np.float32)  # (slots, rank, vocab)
    b = rng.standard_normal((2, 3, 2)).astype(np.float32)  # (slots, hidden, rank)
    token_ids = np.array([4, 1, 1, 3], dtype=np.int32)
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=4, max_loras=2
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=index_mapping, prompt_mapping=index_mapping),
        lora_index_to_id=[11, 22],
    )

    out = wrapper.add_lora_embedding(
        mx.zeros((4, 3)), mx.array(token_ids), mx.array(a), mx.array(b)
    )

    slot_of = {11: 0, 22: 1}
    expected = [
        a[slot_of[lid], :, tid] @ b[slot_of[lid]].T if lid else np.zeros(3)
        for lid, tid in zip(index_mapping, token_ids, strict=True)
    ]
    np.testing.assert_allclose(np.array(out), np.stack(expected), rtol=1e-5)


# MLXLinearWithLoRA wrapper


def test_linear_wrapper_set_lora_writes_into_correct_slot() -> None:
    base = nn.Linear(input_dims=3, output_dims=4, bias=False)
    wrapper = layers_mod.MLXLinearWithLoRA(
        base_layer=base, max_loras=2, max_lora_rank=4, dtype=mx.float32
    )
    assert wrapper.weight is base.weight
    assert not hasattr(wrapper, "bias")

    lora_a = mx.array(np.ones((2, 3), dtype=np.float32))
    lora_b = mx.array(np.ones((4, 2), dtype=np.float32))

    wrapper.set_lora(slot=1, lora_a=lora_a, lora_b=lora_b)

    a_stacked = np.array(wrapper.lora_a_stacked)
    b_stacked = np.array(wrapper.lora_b_stacked)
    assert not a_stacked[0].any()
    np.testing.assert_array_equal(a_stacked[1, :2, :], np.ones((2, 3)))
    np.testing.assert_array_equal(a_stacked[1, 2:, :], np.zeros((2, 3)))
    np.testing.assert_array_equal(b_stacked[1, :, :2], np.ones((4, 2)))
    np.testing.assert_array_equal(b_stacked[1, :, 2:], np.zeros((4, 2)))


def test_linear_wrapper_rank_metadata_is_not_a_module_parameter() -> None:
    wrapper = layers_mod.MLXLinearWithLoRA(
        base_layer=nn.Linear(input_dims=3, output_dims=4, bias=False),
        max_loras=2,
        max_lora_rank=4,
        dtype=mx.float32,
    )

    assert "lora_ranks" not in wrapper.parameters()
    assert "_lora_ranks" not in wrapper.parameters()


@pytest.mark.parametrize(
    "lora_a_shape,lora_b_shape,err_match",
    [
        ((2, 7), (4, 2), "LoRA weight shape mismatch"),  # in_dim mismatch
        ((4, 3), (4, 4), "exceeds max_lora_rank"),  # rank > max_lora_rank
        ((2, 3, 1), (4, 2), "must be 2-D"),  # A not 2-D
        ((2, 3), (4, 3), "does not match B rank"),  # A rank != B rank
    ],
)
def test_linear_wrapper_rejects_bad_weights(
    lora_a_shape, lora_b_shape, err_match
) -> None:
    base = nn.Linear(input_dims=3, output_dims=4, bias=False)
    wrapper = layers_mod.MLXLinearWithLoRA(
        base_layer=base, max_loras=1, max_lora_rank=2, dtype=mx.float32
    )
    a = mx.array(np.ones(lora_a_shape, dtype=np.float32))
    b = mx.array(np.ones(lora_b_shape, dtype=np.float32))
    with pytest.raises(ValueError, match=err_match):
        wrapper.set_lora(0, a, b)


def test_linear_wrapper_call_with_active_lora_changes_output() -> None:
    base = nn.Linear(input_dims=2, output_dims=2, bias=False)
    base.weight = mx.zeros((2, 2), dtype=mx.float32)  # base output is 0

    wrapper = layers_mod.MLXLinearWithLoRA(
        base_layer=base, max_loras=1, max_lora_rank=1, dtype=mx.float32
    )
    punica = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=2, max_batches=1, max_loras=1
    )
    wrapper.set_mapping(punica)
    wrapper.set_lora(
        slot=0,
        lora_a=mx.array(np.array([[1.0, 0.0]], dtype=np.float32)),
        lora_b=mx.array(np.array([[1.0], [0.0]], dtype=np.float32)),
    )

    mapping = LoRAMapping(index_mapping=(42,), prompt_mapping=(42,))
    punica.update_metadata(mapping, lora_index_to_id=[42])

    x = mx.array(np.array([[1.0, 0.0]], dtype=np.float32))
    out = np.array(wrapper(x))
    # base output = [0, 0]; delta = B @ A @ x = [[1],[0]] @ ([1,0]@[1,0]=1) = [[1],[0]]
    np.testing.assert_allclose(out, np.array([[1.0, 0.0]]), rtol=1e-5, atol=1e-6)


# PEFT loader (round-trip through a tmp safetensors file)


def _write_peft_adapter(tmp_path: Path, *, dtype: torch.dtype = torch.float32) -> Path:
    from safetensors.torch import save_file

    config = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj"],
        "use_rslora": False,
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    a = torch.arange(6, dtype=dtype).reshape(2, 3)
    b = torch.arange(8, dtype=dtype).reshape(4, 2)
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    return tmp_path


@pytest.mark.parametrize(
    "torch_dtype,mlx_dtype",
    [
        (torch.float32, mx.float32),
        (torch.float16, mx.float16),
        (torch.bfloat16, mx.bfloat16),
    ],
    ids=["float32", "float16", "bfloat16"],
)
def test_peft_loader_normalizes_module_name_and_preserves_weights(
    tmp_path: Path, torch_dtype: torch.dtype, mlx_dtype: mx.Dtype
) -> None:
    adapter_dir = _write_peft_adapter(tmp_path, dtype=torch_dtype)
    loaded = peft_loader_mod.load_peft_adapter(adapter_dir, lora_id=1)

    assert loaded.lora_id == 1
    assert loaded.rank == 2
    assert "layers.0.self_attn.q_proj" in loaded.weights

    weights = loaded.weights["layers.0.self_attn.q_proj"]
    assert weights.lora_a.dtype == mlx_dtype
    assert weights.lora_b.dtype == mlx_dtype
    np.testing.assert_array_equal(
        np.array(weights.lora_a.astype(mx.float32)), np.arange(6).reshape(2, 3)
    )
    np.testing.assert_array_equal(
        np.array(weights.lora_b.astype(mx.float32)), np.arange(8).reshape(4, 2)
    )
    assert weights.scaling == pytest.approx(4.0)


@pytest.mark.parametrize("use_rslora", [False, True])
@pytest.mark.parametrize(
    "patterns,rank,alpha",
    [
        ({"rank_pattern": {"q_proj": 2}}, 2, 8),
        ({"alpha_pattern": {"q_proj": 16}}, 2, 16),
        ({"rank_pattern": {"q_proj": 2}, "alpha_pattern": {"q_proj": 12}}, 2, 12),
        ({"rank_pattern": {"v_proj": 4}, "alpha_pattern": {"v_proj": 16}}, 2, 8),
    ],
    ids=["rank", "alpha", "rank-and-alpha", "unmatched"],
)
def test_peft_loader_respects_per_module_scaling(
    tmp_path: Path, use_rslora: bool, patterns: dict, rank: int, alpha: int
) -> None:
    """Pattern overrides determine each layer's scale, including rsLoRA."""
    adapter_dir = _write_peft_adapter(tmp_path)
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.update(patterns, use_rslora=use_rslora)
    if "q_proj" in patterns.get("rank_pattern", {}):
        cfg["r"] = 1
    cfg_path.write_text(json.dumps(cfg))

    loaded = peft_loader_mod.load_peft_adapter(adapter_dir, lora_id=1)
    weights = loaded.weights["layers.0.self_attn.q_proj"]
    assert weights.rank == rank
    assert weights.scaling == pytest.approx(alpha / (rank**0.5 if use_rslora else rank))


def test_peft_loader_materializes_weights_before_return(tmp_path: Path) -> None:
    from safetensors.torch import save

    adapter_dir = _write_peft_adapter(tmp_path)
    loaded = peft_loader_mod.load_peft_adapter(adapter_dir, lora_id=1)
    replacement = save(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                2, 3
            ),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                4, 2
            ),
        }
    )
    # Overwrite the same file: save_file atomically replaces it on some versions.
    (adapter_dir / "adapter_model.safetensors").write_bytes(replacement)

    weights = loaded.weights["layers.0.self_attn.q_proj"]
    np.testing.assert_array_equal(np.array(weights.lora_a), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(np.array(weights.lora_b), np.arange(8).reshape(4, 2))


@pytest.mark.parametrize(
    "config_override,err_match",
    [
        ({"r": 1024}, "is greater than max_lora_rank"),
        ({"use_dora": True}, "does not yet support DoRA"),
        (
            {"modules_to_save": ["lm_head"]},
            r"Unsupported modules_to_save: \['lm_head'\]",
        ),
    ],
)
def test_peft_loader_rejects_unsupported_configs(
    tmp_path: Path,
    config_override: dict,
    err_match: str,
) -> None:
    """When called with a LoRAConfig, the loader must surface PEFTHelper's validation."""
    adapter_dir = _write_peft_adapter(tmp_path)
    # Patch the adapter_config.json with the unsupported feature.
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.update(config_override)
    cfg_path.write_text(json.dumps(cfg))

    lora_config = SimpleNamespace(
        max_lora_rank=16, max_cpu_loras=3, max_loras=2, bias_enabled=False
    )
    with pytest.raises(ValueError, match=err_match):
        peft_loader_mod.load_peft_adapter(
            adapter_dir, lora_id=1, lora_config=lora_config
        )


def test_peft_loader_rejects_partial_adapter(tmp_path: Path) -> None:
    """Adapter file with only lora_A (or only lora_B) for a module must fail Explicitly."""
    from safetensors.numpy import save_file

    config = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj"],
        "use_rslora": False,
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    a_only = np.arange(6, dtype=np.float32).reshape(2, 3)
    save_file(
        {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a_only},
        str(tmp_path / "adapter_model.safetensors"),
    )

    with pytest.raises(ValueError, match=r"has lora_a but no matching lora_b"):
        peft_loader_mod.load_peft_adapter(tmp_path, lora_id=1)


def test_peft_loader_without_lora_config_skips_validation(tmp_path: Path) -> None:
    """Backwards-compat: loader without a config still loads even oversized ranks."""
    adapter_dir = _write_peft_adapter(tmp_path)
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["use_dora"] = True
    cfg_path.write_text(json.dumps(cfg))

    # No lora_config -> loader does not run validate_legal, so this succeeds.
    loaded = peft_loader_mod.load_peft_adapter(adapter_dir, lora_id=1)
    assert loaded.lora_id == 1


def test_peft_loader_reads_embedding_lora_and_skips_base_weight(
    tmp_path: Path,
) -> None:
    """PEFT names embedding LoRA ``lora_embedding_A/B`` and saves the base
    embedding next to it; only the LoRA pair is loaded, with its scaling."""
    from safetensors.torch import save_file

    config = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 8,
        "target_modules": ["embed_tokens"],
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    a = torch.arange(10, dtype=torch.float32).reshape(2, 5)  # (rank, vocab)
    b = torch.arange(6, dtype=torch.float32).reshape(3, 2)  # (hidden, rank)
    prefix = "base_model.model.model.embed_tokens"
    save_file(
        {
            f"{prefix}.base_layer.weight": torch.zeros(5, 3),
            f"{prefix}.lora_embedding_A": a,
            f"{prefix}.lora_embedding_B": b,
        },
        str(tmp_path / "adapter_model.safetensors"),
    )

    loaded = peft_loader_mod.load_peft_adapter(tmp_path, lora_id=1)

    assert set(loaded.weights) == {"model.embed_tokens"}
    weights = loaded.weights["model.embed_tokens"]
    np.testing.assert_array_equal(np.array(weights.lora_a), a.numpy())
    np.testing.assert_array_equal(np.array(weights.lora_b), b.numpy())
    assert weights.scaling == pytest.approx(4.0)


# Module-name resolver used by the model manager
@pytest.mark.parametrize(
    "stored_key,lookup,expected_hit",
    [
        ("layers.0.self_attn.q_proj", "layers.0.self_attn.q_proj", True),  # exact
        (
            "language_model.model.layers.0.self_attn.q_proj",
            "layers.0.self_attn.q_proj",
            True,
        ),  # suffix
        (None, "layers.0.x", False),  # missing
    ],
)
def test_lookup_weights_for_module(stored_key, lookup, expected_hit) -> None:
    weights = peft_loader_mod.LoRALayerWeightsMLX(
        module_name=stored_key or "",
        rank=2,
        lora_a=mx.zeros((2, 3)),
        lora_b=mx.zeros((4, 2)),
        scaling=1.0,
    )
    stored = {stored_key: weights} if stored_key is not None else {}
    adapter = peft_loader_mod.LoadedLoRA(lora_id=1, rank=2, weights=stored)
    found = model_manager_mod._lookup_weights_for_module(adapter, lookup)
    assert (found is weights) if expected_hit else (found is None)


# Multi-adapter batching


def _stack_adapters(*per_slot_a: np.ndarray) -> tuple[mx.array, int, int]:
    stacked = np.stack(per_slot_a)
    return mx.array(stacked), int(stacked.shape[1]), int(stacked.shape[2])


def test_punica_routes_two_adapters_in_one_batch() -> None:
    """Token i gets adapter[idx[i]]'s delta — the whole point of punica."""
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=2, max_loras=2
    )
    # Tokens: [adapter 11, adapter 22, adapter 11, adapter 22].
    mapping = LoRAMapping(index_mapping=(11, 22, 11, 22), prompt_mapping=(11, 22))
    wrapper.update_metadata(mapping, lora_index_to_id=[11, 22])

    a0 = np.array([[1.0, 0.0]], dtype=np.float32)  # adapter 11 picks dim 0
    a1 = np.array([[0.0, 1.0]], dtype=np.float32)  # adapter 22 picks dim 1
    a_stacked, _, _ = _stack_adapters(a0, a1)

    b0 = np.array([[1.0]], dtype=np.float32)  # adapter 11: out scale 1
    b1 = np.array([[10.0]], dtype=np.float32)  # adapter 22: out scale 10
    b_stacked = mx.array(np.stack([b0, b1]))

    x = mx.array(
        np.array([[2.0, 3.0], [2.0, 3.0], [4.0, 5.0], [4.0, 5.0]], dtype=np.float32)
    )
    y = mx.zeros((4, 1), dtype=mx.float32)

    out = np.array(wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0))

    # Token 0 (adapter 11): A·x = 2,  B·2 = 2
    # Token 1 (adapter 22): A·x = 3,  B·3 = 30
    # Token 2 (adapter 11): A·x = 4,  B·4 = 4
    # Token 3 (adapter 22): A·x = 5,  B·5 = 50
    np.testing.assert_allclose(out.flatten(), [2.0, 30.0, 4.0, 50.0], rtol=1e-5)


def test_punica_three_adapters_with_no_lora_token() -> None:
    """Mixed batch: 3 adapters + one base-model token."""
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=4, max_loras=3
    )
    mapping = LoRAMapping(index_mapping=(7, 8, 0, 9), prompt_mapping=(7, 8, 0, 9))
    wrapper.update_metadata(mapping, lora_index_to_id=[7, 8, 9])

    # Three rank-1 adapters that each return a scalar = adapter index + 1.
    a_stacked, _, _ = _stack_adapters(
        np.array([[1.0]], dtype=np.float32),
        np.array([[2.0]], dtype=np.float32),
        np.array([[3.0]], dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
    )
    b_stacked = mx.array(
        np.stack(
            [
                np.array([[1.0]], dtype=np.float32),
                np.array([[1.0]], dtype=np.float32),
                np.array([[1.0]], dtype=np.float32),
                np.array([[0.0]], dtype=np.float32),
            ]
        )
    )

    x = mx.array(np.ones((4, 1), dtype=np.float32))
    y = mx.full((4, 1), 100.0, dtype=mx.float32)

    out = np.array(wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0))

    # Adapters add 1, 2, 0 (no LoRA), 3 to the base of 100.
    np.testing.assert_allclose(out.flatten(), [101.0, 102.0, 100.0, 103.0], rtol=1e-5)


def test_punica_batched_matches_per_token_single_adapter_runs() -> None:
    """Cross-check: batched multi-adapter == running each adapter alone per token."""
    rng = np.random.default_rng(0)
    in_dim, out_dim, rank = 4, 5, 2

    # Two random adapters.
    a0, a1 = (
        rng.standard_normal((rank, in_dim)).astype(np.float32),
        rng.standard_normal((rank, in_dim)).astype(np.float32),
    )
    b0, b1 = (
        rng.standard_normal((out_dim, rank)).astype(np.float32),
        rng.standard_normal((out_dim, rank)).astype(np.float32),
    )
    a_stacked = mx.array(np.stack([a0, a1]))
    b_stacked = mx.array(np.stack([b0, b1]))

    x_np = rng.standard_normal((4, in_dim)).astype(np.float32)
    x = mx.array(x_np)
    y_base_np = rng.standard_normal((4, out_dim)).astype(np.float32)

    # Reference: hand-compute per token using whichever adapter is assigned.
    assigned = [33, 44, 33, 44]
    a_ref = {33: a0, 44: a1}
    b_ref = {33: b0, 44: b1}
    expected = y_base_np.copy()
    for i, aid in enumerate(assigned):
        expected[i] += b_ref[aid] @ a_ref[aid] @ x_np[i]

    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=4, max_batches=4, max_loras=2
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=tuple(assigned), prompt_mapping=(33, 44)),
        lora_index_to_id=[33, 44],
    )
    out = np.array(
        wrapper.add_lora_linear(mx.array(y_base_np), x, a_stacked, b_stacked, scale=1.0)
    )
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_punica_update_metadata_reroutes_after_slot_churn() -> None:
    """If the manager moves an active adapter to a different slot between steps,
    the next add_lora_linear must use the new slot — no stale token→slot map."""
    wrapper = punica_mod.PunicaWrapperMLX(
        max_num_batched_tokens=2, max_batches=2, max_loras=2
    )

    # Adapter 11 picks dim 0 (=> output 1), adapter 22 picks dim 1 (=> output 10).
    a0 = np.array([[1.0, 0.0]], dtype=np.float32)
    a1 = np.array([[0.0, 1.0]], dtype=np.float32)
    a_stacked = mx.array(np.stack([a0, a1]))
    b_stacked = mx.array(
        np.stack(
            [
                np.array([[1.0]], dtype=np.float32),
                np.array([[10.0]], dtype=np.float32),
            ]
        )
    )
    x = mx.array(np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32))
    y = mx.zeros((2, 1), dtype=mx.float32)

    # Step 1: adapter 11 is in slot 0.
    wrapper.update_metadata(
        LoRAMapping(index_mapping=(11, 11), prompt_mapping=(11,)),
        lora_index_to_id=[11, None],
    )
    out1 = np.array(wrapper.add_lora_linear(y, x, a_stacked, b_stacked, scale=1.0))
    np.testing.assert_allclose(out1.flatten(), [1.0, 1.0], rtol=1e-5)

    # Step 2: adapter 11 moved to slot 1 (because slot 0 now holds 22). The
    # weight stack the manager passes also gets reordered: slot 0 = adapter 22's
    # weights, slot 1 = adapter 11's. Token 0 still requests adapter 11 -> slot 1.
    a_stacked_swapped = mx.array(np.stack([a1, a0]))
    b_stacked_swapped = mx.array(
        np.stack(
            [
                np.array([[10.0]], dtype=np.float32),
                np.array([[1.0]], dtype=np.float32),
            ]
        )
    )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=(11, 22), prompt_mapping=(11, 22)),
        lora_index_to_id=[22, 11],
    )
    out2 = np.array(
        wrapper.add_lora_linear(y, x, a_stacked_swapped, b_stacked_swapped, scale=1.0)
    )
    np.testing.assert_allclose(out2.flatten(), [1.0, 10.0], rtol=1e-5)


# MLXLoRAModelManager — full slot-table + module-wrapping flow


def _lora_config_stub(
    *,
    max_loras: int,
    max_lora_rank: int,
    max_cpu_loras: int | None = None,
    target_modules: list[str] | None = None,
    lora_dtype: torch.dtype = torch.float32,
    enable_embedding_modules: bool = False,
) -> SimpleNamespace:
    """Stand-in for ``vllm.config.lora.LoRAConfig`` — only the fields the manager reads."""
    return SimpleNamespace(
        max_loras=max_loras,
        max_lora_rank=max_lora_rank,
        max_cpu_loras=max_cpu_loras,
        target_modules=target_modules,
        lora_dtype=lora_dtype,
        enable_embedding_modules=enable_embedding_modules,
    )


class _TwoLinearModel(nn.Module):
    """Tiny stand-in mlx model with two ``nn.Linear`` layers, both zero-weighted."""

    def __init__(self, in_dim: int = 2, out_dim: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dims=in_dim, output_dims=out_dim, bias=False)
        self.fc2 = nn.Linear(input_dims=out_dim, output_dims=out_dim, bias=False)
        self.fc1.weight = mx.zeros((out_dim, in_dim), dtype=mx.float32)
        self.fc2.weight = mx.zeros((out_dim, out_dim), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.fc1(x))


def _make_adapter(
    lora_id: int, *, fc1_a, fc1_b, scaling: float = 1.0
) -> peft_loader_mod.LoadedLoRA:
    """Build a LoadedLoRA targeting only fc1 (fc2 is a no-op base + no-lora pass)."""
    return peft_loader_mod.LoadedLoRA(
        lora_id=lora_id,
        rank=int(fc1_a.shape[0]),
        weights={
            "fc1": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="fc1",
                rank=int(fc1_a.shape[0]),
                lora_a=mx.array(fc1_a),
                lora_b=mx.array(fc1_b),
                scaling=scaling,
            )
        },
    )


def test_manager_rejects_cpu_capacity_below_resident_slots() -> None:
    model = _TwoLinearModel()
    with pytest.raises(ValueError, match="max_cpu_loras.*max_loras"):
        model_manager_mod.MLXLoRAModelManager(
            model=model,
            lora_config=_lora_config_stub(
                max_loras=2,
                max_lora_rank=1,
                max_cpu_loras=1,
            ),
            max_num_seqs=1,
            max_num_batched_tokens=2,
            dtype=mx.float32,
        )


def test_manager_wraps_linears_then_activate_applies_delta() -> None:
    """End-to-end: build manager, register + activate adapter, forward, check delta."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=2),
        max_num_seqs=2,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )

    # Both linears must have been wrapped.
    assert set(manager.modules) == {"fc1", "fc2"}
    assert isinstance(model.fc1, layers_mod.MLXLinearWithLoRA)

    # Adapter that adds [3, 0] to fc1's output for any input [1, 0].
    adapter = _make_adapter(
        lora_id=1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
    )
    manager.add_adapter(adapter)
    manager.activate_adapter(adapter.lora_id)
    assert manager.lora_index_to_id[0] == 1

    # Push the per-step mapping so the punica wrapper knows which slot to use.
    mapping = LoRAMapping(index_mapping=(1,), prompt_mapping=(1,))
    manager.set_adapter_mapping(mapping)

    # fc1 base = 0, so output is 0 + LoRA delta.  fc2 base = 0 too.
    out = np.array(model(mx.array(np.array([[1.0, 0.0]], dtype=np.float32))))
    # fc1 output: B @ A @ [1,0] = [[3],[0]] @ ([1,0]·[1,0]=1) = [3,0]
    # fc2 output: weight=0, no LoRA active for fc2 since adapter doesn't target it = [0,0]
    np.testing.assert_allclose(out, np.array([[0.0, 0.0]]), rtol=1e-5, atol=1e-6)


def test_manager_two_adapters_mixed_batch_through_full_forward() -> None:
    """End-to-end: register+activate two adapters, run a mixed batch through the
    wrapped model, verify each token gets its own adapter's delta."""
    model = _TwoLinearModel()
    # Make fc2 a pass-through-on-dim-0 so the test reads fc1's delta directly.
    model.fc2.weight = mx.array(np.eye(2, dtype=np.float32))

    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=2,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )

    # Adapter 1: fc1 += [5, 0] for input [1, 0].   Adapter 2: fc1 += [0, 7] for input [0, 1].
    a1 = _make_adapter(
        lora_id=1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[5.0], [0.0]], dtype=np.float32),
    )
    a2 = _make_adapter(
        lora_id=2,
        fc1_a=np.array([[0.0, 1.0]], dtype=np.float32),
        fc1_b=np.array([[0.0], [7.0]], dtype=np.float32),
    )
    manager.add_adapter(a1)
    manager.add_adapter(a2)
    manager.activate_adapter(1)
    manager.activate_adapter(2)
    assert sorted(manager.list_adapters()) == [1, 2]

    # Mixed batch: token 0 -> adapter 1 with [1,0]; token 1 -> adapter 2 with [0,1].
    mapping = LoRAMapping(index_mapping=(1, 2), prompt_mapping=(1, 2))
    manager.set_adapter_mapping(mapping)

    x = mx.array(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    out = np.array(model(x))
    # fc1 base = 0; fc1 delta -> [5,0] for token 0, [0,7] for token 1.
    # fc2 = identity -> output equals fc1 delta.
    np.testing.assert_allclose(out, np.array([[5.0, 0.0], [0.0, 7.0]]), rtol=1e-5)


def test_manager_slot_is_reused_after_swap() -> None:
    """Activate A in slot 0, deactivate, activate B — slot 0 must hold B's weights."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    a = _make_adapter(
        lora_id=1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[7.0], [0.0]], dtype=np.float32),
    )
    b = _make_adapter(
        lora_id=2,
        fc1_a=np.array([[0.0, 1.0]], dtype=np.float32),
        fc1_b=np.array([[0.0], [9.0]], dtype=np.float32),
    )
    manager.add_adapter(a)
    manager.activate_adapter(1)
    manager.deactivate_adapter(1)
    manager.add_adapter(b)
    manager.activate_adapter(2)

    fc1 = manager.modules["fc1"]
    # A's weights had B[0,0] = 7; B's adapter has B[1,0] = 9.  Slot 0 must be B's.
    np.testing.assert_array_equal(np.array(fc1.lora_b_stacked[0])[:, 0], [0.0, 9.0])


def test_manager_set_adapter_mapping_caches_identical_mapping(monkeypatch) -> None:
    """Repeated identical mappings must not re-invoke ``update_metadata``."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )

    calls = 0
    real_update = manager.punica_wrapper.update_metadata

    def counting_update(mapping, lora_index_to_id):
        nonlocal calls
        calls += 1
        return real_update(mapping, lora_index_to_id)

    monkeypatch.setattr(manager.punica_wrapper, "update_metadata", counting_update)

    mapping = LoRAMapping(index_mapping=(0,), prompt_mapping=(0,))
    manager.set_adapter_mapping(mapping)
    manager.set_adapter_mapping(mapping)
    manager.set_adapter_mapping(mapping)
    assert calls == 1


def test_manager_activate_invalidates_mapping_cache(monkeypatch) -> None:
    """Activating a new adapter forces the next set_adapter_mapping to re-run."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    adapter = _make_adapter(
        lora_id=5,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
    )
    manager.add_adapter(adapter)
    manager.activate_adapter(5)

    mapping = LoRAMapping(index_mapping=(5,), prompt_mapping=(5,))
    manager.set_adapter_mapping(mapping)
    assert manager._last_mapping == mapping

    manager.deactivate_adapter(5)
    assert manager._last_mapping is None  # invalidated


def test_manager_activation_evicts_lru_slot() -> None:
    """Activating a cached adapter must replace the least-recent resident slot."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=4),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    a = _make_adapter(
        1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
    )
    b = _make_adapter(
        2,
        fc1_a=np.array([[0.0, 1.0]], dtype=np.float32),
        fc1_b=np.array([[0.0], [1.0]], dtype=np.float32),
    )
    manager.add_adapter(a)
    manager.add_adapter(b)
    manager.activate_adapter(1)
    assert manager.activate_adapter(2) is True

    assert manager.lora_index_to_id == [2]
    assert manager.list_adapters() == {1, 2}


def test_manager_add_adapter_evicts_lru_registered_adapter() -> None:
    """The registered cache must evict its oldest unpinned adapter at capacity."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    a = _make_adapter(
        1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
    )
    b = _make_adapter(
        2,
        fc1_a=np.array([[0.0, 1.0]], dtype=np.float32),
        fc1_b=np.array([[0.0], [1.0]], dtype=np.float32),
    )
    manager.add_adapter(a)
    assert manager.add_adapter(b) is True

    assert manager.list_adapters() == {2}


def test_manager_pin_prevents_lru_eviction() -> None:
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    adapter = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
    )
    manager.add_adapter(adapter)
    assert manager.pin_adapter(7) is True
    with pytest.raises(ValueError, match="not registered"):
        manager.pin_adapter(8)

    manager.add_adapter(
        _make_adapter(
            8,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[2.0], [0.0]], dtype=np.float32),
        )
    )
    manager.add_adapter(
        _make_adapter(
            9,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
        )
    )

    assert manager.list_adapters() == {7, 9}


def test_manager_all_pinned_cache_rejects_eviction_without_mutation() -> None:
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=2,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    for lora_id in (1, 2):
        manager.add_adapter(
            _make_adapter(
                lora_id,
                fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
                fc1_b=np.array([[float(lora_id)], [0.0]], dtype=np.float32),
            )
        )
        manager.pin_adapter(lora_id)

    with pytest.raises(RuntimeError, match="pinned"):
        manager.add_adapter(
            _make_adapter(
                3,
                fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
                fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
            )
        )

    assert manager.list_adapters() == {1, 2}
    assert manager.lora_index_to_id == [1, 2]


def test_manager_remove_all_adapters_clears_slots_and_registry() -> None:
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=2,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    for lora_id in (1, 2):
        adapter = _make_adapter(
            lora_id,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[float(lora_id)], [0.0]], dtype=np.float32),
        )
        manager.add_adapter(adapter)
        manager.activate_adapter(lora_id)

    manager.remove_all_adapters()

    assert manager.list_adapters() == set()
    assert manager.lora_index_to_id == [None, None]
    np.testing.assert_array_equal(np.array(manager.modules["fc1"].lora_b_stacked), 0.0)


def test_manager_target_modules_filter_excludes_unmatched() -> None:
    """``target_modules=['fc1']`` must wrap fc1 only — fc2 stays a plain Linear."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(
            max_loras=1, max_lora_rank=1, target_modules=["fc1"]
        ),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    assert set(manager.modules) == {"fc1"}
    assert isinstance(model.fc1, layers_mod.MLXLinearWithLoRA)
    assert not isinstance(model.fc2, layers_mod.MLXLinearWithLoRA)


def test_manager_rejects_zero_wrapped_modules() -> None:
    model = _TwoLinearModel()
    with pytest.raises(RuntimeError, match="no LoRA target modules") as exc_info:
        model_manager_mod.MLXLoRAModelManager(
            model=model,
            lora_config=_lora_config_stub(
                max_loras=1, max_lora_rank=1, target_modules=["missing"]
            ),
            max_num_seqs=1,
            max_num_batched_tokens=2,
            dtype=mx.float32,
        )
    assert "quantized layers" not in str(exc_info.value)
    assert "target_modules" in str(exc_info.value)


@pytest.mark.parametrize(
    ("registered_ids", "active_id", "requested_id", "slot_match"),
    [
        ((1, 2), 2, 1, r"\[2\]"),
        ((), None, 99, r"\[None\]"),
    ],
)
def test_manager_set_adapter_mapping_rejects_missing_active_lora_id(
    registered_ids: tuple[int, ...],
    active_id: int | None,
    requested_id: int,
    slot_match: str,
) -> None:
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    for lora_id in registered_ids:
        manager.add_adapter(
            _make_adapter(
                lora_id,
                fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
                fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
            )
        )
    if active_id is not None:
        manager.activate_adapter(active_id)

    with pytest.raises(
        ValueError, match=rf"not active.*\[{requested_id}\].*{slot_match}"
    ):
        manager.set_adapter_mapping(
            LoRAMapping(index_mapping=(requested_id,), prompt_mapping=(requested_id,))
        )


# Runner routing: paged forward processes decode tokens before prefill tokens,


def test_paged_lora_routing_orders_decode_before_prefill() -> None:
    """Mixed decode+prefill batch with different lora_ids routes by execution order."""
    decode_state = SimpleNamespace(lora_id=11)
    decode_reqs = [("decode-req", decode_state)]
    prefill_pack = [
        SimpleNamespace(lora_id=22, token_ids=[101, 102, 103, 104]),
    ]

    runner = make_stub_runner()
    entries = runner._paged_lora_routing(decode_reqs, prefill_pack)

    assert entries == [(11, 1), (22, 4)]


def test_handle_new_request_registers_lora_before_paged_prefill() -> None:
    """Paged requests must load their LoRA before prepare_step routes by id."""

    class SpyLoRA:
        def __init__(self) -> None:
            self.added: list[SimpleNamespace] = []

        def add_adapter(self, lora_request: SimpleNamespace) -> bool:
            self.added.append(lora_request)
            return True

    spy_lora = SpyLoRA()
    paged_attention = object()
    runner = make_stub_runner(
        _paged_attention_backend=paged_attention,
        _paged_attention_runtime=paged_attention,
        _lora=spy_lora,
    )
    lora_request = SimpleNamespace(lora_int_id=17)
    new_req = NewRequestData(
        req_id="req-lora",
        pooling_params=None,
        prompt_token_ids=[1, 2, 3],
        prefill_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=SamplingParams(temperature=0, max_tokens=1),
        block_ids=([4],),
        num_computed_tokens=0,
        lora_request=lora_request,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"req-lora": 3})
    batch = model_runner_mod._ExecutionBatch()

    runner._handle_new_requests(batch, [new_req], scheduler_output)

    assert spy_lora.added == [lora_request]
    assert batch.paged_prefill_entries[0].prefill.lora_id == 17


# MetalLoRARuntime guards


def _runtime_setup_kwargs(**overrides: object) -> dict:
    kwargs: dict = {
        "model": object(),
        "lora_config": _lora_config_stub(max_loras=1, max_lora_rank=8),
        "is_stt": False,
        "speculative_decode_enabled": False,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 8,
        "max_position_embeddings": None,
    }
    kwargs.update(overrides)
    return kwargs


def test_runtime_rejects_lora_with_speculative_decode() -> None:
    rt = runtime_mod.MetalLoRARuntime()
    with pytest.raises(NotImplementedError, match="speculative decode"):
        rt.setup(**_runtime_setup_kwargs(speculative_decode_enabled=True))
    assert rt.enabled is False


def test_runtime_stt_disables_lora_without_raising() -> None:
    rt = runtime_mod.MetalLoRARuntime()
    rt.setup(**_runtime_setup_kwargs(is_stt=True))
    assert rt.enabled is False


def test_runtime_uses_configured_lora_dtype() -> None:
    model = _TwoLinearModel()
    rt = runtime_mod.MetalLoRARuntime()

    rt.setup(
        **_runtime_setup_kwargs(
            model=model,
            lora_config=_lora_config_stub(
                max_loras=1,
                max_lora_rank=1,
                lora_dtype=torch.bfloat16,
                target_modules=["fc1"],
            ),
        )
    )

    assert model.fc1.lora_a_stacked.dtype == mx.bfloat16


def test_prepare_step_raises_for_unknown_lora_id() -> None:
    rt = runtime_mod.MetalLoRARuntime()
    # Manager presence is all prepare_step checks before routing; the raise
    # fires in the routing loop before the manager is ever touched.
    rt._manager = SimpleNamespace(set_active_adapters=lambda *a, **k: None)
    with pytest.raises(ValueError, match="LoRA id 7 was routed .* not known"):
        rt.prepare_step([(7, 1)])


def test_prepare_step_marks_prefill_mapping() -> None:
    captured = {}

    def capture_mapping(lora_requests, mapping) -> None:
        captured["mapping"] = mapping

    rt = runtime_mod.MetalLoRARuntime()
    rt._manager = SimpleNamespace(set_active_adapters=capture_mapping)
    rt._requests_by_id[7] = object()

    rt.prepare_step([(7, 3)])

    mapping = captured["mapping"]
    assert mapping.index_mapping == (7, 7, 7)
    assert mapping.prompt_mapping == (7,)
    assert mapping.is_prefill is True


def test_prepare_step_keeps_mixed_decode_prefill_on_decode_route() -> None:
    captured = {}

    def capture_mapping(lora_requests, mapping) -> None:
        captured["mapping"] = mapping

    rt = runtime_mod.MetalLoRARuntime()
    rt._manager = SimpleNamespace(set_active_adapters=capture_mapping)
    rt._requests_by_id[7] = object()
    rt._requests_by_id[8] = object()

    rt.prepare_step([(7, 1), (8, 3)])

    mapping = captured["mapping"]
    assert mapping.index_mapping == (7, 8, 8, 8)
    assert mapping.prompt_mapping == (7, 8)
    assert mapping.is_prefill is False


def test_worker_manager_supports_cpu_cache_larger_than_resident_slots() -> None:
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=8, max_cpu_loras=4),
        max_num_seqs=1,
        max_num_batched_tokens=8,
        dtype=mx.float32,
    )

    assert manager._mm.capacity == 4
    assert manager._mm.lora_slots == 2


def test_add_adapter_rejects_zero_module_match_before_cache_mutation() -> None:
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=2),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    # Adapter targets a module the model does not expose under LoRA.
    bogus = peft_loader_mod.LoadedLoRA(
        lora_id=1,
        rank=1,
        weights={
            "does.not.exist": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="does.not.exist",
                rank=1,
                lora_a=mx.array(np.zeros((1, 2), dtype=np.float32)),
                lora_b=mx.array(np.zeros((2, 1), dtype=np.float32)),
                scaling=1.0,
            )
        },
    )
    with pytest.raises(ValueError, match="matched 0 wrapped modules"):
        manager.add_adapter(bogus)
    assert manager.list_adapters() == set()
    assert all(sid is None for sid in manager.lora_index_to_id)


def _adapter_with_extra_module(extra: str) -> peft_loader_mod.LoadedLoRA:
    adapter = _make_adapter(
        lora_id=1,
        fc1_a=np.zeros((1, 2), dtype=np.float32),
        fc1_b=np.zeros((2, 1), dtype=np.float32),
    )
    adapter.weights[extra] = dataclasses.replace(
        adapter.weights["fc1"], module_name=extra
    )
    return adapter


@pytest.mark.parametrize("extra", ["lm_head", "model.embed_tokens"])
def test_add_adapter_rejects_embedding_lora_metal_cannot_apply(extra: str) -> None:
    """Serving the adapter without its lm_head / embed_tokens deltas would
    return wrong outputs with no error, so the load must fail instead."""
    manager = model_manager_mod.MLXLoRAModelManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(
            max_loras=1, max_lora_rank=1, enable_embedding_modules=True
        ),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    with pytest.raises(ValueError, match=rf"\['{extra}'\].*cannot apply"):
        manager.add_adapter(_adapter_with_extra_module(extra))
    assert manager.list_adapters() == set()


def test_add_adapter_rejects_moe_expert_lora_metal_cannot_apply() -> None:
    """A model without SwitchGLU experts cannot apply expert LoRA, so the
    adapter would serve without those deltas; the load must fail instead."""
    adapter = _adapter_with_extra_module("model.layers.0.mlp.experts.0.gate_proj")
    for name in (
        "model.layers.0.mlp.experts.1.gate_proj",
        "model.layers.1.mlp.experts.0.gate_proj",
    ):
        adapter.weights[name] = dataclasses.replace(
            adapter.weights["fc1"], module_name=name
        )
    manager = model_manager_mod.MLXLoRAModelManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    with pytest.raises(
        ValueError,
        match=r"\['model\.layers\.\*\.mlp\.experts\.\*\.gate_proj'\].*cannot apply",
    ):
        manager.add_adapter(adapter)
    assert manager.list_adapters() == set()


# MoE expert LoRA on mlx_lm SwitchGLU

_EXPERTS, _TOP_K, _MOE_DIM = 4, 2, 64


class _SwitchGLUModel(nn.Module):
    """An mlx_lm ``SwitchGLU`` at ``mlp.switch_mlp``, run on given experts."""

    def __init__(self, *, quantized: bool = False) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.switch_mlp = SwitchGLU(_MOE_DIM, _MOE_DIM, _EXPERTS)
        self.o_proj = nn.Linear(_MOE_DIM, _MOE_DIM, bias=False)
        if quantized:
            for name in layers_mod.SWITCH_GLU_PROJECTIONS:
                proj = getattr(self.mlp.switch_mlp, name)
                setattr(self.mlp.switch_mlp, name, proj.to_quantized(64, 4))

    def __call__(self, x: mx.array, experts: mx.array) -> mx.array:
        return self.mlp.switch_mlp(x[None], experts[None])[0]


def _expert_adapter(
    lora_id: int, rng: np.random.Generator, names: dict[str, str]
) -> tuple[peft_loader_mod.LoadedLoRA, dict[str, np.ndarray]]:
    """PEFT per-expert adapter plus its merged deltas, ``(E, out, in)`` each."""
    weights, deltas = {}, {}
    for proj in layers_mod.SWITCH_GLU_PROJECTIONS:
        a = rng.normal(size=(_EXPERTS, 2, _MOE_DIM)).astype(np.float32) * 0.3
        b = rng.normal(size=(_EXPERTS, _MOE_DIM, 2)).astype(np.float32) * 0.3
        deltas[proj] = 0.5 * b.astype(np.float64) @ a.astype(np.float64)
        for e in range(_EXPERTS):
            name = f"mlp.experts.{e}.{names[proj]}"
            weights[name] = peft_loader_mod.LoRALayerWeightsMLX(
                module_name=name,
                rank=2,
                lora_a=mx.array(a[e]),
                lora_b=mx.array(b[e]),
                scaling=0.5,
            )
    return peft_loader_mod.LoadedLoRA(lora_id, 2, weights), deltas


def _expert_weights(glu: SwitchGLU) -> dict[str, np.ndarray]:
    """Each projection's (dequantized) expert weights, ``(E, out, in)``."""
    weights = {}
    for name in layers_mod.SWITCH_GLU_PROJECTIONS:
        proj = getattr(glu, name)
        w = proj.weight
        if hasattr(proj, "scales"):
            w = mx.dequantize(w, proj.scales, proj.biases, 64, 4)
        weights[name] = np.array(w, dtype=np.float64)
    return weights


def _switch_glu_reference(
    base: dict[str, np.ndarray],
    x: np.ndarray,
    experts: np.ndarray,
    deltas: list[dict[str, np.ndarray] | None],
) -> np.ndarray:
    out = np.zeros((*experts.shape, _MOE_DIM))
    for t, token_experts in enumerate(experts):
        w = {p: base[p] + (deltas[t] or {}).get(p, 0.0) for p in base}
        for j, e in enumerate(token_experts):
            gate, up = w["gate_proj"][e] @ x[t], w["up_proj"][e] @ x[t]
            out[t, j] = w["down_proj"][e] @ (gate / (1 + np.exp(-gate)) * up)
    return out


@pytest.mark.parametrize("names", ["gate_up_down", "mixtral_w123"])
@pytest.mark.parametrize("quantized", [False, True], ids=["plain", "quantized"])
@pytest.mark.parametrize("num_tokens", [3, 40], ids=["unsorted", "sorted"])
@pytest.mark.parametrize("max_loras", [1, 2])
def test_switch_glu_lora_applies_each_tokens_expert_deltas(
    max_loras: int, num_tokens: int, quantized: bool, names: str
) -> None:
    """Adapters in every slot and base tokens in one batch match per-expert
    merged weights, on both SwitchGLU layouts (fewer and at least 64 routed
    rows)."""
    proj_names = {
        "gate_up_down": {p: p for p in layers_mod.SWITCH_GLU_PROJECTIONS},
        "mixtral_w123": {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"},
    }[names]
    rng = np.random.default_rng(0)
    model = _SwitchGLUModel(quantized=quantized)
    base = _expert_weights(model.mlp.switch_mlp)
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=max_loras, max_lora_rank=4),
        max_num_seqs=4,
        max_num_batched_tokens=num_tokens,
        dtype=mx.float32,
    )
    adapters = {i: _expert_adapter(i, rng, proj_names) for i in range(1, max_loras + 1)}
    for adapter, _ in adapters.values():
        manager.add_adapter(adapter)
        manager.activate_adapter(adapter.lora_id)
    token_ids = tuple((*adapters, 0)[t % (max_loras + 1)] for t in range(num_tokens))
    manager.set_adapter_mapping(LoRAMapping(token_ids, token_ids))

    x = rng.normal(size=(num_tokens, _MOE_DIM)).astype(np.float32)
    experts = np.stack(
        [rng.permutation(_EXPERTS)[:_TOP_K] for _ in range(num_tokens)]
    ).astype(np.uint32)
    out = np.array(model(mx.array(x), mx.array(experts)))

    expected = _switch_glu_reference(
        base,
        x.astype(np.float64),
        experts,
        [adapters[i][1] if i else None for i in token_ids],
    )
    # MLX's sorted gather_mm is itself ~1.5e-3 from float64 here.
    np.testing.assert_allclose(out, expected, rtol=0, atol=5e-3)


def test_switch_glu_runs_base_experts_for_adapters_without_expert_weights(
    monkeypatch,
) -> None:
    """An attention-only adapter on an MoE model leaves the experts on
    mlx_lm's own SwitchGLU path."""
    model = _SwitchGLUModel()
    x = mx.random.normal((3, _MOE_DIM))
    experts = mx.array([[0, 1], [2, 3], [1, 2]], dtype=mx.uint32)
    expected = np.array(model(x, experts))
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=3,
        dtype=mx.float32,
    )
    adapter = _make_adapter(
        lora_id=1, fc1_a=np.ones((1, _MOE_DIM)), fc1_b=np.ones((_MOE_DIM, 1))
    )
    adapter.weights = {"o_proj": dataclasses.replace(adapter.weights["fc1"])}
    manager.add_adapter(adapter)
    manager.activate_adapter(1)
    manager.set_adapter_mapping(LoRAMapping((1, 1, 1), (1, 1, 1)))
    monkeypatch.setattr(
        layers_mod.MLXSwitchLinearWithLoRA,
        "lora_delta",
        lambda *args: pytest.fail("expert LoRA ran without expert weights"),
    )

    np.testing.assert_array_equal(np.array(model(x, experts)), expected)


@pytest.mark.parametrize(
    "target_modules",
    [
        None,  # an untied head is a wrapped linear, so its LoRA applies
        ["fc1"],  # head excluded at deployment; upstream drops it too
    ],
)
def test_add_adapter_accepts_lm_head_lora_it_places_or_is_told_to_skip(
    target_modules: list[str] | None,
) -> None:
    model = _TwoLinearModel()
    model.lm_head = nn.Linear(2, 2, bias=False)
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(
            max_loras=1,
            max_lora_rank=1,
            target_modules=target_modules,
            enable_embedding_modules=True,
        ),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    assert manager.add_adapter(_adapter_with_extra_module("lm_head"))


_VOCAB, _HIDDEN, _RANK = 6, 32, 2


class _EmbeddingModel(nn.Module):
    """mlx_lm-shaped decoder: ``model.embed_tokens`` -> ``model.fc`` -> tied head
    through ``embed_tokens.as_linear``."""

    def __init__(self, *, quantized: bool = False, vocab: int = _VOCAB) -> None:
        super().__init__()
        rng = np.random.default_rng(1)
        embed_tokens = nn.Embedding(vocab, _HIDDEN)
        embed_tokens.weight = mx.array(
            rng.standard_normal((vocab, _HIDDEN)).astype(np.float32)
        )
        self.model = nn.Module()
        self.model.embed_tokens = (
            nn.QuantizedEmbedding.from_embedding(embed_tokens, group_size=32, bits=8)
            if quantized
            else embed_tokens
        )
        self.model.fc = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.model.fc.weight = mx.zeros((_HIDDEN, _HIDDEN))

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.model.embed_tokens(ids)
        h = h + self.model.fc(h)
        return self.model.embed_tokens.as_linear(h)

    def embedding_table(self) -> np.ndarray:
        """Dequantized ``(vocab, hidden)`` table, read before LoRA wraps it."""
        e = self.model.embed_tokens
        if isinstance(e, nn.QuantizedEmbedding):
            return np.array(
                mx.dequantize(
                    e.weight, e.scales, e.biases, group_size=e.group_size, bits=e.bits
                )
            )
        return np.array(e.weight)


def _embedding_adapter(
    lora_id: int, *, vocab: int = _VOCAB
) -> tuple[peft_loader_mod.LoadedLoRA, np.ndarray]:
    """In-memory embedding LoRA and its scaled ``(vocab, hidden)`` delta table."""
    rng = np.random.default_rng(lora_id)
    a = rng.standard_normal((_RANK, vocab)).astype(np.float32)
    b = rng.standard_normal((_HIDDEN, _RANK)).astype(np.float32)
    scaling = 2.0
    weights = peft_loader_mod.LoRALayerWeightsMLX(
        module_name="model.embed_tokens",
        rank=_RANK,
        lora_a=mx.array(a),
        lora_b=mx.array(b),
        scaling=scaling,
    )
    adapter = peft_loader_mod.LoadedLoRA(
        lora_id=lora_id, rank=_RANK, weights={"model.embed_tokens": weights}
    )
    return adapter, scaling * a.T @ b.T


def _embedding_manager(model: nn.Module) -> model_manager_mod.MLXLoRAModelManager:
    return model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(
            max_loras=2, max_lora_rank=_RANK, enable_embedding_modules=True
        ),
        max_num_seqs=4,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("explicit_targets", [False, True])
def test_embedding_modules_require_opt_in(enabled, explicit_targets):
    from vllm.config import LoRAConfig

    model = _EmbeddingModel()
    model.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
    base_embedding = model.model.embed_tokens
    base_head = model.lm_head
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=LoRAConfig(
            max_loras=1,
            max_lora_rank=8,
            enable_embedding_modules=enabled,
            target_modules=["fc", "embed_tokens", "lm_head"]
            if explicit_targets
            else None,
        ),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    if enabled or explicit_targets:
        assert model.model.embed_tokens is not base_embedding
        assert model.lm_head is not base_head
        assert {"model.embed_tokens", "lm_head"} <= manager.modules.keys()
    else:
        assert model.model.embed_tokens is base_embedding
        assert model.lm_head is base_head
        assert set(manager.modules) == {"model.fc"}


@pytest.mark.parametrize("quantized", [False, True], ids=["plain", "quantized"])
def test_embedding_lora_applies_each_tokens_adapter(quantized: bool) -> None:
    """The manager finds ``embed_tokens`` (MLX checkpoints quantize it), and each
    token gets its own adapter's delta; the tied head stays the base projection."""
    model = _EmbeddingModel(quantized=quantized)
    table = model.embedding_table()
    manager = _embedding_manager(model)
    deltas = {}
    for lora_id in (1, 2):
        adapter, deltas[lora_id] = _embedding_adapter(lora_id)
        manager.add_adapter(adapter)
        manager.activate_adapter(lora_id)
    token_ids = [5, 0, 3, 5]
    index_mapping = (1, 1, 2, 0)
    manager.set_adapter_mapping(
        LoRAMapping(index_mapping=index_mapping, prompt_mapping=index_mapping)
    )

    logits = np.array(model(mx.array([token_ids])))[0]

    h = table[token_ids] + np.stack(
        [
            deltas[lora_id][tid] if lora_id else np.zeros(_HIDDEN)
            for tid, lora_id in zip(token_ids, index_mapping, strict=True)
        ]
    )
    np.testing.assert_allclose(logits, h @ table.T, rtol=1e-4, atol=1e-3)


def test_embedding_wrapper_exposes_the_base_weight_read_only() -> None:
    """Some mlx_lm heads (e.g. llama4_text) read ``embed_tokens.weight``."""
    model = _EmbeddingModel()
    base = model.model.embed_tokens
    _embedding_manager(model)
    wrapper = model.model.embed_tokens

    assert wrapper.weight is base.weight
    assert type(wrapper).weight.fset is None


def test_add_adapter_rejects_embedding_lora_for_a_different_vocab() -> None:
    """Upstream refuses embedding LoRA sized for a resized vocabulary."""
    manager = _embedding_manager(_EmbeddingModel())
    adapter, _ = _embedding_adapter(1, vocab=_VOCAB + 2)

    with pytest.raises(ValueError, match="Embedding LoRA weight shape mismatch"):
        manager.add_adapter(adapter)
    assert manager.list_adapters() == set()


def test_manager_allocates_slots_before_the_first_activation() -> None:
    """KV cache sizing reads the memory in use after LoRA setup, so the first
    activation, even of a linear-only adapter, must not allocate the slots."""
    vocab = 1 << 18
    model = _EmbeddingModel(vocab=vocab)
    mx.eval(model.parameters())
    manager = _embedding_manager(model)
    mx.synchronize()
    after_setup = mx.get_active_memory()
    fc = peft_loader_mod.LoRALayerWeightsMLX(
        module_name="model.fc",
        rank=_RANK,
        lora_a=mx.ones((_RANK, _HIDDEN)),
        lora_b=mx.ones((_HIDDEN, _RANK)),
        scaling=1.0,
    )
    adapter = peft_loader_mod.LoadedLoRA(
        lora_id=1, rank=_RANK, weights={"model.fc": fc}
    )
    manager.add_adapter(adapter)
    manager.activate_adapter(1)
    mx.synchronize()

    embedding_slot_bytes = (manager.lora_slots + 1) * _RANK * vocab * 4
    assert mx.get_active_memory() - after_setup < embedding_slot_bytes // 4


def test_add_adapter_rejects_ambiguous_suffix_match_before_cache_mutation() -> None:
    """If two adapter keys both suffix-match a wrapped module, fail loudly."""
    model = _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )

    def _w(name: str) -> peft_loader_mod.LoRALayerWeightsMLX:
        return peft_loader_mod.LoRALayerWeightsMLX(
            module_name=name,
            rank=1,
            lora_a=mx.array(np.zeros((1, 2), dtype=np.float32)),
            lora_b=mx.array(np.zeros((2, 1), dtype=np.float32)),
            scaling=1.0,
        )

    # Both keys end with ".fc1" so they both suffix-match the wrapped "fc1".
    ambiguous = peft_loader_mod.LoadedLoRA(
        lora_id=42,
        rank=1,
        weights={
            "language_model.fc1": _w("language_model.fc1"),
            "vision_model.fc1": _w("vision_model.fc1"),
            "fc2": _w("fc2"),
        },
    )
    with pytest.raises(ValueError, match="ambiguous suffix matches"):
        manager.add_adapter(ambiguous)
    assert manager.list_adapters() == set()
    assert all(sid is None for sid in manager.lora_index_to_id)


class _StubLoRARequest(SimpleNamespace):
    __hash__ = object.__hash__


def _stub_lora_request(lora_id: int, *, load_inplace: bool = False) -> _StubLoRARequest:
    return _StubLoRARequest(
        lora_int_id=lora_id,
        lora_path=f"/fake/adapter-{lora_id}",
        load_inplace=load_inplace,
    )


def _make_worker_manager() -> worker_manager_mod.MetalWorkerLoRAManager:
    return worker_manager_mod.MetalWorkerLoRAManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1),
        max_num_seqs=2,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )


def _patch_loader(monkeypatch, adapters: dict[int, peft_loader_mod.LoadedLoRA]) -> None:
    monkeypatch.setattr("vllm.lora.utils.get_adapter_absolute_path", lambda p: p)

    def _fake_load(
        path,
        *,
        lora_id,
        max_position_embeddings,
        lora_config,
        weights_mapper,
    ):
        return adapters[lora_id]

    monkeypatch.setattr(worker_manager_mod, "load_peft_adapter", _fake_load)


def _active_fc1_lora_b(
    manager: worker_manager_mod.MetalWorkerLoRAManager, lora_id: int
) -> np.ndarray:
    slot = manager._mm.lora_index_to_id.index(lora_id)
    return np.array(manager._mm.modules["fc1"].lora_b_stacked[slot])[:, 0]


@pytest.mark.parametrize("load_inplace", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_disabled_embedding_lora_weights_are_ignored_with_a_warning(
    monkeypatch, caplog, enabled: bool, load_inplace: bool
) -> None:
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=_EmbeddingModel(),
        lora_config=_lora_config_stub(
            max_loras=1, max_lora_rank=_RANK, enable_embedding_modules=enabled
        ),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    adapter, _ = _embedding_adapter(1)
    adapter.weights["model.fc"] = peft_loader_mod.LoRALayerWeightsMLX(
        module_name="model.fc",
        rank=_RANK,
        lora_a=mx.ones((_RANK, _HIDDEN)),
        lora_b=mx.ones((_HIDDEN, _RANK)),
        scaling=1.0,
    )
    _patch_loader(monkeypatch, {1: adapter})
    if load_inplace:
        manager.add_adapter(_stub_lora_request(1))
    warned = (
        "Ignoring weights for disabled embedding modules in LoRA adapter ID 1: "
        "embed_tokens. Enable them with --enable-lora-embedding-modules."
    )
    caplog.clear()

    with caplog.at_level("WARNING", logger=model_manager_mod.__name__):
        assert manager.add_adapter(_stub_lora_request(1, load_inplace=load_inplace))

    assert (warned in caplog.messages) is not enabled


def test_worker_manager_empty_batch_deactivates_stale_adapters(monkeypatch) -> None:
    """An empty lora_requests set must clear previously active slots so a
    subsequent load is not blocked by stale state."""
    manager = _make_worker_manager()
    a = _make_adapter(
        1,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[1.0], [0.0]], dtype=np.float32),
    )
    _patch_loader(monkeypatch, {1: a})

    assert manager.add_adapter(_stub_lora_request(1)) is True
    assert 1 in {sid for sid in manager._mm.lora_index_to_id if sid is not None}

    # Empty batch — must deactivate adapter 1 instead of silently skipping.
    manager.set_active_adapters(set(), None)
    assert all(sid is None for sid in manager._mm.lora_index_to_id)


def test_worker_manager_keeps_pinned_adapter_resident(monkeypatch) -> None:
    manager = _make_worker_manager()
    _patch_loader(
        monkeypatch,
        {
            lora_id: _make_adapter(
                lora_id,
                fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
                fc1_b=np.array([[float(lora_id)], [0.0]], dtype=np.float32),
            )
            for lora_id in (1, 2)
        },
    )

    assert manager.add_adapter(_stub_lora_request(1)) is True
    assert manager.pin_adapter(1) is True

    manager.set_active_adapters(set(), None)
    manager.set_active_adapters({_stub_lora_request(2)}, None)

    assert manager._mm.lora_index_to_id == [1, 2]


def test_worker_manager_evicts_between_sequential_adapters(monkeypatch) -> None:
    """The default one-entry cache must serve more than one adapter over time."""
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=1),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    adapters = {
        lora_id: _make_adapter(
            lora_id,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[float(lora_id)], [0.0]], dtype=np.float32),
        )
        for lora_id in (1, 2)
    }
    _patch_loader(monkeypatch, adapters)

    assert manager.add_adapter(_stub_lora_request(1)) is True
    manager.set_active_adapters(set(), None)
    assert manager.add_adapter(_stub_lora_request(2)) is True

    assert manager.list_adapters() == {2}
    assert manager._mm.lora_index_to_id == [2]
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 2), [2.0, 0.0])


def test_worker_manager_reloads_requested_adapter_after_cache_eviction(
    monkeypatch,
) -> None:
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=_TwoLinearModel(),
        lora_config=_lora_config_stub(max_loras=2, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=2,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )
    adapters = {
        lora_id: _make_adapter(
            lora_id,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[float(lora_id)], [0.0]], dtype=np.float32),
        )
        for lora_id in (1, 2, 3)
    }
    _patch_loader(monkeypatch, adapters)

    request_1 = _stub_lora_request(1)
    request_2 = _stub_lora_request(2)
    request_3 = _stub_lora_request(3)
    manager.add_adapter(request_1)
    manager.add_adapter(request_2)
    manager.set_active_adapters({request_1, request_2}, None)

    manager.add_adapter(request_3)
    manager.set_active_adapters({request_1, request_3}, None)

    assert set(manager._mm.lora_index_to_id) == {1, 3}
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 1), [1.0, 0.0])
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 3), [3.0, 0.0])


@pytest.mark.parametrize("active", [False, True])
def test_worker_manager_add_adapter_load_inplace_replaces_weights(
    monkeypatch, active: bool
) -> None:
    """Re-adding the same lora_int_id with load_inplace=True must swap weights."""
    manager = _make_worker_manager()
    v1 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
    )
    v2 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[5.0], [0.0]], dtype=np.float32),
    )
    state: dict[int, peft_loader_mod.LoadedLoRA] = {7: v1}
    _patch_loader(monkeypatch, state)

    assert manager.add_adapter(_stub_lora_request(7)) is True
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [3.0, 0.0])

    # Without load_inplace, the duplicate add is an idempotent success.
    assert manager.add_adapter(_stub_lora_request(7)) is True

    # With load_inplace=True, the new weights must replace the old in the slot.
    state[7] = v2
    if not active:
        manager.set_active_adapters(set(), None)
    assert manager.add_adapter(_stub_lora_request(7, load_inplace=True)) is True
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [5.0, 0.0])


def test_runtime_prepare_step_does_not_reload_load_inplace_adapter(
    monkeypatch,
) -> None:
    """load_inplace reloads once at add time; later steps must not re-read disk."""
    rt = runtime_mod.MetalLoRARuntime()
    rt._manager = _make_worker_manager()
    fc1_a = np.array([[1.0, 0.0]], dtype=np.float32)
    state = {
        7: _make_adapter(
            7, fc1_a=fc1_a, fc1_b=np.array([[3.0], [0.0]], dtype=np.float32)
        )
    }
    _patch_loader(monkeypatch, state)
    req = LoRARequest(
        lora_name="a", lora_int_id=7, lora_path="/fake/adapter-7", load_inplace=True
    )
    assert rt.add_adapter(req) is True

    # New weights on disk that nobody asked to load.
    state[7] = _make_adapter(
        7, fc1_a=fc1_a, fc1_b=np.array([[5.0], [0.0]], dtype=np.float32)
    )
    rt.prepare_step([(7, 1)])

    np.testing.assert_array_equal(_active_fc1_lora_b(rt._manager, 7), [3.0, 0.0])
    assert req.load_inplace is True


@pytest.mark.parametrize("request_id", [7, 8], ids=["reload", "new-adapter"])
def test_worker_manager_failed_activation_preserves_inactive_adapter(
    monkeypatch, request_id: int
) -> None:
    """Rejected activation must not replace a cached adapter's working weights."""
    model = _TwoLinearModel()
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=1,
        max_num_batched_tokens=2,
        dtype=mx.float32,
    )
    state = {
        lora_id: _make_adapter(
            lora_id,
            fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
            fc1_b=np.array([[value], [0.0]], dtype=np.float32),
        )
        for lora_id, value in ((7, 3.0), (1, 1.0))
    }
    _patch_loader(monkeypatch, state)
    manager.add_adapter(_stub_lora_request(7))
    manager.add_adapter(_stub_lora_request(1))
    manager.pin_adapter(1)
    state[request_id] = _make_adapter(
        request_id,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[5.0], [0.0]], dtype=np.float32),
    )

    with pytest.raises(RuntimeError, match="All resident LoRA slots are pinned"):
        manager.add_adapter(
            _stub_lora_request(request_id, load_inplace=request_id == 7)
        )
    assert manager.list_adapters() == {1, 7}

    manager.remove_adapter(1)
    manager.set_active_adapters(
        {_stub_lora_request(7)}, LoRAMapping(index_mapping=(7,), prompt_mapping=(7,))
    )
    np.testing.assert_array_equal(np.array(model.fc1(mx.array([[1.0, 0.0]]))), [[3, 0]])


def test_worker_manager_load_inplace_failure_restores_previous_adapter(
    monkeypatch,
) -> None:
    """A failed replacement must not drop the previous working adapter."""
    manager = _make_worker_manager()
    v1 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
    )
    bad = peft_loader_mod.LoadedLoRA(
        lora_id=7,
        rank=1,
        weights={
            "does.not.exist": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="does.not.exist",
                rank=1,
                lora_a=mx.array(np.zeros((1, 2), dtype=np.float32)),
                lora_b=mx.array(np.zeros((2, 1), dtype=np.float32)),
                scaling=1.0,
            )
        },
    )
    state: dict[int, peft_loader_mod.LoadedLoRA] = {7: v1}
    _patch_loader(monkeypatch, state)

    assert manager.add_adapter(_stub_lora_request(7)) is True
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [3.0, 0.0])

    state[7] = bad
    with pytest.raises(ValueError, match="matched 0 wrapped modules"):
        manager.add_adapter(_stub_lora_request(7, load_inplace=True))

    assert manager.list_adapters() == {7}
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [3.0, 0.0])


def test_worker_manager_load_inplace_shape_failure_restores_previous_adapter(
    monkeypatch,
) -> None:
    """Validation must finish before any replacement weights are installed."""
    manager = _make_worker_manager()
    v1 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
    )
    bad = peft_loader_mod.LoadedLoRA(
        lora_id=7,
        rank=1,
        weights={
            "fc1": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="fc1",
                rank=1,
                lora_a=mx.array(np.array([[1.0, 0.0]], dtype=np.float32)),
                lora_b=mx.array(np.array([[5.0], [0.0]], dtype=np.float32)),
                scaling=1.0,
            ),
            "fc2": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="fc2",
                rank=1,
                lora_a=mx.array(np.array([[1.0, 0.0, 0.0]], dtype=np.float32)),
                lora_b=mx.array(np.array([[1.0], [0.0]], dtype=np.float32)),
                scaling=1.0,
            ),
        },
    )
    state: dict[int, peft_loader_mod.LoadedLoRA] = {7: v1}
    _patch_loader(monkeypatch, state)

    assert manager.add_adapter(_stub_lora_request(7)) is True
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [3.0, 0.0])

    state[7] = bad
    with pytest.raises(ValueError, match="LoRA weight shape mismatch"):
        manager.add_adapter(_stub_lora_request(7, load_inplace=True))

    assert manager.list_adapters() == {7}
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [3.0, 0.0])


def test_worker_manager_load_inplace_replaces_pinned_adapter(monkeypatch) -> None:
    """Pinning prevents cache eviction upstream, not explicit replacement."""
    manager = _make_worker_manager()
    v1 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[3.0], [0.0]], dtype=np.float32),
    )
    v2 = _make_adapter(
        7,
        fc1_a=np.array([[1.0, 0.0]], dtype=np.float32),
        fc1_b=np.array([[5.0], [0.0]], dtype=np.float32),
    )
    state: dict[int, peft_loader_mod.LoadedLoRA] = {7: v1}
    _patch_loader(monkeypatch, state)

    assert manager.add_adapter(_stub_lora_request(7)) is True
    assert manager.pin_adapter(7) is True

    state[7] = v2
    assert manager.add_adapter(_stub_lora_request(7, load_inplace=True)) is True
    np.testing.assert_array_equal(_active_fc1_lora_b(manager, 7), [5.0, 0.0])


# Tower/connector LoRA (--enable-tower-connector-lora)


def test_peft_loader_maps_hf_vlm_names_to_wrapped_modules(tmp_path: Path) -> None:
    """A standard HF Qwen3-VL/Qwen3.5 adapter names both towers by their HF
    prefixes; the adapter's mapper must land them on the wrapped MLX names."""
    from safetensors.torch import save_file

    from vllm_metal.multimodal.qwen3_vl.adapter import Qwen3VLMultimodalAdapter

    config = {
        "peft_type": "LORA",
        "r": 1,
        "lora_alpha": 1,
        "target_modules": [],
        "alpha_pattern": {"model.language_model.layers.0.mlp.up_proj": 3},
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    tensors = {}
    for module in (
        "model.visual.blocks.0.attn.qkv",
        "model.language_model.layers.0.mlp.up_proj",
    ):
        tensors[f"base_model.model.{module}.lora_A.weight"] = torch.zeros(1, 2)
        tensors[f"base_model.model.{module}.lora_B.weight"] = torch.zeros(2, 1)
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))

    loaded = peft_loader_mod.load_peft_adapter(
        tmp_path,
        lora_id=1,
        weights_mapper=Qwen3VLMultimodalAdapter.lora_weights_mapper,
    )

    assert set(loaded.weights) == {
        "visual.blocks.0.attn.qkv",
        "model.layers.0.mlp.up_proj",
    }
    assert loaded.weights["visual.blocks.0.attn.qkv"].scaling == pytest.approx(1)
    assert loaded.weights["model.layers.0.mlp.up_proj"].scaling == pytest.approx(3)


_TINY_QWEN3_5_TEXT_CONFIG = {
    "model_type": "qwen3_5",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "vocab_size": 64,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 1,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "tie_word_embeddings": True,
}


@pytest.mark.parametrize("wrap_text_submodel", [False, True])
def test_hf_vlm_adapter_loads_on_text_backbone(
    tmp_path: Path, wrap_text_submodel: bool
) -> None:
    """A standard HF Qwen3.5/Gemma 4 adapter names text modules
    ``model.language_model.*``. On the mlx_lm text backbone there is no
    multimodal adapter to supply a mapper, so the manager must land those
    names on the wrapper (``language_model.model.*``) or on the text sub-model
    (``model.*``) by itself."""
    from mlx_lm.models import qwen3_5
    from safetensors.torch import save_file

    config = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 2,
        "target_modules": ["q_proj"],
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    key = "base_model.model.model.language_model.layers.3.self_attn.q_proj"
    save_file(
        {
            f"{key}.lora_A.weight": torch.ones(2, 16),
            f"{key}.lora_B.weight": torch.ones(32, 2),  # q_proj emits q and gate
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    model = qwen3_5.Model(
        qwen3_5.ModelArgs(model_type="qwen3_5", text_config=_TINY_QWEN3_5_TEXT_CONFIG)
    )
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=model.language_model if wrap_text_submodel else model,
        lora_config=_lora_config_stub(
            max_loras=1, max_lora_rank=2, target_modules=["q_proj"]
        ),
        max_num_seqs=1,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )

    request = SimpleNamespace(
        lora_int_id=1, lora_path=str(tmp_path), load_inplace=False
    )
    assert manager.add_adapter(request) is True
    assert manager.list_adapters() == {1}


def _make_encoder_manager() -> tuple[
    model_manager_mod.MLXLoRAModelManager, _TwoLinearModel, _TwoLinearModel
]:
    language_model, encoder = _TwoLinearModel(), _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=language_model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1),
        max_num_seqs=1,
        max_num_batched_tokens=4,
        dtype=mx.float32,
        encoder=model_manager_mod.EncoderLoRATarget(module=encoder, prefix="visual."),
    )
    adapter = peft_loader_mod.LoadedLoRA(
        lora_id=1,
        rank=1,
        weights={
            "visual.fc1": peft_loader_mod.LoRALayerWeightsMLX(
                module_name="visual.fc1",
                rank=1,
                lora_a=mx.array([[1.0, 0.0]]),
                lora_b=mx.array([[3.0], [0.0]]),
                scaling=1.0,
            )
        },
    )
    manager.add_adapter(adapter)
    manager.activate_adapter(1)
    return manager, language_model, encoder


def test_manager_encoder_adapter_applies_to_every_encoder_row() -> None:
    """Encoder rows carry no per-token routing: the selected adapter applies to
    all of them, and only while it is selected."""
    manager, language_model, encoder = _make_encoder_manager()
    assert set(manager.modules) == {"fc1", "fc2", "visual.fc1", "visual.fc2"}
    x = mx.array([[1.0, 0.0]] * 3)

    np.testing.assert_allclose(np.array(encoder.fc1(x)), np.zeros((3, 2)))
    manager.set_encoder_adapter(1)
    np.testing.assert_allclose(np.array(encoder.fc1(x)), [[3.0, 0.0]] * 3)
    np.testing.assert_allclose(np.array(language_model.fc1(x)), np.zeros((3, 2)))
    manager.set_encoder_adapter(None)
    np.testing.assert_allclose(np.array(encoder.fc1(x)), np.zeros((3, 2)))


def test_adapter_churn_does_not_accumulate_buffers_in_idle_encoder() -> None:
    """Slot writes must not pile up on a module that does not run between
    them. Text-only steps never run the encoder, yet every activation rewrites
    its slot; left lazy, each write keeps the previous chain and its buffers
    alive, until Metal's live-buffer limit fails an allocation."""
    import gc

    def live_bytes() -> int:
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        return mx.get_active_memory()

    # Empty MLX's buffer cache before warmup so slot allocations do not borrow
    # oversized cached buffers from earlier tests and later shrink to exact size.
    live_bytes()

    language_model, encoder = _TwoLinearModel(), _TwoLinearModel()
    manager = model_manager_mod.MLXLoRAModelManager(
        model=language_model,
        lora_config=_lora_config_stub(max_loras=1, max_lora_rank=1, max_cpu_loras=2),
        max_num_seqs=1,
        max_num_batched_tokens=4,
        dtype=mx.float32,
        encoder=model_manager_mod.EncoderLoRATarget(module=encoder, prefix="visual."),
    )
    for lora_id in (1, 2):
        manager.add_adapter(
            _make_adapter(
                lora_id, fc1_a=np.array([[1.0, 0.0]]), fc1_b=np.array([[1.0], [0.0]])
            )
        )
    x = mx.array([[1.0, 0.0]])

    def churn(cycles: int) -> None:
        for _ in range(cycles):
            for lora_id in (1, 2):
                manager.activate_adapter(lora_id)
                manager.set_adapter_mapping(
                    LoRAMapping(index_mapping=(lora_id,), prompt_mapping=(lora_id,))
                )
                mx.eval(language_model(x))  # text-only step: encoder idle

    churn(5)
    before = live_bytes()
    churn(100)

    assert live_bytes() <= before


def test_manager_deactivation_clears_encoder_routing() -> None:
    """An evicted slot must not keep feeding the encoder stale weights."""
    manager, _, encoder = _make_encoder_manager()
    manager.set_encoder_adapter(1)
    manager.deactivate_adapter(1)

    out = encoder.fc1(mx.array([[1.0, 0.0]]))

    np.testing.assert_allclose(np.array(out), [[0.0, 0.0]])


def test_manager_rejects_encoder_routing_for_inactive_adapter() -> None:
    manager, _, _ = _make_encoder_manager()
    manager.deactivate_adapter(1)

    with pytest.raises(ValueError, match="not active"):
        manager.set_encoder_adapter(1)


@pytest.mark.parametrize(
    "enabled,is_multimodal,adapter_kind,expect_target",
    [
        (True, True, "supported", True),
        (False, True, "supported", False),  # off by default, as upstream
        (True, True, "unsupported", False),  # warns and ignores, as upstream
        (True, True, None, False),  # language-model-only load: disabled
        (True, False, None, False),  # text model: flag is irrelevant
    ],
)
def test_runner_gates_tower_connector_lora_like_upstream(
    enabled: bool, is_multimodal: bool, adapter_kind: str | None, expect_target: bool
) -> None:
    target = model_manager_mod.EncoderLoRATarget(module=_TwoLinearModel(), prefix="v.")
    adapter = {
        "supported": SimpleNamespace(lora_encoder_target=lambda: target),
        "unsupported": SimpleNamespace(),
        None: None,
    }[adapter_kind]
    runner = make_stub_runner(
        _multimodal_adapter=adapter,
        model_config=SimpleNamespace(model="m", is_multimodal_model=is_multimodal),
    )
    lora_config = SimpleNamespace(enable_tower_connector_lora=enabled)

    resolved = runner._lora_encoder_target(lora_config)

    assert resolved is (target if expect_target else None)


@pytest.mark.parametrize("enabled", [True, False])
def test_runner_text_only_vlm_tower_connector_flag_has_no_effect(
    enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A VLM that Metal forces text-only has its ``multimodal_config`` cleared:
    no multimodal adapter and ``is_multimodal_model`` false. The flag must warn
    that it does nothing, and LoRA must wrap only the language model."""
    runner = make_stub_runner(
        _multimodal_adapter=None,
        model_config=SimpleNamespace(model="vlm", is_multimodal_model=False),
    )
    lora_config = _lora_config_stub(max_loras=1, max_lora_rank=1)
    lora_config.enable_tower_connector_lora = enabled

    with caplog.at_level("WARNING", logger=model_runner_mod.__name__):
        encoder = runner._lora_encoder_target(lora_config)

    assert encoder is None
    warned = "`enable_tower_connector_lora` has no effect" in caplog.text
    assert warned is enabled

    manager = model_manager_mod.MLXLoRAModelManager(
        model=_TwoLinearModel(),
        lora_config=lora_config,
        max_num_seqs=1,
        max_num_batched_tokens=4,
        dtype=mx.float32,
        encoder=encoder,
    )
    assert set(manager.modules) == {"fc1", "fc2"}


@pytest.mark.parametrize("fails", [False, True])
def test_health_probe_after_lora_batch_preserves_adapter_routing(monkeypatch, fails):
    from tests.stub_runner import make_stub_runner

    model = _EmbeddingModel()
    manager = worker_manager_mod.MetalWorkerLoRAManager(
        model=model,
        lora_config=_lora_config_stub(
            max_loras=2, max_lora_rank=_RANK, enable_embedding_modules=True
        ),
        max_num_seqs=2,
        max_num_batched_tokens=4,
        dtype=mx.float32,
    )
    adapter, _ = _embedding_adapter(1)
    manager._add_and_activate(adapter)
    mapping = LoRAMapping(index_mapping=(1, 1), prompt_mapping=(1, 1))
    manager._mm.set_adapter_mapping(mapping)
    ids = mx.array([[1, 2]])
    expected = np.array(model(ids))
    runner = make_stub_runner(model=model)
    runner._lora._manager = manager
    if fails:

        def fail(_):
            raise RuntimeError("probe failed")

        monkeypatch.setattr(runner, "_dummy_forward_outputs", fail)
        with pytest.raises(RuntimeError, match="probe failed"):
            runner.probe_forward()
    else:
        runner.probe_forward()
    np.testing.assert_array_equal(np.array(model(ids)), expected)
    assert manager._mm._last_mapping == mapping
