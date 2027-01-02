# SPDX-License-Identifier: Apache-2.0
"""Deterministic loader-contract tests for ``vllm_metal.gguf.loader``.

Synthetic GGUF fixtures built with ``gguf.GGUFWriter`` + a tiny config exercise
the loader contract offline: partition, install, tie-skip, bias side-map,
completeness, and fail-fast rejection of unsupported files.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from huggingface_hub import constants as hf_constants
from mlx.utils import tree_flatten
from mlx_lm import utils as mlx_lm_utils
from mlx_lm.models import gemma4_text
from mlx_vlm.models.inkling2.config import TextConfig as Inkling2TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel as Inkling2LanguageModel
from mlx_vlm.models.muse_glimmer.config import TextConfig as MuseGlimmerTextConfig
from mlx_vlm.models.muse_glimmer.language import (
    LanguageModel as MuseGlimmerLanguageModel,
)
from mlx_vlm.models.switch_layers import SwitchLinear as VLMSwitchLinear

import vllm_metal.gguf.loader as gguf_loader
from tests.gguf_kquant_fixtures import (
    build_iq4_blocks,
    build_iq_grid_blocks,
    build_kquant_blocks,
)
from vllm_metal.gguf.adapter import GGUFModelAdapter
from vllm_metal.gguf.hadamard import GGUFHadamardTensor
from vllm_metal.gguf.loader import GGUFLoadError, GGUFModelLoader
from vllm_metal.gguf.mlx_native import GGUFMLXQuantizedTensor
from vllm_metal.gguf.raw_block import (
    RAW_KERNEL_GGUF_TYPES,
    GGUFRawBlockTensor,
)
from vllm_metal.gguf.source import GGUFLoadSource
from vllm_metal.gguf.wrappers import GGUFLinear
from vllm_metal.moe_offload import OffloadedSwitchLayer

QT = gguf.GGMLQuantizationType


def _tiny_config(model_type: str, **overrides) -> dict:
    config = {
        "model_type": model_type,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "max_position_embeddings": 512,
    }
    config.update(overrides)
    return config


# K-quant superblocks are 256 wide, so K-quant fixtures need 256-wide rows.
_KQUANT_CONFIG = {"hidden_size": 256, "intermediate_size": 256, "head_dim": 64}


def _dims(config: dict) -> dict:
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim", config["hidden_size"] // heads)
    return {
        "h": config["hidden_size"],
        "layers": config["num_hidden_layers"],
        "inter": config["intermediate_size"],
        "vocab": config["vocab_size"],
        "qd": heads * head_dim,
        "kvd": config["num_key_value_heads"] * head_dim,
        "hd": head_dim,
    }


def _dense_tensor_specs(config: dict, *, has_qk_norm: bool, with_bias: bool) -> dict:
    """Return ``{gguf_name: (kind, shape)}`` for a dense decoder GGUF.

    ``kind`` is ``"q"`` (quantized weight) or ``"f"`` (F32 plain weight/bias).
    Tests may inject ``"tq2_0"``/``"q6_k"`` zero blocks for tables that are
    never read or must be rejected; K-quant ``"q"`` weights get field-built
    blocks because gguf-py can dequantize K-quants but not quantize them.
    """
    d = _dims(config)
    specs: dict[str, tuple[str, tuple[int, ...]]] = {
        "token_embd.weight": ("q", (d["vocab"], d["h"])),
        "output_norm.weight": ("f", (d["h"],)),
    }
    if not config["tie_word_embeddings"]:
        specs["output.weight"] = ("q", (d["vocab"], d["h"]))
    for i in range(d["layers"]):
        p = f"blk.{i}."
        specs[p + "attn_q.weight"] = ("q", (d["qd"], d["h"]))
        specs[p + "attn_k.weight"] = ("q", (d["kvd"], d["h"]))
        specs[p + "attn_v.weight"] = ("q", (d["kvd"], d["h"]))
        specs[p + "attn_output.weight"] = ("q", (d["h"], d["qd"]))
        specs[p + "attn_norm.weight"] = ("f", (d["h"],))
        specs[p + "ffn_norm.weight"] = ("f", (d["h"],))
        specs[p + "ffn_gate.weight"] = ("q", (d["inter"], d["h"]))
        specs[p + "ffn_up.weight"] = ("q", (d["inter"], d["h"]))
        specs[p + "ffn_down.weight"] = ("q", (d["h"], d["inter"]))
        if has_qk_norm:
            specs[p + "attn_q_norm.weight"] = ("f", (d["hd"],))
            specs[p + "attn_k_norm.weight"] = ("f", (d["hd"],))
        if with_bias:
            specs[p + "attn_q.bias"] = ("f", (d["qd"],))
            specs[p + "attn_k.bias"] = ("f", (d["kvd"],))
            specs[p + "attn_v.bias"] = ("f", (d["kvd"],))
    return specs


def _add_gguf_metadata(writer, metadata: dict | None) -> None:
    for key, value in (metadata or {}).items():
        if isinstance(value, bool):
            writer.add_key_value(key, value, gguf.GGUFValueType.BOOL)
        elif isinstance(value, int):
            writer.add_key_value(key, value, gguf.GGUFValueType.UINT32)
        elif isinstance(value, str):
            writer.add_key_value(key, value, gguf.GGUFValueType.STRING)
        else:
            writer.add_array(key, value)


def _write_gguf(
    path: Path,
    arch: str,
    specs: dict,
    *,
    quant_type=QT.Q8_0,
    quant_overrides: dict[str, QT] | None = None,
    inject: dict | None = None,
    values: dict[str, np.ndarray] | None = None,
    nextn_predict_layers: int | None = None,
    metadata: dict | None = None,
) -> None:
    rng = np.random.default_rng(0)
    writer = gguf.GGUFWriter(str(path), arch)
    _add_gguf_metadata(writer, metadata)
    if nextn_predict_layers is not None:
        writer.add_nextn_predict_layers(nextn_predict_layers)
    for name, (kind, shape) in {**specs, **(inject or {})}.items():
        data = rng.standard_normal(shape).astype(np.float32)
        data = (values or {}).get(name, data)
        qtype = (quant_overrides or {}).get(name)
        if kind in ("tq2_0", "q6_k"):
            raw_qtype = {"tq2_0": QT.TQ2_0, "q6_k": QT.Q6_K}[kind]
            block_size, type_size = gguf.GGML_QUANT_SIZES[raw_qtype]
            assert shape[-1] % block_size == 0
            packed_shape = (
                *shape[:-1],
                shape[-1] // block_size * type_size,
            )
            raw = np.zeros(packed_shape, dtype=np.uint8)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=raw_qtype)
        elif kind == "q" or qtype is not None:
            raw_dtype = qtype or quant_type
            if raw_dtype in (QT.Q2_K, QT.Q3_K, QT.Q4_K, QT.Q5_K, QT.Q6_K):
                rows = math.prod(shape[:-1])
                raw = build_kquant_blocks(rows, shape[-1], raw_dtype)
                raw = raw.reshape(*shape[:-1], -1)
            elif raw_dtype in (QT.IQ4_NL, QT.IQ4_XS):
                raw = build_iq4_blocks(shape[0], shape[-1], raw_dtype)
            elif raw_dtype in (QT.IQ3_S, QT.IQ3_XXS, QT.IQ2_S, QT.IQ2_XS, QT.IQ2_XXS):
                raw = build_iq_grid_blocks(shape[0], shape[-1], raw_dtype)
            else:
                quant_input = data.reshape(1, -1) if data.ndim == 1 else data
                raw = gguf.quants.quantize(quant_input, raw_dtype)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=raw_dtype)
        else:
            writer.add_tensor(name, data, raw_dtype=QT.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _build_dense_fixture(
    tmp_path: Path,
    model_type: str,
    *,
    config_overrides: dict | None = None,
    has_qk_norm: bool,
    with_bias: bool = False,
    inject: dict | None = None,
    drop: set[str] | None = None,
    quant_type=QT.Q8_0,
    quant_overrides: dict[str, QT] | None = None,
    gguf_arch: str | None = None,
    values: dict[str, np.ndarray] | None = None,
) -> tuple[str, str]:
    """Write a tiny ``config.json`` + a matching dense GGUF; return (gguf, dir).

    By default the GGUF's ``general.architecture`` matches the config's
    ``model_type``; tests can override it to exercise file/config mismatch paths.
    """
    config = {**_tiny_config(model_type), **(config_overrides or {})}
    (tmp_path / "config.json").write_text(json.dumps(config))
    specs = _dense_tensor_specs(config, has_qk_norm=has_qk_norm, with_bias=with_bias)
    for name in drop or set():
        specs.pop(name, None)
    gguf_path = tmp_path / f"{model_type}.gguf"
    _write_gguf(
        gguf_path,
        gguf_arch or config["model_type"],
        specs,
        quant_type=quant_type,
        quant_overrides=quant_overrides,
        inject=inject,
        values=values,
    )
    return str(gguf_path), str(tmp_path)


def _file_quant_tensor(
    gguf_path: str, name: str
) -> GGUFMLXQuantizedTensor | GGUFRawBlockTensor:
    """Build the file's untransformed quantized tensor straight from its bytes."""
    tensor = next(t for t in gguf.GGUFReader(gguf_path).tensors if t.name == name)
    logical = tuple(int(dim) for dim in reversed(tensor.shape))
    data = tensor.data.reshape(-1)
    if tensor.tensor_type in RAW_KERNEL_GGUF_TYPES:
        return GGUFRawBlockTensor.from_raw_blocks(data, logical, tensor.tensor_type)
    return GGUFMLXQuantizedTensor.from_raw_blocks(data, logical, tensor.tensor_type)


def _gguf_module_histogram(model: nn.Module) -> dict[str, int]:
    counts: dict[str, int] = {}

    def walk(module: nn.Module) -> None:
        for child in module.children().values():
            for leaf in child if isinstance(child, list) else [child]:
                if isinstance(leaf, nn.Module):
                    counts[type(leaf).__name__] = counts.get(type(leaf).__name__, 0) + 1
                    walk(leaf)

    walk(model)
    return counts


def _assert_dense_wrapper_histogram(model: nn.Module) -> None:
    hist = _gguf_module_histogram(model)
    assert hist.get("GGUFEmbedding") == 1
    assert hist.get("GGUFLinear") == 2 * 7


def _assert_forward_vocab_shape(model: nn.Module) -> None:
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape == (1, 3, 256)


@pytest.mark.parametrize("quant_type", [QT.Q8_0, QT.Q4_0, QT.Q4_1, QT.Q5_0, QT.Q5_1])
@pytest.mark.parametrize(
    ("model_type", "has_qk_norm"),
    [("qwen3", True), ("llama", False)],
)
def test_loads_dense_model_without_tokenizer_files(
    tmp_path, quant_type, model_type, has_qk_norm
):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, model_type, has_qk_norm=has_qk_norm, quant_type=quant_type
    )
    model = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=mx.float32,
    ).load()
    _assert_dense_wrapper_histogram(model)
    _assert_forward_vocab_shape(model)


@pytest.mark.parametrize("target_dtype", [mx.bfloat16, mx.float16])
def test_plain_tensors_follow_target_dtype(tmp_path, target_dtype):
    """Norm weights are F32 in the file but must load at the compute dtype.

    Left as F32 they promote the activations on the first RMSNorm and the
    whole forward pass runs in float32 whatever ``--dtype`` asked for.
    """
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    model = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=target_dtype,
    ).load()

    plain = {
        name: leaf.dtype
        for name, leaf in tree_flatten(model.parameters())
        if isinstance(leaf, mx.array) and mx.issubdtype(leaf.dtype, mx.floating)
    }
    assert plain, "fixture should expose plain floating parameters"
    assert any("norm" in name for name in plain)
    assert {str(dtype) for dtype in plain.values()} == {str(target_dtype)}

    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.dtype == target_dtype


def test_loads_cached_remote_model_offline(tmp_path, monkeypatch):
    cache_dir = tmp_path / "hub"
    repository = cache_dir / "models--org--tiny-GGUF"
    revision = "a" * 40
    snapshot = repository / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repository / "refs").mkdir()
    (repository / "refs" / "weights-revision").write_text(revision)
    gguf_path, config_dir = _build_dense_fixture(snapshot, "qwen3", has_qk_norm=True)
    weights_path = snapshot / "tiny-Q8_0.gguf"
    Path(gguf_path).rename(weights_path)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    source = GGUFLoadSource.from_model_config(
        SimpleNamespace(
            quantization="gguf",
            model_weights="org/tiny-GGUF:Q8_0",
            model=config_dir,
            tokenizer=config_dir,
            revision="weights-revision",
            tokenizer_revision=None,
            hf_token=None,
        ),
        SimpleNamespace(download_dir=str(cache_dir), ignore_patterns=None),
    )
    assert source is not None
    model = GGUFModelLoader(
        source.weights_path,
        config_dir=source.config_dir,
        target_dtype=mx.float32,
    ).load()
    reference = GGUFModelLoader(
        weights_path, config_dir=config_dir, target_dtype=mx.float32
    ).load()
    tokens = mx.array([[1, 2, 3]])
    np.testing.assert_array_equal(np.array(model(tokens)), np.array(reference(tokens)))


def test_tied_config_reads_output_weight_like_llama_cpp(tmp_path):
    # Tied config, but the GGUF carries its own output.weight, as llama.cpp
    # exports of tied models often do: llama-quantize keeps it at the output
    # qtype (Q6_K/Q8_0) while token_embd follows the base qtype, and llama.cpp
    # computes logits from it. The injected table differs from token_embd, so
    # the logits must match an untied load of the same file.
    d = _dims(_tiny_config("qwen3"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        has_qk_norm=True,
        inject={"output.weight": ("q", (d["vocab"], d["h"]))},
    )
    untied_dir = tmp_path / "untied"
    untied_dir.mkdir()
    config = json.loads((Path(cfg_dir) / "config.json").read_text())
    config["tie_word_embeddings"] = False
    (untied_dir / "config.json").write_text(json.dumps(config))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    untied = GGUFModelLoader(
        gguf_path, config_dir=untied_dir, target_dtype=mx.float32
    ).load()

    assert isinstance(model.lm_head, GGUFLinear)
    tokens = mx.array([[1, 2, 3]])
    np.testing.assert_array_equal(np.array(model(tokens)), np.array(untied(tokens)))


def test_tied_model_skips_unloadable_output(tmp_path):
    # An output.weight in a qtype the loader cannot execute (TQ2_0) does not
    # block a tied model; the head stays on the embedding.
    d = _dims(_tiny_config("qwen3", **_KQUANT_CONFIG))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides=_KQUANT_CONFIG,
        has_qk_norm=True,
        inject={"output.weight": ("tq2_0", (d["vocab"], d["h"]))},
    )

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    assert not hasattr(model, "lm_head")
    # The tied head runs through the GGUFEmbedding's as_linear.
    assert _gguf_module_histogram(model).get("GGUFEmbedding") == 1


@pytest.mark.parametrize(
    ("model_type", "has_qk_norm", "with_bias", "needs_tokenizer"),
    [("qwen2", False, True, False), ("llama", False, False, True)],
)
def test_reads_output_weight_when_config_omits_tie_flag(
    tmp_path, model_type, has_qk_norm, with_bias, needs_tokenizer
):
    d = _dims(_tiny_config(model_type))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        model_type,
        has_qk_norm=has_qk_norm,
        with_bias=with_bias,
        inject={"output.weight": ("q", (d["vocab"], d["h"]))},
    )
    config_path = Path(cfg_dir) / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("tie_word_embeddings")
    config_path.write_text(json.dumps(config))
    if needs_tokenizer:
        _write_minimal_tokenizer(cfg_dir, 256)

    model = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=mx.float32,
    ).load()

    assert isinstance(model.lm_head, GGUFLinear)
    _assert_forward_vocab_shape(model)


@pytest.mark.parametrize(
    ("model_type", "has_qk_norm", "with_bias", "needs_tokenizer"),
    [("qwen2", False, True, False), ("llama", False, False, True)],
)
def test_untied_model_installs_lm_head_and_bias_policy(
    tmp_path, model_type, has_qk_norm, with_bias, needs_tokenizer
):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        model_type,
        config_overrides={"tie_word_embeddings": False},
        has_qk_norm=has_qk_norm,
        with_bias=with_bias,
    )
    if needs_tokenizer:
        _write_minimal_tokenizer(cfg_dir, 256)
    model = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=mx.float32,
    ).load()
    # Assert through the model's own public structure, not loader internals.
    q_proj = model.model.layers[0].self_attn.q_proj
    assert isinstance(q_proj, GGUFLinear)
    assert ("bias" in q_proj) is with_bias
    assert isinstance(model.lm_head, GGUFLinear)  # untied output -> real lm_head
    _assert_forward_vocab_shape(model)


def _write_minimal_tokenizer(config_dir: str, vocab_size: int) -> None:
    """Write a tiny WordLevel fast tokenizer into a synthetic config dir.

    transformers builds a llama tokenizer through ``LlamaTokenizer``, which
    needs real tokenizer files (unlike qwen, which constructs from config
    alone), so the llama fixtures must ship a tokenizer to reach ``load()``.
    """

    def _special(i: int, content: str) -> dict:
        return {
            "id": i,
            "content": content,
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        }

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"t{i}": i for i in range(3, vocab_size)})
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [_special(0, "<unk>"), _special(1, "<s>"), _special(2, "</s>")],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    dir_path = Path(config_dir)
    (dir_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (dir_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"})
    )


@pytest.mark.parametrize(
    "quant_type",
    [
        QT.Q8_0,
        QT.Q4_0,
        QT.Q4_1,
        QT.Q5_0,
        QT.Q5_1,
        QT.Q2_K,
        QT.Q3_K,
        QT.Q4_K,
        QT.Q5_K,
        QT.Q6_K,
        QT.IQ3_XXS,
        QT.IQ2_S,
        QT.IQ2_XS,
        QT.IQ2_XXS,
    ],
)
def test_quantized_llama_qk_are_row_unpermuted(tmp_path, quant_type):
    # The main quantized-path behavior: installed q/k GGUFLinear tensors carry the
    # RoPE-un-permuted quantized weight, not the raw (llama.cpp-permuted) one.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "llama",
        config_overrides=_KQUANT_CONFIG,
        has_qk_norm=False,
        quant_type=quant_type,
    )
    _write_minimal_tokenizer(cfg_dir, 256)
    cfg = _tiny_config("llama", **_KQUANT_CONFIG)
    d = _dims(cfg)
    raw_q = _file_quant_tensor(gguf_path, "blk.0.attn_q.weight")
    raw_k = _file_quant_tensor(gguf_path, "blk.0.attn_k.weight")
    exp_q = raw_q.permute_rows(_rope_inv_index(d["qd"], cfg["num_attention_heads"]))
    exp_k = raw_k.permute_rows(_rope_inv_index(d["kvd"], cfg["num_key_value_heads"]))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    got_q = model.model.layers[0].self_attn.q_proj.tensor
    got_k = model.model.layers[0].self_attn.k_proj.tensor
    assert bool(mx.array_equal(got_q.qweight, exp_q.qweight).item())
    assert bool(mx.array_equal(got_k.qweight, exp_k.qweight).item())
    assert not bool(mx.array_equal(got_q.qweight, raw_q.qweight).item())
    assert not bool(mx.array_equal(got_k.qweight, raw_k.qweight).item())


def test_loads_untied_mistral_via_llama_arch_mapping(tmp_path):
    # Real Mistral GGUFs declare general.architecture="llama" while the config
    # says model_type="mistral"; the adapter mapping admits the pair and the
    # llama RoPE q/k un-permutation applies through it. Mirrors the real v0.3
    # shape: untied (lm_head present) and head_dim OMITTED (hidden // heads).
    # Arrange
    d = _dims(_tiny_config("mistral"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "mistral",
        config_overrides={"tie_word_embeddings": False},
        has_qk_norm=False,
        gguf_arch="llama",
    )
    _write_minimal_tokenizer(cfg_dir, 256)
    config_path = Path(cfg_dir) / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("head_dim")  # derived head_dim == hidden_size // heads == 16
    config_path.write_text(json.dumps(config))
    cfg = _tiny_config("mistral")
    raw_q = _file_quant_tensor(gguf_path, "blk.0.attn_q.weight")
    raw_k = _file_quant_tensor(gguf_path, "blk.0.attn_k.weight")
    exp_q = raw_q.permute_rows(_rope_inv_index(d["qd"], cfg["num_attention_heads"]))
    exp_k = raw_k.permute_rows(_rope_inv_index(d["kvd"], cfg["num_key_value_heads"]))

    # Act
    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)

    # Assert
    assert isinstance(model.lm_head, GGUFLinear)  # untied head installed
    got_q = model.model.layers[0].self_attn.q_proj.tensor
    got_k = model.model.layers[0].self_attn.k_proj.tensor
    for got, exp, raw in ((got_q, exp_q, raw_q), (got_k, exp_k, raw_k)):
        assert bool(mx.array_equal(got.qweight, exp.qweight).item())
        assert bool(mx.array_equal(got.scales, exp.scales).item())
        assert bool(mx.array_equal(got.biases, exp.biases).item())
        assert not bool(mx.array_equal(got.qweight, raw.qweight).item())
    assert out.shape == (1, 3, 256)


def test_resolve_arch_accepts_llama_gguf_with_mistral_config():
    # The one admitted pairing: a llama-arch .gguf with a mistral config.
    arch = GGUFModelAdapter.resolve_arch(gguf_arch="llama", config_model_type="mistral")

    assert arch == "llama"


@pytest.mark.parametrize(
    ("gguf_arch", "config_model_type"),
    [
        ("mistral", "mistral"),
        ("mistral3", "mistral"),
        ("mistral4", "mistral"),
        ("qwen3next", "qwen3_next"),
    ],
)
def test_resolve_arch_rejects_unsupported_gguf_archs(gguf_arch, config_model_type):
    # The config-side mapping never widens the .gguf side: a file declaring a
    # raw "mistral" arch is not a llama.cpp product, and qwen3next and the
    # multimodal mistral3/mistral4 archs are out of scope; all stay
    # allowlist-rejected.
    with pytest.raises(GGUFLoadError) as unsupported:
        GGUFModelAdapter.resolve_arch(
            gguf_arch=gguf_arch, config_model_type=config_model_type
        )

    assert str(unsupported.value) == (
        f"Architecture {gguf_arch!r} is not supported; the GGUF loader supports "
        "['gemma3', 'gemma4', 'inkling2_loop', 'llama', 'muse_glimmer', 'qwen2', "
        "'qwen3', 'qwen35', 'qwen35moe', 'qwen3moe']."
    )


def test_resolve_arch_mismatch_names_raw_and_mapped_config_type():
    # The mismatch error shows the GGUF arch, the raw config model_type, and
    # the GGUF arch that model_type maps to.
    with pytest.raises(GGUFLoadError) as mismatch:
        GGUFModelAdapter.resolve_arch(gguf_arch="qwen2", config_model_type="mistral")

    assert str(mismatch.value) == (
        "GGUF architecture 'qwen2' does not match config model_type 'mistral' "
        "(maps to GGUF arch 'llama'); the .gguf and config_dir describe "
        "different models."
    )


@pytest.mark.parametrize(
    "moe_tensor",
    ["blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight"],
)
def test_rejects_out_of_scope_moe_tensor_under_llama_arch(tmp_path, moe_tensor):
    # Guard-widening regression: admitting "llama" makes llama-family MoE files
    # (Mixtral et al., general.architecture="llama") reachable. The router
    # (ffn_gate_inp) and experts (ffn_gate_exps) must both fail fast at preflight,
    # not slip through to an "unmapped tensor" error deep in the load.
    d = _dims(_tiny_config("llama"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "llama",
        has_qk_norm=False,
        inject={moe_tensor: ("f", (2, d["h"]))},
    )
    with pytest.raises(GGUFLoadError, match="Out-of-scope GGUF tensor"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


# --- qwen3moe ---------------------------------------------------------------

_QWEN3MOE_LIVE_TO_GGUF_LAYER = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.switch_mlp.gate_proj.weight": "ffn_gate_exps.weight",
    "mlp.switch_mlp.up_proj.weight": "ffn_up_exps.weight",
    "mlp.switch_mlp.down_proj.weight": "ffn_down_exps.weight",
}
_QWEN3MOE_LIVE_TO_GGUF_GLOBAL = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
}


def _qwen3moe_config() -> dict:
    return {
        **_tiny_config("qwen3_moe"),
        **_KQUANT_CONFIG,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
    }


def _build_qwen3moe_fixture(
    tmp_path: Path, *, expert_type: QT, down_type: QT
) -> tuple[str, str]:
    """A tiny qwen3moe GGUF whose experts mix qtypes like llama.cpp's Q4_K_M."""
    config = _qwen3moe_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    d = _dims(config)
    experts, moe_inter = config["num_experts"], config["moe_intermediate_size"]
    specs = _dense_tensor_specs(config, has_qk_norm=True, with_bias=False)
    overrides = {}
    for i in range(d["layers"]):
        p = f"blk.{i}."
        for dense in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
            del specs[p + dense]
        specs[p + "ffn_gate_inp.weight"] = ("f", (experts, d["h"]))
        specs[p + "ffn_gate_exps.weight"] = ("q", (experts, moe_inter, d["h"]))
        specs[p + "ffn_up_exps.weight"] = ("q", (experts, moe_inter, d["h"]))
        specs[p + "ffn_down_exps.weight"] = ("q", (experts, d["h"], moe_inter))
        overrides[p + "ffn_gate_exps.weight"] = expert_type
        overrides[p + "ffn_up_exps.weight"] = expert_type
        overrides[p + "ffn_down_exps.weight"] = down_type
    gguf_path = tmp_path / "qwen3moe.gguf"
    _write_gguf(gguf_path, "qwen3moe", specs, quant_overrides=overrides)
    return str(gguf_path), str(tmp_path)


def _qwen3moe_reference(gguf_path: str, cfg_dir: str) -> nn.Module:
    """mlx-lm's qwen3_moe holding the file's weights dequantized by gguf-py."""
    model, _ = mlx_lm_utils.load_model(Path(cfg_dir), lazy=True, strict=False)
    weights = []
    for path, _ in tree_flatten(model.parameters()):
        if path.startswith("model.layers."):
            _, _, layer, leaf = path.split(".", 3)
            name = f"blk.{layer}.{_QWEN3MOE_LIVE_TO_GGUF_LAYER[leaf]}"
        else:
            name = _QWEN3MOE_LIVE_TO_GGUF_GLOBAL[path]
        weights.append((path, mx.array(_gguf_dense(gguf_path, name))))
    model.load_weights(weights)
    model.eval()
    return model


@pytest.mark.parametrize(
    ("expert_type", "down_type"),
    [
        pytest.param(QT.Q8_0, QT.Q8_0, id="q8_0"),
        pytest.param(QT.Q4_K, QT.Q6_K, id="q4_k_m"),
        pytest.param(QT.Q2_K, QT.Q3_K, id="q2_k"),
        pytest.param(QT.F16, QT.BF16, id="plain"),
    ],
)
# Raw experts use gather at 2 tokens (and 16 under =1), and dense at 40 (sorted).
@pytest.mark.parametrize("fast_flag", ["0", "1"])
@pytest.mark.parametrize("num_tokens", [2, 16, 40])
# A 1-byte expert cache evicts on every call, so each one reads from the file.
@pytest.mark.parametrize(
    "expert_cache_bytes",
    [pytest.param(0, id="resident"), pytest.param(1, id="offloaded")],
)
def test_qwen3moe_blocks_match_dequantized_source_model(
    tmp_path,
    monkeypatch,
    fast_flag,
    expert_type,
    down_type,
    num_tokens,
    expert_cache_bytes,
):
    # Feed each MoE block the same input so routing is identical; whole-model
    # logits would compound the quantized attention's fp32 differences into
    # router near-ties.
    monkeypatch.setenv("VLLM_METAL_GGUF_FAST_QMV", fast_flag)
    gguf_path, cfg_dir = _build_qwen3moe_fixture(
        tmp_path, expert_type=expert_type, down_type=down_type
    )
    reference = _qwen3moe_reference(gguf_path, cfg_dir)
    model = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=mx.float32,
        expert_cache_bytes=expert_cache_bytes,
    ).load()
    x = mx.random.normal((1, num_tokens, _qwen3moe_config()["hidden_size"]))

    # Offloaded experts build their projections per call.
    resident_quantized = expert_type != QT.F16 and not expert_cache_bytes
    assert _gguf_module_histogram(model).get("GGUFSwitchLinear", 0) == (
        2 * 3 if resident_quantized else 0
    )
    switch = model.model.layers[0].mlp.switch_mlp
    assert isinstance(switch, OffloadedSwitchLayer) == bool(expert_cache_bytes)
    for layer, ref_layer in zip(
        model.model.layers, reference.model.layers, strict=True
    ):
        out, expected = layer.mlp(x), ref_layer.mlp(x)
        mx.eval(out, expected)
        ref_max = float(mx.max(mx.abs(expected)))
        np.testing.assert_allclose(
            np.array(out), np.array(expected), rtol=0, atol=ref_max * 4e-5
        )
    _assert_forward_vocab_shape(model)


def test_offload_reserve_counts_repacked_experts(tmp_path):
    # Affine experts are repacked when read and outgrow their file bytes; the KV
    # reserve must cover a layer of them as the resident model holds them.
    gguf_path, cfg_dir = _build_qwen3moe_fixture(
        tmp_path, expert_type=QT.Q4_K, down_type=QT.Q4_K
    )
    resident = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    switch = resident.model.layers[0].mlp.switch_mlp
    layer_bytes = sum(
        value.nbytes
        for projection in ("gate_proj", "up_proj", "down_proj")
        for value in vars(switch[projection].tensor).values()
        if isinstance(value, mx.array)
    )
    cache_bytes = 1 << 20
    loader = GGUFModelLoader(
        gguf_path,
        config_dir=cfg_dir,
        target_dtype=mx.float32,
        expert_cache_bytes=cache_bytes,
    )
    loader.load()

    assert loader.expert_store is not None
    assert loader.expert_store.reserved_bytes == cache_bytes + layer_bytes


def test_expert_offloading_rejects_a_dense_gguf(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)

    with pytest.raises(ValueError, match="SwitchGLU"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
            expert_cache_bytes=1 << 20,
        ).load()


def test_qwen3moe_rejects_expert_shape_mismatch(tmp_path):
    gguf_path, cfg_dir = _build_qwen3moe_fixture(
        tmp_path, expert_type=QT.Q8_0, down_type=QT.Q8_0
    )
    config = {**_qwen3moe_config(), "moe_intermediate_size": 512}
    (Path(cfg_dir) / "config.json").write_text(json.dumps(config))

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert str(excinfo.value) == (
        "GGUF tensor 'blk.0.ffn_gate_exps.weight' dims (1024, 256) != model "
        "'model.layers.0.mlp.switch_mlp.gate_proj' (2048, 256)."
    )


def _rope_inv_index(out_features, n_head):
    # Independent reference for llama.cpp's inverse q/k RoPE row permutation.
    return (
        mx.arange(out_features)
        .reshape(n_head, out_features // n_head // 2, 2)
        .swapaxes(1, 2)
        .reshape(out_features)
    )


def _plain_qk_fixture(tmp_path, model_type, *, has_qk_norm=False):
    # A dense fixture whose attn_q/attn_k are written PLAIN (F32), to exercise
    # the plain-weight branch of _partition (llama.cpp permutes q/k regardless
    # of qtype, so the plain path must un-permute too).
    d = _dims(_tiny_config(model_type))
    drop = {f"blk.{i}.attn_{p}.weight" for i in range(d["layers"]) for p in ("q", "k")}
    inject = {}
    for i in range(d["layers"]):
        inject[f"blk.{i}.attn_q.weight"] = ("f", (d["qd"], d["h"]))
        inject[f"blk.{i}.attn_k.weight"] = ("f", (d["kvd"], d["h"]))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, model_type, has_qk_norm=has_qk_norm, drop=drop, inject=inject
    )
    _write_minimal_tokenizer(cfg_dir, 256)
    return gguf_path, cfg_dir, d


def test_plain_llama_qk_are_row_unpermuted(tmp_path):
    gguf_path, cfg_dir, d = _plain_qk_fixture(tmp_path, "llama")
    raw_q = mx.load(gguf_path)["blk.0.attn_q.weight"]

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    cfg = _tiny_config("llama")
    n_head, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    raw_k = mx.load(gguf_path)["blk.0.attn_k.weight"]
    got_q = model.model.layers[0].self_attn.q_proj.weight
    got_k = model.model.layers[0].self_attn.k_proj.weight
    assert bool(mx.array_equal(got_q, raw_q[_rope_inv_index(d["qd"], n_head)]).item())
    assert bool(mx.array_equal(got_k, raw_k[_rope_inv_index(d["kvd"], n_kv)]).item())
    # A non-trivial reorder actually happened (not identity), for q and k (GQA).
    assert not bool(mx.array_equal(got_q, raw_q).item())
    assert not bool(mx.array_equal(got_k, raw_k).item())


def test_plain_qwen_qk_are_not_permuted(tmp_path):
    # qwen uses the HF RoPE layout: q/k must load byte-identical (no permute).
    gguf_path, cfg_dir, _ = _plain_qk_fixture(tmp_path, "qwen3", has_qk_norm=True)
    raw_q = mx.load(gguf_path)["blk.0.attn_q.weight"]

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    got = model.model.layers[0].self_attn.q_proj.weight
    assert bool(mx.array_equal(got, raw_q).item())


def test_llama_loads_when_config_omits_head_dim(tmp_path):
    # head_dim is resolved onto the built q/k projections, not model.args, so the
    # permute index must read out_features off the built object (#449 omitted-
    # default). Every other fixture sets head_dim; this pops it.
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "llama", has_qk_norm=False)
    _write_minimal_tokenizer(cfg_dir, 256)
    config_path = Path(cfg_dir) / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("head_dim")  # derived head_dim == hidden_size // heads == 16
    config_path.write_text(json.dumps(config))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    assert _gguf_module_histogram(model).get("GGUFLinear") == 2 * 7
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape == (1, 3, 256)


def test_llama_qk_bias_is_row_unpermuted(tmp_path):
    # llama.cpp permutes q/k bias with the same RoPE index as the weight; a
    # llama with attention_bias must un-permute the bias too, or attention is
    # silently wrong (permuted weight + un-permuted bias). v bias is untouched.
    d = _dims(_tiny_config("llama"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "llama",
        config_overrides={"attention_bias": True},
        has_qk_norm=False,
        with_bias=True,
        # llama attention_bias also biases o_proj; _dense_tensor_specs only writes
        # q/k/v biases, so supply the output bias the built model expects.
        inject={
            f"blk.{i}.attn_output.bias": ("f", (d["h"],)) for i in range(d["layers"])
        },
    )
    _write_minimal_tokenizer(cfg_dir, 256)
    arrays = mx.load(gguf_path)
    raw_q_bias, raw_v_bias = arrays["blk.0.attn_q.bias"], arrays["blk.0.attn_v.bias"]

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    attn = model.model.layers[0].self_attn
    n_head = _tiny_config("llama")["num_attention_heads"]
    assert bool(
        mx.array_equal(
            attn.q_proj.bias, raw_q_bias[_rope_inv_index(d["qd"], n_head)]
        ).item()
    )
    assert not bool(mx.array_equal(attn.q_proj.bias, raw_q_bias).item())
    # v bias is not RoPE'd: byte-identical.
    assert bool(mx.array_equal(attn.v_proj.bias, raw_v_bias).item())


def test_completeness_fails_on_dropped_norm(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, "qwen3", has_qk_norm=True, drop={"blk.1.ffn_norm.weight"}
    )
    with pytest.raises(GGUFLoadError, match="Incomplete GGUF load"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_validate_fails_on_wrong_shape(tmp_path):
    d = _dims(_tiny_config("qwen3"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        has_qk_norm=True,
        inject={"blk.0.attn_q.weight": ("q", (d["qd"] + 16, d["h"]))},
    )
    with pytest.raises(GGUFLoadError, match="dims"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_validate_fails_on_wrong_shape_bias(tmp_path):
    d = _dims(_tiny_config("qwen2"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen2",
        config_overrides={"tie_word_embeddings": False},
        has_qk_norm=False,
        with_bias=True,
        inject={"blk.0.attn_q.bias": ("f", (d["qd"] + 16,))},
    )
    with pytest.raises(GGUFLoadError, match="blk.0.attn_q.bias"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_missing_required_bias(tmp_path):
    # qwen2 q/k/v are nn.Linear(bias=True); installing a wrapper drops the original
    # bias leaf, so a GGUF that omits a required bias must fail at install.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen2",
        config_overrides={"tie_word_embeddings": False},
        has_qk_norm=False,
        with_bias=True,
        drop={"blk.0.attn_q.bias"},
    )
    with pytest.raises(
        GGUFLoadError,
        match="'model.layers.0.self_attn.q_proj' expects a bias",
    ):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_unsupported_arch(tmp_path):
    # llama.cpp converts Qwen3.5 as "qwen35", so a raw "qwen3_5" arch stays rejected.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, "qwen3", config_overrides={"model_type": "qwen3_5"}, has_qk_norm=True
    )
    with pytest.raises(GGUFLoadError, match="'qwen3_5' is not supported"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_gguf_config_arch_mismatch(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen2",
        has_qk_norm=False,
        gguf_arch="qwen3",
    )
    with pytest.raises(GGUFLoadError, match="does not match config model_type"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


@pytest.mark.parametrize(
    ("name", "spec"),
    [("blk.0.attn_qkv.weight", ("q", (64, 64))), ("blk.0.ssm_a", ("f", (4,)))],
    ids=["attn_qkv", "ssm"],
)
def test_rejects_out_of_scope_tensor(tmp_path, name, spec):
    # qwen35 and qwen35moe admit these markers; every other arch still rejects them.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, "qwen3", has_qk_norm=True, inject={name: spec}
    )
    with pytest.raises(GGUFLoadError, match=f"Out-of-scope GGUF tensor '{name}'"):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_vision_tensor(tmp_path):
    d = _dims(_tiny_config("qwen3"))
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        has_qk_norm=True,
        inject={"v.blk.0.attn_q.weight": ("q", (d["qd"], d["h"]))},
    )
    with pytest.raises(
        GGUFLoadError, match="Out-of-scope GGUF tensor 'v.blk.0.attn_q.weight'"
    ):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_unsupported_qtype_before_model_allocation(tmp_path, monkeypatch):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides=_KQUANT_CONFIG,
        has_qk_norm=True,
        inject={"blk.0.ffn_up.weight": ("tq2_0", (256, 256))},
    )

    def fail_load_model(*args, **kwargs):
        raise AssertionError("qtype preflight must run before load_model")

    monkeypatch.setattr(gguf_loader, "load_model", fail_load_model)
    with pytest.raises(
        GGUFLoadError,
        match="Unsupported qtype TQ2_0 on mapped weight 'blk.0.ffn_up.weight'",
    ):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_builds_the_skeleton_lazily(tmp_path, monkeypatch):
    # The GGUF replaces every skeleton parameter, so the skeleton's random-init
    # weights must never be evaluated.
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    real_load_model = gguf_loader.load_model
    lazy_flags = []

    def spy_load_model(*args, **kwargs):
        lazy_flags.append(kwargs.get("lazy"))
        return real_load_model(*args, **kwargs)

    monkeypatch.setattr(gguf_loader, "load_model", spy_load_model)

    GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert lazy_flags == [True]


def test_lazy_skeleton_keeps_peak_memory_off_the_eager_path(tmp_path, monkeypatch):
    """Peak-memory regression check for the lazy skeleton.

    ``load_model(lazy=False)`` ends with ``mx.eval(model.parameters())``,
    materializing every skeleton parameter the GGUF then replaces — pure
    overhead.  Load the same fixture twice, once lazily and once with the
    regression forced (lazy=False monkeypatched in), and pin the lazy peak
    well under the eager one: if the lazy flag is lost the two peaks
    converge and the ratio collapses toward 1.
    """
    # Inflated dims so the fp32 skeleton is tens of MB — well above the
    # quantized GGUF payload and any per-process noise floor.
    config_overrides = {
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "vocab_size": 1024,
    }
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path, "qwen3", config_overrides=config_overrides, has_qk_norm=True
    )
    real_load_model = gguf_loader.load_model

    def load_eager(*args, **kwargs):
        kwargs["lazy"] = False
        return real_load_model(*args, **kwargs)

    def peak_of_load() -> int:
        # Peak above what the process already holds, so memory retained by
        # earlier tests (or the first load) cannot skew the ratio.
        mx.reset_peak_memory()
        baseline = mx.get_active_memory()
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()
        return mx.get_peak_memory() - baseline

    lazy_peak = peak_of_load()
    monkeypatch.setattr(gguf_loader, "load_model", load_eager)
    eager_peak = peak_of_load()

    assert lazy_peak < eager_peak
    # The lazy peak is the GGUF payload alone (~1 byte/param Q8); the eager
    # peak adds the full fp32 skeleton (~4 bytes/param), so lazy should sit
    # far below — the bound keeps slack for CI variance while still failing
    # the moment the flag is dropped (ratio -> 1).
    assert lazy_peak <= 0.75 * eager_peak


def _mixed_precision_predicate(path: str, module: nn.Module) -> dict | bool:
    # mlx_lm's mixed recipes record per-layer entries like this in the config.
    return {"group_size": 64, "bits": 8} if path.endswith("down_proj") else True


def test_mlx_quantized_companion_loads_like_plain_companion(tmp_path):
    gguf_path, plain_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    quantized_dir = tmp_path / "mlx-quantized"
    model, config = mlx_lm_utils.load_model(Path(plain_dir), strict=False)
    model, quantized_config = mlx_lm_utils.quantize_model(
        model,
        config,
        group_size=None,
        bits=None,
        quant_predicate=_mixed_precision_predicate,
    )
    mlx_lm_utils.save_model(quantized_dir, model)
    mlx_lm_utils.save_config(quantized_config, quantized_dir / "config.json")
    tokens = mx.array([[1, 2, 3]])
    reference = GGUFModelLoader(
        gguf_path, config_dir=plain_dir, target_dtype=mx.float32
    ).load()
    expected = np.array(reference(tokens))

    loaded = GGUFModelLoader(
        gguf_path, config_dir=quantized_dir, target_dtype=mx.float32
    ).load()
    actual = np.array(loaded(tokens))

    np.testing.assert_array_equal(actual, expected)


def test_rejects_unsupported_untied_output(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides={**_KQUANT_CONFIG, "tie_word_embeddings": False},
        has_qk_norm=True,
        inject={"output.weight": ("tq2_0", (256, 256))},
    )

    with pytest.raises(
        GGUFLoadError,
        match="Unsupported qtype TQ2_0 on mapped weight 'output.weight'",
    ):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_quantized_bias(tmp_path):
    # An additive bias must be plain F32/F16/BF16; a quantized bias is rejected in
    # preflight (it would otherwise slip past the weight-only qtype check).
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen2",
        config_overrides={"tie_word_embeddings": False},
        has_qk_norm=False,
        with_bias=True,
        quant_overrides={"blk.0.attn_q.bias": QT.Q8_0},
    )
    with pytest.raises(
        GGUFLoadError, match="Unsupported qtype Q8_0 on 'blk.0.attn_q.bias'"
    ):
        GGUFModelLoader(
            gguf_path,
            config_dir=cfg_dir,
            target_dtype=mx.float32,
        ).load()


def test_rejects_missing_config(tmp_path):
    gguf_path, _ = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    empty = tmp_path / "no_config"
    empty.mkdir()
    with pytest.raises(GGUFLoadError, match="No config.json"):
        GGUFModelLoader(
            gguf_path,
            config_dir=str(empty),
            target_dtype=mx.float32,
        ).load()


def test_direct_loader_keeps_quantized_wrappers(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    loader = GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32)
    model = loader.load()
    _assert_dense_wrapper_histogram(model)


def test_direct_loader_rejects_remote_reference(tmp_path):
    _, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    with pytest.raises(GGUFLoadError, match="Not a local .gguf file"):
        GGUFModelLoader(
            "org/qwen3-gguf:Q8_0", config_dir=cfg_dir, target_dtype=mx.float32
        ).load()


def test_direct_loader_rejects_missing_config_dir(tmp_path):
    gguf_path, _ = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    with pytest.raises(GGUFLoadError, match="No config.json"):
        GGUFModelLoader(gguf_path, config_dir=gguf_path, target_dtype=mx.float32).load()


@pytest.mark.parametrize(
    "shard_name",
    [
        "qwen3-Q8_0-00001-of-00002.gguf",
        "qwen3-Q8_0-00002-of-00002.gguf",
        "qwen3-Q8_0-1-of-2.gguf",
    ],
)
def test_rejects_local_sharded_gguf_before_reading(tmp_path, shard_name):
    # A dummy payload proves the guard fires on the name, before GGUFReader.
    shard_path = tmp_path / shard_name
    shard_path.write_bytes(b"not a gguf payload")
    expected = (
        f"Sharded GGUF files are not supported yet: {str(shard_path)!r}; "
        "pass a single-file .gguf or merge the shards."
    )

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(
            str(shard_path), config_dir=str(tmp_path), target_dtype=mx.float32
        ).load()

    assert str(excinfo.value) == expected


def test_loads_single_file_set_named_like_one_shard(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    single = tmp_path / "qwen3-Q8_0-00001-of-00001.gguf"
    Path(gguf_path).rename(single)

    model = GGUFModelLoader(
        str(single), config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    _assert_dense_wrapper_histogram(model)


@pytest.mark.parametrize("plain_type", [QT.F16, QT.F32, QT.BF16])
def test_loads_plain_typed_checkpoint_exactly(tmp_path, plain_type):
    # llama.cpp plain exports keep norms F32; matrix weights carry the type.
    # Values below float16's normal range catch any detour through float16.
    tiny = np.random.default_rng(1).standard_normal((128, 64)).astype(np.float32)
    tiny[0] *= 1e-7
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        has_qk_norm=True,
        quant_type=plain_type,
        values={"blk.0.ffn_gate.weight": tiny},
    )
    source = next(
        t
        for t in gguf.GGUFReader(gguf_path).tensors
        if t.name == "blk.0.ffn_gate.weight"
    )
    expected = gguf.quants.dequantize(source.data, plain_type).astype(np.float32)

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    hist = _gguf_module_histogram(model)
    installed = np.array(model.model.layers[0].mlp.gate_proj.weight)

    assert "GGUFEmbedding" not in hist
    assert "GGUFLinear" not in hist
    assert np.array_equal(installed, expected)
    _assert_forward_vocab_shape(model)


def test_rejects_unsupported_kquant_weight_at_preflight(tmp_path):
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        has_qk_norm=True,
        inject={"blk.0.ffn_gate.weight": ("tq2_0", (128, 256))},
    )

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert str(excinfo.value) == (
        "Unsupported qtype TQ2_0 on mapped weight 'blk.0.ffn_gate.weight'; "
        "only Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/"
        "IQ3_XXS/IQ4_NL/IQ3_S/IQ2_S/IQ4_XS/TQ1_0 "
        "(and plain F32/F16/BF16) are supported."
    )


@pytest.mark.parametrize(
    ("body_type", "embd_type"),
    [
        pytest.param(QT.Q3_K, QT.Q6_K, id="q3_k_m"),
        pytest.param(QT.Q4_K, QT.Q6_K, id="q4_k_m"),
        pytest.param(QT.Q5_K, QT.Q6_K, id="q5_k_m"),
        pytest.param(QT.Q4_K, QT.Q8_0, id="q4_k_l"),
        pytest.param(QT.Q4_0, QT.Q6_K, id="q4_0-q6_k-embd"),
        pytest.param(QT.Q4_K, QT.Q5_0, id="q4_k-q5_0-embd"),
        pytest.param(QT.Q5_K, QT.Q5_1, id="q5_k-q5_1-embd"),
        pytest.param(QT.IQ4_XS, QT.Q6_K, id="iq4_xs-q6_k-embd"),
        pytest.param(QT.Q3_K, QT.IQ4_NL, id="q3_k-iq4_nl-embd"),
        pytest.param(QT.Q4_K, QT.IQ3_S, id="q4_k-iq3_s-embd"),
        pytest.param(QT.IQ3_XXS, QT.IQ3_S, id="iq3_xxs-iq3_s-embd"),
        pytest.param(QT.IQ2_S, QT.IQ3_S, id="iq2_s-iq3_s-embd"),
        pytest.param(QT.IQ2_XS, QT.IQ3_S, id="iq2_xs-iq3_s-embd"),
        pytest.param(QT.IQ2_XXS, QT.IQ3_S, id="iq2_xxs-iq3_s-embd"),
    ],
)
def test_loads_llama_cpp_qtype_mixes(tmp_path, body_type, embd_type):
    # llama.cpp mixes qtypes inside one file: Q6_K, Q8_0, Q5_0/Q5_1, IQ4_NL or
    # IQ3_S embeddings next to a K-quant, Q4_0, IQ4_XS, IQ3_XXS or IQ2 body.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides=_KQUANT_CONFIG,
        has_qk_norm=True,
        quant_type=body_type,
        quant_overrides={"token_embd.weight": embd_type},
    )

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    assert model.model.embed_tokens.tensor.qweight_type == embd_type
    assert model.model.layers[0].mlp.down_proj.tensor.qweight_type == body_type
    _assert_forward_vocab_shape(model)


def test_q4_k_shares_only_bit_identical_scale_and_offset_groups(tmp_path):
    path, config = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides=_KQUANT_CONFIG,
        has_qk_norm=True,
        quant_type=QT.Q4_K,
    )
    tensors = {t.name: t.data for t in gguf.GGUFReader(path, "r+").tensors}
    # Each half of the block has its own repeated scale and minimum.
    for name in ("up", "gate", "down"):
        data = tensors[f"blk.0.ffn_{name}.weight"]
        data[:, 4:8] = 3
        data[:, 8:12] = 5
        data[:, 12:16] = 0x72
    # A single differing scale or minimum rules out the entire matrix.
    tensors["blk.0.ffn_gate.weight"][-1, 7] ^= 1
    tensors["blk.0.ffn_down.weight"][-1, 11] ^= 1

    model = GGUFModelLoader(path, config_dir=config, target_dtype=mx.bfloat16).load()
    mlp = model.model.layers[0].mlp
    assert mlp.gate_proj.tensor.group_size == mlp.down_proj.tensor.group_size == 32
    qt = mlp.up_proj.tensor
    assert qt.group_size == 128
    assert qt.scales.shape == qt.biases.shape == (256, 2)
    raw = tensors["blk.0.ffn_up.weight"]
    expected = gguf.quants.dequantize(raw, QT.Q4_K)
    np.testing.assert_array_equal(
        np.array(qt.embedding(mx.arange(256), mx.float32)), expected
    )
    x = mx.ones((1, 256), dtype=mx.bfloat16)
    original = _file_quant_tensor(path, "blk.0.ffn_up.weight")
    assert mx.array_equal(mlp.up_proj(x), original.matmul(x)).item()


def test_loads_untied_q6_k_output_head(tmp_path):
    # Untied llama.cpp K-quant exports store the output head in Q6_K.
    gguf_path, cfg_dir = _build_dense_fixture(
        tmp_path,
        "qwen3",
        config_overrides={**_KQUANT_CONFIG, "tie_word_embeddings": False},
        has_qk_norm=True,
        quant_type=QT.Q4_K,
        quant_overrides={"output.weight": QT.Q6_K},
    )

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    assert model.lm_head.tensor.qweight_type == QT.Q6_K
    _assert_forward_vocab_shape(model)


def test_loads_read_only_gguf_file(tmp_path):
    # Hugging Face's shared blob store keeps downloads read-only, so loading
    # must only need read access to the file.
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    Path(gguf_path).chmod(0o444)

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    _assert_dense_wrapper_histogram(model)


# Every projection row is 256 wide so Q6_K superblocks fit, and the gated-delta
# kernel splits the key head dim across 32 lanes.
_QWEN35_TEXT_CONFIG = {
    "model_type": "qwen3_5_text",
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 4,
    "full_attention_interval": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 512,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
}
# full_attention_interval 2 makes layers 1 and 3 full attention.
_QWEN35_GDN_LAYERS = (0, 2)
_QWEN35_MOE_TEXT_CONFIG = {
    **_QWEN35_TEXT_CONFIG,
    "model_type": "qwen3_5_moe_text",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 256,
    "shared_expert_intermediate_size": 256,
}

# GGUF tensor (after ``blk.N.``) -> mlx-lm parameter (after ``layers.N.``).
_QWEN35_LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
    "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
    "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
}
_QWEN35_GLOBAL_TENSORS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
_QWEN35_LIVE_TO_GGUF_LAYER = {
    live: kind for kind, live in _QWEN35_LAYER_TENSORS.items()
}
_QWEN35_LIVE_TO_GGUF_GLOBAL = {
    live: name for name, live in _QWEN35_GLOBAL_TENSORS.items()
}
# llama.cpp keeps 1-D tensors, the depthwise conv kernel and both MoE gates in F32.
_QWEN35_PLAIN_TENSORS = frozenset(
    {"ssm_a", "ssm_dt.bias", "ssm_conv1d.weight"}
    | {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"}
    | {kind for kind in _QWEN35_LAYER_TENSORS if kind.endswith("norm.weight")}
    | {"output_norm.weight"}
)


# llama.cpp's Qwen3_5TextModel._SHARED_INPUT_MERGES: a Gated DeltaNet layer's merged
# tensor -> its parts, in row order.
_QWEN35_MERGED_GDN_INPUTS = {
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
}


@dataclass(frozen=True)
class _GDNGeometry:
    num_k_heads: int
    num_v_heads: int
    v_head_dim: int


# nk != nv // nk in r2/r3, so the tiled V-head order is not its own inverse.
_GDN_R1 = _GDNGeometry(num_k_heads=4, num_v_heads=4, v_head_dim=64)
_GDN_R2 = _GDNGeometry(num_k_heads=4, num_v_heads=8, v_head_dim=32)
_GDN_R3 = _GDNGeometry(num_k_heads=2, num_v_heads=6, v_head_dim=128)


def _qwen35_config(
    geometry: _GDNGeometry, *, tie: bool | None, moe: bool = False
) -> dict:
    """A Qwen3_5(Moe)ForConditionalGeneration config; ``tie=None`` omits the
    text tie flag the way the real 9B/27B configs do. The top-level flag always
    disagrees with the text one, so only the built text model resolves it."""
    text = {
        **(_QWEN35_MOE_TEXT_CONFIG if moe else _QWEN35_TEXT_CONFIG),
        "linear_num_key_heads": geometry.num_k_heads,
        "linear_num_value_heads": geometry.num_v_heads,
        "linear_value_head_dim": geometry.v_head_dim,
    }
    if tie is not None:
        text["tie_word_embeddings"] = tie
    return {
        "model_type": "qwen3_5_moe" if moe else "qwen3_5",
        "architectures": [
            "Qwen3_5MoeForConditionalGeneration"
            if moe
            else "Qwen3_5ForConditionalGeneration"
        ],
        "tie_word_embeddings": not tie,
        "text_config": text,
    }


def _qwen35_gguf_name(param_path: str) -> str:
    """Live mlx-lm parameter path -> the GGUF tensor llama.cpp writes for it."""
    path = param_path.removeprefix("language_model.")
    if path.startswith("model.language_model."):
        path = "model." + path.removeprefix("model.language_model.")
    if not path.startswith("model.layers."):
        return _QWEN35_LIVE_TO_GGUF_GLOBAL[path]
    _, _, layer, leaf = path.split(".", 3)
    return f"blk.{layer}.{_QWEN35_LIVE_TO_GGUF_LAYER[leaf]}"


def _qwen35_kind(gguf_name: str) -> str:
    return gguf_name.split(".", 2)[2] if gguf_name.startswith("blk.") else gguf_name


def _reorder_v_heads(
    tensor: np.ndarray, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> np.ndarray:
    """numpy port of llama.cpp's ``_LinearAttentionVReorderBase._reorder_v_heads``."""
    shape = list(tensor.shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tensor.reshape(new_shape).transpose(perm).reshape(shape)


def _v_head_width(kind: str, geometry: _GDNGeometry) -> int:
    wide = (
        "attn_qkv.weight",
        "ssm_conv1d.weight",
        "attn_gate.weight",
        "ssm_out.weight",
    )
    return geometry.v_head_dim if kind in wide else 1


def _qwen35_llama_cpp_tensor(
    kind: str, hf: np.ndarray, geometry: _GDNGeometry
) -> np.ndarray:
    """What llama.cpp's Qwen3.5 converter writes for one HF-layout tensor."""
    nk, width = geometry.num_k_heads, _v_head_width(kind, geometry)
    ratio = geometry.num_v_heads // nk
    qk_rows = 2 * nk * _QWEN35_TEXT_CONFIG["linear_key_head_dim"]
    if kind == "ssm_conv1d.weight":
        hf = hf[..., 0]
    if kind in ("attn_qkv.weight", "ssm_conv1d.weight"):
        v_rows = _reorder_v_heads(hf[qk_rows:], 0, nk, ratio, width)
        return np.concatenate([hf[:qk_rows], v_rows])
    if kind in ("attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight"):
        return _reorder_v_heads(hf, 0, nk, ratio, width)
    if kind == "ssm_dt.bias":
        return _reorder_v_heads(hf, 0, nk, ratio, 1)
    if kind == "ssm_a":
        return -np.exp(_reorder_v_heads(hf, 0, nk, ratio, 1))
    if kind == "ssm_out.weight":
        return _reorder_v_heads(hf, 1, nk, ratio, width)
    return hf


def _hf_order_index(kind: str, geometry: _GDNGeometry) -> np.ndarray:
    """Position in the llama.cpp layout of each HF row (ssm_out: column)."""
    nk, width = geometry.num_k_heads, _v_head_width(kind, geometry)
    tiled = _reorder_v_heads(
        np.arange(geometry.num_v_heads * width),
        0,
        nk,
        geometry.num_v_heads // nk,
        width,
    )
    index = np.argsort(tiled)
    if kind not in ("attn_qkv.weight", "ssm_conv1d.weight"):
        return index
    qk_rows = 2 * nk * _QWEN35_TEXT_CONFIG["linear_key_head_dim"]
    return np.concatenate([np.arange(qk_rows), qk_rows + index])


def _qwen35_hf_value(rng: np.random.Generator, kind: str, shape: tuple) -> np.ndarray:
    # Scaled so every head's gate stays sensitive to its own A_log/dt_bias/a.
    if kind == "ssm_a":
        value = np.log(rng.uniform(1.0, 16.0, shape))
    elif kind.endswith("norm.weight"):
        value = 1.0 + 0.1 * rng.standard_normal(shape)
    elif len(shape) > 1 and kind != "token_embd.weight":
        value = rng.standard_normal(shape) / np.sqrt(shape[1])
    else:
        value = rng.standard_normal(shape)
    return value.astype(np.float32)


def _build_qwen35_fixture(
    tmp_path: Path,
    geometry: _GDNGeometry,
    *,
    tie: bool | None = True,
    quant_type=QT.Q8_0,
    quant_overrides: dict[str, QT] | None = None,
    inject: dict | None = None,
    nextn_predict_layers: int | None = None,
    moe: bool = False,
    drop_unit_dims: bool = False,
    metadata: dict | None = None,
) -> tuple[str, str, dict[str, np.ndarray]]:
    """Write a tiny Qwen3.5 (MoE) config and the GGUF llama.cpp converts it to.

    ``drop_unit_dims`` writes a ``(1, n)`` tensor as ``(n,)``, as llama-quantize
    does. Returns ``(gguf_path, config_dir, hf)``; ``hf`` maps each GGUF name to
    the HF-layout source value it was converted from.
    """
    config = _qwen35_config(geometry, tie=tie, moe=moe)
    (tmp_path / "config.json").write_text(json.dumps(config))
    skeleton, _ = mlx_lm_utils.load_model(tmp_path, lazy=True, strict=False)
    rng = np.random.default_rng(0)
    hf = {}
    for path, param in tree_flatten(skeleton.parameters()):
        name = _qwen35_gguf_name(path)
        hf[name] = _qwen35_hf_value(rng, _qwen35_kind(name), tuple(param.shape))
    values = {
        name: _qwen35_llama_cpp_tensor(_qwen35_kind(name), value, geometry)
        for name, value in hf.items()
        if name not in (inject or {})
    }
    if drop_unit_dims:
        values = {
            name: v.reshape(-1) if v.ndim == 2 and v.shape[0] == 1 else v
            for name, v in values.items()
        }
    specs = {
        name: ("f" if _qwen35_kind(name) in _QWEN35_PLAIN_TENSORS else "q", v.shape)
        for name, v in values.items()
    }
    arch = "qwen35moe" if moe else "qwen35"
    gguf_path = tmp_path / f"{arch}.gguf"
    _write_gguf(
        gguf_path,
        arch,
        specs,
        quant_type=quant_type,
        quant_overrides=quant_overrides,
        inject=inject,
        values=values,
        nextn_predict_layers=nextn_predict_layers,
        metadata=metadata,
    )
    return str(gguf_path), str(tmp_path), hf


def _merge_gdn_input_rows(gguf_path: str) -> str:
    """Write the fixture's packed GDN rows in llama.cpp's merged layout."""
    reader = gguf.GGUFReader(gguf_path)
    tensors_by_name = {
        tensor.name: (tensor.data, tensor.tensor_type) for tensor in reader.tensors
    }

    for layer_index in _QWEN35_GDN_LAYERS:
        layer_prefix = f"blk.{layer_index}."
        for merged_name, part_names in _QWEN35_MERGED_GDN_INPUTS.items():
            first_part_name, second_part_name = part_names
            first_rows, quantization_type = tensors_by_name.pop(
                layer_prefix + first_part_name
            )
            second_rows, _ = tensors_by_name.pop(layer_prefix + second_part_name)
            merged_rows = np.concatenate((first_rows, second_rows), axis=0)
            tensors_by_name[layer_prefix + merged_name] = (
                merged_rows,
                quantization_type,
            )

    merged_path = str(Path(gguf_path).with_name("merged.gguf"))
    architecture = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(merged_path, architecture)

    for tensor_name, (tensor_data, quantization_type) in tensors_by_name.items():
        writer.add_tensor(tensor_name, tensor_data, raw_dtype=quantization_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return merged_path


def _qwen35_mtp_block(bid: int, *, moe: bool = False) -> dict:
    """The MTP layer llama.cpp appends, as small plain tensors under real names."""
    ffn = (
        (
            "ffn_gate_inp",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
            "ffn_gate_inp_shexp",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        )
        if moe
        else ("ffn_gate", "ffn_up", "ffn_down")
    )
    kinds = (
        "attn_norm",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_q_norm",
        "attn_k_norm",
        "attn_output",
        "post_attention_norm",
        *ffn,
        "nextn.eh_proj",
        "nextn.enorm",
        "nextn.hnorm",
        "nextn.shared_head_norm",
    )
    return {f"blk.{bid}.{kind}.weight": ("f", (4,)) for kind in kinds}


def _qwen35_source_model(cfg_dir: str, hf: dict[str, np.ndarray]) -> nn.Module:
    """The dense mlx-lm model the fixture's GGUF was converted from."""
    model, _ = mlx_lm_utils.load_model(Path(cfg_dir), lazy=True, strict=False)
    params = [path for path, _ in tree_flatten(model.parameters())]
    model.load_weights(
        [(path, mx.array(hf[_qwen35_gguf_name(path)])) for path in params]
    )
    model.eval()
    return model


def _gguf_dense(gguf_path: str, name: str) -> np.ndarray:
    """A file tensor's values, dequantized by the gguf-py oracle."""
    tensor = next(t for t in gguf.GGUFReader(gguf_path).tensors if t.name == name)
    return gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32)


_HADAMARD_BLOCK = 64
_HADAMARD_TRANSFORM = "normalized-sylvester-walsh-hadamard"
_QWEN35_FOLDED_KINDS = frozenset(
    {
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_qkv.weight",
        "attn_gate.weight",
        "ssm_out.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    }
)


@dataclass(frozen=True)
class _HadamardFixture:
    folded_names: frozenset[str]
    signs_by_width: dict[int, np.ndarray]
    block_size: int
    sign_mode: str


def _hadamard_metadata(
    weight_names: list[str],
    widths: list[int],
    signs_by_width: dict[int, np.ndarray],
    *,
    block_size: int = _HADAMARD_BLOCK,
    sign_mode: str = "explicit-post",
    gdn_v_grouped: bool = False,
) -> dict:
    metadata: dict = {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": block_size,
        "prism.hadamard.transform": _HADAMARD_TRANSFORM,
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": sign_mode,
        "prism.hadamard.weight_names": weight_names,
        "prism.hadamard.gdn_v_grouped": gdn_v_grouped,
    }
    if sign_mode != "identity":
        metadata["prism.hadamard.sign_widths"] = widths
        metadata["prism.hadamard.sign_values"] = [
            int(v) for width in widths for v in signs_by_width[width]
        ]
    return metadata


def _block_hadamard(block: int) -> np.ndarray:
    index = np.arange(block, dtype=np.int64)
    parity = index[:, None] & index[None, :]
    bits = np.zeros_like(parity)
    while parity.any():
        bits += parity & 1
        parity >>= 1
    return (np.where(bits & 1, -1.0, 1.0) / math.sqrt(block)).astype(np.float32)


def _apply_hadamard(x: np.ndarray, block: int) -> np.ndarray:
    return (x.reshape(-1, block) @ _block_hadamard(block)).reshape(x.shape)


def _fold_hadamard_weight(
    weight: np.ndarray, block: int, signs: np.ndarray, sign_mode: str
) -> np.ndarray:
    y = weight.astype(np.float32)
    if sign_mode == "explicit":
        y = y * signs
    y = _apply_hadamard(y, block)
    if sign_mode == "explicit-post":
        y = y * signs
    return y


def _unfold_hadamard_weight(
    folded: np.ndarray, block: int, signs: np.ndarray, sign_mode: str
) -> np.ndarray:
    y = folded.astype(np.float32)
    if sign_mode == "explicit-post":
        y = y * signs
    y = _apply_hadamard(y, block)
    if sign_mode == "explicit":
        y = y * signs
    return y


def _v_head_perm(geometry: _GDNGeometry, width: int) -> np.ndarray:
    return _reorder_v_heads(
        np.arange(geometry.num_v_heads * width),
        0,
        geometry.num_k_heads,
        geometry.num_v_heads // geometry.num_k_heads,
        width,
    )


def _invert_qwen35_layout(
    kind: str,
    stored: np.ndarray,
    geometry: _GDNGeometry,
) -> np.ndarray:
    if geometry.num_k_heads == geometry.num_v_heads:
        return stored
    if kind == "attn_qkv.weight":
        qk_rows = 2 * geometry.num_k_heads * _QWEN35_TEXT_CONFIG["linear_key_head_dim"]
        out = stored.copy()
        perm = _v_head_perm(geometry, geometry.v_head_dim)
        out[qk_rows:][perm] = stored[qk_rows:]
        return out
    if kind == "attn_gate.weight":
        perm = _v_head_perm(geometry, geometry.v_head_dim)
        out = np.empty_like(stored)
        out[perm] = stored
        return out
    return stored


def _build_qwen35_hadamard_fixture(
    tmp_path: Path,
    geometry: _GDNGeometry,
    *,
    sign_mode: str = "explicit-post",
    block_size: int = _HADAMARD_BLOCK,
    folded_layers: tuple[int, ...] | None = None,
) -> tuple[str, str, dict[str, np.ndarray], _HadamardFixture]:
    base = tmp_path / "base"
    base.mkdir()
    _, cfg_dir, hf = _build_qwen35_fixture(base, geometry, tie=False, quant_type=QT.F32)
    folded_names = sorted(
        name
        for name in hf
        if name.startswith("blk.")
        and name.split(".", 2)[2] in _QWEN35_FOLDED_KINDS
        and (folded_layers is None or int(name.split(".")[1]) in folded_layers)
    )
    rng = np.random.default_rng(11)
    widths = sorted({int(hf[name].shape[1]) for name in folded_names})
    signs_by_width = {
        width: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=width)
        for width in widths
    }
    values = {}
    quant_overrides = {}
    for name, value in hf.items():
        stored_hf = value
        if name in folded_names:
            stored_hf = _fold_hadamard_weight(
                value, block_size, signs_by_width[value.shape[1]], sign_mode
            )
            quant_overrides[name] = QT.TQ1_0
        kind = _qwen35_kind(name)
        if name in folded_names and kind == "ssm_out.weight":
            values[name] = stored_hf
        else:
            values[name] = _qwen35_llama_cpp_tensor(kind, stored_hf, geometry)
    specs = {
        name: ("f" if _qwen35_kind(name) in _QWEN35_PLAIN_TENSORS else "q", v.shape)
        for name, v in values.items()
    }
    metadata = _hadamard_metadata(
        folded_names,
        widths,
        signs_by_width,
        block_size=block_size,
        sign_mode=sign_mode,
        # llama.cpp's converter sets the flag only when the head counts differ.
        gdn_v_grouped=geometry.num_k_heads != geometry.num_v_heads,
    )
    gguf_path = Path(cfg_dir) / "hadamard.gguf"
    _write_gguf(
        gguf_path,
        "qwen35",
        specs,
        quant_type=QT.F32,
        quant_overrides=quant_overrides,
        values=values,
        metadata=metadata,
    )
    info = _HadamardFixture(
        folded_names=frozenset(folded_names),
        signs_by_width=signs_by_width,
        block_size=block_size,
        sign_mode=sign_mode,
    )
    return str(gguf_path), cfg_dir, hf, info


def _qwen35_hadamard_reference_weights(
    gguf_path: str,
    hf: dict[str, np.ndarray],
    info: _HadamardFixture,
    geometry: _GDNGeometry,
) -> dict[str, np.ndarray]:
    hf_ref = {}
    for name, value in hf.items():
        if name not in info.folded_names:
            hf_ref[name] = value
            continue
        stored = _gguf_dense(gguf_path, name)
        hf_layout = _invert_qwen35_layout(_qwen35_kind(name), stored, geometry)
        hf_ref[name] = _unfold_hadamard_weight(
            hf_layout,
            info.block_size,
            info.signs_by_width[value.shape[1]],
            info.sign_mode,
        )
    return hf_ref


def _packed_arrays(qt: GGUFMLXQuantizedTensor | GGUFRawBlockTensor) -> list:
    if isinstance(qt, GGUFRawBlockTensor):
        return [qt.qweight]
    return [qt.qweight, qt.scales, qt.biases]


def _gdn(model: nn.Module, layer: int) -> nn.Module:
    return getattr(model, "language_model", model).layers[layer].linear_attn


@pytest.mark.parametrize(
    ("geometry", "moe", "drop_unit_dims"),
    [
        pytest.param(_GDN_R1, False, False, id="r1"),
        pytest.param(_GDN_R2, False, False, id="r2"),
        pytest.param(_GDN_R3, False, False, id="r3"),
        pytest.param(_GDN_R2, True, True, id="moe-llama_quantize"),
        pytest.param(_GDN_R2, True, False, id="moe-convert_hf_to_gguf"),
    ],
)
def test_qwen35_loads_the_model_it_was_converted_from(
    tmp_path, geometry, moe, drop_unit_dims
):
    # A plain file loads back to the exact source model, whatever the V-head ratio.
    gguf_path, cfg_dir, hf = _build_qwen35_fixture(
        tmp_path,
        geometry,
        tie=False,
        quant_type=QT.F32,
        moe=moe,
        drop_unit_dims=drop_unit_dims,
    )
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(_qwen35_source_model(cfg_dir, hf)(tokens))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-6
    )


@pytest.mark.parametrize(
    "geometry", [pytest.param(_GDN_R2, id="r2"), pytest.param(_GDN_R3, id="r3")]
)
@pytest.mark.parametrize("quant_type", [QT.Q8_0, QT.Q6_K], ids=["affine", "raw_block"])
def test_qwen35_quantized_v_head_rows_are_untiled(tmp_path, quant_type, geometry):
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, geometry, quant_type=quant_type
    )
    projections = {
        "attn_qkv.weight": "in_proj_qkv",
        "attn_gate.weight": "in_proj_z",
        "ssm_alpha.weight": "in_proj_a",
        "ssm_beta.weight": "in_proj_b",
    }
    raw = {
        (i, kind): _file_quant_tensor(gguf_path, f"blk.{i}.{kind}")
        for i in _QWEN35_GDN_LAYERS
        for kind in projections
    }
    expected = {
        key: qt.permute_rows(mx.array(_hf_order_index(key[1], geometry)))
        for key, qt in raw.items()
    }

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    for (i, kind), raw_qt in raw.items():
        got = getattr(_gdn(model, i), projections[kind]).tensor
        pairs = zip(
            _packed_arrays(got), _packed_arrays(expected[(i, kind)]), strict=True
        )
        assert all(bool(mx.array_equal(a, b).item()) for a, b in pairs), (i, kind)
        assert not bool(mx.array_equal(got.qweight, raw_qt.qweight).item()), (i, kind)


@pytest.mark.parametrize(
    "quant_type", [QT.F32, QT.Q8_0, QT.Q6_K], ids=["plain", "affine", "raw_block"]
)
def test_qwen35_merged_gdn_inputs_load_like_the_unmerged_file(tmp_path, quant_type):
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R2, quant_type=quant_type
    )
    merged_path = _merge_gdn_input_rows(gguf_path)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])

    unmerged = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    merged = GGUFModelLoader(
        merged_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    np.testing.assert_array_equal(np.array(merged(tokens)), np.array(unmerged(tokens)))


@pytest.mark.parametrize(
    "geometry", [pytest.param(_GDN_R2, id="r2"), pytest.param(_GDN_R3, id="r3")]
)
@pytest.mark.parametrize(
    "ssm_out_type", [QT.Q8_0, QT.Q6_K], ids=["affine", "raw_block"]
)
def test_qwen35_ssm_out_reads_hf_order_columns(tmp_path, ssm_out_type, geometry):
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path,
        geometry,
        quant_overrides={
            f"blk.{i}.ssm_out.weight": ssm_out_type for i in _QWEN35_GDN_LAYERS
        },
    )
    columns = _hf_order_index("ssm_out.weight", geometry)
    width = geometry.num_v_heads * geometry.v_head_dim
    # The GDN runtime calls out_proj on (1, tokens, value_dim).
    x = np.random.default_rng(1).standard_normal((1, 3, width)).astype(np.float32)
    stored = {
        i: _gguf_dense(gguf_path, f"blk.{i}.ssm_out.weight") for i in _QWEN35_GDN_LAYERS
    }
    expected = {i: x @ w[:, columns].T for i, w in stored.items()}
    untransformed = {i: x @ w.T for i, w in stored.items()}

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    out = {i: np.array(_gdn(model, i).out_proj(mx.array(x))) for i in stored}

    for i in stored:
        atol = float(np.abs(expected[i]).max()) * 4e-5
        np.testing.assert_allclose(out[i], expected[i], rtol=0, atol=atol)
        assert not np.allclose(out[i], untransformed[i], rtol=0, atol=atol)


@pytest.mark.parametrize("geometry", [_GDN_R1, _GDN_R2], ids=["r1", "r2"])
def test_qwen35_hadamard_tq1_0_matches_unfolded_source(tmp_path, geometry):
    gguf_path, cfg_dir, hf, info = _build_qwen35_hadamard_fixture(tmp_path, geometry)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    hf_ref = _qwen35_hadamard_reference_weights(gguf_path, hf, info, geometry)
    expected = np.array(_qwen35_source_model(cfg_dir, hf_ref)(tokens))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    assert isinstance(_gdn(model, 0).out_proj.tensor, GGUFHadamardTensor)
    atol = float(np.abs(expected).max()) * 1e-4
    np.testing.assert_allclose(logits, expected, rtol=0, atol=atol)


def test_qwen35_hadamard_rejects_tiled_folded_ssm_out(tmp_path):
    metadata = _hadamard_metadata(
        ["blk.0.ssm_out.weight"],
        [256],
        {256: np.ones(256, dtype=np.float32)},
        gdn_v_grouped=False,
    )
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(tmp_path, _GDN_R2, metadata=metadata)

    with pytest.raises(GGUFLoadError, match="requires prism.hadamard.gdn_v_grouped"):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


def test_qwen35_hadamard_keeps_tiled_order_for_unfolded_gdn_output(tmp_path):
    # A folded ssm_out is stored in grouped order; an unfolded ssm_out layer still
    # needs llama.cpp's tiled V-head order undone.
    gguf_path, cfg_dir, hf, info = _build_qwen35_hadamard_fixture(
        tmp_path, _GDN_R2, folded_layers=(_QWEN35_GDN_LAYERS[0],)
    )
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    hf_ref = _qwen35_hadamard_reference_weights(gguf_path, hf, info, _GDN_R2)
    expected = np.array(_qwen35_source_model(cfg_dir, hf_ref)(tokens))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    folded_layer, unfolded_layer = _QWEN35_GDN_LAYERS
    assert isinstance(_gdn(model, folded_layer).out_proj.tensor, GGUFHadamardTensor)
    np.testing.assert_array_equal(
        np.array(_gdn(model, unfolded_layer).out_proj.weight),
        hf[f"blk.{unfolded_layer}.ssm_out.weight"],
    )
    atol = float(np.abs(expected).max()) * 1e-4
    np.testing.assert_allclose(logits, expected, rtol=0, atol=atol)


def test_qwen35_hadamard_rejects_missing_folded_weight(tmp_path):
    metadata = _hadamard_metadata(
        ["blk.0.missing.weight"],
        [256],
        {256: np.ones(256, dtype=np.float32)},
        gdn_v_grouped=False,
    )
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(tmp_path, _GDN_R1, metadata=metadata)

    with pytest.raises(GGUFLoadError, match="prism.hadamard weight not found"):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


def test_qwen35_hadamard_rejects_plain_folded_weight(tmp_path):
    metadata = _hadamard_metadata(
        ["blk.0.attn_norm.weight"],
        [256],
        {256: np.ones(256, dtype=np.float32)},
        gdn_v_grouped=False,
    )
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(tmp_path, _GDN_R1, metadata=metadata)

    with pytest.raises(GGUFLoadError, match="must be a quantized nn.Linear"):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


@pytest.mark.parametrize(
    ("tie", "output_kind", "has_lm_head"),
    [
        pytest.param(True, None, False, id="text-tie-true"),
        pytest.param(True, "q", True, id="text-tie-true-with-output"),
        pytest.param(True, "tq2_0", False, id="text-tie-true-unsupported-output"),
        pytest.param(False, "q", True, id="text-tie-false"),
        pytest.param(False, "tq2_0", False, id="text-tie-false-unsupported-output"),
        pytest.param(None, "q", True, id="text-tie-omitted"),
    ],
)
def test_qwen35_tie_flag_resolves_on_text_model(
    tmp_path, tie, output_kind, has_lm_head
):
    # A tied text config reads the embedding unless the file carries its own
    # output.weight, which the logits then use, as llama.cpp does.
    text = _QWEN35_TEXT_CONFIG
    output = {"output.weight": (output_kind, (text["vocab_size"], text["hidden_size"]))}
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R1, tie=tie, inject=output if output_kind else None
    )

    loader = GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32)
    if tie is False and output_kind == "tq2_0":
        with pytest.raises(
            GGUFLoadError, match="Unsupported qtype TQ2_0 .*output.weight"
        ):
            loader.load()
        return
    model = loader.load()

    text_model = getattr(model, "language_model", model)
    assert isinstance(text_model.get("lm_head"), GGUFLinear) is has_lm_head


@pytest.mark.parametrize(
    ("kind", "source_shape"),
    [("ssm_dt.bias", (16,)), ("ssm_conv1d.weight", (1024, 4))],
    ids=["ssm_dt", "ssm_conv1d"],
)
def test_qwen35_rejects_oversized_source_before_transform(tmp_path, kind, source_shape):
    # Twice the r2 rows: a reorder gather would mask the extra rows.
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R2, inject={f"blk.0.{kind}": ("f", source_shape)}
    )

    with pytest.raises(
        GGUFLoadError, match=rf"'blk\.0\.{kind}' shape \({source_shape[0]},"
    ):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


def test_qwen35_rejects_oversized_merged_tensor_before_unmerge(tmp_path):
    # A row slice would drop the extra rows, so the merged shape is checked first.
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R2, inject={"blk.0.attn_gate.weight": ("q", (512, 256))}
    )
    merged_path = _merge_gdn_input_rows(gguf_path)

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(merged_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert str(excinfo.value) == (
        "GGUF tensor 'blk.0.attn_qkv_gate.weight' shape (1024, 256) != expected "
        "(768, 256), the rows of 'blk.0.attn_qkv.weight' (512) + "
        "'blk.0.attn_gate.weight' (256)."
    )


def test_qwen35_rejects_part_stored_beside_its_merged_tensor(tmp_path):
    # Otherwise whichever copy comes later in the file would win.
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R2, inject={"blk.0.attn_qkv_gate.weight": ("q", (768, 256))}
    )

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert str(excinfo.value) == (
        "GGUF tensor 'blk.0.attn_qkv.weight' is stored both on its own and merged "
        "into 'blk.0.attn_qkv_gate.weight'."
    )


def test_qwen35_rejects_quantized_ssm_a(tmp_path):
    # ssm_a has no .weight suffix, so it must be plain like a bias.
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R1, inject={"blk.0.ssm_a": ("q", (32,))}
    )

    with pytest.raises(GGUFLoadError, match="Unsupported qtype Q8_0 on 'blk.0.ssm_a'"):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


@pytest.mark.parametrize(
    "moe_tensor", ["blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight"]
)
def test_qwen35_rejects_out_of_scope_moe_tensor(tmp_path, moe_tensor):
    # qwen35 admits only its own fused-QKV and SSM substrings, not qwen35moe's.
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path, _GDN_R1, inject={moe_tensor: ("f", (2, 256))}
    )

    with pytest.raises(GGUFLoadError, match=f"Out-of-scope GGUF tensor '{moe_tensor}'"):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen35_mtp_gguf_skips_appended_block_and_preserves_base_logits(tmp_path, moe):
    num_layers = _QWEN35_TEXT_CONFIG["num_hidden_layers"]
    gguf_path, cfg_dir, hf = _build_qwen35_fixture(
        tmp_path,
        _GDN_R1,
        tie=False,
        quant_type=QT.F32,
        inject=_qwen35_mtp_block(num_layers, moe=moe),
        nextn_predict_layers=1,
        moe=moe,
    )
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(_qwen35_source_model(cfg_dir, hf)(tokens))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-6
    )


def test_qwen35moe_rejects_fused_gate_up_experts(tmp_path):
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path,
        _GDN_R1,
        moe=True,
        inject={"blk.0.ffn_gate_up_exps.weight": ("f", (2, 256))},
    )

    with pytest.raises(
        GGUFLoadError, match="Out-of-scope GGUF tensor 'blk.0.ffn_gate_up_exps.weight'"
    ):
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()


def test_qwen35moe_rejects_wrong_shape_shared_expert_gate(tmp_path):
    gguf_path, cfg_dir, _ = _build_qwen35_fixture(
        tmp_path,
        _GDN_R2,
        moe=True,
        inject={"blk.0.ffn_gate_inp_shexp.weight": ("f", (2, 128))},
    )

    with pytest.raises(GGUFLoadError) as excinfo:
        GGUFModelLoader(gguf_path, config_dir=cfg_dir, target_dtype=mx.float32).load()

    assert str(excinfo.value) == (
        "GGUF tensor 'blk.0.ffn_gate_inp_shexp.weight' shape (2, 128) != expected "
        "(256,) or (1, 256) for model 'model.layers.0.mlp.shared_expert_gate.weight'."
    )


def test_qwen35_a_log_keeps_float32_under_bfloat16(tmp_path):
    gguf_path, cfg_dir, hf = _build_qwen35_fixture(tmp_path, _GDN_R1)

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.bfloat16
    ).load()

    for i in _QWEN35_GDN_LAYERS:
        a_log = _gdn(model, i).A_log
        assert a_log.dtype == mx.float32
        np.testing.assert_allclose(
            np.array(a_log), hf[f"blk.{i}.ssm_a"], rtol=1e-6, atol=0
        )
        assert _gdn(model, i).dt_bias.dtype == mx.bfloat16


# Two layers with sliding_window_pattern 2: layer 0 slides, layer 1 is global.
_GEMMA3_TEXT_CONFIG = {
    "model_type": "gemma3_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "query_pre_attn_scalar": 16,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "sliding_window": 4,
    "sliding_window_pattern": 2,
    "max_position_embeddings": 512,
}

# GGUF tensor (after ``blk.N.``) -> mlx-lm parameter (after ``layers.N.``).
_GEMMA_LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "inp_gate.weight": "per_layer_input_gate.weight",
    "proj.weight": "per_layer_projection.weight",
    "post_norm.weight": "post_per_layer_input_norm.weight",
    "layer_output_scale.weight": "layer_scalar",
}
# Gemma 3 ties its head, so llama.cpp writes no output.weight.
_GEMMA_GLOBAL_TENSORS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
    "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight",
}
_GEMMA_LIVE_TO_GGUF_LAYER = {live: kind for kind, live in _GEMMA_LAYER_TENSORS.items()}
_GEMMA_LIVE_TO_GGUF_GLOBAL = {
    live: name for name, live in _GEMMA_GLOBAL_TENSORS.items()
}


def _gguf_name(
    param_path: str, layer_names: dict[str, str], global_names: dict[str, str]
) -> str:
    """Live parameter path -> the GGUF tensor llama.cpp writes for it."""
    if not param_path.startswith("model.layers."):
        return global_names[param_path]
    _, _, layer, leaf = param_path.split(".", 3)
    return f"blk.{layer}.{layer_names[leaf]}"


def _gemma_gguf_name(param_path: str) -> str:
    return _gguf_name(param_path, _GEMMA_LIVE_TO_GGUF_LAYER, _GEMMA_LIVE_TO_GGUF_GLOBAL)


def _build_gemma3_fixture(
    tmp_path: Path, *, quant_type
) -> tuple[str, str, dict[str, np.ndarray]]:
    """Write a tiny Gemma 3 text config and the GGUF llama.cpp converts it to.

    llama.cpp stores every ``*norm.weight`` as ``1 + weight`` in F32. Returns
    ``(gguf_path, config_dir, hf)``; ``hf`` maps each GGUF name to its source value.
    """
    (tmp_path / "config.json").write_text(json.dumps(_GEMMA3_TEXT_CONFIG))
    skeleton, _ = mlx_lm_utils.load_model(tmp_path, lazy=True, strict=False)
    rng = np.random.default_rng(0)
    hf = {}
    for path, param in tree_flatten(skeleton.parameters()):
        shape = tuple(param.shape)
        value = rng.standard_normal(shape)
        if path.endswith("norm.weight"):
            value = 0.1 * value  # Gemma norms scale by 1 + weight
        elif len(shape) > 1 and "embed_tokens" not in path:
            value = value / np.sqrt(shape[1])
        hf[_gemma_gguf_name(path)] = value.astype(np.float32)
    values = {
        name: value + 1 if name.endswith("norm.weight") else value
        for name, value in hf.items()
    }
    specs = {
        name: ("f" if name.endswith("norm.weight") else "q", value.shape)
        for name, value in values.items()
    }
    gguf_path = tmp_path / "gemma3.gguf"
    _write_gguf(gguf_path, "gemma3", specs, quant_type=quant_type, values=values)
    return str(gguf_path), str(tmp_path), hf


def _gemma3_source_model(cfg_dir: str, hf: dict[str, np.ndarray]) -> nn.Module:
    """The dense mlx-lm model the fixture's GGUF was converted from."""
    model, _ = mlx_lm_utils.load_model(Path(cfg_dir), lazy=True, strict=False)
    params = [path for path, _ in tree_flatten(model.parameters())]
    model.load_weights(
        [(path, mx.array(hf[_gemma_gguf_name(path)])) for path in params]
    )
    model.eval()
    return model


def test_gemma3_loads_the_model_it_was_converted_from(tmp_path):
    # Every norm, the final one included, drops llama.cpp's +1 and the text
    # config pairs with the gemma3 arch, so a plain file loads back exactly.
    gguf_path, cfg_dir, hf = _build_gemma3_fixture(tmp_path, quant_type=QT.F32)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(_gemma3_source_model(cfg_dir, hf)(tokens))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-6
    )


def test_gemma3_multimodal_config_loads_trimmed_vocab(tmp_path):
    # 4B+ ship a Gemma3ForConditionalGeneration config whose vocab_size counts
    # 64 rows past the tokenizer; llama.cpp trims token_embd to the tokenizer.
    # Like the real configs, it has no top-level vocab_size, so mlx-lm's
    # default (262208) overrides the text one.
    gguf_path, cfg_dir, hf = _build_gemma3_fixture(tmp_path, quant_type=QT.F32)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(_gemma3_source_model(cfg_dir, hf)(tokens))
    padded_vocab = _GEMMA3_TEXT_CONFIG["vocab_size"] + 64
    multimodal = {
        "model_type": "gemma3",
        "architectures": ["Gemma3ForConditionalGeneration"],
        "text_config": {**_GEMMA3_TEXT_CONFIG, "vocab_size": padded_vocab},
    }
    (tmp_path / "config.json").write_text(json.dumps(multimodal))

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()
    logits = np.array(model(tokens))

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-6
    )


def test_gemma3_quantized_file_loads_source_norms(tmp_path):
    # llama.cpp's exports keep the shifted norms plain next to quantized weights.
    gguf_path, cfg_dir, hf = _build_gemma3_fixture(tmp_path, quant_type=QT.Q8_0)

    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=mx.float32
    ).load()

    norms = [
        (path, value)
        for path, value in tree_flatten(model.parameters())
        if path.endswith("norm.weight")
    ]
    assert len(norms) == 1 + 6 * _GEMMA3_TEXT_CONFIG["num_hidden_layers"]
    for path, value in norms:
        np.testing.assert_allclose(
            np.array(value), hf[_gemma_gguf_name(path)], rtol=0, atol=1e-6
        )


@pytest.mark.parametrize(
    ("config", "arch", "expected"),
    [
        pytest.param(
            {"model_type": "gemma3_text"},
            "gemma3",
            {"vocab_size": 256},
            id="gemma3-text",
        ),
        pytest.param(
            {"model_type": "gemma3", "text_config": {"vocab_size": 262208}},
            "gemma3",
            {"vocab_size": 256, "text_config": {"vocab_size": 256}},
            id="gemma3-multimodal",
        ),
        pytest.param({"model_type": "qwen3"}, "qwen3", {}, id="untrimmed"),
    ],
)
def test_vocab_overrides_follow_the_file_and_config_shape(config, arch, expected):
    # A text_config is only set where the config has one: adding it to a
    # text-only config would plant a bogus attribute on the HF config.
    assert (
        GGUFModelAdapter.vocab_overrides(config, arch=arch, embedding_rows=256)
        == expected
    )


@pytest.mark.parametrize("cut", [4, 109, 200])
def test_truncated_header_raises_gguf_load_error(tmp_path, cut):
    """A file cut inside the header must fail as GGUFLoadError, not IndexError.

    gguf-py indexes an empty array when the tensor-info section is short; the
    loader contract promises GGUFLoadError for every unreadable file.
    """
    gguf_path, cfg_dir = _build_dense_fixture(tmp_path, "qwen3", has_qk_norm=True)
    data = Path(gguf_path).read_bytes()
    assert cut < len(data)
    truncated = tmp_path / "truncated.gguf"
    truncated.write_bytes(data[:cut])

    with pytest.raises(GGUFLoadError, match="Could not read GGUF file"):
        GGUFModelLoader(truncated, config_dir=cfg_dir, target_dtype=mx.float32).load()


_GEMMA4_KV_WEIGHTS = ("attn_k.weight", "attn_v.weight", "attn_k_norm.weight")


# Two layers in Glimmer's [local, local, local, global] pattern, nested like
# Meta's official composite checkpoints.
_MUSE_GLIMMER_TEXT_CONFIG = {
    "model_type": "muse_glimmer_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "post_norm_eps": 1e-8,
    "sliding_window": 4,
    "qk_scale_factor": 3.87,
    "tie_word_embeddings": False,
    "max_position_embeddings": 512,
    "layer_types": ["sliding_attention", "full_attention"],
    "layer_rope_theta": [500000.0, 0.0],
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
}

# Glimmer's language model shares Gemma's parameter names, which llama.cpp writes
# under the same GGUF names, plus an attention output gate and an untied head.
_MUSE_GLIMMER_LIVE_TO_GGUF_LAYER = {
    **_GEMMA_LIVE_TO_GGUF_LAYER,
    "self_attn.gate_proj.weight": "attn_gate.weight",
}
_MUSE_GLIMMER_LIVE_TO_GGUF_GLOBAL = {
    **_GEMMA_LIVE_TO_GGUF_GLOBAL,
    "lm_head.weight": "output.weight",
}
# llama.cpp's conversion/muse_glimmer.py adds 1 to the four centered norms.
_MUSE_GLIMMER_SHIFTED_NORMS = (
    "attn_norm.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "post_ffw_norm.weight",
)


def _muse_glimmer_rope_gguf_layout(tensor: np.ndarray, n_heads: int) -> np.ndarray:
    """HF half-split rows -> llama.cpp's interleaved RoPE layout."""
    out_features, in_features = tensor.shape
    return (
        tensor.reshape(n_heads, 2, out_features // n_heads // 2, in_features)
        .transpose(0, 2, 1, 3)
        .reshape(out_features, in_features)
    )


def _build_muse_glimmer_fixture(tmp_path: Path) -> tuple[str, nn.Module]:
    """Write a tiny Muse Glimmer config and the GGUF llama.cpp converts it to.

    Returns the GGUF path and the language model it was converted from.
    """
    text_config = _MUSE_GLIMMER_TEXT_CONFIG
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": text_config,
        "vision_config": {"model_type": "muse_glimmer_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    source = MuseGlimmerLanguageModel(MuseGlimmerTextConfig.from_dict(text_config))
    rng = np.random.default_rng(0)
    live: dict[str, np.ndarray] = {}
    for path, param in tree_flatten(source.parameters()):
        shape = tuple(param.shape)
        value = rng.standard_normal(shape).astype(np.float32)
        if path.endswith("norm.weight"):
            value = 0.1 * value  # Glimmer norms scale by 1 + weight
        elif len(shape) > 1:
            value = value / np.sqrt(shape[1])
        live[path] = value
    source.load_weights([(path, mx.array(value)) for path, value in live.items()])
    source.eval()

    values: dict[str, np.ndarray] = {}
    for path, value in live.items():
        name = _gguf_name(
            path, _MUSE_GLIMMER_LIVE_TO_GGUF_LAYER, _MUSE_GLIMMER_LIVE_TO_GGUF_GLOBAL
        )
        if name.endswith(".attn_q.weight"):
            value = _muse_glimmer_rope_gguf_layout(
                value, text_config["num_attention_heads"]
            )
        elif name.endswith(".attn_k.weight"):
            value = _muse_glimmer_rope_gguf_layout(
                value, text_config["num_key_value_heads"]
            )
        if any(name.endswith(f".{norm}") for norm in _MUSE_GLIMMER_SHIFTED_NORMS):
            value = value + 1
        values[name] = value.astype(np.float32)
    head_dim = text_config["head_dim"]
    for layer in range(text_config["num_hidden_layers"]):
        # llama.cpp synthesizes QK-norm weights absorbing qk_scale_factor.
        values[f"blk.{layer}.attn_q_norm.weight"] = np.full(
            (head_dim,), text_config["qk_scale_factor"], dtype=np.float32
        )
        values[f"blk.{layer}.attn_k_norm.weight"] = np.ones(
            (head_dim,), dtype=np.float32
        )

    specs = {
        name: ("f" if name.endswith("norm.weight") else "q", value.shape)
        for name, value in values.items()
    }
    gguf_path = tmp_path / "muse-glimmer.gguf"
    _write_gguf(gguf_path, "muse-glimmer", specs, quant_type=QT.F32, values=values)
    return str(gguf_path), source


def test_muse_glimmer_loads_the_model_it_was_converted_from(tmp_path):
    # llama.cpp un-permutes Q/K into the interleaved RoPE layout, adds 1 to the
    # four centered layer norms and synthesizes QK-norm weights; the loader must
    # invert the layout and norm shifts and skip the synthetic QK-norm tensors.
    gguf_path, source = _build_muse_glimmer_fixture(tmp_path)
    names = {tensor.name for tensor in gguf.GGUFReader(gguf_path).tensors}
    assert {"blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"} <= names
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(source(tokens).logits)

    model = GGUFModelLoader(
        gguf_path, config_dir=tmp_path, target_dtype=mx.float32, use_mlx_vlm=True
    ).load()
    logits = np.array(model.language_model(tokens).logits)

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-5
    )


@pytest.fixture
def gemma4_args() -> gemma4_text.ModelArgs:
    return gemma4_text.ModelArgs(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        head_dim=64,
        global_head_dim=128,
        vocab_size=256,
        vocab_size_per_layer_input=256,
        hidden_size_per_layer_input=16,
        num_kv_shared_layers=2,
        sliding_window_pattern=2,
        sliding_window=4,
    )


def test_gemma4_adapter_preserves_owning_kv_and_skips_shared_weights(gemma4_args):
    for model_type in ("gemma4", "gemma4_text", "gemma4_unified"):
        assert (
            GGUFModelAdapter.resolve_arch(
                gguf_arch="gemma4",
                config_model_type=model_type,
            )
            == "gemma4"
        )

    mapping_options = {
        "gguf": gguf,
        "arch": "gemma4",
        "num_hidden_layers": gemma4_args.num_hidden_layers,
        "nextn_predict_layers": 0,
    }
    adapter = GGUFModelAdapter.from_model(
        gemma4_text.Model(gemma4_args), **mapping_options
    )
    for tensor in _GEMMA4_KV_WEIGHTS:
        assert (
            adapter.translate(f"blk.0.{tensor}")
            == f"model.layers.0.{_GEMMA_LAYER_TENSORS[tensor]}"
        )
        assert adapter.translate(f"blk.3.{tensor}") is None

    # A full K=V layer owns KV. An unexpected V tensor stays an error.
    k_eq_v = replace(gemma4_args, attention_k_eq_v=True, num_kv_shared_layers=0)
    adapter = GGUFModelAdapter.from_model(gemma4_text.Model(k_eq_v), **mapping_options)
    assert (
        adapter.translate("blk.1.attn_k.weight")
        == "model.layers.1.self_attn.k_proj.weight"
    )
    with pytest.raises(
        GGUFLoadError, match=r"Unmapped GGUF tensor 'blk\.1\.attn_v\.weight'"
    ):
        adapter.translate("blk.1.attn_v.weight")

    for tensor in ("blk.0.ffn_gate_inp.weight", "blk.0.ffn_down_exps.weight"):
        assert GGUFModelAdapter.is_out_of_scope_tensor(tensor, "gemma4")


def test_gemma4_loader_round_trip_with_dead_kv_shared_tensors(tmp_path, gemma4_args):
    config = asdict(gemma4_args)
    (tmp_path / "config.json").write_text(json.dumps(config))
    source = gemma4_text.Model(gemma4_args)
    rng = np.random.default_rng(0)
    source_weights = []
    gguf_weights = {}
    for path, param in tree_flatten(source.parameters()):
        value = rng.standard_normal(param.shape, dtype=np.float32) * 0.25
        if path.endswith("norm.weight"):
            value += 1
        source_weights.append((path, mx.array(value)))
        gguf_weights[_gemma_gguf_name(path)] = value
    source.load_weights(source_weights)

    gguf_path = tmp_path / "gemma4.gguf"
    _write_gguf(
        gguf_path,
        "gemma4",
        {name: ("f", weight.shape) for name, weight in gguf_weights.items()},
        values=gguf_weights,
        inject={
            "rope_freqs.weight": ("f", (gemma4_args.global_head_dim // 2,)),
            **{
                f"blk.2.{name}": ("f", gguf_weights[f"blk.0.{name}"].shape)
                for name in _GEMMA4_KV_WEIGHTS
            },
        },
    )

    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(source(tokens))
    loaded = GGUFModelLoader(
        gguf_path, config_dir=tmp_path, target_dtype=mx.float32
    ).load()
    np.testing.assert_allclose(
        np.array(loaded(tokens)),
        expected,
        rtol=0,
        atol=float(np.abs(expected).max()) * 1e-6,
    )


# Layers 1 and 5 attend globally with static k/v kernels. Layers 2-5 loop twice,
# so the second pass reads messages from two blocks.
_INKLING2_TEXT_CONFIG = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 64,
    "num_hidden_layers": 6,
    "vocab_size": 64,
    "unpadded_vocab_size": 60,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 16,
    "d_rel": 4,
    "rel_extent": 16,
    "sliding_window_size": 4,
    "local_layer_ids": [0, 2, 3, 4],
    "log_scaling_n_floor": 4,
    "n_layers_per_attn_res_block": 2,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "intermediate_size": 32,
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 2, "gate_rank": 8},
}

# mlx-vlm parameter (after ``model.layers.N.``) -> the tensor llama.cpp writes
# for it (after ``blk.N.``); the short-conv and the static k/v kernels both
# convert to ``*_conv``.
_INKLING2_LIVE_TO_GGUF_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "q_input_layernorm.weight": "attn_q_inp_norm.weight",
    "k_input_layernorm.weight": "attn_k_inp_norm.weight",
    "v_input_layernorm.weight": "attn_v_inp_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "attention_input.query": "attn_res_query.weight",
    "mlp_input.query": "ffn_res_query.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "self_attn.r_proj.weight": "attn_rel.weight",
    "self_attn.sink_proj.weight": "attn_sink_proj.weight",
    "self_attn.q_scale": "attn_q_clip.weight",
    "self_attn.rel_scale": "attn_rel_clip.weight",
    "self_attn.rel_proj": "attn_rel_bias.weight",
    "self_attn.k_sconv.conv.weight": "attn_k_conv.weight",
    "self_attn.k_sconv.static_weight": "attn_k_conv.weight",
    "self_attn.k_sconv.weight_proj.weight": "attn_k_conv_proj.weight",
    "self_attn.v_sconv.conv.weight": "attn_v_conv.weight",
    "self_attn.v_sconv.static_weight": "attn_v_conv.weight",
    "self_attn.v_sconv.weight_proj.weight": "attn_v_conv_proj.weight",
    "attn_sconv.conv.weight": "attn_post_conv.weight",
    "mlp_sconv.conv.weight": "ffn_post_conv.weight",
    "mlp.gate_weight": "ffn_gate_inp.weight",
    "mlp.e_score_correction_bias": "exp_probs_b.bias",
    "mlp.switch_mlp.down_proj.weight": "ffn_down_exps.weight",
    "controllers.attn.down_weight": "loop_q_ctrl_down.weight",
    "controllers.attn.gain_weight": "loop_q_ctrl_gain.weight",
    "controllers.attn.forget_weight": "loop_q_ctrl_forget.weight",
    "controllers.k.down_weight": "loop_k_ctrl_down.weight",
    "controllers.k.gain_weight": "loop_k_ctrl_gain.weight",
    "controllers.k.forget_weight": "loop_k_ctrl_forget.weight",
    "controllers.v.down_weight": "loop_v_ctrl_down.weight",
    "controllers.v.gain_weight": "loop_v_ctrl_gain.weight",
    "controllers.v.forget_weight": "loop_v_ctrl_forget.weight",
    "controllers.mlp.down_weight": "loop_ffn_ctrl_down.weight",
    "controllers.mlp.gain_weight": "loop_ffn_ctrl_gain.weight",
    "controllers.mlp.forget_weight": "loop_ffn_ctrl_forget.weight",
}
_INKLING2_LIVE_TO_GGUF_GLOBAL = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.embed_norm.weight": "token_embd_norm.weight",
    "model.norm.weight": "output_norm.weight",
    "model.final_input.query": "output_res_query.weight",
    "lm_head.weight": "output.weight",
}
# The tensors a Q8_0 file quantizes, all of them module weights; the rest stay F32.
_INKLING2_Q8_0_TENSORS = frozenset(
    {
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_gate.weight",
        "attn_rel.weight",
        "attn_sink_proj.weight",
        "attn_k_conv_proj.weight",
        "attn_v_conv_proj.weight",
        "ffn_gate_up_exps.weight",
        "ffn_down_exps.weight",
        "token_embd.weight",
        "output.weight",
    }
)


def _q8_0_exact(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    """Values Q8_0 stores exactly: each 32-wide block spans codes up to 127."""
    codes = rng.integers(-127, 128, size=shape)
    codes[..., ::32] = 127
    return (codes / 512).astype(np.float32)


def _inkling2_llama_cpp_tensors(params: dict[str, np.ndarray]) -> dict:
    """What llama.cpp's Inkling 2 converter writes for mlx-vlm's parameters."""
    params = dict(params)
    core_start = _INKLING2_TEXT_CONFIG["loop_config"]["core_start"]
    tensors = {}

    for offset, queries in enumerate(params.pop("model.message_queries")):
        tensors[f"blk.{core_start + offset}.loop_msg_query.weight"] = queries
    for layer_index in range(_INKLING2_TEXT_CONFIG["num_hidden_layers"]):
        experts = f"model.layers.{layer_index}.mlp.switch_mlp"
        gate_rows = params.pop(f"{experts}.gate_proj.weight")
        up_rows = params.pop(f"{experts}.up_proj.weight")
        tensors[f"blk.{layer_index}.ffn_gate_up_exps.weight"] = np.concatenate(
            (gate_rows, up_rows), axis=1
        )

    for path, value in params.items():
        if path in _INKLING2_LIVE_TO_GGUF_GLOBAL:
            tensors[_INKLING2_LIVE_TO_GGUF_GLOBAL[path]] = value
            continue
        _, _, layer_index, leaf = path.split(".", 3)
        if leaf.endswith("conv.weight"):
            value = value[..., 0]
        elif leaf.endswith("static_weight"):
            value = value[::-1].T
        elif leaf == "self_attn.rel_proj":
            value = value.T
        tensors[f"blk.{layer_index}.{_INKLING2_LIVE_TO_GGUF_LAYER[leaf]}"] = value
    return tensors


def _build_inkling2_fixture(
    tmp_path: Path,
    *,
    quant_type=QT.F32,
    quant_overrides: dict[str, QT] | None = None,
) -> tuple[str, Inkling2LanguageModel]:
    """Write a tiny Inkling 2 Mini GGUF; return it and the model it came from.

    Module weights take values Q8_0 stores exactly, so a Q8_0 file loads the
    same model.
    """
    config = {"model_type": "inkling2_loop", "text_config": _INKLING2_TEXT_CONFIG}
    (tmp_path / "config.json").write_text(json.dumps(config))
    source = Inkling2LanguageModel(Inkling2TextConfig.from_dict(_INKLING2_TEXT_CONFIG))
    module_weights = {
        f"{path}.weight"
        for path, module in source.named_modules()
        if isinstance(module, (nn.Linear, nn.Embedding, VLMSwitchLinear))
    }
    rng = np.random.default_rng(0)
    params = {}
    for path, param in tree_flatten(source.parameters()):
        if path in module_weights:
            params[path] = _q8_0_exact(rng, param.shape)
        else:
            value = rng.standard_normal(param.shape, dtype=np.float32) * 0.25
            params[path] = (
                value + 1 if path.endswith(("norm.weight", "_scale")) else value
            )
    source.load_weights([(path, mx.array(value)) for path, value in params.items()])

    tensors = _inkling2_llama_cpp_tensors(params)
    gguf_path = tmp_path / "inkling2.gguf"
    _write_gguf(
        gguf_path,
        "inkling2_loop",
        {
            name: (
                "q"
                if re.sub(r"^blk\.\d+\.", "", name) in _INKLING2_Q8_0_TENSORS
                else "f",
                value.shape,
            )
            for name, value in tensors.items()
        },
        quant_type=quant_type,
        quant_overrides=quant_overrides,
        values=tensors,
    )
    return str(gguf_path), source


@pytest.mark.parametrize("quant_type", [QT.F32, QT.Q8_0], ids=["plain", "q8_0"])
def test_inkling2_loads_the_model_it_was_converted_from(tmp_path, quant_type):
    gguf_path, source = _build_inkling2_fixture(tmp_path, quant_type=quant_type)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = np.array(source(tokens).logits)

    model = GGUFModelLoader(
        gguf_path, config_dir=tmp_path, target_dtype=mx.float32, use_mlx_vlm=True
    ).load()
    logits = np.array(model.language_model(tokens).logits)

    np.testing.assert_allclose(
        logits, expected, rtol=0, atol=float(np.abs(expected).max()) * 1e-5
    )


def test_inkling2_keeps_queries_and_router_float32_under_bfloat16(tmp_path):
    gguf_path, _ = _build_inkling2_fixture(tmp_path)

    model = GGUFModelLoader(
        gguf_path, config_dir=tmp_path, target_dtype=mx.bfloat16, use_mlx_vlm=True
    ).load()

    kept = [
        path
        for path, value in tree_flatten(model.language_model.parameters())
        if value.dtype == mx.float32
    ]
    assert sorted(kept) == sorted(
        [
            "model.final_input.query",
            "model.message_queries",
            *(f"model.layers.{i}.mlp_input.query" for i in range(6)),
            *(f"model.layers.{i}.attention_input.query" for i in range(1, 6)),
            *(f"model.layers.{i}.mlp.e_score_correction_bias" for i in range(6)),
            *(f"model.layers.{i}.mlp.gate_weight" for i in range(6)),
        ]
    )


@pytest.mark.parametrize(
    ("gguf_name", "param_path"),
    [
        (
            "blk.2.loop_q_ctrl_down.weight",
            "model.layers.2.controllers.attn.down_weight",
        ),
        ("blk.0.ffn_gate_inp.weight", "model.layers.0.mlp.gate_weight"),
    ],
    ids=["loop_controller", "router"],
)
def test_inkling2_dequantizes_quantized_controllers_and_router(
    tmp_path, gguf_name, param_path
):
    gguf_path, source = _build_inkling2_fixture(
        tmp_path, quant_overrides={gguf_name: QT.Q8_0}
    )
    expected = _gguf_dense(gguf_path, gguf_name)
    unquantized = np.array(dict(tree_flatten(source.parameters()))[param_path])

    model = GGUFModelLoader(
        gguf_path, config_dir=tmp_path, target_dtype=mx.float32, use_mlx_vlm=True
    ).load()
    loaded = dict(tree_flatten(model.language_model.parameters()))[param_path]

    np.testing.assert_array_equal(np.array(loaded), expected)
    assert not np.array_equal(expected, unquantized)
