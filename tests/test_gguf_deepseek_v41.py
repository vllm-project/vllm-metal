# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 GGUF loader against mlx-vlm's model on dense weights.

A tiny random checkpoint is written as a two-shard ``deepseek41`` GGUF whose
tensors use every qtype the Mix-256G release ships (IQ2_S, IQ3_XXS, IQ3_S and
MXFP4 experts, K-quants, Q8_0, BF16, F32, an IQ4_NL Engram table). The oracle is
the same mlx-vlm model filled with ``gguf.quants.dequantize`` of each tensor.
"""

from __future__ import annotations

import json

import gguf
import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tests.gguf_kquant_fixtures import build_iq_grid_blocks, build_kquant_blocks

pytest.importorskip("mlx_vlm.models.deepseek_v41")

from mlx_vlm.models.deepseek_v41 import Model, ModelConfig  # noqa: E402
from mlx_vlm.models.deepseek_v41 import engram as ref_engram  # noqa: E402
from mlx_vlm.models.deepseek_v41 import language as ref_language  # noqa: E402
from mlx_vlm.models.deepseek_v41.engram import (  # noqa: E402
    EngramLayout,
    NgramHashState,
    compute_hash_multipliers,
)

from vllm_metal.gguf import deepseek_v41 as ds  # noqa: E402
from vllm_metal.gguf.mxfp4 import GGUFMXFP4Tensor  # noqa: E402

QT = gguf.GGMLQuantizationType
V = 512
H = 256
CONFIG = {
    "model_type": "deepseek_v41",
    "vocab_size": V,
    "hidden_size": H,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "head_dim": 64,
    "qk_rope_head_dim": 16,
    "q_lora_rank": 256,
    "o_lora_rank": 32,
    "o_groups": 2,
    "moe_intermediate_size": 256,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "sliding_window": 16,
    "compress_ratios": [0, 0, 2, 2, 1, 1, 0, 0, 0],
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 3, 4, 5],
    "candidate_source_layer_id": 4,
    "candidate_topk_blocks": 4,
    "candidate_block_size": 2,
    "index_n_heads": 2,
    "index_head_dim": 32,
    "index_topk": 6,
    "max_position_embeddings": 4096,
    "rope_scaling": {
        "type": "yarn",
        "factor": 16.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 256,
    },
    "engram_layer_ids": [1, 3],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 200,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": V,
    "image_token_id": V - 1,
    "vision_num_layers": 1,
    "vision_hidden_size": 32,
    "vision_num_heads": 2,
    "vision_intermediate_size": 64,
}
# Expert qtypes per layer: (gate/up, down).
EXPERT_QTYPES = [
    (QT.IQ3_S, QT.MXFP4),
    (QT.IQ2_S, QT.IQ3_XXS),
    (QT.MXFP4, QT.IQ3_S),
    (QT.IQ3_XXS, QT.IQ2_S),
    (QT.MXFP4, QT.MXFP4),
    (QT.IQ3_S, QT.IQ3_S),
]
LINEAR_QTYPES = {
    "attn_q_a": QT.Q5_K,
    "attn_q_b": QT.Q6_K,
    "attn_kv": QT.Q6_K,
    "attn_output_a": QT.Q8_0,
    "attn_output_b": QT.Q8_0,
    "ffn_gate_shexp": QT.Q6_K,
    "ffn_up_shexp": QT.Q8_0,
    "ffn_down_shexp": QT.Q6_K,
    "engram_kv": QT.Q8_0,
    "attn_compressor_kv": QT.Q8_0,
    "attn_compressor_gate": QT.Q5_K,
    "indexer.attn_q_b": QT.Q8_0,
    "indexer.attn_k": QT.BF16,
    "indexer.proj": QT.BF16,
}


def _engram_rows(config: dict) -> list[int]:
    probe = ModelConfig.from_dict({**config, "engram_num_embeddings": [1, 1]})
    layout = EngramLayout.from_config(probe)
    return [sum(p for ng in layer for p in ng) for layer in layout.primes], layout


def _q8_0(values: np.ndarray) -> np.ndarray:
    return gguf.quants.quantize(values.astype(np.float32), QT.Q8_0)


def _mxfp4(rows: int, cols: int, rng) -> np.ndarray:
    n = rows * cols // 32
    blocks = rng.integers(0, 256, (n, 17), dtype=np.uint8)
    blocks[:, 0] = rng.integers(118, 123, n)  # E8M0 scale 2**-9 .. 2**-5
    return blocks.reshape(rows, -1)


def _iq4_nl(rows: int, cols: int, rng) -> np.ndarray:
    n = rows * cols // 32
    d = rng.uniform(2**-9, 2**-6, (n, 1)).astype(np.float16)
    qs = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8), qs], axis=1).reshape(rows, -1)


# Byte offsets of the fp16 scale fields in each block of the fixture types.
_SCALE_FIELDS = {
    QT.Q6_K: (208,),
    QT.Q5_K: (0, 2),
    QT.IQ3_S: (0,),
    QT.IQ3_XXS: (0,),
    QT.IQ2_S: (0,),
}


def _rescale(blocks: np.ndarray, qtype: QT, std: float = 0.05) -> np.ndarray:
    """Scale random fixture blocks to weights of about ``std``.

    The fixtures draw scales over their full range, which gives weights in the
    hundreds; attention on those is so sharp that bf16 rounding flips softmax
    winners. A power-of-two factor on the fp16 scales keeps them exact.
    """
    current = float(gguf.quants.dequantize(blocks, qtype).std())
    factor = 2.0 ** round(np.log2(std / current))
    block_bytes = gguf.GGML_QUANT_SIZES[qtype][1]
    grouped = blocks.reshape(-1, block_bytes).copy()
    for offset in _SCALE_FIELDS[qtype]:
        field = grouped[:, offset : offset + 2].copy().view(np.float16)
        grouped[:, offset : offset + 2] = (
            (field * factor).astype(np.float16).view(np.uint8)
        )
    return grouped.reshape(blocks.shape)


def _quant(shape: tuple[int, ...], qtype: QT, rng, seed: int) -> np.ndarray:
    """Random tensor in ``qtype``: bytes for quantized types, values otherwise."""
    rows = int(np.prod(shape[:-1]))
    cols = shape[-1]
    if qtype == QT.Q8_0:
        out = _q8_0(rng.normal(0, 0.05, (rows, cols)))
    elif qtype == QT.MXFP4:
        out = _mxfp4(rows, cols, rng)
    elif qtype in (QT.Q5_K, QT.Q6_K):
        out = _rescale(build_kquant_blocks(rows, cols, qtype, seed), qtype)
    elif qtype in (QT.IQ3_S, QT.IQ3_XXS, QT.IQ2_S):
        out = _rescale(build_iq_grid_blocks(rows, cols, qtype, seed), qtype)
    elif qtype == QT.BF16:
        values = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
        out = (values.view(np.uint32) >> 16).astype(np.uint16)
    else:
        raise AssertionError(qtype)
    return out.reshape(*shape[:-1], -1)


def _plain(shape, rng, *, one=False) -> np.ndarray:
    base = 1.0 if one else 0.0
    return (base + rng.normal(0, 0.1 if one else 0.05, shape)).astype(np.float32)


def _gguf_tensors(config: dict, rng) -> dict[str, tuple[np.ndarray, QT]]:
    c = config
    n_heads, hd = c["num_attention_heads"], c["head_dim"]
    tensors: dict[str, tuple[np.ndarray, QT]] = {}
    seed = iter(range(1000))

    def q(name, shape, qtype):
        tensors[name] = (_quant(shape, qtype, rng, next(seed)), qtype)

    def f(name, shape, one=False):
        tensors[name] = (_plain(shape, rng, one=one), QT.F32)

    q("token_embd.weight", (V, H), QT.Q6_K)
    q("output.weight", (V, H), QT.Q8_0)
    f("output_norm.weight", (H,), one=True)
    mix = (2 + 4) * 4
    rows, _ = _engram_rows(c)
    for i in range(c["num_hidden_layers"]):
        b = f"blk.{i}."
        lq = LINEAR_QTYPES
        q(b + "attn_q_a.weight", (c["q_lora_rank"], H), lq["attn_q_a"])
        f(b + "attn_q_a_norm.weight", (c["q_lora_rank"],), one=True)
        q(b + "attn_q_b.weight", (n_heads * hd, c["q_lora_rank"]), lq["attn_q_b"])
        q(b + "attn_kv.weight", (hd, H), lq["attn_kv"])
        f(b + "attn_kv_a_norm.weight", (hd,), one=True)
        q(
            b + "attn_output_a.weight",
            (c["o_groups"] * c["o_lora_rank"], n_heads * hd // c["o_groups"]),
            lq["attn_output_a"],
        )
        q(
            b + "attn_output_b.weight",
            (H, c["o_groups"] * c["o_lora_rank"]),
            lq["attn_output_b"],
        )
        f(b + "attn_sinks.weight", (n_heads,))
        f(b + "attn_norm.weight", (H,), one=True)
        f(b + "ffn_norm.weight", (H,), one=True)
        f(b + "ffn_gate_inp.weight", (c["n_routed_experts"], H))
        f(b + "exp_probs_b.bias", (c["n_routed_experts"],))
        f(b + "exp_probs_b_vl.bias", (c["n_routed_experts"],))
        e, m = c["n_routed_experts"], c["moe_intermediate_size"]
        gate_up, down = EXPERT_QTYPES[i]
        q(b + "ffn_gate_exps.weight", (e, m, H), gate_up)
        q(b + "ffn_up_exps.weight", (e, m, H), gate_up)
        q(b + "ffn_down_exps.weight", (e, H, m), down)
        q(b + "ffn_gate_shexp.weight", (m, H), lq["ffn_gate_shexp"])
        q(b + "ffn_up_shexp.weight", (m, H), lq["ffn_up_shexp"])
        q(b + "ffn_down_shexp.weight", (H, m), lq["ffn_down_shexp"])
        for part in ("attn", "ffn"):
            f(f"{b}hc_{part}_fn.weight", (mix, 4 * H))
            f(f"{b}hc_{part}_base.weight", (mix,))
            f(f"{b}hc_{part}_scale.weight", (3,), one=True)
        if i in c["engram_layer_ids"]:
            cols = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
            q(
                b + "engram_kv.weight",
                (H * 5, cols * c["engram_head_dim"]),
                lq["engram_kv"],
            )
            f(b + "engram_gate.weight", (4, H), one=True)
        ratio = c["compress_ratios"][i]
        if i in c["kv_source_layer_ids"]:
            q(b + "attn_compressor_kv.weight", (hd, H), lq["attn_compressor_kv"])
            if ratio > 1:
                q(
                    b + "attn_compressor_gate.weight",
                    (hd, H),
                    lq["attn_compressor_gate"],
                )
            f(b + "attn_compressor_norm.weight", (hd,), one=True)
            q(
                b + "indexer.attn_k.weight",
                (c["index_head_dim"], hd),
                lq["indexer.attn_k"],
            )
            f(b + "indexer.k_norm.weight", (c["index_head_dim"],), one=True)
        if i in c["index_source_layer_ids"] and ratio:
            q(
                b + "indexer.attn_q_b.weight",
                (c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"]),
                lq["indexer.attn_q_b"],
            )
            q(b + "indexer.proj.weight", (c["index_n_heads"], H), lq["indexer.proj"])
    tensors[ds._ENGRAM_TABLE] = (
        _iq4_nl(sum(rows), c["engram_head_dim"], rng),
        QT.IQ4_NL,
    )
    return tensors


def _write_gguf(tmp_path, config, tensors) -> None:
    rows, layout = _engram_rows(config)
    names = list(tensors)
    shards = [names[: len(names) // 2], names[len(names) // 2 :]]
    sizes = [p for layer in layout.primes for ng in layer for p in ng]
    multipliers = np.array(
        compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, V)
    ).reshape(-1)
    arch = ds.GGUF_ARCH
    for index, shard in enumerate(shards, start=1):
        path = tmp_path / f"tiny-{index:05d}-of-00002.gguf"
        w = gguf.GGUFWriter(str(path), arch)
        c = config
        for key, value in {
            "block_count": c["num_hidden_layers"],
            "embedding_length": H,
            "expert_count": c["n_routed_experts"],
            "expert_used_count": c["num_experts_per_tok"],
            "expert_feed_forward_length": c["moe_intermediate_size"],
            "attention.head_count": c["num_attention_heads"],
            "attention.key_length": c["head_dim"],
            "attention.q_lora_rank": c["q_lora_rank"],
            "attention.output_lora_rank": c["o_lora_rank"],
            "attention.output_group_count": c["o_groups"],
            "attention.sliding_window": c["sliding_window"],
            "attention.indexer.top_k": c["index_topk"],
            "hyper_connection.count": 4,
            "embedding_length_per_layer_input": c["engram_head_dim"],
            "ple.heads_per_ngram": c["engram_n_heads"],
            "ple.ngram_size": c["engram_max_ngram_size"],
            "engram.pad_token_id": c["engram_pad_token_id"],
        }.items():
            w.add_uint32(f"{arch}.{key}", value)
        for key, value in {
            "attention.compress_ratios": c["compress_ratios"],
            "attention.kv_source_layers": c["kv_source_layer_ids"],
            "attention.indexer.source_layers": c["index_source_layer_ids"],
            "ple.layers": c["engram_layer_ids"],
            "ple.head_vocab_sizes": sizes,
            "ple.layer_multipliers": [int(v) for v in multipliers],
            "engram.token_map": list(range(V)),
        }.items():
            w.add_key_value(
                f"{arch}.{key}",
                [int(v) for v in value],
                gguf.GGUFValueType.ARRAY,
                sub_type=gguf.GGUFValueType.UINT64,
            )
        for name in shard:
            data, qtype = tensors[name]
            if qtype == QT.F32:
                w.add_tensor(name, data)
            else:
                w.add_tensor(name, data, raw_dtype=qtype)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    full = {**config, "engram_num_embeddings": rows}
    (tmp_path / "config.json").write_text(json.dumps(full))


def _dense(data: np.ndarray, qtype: QT) -> np.ndarray:
    if qtype == QT.F32:
        return data
    if qtype == QT.BF16:
        return (data.astype(np.uint32) << 16).view(np.float32)
    return gguf.quants.dequantize(data, qtype).astype(np.float32)


def _reference(tmp_path, tensors, num_layers=None) -> Model:
    """mlx-vlm's model on the dequantized tensors, in the loader's dtypes."""
    config = json.loads((tmp_path / "config.json").read_text())
    n = num_layers or config["num_hidden_layers"]
    if num_layers:
        keep = [i for i, layer in enumerate(config["engram_layer_ids"]) if layer < n]
        config["engram_num_embeddings"] = [
            config["engram_num_embeddings"][i] for i in keep
        ]
        for key in (
            "engram_layer_ids",
            "kv_source_layer_ids",
            "index_source_layer_ids",
        ):
            config[key] = [i for i in config[key] if i < n]
        config["num_hidden_layers"] = n
    model = Model(ModelConfig.from_dict(config))
    lm = model.language_model
    weights = {}
    for name, (data, qtype) in tensors.items():
        value = _dense(data, qtype)
        if name == ds._ENGRAM_TABLE:
            offset = 0
            full = json.loads((tmp_path / "config.json").read_text())
            for layer, rows in zip(
                full["engram_layer_ids"], full["engram_num_embeddings"], strict=True
            ):
                if layer < n:
                    weights[f"layers.{layer}.engram.embed.weight"] = value[
                        offset : offset + rows
                    ]
                offset += rows
            continue
        if name.startswith("blk."):
            _, layer, rest = name.split(".", 2)
            if int(layer) >= n:
                continue
            rel, kind = ds._LAYER_MAP[rest]
            path = f"layers.{layer}.{rel}"
        else:
            path, kind = ds._GLOBAL_MAP[name]
        if kind in ("linear", "experts", "multilinear", "embedding", "head"):
            path += ".weight"
        if kind == "engram_gate":
            weights[path.replace("q_weight", "k_weight")] = np.ones((4, H), np.float32)
        weights[path] = value
    current = dict(tree_flatten(lm.parameters()))
    assert set(weights) == set(current), set(weights) ^ set(current)
    updates = []
    for path, value in weights.items():
        ref = current[path]
        if (
            path.endswith(".weight")
            and value.ndim >= 2
            and "hc_" not in path
            and "gate.weight" not in path
        ):
            dtype = mx.bfloat16
        elif ds._FLOAT32_PLAIN.search(path) or path.endswith("head.weight"):
            dtype = mx.float32
        else:
            dtype = mx.bfloat16
        updates.append((path, mx.array(value).reshape(ref.shape).astype(dtype)))
    lm.update(tree_unflatten(updates))
    lm.engram_hash = NgramHashState(lm.config, lm.layout, token_map=list(range(V)))
    mx.eval(lm.parameters())
    return model


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("ds41")
    tensors = _gguf_tensors(CONFIG, np.random.default_rng(0))
    _write_gguf(tmp_path, CONFIG, tensors)
    return tmp_path, tensors


@pytest.fixture
def no_fake_quant(monkeypatch):
    for module in (ref_language, ref_engram):
        for name in dir(module):
            if name.startswith("fake_quant_"):
                monkeypatch.setattr(module, name, lambda x, *a, **k: x)


def _logits(model, ids, chunks):
    cache = model.language_model.make_cache()
    outs, pos = [], 0
    for size in chunks:
        out = model.language_model(ids[:, pos : pos + size], cache=cache)
        outs.append(out.logits.astype(mx.float32))
        pos += size
    out = mx.concatenate(outs, axis=1)
    mx.eval(out)
    return np.array(out)


def test_shard_paths_finds_every_shard(tiny_gguf):
    tmp_path, _ = tiny_gguf
    paths = ds.shard_paths(tmp_path / "tiny-00002-of-00002.gguf")
    assert [p.name for p in paths] == [
        "tiny-00001-of-00002.gguf",
        "tiny-00002-of-00002.gguf",
    ]


def test_loader_installs_raw_and_mxfp4_experts(tiny_gguf):
    tmp_path, _ = tiny_gguf
    loader = ds.DeepseekV41GGUFLoader(
        tmp_path / "tiny-00001-of-00002.gguf", config_dir=tmp_path
    )
    lm = loader.load().language_model
    kinds = [
        (
            type(layer.ffn.switch_mlp.gate_proj.tensor).__name__,
            type(layer.ffn.switch_mlp.down_proj.tensor).__name__,
        )
        for layer in lm.layers
    ]
    assert kinds[0] == ("GGUFRawBlockTensor", "GGUFMXFP4Tensor")
    assert kinds[2] == ("GGUFMXFP4Tensor", "GGUFRawBlockTensor")
    assert lm.layers[1].engram.embed.row_offset == 0
    assert (
        lm.layers[3].engram.embed.row_offset == lm.layers[1].engram.embed.num_embeddings
    )


def _cos(a: mx.array, b: mx.array) -> float:
    a = np.array(a.astype(mx.float32)).reshape(-1)
    b = np.array(b.astype(mx.float32)).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


_GGUF_MODULES = ("GGUFLinear", "GGUFSwitchLinear", "GGUFMultiLinear", "GGUFHead")


def test_every_module_matches_dense_reference(tiny_gguf):
    tmp_path, tensors = tiny_gguf
    lm = (
        ds.DeepseekV41GGUFLoader(
            tmp_path / "tiny-00001-of-00002.gguf", config_dir=tmp_path
        )
        .load()
        .language_model
    )
    ref = _reference(tmp_path, tensors).language_model
    ref_modules = dict(ref.named_modules())
    mx.random.seed(0)
    checked = 0
    for name, module in lm.named_modules():
        kind = type(module).__name__
        if kind not in _GGUF_MODULES:
            continue
        dense = ref_modules[name]
        if kind == "GGUFSwitchLinear":
            x = mx.random.normal((1, 5, 1, 1, dense.weight.shape[-1])).astype(
                mx.bfloat16
            )
            idx = mx.array([[[0, 1], [2, 3], [1, 2], [3, 0], [0, 2]]])
            got, want = module(x, idx), dense(x, idx)
        elif kind == "GGUFMultiLinear":
            shape = dense.weight.shape
            x = mx.random.normal((1, shape[0], 3, shape[-1])).astype(mx.bfloat16)
            got, want = module(x), dense(x)
        else:
            x = mx.random.normal((3, module.tensor.in_features)).astype(mx.bfloat16)
            got, want = module(x), dense(x)
        assert got.shape == want.shape, name
        assert _cos(got, want) > 0.99995, name
        checked += 1
    # 3 expert stacks and 8 attention/shared linears per layer, 2 Engram wkv,
    # 3 compressor, 4 indexer wq_b, the head.
    assert checked == 6 * 3 + 6 * 8 + 2 + 3 + 4 + 1
    ids = mx.arange(V)
    assert mx.array_equal(lm.embed_tokens(ids), ref.embed_tokens(ids))
    for layer in (1, 3):
        rows = mx.array(np.random.default_rng(layer).integers(0, 1000, (2, 7, 6)))
        assert mx.array_equal(
            lm.layers[layer].engram.embed(rows), ref.layers[layer].engram.embed(rows)
        )
    ours = dict(tree_flatten(lm.parameters()))
    theirs = dict(tree_flatten(ref.parameters()))
    for name, value in ours.items():
        assert value.dtype == theirs[name].dtype, name
        assert mx.array_equal(value, theirs[name]), name


@pytest.mark.parametrize("num_layers", [None, 2])
def test_logits_match_reference_to_bf16_noise(tiny_gguf, no_fake_quant, num_layers):
    """End to end the random model amplifies bf16 rounding (discrete top-k in the
    router and indexer), so the bar is the bf16 reference's own distance from a
    float32 one, not a fixed tolerance."""
    tmp_path, tensors = tiny_gguf
    model = ds.DeepseekV41GGUFLoader(
        tmp_path / "tiny-00001-of-00002.gguf",
        config_dir=tmp_path,
        num_layers=num_layers,
    ).load()
    ref = _reference(tmp_path, tensors, num_layers)
    ref32 = _reference(tmp_path, tensors, num_layers)
    lm32 = ref32.language_model
    lm32.update(
        tree_unflatten(
            [(k, v.astype(mx.float32)) for k, v in tree_flatten(lm32.parameters())]
        )
    )
    ids = mx.array(np.random.default_rng(1).integers(3, V - 2, (1, 40)))

    exact = _logits(ref32, ids, [40])
    bf16_ref = _row_cos(_logits(ref, ids, [40]), exact).mean()
    whole = _row_cos(_logits(model, ids, [40]), exact).mean()
    chunked = _row_cos(_logits(model, ids, [17, 1, 1, 21]), exact).mean()

    assert np.isfinite(exact).all()
    assert whole > bf16_ref - 0.02, (whole, bf16_ref)
    assert chunked > bf16_ref - 0.02, (chunked, bf16_ref)


def test_mxfp4_tensor_is_lossless():
    rng = np.random.default_rng(3)
    raw = _mxfp4(8, 96, rng)
    dense = gguf.quants.dequantize(raw, QT.MXFP4).astype(np.float32)
    tensor = GGUFMXFP4Tensor.from_raw_blocks(raw, (8, 96))

    rows = tensor.embedding(mx.arange(8), mx.float32)
    x = mx.array(rng.normal(size=(2, 96)).astype(np.float32))
    out = tensor.matmul(x)
    want = mx.matmul(x, mx.array(dense).T, stream=mx.cpu)

    assert np.array_equal(np.array(rows), dense)
    np.testing.assert_allclose(np.array(out), np.array(want), rtol=1e-5, atol=1e-5)


def _packed_step(runtime, model, segments, req_ids, offsets):
    """Run one packed step the way the runner does; return per-request logits."""
    from vllm_metal.attention.context import (
        PagedAttentionContext,
        clear_context,
        set_context,
    )

    bounds = [0]
    for tokens in segments:
        bounds.append(bounds[-1] + len(tokens))
    ctx = PagedAttentionContext(
        slot_mapping=[], offsets=list(offsets), cu_seqlens=bounds
    )
    set_context(ctx)
    try:
        runtime.populate_step_context(req_ids=list(req_ids), ctx=ctx)
        ids = mx.array([[t for tokens in segments for t in tokens]])
        logits = model(ids, cache=None).logits
        outputs = [logits]
        runtime.extend_forward_eval_outputs(outputs)
        mx.eval(outputs)
    finally:
        clear_context()
    return [logits[:, lo:hi] for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)]


def test_runtime_keeps_one_cache_per_request(tiny_gguf):
    from vllm_metal.attention.runtime.deepseek_v41 import (
        DeepseekV41Plan,
        DeepseekV41Runtime,
        DeepseekV41TextModel,
    )

    tmp_path, _ = tiny_gguf
    lm = (
        ds.DeepseekV41GGUFLoader(
            tmp_path / "tiny-00001-of-00002.gguf", config_dir=tmp_path
        )
        .load()
        .language_model
    )
    model = DeepseekV41TextModel(lm)
    runtime = DeepseekV41Runtime(DeepseekV41Plan(max_num_seqs=2, max_model_len=64))
    runtime.patch_model(model)
    a = list(range(10, 30))
    b = list(range(100, 107))

    # Step 1: a's first chunk and b's whole prompt; step 2: a's rest and b's decode.
    step1 = _packed_step(runtime, model, [a[:12], b], ["a", "b"], [0, 0])
    step2 = _packed_step(runtime, model, [[5], a[12:]], ["b", "a"], [7, 12])

    def alone(prompt_chunks):
        cache = lm.make_cache()
        return [lm(mx.array([c]), cache=cache).logits for c in prompt_chunks]

    want_a = alone([a[:12], a[12:]])
    want_b = alone([b, [5]])
    assert mx.array_equal(step1[0], want_a[0])
    assert mx.array_equal(step2[1], want_a[1])
    assert mx.array_equal(step1[1], want_b[0])
    assert mx.array_equal(step2[0], want_b[1])

    runtime.release_requests({"a"})
    with pytest.raises(RuntimeError, match="cannot be rebuilt"):
        _packed_step(runtime, model, [[1]], ["a"], [20])


def test_compiled_decode_moe_matches_eager(tiny_gguf):
    from vllm_metal.attention.runtime.deepseek_v41 import compile_decode_moe

    tmp_path, _ = tiny_gguf
    lm = (
        ds.DeepseekV41GGUFLoader(
            tmp_path / "tiny-00001-of-00002.gguf", config_dir=tmp_path
        )
        .load()
        .language_model
    )

    def run():
        cache = lm.make_cache()
        out = [lm(mx.array([list(range(10, 30))]), cache=cache).logits]
        for tok in (5, 77, 3, 41):
            out.append(lm(mx.array([[tok]]), cache=cache).logits)
        mx.eval(out)
        return out

    eager = run()
    assert compile_decode_moe(lm) == len(lm.layers)
    assert compile_decode_moe(lm) == 0  # idempotent
    compiled = run()
    # The prompt runs eager either way; decode steps go through the compiled MoE.
    assert mx.array_equal(compiled[0], eager[0])
    for got, want in zip(compiled[1:], eager[1:], strict=True):
        np.testing.assert_allclose(
            np.array(got.astype(mx.float32)),
            np.array(want.astype(mx.float32)),
            rtol=0,
            atol=1e-3 * float(mx.max(mx.abs(want))),
        )


@pytest.mark.parametrize(
    ("n_window", "n_pool", "n_topk", "dtype"),
    [(128, 300, 128, mx.bfloat16), (37, 2000, 512, mx.bfloat16), (5, 9, 4, mx.float32)],
)
def test_sparse_decode_attention_matches_eager(n_window, n_pool, n_topk, dtype):
    from mlx_vlm.models.deepseek_v4.language import _sparse_pooled_attention

    from vllm_metal.attention.runtime.deepseek_v41 import sparse_decode_attention

    heads, dim, scale = 64, 512, 512**-0.5
    mx.random.seed(n_window)
    q = mx.random.normal((1, heads, 1, dim)) * 3
    window = mx.random.normal((1, n_window, dim)).astype(dtype)
    pool = mx.random.normal((1, n_pool, dim)).astype(dtype)
    topk = mx.random.randint(0, n_pool, (1, 1, n_topk)).astype(mx.int32)
    # Some unfilled Top-K slots and some out-of-window positions.
    topk = mx.where(mx.arange(n_topk) % 7 == 3, -1, topk)
    window_mask = (mx.arange(n_window) % 5 != 1)[None, None, None]
    sinks = mx.random.normal((heads,))

    got = sparse_decode_attention(q, window, pool, topk, window_mask, scale, sinks)
    want = _sparse_pooled_attention(
        q,
        window[:, None],
        pool,
        topk,
        window_mask,
        (topk != -1)[:, None],
        scale,
        sinks,
    )
    assert got is not None and got.shape == want.shape
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=0, atol=2e-5)


def test_sparse_decode_attention_declines_prefill_shapes():
    from vllm_metal.attention.runtime.deepseek_v41 import sparse_decode_attention

    q = mx.zeros((1, 64, 3, 512))
    kv = mx.zeros((1, 8, 512))
    idx = mx.zeros((1, 3, 4), dtype=mx.int32)
    mask = mx.ones((1, 1, 3, 8), dtype=mx.bool_)
    assert sparse_decode_attention(q, kv, kv, idx, mask, 1.0, mx.zeros(64)) is None
