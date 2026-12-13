# SPDX-License-Identifier: Apache-2.0
"""Load a DeepSeek-V4.1 GGUF (llama.cpp arch ``deepseek41``) into mlx-vlm's model.

The generic loader maps names through ``gguf.get_tensor_name_map`` and installs
one wrapper per Linear; DeepSeek-V4.1 needs more than that, so it has its own
loader:

* the checkpoint is a set of ``-NNNNN-of-NNNNN.gguf`` shards;
* routed experts mix IQ2_S, IQ3_XXS, IQ3_S and MXFP4 per layer. The IQ codes
  stay in their raw blocks (IQ3_S too, which the generic loader repacks at 1.75x
  its size) and MXFP4 repacks losslessly into MLX ``mxfp4``;
* ``attn_output_a`` is the grouped ``wo_a`` (``o_groups`` stacked matrices);
* ``engram_gate`` holds the product ``q_weight * k_weight`` of the original
  checkpoint, which is all the gate uses;
* ``per_layer_token_embd`` is the 110 GB Engram hash table of every Engram
  layer, concatenated. It stays in the file: lookups read the selected rows with
  positioned reads from a thread pool and dequantize them on the GPU.

Every tensor's layout was checked against the original safetensors: llama.cpp
stores each one in the original orientation, so no tensor is permuted.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from gguf.quants import IQ4_NL
from mlx.utils import tree_flatten

from vllm_metal.gguf.adapter import GGUFLoadError
from vllm_metal.gguf.decode import decode_plain_tensor
from vllm_metal.gguf.mlx_native import AFFINE_GGUF_TYPES, GGUFMLXQuantizedTensor
from vllm_metal.gguf.mxfp4 import GGUFMXFP4Tensor
from vllm_metal.gguf.raw_block import RAW_KERNEL_GGUF_TYPES, GGUFRawBlockTensor
from vllm_metal.gguf.wrappers import GGUFEmbedding, GGUFLinear, GGUFSwitchLinear

GGUF_ARCH = "deepseek41"
MODEL_TYPE = "deepseek_v41"

QT = gguf.GGMLQuantizationType
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
_PLAIN_TYPES = frozenset({QT.F32, QT.F16, QT.BF16})
_ENGRAM_TABLE = "per_layer_token_embd.weight"
_IQ4_NL_BLOCK_BYTES = 18

# Per-layer GGUF tensor -> (mlx-vlm path under ``layers.N``, kind).
# Kinds: linear (quant -> GGUFLinear, plain -> .weight), plain, experts,
# multilinear (wo_a), engram_gate.
_LAYER_MAP: dict[str, tuple[str, str]] = {
    "attn_q_a.weight": ("attn.wq_a", "linear"),
    "attn_q_a_norm.weight": ("attn.q_norm.weight", "plain"),
    "attn_q_b.weight": ("attn.wq_b", "linear"),
    "attn_kv.weight": ("attn.wkv", "linear"),
    "attn_kv_a_norm.weight": ("attn.kv_norm.weight", "plain"),
    "attn_output_a.weight": ("attn.wo_a", "multilinear"),
    "attn_output_b.weight": ("attn.wo_b", "linear"),
    "attn_sinks.weight": ("attn.attn_sink", "plain"),
    "attn_norm.weight": ("attn_norm.weight", "plain"),
    "ffn_norm.weight": ("ffn_norm.weight", "plain"),
    "ffn_gate_inp.weight": ("ffn.gate.weight", "plain"),
    "exp_probs_b.bias": ("ffn.gate.bias", "plain"),
    "exp_probs_b_vl.bias": ("ffn.gate.bias_vl", "plain"),
    "ffn_gate_exps.weight": ("ffn.switch_mlp.gate_proj", "experts"),
    "ffn_up_exps.weight": ("ffn.switch_mlp.up_proj", "experts"),
    "ffn_down_exps.weight": ("ffn.switch_mlp.down_proj", "experts"),
    "ffn_gate_shexp.weight": ("ffn.shared_experts.gate_proj", "linear"),
    "ffn_up_shexp.weight": ("ffn.shared_experts.up_proj", "linear"),
    "ffn_down_shexp.weight": ("ffn.shared_experts.down_proj", "linear"),
    "hc_attn_fn.weight": ("hc_attn_fn", "plain"),
    "hc_attn_base.weight": ("hc_attn_base", "plain"),
    "hc_attn_scale.weight": ("hc_attn_scale", "plain"),
    "hc_ffn_fn.weight": ("hc_ffn_fn", "plain"),
    "hc_ffn_base.weight": ("hc_ffn_base", "plain"),
    "hc_ffn_scale.weight": ("hc_ffn_scale", "plain"),
    "engram_kv.weight": ("engram.wkv", "linear"),
    "engram_gate.weight": ("engram.q_weight", "engram_gate"),
    "attn_compressor_kv.weight": ("attn.compressor.wkv", "linear"),
    "attn_compressor_gate.weight": ("attn.compressor.wgate", "linear"),
    "attn_compressor_norm.weight": ("attn.compressor.norm.weight", "plain"),
    "indexer.attn_k.weight": ("attn.indexer.wk", "linear"),
    "indexer.attn_q_b.weight": ("attn.indexer.wq_b", "linear"),
    "indexer.k_norm.weight": ("attn.indexer.k_norm.weight", "plain"),
    "indexer.proj.weight": ("attn.indexer.weights_proj", "linear"),
}
_GLOBAL_MAP: dict[str, tuple[str, str]] = {
    "token_embd.weight": ("embed_tokens", "embedding"),
    "output.weight": ("head", "head"),
    "output_norm.weight": ("norm.weight", "plain"),
}
# Plain parameters the reference keeps in float32 (router, sinks, mixers);
# every other plain tensor takes the original checkpoint's bfloat16.
_FLOAT32_PLAIN = re.compile(
    r"(attn_sink|ffn\.gate\.(weight|bias|bias_vl)|hc_\w+|engram\.[qk]_weight)$"
)


def shard_paths(gguf_path: str | Path) -> list[Path]:
    """All shards of the set ``gguf_path`` belongs to, in order."""
    path = Path(gguf_path)
    match = _SHARD_RE.search(path.name)
    if match is None:
        return [path]
    count = int(match.group(2))
    paths = [
        path.with_name(_SHARD_RE.sub(f"-{i:05d}-of-{count:05d}.gguf", path.name))
        for i in range(1, count + 1)
    ]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise GGUFLoadError(f"Missing GGUF shards: {missing}")
    return paths


class GGUFEngramTable:
    """One GGUF IQ4_NL hash table read row by row from the file.

    Rows are fetched with ``os.pread`` on a thread pool: a cold 2k-token chunk
    needs ~100k random 144-byte rows, which one thread reads in ~7 s and 16
    threads in ~0.7 s on an M5 Ultra's SSD. The page cache keeps hot rows.
    """

    def __init__(
        self, path: Path, data_offset: int, rows: int, dims: int, threads: int
    ) -> None:
        if dims % 32:
            raise GGUFLoadError(f"Engram row of {dims} is not whole IQ4_NL blocks")
        self.rows = rows
        self.dims = dims
        self.row_bytes = dims // 32 * _IQ4_NL_BLOCK_BYTES
        self._path = path
        self._offset = data_offset
        self._fd = os.open(path, os.O_RDONLY)
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="engram")
        self._threads = threads
        self._kvalues = mx.array(np.asarray(IQ4_NL.kvalues, dtype=np.float32))

    def _read_into(self, out: np.ndarray, ids: np.ndarray) -> None:
        fd, size, base = self._fd, self.row_bytes, self._offset
        for i, row in enumerate(ids.tolist()):
            data = os.pread(fd, size, base + row * size)
            if len(data) != size:
                raise GGUFLoadError(f"Short Engram read at row {row}")
            out[i] = np.frombuffer(data, np.uint8)

    def read(self, ids: np.ndarray) -> np.ndarray:
        """Raw block bytes ``(len(ids), row_bytes)`` of rows ``ids`` (sorted)."""
        out = np.empty((ids.size, self.row_bytes), np.uint8)
        if ids.size <= 64:
            self._read_into(out, ids)
            return out
        parts = np.array_split(np.arange(ids.size), self._threads * 4)
        list(
            self._pool.map(
                lambda part: self._read_into(out[part[0] : part[-1] + 1], ids[part]),
                [part for part in parts if part.size],
            )
        )
        return out

    def dequantize(self, raw: mx.array) -> mx.array:
        """IQ4_NL ``(n, row_bytes)`` -> ``(n, dims)`` bfloat16."""
        blocks = raw.reshape(raw.shape[0], -1, _IQ4_NL_BLOCK_BYTES)
        d = blocks[..., :2].view(mx.float16).astype(mx.float32)  # (n, b, 1)
        qs = blocks[..., 2:]
        codes = mx.concatenate([qs & 0x0F, qs >> 4], axis=-1)  # (n, b, 32)
        values = self._kvalues[codes] * d
        return values.reshape(raw.shape[0], self.dims).astype(mx.bfloat16)

    def lookup(self, rows: np.ndarray) -> mx.array:
        """Rows ``rows`` (any shape) -> ``(*rows.shape, dims)`` bfloat16."""
        flat = rows.reshape(-1).astype(np.int64)
        if flat.size and (flat.min() < 0 or flat.max() >= self.rows):
            raise GGUFLoadError("Engram row id out of range")
        unique, inverse = np.unique(flat, return_inverse=True)
        raw = mx.array(self.read(unique))
        values = self.dequantize(raw)[mx.array(inverse.reshape(-1))]
        return values.reshape(*rows.shape, self.dims)

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        os.close(self._fd)


class GGUFEngramEmbedding(nn.Module):
    """One Engram layer's slice of the shared table; ids are layer-local."""

    def __init__(self, table: GGUFEngramTable, row_offset: int, rows: int) -> None:
        super().__init__()
        self._table = table
        self.row_offset = row_offset
        self.num_embeddings = rows
        self.freeze()

    def __call__(self, indices: mx.array) -> mx.array:
        ids = np.asarray(indices).astype(np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.num_embeddings):
            raise GGUFLoadError("Engram hash id outside this layer's table")
        return self._table.lookup(ids + self.row_offset)


class GGUFHead(nn.Module):
    """``ParallelHead`` on a quantized table: logits in float32."""

    def __init__(self, tensor: Any) -> None:
        super().__init__()
        self.tensor = tensor
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return self.tensor.matmul(x.astype(mx.float32))

    def eval_arrays(self) -> None:
        self.tensor.eval_arrays()


class GGUFMultiLinear(nn.Module):
    """mlx-vlm ``MultiLinear`` (``o_groups`` stacked matrices) on an affine repack."""

    def __init__(self, tensor: GGUFMLXQuantizedTensor, groups: int) -> None:
        super().__init__()
        self.tensor = tensor
        self.groups = groups
        self.freeze()

    def _grouped(self, array: mx.array) -> mx.array:
        return array.reshape(self.groups, -1, array.shape[-1])

    def __call__(self, x: mx.array, transpose: bool = True) -> mx.array:
        t = self.tensor
        out = mx.quantized_matmul(
            x,
            self._grouped(t.qweight),
            scales=self._grouped(t.scales),
            biases=self._grouped(t.biases),
            transpose=transpose,
            group_size=t.group_size,
            bits=t.bits,
        )
        return out.astype(x.dtype)

    def eval_arrays(self) -> None:
        self.tensor.eval_arrays()


_READ_CHUNK = 1 << 30
# F_NOCACHE only keeps page-aligned reads out of the page cache (measured on
# studio2: an unaligned 1 GB read cached 1.07 GB, an aligned one none), so
# reads cover whole pages and the tensor is a view into that buffer.
_PAGE = 16384


def _pread_aligned(fd: int, offset: int, nbytes: int) -> np.ndarray:
    """Bytes ``[offset, offset + nbytes)`` of ``fd``, read in whole pages."""
    start = offset - offset % _PAGE
    end = -(-(offset + nbytes) // _PAGE) * _PAGE
    buf = np.empty(end - start, np.uint8)
    view = memoryview(buf)
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done : done + _READ_CHUNK]], start + done)
        if n <= 0:
            break  # end of file inside the last page
        done += n
    if start + done < offset + nbytes:
        raise GGUFLoadError(f"Short GGUF read at byte {start + done}")
    head = offset - start
    return buf[head : head + nbytes]


def _open_uncached(path: Path) -> int:
    """Open a shard so loading reads bypass the page cache (macOS F_NOCACHE).

    Each weight is read once into its own buffer; caching the file pages on
    top would double the load's footprint until the kernel reclaims them.
    """
    fd = os.open(path, os.O_RDONLY)
    nocache = getattr(fcntl, "F_NOCACHE", None)
    if nocache is not None:
        fcntl.fcntl(fd, nocache, 1)
    return fd


@dataclass
class _Tensor:
    name: str
    qtype: QT
    shape: tuple[int, ...]  # logical, outermost first
    fd: int
    offset: int  # absolute byte offset in the shard
    raw_shape: tuple[int, ...]
    raw_dtype: np.dtype
    _data: np.ndarray | None = None

    @property
    def data(self) -> np.ndarray:
        """The tensor's bytes, read on first use into one private buffer."""
        if self._data is None:
            nbytes = int(np.prod(self.raw_shape)) * self.raw_dtype.itemsize
            raw = _pread_aligned(self.fd, self.offset, nbytes)
            self._data = raw.view(self.raw_dtype).reshape(self.raw_shape)
        return self._data


def _decode_linear(t: _Tensor) -> Any:
    """A quantized ``(out, in)`` or expert-stack tensor, flattened to 2-D rows."""
    rows = int(np.prod(t.shape[:-1]))
    logical = (rows, t.shape[-1])
    data = t.data.reshape(rows, -1)
    if t.qtype == QT.MXFP4:
        return GGUFMXFP4Tensor.from_raw_blocks(data, logical)
    # Keep every grid/K-quant in raw blocks when a kernel exists (IQ3_S included).
    if t.qtype in RAW_KERNEL_GGUF_TYPES:
        return GGUFRawBlockTensor.from_raw_blocks(data, logical, t.qtype)
    if t.qtype in AFFINE_GGUF_TYPES:
        return GGUFMLXQuantizedTensor.from_raw_blocks(data, logical, t.qtype)
    raise GGUFLoadError(f"Unsupported qtype {t.qtype.name} on {t.name!r}")


class DeepseekV41GGUFLoader:
    """Build mlx-vlm's DeepSeek-V4.1 and fill it from a (sharded) GGUF.

    Args:
        gguf_path: Any shard of the set (or a single file).
        config_dir: The original checkpoint's ``config.json`` directory.
        num_layers: Load only the first ``num_layers`` blocks (tests, bring-up).
        engram_threads: Reader threads for the Engram table.
        mmproj_path: Vision projector GGUF; without it the vision tower is dropped.
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        config_dir: str | Path,
        num_layers: int | None = None,
        engram_threads: int = 16,
        mmproj_path: str | Path | None = None,
    ) -> None:
        self._paths = shard_paths(gguf_path)
        self._config_dir = Path(config_dir)
        self._num_layers = num_layers
        self._engram_threads = engram_threads
        if mmproj_path is not None:
            raise GGUFLoadError("DeepSeek-V4.1 vision input is not supported yet")
        self.engram_table: GGUFEngramTable | None = None

    # ---- inputs -----------------------------------------------------------
    def _readers(self) -> list[gguf.GGUFReader]:
        readers = [gguf.GGUFReader(str(p)) for p in self._paths]
        arch = readers[0].fields["general.architecture"].contents()
        if arch != GGUF_ARCH:
            raise GGUFLoadError(f"GGUF arch {arch!r} is not {GGUF_ARCH!r}")
        return readers

    @staticmethod
    def _kv(reader: gguf.GGUFReader, key: str) -> Any:
        field = reader.fields.get(f"{GGUF_ARCH}.{key}")
        if field is None:
            raise GGUFLoadError(f"GGUF metadata {GGUF_ARCH}.{key} is missing")
        return field.contents()

    def model_config(self, reader: gguf.GGUFReader) -> dict[str, Any]:
        """The checkpoint config, cut to ``num_layers`` and checked against the file."""
        config = json.loads((self._config_dir / "config.json").read_text())
        if config.get("model_type") != MODEL_TYPE:
            raise GGUFLoadError(
                f"config model_type {config.get('model_type')!r} is not {MODEL_TYPE!r}"
            )
        config = {k: v for k, v in config.items() if k != "quantization_config"}
        # The released config nests the text model; a flat one is the text model.
        nested = "text_config" in config
        text = dict(config["text_config"] if nested else config)
        kv = lambda key: self._kv(reader, key)  # noqa: E731
        expected = {
            "num_hidden_layers": kv("block_count"),
            "hidden_size": kv("embedding_length"),
            "n_routed_experts": kv("expert_count"),
            "num_experts_per_tok": kv("expert_used_count"),
            "moe_intermediate_size": kv("expert_feed_forward_length"),
            "num_attention_heads": kv("attention.head_count"),
            "head_dim": kv("attention.key_length"),
            "q_lora_rank": kv("attention.q_lora_rank"),
            "o_lora_rank": kv("attention.output_lora_rank"),
            "o_groups": kv("attention.output_group_count"),
            "sliding_window": kv("attention.sliding_window"),
            "kv_source_layer_ids": list(kv("attention.kv_source_layers")),
            "index_source_layer_ids": list(kv("attention.indexer.source_layers")),
            "index_topk": kv("attention.indexer.top_k"),
            "hc_mult": kv("hyper_connection.count"),
            "engram_layer_ids": list(kv("ple.layers")),
            "engram_head_dim": kv("embedding_length_per_layer_input"),
            "engram_n_heads": kv("ple.heads_per_ngram"),
            "engram_max_ngram_size": kv("ple.ngram_size"),
            "engram_pad_token_id": kv("engram.pad_token_id"),
        }
        from mlx_vlm.models.deepseek_v41 import ModelConfig

        # Compare against the parsed config so omitted keys take their defaults.
        parsed = ModelConfig.from_dict(config)
        mismatched = {
            key: (getattr(parsed, key), value)
            for key, value in expected.items()
            if getattr(parsed, key) != value
        }
        layers = text["num_hidden_layers"]
        ratios = list(kv("attention.compress_ratios"))[:layers]
        if list(parsed.compress_ratios)[:layers] != ratios:
            mismatched["compress_ratios"] = (text["compress_ratios"], ratios)
        if mismatched:
            raise GGUFLoadError(
                f"config.json does not describe this GGUF: {mismatched}"
            )
        # The GGUF carries no prediction (MTP/DSpark) layers.
        text["num_nextn_predict_layers"] = 0
        n = self._num_layers
        if n is not None:
            if not 1 <= n <= text["num_hidden_layers"]:
                raise GGUFLoadError(f"num_layers {n} out of range")
            keep = lambda ids: [i for i in ids if i < n]  # noqa: E731
            engram = text["engram_layer_ids"]
            text["engram_num_embeddings"] = [
                rows
                for layer, rows in zip(
                    engram, text["engram_num_embeddings"], strict=True
                )
                if layer < n
            ]
            text["engram_layer_ids"] = keep(engram)
            text["kv_source_layer_ids"] = keep(text["kv_source_layer_ids"])
            text["index_source_layer_ids"] = keep(text["index_source_layer_ids"])
            text["num_hidden_layers"] = n
        if nested:
            config["text_config"] = text
            return config
        return text

    # ---- skeleton ---------------------------------------------------------
    @staticmethod
    def build_skeleton(config: dict[str, Any]) -> nn.Module:
        from mlx_vlm.models.deepseek_v41 import Model, ModelConfig

        return Model(ModelConfig.from_dict(config))

    def _engram_hash(self, model: nn.Module, reader: gguf.GGUFReader) -> None:
        """Hash state from the file's token map; its layout must match the file."""
        from mlx_vlm.models.deepseek_v41.engram import (
            NgramHashState,
            compute_hash_multipliers,
        )

        lm = model.language_model
        layout = lm.layout
        if layout is None:
            return
        sizes = [int(v) for v in self._kv(reader, "ple.head_vocab_sizes")]
        multipliers = [int(v) for v in self._kv(reader, "ple.layer_multipliers")]
        token_map = [int(v) for v in self._kv(reader, "engram.token_map")]
        per_layer = len(sizes) // len(self._kv(reader, "ple.layers"))
        primes = [
            p for layer in layout.primes for per_ngram in layer for p in per_ngram
        ]
        if primes != sizes[: len(primes)]:
            raise GGUFLoadError("Engram bucket primes differ from the GGUF")
        ours = np.array(
            compute_hash_multipliers(
                layout.layer_ids, layout.max_ngram_size, max(token_map) + 1
            )
        ).reshape(-1)
        if ours.tolist() != multipliers[: ours.size]:
            raise GGUFLoadError("Engram hash multipliers differ from the GGUF")
        rows = [
            sum(sizes[i * per_layer : (i + 1) * per_layer])
            for i in range(len(layout.layer_ids))
        ]
        if rows != list(layout.num_embeddings):
            raise GGUFLoadError(
                f"Engram table rows {rows} != config {layout.num_embeddings}"
            )
        lm.engram_hash = NgramHashState(lm.config, layout, token_map=token_map)

    # ---- tensors ----------------------------------------------------------
    def _tensors(self, readers: list[gguf.GGUFReader]) -> Iterator[_Tensor]:
        for reader, path in zip(readers, self._paths, strict=True):
            fd = _open_uncached(path)
            try:
                for t in reader.tensors:
                    yield _Tensor(
                        name=t.name,
                        qtype=QT(t.tensor_type),
                        shape=tuple(int(d) for d in reversed(t.shape)),
                        fd=fd,
                        offset=int(t.data_offset),
                        raw_shape=tuple(t.data.shape),
                        raw_dtype=t.data.dtype,
                    )
            finally:
                os.close(fd)

    @staticmethod
    def _resolve(root: Any, path: str) -> tuple[Any, str]:
        parts = path.split(".")
        node = root
        for part in parts[:-1]:
            node = node[int(part)] if part.isdigit() else getattr(node, part)
        return node, parts[-1]

    def _set_module(self, root: nn.Module, path: str, module: nn.Module) -> None:
        parent, leaf = self._resolve(root, path)
        old = getattr(parent, leaf, None)
        if old is None:
            raise GGUFLoadError(f"No module {path!r} in the mlx-vlm model")
        setattr(parent, leaf, module)

    def _set_plain(self, root: nn.Module, path: str, t: _Tensor) -> None:
        parent, leaf = self._resolve(root, path)
        current = parent[leaf] if isinstance(parent, nn.Module) else None
        if current is None:
            raise GGUFLoadError(f"No parameter {path!r} in the mlx-vlm model")
        value = decode_plain_tensor(np.asarray(t.data), t.shape, t.qtype)
        if value.size != current.size:
            raise GGUFLoadError(
                f"{t.name} {t.shape} does not fit {path} {tuple(current.shape)}"
            )
        dtype = mx.float32 if _FLOAT32_PLAIN.search(path) else mx.bfloat16
        parent[leaf] = value.reshape(current.shape).astype(dtype)
        self._filled.add(path)

    def _install(self, lm: nn.Module, prefix: str, kind: str, t: _Tensor) -> list[Any]:
        """Install one tensor; returns what to evaluate."""
        cfg = lm.config
        if kind == "plain" or (kind == "linear" and t.qtype in _PLAIN_TYPES):
            path = prefix if kind == "plain" else f"{prefix}.weight"
            self._set_plain(lm, path, t)
            parent, leaf = self._resolve(lm, path)
            return [parent[leaf]]
        if kind == "engram_gate":
            self._set_plain(lm, prefix, t)
            parent, _ = self._resolve(lm, prefix)
            parent.k_weight = mx.ones(parent.k_weight.shape, dtype=mx.float32)
            self._filled.add(prefix.rsplit(".", 1)[0] + ".k_weight")
            return [parent.q_weight, parent.k_weight]
        if t.qtype in _PLAIN_TYPES:
            raise GGUFLoadError(f"{t.name}: plain {t.qtype.name} for a {kind} weight")
        tensor = _decode_linear(t)
        if kind == "linear":
            module: nn.Module = GGUFLinear(tensor)
        elif kind == "experts":
            module = GGUFSwitchLinear(tensor, t.shape[0])
        elif kind == "multilinear":
            if not isinstance(tensor, GGUFMLXQuantizedTensor):
                raise GGUFLoadError(f"{t.name}: wo_a needs an affine qtype")
            module = GGUFMultiLinear(tensor, cfg.o_groups)
        elif kind == "embedding":
            module = GGUFEmbedding(tensor, mx.bfloat16)
        elif kind == "head":
            module = GGUFHead(tensor)
        else:  # pragma: no cover - map kinds are closed
            raise AssertionError(kind)
        self._set_module(lm, prefix, module)
        tensor.eval_arrays()
        return []

    def _install_engram_table(
        self, lm: nn.Module, t: _Tensor, reader_tensor: Any, path: Path
    ) -> None:
        if t.qtype != QT.IQ4_NL:
            raise GGUFLoadError(f"Engram table qtype {t.qtype.name} is not IQ4_NL")
        layout = lm.layout
        total = t.shape[0]
        table = GGUFEngramTable(
            path,
            int(reader_tensor.data_offset),
            total,
            t.shape[1],
            self._engram_threads,
        )
        self.engram_table = table
        raw = json.loads((self._config_dir / "config.json").read_text())
        full = [int(v) for v in raw.get("text_config", raw)["engram_num_embeddings"]]
        if sum(full) != total:
            raise GGUFLoadError(f"Engram table has {total} rows, config {sum(full)}")
        offset = 0
        for i, layer_id in enumerate(layout.layer_ids):
            rows = full[i]
            if rows != layout.num_embeddings[i]:
                raise GGUFLoadError("Engram layer rows differ from the config")
            lm.layers[layer_id].engram.embed = GGUFEngramEmbedding(table, offset, rows)
            offset += rows

    def load(self) -> nn.Module:
        readers = self._readers()
        config = self.model_config(readers[0])
        model = self.build_skeleton(config)
        # Text only for now: drop the vision tower so nothing evaluates its init.
        for name in ("vision", "aligner"):
            setattr(model, name, None)
        lm = model.language_model
        n_layers = len(lm.layers)
        self._engram_hash(model, readers[0])

        by_name = {}
        for reader, path in zip(readers, self._paths, strict=True):
            for t in reader.tensors:
                by_name[t.name] = (t, path)

        self._filled: set[str] = set()
        pending: list[Any] = []
        current_layer = -1
        for t in self._tensors(readers):
            if t.name == _ENGRAM_TABLE:
                if lm.layout is not None:
                    reader_tensor, path = by_name[t.name]
                    self._install_engram_table(lm, t, reader_tensor, path)
                continue
            match = re.fullmatch(r"blk\.(\d+)\.(.+)", t.name)
            if match is None:
                if t.name not in _GLOBAL_MAP:
                    raise GGUFLoadError(f"Unmapped GGUF tensor {t.name!r}")
                path, kind = _GLOBAL_MAP[t.name]
            else:
                layer = int(match.group(1))
                if layer >= n_layers:
                    continue
                if match.group(2) not in _LAYER_MAP:
                    raise GGUFLoadError(f"Unmapped GGUF tensor {t.name!r}")
                rel, kind = _LAYER_MAP[match.group(2)]
                path = f"layers.{layer}.{rel}"
                if layer != current_layer:
                    mx.eval(pending)
                    pending = []
                    current_layer = layer
            pending += self._install(lm, path, kind, t)
        mx.eval(pending)
        self._assert_complete(lm, self._filled)
        return model

    @staticmethod
    def _assert_complete(lm: nn.Module, filled: set[str]) -> None:
        """Every array parameter left in the text model must come from the file."""
        missing = [
            name
            for name, _ in cast("list[tuple[str, Any]]", tree_flatten(lm.parameters()))
            if name not in filled
        ]
        if missing:
            raise GGUFLoadError(
                f"{len(missing)} parameters the GGUF did not fill: {missing[:8]}"
            )
