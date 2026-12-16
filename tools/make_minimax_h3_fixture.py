# SPDX-License-Identifier: Apache-2.0
"""Generate reduced MiniMax-H3 FL2VA component checkpoints from tensor headers."""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import torch
from huggingface_hub.serialization import split_state_dict_into_shards_factory
from safetensors.torch import save_file

_INDEX_NAME = "model.safetensors.index.json"
_MAX_HEADER_BYTES = 100_000_000
_MAX_INDEX_BYTES = 4 << 20
_SHARD_BYTES = 512 << 20
_BLOCK_PREFIXES = {
    "transformer": re.compile(r"^blocks\.(\d+)\."),
    "text_encoder": re.compile(r"^model\.language_model\.layers\.(\d+)\."),
}
_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


@dataclass(frozen=True)
class _TensorLayout:
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


def _read(
    source: str, name: str, *, offset: int = 0, length: int | None = None
) -> bytes:
    limit = _MAX_INDEX_BYTES + 1 if length is None else length
    if source.startswith(("https://", "http://")):
        url = f"{source.rstrip('/')}/{quote(name, safe='/')}"
        headers = {"Accept-Encoding": "identity"}
        if length is not None:
            end = offset + length - 1
            headers["Range"] = f"bytes={offset}-{end}"
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            if length is not None and (
                response.status != 206
                or not response.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-{end}/"
                )
            ):
                raise ValueError(f"{name}: server did not honor the Range request")
            data = response.read(limit)
    else:
        with (Path(source) / name).open("rb") as stream:
            stream.seek(offset)
            data = stream.read(limit)

    if length is not None and len(data) != length:
        raise ValueError(f"{name}: incomplete safetensors header")
    if length is None and len(data) == limit:
        raise ValueError(f"{name}: config or index exceeds {_MAX_INDEX_BYTES} bytes")
    return data


def _read_header(source: str, name: str) -> dict:
    length = int.from_bytes(_read(source, name, length=8), "little")
    if not 2 <= length <= _MAX_HEADER_BYTES:
        raise ValueError(f"{name}: invalid safetensors header size {length}")
    return json.loads(_read(source, name, offset=8, length=length))


def _component_layout(
    source: str, component: str, layers: int
) -> tuple[dict, dict[str, _TensorLayout]]:
    config = json.loads(_read(source, f"{component}/config.json"))
    if component == "transformer":
        layer_config, layer_key = config, "num_layers"
    else:
        layer_config, layer_key = config["text_config"], "num_hidden_layers"
    original_layers = layer_config[layer_key]
    if not 1 <= layers <= original_layers:
        raise ValueError(f"{component}: expected 1 to {original_layers} layers")
    layer_config[layer_key] = layers
    if (layer_types := layer_config.get("layer_types")) is not None:
        layer_config["layer_types"] = layer_types[:layers]

    index = json.loads(_read(source, f"{component}/{_INDEX_NAME}"))
    by_shard: dict[str, list[str]] = {}
    retained_layers = set()
    for name, shard in sorted(index["weight_map"].items()):
        match = _BLOCK_PREFIXES[component].match(name)
        if match:
            layer = int(match[1])
            if layer >= layers:
                continue
            retained_layers.add(layer)
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"{component}: invalid shard name {shard!r}")
        by_shard.setdefault(shard, []).append(name)
    if retained_layers != set(range(layers)):
        raise ValueError(f"{component}: index misses one or more retained layers")

    tensors = {}
    for shard, names in by_shard.items():
        header = _read_header(source, f"{component}/{shard}")
        for name in names:
            entry = header[name]
            dtype = _DTYPES.get(entry["dtype"])
            if dtype is None:
                raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
            tensors[name] = _TensorLayout(tuple(entry["shape"]), dtype)
    return config, tensors


def _make_tensor(
    name: str, layout: _TensorLayout, generator: torch.Generator
) -> torch.Tensor:
    tensor = torch.empty(layout.shape, dtype=layout.dtype, device="cpu")
    if not layout.dtype.is_floating_point or name.endswith(".bias"):
        return tensor.zero_()
    if tensor.ndim == 1 and name.endswith(".weight"):
        return tensor.fill_(1)
    return tensor.normal_(std=0.02, generator=generator)


def _write_component(
    path: Path, config: dict, layout: dict[str, _TensorLayout], seed: int
) -> int:
    split = split_state_dict_into_shards_factory(
        dict(sorted(layout.items())),
        get_storage_size=lambda tensor: tensor.nbytes,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=_SHARD_BYTES,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    path.mkdir()
    for shard, names in split.filename_to_tensors.items():
        weights = {name: _make_tensor(name, layout[name], generator) for name in names}
        save_file(weights, path / shard, metadata={"format": "pt"})
        del weights
    output_index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
    for name, data in (("config.json", config), (_INDEX_NAME, output_index)):
        (path / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return split.metadata["total_size"]


def generate(
    source: str, output: Path, *, dit_layers: int, text_layers: int, seed: int = 0
) -> dict[str, int]:
    """Write one or both components and return their tensor payload sizes."""
    if min(dit_layers, text_layers) < 0 or not (dit_layers or text_layers):
        raise ValueError(
            "layer counts must be nonnegative and at least one must be positive"
        )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    components = {"transformer": dit_layers, "text_encoder": text_layers}
    layouts = {
        name: _component_layout(source, name, layers)
        for name, layers in components.items()
        if layers
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".minimax-h3-", dir=output.parent) as tmp:
        staged = Path(tmp) / "fixture"
        staged.mkdir()
        sizes = {
            name: _write_component(staged / name, config, tensors, seed)
            for name, (config, tensors) in layouts.items()
        }
        staged.rename(output)
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="FL2VA directory or HTTP(S) URL")
    parser.add_argument("output", type=Path, help="new directory for the fixture")
    parser.add_argument("--dit-layers", type=int, default=1, help="0 skips the DiT")
    parser.add_argument(
        "--text-layers", type=int, default=1, help="0 skips the text encoder"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        sizes = generate(
            args.source,
            args.output,
            dit_layers=args.dit_layers,
            text_layers=args.text_layers,
            seed=args.seed,
        )
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    for component, size in sizes.items():
        print(f"{component}: {size / 2**30:.2f} GiB of tensor data")


if __name__ == "__main__":
    main()
