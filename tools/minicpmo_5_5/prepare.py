# SPDX-License-Identifier: Apache-2.0
"""Prepare MiniCPM-o 5.5 for duplex speech in a separate directory."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

MODEL = "openbmb/MiniCPM-o-5_5"
BASE = "b2edea784972888c43d42ce5c76d97ea5814d4b9"
REVISIONS = {
    "AWQ": "18f05f3c37521a3d2af5448de8817ee3884c5f68",
    "GPTQ": "a79eb17c304989c82f16dd4fde694863c00f4656",
}
INDEX = "model.safetensors.index.json"


def prepare_decoder(root: Path) -> None:
    # The distribution bundles its own s3tokenizer and startup hook. Expose only
    # the causal decoder so Omni keeps using its standalone tokenizer.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--no-deps",
                "--target",
                tmp,
                "--require-hashes",
                "-r",
                "-",
            ],
            input="minicpmo-utils==2.0.2 --hash=sha256:"
            "4b14770289cdb3b924363cc1d823d820d8bdff5cef612125df59554e2524c2b9\n",
            text=True,
            check=True,
        )
        decoder = root / "decoder"
        decoder.mkdir()
        (Path(tmp) / "stepaudio2").rename(decoder / "stepaudio2")
    patch = Path(__file__).with_name("stepaudio2-mps.patch")
    subprocess.run(
        ["patch", "-f", "-F", "0", "-p1"],
        cwd=decoder,
        input=patch.read_bytes(),
        check=True,
    )


def vision_name(name: str) -> str:
    if name.startswith("vit_merger."):
        return "vpm." + name
    return name.replace("resampler.mlp.0.mlp.0.", "resampler.mlp.0.linear_1.").replace(
        "resampler.mlp.0.mlp.2.", "resampler.mlp.0.linear_2."
    )


def prepare_weights(base: Path, quant: Path, model: Path) -> None:
    config = json.loads((base / "config.json").read_text())
    scheme = json.loads((quant / "config.json").read_text())["quantization_config"]
    # Only the routed experts are packed. A blanket Linear target also
    # quantizes the speech and vision projections when vLLM builds the model.
    scheme["config_groups"]["group_0"]["targets"] = [r"re:.*\.mlp\.experts\..*"]
    scheme["ignore"] = []
    config["quantization_config"] = scheme
    (model / "config.json").write_text(json.dumps(config, indent=2))

    index = json.loads((quant / INDEX).read_text())
    original = index["weight_map"]
    # The two exports contain six unused tensors from an older vision merger.
    unused = {
        f"vit_merger.{layer}.{param}"
        for layer in ("layer_norm2", "mlp.fc1", "mlp.fc2")
        for param in ("bias", "weight")
    }
    names = {k: vision_name(k) for k in original if k not in unused}
    mapped = {v: original[k] for k, v in names.items()}
    base_weights = json.loads((base / INDEX).read_text())["weight_map"]
    expected = {k for k in base_weights if ".experts." not in k}
    expected.update(
        f"llm.model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight_{part}"
        for layer in range(config["num_hidden_layers"])
        for expert in range(config["num_experts"])
        for proj in ("gate", "up", "down")
        for part in ("packed", "shape", "scale")
    )
    if len(mapped) != len(names) or mapped.keys() != expected:
        raise ValueError("Quantized weights do not match the MiniCPM-o 5.5 model")

    for shard in sorted(set(original.values())):
        source = (quant / shard).resolve(strict=True)
        target = model / shard
        keys = {k for k, v in original.items() if v == shard}
        if all(names.get(k) == k for k in keys):
            target.symlink_to(source)
            continue
        with safe_open(source, framework="pt") as weights:
            if set(weights.keys()) != keys:
                raise ValueError(f"Weight index does not match {shard}")
            tensors = {
                names[k]: weights.get_tensor(k)
                for k in weights.offset_keys()
                if k not in unused
            }
            for k in keys & unused:
                index["metadata"]["total_size"] -= weights.get_tensor(k).nbytes
            save_file(tensors, target, metadata=weights.metadata())
    index["weight_map"] = mapped
    (model / INDEX).write_text(json.dumps(index))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for the model and decoder"
    )
    parser.add_argument("--quantization", choices=REVISIONS, default="AWQ")
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="Prepare only the patched speech decoder for the BF16 checkpoint",
    )
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Choose a new output directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        prepare_decoder(root)
        if not args.decoder_only:
            base = Path(
                snapshot_download(
                    MODEL,
                    revision=BASE,
                    allow_patterns=[
                        "*.py",
                        "*.json",
                        "*.jinja",
                        "assets/ref_audio*.wav",
                        "assets/user_audio.wav",
                        "assets/token2wav_causal_vocoder/*",
                    ],
                )
            )
            quant = Path(
                snapshot_download(
                    f"{MODEL}-{args.quantization}",
                    revision=REVISIONS[args.quantization],
                    allow_patterns=["config.json", INDEX, "model-*.safetensors"],
                )
            )
            model = root / "model"
            model.mkdir()
            for path in base.iterdir():
                if path.suffix in {".py", ".json", ".jinja"} and path.name not in {
                    INDEX,
                    "config.json",
                }:
                    shutil.copyfile(path, model / path.name)
            (model / "assets").symlink_to((base / "assets").resolve(strict=True))
            prepare_weights(base, quant, model)
        root.rename(output)
    print(f"Prepared {output}")


if __name__ == "__main__":
    main()
