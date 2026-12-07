# SPDX-License-Identifier: Apache-2.0
"""Qualify paged DSpark proposals against a local official DeepSpec checkout."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from safetensors.torch import load_file
from transformers import Qwen3Config
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    ManagerConfig,
)

from tools.attention_bench_utils import compare, native_source_hashes, package_versions
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.v1.block_draft_paged import BlockDraftPagedCache
from vllm_metal.v1.dflash import DFlashTargetCapture
from vllm_metal.v1.draft_checkpoint import load_draft_weights
from vllm_metal.v1.dspark import DSparkConfig, dspark_spec, load_dspark

NATIVE_SOURCES = (
    load_dspark,
    load_draft_weights,
    DFlashTargetCapture.run,
    BlockDraftPagedCache.compile_block,
)


def check_tokens(actual, expected, actual_logits, expected_logits):
    actual, expected = np.array(actual), expected.detach().cpu().numpy()
    if actual.shape != expected.shape:
        raise AssertionError("DSpark proposal shapes differ")
    mismatches = np.argwhere(actual != expected)
    if mismatches.size:
        row, position = mismatches[0]
        a, b = int(actual[row, position]), int(expected[row, position])
        native = np.array(actual_logits[row, position].astype(mx.float32))
        reference = expected_logits[row, position].detach().float().cpu().numpy()
        raise AssertionError(
            f"DSpark proposal mismatch at row {row}, position {position}: "
            f"native token {a}, reference token {b}; "
            f"native logits ({native[a]}, {native[b]}), "
            f"reference logits ({reference[a]}, {reference[b]})"
        )


def compare_outputs(actual, expected, *, atol, rtol):
    """Record every failed gate, including near ties, without stopping the matrix."""
    checks = {}
    for name, observed, reference in zip(
        ("logits", "confidence"), actual[1:], expected[1:], strict=True
    ):
        if observed is None or reference is None:
            checks[name] = {"passed": observed is None and reference is None}
            continue
        a, b = (np.array(x.astype(mx.float32)) for x in (observed, reference))
        if (
            a.shape != b.shape
            or not a.size
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            checks[name] = {"passed": False, "error": "Incomplete/non-finite output"}
            continue
        checks[name] = {
            "passed": bool(np.allclose(a, b, atol=atol, rtol=rtol)),
            "max_abs_error": float(np.max(np.abs(a - b))),
        }
    try:
        if (
            not actual[0].size
            or actual[0].shape != actual[1].shape[:2]
            or expected[0].shape != expected[1].shape[:2]
        ):
            raise AssertionError("Incomplete DSpark proposal IDs")
        check_tokens(
            actual[0],
            torch.from_numpy(np.array(expected[0])),
            actual[1],
            torch.from_numpy(np.array(expected[1].astype(mx.float32))),
        )
        checks["tokens"] = {"passed": True}
    except AssertionError as exc:
        checks["tokens"] = {"passed": False, "error": str(exc)}
    return checks


def capture_samples(target_path, backbone, context_lengths):
    """Capture native target features/anchors, then release the target weights."""
    target, tokenizer = load(str(target_path))
    capture = DFlashTargetCapture(target, backbone)
    samples = []
    prompts = [
        "Explain how a computer works in simple terms. ",
        "Write a Python function that adds two numbers. ",
    ]
    for batch in (1, 2):
        for length in context_lengths:
            ids = [
                tokenizer.encode(prompts[i] * (length + 1))[:length]
                for i in range(batch)
            ]
            if any(len(row) != length for row in ids):
                raise ValueError("Prompt is too short for the requested context")
            logits, features = capture.run(target, mx.array(ids))
            anchors = mx.argmax(logits[:, -1], axis=-1)
            mx.eval(anchors, features)
            samples.append(
                (
                    batch,
                    length,
                    np.array(anchors),
                    [np.array(f.astype(mx.float32)) for f in features],
                )
            )
    del target, tokenizer, capture, logits, features, anchors
    gc.collect()
    mx.clear_cache()
    return samples


def _make_cache(model, max_length: int, block_size: int = 16):
    cfg = model.config.backbone
    pages_per_row = (max_length + block_size - 1) // block_size
    num_blocks = pages_per_row * 2 + 1
    names = tuple(f"dspark_layers.{i}.self_attn" for i in range(cfg.num_hidden_layers))
    kv_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=cfg.num_key_value_heads,
        head_size=cfg.head_dim,
        dtype=torch.float16
        if model.embed_tokens.weight.dtype == mx.float16
        else torch.bfloat16,
    )
    size = num_blocks * kv_spec.page_size_bytes
    storage = KVCacheStorage(
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_groups=[
                KVCacheGroup(
                    kv_cache_specs=dict.fromkeys(names, kv_spec),
                    manager_config=ManagerConfig(
                        FullAttentionManager, FullAttentionManager.Params()
                    ),
                    block_size=kv_spec.block_size,
                )
            ],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=len(names) * size,
                    layers=list(names),
                    layer_stride=size,
                    block_stride=kv_spec.page_size_bytes,
                )
            ],
            kv_cache_layout="LBNHC",
        )
    )
    tables = [list(range(1 + row, num_blocks, 2)) for row in range(2)]
    return (
        BlockDraftPagedCache(
            dspark_spec(model), storage, names, max_model_len=max_length
        ),
        tables,
    )


def qualify(args):
    raw = json.loads((args.draft / "config.json").read_text())
    config = DSparkConfig.from_dict(raw)
    target_config = json.loads((args.target / "config.json").read_text())
    config.backbone.validate_target(target_config)
    samples = capture_samples(args.target, config.backbone, args.context_lengths)

    reference_root = args.reference.resolve()
    reference_file = reference_root / "deepspec/modeling/dspark/qwen3/modeling.py"
    if not reference_file.is_file():
        raise ValueError("--reference must be a local DeepSpec checkout")
    sys.path.insert(0, str(reference_root))
    module = importlib.import_module(
        "deepspec.modeling.dspark/qwen3/modeling".replace("/", ".")
    )
    if Path(module.__file__).resolve() != reference_file:
        raise ValueError("Imported DeepSpec does not match the requested reference")
    torch_config = Qwen3Config.from_dict(raw)
    torch_config._attn_implementation = "eager"
    with torch.device("meta"):
        reference = module.Qwen3DSparkModel(torch_config)
    reference.load_state_dict(
        load_file(str(args.draft / "model.safetensors")), strict=True, assign=True
    )
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    mlx_dtype = mx.float16 if args.dtype == "float16" else mx.bfloat16
    reference = reference.to(dtype=torch_dtype).eval()
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    reference.rotary_emb = Qwen3RotaryEmbedding(torch_config)
    draft = load_dspark(args.draft, target_config=target_config)
    draft.set_dtype(mlx_dtype)
    mx.eval(draft.parameters())
    width_max = config.backbone.block_size
    cache, tables = _make_cache(draft, max(args.context_lengths) + width_max)
    widths = sorted({1, min(3, width_max), width_max})
    compiled = {width: cache.compile_draft(num_draft_tokens=width) for width in widths}
    atol, rtol = (0.015, 0.02) if args.dtype == "float16" else (0.25, 0.02)
    rows = []
    for batch, length, anchor_values, feature_values in samples:
        anchors = mx.array(anchor_values)
        features = [mx.array(f).astype(mlx_dtype) for f in feature_values]
        cache.write_context(
            [f.reshape(-1, f.shape[-1]) for f in features],
            [(tables[row], 0, length) for row in range(batch)],
        )
        torch_features = torch.from_numpy(np.concatenate(feature_values, axis=-1)).to(
            torch_dtype
        )
        torch_anchors = torch.from_numpy(anchor_values.astype(np.int64))
        for width in widths:
            ids = torch.cat(
                [
                    torch_anchors[:, None],
                    torch.full((batch, width - 1), config.backbone.mask_token_id),
                ],
                dim=1,
            )
            with torch.inference_mode():
                hidden = reference._forward_backbone(
                    noise_embedding=reference.embed_tokens(ids),
                    target_hidden_states=torch_features,
                    position_ids=torch.arange(length + width)[None].expand(batch, -1),
                    attention_mask=None,
                    use_cache=False,
                    is_causal=False,
                )
                tokens, logits = reference.sample_draft_tokens(
                    reference.compute_logits(hidden),
                    first_prev_token_ids=torch_anchors,
                    hidden_states=hidden,
                    temperature=0,
                )
                previous = torch.cat([torch_anchors[:, None], tokens[:, :-1]], dim=1)
                confidence = reference.predict_confidence_step(
                    hidden, prev_token_ids=previous
                )
            actual_tokens, actual_logits, actual_confidence = compiled[width](
                anchors, [(tables[row], length) for row in range(batch)]
            )
            check_tokens(actual_tokens, tokens, actual_logits, logits)
            checks = {
                "compiled": compare(actual_logits, logits, atol=atol, rtol=rtol),
            }
            if confidence is None:
                if actual_confidence is not None:
                    raise AssertionError("Unexpected confidence output")
            else:
                checks["compiled_confidence"] = compare(
                    actual_confidence, confidence, atol=atol, rtol=rtol
                )
            rows.append(
                {
                    "batch": batch,
                    "context_length": length,
                    "width": width,
                    "tokens_exact": True,
                    "checks": checks,
                }
            )
            print(f"PASS B={batch} context={length} K={width}", flush=True)
    sources = [
        "deepspec/modeling/dspark/qwen3/modeling.py",
        "deepspec/modeling/dspark/markov_head.py",
        "deepspec/modeling/dspark/common.py",
        "deepspec/utils/sampling.py",
    ]
    return {
        "target": str(args.target.resolve()),
        "draft": str(args.draft.resolve()),
        "reference": str(reference_root),
        "dtype": args.dtype,
        "atol": atol,
        "rtol": rtol,
        "reference_sha256": {
            name: hashlib.sha256((reference_root / name).read_bytes()).hexdigest()
            for name in sources
        },
        "native_source_sha256": native_source_hashes(*NATIVE_SOURCES),
        "versions": package_versions("mlx", "mlx-lm", "torch", "transformers"),
        "cases": rows,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument(
        "--context-lengths", type=int, nargs="+", default=[17, 33, 65, 257]
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or not args.context_lengths
        or min(args.context_lengths) < 1
    ):
        parser.error("Use a new output path and positive context lengths")
    torch.set_num_threads(8)
    result = qualify(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result.get("passed", False):
        raise SystemExit("DSpark qualification failed")


if __name__ == "__main__":
    main()
