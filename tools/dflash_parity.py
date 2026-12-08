# SPDX-License-Identifier: Apache-2.0
"""Qualify paged DFlash capture and block logits against a local official MLX reference.

This compares model forwards, not serving throughput or generated sequences.
Pass local target/draft snapshots and model_mlx.py from the revision in the docs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import fields
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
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
from vllm_metal.v1.spec_decode.block_draft_paged import BlockDraftPagedCache
from vllm_metal.v1.spec_decode.dflash import (
    DFlashTargetCapture,
    dflash_spec,
    load_dflash,
)
from vllm_metal.v1.spec_decode.draft_checkpoint import load_draft_weights

# Every function that decides which weights produce the numbers in a report.
# load_dflash validates the target and the config; load_draft_weights applies
# the tensor, precision and finite-value rules; DFlashTargetCapture.run
# produces the target features the draft reads; compile_block runs the draft.
NATIVE_SOURCES = (
    load_dflash,
    load_draft_weights,
    DFlashTargetCapture.run,
    BlockDraftPagedCache.compile_block,
)


def make_paged_cache(spec, max_length: int, block_size: int = 16):
    """Bind a block-draft spec to two interleaved rows of pages in one allocation."""
    cfg = spec.geometry
    pages_per_row = (max_length + block_size - 1) // block_size
    num_blocks = pages_per_row * 2 + 1
    names = tuple(
        f"{cfg.name.lower()}_layers.{i}.self_attn" for i in range(cfg.num_hidden_layers)
    )
    kv_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=cfg.num_key_value_heads,
        head_size=cfg.head_dim,
        dtype=torch.float16 if cfg.activation_dtype == mx.float16 else torch.bfloat16,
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
        BlockDraftPagedCache(spec, storage, names, max_model_len=max_length),
        tables,
    )


def qualify(
    target_path: Path,
    draft_path: Path,
    reference_path: Path,
) -> dict:
    # Loading arbitrary remote Python is deliberately not part of this tool.
    spec = importlib.util.spec_from_file_location("dflash_reference", reference_path)
    if spec is None or spec.loader is None:
        raise ValueError("Reference must be a local model_mlx.py file")
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    draft = load_dflash(
        draft_path,
        target_config=json.loads((target_path / "config.json").read_text()),
    )
    target, tokenizer = load(str(target_path))
    embed = target.model.embed_tokens
    project = embed.as_linear if target.args.tie_word_embeddings else target.lm_head
    # Read the reference configuration independently from the checkpoint JSON.
    raw = json.loads((draft_path / "config.json").read_text())
    values = {
        field.name: raw[field.name]
        for field in fields(reference.DFlashConfig)
        if field.name in raw
    }
    values.update(raw["dflash_config"])
    ref_draft = reference.DFlashDraftModel(reference.DFlashConfig(**values))
    ref_draft.load_weights(
        list(mx.load(next(draft_path.glob("*.safetensors"))).items()), strict=True
    )
    ref_draft.eval()
    ref_draft.bind(target)
    mx.eval(ref_draft.parameters())
    capture = DFlashTargetCapture(target, draft.config)
    prompts = [
        "Explain how a computer works in simple terms.",
        "Write a Python function that adds two numbers and explain it.",
    ]
    # MLX switches from vector to full attention above eight block queries.
    widths = sorted(
        {
            2,
            *(min(n, draft.config.block_size) for n in (5, 8, 9)),
            draft.config.block_size,
        }
    )
    cache, tables = make_paged_cache(
        dflash_spec(draft, embed=embed, project=project),
        max_length=1025 + draft.config.block_size,
    )
    compiled_forwards = {
        width: cache.compile_draft(num_draft_tokens=width - 1) for width in widths
    }
    rows = []
    for batch in (1, 2):
        for length in (17, 33, 65, 255, 256, 257, 769, 1022, 1023, 1024, 1025):
            token_rows = [
                tokenizer.encode(prompts[i] * 256)[:length] for i in range(batch)
            ]
            if any(len(row) != length for row in token_rows):
                raise ValueError("Prompt did not produce the requested context length")
            tokens = mx.array(token_rows)
            native_logits, features = capture.run(target, tokens)
            original_layers = list(target.model.layers)
            try:
                reference._patch_model(target, ref_draft.config.target_layer_ids)
                ref_logits = target(tokens)
                # The MLX hook observes pre-norm decoder outputs. Match the HF
                # hidden_states[lid + 1] contract used by the PyTorch reference
                # when a checkpoint requests the final target layer.
                ref_features = tuple(
                    target.model.norm(feature)
                    if lid == ref_draft.config.num_target_layers - 1
                    else feature
                    for lid, feature in zip(
                        ref_draft.config.target_layer_ids,
                        target._hidden_states,
                        strict=True,
                    )
                )
                compare(native_logits, ref_logits)
                capture_checks = [
                    compare(a, b) for a, b in zip(features, ref_features, strict=True)
                ]
            finally:
                target.model.layers[:] = original_layers
                if hasattr(target, "_hidden_states"):
                    delattr(target, "_hidden_states")
            anchors = mx.argmax(native_logits[:, -1], axis=-1)
            draft.validate_anchors(anchors)
            cache.write_context(
                [f.reshape(-1, f.shape[-1]) for f in features],
                [((tables[row],), 0, length) for row in range(batch)],
            )
            for width in widths:
                compiled = compiled_forwards[width](
                    anchors, [((tables[row],), length) for row in range(batch)]
                )
                block = mx.concatenate(
                    [
                        anchors[:, None],
                        mx.full(
                            (batch, width - 1),
                            draft.config.mask_token_id,
                            dtype=anchors.dtype,
                        ),
                    ],
                    axis=1,
                )
                expected = ref_draft(
                    block,
                    mx.concatenate(ref_features, axis=-1),
                    ref_draft.make_cache(),
                    logits_start=1,
                )
                compiled_comparison = compare(compiled, expected)
                np.testing.assert_array_equal(
                    np.array(mx.argmax(compiled, axis=-1)),
                    np.array(mx.argmax(expected, axis=-1)),
                )
                rows.append(
                    {
                        "batch": batch,
                        "context_length": length,
                        "block_size": width,
                        "proposal_positions": batch * (width - 1),
                        "compiled_logits": compiled_comparison,
                        "capture": capture_checks,
                        "argmax_exact": True,
                    }
                )
                print(
                    f"PASS B={batch} context={length} block={width} "
                    f"compiled_error={compiled_comparison['max_abs_error']}",
                    flush=True,
                )
    return {
        "target": str(target_path.resolve()),
        "draft": str(draft_path.resolve()),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "native_source_sha256": native_source_hashes(*NATIVE_SOURCES),
        "versions": package_versions("mlx", "mlx-lm", "numpy"),
        "capture_layer_ids": draft.config.capture_layer_ids,
        "draft_layers": draft.config.num_hidden_layers,
        "reference_final_norm_applied": draft.config.num_target_layers - 1
        in draft.config.target_layer_ids,
        "cases": rows,
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "--output must name a new file, so a failed run cannot leave a stale pass"
        )
    result = qualify(args.target, args.draft, args.reference)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
