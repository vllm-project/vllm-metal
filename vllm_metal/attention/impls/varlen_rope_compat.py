# SPDX-License-Identifier: Apache-2.0
# Per-request RoPE helper for packed / unified forward passes.

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.rope_utils import (
    Llama3RoPE,
    ProportionalRoPE,
    SuScaledRoPE,
    YarnRoPE,
)
from mlx_vlm.models.lfm3.language import RotaryEmbedding as Lfm3RotaryEmbedding

_VECTOR_OFFSET_ROPE_TYPES = (
    nn.RoPE,
    Llama3RoPE,
    ProportionalRoPE,
    SuScaledRoPE,
    YarnRoPE,
    Lfm3RotaryEmbedding,
)


def _apply_single_token_batched_rope(
    rope_fn: Callable[..., mx.array],
    x: mx.array,
    offsets: mx.array,
) -> mx.array:
    """Apply RoPE to packed decode rows as one native batch.

    ``x`` is ``(1, heads, segment_count, head_dim)`` and each segment is one
    token, so ``offsets`` must be the vector ``(segment_count,)``.
    """
    batched = mx.transpose(x, (2, 1, 0, 3))
    rotated = rope_fn(batched, offset=offsets)
    return mx.transpose(rotated, (2, 1, 0, 3))


def apply_precomputed_mrope(
    attn_module: object,
    queries: mx.array,
    keys: mx.array,
    position_embeddings: tuple[mx.array, mx.array],
) -> tuple[mx.array, mx.array]:
    """Apply caller-precomputed M-RoPE ``(cos, sin)`` embeddings to Q/K.

    Some VLM attention modules receive the rotary embeddings from their parent
    language model instead of exposing a ``rope`` or ``rotary_emb`` callable on
    the attention layer itself.  Keep that model-specific apply policy in this
    compat module so SDPA projection/cache code can stay model-agnostic.
    """
    cos, sin = position_embeddings

    rope_parameters = getattr(attn_module, "rope_parameters", None)
    if rope_parameters is not None and "mrope_section" in rope_parameters:
        from mlx_vlm.models.paddleocr_vl.language import (
            apply_multimodal_rotary_pos_emb,
        )

        return apply_multimodal_rotary_pos_emb(
            queries,
            keys,
            cos,
            sin,
            rope_parameters["mrope_section"],
        )

    raise NotImplementedError(
        f"Attention module {type(attn_module).__name__} received precomputed "
        "M-RoPE embeddings but does not expose rope_parameters['mrope_section']."
    )


def apply_attention_rope(
    attn_module: object,
    queries: mx.array,
    keys: mx.array,
    cu_seqlens: list[int],
    offsets: list[int] | None = None,
    apply_keys: bool = True,
    *,
    positions: list[mx.array | None] | None = None,
    position_embeddings: tuple[mx.array, mx.array] | None = None,
    use_rope: bool = True,
) -> tuple[mx.array, mx.array]:
    """Apply the attention module's RoPE contract to packed Q/K tensors.

    Caller-precomputed embeddings apply only to modules without their own
    ``rotary_emb``; a module that has one rotates at the paged positions.
    Otherwise, modules that explicitly set ``use_rope`` to ``False``, or whose
    attention contract disables RoPE, keep Q/K unchanged. A missing rotary
    implementation without that opt-out remains an error.
    """
    if (
        position_embeddings is not None
        and getattr(attn_module, "rotary_emb", None) is None
    ):
        rotated_q, rotated_k = apply_precomputed_mrope(
            attn_module, queries, keys, position_embeddings
        )
        return rotated_q, (rotated_k if apply_keys else keys)

    if not use_rope or getattr(attn_module, "use_rope", None) is False:
        return queries, keys

    if not hasattr(attn_module, "rope") and not hasattr(attn_module, "rotary_emb"):
        raise NotImplementedError(
            f"Attention module {type(attn_module).__name__} does not have a "
            "'rope' or 'rotary_emb' attribute."
        )

    return apply_packed_rope(
        attn_module,
        queries,
        keys,
        cu_seqlens,
        offsets=offsets,
        apply_keys=apply_keys,
        positions=positions,
    )


def apply_packed_rope(
    attn_module: object,
    queries: mx.array,
    keys: mx.array,
    cu_seqlens: list[int],
    offsets: list[int] | None = None,
    apply_keys: bool = True,
    *,
    positions: list[mx.array | None] | None = None,
) -> tuple[mx.array, mx.array]:
    """Apply per-request RoPE for packed sequences.

    Each segment delimited by ``cu_seqlens`` gets its own RoPE application.
    When *offsets* is ``None`` every segment starts at position 0 (pure
    prefill).  For unified prefill+decode batches, decode segments carry
    ``offset=seq_len`` while prefill segments keep ``offset=0``.

    When *positions* is supplied, an entry of ``positions[i]`` that is not
    ``None`` takes precedence over ``offsets[i]`` and is fed to the
    M-RoPE rotary embedding directly as the ``(3, 1, seg_len)`` position
    array.  This is the path multimodal prefill takes: the caller computes
    Qwen3-VL M-RoPE positions on the full prompt then slices the relevant
    chunk for this segment.  Caller-supplied positions are only honored on
    the M-RoPE path (``attn_module.rotary_emb``); the mlx_lm ``rope(x,
    offset=)`` API has no position-array slot and raises if combined.

    When ``apply_keys`` is False, keys are returned unchanged (used by
    YOCO KV sharing where keys arrive already RoPE'd from a prior layer).

    Supports both mlx_lm's ``rope(x, offset=)`` API and mlx_vlm's
    ``rotary_emb.apply_rotary(q, k, position_ids)`` M-RoPE API (Qwen3-VL,
    Qwen3.5).
    """
    rope_fn = getattr(attn_module, "rope", None)
    rotary_emb = getattr(attn_module, "rotary_emb", None) if rope_fn is None else None

    segment_count = len(cu_seqlens) - 1
    if (
        rope_fn is not None
        and positions is None
        and segment_count > 1
        and queries.shape[0] == 1
        and queries.shape[2] == segment_count
        and (not apply_keys or keys.shape[2] == segment_count)
        and all(cu_seqlens[i] == i for i in range(segment_count + 1))
        and isinstance(rope_fn, _VECTOR_OFFSET_ROPE_TYPES)
    ):
        # Batch packed decode rows while preserving each row's absolute offset.
        batch_offsets = (
            mx.zeros((segment_count,), dtype=mx.int32)
            if offsets is None
            else mx.array(offsets, dtype=mx.int32)
        )
        rotated_q = _apply_single_token_batched_rope(rope_fn, queries, batch_offsets)
        if not apply_keys:
            return rotated_q, keys
        rotated_k = _apply_single_token_batched_rope(rope_fn, keys, batch_offsets)
        return rotated_q, rotated_k

    if rotary_emb is not None:
        # Each token rotates independently through the model's own M-RoPE.
        apply_rotary = getattr(rotary_emb, "apply_rotary", None)
        if apply_rotary is None:
            raise NotImplementedError(
                f"Attention module {type(attn_module).__name__} exposes a "
                f"rotary_emb ({type(rotary_emb).__name__}) without "
                "apply_rotary(q, k, position_ids); only mlx_vlm "
                "MRoPERotaryEmbedding-style M-RoPE is supported."
            )
        position_ids = _packed_mrope_positions(cu_seqlens, offsets, positions)
        rotated_q, rotated_k = apply_rotary(queries, keys, position_ids)
        return rotated_q, (rotated_k if apply_keys else keys)

    q_parts = []
    k_parts = []
    for i in range(segment_count):
        start = cu_seqlens[i]
        end = cu_seqlens[i + 1]
        off = offsets[i] if offsets is not None else 0
        # mlx_lm API: rope(x, offset=off) → rotated_x
        if positions is not None and positions[i] is not None:
            raise NotImplementedError(
                "apply_packed_rope: caller-provided positions are only "
                "supported for M-RoPE (rotary_emb); the mlx_lm rope(x, "
                "offset=) API has no position-array slot."
            )
        q_parts.append(rope_fn(queries[:, :, start:end, :], offset=off))
        if apply_keys:
            k_parts.append(rope_fn(keys[:, :, start:end, :], offset=off))

    rotated_q = mx.concatenate(q_parts, axis=2) if q_parts else queries
    rotated_k = mx.concatenate(k_parts, axis=2) if apply_keys and k_parts else keys
    return rotated_q, rotated_k


_NYTRO_POSITIONS_FN = None
_NYTRO_POSITIONS_LOADED = False


def _load_nytro_positions():
    """Optionally load a SHA-256-verified Nytro C11 varlen position kernel."""
    global _NYTRO_POSITIONS_FN, _NYTRO_POSITIONS_LOADED
    if _NYTRO_POSITIONS_LOADED:
        return _NYTRO_POSITIONS_FN
    _NYTRO_POSITIONS_LOADED = True
    import ctypes
    import hashlib
    import json
    import os
    from pathlib import Path

    raw_dir = os.environ.get("VLLM_METAL_NYTRO_POSITIONS_DIR", "").strip()
    if not raw_dir:
        return None
    try:
        d = Path(raw_dir)
        manifest_path = d / "positions_varlen.native-manifest.json"
        if not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field, filename in (
            ("pyvir", "positions_varlen.pyvir"),
            ("pyrcert", "positions_varlen.pyrcert"),
            ("shared_lib", manifest["shared_lib"]),
        ):
            if hashlib.sha256((d / filename).read_bytes()).hexdigest() != manifest[f"{field}_sha256"]:
                return None
        lib = ctypes.CDLL(str(d / manifest["shared_lib"]))
        fn = lib.positions_varlen_positions_varlen_rt
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
        ]
        fn.restype = ctypes.c_int
        _NYTRO_POSITIONS_FN = fn
    except Exception:
        _NYTRO_POSITIONS_FN = None
    return _NYTRO_POSITIONS_FN


def _packed_mrope_positions(
    cu_seqlens: list[int],
    offsets: list[int] | None,
    positions: list[mx.array | None] | None,
) -> mx.array:
    """``(3, 1, total_len)`` M-RoPE position ids for a packed batch.

    Segment ``i`` takes ``positions[i]`` when given (multimodal prefill), else
    ``arange(offsets[i], offsets[i] + len)`` on every section. Built on the
    host when no segment carries caller positions, the decode case.
    """
    segment_count = len(cu_seqlens) - 1
    lengths = [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(segment_count)]
    starts = offsets if offsets is not None else [0] * segment_count
    if positions is None or all(p is None for p in positions):
        nytro_fn = _load_nytro_positions()
        if nytro_fn is not None and segment_count >= 0:
            import ctypes

            total_len = cu_seqlens[-1]
            if (
                total_len >= 0
                and cu_seqlens[0] == 0
                and all(n >= 0 for n in lengths)
            ):
                cu_arr = np.asarray(cu_seqlens, dtype=np.int32)
                starts_arr = np.asarray(starts, dtype=np.int32)
                flat = np.empty((total_len,), dtype=np.int32)
                ret = ctypes.c_int64()
                rc = nytro_fn(
                    cu_arr.ctypes.data, cu_arr.size,
                    starts_arr.ctypes.data, starts_arr.size,
                    flat.ctypes.data, flat.size,
                    segment_count,
                    ctypes.byref(ret),
                )
                if rc == 0 and ret.value == total_len:
                    return mx.broadcast_to(mx.array(flat)[None, None, :], (3, 1, flat.size))
        ranges = [
            np.arange(start, start + n, dtype=np.int32)
            for start, n in zip(starts, lengths, strict=True)
        ]
        flat = np.concatenate(ranges) if ranges else np.zeros((0,), dtype=np.int32)
        return mx.broadcast_to(mx.array(flat)[None, None, :], (3, 1, flat.size))
    parts: list[mx.array] = []
    for i in range(segment_count):
        pos = positions[i]
        if pos is None:
            ids = mx.arange(starts[i], starts[i] + lengths[i], dtype=mx.int32)
            pos = mx.broadcast_to(ids[None, None, :], (3, 1, lengths[i]))
        parts.append(pos)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
