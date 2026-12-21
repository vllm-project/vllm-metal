# SPDX-License-Identifier: Apache-2.0
"""Apply upstream RoPE caches to packed Q/K in one precompiled Metal dispatch."""

from functools import cache

import torch
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding


@cache
def _rope_library():
    from vllm_metal import envs
    from vllm_metal.metal.build import prepare_metallib

    path = prepare_metallib(
        "rope_kern", build_from_source=envs.VLLM_METAL_BUILD_FROM_SOURCE
    )
    return torch.mps.load_metallib(path)


@cache
def _kernel(dtype, prefix="rope_qk"):
    library = _rope_library()
    suffix = "fp16" if dtype == torch.float16 else "bf16"
    return library, getattr(library, f"{prefix}_{suffix}")


def _supports_rope(layer, positions, query, key):
    return (
        key is not None
        and layer.is_neox_style
        and layer.rotary_dim == layer.head_size
        and query.device.type == "mps"
        and query.dtype in (torch.float16, torch.bfloat16)
        and key.dtype == query.dtype
        and key.device == query.device
        and positions.device == query.device
        and positions.dtype == torch.int64
        and query.stride(-1) == 1
        and key.stride(-1) == 1
    )


def apply_rope(positions, query, key, cos_sin_cache, head_size):
    if positions.numel() == 0:
        return query, key
    positions = positions.flatten().contiguous()
    q = query.reshape(positions.numel(), -1)
    k = key.reshape(positions.numel(), -1)
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    _, kernel = _kernel(q.dtype)
    kernel(
        q,
        k,
        cos_sin_cache,
        positions,
        out_q,
        out_k,
        (q.shape[1], k.shape[1], head_size, q.stride(0), k.stride(0)),
        threads=((q.shape[1] + k.shape[1]) // 2, len(q), 1),
        group_size=(256, 1, 1),
    )
    return out_q.view(query.shape), out_k.view(key.shape)


def apply_mrope(
    positions,
    query,
    key,
    cos_sin_cache,
    head_size,
    mrope_section,
    mrope_interleaved=False,
):
    num_tokens = positions.shape[-1]
    if num_tokens == 0:
        return query, key
    if positions.stride(-1) != 1:
        positions = positions.contiguous()
    pos_dim_stride = positions.stride(0) if positions.ndim == 2 else 0
    sec_t, sec_h, sec_w = mrope_section if pos_dim_stride else (0, 0, 0)
    q = query.reshape(num_tokens, -1)
    k = key.reshape(num_tokens, -1)
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    _, kernel = _kernel(q.dtype, "mrope_qk")
    kernel(
        q,
        k,
        cos_sin_cache,
        positions,
        out_q,
        out_k,
        (
            q.shape[1],
            k.shape[1],
            head_size,
            q.stride(0),
            k.stride(0),
            pos_dim_stride,
            sec_t,
            sec_h,
            sec_w,
            int(mrope_interleaved),
        ),
        threads=((q.shape[1] + k.shape[1]) // 2, num_tokens, 1),
        group_size=(256, 1, 1),
    )
    return out_q.view(query.shape), out_k.view(key.shape)


@RotaryEmbedding.register_oot
class MPSRotaryEmbedding(RotaryEmbedding):
    def forward_native(self, positions, query, key=None):
        if not _supports_rope(self, positions, query, key):
            return super().forward_native(positions, query, key)
        return apply_rope(
            positions,
            query,
            key,
            self._match_cos_sin_cache_dtype(query),
            self.head_size,
        )

    forward_oot = forward_native


@MRotaryEmbedding.register_oot
class MPSMRotaryEmbedding(MRotaryEmbedding):
    rope_is_inplace = False

    def forward_native(self, positions, query, key=None, offsets=None):
        if (
            offsets is not None
            or not _supports_rope(self, positions, query, key)
            or positions.ndim not in (1, 2)
            or (
                positions.ndim == 2
                and (
                    positions.shape[0] != 3
                    or not self.mrope_section
                    or len(self.mrope_section) != 3
                )
            )
        ):
            return super().forward_native(positions, query, key, offsets)
        return apply_mrope(
            positions,
            query,
            key,
            self._match_cos_sin_cache_dtype(query),
            self.head_size,
            self.mrope_section,
            self.mrope_interleaved,
        )

    forward_oot = forward_native
