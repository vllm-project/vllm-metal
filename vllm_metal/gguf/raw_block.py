# SPDX-License-Identifier: Apache-2.0
"""Raw-block GGUF tensors executed by custom Metal kernels.

Q2_K, Q3_K, and Q6_K use 16-element sub-groups, which MLX's affine
representation (group_size 32/64/128) cannot express, so the weight keeps its
raw GGUF block bytes in memory and computes through ``mx.fast.metal_kernel``
programs instead (#761). The contract mirrors
:class:`~vllm_metal.gguf.mlx_native.GGUFMLXQuantizedTensor`: ``qweight``
holds the packed bytes, ``qweight_type`` the GGUF enum, and computation never
materializes a persistent dense copy — the large-batch matmul path
dequantizes transiently for one GEMM and frees the copy with the graph.

A Q2_K superblock is 84 bytes for 256 weights: sixteen bytes packing a 4-bit
sub-scale and 4-bit sub-min per group, 64 two-bit code bytes ``qs``, an fp16
``d``, and an fp16 ``dmin``. Element ``e`` of group ``g = e/16`` decodes as
``d*(sc[g]&0xF)*q - dmin*(sc[g]>>4)`` with
``q = (qs[(e/128)*32 + e%32] >> (2*((e/32)%4))) & 3``.

A Q3_K superblock is 110 bytes for 256 weights: 32 high-bit bytes ``hmask``,
64 two-bit code bytes ``qs``, twelve bytes packing sixteen 6-bit sub-scales,
and an fp16 ``d``. Element ``e`` of group ``g = e/16`` decodes as
``d*sc[g]*(low2 - ((1-hbit)<<2))`` where ``low2`` shares Q2_K's ``qs``
layout, ``hbit`` is bit ``e/32`` of ``hmask[e%32]``, and ``sc[g]`` is the
6-bit sub-scale minus 32.

A Q6_K superblock is 210 bytes for 256 weights: 128 low-nibble bytes ``ql``,
64 high-2-bit bytes ``qh``, sixteen int8 sub-scales, and an fp16 ``d``.
Element ``e`` of half ``c`` decodes as
``d * sc[(c*128+e)/16] * (int(low4 | high2 << 4) - 32)`` with
``low4 = e < 64 ? ql[c*64+e] & 0xF : ql[c*64+e-64] >> 4`` and
``high2 = (qh[c*32 + e%32] >> (2*(e/32))) & 3``.

An IQ3_XXS superblock is 98 bytes for 256 weights: an fp16 ``d``, 64 grid
index bytes ``qs``, and eight little-endian uint32 words ``aux``, one per
32-element group. Its grid magnitudes are not evenly spaced, so an exact MLX
affine repack, with at least 6-bit codes, takes more than twice the memory of
these blocks. Element ``e`` of group ``g = e/32`` decodes as
``db * grid[qs[e/4]][e%4] * sign`` with
``db = d * (0.5 + (aux[g] >> 28)) * 0.5``; ``sign`` is bit ``e%8`` of
``ksigns[(aux[g] >> (7*((e%32)/8))) & 0x7F]``, set meaning negative.

An IQ2_S superblock is 82 bytes for 256 weights: an fp16 ``d``, 32 low
grid-index bytes ``qs``, 32 sign bytes, eight ``qh`` bytes with the two high
index bits of each 8-element chunk, and eight bytes of 4-bit scales, one per
16 elements. Its grid magnitudes 8, 25 and 43 are not evenly spaced, so it
stays in raw blocks like IQ3_XXS. Element ``e`` of chunk ``c = e/8`` decodes
as ``db * grid[qs[c] | ((qh[c/4] >> 2*(c%4)) & 3) << 8][e%8] * sign`` with
``db = d * (0.5 + sc[e/16]) * 0.25``, where ``sc[h]`` is nibble ``h%2`` of
``scales[h/2]``; ``sign`` is bit ``e%8`` of ``signs[c]``, set meaning
negative.

An IQ2_XS superblock is 74 bytes for 256 weights: an fp16 ``d``, 32
little-endian uint16 ``qs``, one per 8-element chunk, and IQ2_S's eight bytes
of 4-bit scales. Element ``e`` of chunk ``c = e/8`` decodes as
``db * grid[qs[c] & 511][e%8] * sign`` with IQ2_S's ``db``; ``sign`` is bit
``e%8`` of ``ksigns[qs[c] >> 9]``.

An IQ2_XXS superblock is 66 bytes for 256 weights: an fp16 ``d`` and two
little-endian uint32 words per 32-element group ``g``. The first holds four
grid-index bytes, one per 8-element chunk; the second holds four 7-bit sign
indices and, in its top four bits, the scale. Element ``e`` decodes as
``db * grid[byte (e%32)/8 of word 0][e%8] * sign`` with
``db = d * (0.5 + (aux >> 28)) * 0.25``, ``aux`` being word 1; ``sign`` is bit
``e%8`` of ``ksigns[(aux >> (7*((e%32)/8))) & 0x7F]``.

An IQ3_S superblock is 110 bytes for 256 weights: an fp16 ``d``, 64 low
grid-index bytes ``qs``, eight ``qh`` bytes with the high index bit, 32 sign
bytes, and four bytes of 4-bit scales, one per 32 elements. Element ``e`` of
group ``g = e/32``, chunk ``l = (e%32)/8`` and half ``h = (e%8)/4`` decodes as
``db * grid[qs[8*g + 2*l + h] | ((qh[g] >> (2*l + h)) & 1) << 8][e%4] * sign``
with ``db = d * (1 + 2*sc[g])``; ``sign`` is bit ``e%8`` of
``signs[4*g + l]``. The generic loader repacks IQ3_S to MLX affine codes; a
model loader can keep the blocks raw instead, at 1/1.75 of that memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS

import vllm_metal.envs as envs
from vllm_metal.metal import _read_v2_metal_source

# qtypes executed from raw GGUF block bytes by the kernels below (#761).
_RAW_KERNEL_BITS: dict[GGMLQuantizationType, int] = {
    GGMLQuantizationType.Q2_K: 2,
    GGMLQuantizationType.Q3_K: 3,
    GGMLQuantizationType.Q6_K: 6,
    GGMLQuantizationType.IQ3_XXS: 3,
    GGMLQuantizationType.IQ2_S: 2,
    GGMLQuantizationType.IQ2_XS: 2,
    GGMLQuantizationType.IQ2_XXS: 2,
    GGMLQuantizationType.IQ3_S: 3,
}
RAW_KERNEL_GGUF_TYPES = frozenset(_RAW_KERNEL_BITS)


def _metal_uint8_table(name: str, values: np.ndarray) -> str:
    body = ", ".join(str(int(v)) for v in values)
    return f"constant uint8_t {name}[{values.size}] = {{{body}}};\n"


def _metal_grid_words(name: str, grid: np.ndarray) -> str:
    # One row of eight magnitudes packed little-endian into two uint32 words,
    # so an 8-element chunk takes two loads.
    words = np.asarray(grid, dtype=np.uint8).reshape(-1).view("<u4")
    body = ", ".join(str(int(v)) for v in words)
    return f"constant uint {name}[{words.size}] = {{{body}}};\n"


# Lookup tables, taken from gguf-py so they match the oracle. The 128 sign
# bytes (bit i set = element i negative) serve IQ3_XXS, IQ2_XS and IQ2_XXS.
_IQ_SIGNS = _metal_uint8_table(
    "kIqSigns", np.frombuffer(IQ2_XXS.ksigns, dtype=np.uint8)
)
# IQ3_XXS: 256 grid rows of four magnitudes.
IQ3_XXS.init_grid()
_IQ3XXS_HEADER = (
    _metal_uint8_table(
        "kIq3xxsGrid", np.asarray(IQ3_XXS.grid, dtype=np.uint8).reshape(-1)
    )
    + _IQ_SIGNS
)
# IQ2_S, IQ2_XS and IQ2_XXS: 1024, 512 and 256 rows of eight magnitudes.
IQ2_S.init_grid()
IQ2_XS.init_grid()
IQ2_XXS.init_grid()
# IQ3_S: 512 grid rows of four magnitudes.
IQ3_S.init_grid()
_KERNEL_HEADERS: dict[GGMLQuantizationType, str] = {
    GGMLQuantizationType.IQ3_XXS: _IQ3XXS_HEADER,
    GGMLQuantizationType.IQ3_S: _metal_uint8_table(
        "kIq3sGrid", np.asarray(IQ3_S.grid, dtype=np.uint8).reshape(-1)
    ),
    GGMLQuantizationType.IQ2_S: _metal_grid_words("kIq2sGrid", IQ2_S.grid),
    GGMLQuantizationType.IQ2_XS: _metal_grid_words("kIq2xsGrid", IQ2_XS.grid)
    + _IQ_SIGNS,
    GGMLQuantizationType.IQ2_XXS: _metal_grid_words("kIq2xxsGrid", IQ2_XXS.grid)
    + _IQ_SIGNS,
}

# SIMD QMV slows sharply above this batch size versus dequantize + GEMM.
_QMV_MAX_BATCH = 8

_Q2K_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 84;
    uint sc = b[e / 16];
    float d = float(as_type<half>(((device const uint16_t*)(b + 80))[0]));
    float dmin = float(as_type<half>(((device const uint16_t*)(b + 82))[0]));
    uint q = (b[16 + (e / 128) * 32 + (e % 32)] >> (2 * ((e / 32) % 4))) & 3;
    out[elem] =
        static_cast<T>(d * float(sc & 0x0F) * float(q) - dmin * float(sc >> 4));
"""

_Q3K_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 110;
    uint g = e / 16;
    float d = float(as_type<half>(((device const uint16_t*)(b + 108))[0]));
    uint low2 = (b[32 + (e / 128) * 32 + (e % 32)] >> (2 * ((e / 32) % 4))) & 3;
    uint hbit = (b[e % 32] >> (e / 32)) & 1;
    int q = int(low2) - int((1 - hbit) << 2);
    uint lo = (g < 8) ? (b[96 + g] & 0x0F) : (b[96 + g - 8] >> 4);
    uint hi = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
    int sc = int(lo | (hi << 4)) - 32;
    out[elem] = static_cast<T>(d * float(sc) * float(q));
"""

_Q6K_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint within = elem % 256;
    uint half_idx = within / 128;
    uint e = within % 128;
    device const uint8_t* b = blocks + (size_t)block * 210;
    device const uint8_t* ql = b + half_idx * 64;
    device const uint8_t* qh = b + 128 + half_idx * 32;
    device const int8_t* sc = (device const int8_t*)(b + 192);
    float d = float(as_type<half>(((device const uint16_t*)(b + 208))[0]));
    uint lowbyte = ql[e & 63];
    uint low4 = (e < 64) ? (lowbyte & 0x0F) : (lowbyte >> 4);
    uint high2 = (qh[e & 31] >> (2 * (e / 32))) & 3;
    int q = int(low4 | (high2 << 4)) - 32;
    out[elem] = static_cast<T>(d * float(sc[within / 16]) * float(q));
"""

_IQ3XXS_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 98;
    float d = float(as_type<half>(((device const uint16_t*)b)[0]));
    // 98-byte blocks leave aux unaligned for a uint32 load, so assemble it.
    device const uint8_t* w = b + 66 + 4 * (e / 32);
    uint aux = uint(w[0]) | (uint(w[1]) << 8) | (uint(w[2]) << 16)
        | (uint(w[3]) << 24);
    float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    float mag = float(kIq3xxsGrid[uint(b[2 + e / 4]) * 4 + e % 4]);
    uint signs = kIqSigns[(aux >> (7 * ((e % 32) / 8))) & 0x7F];
    float v = db * mag;
    out[elem] = static_cast<T>(((signs >> (e % 8)) & 1) ? -v : v);
"""

_IQ2S_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 82;
    float d = float(as_type<half>(((device const uint16_t*)b)[0]));
    uint c = e / 8;
    uint sc = (b[74 + e / 32] >> (4 * ((e / 16) % 2))) & 0x0F;
    float db = d * (0.5f + float(sc)) * 0.25f;
    uint idx = uint(b[2 + c])
        | (((uint(b[66 + c / 4]) >> (2 * (c % 4))) & 3) << 8);
    uint word = kIq2sGrid[idx * 2 + (e % 8) / 4];
    float v = db * float((word >> (8 * (e % 4))) & 0xFF);
    out[elem] = static_cast<T>(((b[34 + c] >> (e % 8)) & 1) ? -v : v);
"""

_IQ2XS_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 74;
    float d = float(as_type<half>(((device const uint16_t*)b)[0]));
    uint q = ((device const uint16_t*)(b + 2))[e / 8];
    uint sc = (b[66 + e / 32] >> (4 * ((e / 16) % 2))) & 0x0F;
    float db = d * (0.5f + float(sc)) * 0.25f;
    uint word = kIq2xsGrid[(q & 511) * 2 + (e % 8) / 4];
    float v = db * float((word >> (8 * (e % 4))) & 0xFF);
    uint signs = kIqSigns[q >> 9];
    out[elem] = static_cast<T>(((signs >> (e % 8)) & 1) ? -v : v);
"""

_IQ2XXS_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 66;
    float d = float(as_type<half>(((device const uint16_t*)b)[0]));
    // 66-byte blocks leave the group's words unaligned for a uint32 load,
    // so assemble the sign/scale word from bytes.
    device const uint8_t* q = b + 2 + 8 * (e / 32);
    uint aux = uint(q[4]) | (uint(q[5]) << 8) | (uint(q[6]) << 16)
        | (uint(q[7]) << 24);
    float db = d * (0.5f + float(aux >> 28)) * 0.25f;
    uint k = (e % 32) / 8;
    uint word = kIq2xxsGrid[uint(q[k]) * 2 + (e % 8) / 4];
    float v = db * float((word >> (8 * (e % 4))) & 0xFF);
    uint signs = kIqSigns[(aux >> (7 * k)) & 0x7F];
    out[elem] = static_cast<T>(((signs >> (e % 8)) & 1) ? -v : v);
"""

_IQ3S_DEQUANT_SOURCE = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n[0]) return;
    uint block = elem / 256;
    uint e = elem % 256;
    device const uint8_t* b = blocks + (size_t)block * 110;
    float d = float(as_type<half>(((device const uint16_t*)b)[0]));
    uint g = e / 32;
    uint l = (e % 32) / 8;
    uint h = (e % 8) / 4;
    uint sc = (b[106 + g / 2] >> (4 * (g % 2))) & 0x0F;
    float db = d * (1.0f + 2.0f * float(sc));
    uint idx = uint(b[2 + 8 * g + 2 * l + h])
        | (((uint(b[66 + g]) >> (2 * l + h)) & 1) << 8);
    float v = db * float(kIq3sGrid[idx * 4 + e % 4]);
    out[elem] = static_cast<T>(((b[74 + 4 * g + l] >> (e % 8)) & 1) ? -v : v);
"""

# Shared QMV skeleton: one 256-thread threadgroup per row. Thread t strides
# the row's 16-element groups; a per-qtype body decodes each group once and
# accumulates into acc[NB] for all NB batch rows, then a two-stage reduction
# per batch row writes y[batch, row].
_QMV_PROLOGUE = """
    uint row = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint blocks_per_row = dims[0];
    uint out_features = dims[1];
    uint total_groups = blocks_per_row * 16;
    float acc[NB];
    for (uint batch = 0; batch < NB; ++batch) acc[batch] = 0.0f;
    for (uint g = t; g < total_groups; g += 256) {
        uint blk = g / 16;
        uint grp = g % 16;
"""

_QMV_EPILOGUE = """
    }
    threadgroup float shared[8 * NB];
    uint sg = t / 32;
    for (uint batch = 0; batch < NB; ++batch) {
        float ssum = simd_sum(acc[batch]);
        if ((t & 31) == 0) shared[sg * NB + batch] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < NB) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += shared[i * NB + t];
        y[(size_t)t * out_features + row] = total;
    }
"""

_Q2K_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 84;
        uint scm = b[grp];
        float d = float(as_type<half>(((device const uint16_t*)(b + 80))[0]));
        float dmin = float(as_type<half>(((device const uint16_t*)(b + 82))[0]));
        float s = d * float(scm & 0x0F);
        float m = dmin * float(scm >> 4);
        uint shift = 2 * ((grp / 2) % 4);
        device const uint8_t* qb = b + 16 + (grp / 8) * 32 + (grp % 2) * 16;
        float w[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            w[i] = float((qb[i] >> shift) & 3);
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                part += xg[i] * w[i];
                xsum += xg[i];
            }
            acc[batch] += s * part - m * xsum;
        }
"""

_Q3K_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 110;
        float d = float(as_type<half>(((device const uint16_t*)(b + 108))[0]));
        uint lo = (grp < 8) ? (b[96 + grp] & 0x0F) : (b[96 + grp - 8] >> 4);
        uint hi = (b[104 + grp % 4] >> (2 * (grp / 4))) & 3;
        float sc = d * float(int(lo | (hi << 4)) - 32);
        uint shift = 2 * ((grp / 2) % 4);
        uint hbit = grp / 2;
        device const uint8_t* qb = b + 32 + (grp / 8) * 32 + (grp % 2) * 16;
        device const uint8_t* hb = b + (grp % 2) * 16;
        float w[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            int low2 = int((qb[i] >> shift) & 3);
            int hset = (hb[i] >> hbit) & 1;
            w[i] = sc * float(low2 - ((1 - hset) << 2));
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += part;
        }
"""

_Q6K_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 210;
        uint half_idx = grp / 8;
        uint e0 = (grp % 8) * 16;
        device const uint8_t* ql = b + half_idx * 64;
        device const uint8_t* qh = b + 128 + half_idx * 32;
        float d = float(as_type<half>(((device const uint16_t*)(b + 208))[0]));
        float s = d * float(((device const int8_t*)(b + 192))[grp]);
        uint shift = 2 * (e0 / 32);
        bool lowside = e0 < 64;
        device const uint8_t* qlb = ql + (e0 & 63);
        device const uint8_t* qhb = qh + (e0 & 31);
        float w[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint low4 = lowside ? (qlb[i] & 0x0F) : (qlb[i] >> 4);
            uint high2 = (qhb[i] >> shift) & 3;
            w[i] = float(int(low4 | (high2 << 4)) - 32);
        }
        uint x_offset = blk * 256 + half_idx * 128 + e0;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += s * part;
        }
"""

_IQ3XXS_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 98;
        float d = float(as_type<half>(((device const uint16_t*)b)[0]));
        device const uint8_t* wa = b + 66 + 4 * (grp / 2);
        uint aux = uint(wa[0]) | (uint(wa[1]) << 8) | (uint(wa[2]) << 16)
            | (uint(wa[3]) << 24);
        float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        // This 16-element half of the 32-element group uses sign chunks
        // 2*(grp%2) and 2*(grp%2)+1, 7 bits each.
        uint sh = 14 * (grp % 2);
        uint s0 = kIqSigns[(aux >> sh) & 0x7F];
        uint s1 = kIqSigns[(aux >> (sh + 7)) & 0x7F];
        device const uint8_t* qs = b + 2 + grp * 4;
        float w[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            float mag = float(kIq3xxsGrid[uint(qs[i / 4]) * 4 + i % 4]);
            uint s = (i < 8) ? s0 : s1;
            w[i] = ((s >> (i % 8)) & 1) ? -mag : mag;
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += db * part;
        }
"""

_IQ2S_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 82;
        float d = float(as_type<half>(((device const uint16_t*)b)[0]));
        uint sc = (b[74 + grp / 2] >> (4 * (grp % 2))) & 0x0F;
        float db = d * (0.5f + float(sc)) * 0.25f;
        // The group's two 8-element chunks are 2*grp and 2*grp+1.
        float w[16];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            uint c = 2 * grp + h;
            uint idx = uint(b[2 + c])
                | (((uint(b[66 + c / 4]) >> (2 * (c % 4))) & 3) << 8);
            uint s = b[34 + c];
            uint lo = kIq2sGrid[idx * 2];
            uint hi = kIq2sGrid[idx * 2 + 1];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                float mag = float(((i < 4 ? lo : hi) >> (8 * (i % 4))) & 0xFF);
                w[h * 8 + i] = ((s >> i) & 1) ? -mag : mag;
            }
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += db * part;
        }
"""

_IQ2XS_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 74;
        float d = float(as_type<half>(((device const uint16_t*)b)[0]));
        uint sc = (b[66 + grp / 2] >> (4 * (grp % 2))) & 0x0F;
        float db = d * (0.5f + float(sc)) * 0.25f;
        // The group's two 8-element chunks are 2*grp and 2*grp+1.
        device const uint16_t* qs = (device const uint16_t*)(b + 2) + 2 * grp;
        float w[16];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            uint q = qs[h];
            uint s = kIqSigns[q >> 9];
            uint lo = kIq2xsGrid[(q & 511) * 2];
            uint hi = kIq2xsGrid[(q & 511) * 2 + 1];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                float mag = float(((i < 4 ? lo : hi) >> (8 * (i % 4))) & 0xFF);
                w[h * 8 + i] = ((s >> i) & 1) ? -mag : mag;
            }
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += db * part;
        }
"""

_IQ2XXS_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 66;
        float d = float(as_type<half>(((device const uint16_t*)b)[0]));
        device const uint8_t* q = b + 2 + 8 * (grp / 2);
        uint aux = uint(q[4]) | (uint(q[5]) << 8) | (uint(q[6]) << 16)
            | (uint(q[7]) << 24);
        float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        // This 16-element half of the 32-element group is chunks
        // 2*(grp%2) and 2*(grp%2)+1.
        float w[16];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            uint k = 2 * (grp % 2) + h;
            uint s = kIqSigns[(aux >> (7 * k)) & 0x7F];
            uint lo = kIq2xxsGrid[uint(q[k]) * 2];
            uint hi = kIq2xxsGrid[uint(q[k]) * 2 + 1];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                float mag = float(((i < 4 ? lo : hi) >> (8 * (i % 4))) & 0xFF);
                w[h * 8 + i] = ((s >> i) & 1) ? -mag : mag;
            }
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += db * part;
        }
"""

_IQ3S_QMV_BODY = """
        device const uint8_t* b =
            blocks + ((size_t)row * blocks_per_row + blk) * 110;
        float d = float(as_type<half>(((device const uint16_t*)b)[0]));
        // This 16-element half of 32-element group g32 holds chunks 2h and 2h+1.
        uint g32 = grp / 2;
        uint h = grp % 2;
        uint sc = (b[106 + g32 / 2] >> (4 * (g32 % 2))) & 0x0F;
        float db = d * (1.0f + 2.0f * float(sc));
        uint qh = b[66 + g32];
        device const uint8_t* qs = b + 2 + 8 * g32 + 4 * h;
        float w[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint l = 2 * h + i / 8;
            uint j = i % 8;
            uint idx = uint(qs[(i / 8) * 2 + j / 4])
                | (((qh >> (2 * l + j / 4)) & 1) << 8);
            float mag = float(kIq3sGrid[idx * 4 + j % 4]);
            w[i] = ((b[74 + 4 * g32 + l] >> j) & 1) ? -mag : mag;
        }
        uint x_offset = blk * 256 + grp * 16;
        for (uint batch = 0; batch < NB; ++batch) {
            device const float* xg =
                x + (size_t)batch * blocks_per_row * 256 + x_offset;
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) part += xg[i] * w[i];
            acc[batch] += db * part;
        }
"""

# mlx types metal_kernel's return as a plain object; the callable contract
# lives in its docs, so the constants carry Any.
_DEQUANT_SOURCES: dict[GGMLQuantizationType, str] = {
    GGMLQuantizationType.Q2_K: _Q2K_DEQUANT_SOURCE,
    GGMLQuantizationType.Q3_K: _Q3K_DEQUANT_SOURCE,
    GGMLQuantizationType.Q6_K: _Q6K_DEQUANT_SOURCE,
    GGMLQuantizationType.IQ3_XXS: _IQ3XXS_DEQUANT_SOURCE,
    GGMLQuantizationType.IQ2_S: _IQ2S_DEQUANT_SOURCE,
    GGMLQuantizationType.IQ2_XS: _IQ2XS_DEQUANT_SOURCE,
    GGMLQuantizationType.IQ2_XXS: _IQ2XXS_DEQUANT_SOURCE,
    GGMLQuantizationType.IQ3_S: _IQ3S_DEQUANT_SOURCE,
}
_QMV_BODIES: dict[GGMLQuantizationType, str] = {
    GGMLQuantizationType.Q2_K: _Q2K_QMV_BODY,
    GGMLQuantizationType.Q3_K: _Q3K_QMV_BODY,
    GGMLQuantizationType.Q6_K: _Q6K_QMV_BODY,
    GGMLQuantizationType.IQ3_XXS: _IQ3XXS_QMV_BODY,
    GGMLQuantizationType.IQ2_S: _IQ2S_QMV_BODY,
    GGMLQuantizationType.IQ2_XS: _IQ2XS_QMV_BODY,
    GGMLQuantizationType.IQ2_XXS: _IQ2XXS_QMV_BODY,
    GGMLQuantizationType.IQ3_S: _IQ3S_QMV_BODY,
}

# Kernel names stay unique per qtype so Metal caches them separately.
_DEQUANT_KERNELS: dict[GGMLQuantizationType, Any] = {
    qtype: mx.fast.metal_kernel(
        name=f"gguf_{qtype.name.lower()}_dequant",
        input_names=["blocks", "n"],
        output_names=["out"],
        source=source,
        header=_KERNEL_HEADERS.get(qtype, ""),
    )
    for qtype, source in _DEQUANT_SOURCES.items()
}
_QMV_KERNELS: dict[GGMLQuantizationType, Any] = {
    qtype: mx.fast.metal_kernel(
        name=f"gguf_{qtype.name.lower()}_qmv",
        input_names=["blocks", "x", "dims"],
        output_names=["y"],
        source=_QMV_PROLOGUE + body + _QMV_EPILOGUE,
        header=_KERNEL_HEADERS.get(qtype, ""),
    )
    for qtype, body in _QMV_BODIES.items()
}

# Must match the literal 256 stride in _QMV_PROLOGUE and the 8-simdgroup
# reduction in _QMV_EPILOGUE.
_KERNEL_THREADGROUP = 256

# Gather QMV for stacked experts. Each token in the input batch fetches, dequantizes,
# and performs vector-vector product with each row of each of its corresponding experts
_GATHER_QMV_PROLOGUE = """
    uint local_row = threadgroup_position_in_grid.x;
    uint assignment = threadgroup_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;
    uint blocks_per_row = dims[0];
    uint expert_rows = dims[1];
    uint row = idx[assignment] * expert_rows + local_row;
    const device float* x = xs + (size_t)assignment * blocks_per_row * 256;
    uint total_groups = blocks_per_row * 16;
    float acc[NB];
    for (uint batch = 0; batch < NB; ++batch) acc[batch] = 0.0f;
    for (uint g = t; g < total_groups; g += 256) {
        uint blk = g / 16;
        uint grp = g % 16;
"""

_GATHER_QMV_EPILOGUE = """
    }
    threadgroup float shared[8];
    float ssum = simd_sum(acc[0]);
    if ((t & 31) == 0) shared[t / 32] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += shared[i];
        y[(size_t)assignment * expert_rows + local_row] = total;
    }
"""

_GATHER_QMV_KERNELS: dict[GGMLQuantizationType, Any] = {
    qtype: mx.fast.metal_kernel(
        name=f"gguf_{qtype.name.lower()}_gather_qmv",
        input_names=["blocks", "xs", "idx", "dims"],
        output_names=["y"],
        source=_GATHER_QMV_PROLOGUE + body + _GATHER_QMV_EPILOGUE,
        header=_KERNEL_HEADERS.get(qtype, ""),
    )
    for qtype, body in _QMV_BODIES.items()
}

# The SIMD gather kernel handles more assignments before dequantization wins.
_GATHER_QMV_MAX_ASSIGNMENTS_PER_EXPERT = 8
# Largest expert stack (in weights) the batched arm dequantizes whole. Larger
# stacks (DeepSeek-V4.1: 384 x 2304 x 5120 = 4.5G weights, 9 GB in bf16) are
# dequantized a few selected experts at a time instead.
_GATHER_DENSE_MAX_ELEMENTS = 1 << 28
_GATHER_QMV_LEGACY_MAX_ASSIGNMENTS_PER_EXPERT = 2

_SIMD_LANES = 32
_SIMDGROUPS_PER_TG = 2
_SIMD_DEQUANT_THREADGROUP = 256
_SIMD_QMV_SMALL_BATCH_MAX = 4  # 4-row acc fits in registers up to B=4
_SIMD_QMV_ROWS_SMALL_BATCH = 4  # reuse x loads across 4 rows (B<=4, gather)
_SIMD_QMV_ROWS_LARGE_BATCH = 2  # halve rows for B=5..8 to bound acc registers
_FAST_QMV_QTYPES: frozenset[GGMLQuantizationType] = frozenset(
    (
        GGMLQuantizationType.Q2_K,
        GGMLQuantizationType.Q3_K,
        GGMLQuantizationType.Q6_K,
        GGMLQuantizationType.IQ3_XXS,
        GGMLQuantizationType.IQ3_S,
        GGMLQuantizationType.IQ2_S,
    )
)
# Lookup tables the SIMD kernels' IQ unpack reads (kIq3xxsGrid and kIqSigns
# come with the IQ3_XXS header).
_FAST_IQ_HEADER = (
    _KERNEL_HEADERS[GGMLQuantizationType.IQ3_XXS]
    + _KERNEL_HEADERS[GGMLQuantizationType.IQ3_S]
    + _KERNEL_HEADERS[GGMLQuantizationType.IQ2_S]
)


@lru_cache(maxsize=1)
def _fast_kernels() -> tuple[Any, Any, Any]:
    raw = _read_v2_metal_source("gguf_raw_block.metal")
    dequant = mx.fast.metal_kernel(
        name="gguf_raw_simd_dequant",
        input_names=["blocks"],
        output_names=["out"],
        source=f"#define GGUF_KERNEL_MODE 0\n{raw}\n#undef GGUF_KERNEL_MODE\n",
        header=_FAST_IQ_HEADER,
    )
    qmv = mx.fast.metal_kernel(
        name="gguf_raw_simd_qmv",
        input_names=["blocks", "x"],
        output_names=["y"],
        source=f"#define GGUF_KERNEL_MODE 1\n{raw}\n#undef GGUF_KERNEL_MODE\n",
        header=_FAST_IQ_HEADER,
    )
    gather_qmv = mx.fast.metal_kernel(
        name="gguf_raw_simd_gather_qmv",
        input_names=["blocks", "x", "idx"],
        output_names=["y"],
        source=f"#define GGUF_KERNEL_MODE 2\n{raw}\n#undef GGUF_KERNEL_MODE\n",
        header=_FAST_IQ_HEADER,
    )
    return dequant, qmv, gather_qmv


@dataclass(frozen=True, eq=False)
class GGUFRawBlockTensor:
    """A GGUF weight kept as raw block bytes and computed by Metal kernels.

    The contract consumers can rely on:

    * ``qweight`` — ``uint8`` raw block bytes, 2-D, one logical output row of
      superblocks per row.
    * ``qweight_type`` — a ``gguf.GGMLQuantizationType`` in
      :data:`RAW_KERNEL_GGUF_TYPES`.
    * logical weight is ``(out_features, in_features)``; :attr:`bits` is the
      qtype's code width (2, 3, or 6).
    * activations: :meth:`matmul` accepts float16/bfloat16/float32 ``x`` and
      returns ``x``'s dtype; :meth:`embedding` returns an explicit
      ``output_dtype``.
    """

    qweight: mx.array
    qweight_type: GGMLQuantizationType
    _use_fast_qmv: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "qweight_type", self._normalize_qtype(self.qweight_type)
        )
        self._validate_contract()
        object.__setattr__(
            self,
            "_use_fast_qmv",
            envs.VLLM_METAL_GGUF_FAST_QMV and self.qweight_type in _FAST_QMV_QTYPES,
        )

    @staticmethod
    def _normalize_qtype(value: GGMLQuantizationType | int) -> GGMLQuantizationType:
        """Coerce to a ``GGMLQuantizationType`` and require a raw-kernel qtype."""
        try:
            qweight_type = GGMLQuantizationType(value)
        except ValueError as exc:
            raise ValueError(f"Unknown GGUF quantization type: {value!r}") from exc
        if qweight_type in RAW_KERNEL_GGUF_TYPES:
            return qweight_type
        supported = ", ".join(t.name for t in _RAW_KERNEL_BITS)
        raise ValueError(
            f"Unsupported GGUF quantization type for the raw-block kernel "
            f"path: {qweight_type.name}. Raw-kernel qtypes: {supported}."
        )

    def _validate_contract(self) -> None:
        """Validate the packed byte layout against the contract."""
        _, block_bytes = GGML_QUANT_SIZES[self.qweight_type]
        if self.qweight.dtype != mx.uint8:
            raise ValueError(
                f"{self.qweight_type.name} qweight must be uint8, "
                f"got {self.qweight.dtype}"
            )
        if self.qweight.ndim != 2:
            raise ValueError(
                f"{self.qweight_type.name} qweight must be 2-D, "
                f"got {self.qweight.shape}"
            )
        row_bytes = self.qweight.shape[1]
        if row_bytes < block_bytes or row_bytes % block_bytes:
            raise ValueError(
                f"{self.qweight_type.name} row byte width {row_bytes} is not a "
                f"positive multiple of the {block_bytes}-byte superblock"
            )

    @classmethod
    def from_raw_blocks(
        cls,
        block_data: np.ndarray,
        logical_shape: tuple[int, int],
        qweight_type: GGMLQuantizationType,
    ) -> GGUFRawBlockTensor:
        """Wrap a tensor's raw GGUF block bytes without transforming them.

        ``block_data`` is the tensor's byte payload as stored in the file
        (``uint8``, ``gguf.GGUFReader`` order); ``logical_shape`` is
        ``(out_features, in_features)``. The raw source is validated before
        any reshape.
        """
        qweight_type = cls._normalize_qtype(qweight_type)
        if len(logical_shape) != 2 or any(dim < 1 for dim in logical_shape):
            raise ValueError(
                f"{qweight_type.name} logical_shape must be 2-D and positive, "
                f"got {logical_shape}"
            )
        out_features, in_features = logical_shape
        block_elems, block_bytes = GGML_QUANT_SIZES[qweight_type]
        if in_features % block_elems:
            raise ValueError(
                f"{qweight_type.name} in_features {in_features} is not a "
                f"multiple of the {block_elems}-element superblock"
            )
        if block_data.dtype != np.uint8:
            raise ValueError(
                f"{qweight_type.name} raw block data must be uint8, "
                f"got {block_data.dtype}"
            )
        expected_bytes = out_features * (in_features // block_elems) * block_bytes
        if block_data.size != expected_bytes:
            raise ValueError(
                f"{qweight_type.name} raw block data has {block_data.size} "
                f"bytes; logical shape {logical_shape} needs {expected_bytes}"
            )
        row_bytes = (in_features // block_elems) * block_bytes
        packed = np.ascontiguousarray(block_data).reshape(out_features, row_bytes)
        return cls(qweight=mx.array(packed), qweight_type=qweight_type)

    @property
    def bits(self) -> int:
        return _RAW_KERNEL_BITS[self.qweight_type]

    @property
    def out_features(self) -> int:
        return self.qweight.shape[0]

    @property
    def in_features(self) -> int:
        block_elems, block_bytes = GGML_QUANT_SIZES[self.qweight_type]
        return self.qweight.shape[1] // block_bytes * block_elems

    @property
    def logical_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def packed_shape(self) -> tuple[int, ...]:
        return tuple(self.qweight.shape)

    def matmul(self, x: mx.array) -> mx.array:
        """Compute ``x @ dequantize(self).T``; the stored weight stays packed.

        Small flattened batches run the fused qmv kernel; larger ones
        dequantize into a transient dense copy for one GEMM, which the graph
        frees afterwards (the persistent representation stays quantized).
        """
        # Reshape would silently reinterpret a divisible-but-wrong last dim,
        # so reject it here (the affine path gets this from quantized_matmul).
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"{self.qweight_type.name} matmul expects last dim "
                f"{self.in_features}, got {x.shape[-1]}"
            )
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        rows = flat.shape[0]
        if rows == 0:
            return mx.zeros((*lead, self.out_features), dtype=x.dtype)
        if rows <= _QMV_MAX_BATCH:
            out = self._qmv(flat)
        else:
            # Dequantizing straight into x's dtype keeps the GEMM there; a
            # float16 copy would promote bfloat16 activations to float32.
            dense = self._dequantize_rows(self.qweight, x.dtype)
            out = mx.matmul(flat, dense.T)
        return out.reshape(*lead, self.out_features).astype(x.dtype)

    def embedding(self, ids: mx.array, output_dtype: mx.Dtype) -> mx.array:
        """Gather and dequantize embedding rows for ``ids``.

        The row gather happens on the packed bytes, so only the selected rows
        are ever dequantized. Ids must be in range; out-of-range ids gather
        garbage rows (MLX gather has no bounds check), so callers own that
        validation.
        """
        if ids.size == 0:
            return mx.zeros((*ids.shape, self.in_features), dtype=output_dtype)
        gathered = self.qweight[ids.reshape(-1)]
        rows = self._dequantize_rows(gathered, mx.float32)
        return rows.reshape(*ids.shape, self.in_features).astype(output_dtype)

    def permute_rows(self, index: mx.array) -> GGUFRawBlockTensor:
        """Return a copy with output rows reordered by ``index`` (load-time).

        Every superblock is self-contained within its row, so gathering the
        packed byte rows is bit-exact. Used to undo llama.cpp's stored row
        order at load time.
        """
        out_features = self.out_features
        if index.ndim != 1 or index.shape[0] != out_features:
            raise ValueError(
                f"permute_rows index must be 1-D of length {out_features} "
                f"(out_features), got shape {tuple(index.shape)}"
            )
        ordered = mx.sort(index)
        if not bool(mx.all(ordered == mx.arange(out_features)).item()):
            raise ValueError(
                "permute_rows index must be a permutation of "
                f"range({out_features}); got duplicate or out-of-range values"
            )
        return GGUFRawBlockTensor(
            qweight=self.qweight[index], qweight_type=self.qweight_type
        )

    def eval_arrays(self) -> None:
        """Materialize the packed bytes backing this quantized tensor."""
        mx.eval(self.qweight)

    def _qmv(self, x: mx.array) -> mx.array:
        batch = x.shape[0]
        if self._use_fast_qmv:
            _, qmv_kernel, _ = _fast_kernels()
            nr = (
                _SIMD_QMV_ROWS_SMALL_BATCH
                if batch <= _SIMD_QMV_SMALL_BATCH_MAX
                else _SIMD_QMV_ROWS_LARGE_BATCH
            )
            row_groups = (self.out_features + nr - 1) // nr
            tg_y = min(_SIMDGROUPS_PER_TG, row_groups)
            (y,) = qmv_kernel(
                inputs=[self.qweight, x],
                template=[
                    ("T", x.dtype),
                    ("QTYPE", int(self.qweight_type)),
                    ("NB", batch),
                    ("NR", nr),
                ],
                output_shapes=[(batch, self.out_features)],
                output_dtypes=[x.dtype],
                grid=(_SIMD_LANES, row_groups, 1),
                threadgroup=(_SIMD_LANES, tg_y, 1),
            )
            return y
        x_f32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
        dims = mx.array([self.in_features // 256, self.out_features], dtype=mx.uint32)
        (y,) = _QMV_KERNELS[self.qweight_type](
            inputs=[self.qweight, x_f32, dims],
            template=[("NB", batch)],
            output_shapes=[(batch, self.out_features)],
            output_dtypes=[mx.float32],
            grid=(self.out_features * _KERNEL_THREADGROUP, 1, 1),
            threadgroup=(_KERNEL_THREADGROUP, 1, 1),
        )
        return y

    def _dequantize_rows(
        self, packed_rows: mx.array, output_dtype: mx.Dtype
    ) -> mx.array:
        """Dequantize packed byte rows into an ``(rows, in)`` array."""
        n_rows = packed_rows.shape[0]
        n_elements = n_rows * self.in_features
        if self._use_fast_qmv:
            dequant_kernel, _, _ = _fast_kernels()
            total_chunks = n_elements // 8
            tg_x = min(_SIMD_DEQUANT_THREADGROUP, max(1, total_chunks))
            (out,) = dequant_kernel(
                inputs=[packed_rows],
                template=[("T", output_dtype), ("QTYPE", int(self.qweight_type))],
                output_shapes=[(n_rows, self.in_features)],
                output_dtypes=[output_dtype],
                grid=(total_chunks, 1, 1),
                threadgroup=(tg_x, 1, 1),
            )
            return out
        n = mx.array([n_elements], dtype=mx.uint32)
        (out,) = _DEQUANT_KERNELS[self.qweight_type](
            inputs=[packed_rows, n],
            template=[("T", output_dtype)],
            output_shapes=[(n_elements,)],
            output_dtypes=[output_dtype],
            grid=(n_elements, 1, 1),
            threadgroup=(_KERNEL_THREADGROUP, 1, 1),
        )
        return out.reshape(n_rows, self.in_features)

    def gather_matmul(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        num_experts: int,
        sorted_indices: bool = False,
    ) -> mx.array:
        """Compute x @ dequantize(W_e).T for each expert e that indices selects.
        Treats this tensor as a stack of experts.

        ``sorted_indices`` may allow for a faster implementation if passed indices
        are sorted.

        Batches with few assignments per expert use the fused gather_qmv kernel
        which dequantizes one row of this tensor at a time, otherwise an ephemeral
        dequantized copy of this tensor is made for use with a batched matrix
        multiply call.

        See ``GGUFTensor.gather_matmul`` for what input and output shapes are used in
        a MoE forward pass.
        """
        *batch_dims, m, in_features = x.shape
        rows_per_expert = self.out_features // num_experts
        if in_features != self.in_features:
            raise ValueError(
                f"{self.qweight_type.name} gather_matmul expects last dim "
                f"{self.in_features}, got {in_features}"
            )
        assignment_shape = mx.broadcast_shapes(tuple(batch_dims), indices.shape)
        idx = mx.broadcast_to(indices, assignment_shape).flatten()
        use_fast_qmv = self._use_fast_qmv
        assignments_per_expert = (
            _GATHER_QMV_MAX_ASSIGNMENTS_PER_EXPERT
            if use_fast_qmv
            else _GATHER_QMV_LEGACY_MAX_ASSIGNMENTS_PER_EXPERT
        )
        max_assignments = assignments_per_expert * num_experts
        if m == 1 and 0 < idx.size <= max_assignments:
            # This arm runs when it's likely more efficient to dequantize each
            # row as it's needed within a custom kernel
            if use_fast_qmv:
                batch_tuple = tuple(batch_dims)
                can_share_x = batch_tuple == assignment_shape or (
                    len(batch_tuple) == len(assignment_shape)
                    and batch_tuple[:-1] == assignment_shape[:-1]
                    and batch_tuple[-1] == 1
                )
                if can_share_x:
                    x_2d = x.reshape(-1, self.in_features)
                else:
                    x_2d = mx.broadcast_to(
                        x, (*assignment_shape, 1, self.in_features)
                    ).reshape(-1, self.in_features)
                out = self._gather_qmv_fast(x_2d, idx, rows_per_expert, num_experts)
                return out.reshape(*assignment_shape, 1, rows_per_expert)
            xs = mx.broadcast_to(x, (*assignment_shape, 1, self.in_features))
            out = self._gather_qmv(
                xs.reshape(-1, self.in_features).astype(mx.float32),
                idx.astype(mx.uint32),
                rows_per_expert,
            )
            return out.reshape(*assignment_shape, 1, rows_per_expert).astype(x.dtype)
        elif self.out_features * self.in_features > _GATHER_DENSE_MAX_ELEMENTS:
            return self._gather_matmul_expert_groups(x, indices, rows_per_expert)
        else:
            # This arm runs when it's likely more efficient to dequantize the
            # whole tensor first
            dense = self._dequantize_rows(self.qweight, x.dtype)
            experts = dense.reshape(num_experts, rows_per_expert, self.in_features)
            out = mx.gather_mm(
                x,
                experts.swapaxes(-1, -2),
                rhs_indices=indices,
                sorted_indices=sorted_indices,
            )
            # Ensures that the large dequantized expert tensor doesn't stay in
            # memory longer than necessary
            mx.eval(out)
            return out

    def _gather_matmul_expert_groups(
        self, x: mx.array, indices: mx.array, rows_per_expert: int
    ) -> mx.array:
        """Batched arm for stacks too large to dequantize whole.

        Dequantizes only the experts the batch uses, a group at a time, each
        group at most ``_GATHER_DENSE_MAX_ELEMENTS`` weights, and runs each
        group's assignments through ``gather_mm``. Reads the indices on the
        host, which a prefill-sized batch can afford.
        """
        *batch_dims, m, in_features = x.shape
        shape = mx.broadcast_shapes(tuple(batch_dims), indices.shape)
        idx = np.array(mx.broadcast_to(indices, shape)).reshape(-1)
        xs = mx.broadcast_to(x, (*shape, m, in_features)).reshape(-1, m, in_features)
        out = mx.zeros((idx.size, m, rows_per_expert), dtype=x.dtype)
        per_group = max(
            1, _GATHER_DENSE_MAX_ELEMENTS // (rows_per_expert * in_features)
        )
        experts = np.unique(idx)
        row_offsets = np.arange(rows_per_expert)
        for start in range(0, experts.size, per_group):
            group = experts[start : start + per_group]
            sel = np.nonzero(np.isin(idx, group))[0]
            rows = (group[:, None] * rows_per_expert + row_offsets).reshape(-1)
            dense = self._dequantize_rows(
                self.qweight[mx.array(rows)], x.dtype
            ).reshape(group.size, rows_per_expert, in_features)
            local = mx.array(np.searchsorted(group, idx[sel]).astype(np.uint32))
            picked = mx.array(sel.astype(np.uint32))
            out[picked] = mx.gather_mm(
                xs[picked], dense.swapaxes(-1, -2), rhs_indices=local
            )
            # Free each group's dequantized experts before the next one.
            mx.eval(out)
        return out.reshape(*shape, m, rows_per_expert)

    def _gather_qmv_fast(
        self,
        x_2d: mx.array,
        idx: mx.array,
        rows_per_expert: int,
        num_experts: int,
    ) -> mx.array:
        _, _, gather_kernel = _fast_kernels()
        assignments = idx.shape[0]
        nr = _SIMD_QMV_ROWS_SMALL_BATCH
        row_groups = (rows_per_expert + nr - 1) // nr
        tg_y = min(_SIMDGROUPS_PER_TG, row_groups)
        (y,) = gather_kernel(
            inputs=[self.qweight, x_2d, idx],
            template=[
                ("T", x_2d.dtype),
                ("IdxT", idx.dtype),
                ("QTYPE", int(self.qweight_type)),
                ("NB", 1),
                ("NR", nr),
                ("NUM_EXPERTS", num_experts),
            ],
            output_shapes=[(assignments, rows_per_expert)],
            output_dtypes=[x_2d.dtype],
            grid=(_SIMD_LANES, row_groups, assignments),
            threadgroup=(_SIMD_LANES, tg_y, 1),
        )
        return y

    def _gather_qmv(
        self, xs_f32: mx.array, idx: mx.array, rows_per_expert: int
    ) -> mx.array:
        assignments = xs_f32.shape[0]
        dims = mx.array([self.in_features // 256, rows_per_expert], dtype=mx.uint32)
        (y,) = _GATHER_QMV_KERNELS[self.qweight_type](
            inputs=[self.qweight, xs_f32, idx, dims],
            template=[("NB", 1)],
            output_shapes=[(assignments, rows_per_expert)],
            output_dtypes=[mx.float32],
            grid=(rows_per_expert * _KERNEL_THREADGROUP, assignments, 1),
            threadgroup=(_KERNEL_THREADGROUP, 1, 1),
        )
        return y
