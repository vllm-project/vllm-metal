// SPDX-License-Identifier: Apache-2.0
// Dequantize GGUF block-quantized weights for the PyTorch MPS backend.
//
// The weight is GGUF's raw block bytes as a uint8 [rows, row_stride] tensor;
// each row holds cols / QK consecutive blocks. Each thread decodes EPT
// consecutive elements of one block and writes them to a dense
// [rows, cols] output. Layouts follow ggml-common.h; the per-element
// formulas match gguf-py's reference dequantize.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint EPT = 8;

// GGMLQuantizationType values.
constant constexpr uint QT_Q8_0 = 8;
constant constexpr uint QT_Q2_K = 10;
constant constexpr uint QT_Q3_K = 11;
constant constexpr uint QT_Q4_K = 12;
constant constexpr uint QT_Q5_K = 13;
constant constexpr uint QT_Q6_K = 14;

// Weights per block and bytes per block.
template <uint QT> constexpr uint block_qk() { return QT == QT_Q8_0 ? 32u : 256u; }
template <uint QT> constexpr uint block_bytes() {
  return QT == QT_Q8_0 ? 34u
       : QT == QT_Q2_K ? 84u
       : QT == QT_Q3_K ? 110u
       : QT == QT_Q4_K ? 144u
       : QT == QT_Q5_K ? 176u
       : 210u;
}

// Blocks start at 2-byte-aligned offsets (34/110/210-byte blocks), so read
// halves only at even offsets and everything else bytewise.
static inline float load_half(device const uchar* p) {
  return float(*(device const half*)p);
}

// Q4_K/Q5_K: 6-bit scale and min for sub-block j of 8, packed in 12 bytes.
static inline float2 scale_min_k4(device const uchar* s, uint j) {
  uint sc, m;
  if (j < 4) {
    sc = s[j] & 63u;
    m = s[j + 4] & 63u;
  } else {
    sc = (s[j + 4] & 0xFu) | ((s[j - 4] >> 6) << 4);
    m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  }
  return float2(float(sc), float(m));
}

// Element e of one block, decoded to float.
template <uint QT> static inline float dequant_elem(device const uchar* b, uint e);

// Q8_0: fp16 d, int8 qs[32].
template <> inline float dequant_elem<QT_Q8_0>(device const uchar* b, uint e) {
  return load_half(b) * float(((device const char*)(b + 2))[e]);
}

// Q2_K: scales[16] (4-bit scale | 4-bit min << 4), qs[64], fp16 d, fp16 dmin.
template <> inline float dequant_elem<QT_Q2_K>(device const uchar* b, uint e) {
  uint n = e >> 7, r = e & 127u, j = r >> 5, h = (r >> 4) & 1u, l = r & 15u;
  uint sc = b[n * 8u + 2u * j + h];
  uint q = (b[16u + n * 32u + h * 16u + l] >> (2u * j)) & 3u;
  return load_half(b + 80) * float(sc & 0xFu) * float(q) -
         load_half(b + 82) * float(sc >> 4);
}

// Q3_K: hmask[32], qs[64], 6-bit scales packed in 12 bytes, fp16 d.
template <> inline float dequant_elem<QT_Q3_K>(device const uchar* b, uint e) {
  uint n = e >> 7, r = e & 127u, j = r >> 5, h = (r >> 4) & 1u, l = r & 15u;
  uint is = n * 8u + 2u * j + h;
  device const uchar* s = b + 96;
  uint lo = is < 8u ? (s[is] & 0xFu) : (s[is - 8u] >> 4);
  uint hi = (s[8u + (is & 3u)] >> (2u * (is >> 2))) & 3u;
  int sc = int(lo | (hi << 4)) - 32;
  uint idx = h * 16u + l;
  int q = int((b[32u + n * 32u + idx] >> (2u * j)) & 3u);
  if (((b[idx] >> (n * 4u + j)) & 1u) == 0u) q -= 4;
  return load_half(b + 108) * float(sc) * float(q);
}

// Q4_K: fp16 d, fp16 dmin, scales[12], qs[128].
template <> inline float dequant_elem<QT_Q4_K>(device const uchar* b, uint e) {
  uint j = e >> 6, h = (e >> 5) & 1u, l = e & 31u;
  float2 sm = scale_min_k4(b + 4, 2u * j + h);
  uint q = b[16u + 32u * j + l];
  q = h ? (q >> 4) : (q & 0xFu);
  return load_half(b) * sm.x * float(q) - load_half(b + 2) * sm.y;
}

// Q5_K: fp16 d, fp16 dmin, scales[12], qh[32], qs[128].
template <> inline float dequant_elem<QT_Q5_K>(device const uchar* b, uint e) {
  uint j = e >> 6, h = (e >> 5) & 1u, l = e & 31u;
  uint sub = 2u * j + h;
  float2 sm = scale_min_k4(b + 4, sub);
  uint q = b[48u + 32u * j + l];
  q = (h ? (q >> 4) : (q & 0xFu)) | (((b[16u + l] >> sub) & 1u) << 4);
  return load_half(b) * sm.x * float(q) - load_half(b + 2) * sm.y;
}

// Q6_K: ql[128], qh[64], int8 scales[16], fp16 d.
template <> inline float dequant_elem<QT_Q6_K>(device const uchar* b, uint e) {
  uint n = e >> 7, r = e & 127u, quarter = r >> 5, l = r & 31u;
  uint ql = b[n * 64u + (quarter & 1u) * 32u + l];
  ql = (quarter >> 1) ? (ql >> 4) : (ql & 0xFu);
  uint qh = (b[128u + n * 32u + l] >> (2u * quarter)) & 3u;
  int sc = int(((device const char*)(b + 192))[n * 8u + quarter * 2u + (l >> 4)]);
  return load_half(b + 208) * float(sc) * float(int(ql | (qh << 4)) - 32);
}

template <typename T, uint QT>
kernel void gguf_dequant(
    device T* out [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    constant long& rows [[buffer(2)]],
    constant long& cols [[buffer(3)]],
    constant long& row_stride [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  constexpr uint QK = block_qk<QT>();
  const ulong chunks_per_row = ulong(cols) / EPT;
  const ulong row = tid / chunks_per_row;
  if (row >= ulong(rows)) return;
  const uint col = uint(tid - row * chunks_per_row) * EPT;
  device const uchar* b =
      w + row * ulong(row_stride) + ulong(col / QK) * block_bytes<QT>();
  device T* dst = out + row * ulong(cols) + col;
  const uint e0 = col % QK;
#pragma unroll
  for (uint i = 0; i < EPT; ++i) dst[i] = static_cast<T>(dequant_elem<QT>(b, e0 + i));
}

#define GGUF_DEQUANT(NAME, QT, T, TNAME)                                       \
  template [[host_name("gguf_dequant_" #NAME "_" #TNAME)]] kernel void          \
  gguf_dequant<T, QT>(device T*, device const uchar*, constant long&,          \
                      constant long&, constant long&, uint);
#define GGUF_DEQUANT_TYPES(NAME, QT)        \
  GGUF_DEQUANT(NAME, QT, float, float32)    \
  GGUF_DEQUANT(NAME, QT, half, float16)     \
  GGUF_DEQUANT(NAME, QT, bfloat, bfloat16)

GGUF_DEQUANT_TYPES(q8_0, QT_Q8_0)
GGUF_DEQUANT_TYPES(q2_k, QT_Q2_K)
GGUF_DEQUANT_TYPES(q3_k, QT_Q3_K)
GGUF_DEQUANT_TYPES(q4_k, QT_Q4_K)
GGUF_DEQUANT_TYPES(q5_k, QT_Q5_K)
GGUF_DEQUANT_TYPES(q6_k, QT_Q6_K)
