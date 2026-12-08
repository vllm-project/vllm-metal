// SPDX-License-Identifier: Apache-2.0
//
// vLLM-style head-tiled Paged Multi-head Latent Attention (MLA) decode kernel
// using Apple simdgroup_matrix 8x8 MMA and analytical Split-KV (RFC #360).
//
// Design references:
//   - vLLM Triton MLA decode (single-split direct write, split-KV LSE merge):
//     vllm/v1/attention/ops/triton_decode_attention.py (v0.34.0)
//   - Local pagedattention_tiled.metal (frag_coord, frag_row_reduce,
//     D_SPLIT column partitioning, vec<T, 2> register fragment wrappers)
//   - #1493 (direct-output decode when S == 1)
//
// Parallelism (Pre-M5 standard MSL tier, Apple7-Apple9):
//   - Stage 1 (paged_mla_attention): BLOCK_H x TILE_KV head/KV tiling with
//     D_SPLIT simdgroups per 8-row group (NUM_THREADS = (BLOCK_H/8)*D_SPLIT*32).
//     Loads compressed latent [kv_norm || k_pe] once into K_smem[TILE_KV, LD]
//     (LD = 584 = 576 + 8 padded stride for transposed 8x8 MMA loads)
//     and reuses K_smem[:, 0:KV_LORA_RANK] directly as V (zero second load,
//     zero cross-simdgroup output transpose).
//   - Stage 2 (paged_mla_reduce, launched in the same kv_cache_command_encoder
//     when S > 1 for nonempty contexts, or standalone for max_seq_len == 0
//     empty-context zero-fill): 128 threads (4 simdgroups), 0 B threadgroup
//     memory, 0 barriers, 2-pass FP32 log2-LSE merge with coalesced float4 reads.
//
// Instantiated tile geometry:
//   BLOCK_H=16, TILE_KV=8, D_SPLIT=4 (256 threads / 8 SGs, 11,392 B static
//   shmem, planner occupancy estimate 2 TGs/core = 512 threads/core on 32 KiB
//   Apple GPUs).

#include "utils.metal"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

// ========================================== Function constants

constant bool mla_use_splits [[function_constant(10)]];
constant bool mla_direct_out = !mla_use_splits;
constant bool mla_aligned_vec [[function_constant(11)]];

// ========================================== Shared helpers

// Thread -> (col, row) inside an 8x8 simdgroup_matrix fragment; element 0 is
// at (fm, fn) and element 1 at (fm, fn + 1). Matches pagedattention_tiled.metal
// and MLX Steel BaseMMAFrag<T, 8, 8>::get_coord.
inline short2 mla_frag_coord(ushort lane_id) {
  const short qid = short(lane_id) >> 2;
  const short fm = (qid & 4) + ((short(lane_id) >> 1) & 3);
  const short fn = (qid & 2) * 2 + (short(lane_id) & 1) * 2;
  return short2{fn, fm};
}

struct MlaFragMax {
  static inline float apply(float a, float b) { return max(a, b); }
};

struct MlaFragSum {
  static inline float apply(float a, float b) { return a + b; }
};

template <typename Op>
inline float mla_frag_row_reduce(float v) {
  v = Op::apply(v, simd_shuffle_xor(v, ushort(1)));
  v = Op::apply(v, simd_shuffle_xor(v, ushort(8)));
  return v;
}

// ========================================== Stage 1: head-tiled MMA kernel
//
// Single-token decode contract: q_len == 1 per sequence.
//
// Buffer slots (must match vllm_metal/metal/mla.cpp):
//   0: out           strided [B, H, KVR] or [H, B, KVR] T (!mla_use_splits)
//   1: mid_out       contiguous [B, H, S, KVR] fp32       (mla_use_splits)
//   2: mid_lse       contiguous [B, H, S] fp32 log2-space (mla_use_splits)
//   3: q_nope        strided [B, H, KVR] T (stride(-1) == 1)
//   4: q_pe          strided [B, H, PE]  T (stride(-1) == 1)
//   5: latent_cache  strided [num_blocks, BLOCK_SIZE, KVR + PE] T (stride(-1) == 1)
//   6: block_tables  [B, max_num_blocks_per_seq] int32/uint32
//   7: context_lens  [B] int32/uint32
//   8..12: num_heads, max_blocks, max_seq_len, num_kv_splits, split_len (int32)
//  13: scale (float)
//  14..21: stride_page, stride_token, stride_qn_tok, stride_qn_head,
//          stride_qp_tok, stride_qp_head, stride_o_tok, stride_o_head (int64)
//
// Grid: (per_seq_head_blocks, S, num_seqs) — head blocks stay adjacent for L2
// cache sharing of each KV split, while splits of a sequence stay contiguous
// along Y to avoid modulo-core aliasing on ragged batches.

template <typename T, int KV_LORA_RANK, int QK_ROPE_HEAD_DIM, int BLOCK_SIZE,
          int BLOCK_H, int TILE_KV, int D_SPLIT>
[[kernel, max_total_threads_per_threadgroup((BLOCK_H / 8) * D_SPLIT * 32)]]
void paged_mla_attention(
    device T *out [[buffer(0), function_constant(mla_direct_out)]],
    device float *mid_out [[buffer(1), function_constant(mla_use_splits)]],
    device float *mid_lse [[buffer(2), function_constant(mla_use_splits)]],
    device const T *q_nope [[buffer(3)]],
    device const T *q_pe [[buffer(4)]],
    device const T *latent_cache [[buffer(5)]],
    device const uint32_t *block_tables [[buffer(6)]],
    device const uint32_t *context_lens [[buffer(7)]],
    const constant int32_t &num_heads [[buffer(8)]],
    const constant int32_t &max_num_blocks_per_seq [[buffer(9)]],
    const constant int32_t &max_seq_len [[buffer(10)]],
    const constant int32_t &num_kv_splits [[buffer(11)]],
    const constant int32_t &split_len [[buffer(12)]],
    const constant float &scale [[buffer(13)]],
    const constant int64_t &stride_page [[buffer(14)]],
    const constant int64_t &stride_token [[buffer(15)]],
    const constant int64_t &stride_qn_tok [[buffer(16)]],
    const constant int64_t &stride_qn_head [[buffer(17)]],
    const constant int64_t &stride_qp_tok [[buffer(18)]],
    const constant int64_t &stride_qp_head [[buffer(19)]],
    const constant int64_t &stride_o_tok [[buffer(20)]],
    const constant int64_t &stride_o_head [[buffer(21)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  static_assert(sizeof(T) == 2, "MLA kernel expects 16-bit floating-point T");
  static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0,
                "BLOCK_SIZE must be a power of 2");
  static_assert(BLOCK_H > 0 && BLOCK_H % 8 == 0,
                "BLOCK_H must be a positive multiple of 8");
  static_assert(TILE_KV > 0 && TILE_KV % 8 == 0 && BLOCK_SIZE % TILE_KV == 0,
                "TILE_KV must be a positive multiple of 8 dividing BLOCK_SIZE");
  static_assert(D_SPLIT > 0, "D_SPLIT must be positive");
  static_assert(KV_LORA_RANK > 0 && KV_LORA_RANK % (D_SPLIT * 8) == 0,
                "KV_LORA_RANK must be divisible by D_SPLIT * 8");
  static_assert(QK_ROPE_HEAD_DIM == 0 || QK_ROPE_HEAD_DIM % (D_SPLIT * 8) == 0,
                "QK_ROPE_HEAD_DIM must be 0 or divisible by D_SPLIT * 8");

  constexpr int LATENT_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM;
  // Pad row stride by 8 elements (16 B) so 8x8 transposed 16-bit MMA loads
  // shift by 4 banks/row (zero 32-bank conflicts) while keeping 16 B alignment.
  constexpr int LD = LATENT_DIM + 8;
  static_assert(LD % 8 == 0, "K_smem row stride must stay 16-byte aligned");
  static_assert(KV_LORA_RANK % 8 == 0,
                "KV_LORA_RANK must be 16-byte aligned for uint4 copies");
  static_assert(QK_ROPE_HEAD_DIM % 2 == 0,
                "QK_ROPE_HEAD_DIM must be 4-byte aligned for uint copies");

  constexpr int ROW_SGS = BLOCK_H / 8;
  constexpr int NUM_SG = ROW_SGS * D_SPLIT;
  constexpr int TK = TILE_KV / 8;
  constexpr int TD_NOPE = KV_LORA_RANK / (D_SPLIT * 8);
  constexpr int TD_PE = QK_ROPE_HEAD_DIM / (D_SPLIT * 8);
  constexpr int NOPE_UINT4S = KV_LORA_RANK / 8;
  constexpr int PE_UINTS = QK_ROPE_HEAD_DIM / 2;
  static_assert(TILE_KV % NUM_SG == 0,
                "TILE_KV must be divisible by simdgroup count");
  static_assert(NOPE_UINT4S % 32 == 0,
                "KV_LORA_RANK / 8 must be a multiple of wave size (32)");
  static_assert(QK_ROPE_HEAD_DIM == 0 || PE_UINTS % 32 == 0,
                "QK_ROPE_HEAD_DIM / 2 must be 0 or a multiple of wave size (32)");

  threadgroup uint4 K_smem_raw[(TILE_KV * LD) / 8];
  threadgroup T *K_smem = reinterpret_cast<threadgroup T *>(K_smem_raw);
  threadgroup float2 S_xchg[ROW_SGS * D_SPLIT * TK * 32];

  const int head_block = int(tgp.x);
  const int split_id = int(tgp.y);
  const int seq_idx = int(tgp.z);

  // Host normalizes signed int32 context_lens to non-negative uint32 and
  // validates 0 <= max_seq_len <= max_num_blocks_per_seq * BLOCK_SIZE.
  // Clamp strictly in unsigned arithmetic so uint32 values >= 2^31 never wrap.
  const uint32_t ctx_len_u = min(context_lens[seq_idx], uint32_t(max_seq_len));
  const uint64_t split_len_u = uint64_t(uint32_t(split_len));
  const uint64_t split_start_u =
      mla_use_splits ? uint64_t(uint32_t(split_id)) * split_len_u : 0ull;
  const uint64_t split_end_u =
      mla_use_splits ? min(split_start_u + split_len_u, uint64_t(ctx_len_u))
                     : uint64_t(ctx_len_u);
  if (mla_use_splits && split_start_u >= uint64_t(ctx_len_u)) {
    return;
  }
  const uint32_t split_start = uint32_t(split_start_u);
  const uint32_t split_end = uint32_t(split_end_u);

  const float scale_log2 = scale * M_LOG2E_F;
  const int row_sg = int(sg) / D_SPLIT;
  const int d_part = int(sg) % D_SPLIT;
  const short2 fc = mla_frag_coord(lane);
  const short fn = fc.x;
  const short fm = fc.y;
  const int first_head = head_block * BLOCK_H;
  const int head = first_head + row_sg * 8 + int(fm);
  const bool head_valid = (head < num_heads);
  const bool row_sg_active = (first_head + row_sg * 8 < num_heads);

  // Hold Q and O fragment payloads in vec<T, 2> / float2 registers (avoids
  // compiler spilling seen with raw simdgroup_matrix arrays).
  using vec2T = vec<T, 2>;
  vec2T Qn[TD_NOPE];
  vec2T Qp[TD_PE > 0 ? TD_PE : 1];
  if (head_valid) {
    const device T *qnp =
        q_nope + int64_t(seq_idx) * stride_qn_tok + int64_t(head) * stride_qn_head;
#pragma unroll
    for (int d = 0; d < TD_NOPE; ++d) {
      const int col = (d_part * TD_NOPE + d) * 8 + int(fn);
      Qn[d] = vec2T(qnp[col + 0], qnp[col + 1]);
    }
    if constexpr (QK_ROPE_HEAD_DIM > 0) {
      const device T *qpp =
          q_pe + int64_t(seq_idx) * stride_qp_tok + int64_t(head) * stride_qp_head;
#pragma unroll
      for (int p = 0; p < TD_PE; ++p) {
        const int col = (d_part * TD_PE + p) * 8 + int(fn);
        Qp[p] = vec2T(qpp[col + 0], qpp[col + 1]);
      }
    }
  } else {
#pragma unroll
    for (int d = 0; d < TD_NOPE; ++d) {
      Qn[d] = vec2T(T(0));
    }
    if constexpr (QK_ROPE_HEAD_DIM > 0) {
#pragma unroll
      for (int p = 0; p < TD_PE; ++p) {
        Qp[p] = vec2T(T(0));
      }
    }
  }

  float2 Oreg[TD_NOPE];
#pragma unroll
  for (int d = 0; d < TD_NOPE; ++d) {
    Oreg[d] = float2(0.0f);
  }
  float max_score = -INFINITY;
  float sum_score = 0.0f;

  const device uint32_t *bt_row =
      block_tables + int64_t(seq_idx) * max_num_blocks_per_seq;

  for (uint32_t ts = split_start; ts < split_end; ts += uint32_t(TILE_KV)) {
    // Hoisted page lookup: split_len % TILE_KV == 0 and BLOCK_SIZE % TILE_KV
    // == 0 guarantee every token in [ts, ts + TILE_KV) resides in one page.
    const uint32_t blk = bt_row[ts / uint32_t(BLOCK_SIZE)];
    const uint32_t base_inb = ts & uint32_t(BLOCK_SIZE - 1);
    const device T *tile_src = latent_cache + int64_t(blk) * stride_page +
                               int64_t(base_inb) * stride_token;
    // Cooperative K load into K_smem (uniform across all simdgroups).
    // Constant-trip loops (0..N/W) enable full Metal LLVM unrolling of uint4
    // loads.
#pragma unroll
    for (int it = 0; it < TILE_KV / NUM_SG; ++it) {
      const int t_ld = it * NUM_SG + int(sg);
      const uint32_t kv_pos = ts + uint32_t(t_ld);
      threadgroup T *k_dst = K_smem + t_ld * LD;
      threadgroup uint4 *dst4 = reinterpret_cast<threadgroup uint4 *>(k_dst);
      if (kv_pos < split_end) {
        const device T *k_src = tile_src + int64_t(t_ld) * stride_token;
        if (mla_aligned_vec) {
          const device uint4 *src4 =
              reinterpret_cast<const device uint4 *>(k_src);
#pragma unroll
          for (int i = 0; i < NOPE_UINT4S / 32; ++i) {
            const int c = i * 32 + int(lane);
            dst4[c] = src4[c];
          }
          if constexpr (QK_ROPE_HEAD_DIM > 0) {
            threadgroup uint *dst_pe =
                reinterpret_cast<threadgroup uint *>(k_dst + KV_LORA_RANK);
            const device uint *src_pe =
                reinterpret_cast<const device uint *>(k_src + KV_LORA_RANK);
#pragma unroll
            for (int i = 0; i < PE_UINTS / 32; ++i) {
              const int c = i * 32 + int(lane);
              dst_pe[c] = src_pe[c];
            }
          }
        } else {
          for (int c = int(lane); c < LATENT_DIM; c += 32) {
            k_dst[c] = k_src[c];
          }
        }
      } else {
        // Zero out-of-bounds tile rows so 0 * V never touches uninitialized data.
#pragma unroll
        for (int i = 0; i < NOPE_UINT4S / 32; ++i) {
          dst4[i * 32 + int(lane)] = uint4(0);
        }
        if constexpr (QK_ROPE_HEAD_DIM > 0) {
          threadgroup uint *dst_pe =
              reinterpret_cast<threadgroup uint *>(k_dst + KV_LORA_RANK);
#pragma unroll
          for (int i = 0; i < PE_UINTS / 32; ++i) {
            dst_pe[i * 32 + int(lane)] = 0u;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_sg_active) {
      // QK^T partial over this simdgroup's D_SPLIT column slice.
      float2 Sreg[TK];
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        Sreg[k] = float2(0.0f);
      }
#pragma unroll
      for (int d = 0; d < TD_NOPE; ++d) {
        simdgroup_matrix<T, 8, 8> qf;
        reinterpret_cast<thread vec2T &>(qf.thread_elements()) = Qn[d];
#pragma unroll
        for (int k = 0; k < TK; ++k) {
          simdgroup_matrix<T, 8, 8> kf;
          simdgroup_load(
              kf, K_smem + k * 8 * LD + (d_part * TD_NOPE + d) * 8, LD,
              ulong2(0), true);
          simdgroup_matrix<float, 8, 8> sf;
          reinterpret_cast<thread float2 &>(sf.thread_elements()) = Sreg[k];
          simdgroup_multiply_accumulate(sf, qf, kf, sf);
          Sreg[k] = reinterpret_cast<thread float2 &>(sf.thread_elements());
        }
      }
      if constexpr (QK_ROPE_HEAD_DIM > 0) {
#pragma unroll
        for (int p = 0; p < TD_PE; ++p) {
          simdgroup_matrix<T, 8, 8> qf;
          reinterpret_cast<thread vec2T &>(qf.thread_elements()) = Qp[p];
#pragma unroll
          for (int k = 0; k < TK; ++k) {
            simdgroup_matrix<T, 8, 8> kf;
            simdgroup_load(kf,
                           K_smem + k * 8 * LD + KV_LORA_RANK +
                               (d_part * TD_PE + p) * 8,
                           LD, ulong2(0), true);
            simdgroup_matrix<float, 8, 8> sf;
            reinterpret_cast<thread float2 &>(sf.thread_elements()) = Sreg[k];
            simdgroup_multiply_accumulate(sf, qf, kf, sf);
            Sreg[k] = reinterpret_cast<thread float2 &>(sf.thread_elements());
          }
        }
      }
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        S_xchg[((row_sg * D_SPLIT + d_part) * TK + k) * 32 + lane] = Sreg[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_sg_active) {
      // Sum D_SPLIT partials + scale + uniform fast-path tail mask skip.
      float2 S[TK];
      float local_rm = -INFINITY;
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        float2 acc = float2(0.0f);
#pragma unroll
        for (int dp = 0; dp < D_SPLIT; ++dp) {
          acc += S_xchg[((row_sg * D_SPLIT + dp) * TK + k) * 32 + lane];
        }
        acc *= scale_log2;
        if (split_end - ts < uint32_t(TILE_KV)) {
          const uint32_t col_base = ts + uint32_t(k * 8 + int(fn));
          if (col_base + 0u >= split_end) {
            acc[0] = -INFINITY;
          }
          if (col_base + 1u >= split_end) {
            acc[1] = -INFINITY;
          }
        }
        S[k] = acc;
        local_rm = max(local_rm, max(acc[0], acc[1]));
      }

      // Online softmax (guarded against -INF - (-INF) under -fno-fast-math).
      const float row_max = mla_frag_row_reduce<MlaFragMax>(local_rm);
      const float new_max = max(max_score, row_max);
      const float factor = (new_max > max_score)
          ? ((max_score == -INFINITY) ? 0.0f : fast::exp2(max_score - new_max))
          : 1.0f;

      float2 P[TK];
      float psum = 0.0f;
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        P[k][0] = (S[k][0] == -INFINITY) ? 0.0f : fast::exp2(S[k][0] - new_max);
        P[k][1] = (S[k][1] == -INFINITY) ? 0.0f : fast::exp2(S[k][1] - new_max);
        psum += P[k][0] + P[k][1];
      }
      sum_score = sum_score * factor + mla_frag_row_reduce<MlaFragSum>(psum);
      max_score = new_max;

      // Mixed float P * T V -> float O, reusing K_smem[:, 0:KV_LORA_RANK].
#pragma unroll
      for (int d = 0; d < TD_NOPE; ++d) {
        Oreg[d] *= factor;
      }
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        simdgroup_matrix<float, 8, 8> pf;
        reinterpret_cast<thread float2 &>(pf.thread_elements()) = P[k];
#pragma unroll
        for (int d = 0; d < TD_NOPE; ++d) {
          simdgroup_matrix<T, 8, 8> vf;
          simdgroup_load(
              vf, K_smem + k * 8 * LD + (d_part * TD_NOPE + d) * 8, LD);
          simdgroup_matrix<float, 8, 8> of;
          reinterpret_cast<thread float2 &>(of.thread_elements()) = Oreg[d];
          simdgroup_multiply_accumulate(of, pf, vf, of);
          Oreg[d] = reinterpret_cast<thread float2 &>(of.thread_elements());
        }
      }
    }
    if (split_end - ts > uint32_t(TILE_KV)) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Epilogue: guard against sum_score == 0.0f (ctx_len == 0).
  if (head_valid) {
    const bool has = (sum_score > 0.0f);
    const float inv = has ? (1.0f / sum_score) : 0.0f;
    if (!mla_use_splits) {
      device T *dst =
          out + int64_t(seq_idx) * stride_o_tok + int64_t(head) * stride_o_head;
#pragma unroll
      for (int d = 0; d < TD_NOPE; ++d) {
        const int col = (d_part * TD_NOPE + d) * 8 + int(fn);
        dst[col + 0] = T(Oreg[d][0] * inv);
        dst[col + 1] = T(Oreg[d][1] * inv);
      }
    } else {
      const int64_t slot =
          (int64_t(seq_idx) * num_heads + head) * num_kv_splits + split_id;
      device float *mo = mid_out + slot * KV_LORA_RANK;
#pragma unroll
      for (int d = 0; d < TD_NOPE; ++d) {
        const int col = (d_part * TD_NOPE + d) * 8 + int(fn);
        mo[col + 0] = Oreg[d][0] * inv;
        mo[col + 1] = Oreg[d][1] * inv;
      }
      if (d_part == 0 && fn == 0) {
        mid_lse[slot] = has ? (max_score + metal::log2(sum_score)) : -INFINITY;
      }
    }
  }
}

// ========================================== Stage 2: zero-barrier LSE reducer
//
// Grid: (num_heads, num_seqs, 1), Threads: 128 (4 simdgroups).
// 0 B threadgroup memory, 0 barriers, coalesced float4 reads from mid_out.

template <typename T, int KV_LORA_RANK>
[[kernel, max_total_threads_per_threadgroup(128)]]
void paged_mla_reduce(
    device T *out [[buffer(0)]],
    device const float *mid_out [[buffer(1)]],
    device const float *mid_lse [[buffer(2)]],
    device const uint32_t *context_lens [[buffer(3)]],
    const constant int32_t &num_heads [[buffer(4)]],
    const constant int32_t &max_seq_len [[buffer(5)]],
    const constant int32_t &num_kv_splits [[buffer(6)]],
    const constant int32_t &split_len [[buffer(7)]],
    const constant int64_t &stride_o_tok [[buffer(8)]],
    const constant int64_t &stride_o_head [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  static_assert(KV_LORA_RANK > 0 && KV_LORA_RANK % 4 == 0,
                "KV_LORA_RANK must be divisible by 4 for float4 reduction");

  const int head = int(tgp.x);
  const int seq_idx = int(tgp.y);

  const uint32_t ctx_len_u = min(context_lens[seq_idx], uint32_t(max_seq_len));
  const uint64_t split_len_u = uint64_t(uint32_t(split_len));
  const int num_active =
      (ctx_len_u > 0u)
          ? int(min(uint64_t(uint32_t(num_kv_splits)),
                    (uint64_t(ctx_len_u) + split_len_u - 1ull) / split_len_u))
          : 0;

  constexpr int kVecCols = KV_LORA_RANK / 4;
  device T *out_base =
      out + int64_t(seq_idx) * stride_o_tok + int64_t(head) * stride_o_head;

  // Short-circuit empty contexts before forming any mid_out/mid_lse pointer so
  // the host max_seq_len == 0 zero-fill path stays within its small dummy
  // buffer under C++/MSL pointer arithmetic rules.
  if (num_active == 0) {
    for (int col4 = int(tid); col4 < kVecCols; col4 += 128) {
      device T *dst = out_base + col4 * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dst[j] = T(0.0f);
      }
    }
    return;
  }

  const int64_t lse_base = (int64_t(seq_idx) * num_heads + head) * num_kv_splits;

  // Pass 1: FP32 log2-LSE global max and denominator inside each 32-lane
  // simdgroup.
  float local_m = -INFINITY;
  for (int s = int(lane); s < num_active; s += 32) {
    local_m = max(local_m, mid_lse[lse_base + s]);
  }
  const float global_m = simd_max(local_m);

  float local_sum = 0.0f;
  for (int s = int(lane); s < num_active; s += 32) {
    const float ls = mid_lse[lse_base + s];
    local_sum += (ls == -INFINITY) ? 0.0f : fast::exp2(ls - global_m);
  }
  const float global_sum = simd_sum(local_sum);
  const float inv_sum = (global_sum > 0.0f) ? (1.0f / global_sum) : 0.0f;

  // Pass 2: coalesced float4 accumulation across active splits.
  const device float4 *mo_base =
      reinterpret_cast<const device float4 *>(mid_out + lse_base * KV_LORA_RANK);

  for (int col4 = int(tid); col4 < kVecCols; col4 += 128) {
    float4 acc = float4(0.0f);
    if (global_sum > 0.0f) {
      const device float4 *mo = mo_base + col4;
      for (int s = 0; s < num_active; ++s) {
        const float ls = mid_lse[lse_base + s];
        const float w = (ls == -INFINITY) ? 0.0f : fast::exp2(ls - global_m);
        acc += w * mo[int64_t(s) * kVecCols];
      }
      acc *= inv_sum;
    }
    device T *dst = out_base + col4 * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dst[j] = T(acc[j]);
    }
  }
}

// ========================================== Instantiations
//
// 4 Stage 1 kernels ({half, bfloat16_t} x {bs16, bs32}, serving all H >= 1)
// + 2 Stage 2 reducers ({half, bfloat16_t}). Keep bfloat16_t alias to match
// dtype_to_metal in tests/test_block_size_translation.py.

#define instantiate_mla(type, kv_lora_rank, qk_rope_head_dim, block_size,      \
                        block_h, tile_kv, d_split)                             \
  template [[host_name("paged_mla_attention_" #type "_kvr" #kv_lora_rank       \
                       "_pe" #qk_rope_head_dim "_bs" #block_size "_bh"         \
                       #block_h "_tk" #tile_kv "_ds" #d_split)]] [[kernel]]    \
  void paged_mla_attention<type, kv_lora_rank, qk_rope_head_dim, block_size,   \
                           block_h, tile_kv, d_split>(                         \
      device type *out [[buffer(0), function_constant(mla_direct_out)]],       \
      device float *mid_out [[buffer(1), function_constant(mla_use_splits)]],  \
      device float *mid_lse [[buffer(2), function_constant(mla_use_splits)]],  \
      device const type *q_nope [[buffer(3)]],                                 \
      device const type *q_pe [[buffer(4)]],                                   \
      device const type *latent_cache [[buffer(5)]],                           \
      device const uint32_t *block_tables [[buffer(6)]],                       \
      device const uint32_t *context_lens [[buffer(7)]],                       \
      const constant int32_t &num_heads [[buffer(8)]],                         \
      const constant int32_t &max_num_blocks_per_seq [[buffer(9)]],            \
      const constant int32_t &max_seq_len [[buffer(10)]],                      \
      const constant int32_t &num_kv_splits [[buffer(11)]],                    \
      const constant int32_t &split_len [[buffer(12)]],                        \
      const constant float &scale [[buffer(13)]],                              \
      const constant int64_t &stride_page [[buffer(14)]],                      \
      const constant int64_t &stride_token [[buffer(15)]],                     \
      const constant int64_t &stride_qn_tok [[buffer(16)]],                    \
      const constant int64_t &stride_qn_head [[buffer(17)]],                   \
      const constant int64_t &stride_qp_tok [[buffer(18)]],                    \
      const constant int64_t &stride_qp_head [[buffer(19)]],                   \
      const constant int64_t &stride_o_tok [[buffer(20)]],                     \
      const constant int64_t &stride_o_head [[buffer(21)]],                    \
      uint3 tgp [[threadgroup_position_in_grid]],                              \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]);

#define instantiate_mla_reduce(type, kv_lora_rank)                             \
  template [[host_name("paged_mla_reduce_" #type "_kvr" #kv_lora_rank)]]       \
  [[kernel]] void paged_mla_reduce<type, kv_lora_rank>(                        \
      device type *out [[buffer(0)]],                                          \
      device const float *mid_out [[buffer(1)]],                               \
      device const float *mid_lse [[buffer(2)]],                               \
      device const uint32_t *context_lens [[buffer(3)]],                       \
      const constant int32_t &num_heads [[buffer(4)]],                         \
      const constant int32_t &max_seq_len [[buffer(5)]],                       \
      const constant int32_t &num_kv_splits [[buffer(6)]],                     \
      const constant int32_t &split_len [[buffer(7)]],                         \
      const constant int64_t &stride_o_tok [[buffer(8)]],                      \
      const constant int64_t &stride_o_head [[buffer(9)]],                     \
      uint3 tgp [[threadgroup_position_in_grid]],                              \
      ushort tid [[thread_index_in_threadgroup]],                              \
      ushort lane [[thread_index_in_simdgroup]]);

instantiate_mla(half, 512, 64, 16, 16, 8, 4);
instantiate_mla(half, 512, 64, 32, 16, 8, 4);
instantiate_mla(bfloat16_t, 512, 64, 16, 16, 8, 4);
instantiate_mla(bfloat16_t, 512, 64, 32, 16, 8, 4);

instantiate_mla_reduce(half, 512);
instantiate_mla_reduce(bfloat16_t, 512);
