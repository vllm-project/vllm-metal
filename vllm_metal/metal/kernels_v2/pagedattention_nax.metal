// SPDX-License-Identifier: Apache-2.0
// NAX (M5 tensor-unit) unified paged prefill attention. Portions adapted from
// MLX steel_attention_nax (MIT, Copyright © 2025 Apple Inc.).
//
// QK^T and PV use MPP matmul2d operations. Q/K/V move directly from
// device memory to register fragments without threadgroup staging.
// relaxed_precision=true is required by the cooperative-tensor register layout
// mirrored in nax_coord(); it also truncates the fp32 P operand of PV.
//
// Each threadgroup owns one KV head and BQ token-major (tok, local_head)
// query pairs across 4 simdgroups (BQ=64 by default, 16 pairs per simdgroup),
// sharing every 32-token KV tile in L1 for any GQA ratio (G >= 1), varlen
// multi-sequence batches, mixed decode+prefill offsets, sliding windows,
// softcap, sinks, and distance bias. Invalid tail pairs read a valid row in the
// prologue (and masked out at store), so both full and partial Q blocks run
// the unguarded inner loop on every complete KV tile. Each simdgroup caps its
// output accumulator at 128 columns (64 FP32 registers/lane, VD<=8): head size
// 256 teams 2 simdgroups per 16 queries (BQ=32, 2 key halves), and head size
// 512 teams all 4 simdgroups per 16 queries (BQ=16, 2 key halves x 2 dim
// halves), exchanging FP32 scores in 4 KiB of threadgroup memory.
//
// A split launch packs query tiles and KV partitions into grid.y. Direct
// writers in the same batch skip both the FP32 workspace and the reducer.
//
// Each 16-row K/V fragment is two 8-token page-local loads. Block sizes
// 8/16/32 therefore need four block-table lookups per 32-token KV tile.
// This optional metallib requires macOS 26.2.

#include "utils.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

constant bool nax_use_sinks [[function_constant(40)]];
constant bool nax_split_kv [[function_constant(42)]];
constant int nax_bias_extent [[function_constant(140)]];
constant bool nax_query_sinks [[function_constant(141)]];
constant bool nax_use_bias = nax_bias_extent > 0;

// Matches kernels::NaxSpan. Equal prefixes (zero work) are skipped.
struct NaxSpan {
  int first_tile, first_reduce, first_slot, splits, start, tokens;
};

template <bool REDUCE>
METAL_FUNC int nax_request(constant NaxSpan *spans, int n, int target) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) / 2;
    int start = REDUCE ? spans[mid].first_reduce : spans[mid].first_tile;
    if (start <= target) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

template <typename T>
using nax_frag8 = metal::vec<T, 8>;

#define NAX_FINITE_MIN (-3.402823466e+38f)

// Lane -> (col base fn, row fm) inside a 16x16 fragment: each lane owns rows
// {fm, fm+8} x cols {fn..fn+3}, element i*4+j = (fm + i*8, fn + j). Mirrors
// mlx BaseNAXFrag::get_coord; see the relaxed_precision note above for why
// this map is descriptor-dependent.
METAL_FUNC short2 nax_coord() {
  const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2{fn, fm};
}

// C[16x32] (two 16x16 frags) += A[16x16] @ B, one simdgroup.
//   TB=true : B frags are rows 0-15 / 16-31 of a (32 tokens x 16) tile (K^T)
//   TB=false: B frags are cols 0-15 / 16-31 of a (16 x 32) tile (V)
template <typename CT, typename AT, typename BT, bool TB>
METAL_FUNC void nax_mma(thread nax_frag8<CT>& Cn0, thread nax_frag8<CT>& Cn1,
                        const thread nax_frag8<AT>& A,
                        const thread nax_frag8<BT>& Bn0,
                        const thread nax_frag8<BT>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16,
      /*transpose_left=*/false, /*transpose_right=*/TB,
      /*relaxed_precision=*/true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
  auto ct_b = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>, CT>();
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

// C[16x16] += Q[16x32] @ K[16x32]^T, one simdgroup.
template <typename T>
METAL_FUNC void nax_qk_16x16(
    thread nax_frag8<float>& scores,
    const thread metal::vec<T, 16>& q,
    const thread metal::vec<T, 16>& k) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32,
      /*transpose_left=*/false, /*transpose_right=*/true,
      /*relaxed_precision=*/true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a)>,
      metal::remove_addrspace_t<decltype(b)>, float>();
#pragma clang loop unroll(full)
  for (short j = 0; j < 16; j++) {
    a[j] = q[j];
    b[j] = k[j];
  }
#pragma clang loop unroll(full)
  for (short j = 0; j < 8; j++) c[j] = scores[j];
  op.run(a, b, c);
#pragma clang loop unroll(full)
  for (short j = 0; j < 8; j++) scores[j] = c[j];
}

struct NaxMaxOp {
  METAL_FUNC static float apply(float a, float b) { return metal::max(a, b); }
};
struct NaxSumOp {
  METAL_FUNC static float apply(float a, float b) { return a + b; }
};

// Reduce each of the lane's 2 rows across the 4 lanes sharing it. The row
// index depends only on lane bits {4,2,1}, so the 4 lanes of a row differ in
// bits {0,3} -> xor masks 1 then 8 (same butterfly as the tiled kernel).
template <typename Op>
METAL_FUNC void nax_row_reduce(const thread nax_frag8<float>& f,
                               thread float* vals) {
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    float r = Op::apply(Op::apply(f[i * 4 + 0], f[i * 4 + 1]),
                        Op::apply(f[i * 4 + 2], f[i * 4 + 3]));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(1)));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(8)));
    vals[i] = Op::apply(vals[i], r);
  }
}

// One 32-token KV tile of the online-softmax loop. GUARDED=false is called for
// every tile whose 32 KV tokens are all < seq_len (for both full and partial Q
// blocks, since invalid Q rows are clamped in the prologue). GUARDED=true
// handles only the final partial KV tile when seq_len is not a multiple of 32.
template <typename T, int HEAD_SIZE, int BLOCK_SIZE, bool GUARDED,
          int VALUE_SIZE, int TEAM_SIMDGROUPS>
METAL_FUNC void nax_kv_tile(
    const int tile_start,
    const thread metal::array<const device T *, 2> &q_row,
    const thread metal::array<const device T *, 2> &bias_row,
    const uchar2 tok_rel,
    const int min_q_abs_tg,
    device const T *k_cache,
    device const T *v_cache,
    device const int *block_tables,
    const long bt_row,
    const int kv_block_stride,
    const long kv_token_stride,
    const int kv_head_idx,
    const int kv_head_stride,
    const int seq_len,
    const short fm,
    const short fn,
    const int min_q_abs_sg,
    const float scale_log2,
    const float softcapping,
    const int sliding_window,
    thread nax_frag8<float> *Otile,
    thread float *max_score,
    thread float *sum_score,
    threadgroup float4 *exchange,
    uint team_base,
    int member) {
  constexpr int TILE_KV = 32;
  constexpr int TD = HEAD_SIZE / 16;
  constexpr int VD = VALUE_SIZE / 16;
  static_assert(TEAM_SIMDGROUPS == 1 || TEAM_SIMDGROUPS == 2 ||
                    TEAM_SIMDGROUPS == 4,
                "simdgroup team size must be 1, 2, or 4");
  using T4 = metal::vec<T, 4>;

  // Resolve the tile's 4 half-bases (one block lookup each) and fold in
  // this lane's row, so the load loops are pure `ptr + constant` vec4s.
  const device T *k_row[4];
  const device T *v_row[4];
  bool kv_ok[4];
#pragma clang loop unroll(full)
  for (short h = 0; h < 4; h++) {
    const int tok = tile_start + h * 8;
    long off = 0;
    short rows = 8;
    if (!GUARDED || tok < seq_len) {
      const long pb = long(block_tables[bt_row + tok / BLOCK_SIZE]);
      off = pb * long(kv_block_stride)
          + long(tok % BLOCK_SIZE) * kv_token_stride
          + kv_head_idx * long(kv_head_stride);
      if (GUARDED) rows = short(min(8, seq_len - tok));
    } else {
      rows = 0;
    }
    const long lane_off = off + fm * kv_token_stride + fn;
    k_row[h] = k_cache + lane_off;
    v_row[h] = v_cache + lane_off;
    kv_ok[h] = !GUARDED || fm < rows;
  }

  // S = Q K^T. Q is re-read per KV tile to reduce register pressure; q_row[i]
  // is clamped to a valid pair in the prologue so Q loads are always in bounds.
  nax_frag8<float> S0 = nax_frag8<float>(0.0f);
  nax_frag8<float> S1 = nax_frag8<float>(0.0f);
  if constexpr (TEAM_SIMDGROUPS > 1) {
    constexpr int DIM_SPLITS = TEAM_SIMDGROUPS / 2;
    constexpr int STEP_TD = TD / DIM_SPLITS;
    static_assert(STEP_TD % 2 == 0 && VD >= 8 && VD % 4 == 0,
                  "cooperative QK teams require 32-dim QK steps and a PV midpoint barrier");
    const int key_side = member / DIM_SPLITS;
    const short td_base = short((member % DIM_SPLITS) * STEP_TD);
#pragma clang loop unroll_count(4)
    for (short id = 0; id < STEP_TD; id += 2) {
      metal::vec<T, 16> Qf, Kf;
#pragma clang loop unroll(full)
      for (short sub = 0; sub < 2; sub++) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; i++) {
          const short off = (td_base + id + sub) * 16;
          const short h = short(2 * key_side + i);
          const T4 qv = *(const device T4 *)(q_row[i] + off);
          const T4 k = (!GUARDED || kv_ok[h])
              ? *(const device T4 *)(k_row[h] + off) : T4(T(0));
#pragma clang loop unroll(full)
          for (short j = 0; j < 4; j++) {
            Qf[sub * 8 + i * 4 + j] = qv[j];
            Kf[sub * 8 + i * 4 + j] = k[j];
          }
        }
      }
      nax_qk_16x16<T>(S0, Qf, Kf);
    }
    // Exchange (and for D=512, sum the two 256-dim halves) so every group in
    // the team holds keys 0-15 in S0 and keys 16-31 in S1.
    const uint dst = team_base + uint(member) * 64;
    exchange[dst] = float4(S0[0], S0[1], S0[2], S0[3]);
    exchange[dst + 32] = float4(S0[4], S0[5], S0[6], S0[7]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (DIM_SPLITS == 1) {
      const uint src = team_base + uint(1 - member) * 64;
      const float4 lo = exchange[src], hi = exchange[src + 32];
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        S1[j] = member == 0 ? lo[j] : S0[j];
        S1[j + 4] = member == 0 ? hi[j] : S0[j + 4];
        S0[j] = member == 0 ? S0[j] : lo[j];
        S0[j + 4] = member == 0 ? S0[j + 4] : hi[j];
      }
    } else {
      const float4 s0_lo = exchange[team_base] + exchange[team_base + 64];
      const float4 s0_hi = exchange[team_base + 32] + exchange[team_base + 96];
      const float4 s1_lo = exchange[team_base + 128] + exchange[team_base + 192];
      const float4 s1_hi = exchange[team_base + 160] + exchange[team_base + 224];
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        S0[j] = s0_lo[j];
        S0[j + 4] = s0_hi[j];
        S1[j] = s1_lo[j];
        S1[j + 4] = s1_hi[j];
      }
    }
  } else {
#pragma clang loop unroll_count(4)
    for (short id = 0; id < TD; id++) {
      nax_frag8<T> Qf, K0, K1;
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const T4 qv = *(const device T4 *)(q_row[i] + id * 16);
        T4 k0, k1;
        if (GUARDED) {
          // K frag 0 rows 0-15 = halves {0,1}; frag 1 rows 16-31 = {2,3}.
          k0 = kv_ok[i] ? *(const device T4 *)(k_row[i] + id * 16) : T4(T(0));
          k1 = kv_ok[2 + i]
              ? *(const device T4 *)(k_row[2 + i] + id * 16) : T4(T(0));
        } else {
          k0 = *(const device T4 *)(k_row[i] + id * 16);
          k1 = *(const device T4 *)(k_row[2 + i] + id * 16);
        }
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          Qf[i * 4 + j] = qv[j];
          K0[i * 4 + j] = k0[j];
          K1[i * 4 + j] = k1[j];
        }
      }
      nax_mma<float, T, T, true>(S0, S1, Qf, K0, K1);
    }
  }

  // The newest key must be outside even the earliest query's bias band.
  const bool tile_no_mask =
      (tile_start + TILE_KV - 1) <= min_q_abs_sg - nax_bias_extent
      && softcapping <= 0.0f
      && sliding_window < 0
      && (!GUARDED || (tile_start + TILE_KV) <= seq_len);
  if (tile_no_mask) {
#pragma clang loop unroll(full)
    for (short e = 0; e < 8; e++) {
      S0[e] *= scale_log2;
      S1[e] *= scale_log2;
    }
  } else {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      const int row_q_abs = min_q_abs_tg + int(i == 0 ? tok_rel.x : tok_rel.y);
      const int row_distance = row_q_abs - tile_start - fn;
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
#pragma clang loop unroll(full)
        for (short f = 0; f < 2; f++) {
          const int kv_pos = tile_start + f * 16 + fn + j;
          float s = (f == 0 ? S0[i * 4 + j] : S1[i * 4 + j]) * scale_log2;
          if (softcapping > 0.0f) {
            const float s_orig = s / M_LOG2E_F;
            s = softcapping * precise::tanh(s_orig / softcapping)
                * M_LOG2E_F;
          }
          const int distance = row_distance - f * 16 - j;
          if (nax_use_bias && uint(distance) < uint(nax_bias_extent)) {
            s += float(bias_row[i][distance]) * M_LOG2E_F;
          }
          bool masked = kv_pos > row_q_abs;
          if (GUARDED) masked = masked || (kv_pos >= seq_len);
          if (sliding_window >= 0)
            masked = masked || (kv_pos < row_q_abs + 1 - sliding_window);
          const float v = masked ? NAX_FINITE_MIN : s;
          if (f == 0) S0[i * 4 + j] = v; else S1[i * 4 + j] = v;
        }
      }
    }
  }

  // Online softmax, finite-sentinel form: masked logits are NAX_FINITE_MIN
  // and exp gets a zero select so rows whose sliding window has not opened yet
  // stay exact (running max remains the sentinel rather than exp2(0) = 1).
  float new_max[2] = {max_score[0], max_score[1]};
  nax_row_reduce<NaxMaxOp>(S0, new_max);
  nax_row_reduce<NaxMaxOp>(S1, new_max);

  float factor[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    factor[i] = fast::exp2(max_score[i] - new_max[i]);
    max_score[i] = new_max[i];
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; j++) {
      const float s0 = S0[i * 4 + j];
      const float s1 = S1[i * 4 + j];
      S0[i * 4 + j] =
          (s0 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s0 - new_max[i]);
      S1[i * 4 + j] =
          (s1 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s1 - new_max[i]);
    }
  }

  float row_sum[2] = {0.0f, 0.0f};
  nax_row_reduce<NaxSumOp>(S0, row_sum);
  nax_row_reduce<NaxSumOp>(S1, row_sum);
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    sum_score[i] = sum_score[i] * factor[i] + row_sum[i];
  }
#pragma clang loop unroll(full)
  for (short d = 0; d < VD; d++) {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        Otile[d][i * 4 + j] *= factor[i];
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);

  // O += P @ V. V is re-read per d-pair like MLX; bases are already resolved.
#pragma clang loop unroll(full)
  for (short id = 0; id < VD; id += 2) {
    if (VD >= 8 && id == VD / 2) {
      // Also fences score-buffer reads before the next tile overwrites exchange.
      threadgroup_barrier(TEAM_SIMDGROUPS > 1 ? mem_flags::mem_threadgroup
                                              : mem_flags::mem_none);
    }
#pragma clang loop unroll(full)
    for (short f = 0; f < 2; f++) {
      nax_frag8<T> V0, V1;
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const short h = 2 * f + i;
        T4 v0, v1;
        if (GUARDED) {
          v0 = kv_ok[h]
              ? *(const device T4 *)(v_row[h] + id * 16) : T4(T(0));
          v1 = kv_ok[h]
              ? *(const device T4 *)(v_row[h] + (id + 1) * 16) : T4(T(0));
        } else {
          v0 = *(const device T4 *)(v_row[h] + id * 16);
          v1 = *(const device T4 *)(v_row[h] + (id + 1) * 16);
        }
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          V0[i * 4 + j] = v0[j];
          V1[i * 4 + j] = v1[j];
        }
      }
      nax_mma<float, float, T, false>(
          Otile[id], Otile[id + 1], (f == 0 ? S0 : S1), V0, V1);
    }
  }
}

template <typename T, int HEAD_SIZE, int BLOCK_SIZE>
[[kernel, max_total_threads_per_threadgroup(128)]] void paged_attention_nax(
    device T *out [[buffer(2)]],
    device const T *q [[buffer(3)]],
    device const T *k_cache [[buffer(4)]],
    device const T *v_cache [[buffer(5)]],
    const constant int &group_size [[buffer(7)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcapping [[buffer(10)]],
    device const int *block_tables [[buffer(11)]],
    device const int *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const constant int &kv_block_stride [[buffer(16)]],
    const constant int &kv_head_stride [[buffer(17)]],
    device const float *sinks
    [[buffer(18), function_constant(nax_use_sinks)]],
    device const int *cu_seqlens_q [[buffer(19)]],
    const constant int &num_seqs [[buffer(20)]],
    const constant int &sliding_window [[buffer(21)]],
    device float *partial_out
    [[buffer(23), function_constant(nax_split_kv)]],
    device float2 *partial_ml
    [[buffer(24), function_constant(nax_split_kv)]],
    constant NaxSpan *spans
    [[buffer(25), function_constant(nax_split_kv)]],
    const constant int &first_seq
    [[buffer(26), function_constant(nax_split_kv)]],
    device const T *relative_bias
    [[buffer(28), function_constant(nax_use_bias)]],
    const constant int &q_block_offset [[buffer(30)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]])
{
  // Match nax_team_simdgroups and nax_bq in paged_attention_kernels.h: cap
  // each simdgroup's output accumulator at 128 columns (<= 64 FP32 regs/lane).
  constexpr int MAX_VALUE_COLS = 128;
  constexpr int TEAM_SIMDGROUPS =
      (HEAD_SIZE + MAX_VALUE_COLS - 1) / MAX_VALUE_COLS;
  constexpr int BQ = 64 / TEAM_SIMDGROUPS;
  constexpr int TILE_KV = 32;  // 2 K fragments of 16 tokens
  constexpr int VALUE_SIZE = HEAD_SIZE / TEAM_SIMDGROUPS;
  constexpr int VD = VALUE_SIZE / 16;
  static_assert(HEAD_SIZE % 16 == 0, "HEAD_SIZE must be a multiple of 16");
  static_assert(VALUE_SIZE <= MAX_VALUE_COLS && VALUE_SIZE % 32 == 0 &&
                HEAD_SIZE % VALUE_SIZE == 0,
                "value slices must partition the head into <=128-col 32-aligned tiles");
  static_assert(BLOCK_SIZE % 8 == 0,
                "an 8-token fragment half must never cross a block boundary");

  const int kv_head_idx = int(tgp.x);
  const int sg = int(sg_idx) / TEAM_SIMDGROUPS;
  const int v_slice = int(sg_idx) % TEAM_SIMDGROUPS;
  const uint team_base = uint(sg * TEAM_SIMDGROUPS) * 64 +
                         __metal_get_thread_index_in_simdgroup(ushort());
  threadgroup float4 exchange[TEAM_SIMDGROUPS > 1 ? 256 : 1];
  const long kv_token_stride = long(num_kv_heads) * kv_head_stride;
  int seq_idx, q_seq_start, query_len, pair_pos_start;
  int split_idx = 0, splits = 1, first_slot = 0;
  if (nax_split_kv) {
    const int i = nax_request<false>(spans, num_seqs - first_seq, int(tgp.y));
    const NaxSpan span = spans[i];
    seq_idx = first_seq + i;
    q_seq_start = span.start;
    query_len = span.tokens;
    splits = span.splits;
    first_slot = span.first_slot;
    const int tile = int(tgp.y) - span.first_tile;
    split_idx = tile % splits;
    pair_pos_start = (tile / splits) * BQ;
  } else {
    const int block = int(tgp.y) + q_block_offset;
    seq_idx = find_seq_idx<BQ>(cu_seqlens_q, block, num_seqs, group_size);
    q_seq_start = cu_seqlens_q[seq_idx];
    query_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
    pair_pos_start = (block - first_q_block<BQ>(
        q_seq_start, seq_idx, group_size)) * BQ;
  }
  const int seq_pairs = query_len * group_size;
  if (pair_pos_start >= seq_pairs) return;

  const int seq_len = context_lens[seq_idx];
  const int context_len = seq_len - query_len;
  const int valid_pairs = min(BQ, seq_pairs - pair_pos_start);

  const short2 sc = nax_coord();
  const short fm = sc.y;
  const short fn = sc.x;
  using T4 = metal::vec<T, 4>;

  const int value_offset =
      VALUE_SIZE == HEAD_SIZE ? 0 : v_slice * VALUE_SIZE;
  v_cache += value_offset;

  const int min_tok_tg = pair_pos_start / group_size;
  const int max_tok_tg = (pair_pos_start + valid_pairs - 1) / group_size;
  const int min_q_abs_tg = context_len + min_tok_tg;

  metal::array<const device T *, 2> q_row;
  metal::array<const device T *, 2> bias_row;
  uchar2 tok_rel;
  float max_score[2];
  float sum_score[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    const int pair = pair_pos_start + sg * 16 + fm + i * 8;
    const int safe_pair = pair < seq_pairs ? pair : (seq_pairs - 1);
    const int tok = safe_pair / group_size;
    const int lh = safe_pair - tok * group_size;
    const int head_idx = kv_head_idx * group_size + lh;
    if (i == 0) tok_rel.x = uchar(tok - min_tok_tg);
    else tok_rel.y = uchar(tok - min_tok_tg);
    q_row[i] = q + long(q_seq_start + tok) * q_stride
             + head_idx * HEAD_SIZE + fn;
    const long row_head =
        long(q_seq_start + tok) * num_kv_heads * group_size + head_idx;
    if (nax_use_bias) {
      bias_row[i] = relative_bias + row_head * nax_bias_extent;
    }
    // Only the first partition contributes the sink to the denominator.
    if (nax_use_sinks && split_idx == 0) {
      max_score[i] = M_LOG2E_F * sinks[nax_query_sinks ? row_head : head_idx];
      sum_score[i] = 1.0f;
    } else {
      max_score[i] = NAX_FINITE_MIN;
      sum_score[i] = 0.0f;
    }
  }
  const long bt_row = long(seq_idx) * max_num_blocks_per_seq;

  nax_frag8<float> Otile[VD];
#pragma clang loop unroll(full)
  for (short d = 0; d < VD; d++) Otile[d] = nax_frag8<float>(0.0f);

  const float scale_log2 = scale * M_LOG2E_F;
  const int min_q_abs_sg =
      context_len + min(pair_pos_start + sg * 16, seq_pairs - 1) / group_size;

  // Sliding window: tiles before every row's window are fully masked -> skip.
  int kb_start = 0;
  if (sliding_window >= 0) {
    kb_start = max(0, (context_len + min_tok_tg + 1 - sliding_window) / TILE_KV);
  }
  const int num_kv_tiles = (seq_len + TILE_KV - 1) / TILE_KV;
  int kb_end = min(num_kv_tiles, (context_len + max_tok_tg) / TILE_KV + 1);
  if (nax_split_kv && splits > 1) {
    // Partition only the causal/window-visible range for this query tile.
    const uint tiles = uint(max(0, kb_end - kb_start));
    kb_end = kb_start + int(tiles * uint(split_idx + 1) / uint(splits));
    kb_start += int(tiles * uint(split_idx) / uint(splits));
  }
  // Keep loop bounds uniform across the threadgroup (nax_kv_tile has a
  // threadgroup barrier). Clamped q_row lets partial Q blocks run all complete
  // KV tiles unguarded; only a trailing partial KV tile runs guarded.
  const int kb_full_end = max(kb_start, min(kb_end, seq_len / TILE_KV));

  for (int kb = kb_start; kb < kb_full_end; kb++) {
    nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, false, VALUE_SIZE, TEAM_SIMDGROUPS>(
        kb * TILE_KV, q_row, bias_row, tok_rel, min_q_abs_tg, k_cache, v_cache,
        block_tables, bt_row, kv_block_stride, kv_token_stride, kv_head_idx,
        kv_head_stride, seq_len, fm, fn, min_q_abs_sg, scale_log2, softcapping,
        sliding_window, Otile, max_score, sum_score, exchange, team_base, v_slice);
  }
  for (int kb = kb_full_end; kb < kb_end; kb++) {
    nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, true, VALUE_SIZE, TEAM_SIMDGROUPS>(
        kb * TILE_KV, q_row, bias_row, tok_rel, min_q_abs_tg, k_cache, v_cache,
        block_tables, bt_row, kv_block_stride, kv_token_stride, kv_head_idx,
        kv_head_stride, seq_len, fm, fn, min_q_abs_sg, scale_log2, softcapping,
        sliding_window, Otile, max_score, sum_score, exchange, team_base, v_slice);
  }

  threadgroup_barrier(mem_flags::mem_none);
  if (nax_split_kv && splits > 1) {
    const int num_heads = num_kv_heads * group_size;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      const int pair = pair_pos_start + sg * 16 + fm + i * 8;
      if (pair < seq_pairs) {
        const int tok = pair / group_size;
        const int lh = pair - tok * group_size;
        const int head_idx = kv_head_idx * group_size + lh;
        const long slot = long(first_slot) * num_heads +
            (long(tok) * num_heads + head_idx) * splits + split_idx;
        if (v_slice == 0 && fn == 0) {
          partial_ml[slot] = float2(max_score[i], sum_score[i]);
        }
        if (sum_score[i] > 0.0f) {
          device float *po =
              partial_out + slot * HEAD_SIZE + value_offset + fn;
#pragma clang loop unroll(full)
          for (short d = 0; d < VD; d++) {
            *(device float4 *)(po + d * 16) = float4(
                Otile[d][i * 4 + 0], Otile[d][i * 4 + 1],
                Otile[d][i * 4 + 2], Otile[d][i * 4 + 3]);
          }
        }
      }
    }
    return;
  }
  // Normalize and store valid rows only.
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    if (pair_pos_start + sg * 16 + fm + i * 8 < seq_pairs) {
      // Match tiled attention's zero-denominator guard for fully masked rows.
      const float rcp = 1.0f / (sum_score[i] + 1e-6f);
      device T *out_row = out + (q_row[i] - q) + value_offset;
#pragma clang loop unroll(full)
      for (short d = 0; d < VD; d++) {
        T4 ov;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          ov[j] = static_cast<T>(Otile[d][i * 4 + j] * rcp);
        }
        *(device T4 *)(out_row + d * 16) = ov;
      }
    }
  }
}

#define instantiate_paged_attention_nax(type, head_size, block_size)         \
  template [[host_name("paged_attention_nax_" #type                          \
                       "_hs" #head_size "_bs" #block_size)]]                 \
  [[kernel]] void paged_attention_nax<type, head_size, block_size>(          \
      device type *out [[buffer(2)]],                                        \
      device const type *q [[buffer(3)]],                                    \
      device const type *k_cache [[buffer(4)]],                              \
      device const type *v_cache [[buffer(5)]],                              \
      const constant int &group_size [[buffer(7)]],                          \
      const constant int &num_kv_heads [[buffer(8)]],                        \
      const constant float &scale [[buffer(9)]],                             \
      const constant float &softcapping [[buffer(10)]],                      \
      device const int *block_tables [[buffer(11)]],                         \
      device const int *context_lens [[buffer(12)]],                         \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],             \
      const constant int &q_stride [[buffer(15)]],                           \
      const constant int &kv_block_stride [[buffer(16)]],                    \
      const constant int &kv_head_stride [[buffer(17)]],                     \
      device const float *sinks                                              \
      [[buffer(18), function_constant(nax_use_sinks)]],                      \
      device const int *cu_seqlens_q [[buffer(19)]],                         \
      const constant int &num_seqs [[buffer(20)]],                           \
      const constant int &sliding_window [[buffer(21)]],                     \
      device float *partial_out                                              \
      [[buffer(23), function_constant(nax_split_kv)]],                       \
      device float2 *partial_ml                                              \
      [[buffer(24), function_constant(nax_split_kv)]],                       \
      constant NaxSpan *spans                                               \
      [[buffer(25), function_constant(nax_split_kv)]],                       \
      const constant int &first_seq                                         \
      [[buffer(26), function_constant(nax_split_kv)]],                       \
      device const type *relative_bias                                       \
      [[buffer(28), function_constant(nax_use_bias)]],                        \
      const constant int &q_block_offset [[buffer(30)]],                     \
      uint3 tgp [[threadgroup_position_in_grid]],                            \
      uint sg_idx [[simdgroup_index_in_threadgroup]]);

#define instantiate_paged_attention_nax_all(type)                            \
  instantiate_paged_attention_nax(type, 64, 8);                              \
  instantiate_paged_attention_nax(type, 64, 16);                             \
  instantiate_paged_attention_nax(type, 64, 32);                             \
  instantiate_paged_attention_nax(type, 128, 8);                             \
  instantiate_paged_attention_nax(type, 128, 16);                            \
  instantiate_paged_attention_nax(type, 128, 32);                            \
  instantiate_paged_attention_nax(type, 256, 8);                             \
  instantiate_paged_attention_nax(type, 256, 16);                            \
  instantiate_paged_attention_nax(type, 256, 32);                            \
  instantiate_paged_attention_nax(type, 96, 8);                              \
  instantiate_paged_attention_nax(type, 96, 16);                             \
  instantiate_paged_attention_nax(type, 96, 32);                             \
  instantiate_paged_attention_nax(type, 512, 8);                             \
  instantiate_paged_attention_nax(type, 512, 16);                            \
  instantiate_paged_attention_nax(type, 512, 32);

instantiate_paged_attention_nax_all(half);
instantiate_paged_attention_nax_all(bfloat16_t);

// Split-KV reduce for paged_attention_nax (num_splits <= 32). One 32-thread
// simdgroup reduces one (prefill_tok, head_idx) row across splits using
// uniform simd_shuffle weights with zero threadgroup memory or barriers.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]]
void paged_attention_nax_split_reduce(
    device T *out [[buffer(0)]],
    device const float *partial_out [[buffer(1)]],
    device const float2 *partial_ml [[buffer(2)]],
    constant NaxSpan *spans [[buffer(3)]],
    const constant int &head_size [[buffer(4)]],
    const constant int &num_spans [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 tgpg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
  using T4 = metal::vec<T, 4>;
  const int head_idx = int(tgp.x);
  const int num_heads = int(tgpg.x);
  const NaxSpan span = spans[nax_request<true>(spans, num_spans, int(tgp.y))];
  const int tok = int(tgp.y) - span.first_reduce;
  const int num_splits = span.splits;
  const long slot = long(span.first_slot) * num_heads +
      (long(tok) * num_heads + head_idx) * num_splits;
  const device float2 *row_ml = partial_ml + slot;
  const float2 ml =
      lane < uint(num_splits) ? row_ml[lane] : float2(NAX_FINITE_MIN, 0.0f);
  const bool valid_s = ml.y > 0.0f;
  const float M = simd_max(valid_s ? ml.x : NAX_FINITE_MIN);
  const float my_w = valid_s ? fast::exp2(ml.x - M) : 0.0f;
  const float L = simd_sum(ml.y * my_w);
  const float rcp = 1.0f / (L + 1e-6f);

  const device float *row_po = partial_out + slot * head_size;
  device T *out_row = out +
      (long(span.start + tok) * num_heads + head_idx) * head_size;

  for (int d_base = 0; d_base < head_size; d_base += 128) {
    const int d = d_base + int(lane) * 4;
    float4 acc = float4(0.0f);
    for (int s = 0; s < num_splits; s++) {
      const float w = simd_shuffle(my_w, ushort(s));
      if (w > 0.0f && d < head_size) {
        acc += w * *(const device float4 *)(row_po + long(s) * head_size + d);
      }
    }
    if (d < head_size) {
      *(device T4 *)(out_row + d) = T4(acc * rcp);
    }
  }
}

#define instantiate_paged_attention_nax_split_reduce(type)                   \
  template [[host_name("paged_attention_nax_split_reduce_" #type)]]          \
  [[kernel]] void paged_attention_nax_split_reduce<type>(                    \
      device type *out [[buffer(0)]],                                        \
      device const float *partial_out [[buffer(1)]],                         \
      device const float2 *partial_ml [[buffer(2)]],                         \
      constant NaxSpan *spans [[buffer(3)]],                                \
      const constant int &head_size [[buffer(4)]],                          \
      const constant int &num_spans [[buffer(5)]],                          \
      uint3 tgp [[threadgroup_position_in_grid]],                            \
      uint3 tgpg [[threadgroups_per_grid]],                                  \
      uint lane [[thread_index_in_simdgroup]]);

instantiate_paged_attention_nax_split_reduce(half);
instantiate_paged_attention_nax_split_reduce(bfloat16_t);
