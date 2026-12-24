// Portions of this file are adapted from Apple's MLX framework
// (https://github.com/ml-explore/mlx)
// Licensed under the Apache License 2.0
// Copyright © 2023 Apple Inc.

// Portions of this file are adapted from the vLLM project
// (https://github.com/vllm-project/vllm)
// Licensed under the Apache License 2.0
// Copyright contributors to the vLLM project

#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// Shared normalization contract for split-KV producers and their reducer.
constant constexpr float kPagedAttentionSoftmaxEpsilon = 1e-6f;

// ========================================== Block sum utility

template <int NUM_WARPS, int NUM_SIMD_LANES>
inline float block_sum(threadgroup float *red_smem, float sum, uint simd_tid,
                       uint simd_lid) {
#pragma unroll
  for (int mask = NUM_SIMD_LANES / 2; mask >= 1; mask /= 2) {
    sum += simd_shuffle_xor(sum, mask);
  }
  if (simd_lid == 0) {
    red_smem[simd_tid] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lid < NUM_WARPS) {
    sum = red_smem[simd_lid];
  }
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    sum += simd_shuffle_xor(sum, mask);
  }
  return simd_shuffle(sum, 0);
}

// ========================================== Helpers & function constants

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define DIVIDE_ROUND_UP(a, b) (((a) + (b) - 1) / (b))

// ========================================== Function constants

constant bool use_partitioning [[function_constant(10)]];
constant bool use_sinks [[function_constant(40)]];
constant bool use_mm_prefix [[function_constant(120)]];
// Block-draft prefix window: anchor sliding_window at context_len (the start of
// each sequence's query block) instead of moving with each query row.
constant bool block_anchored_window_fc [[function_constant(121)]];
constant bool block_anchored_window = is_function_constant_defined(block_anchored_window_fc)
    ? block_anchored_window_fc : false;
constant bool use_compact_scratch [[function_constant(130)]];
constant int relative_bias_extent_fc [[function_constant(140)]];
constant int relative_bias_extent = is_function_constant_defined(relative_bias_extent_fc)
    ? relative_bias_extent_fc : 0;
constant bool use_relative_bias = relative_bias_extent > 0;
constant bool query_sinks_fc [[function_constant(141)]];
constant bool use_query_sinks = is_function_constant_defined(query_sinks_fc)
    ? query_sinks_fc : false;
constant bool use_visible_window_fc [[function_constant(150)]];
constant bool use_visible_window = is_function_constant_defined(use_visible_window_fc)
    ? use_visible_window_fc : false;
constant bool use_runtime_partition_fc [[function_constant(151)]];
constant bool use_runtime_partition = is_function_constant_defined(use_runtime_partition_fc)
    ? use_runtime_partition_fc : false;
constant int gqa_kv_splits_fc [[function_constant(15)]];
constant int gqa_kv_splits = is_function_constant_defined(gqa_kv_splits_fc)
    ? gqa_kv_splits_fc : 1;
constant bool use_kv_splits = gqa_kv_splits > 1;
constant bool use_softcap_fc [[function_constant(160)]];
constant bool use_softcap = is_function_constant_defined(use_softcap_fc)
    ? use_softcap_fc : false;
constant bool use_varlen_q_fc [[function_constant(170)]];
constant bool use_varlen_q = is_function_constant_defined(use_varlen_q_fc)
    ? use_varlen_q_fc : false;
constant bool use_unit_stride_fc [[function_constant(180)]];
constant bool use_unit_stride = is_function_constant_defined(use_unit_stride_fc)
    ? use_unit_stride_fc : false;

inline int64_t paged_attention_reduce_offset(
    int query_token, int head, int num_heads, int partitions, int head_size) {
  return (static_cast<int64_t>(query_token) * num_heads + head) *
      partitions * head_size;
}

inline int64_t paged_attention_compact_offset(
    int sequence, int head, int num_heads,
    const device int64_t *partition_offsets) {
  const int64_t start = partition_offsets[sequence];
  const int64_t count = partition_offsets[sequence + 1] - start;
  return start * num_heads + head * count;
}

template <typename T, int HEAD_SIZE, int NUM_THREADS, int NUM_SIMD_LANES,
          int PARTITION_SIZE = 0>
[[kernel]] void paged_attention_v2_reduce(
    device T *out [[buffer(0)]], const device float *exp_sums [[buffer(1)]],
    const device float *max_logits [[buffer(2)]],
    const device T *tmp_out [[buffer(3)]],
    device uint32_t *context_lens [[buffer(4)]],
    const constant int &max_num_partitions [[buffer(5)]],
    const device float *sinks
    [[buffer(6), function_constant(use_sinks)]],
    device const int32_t *cu_seqlens_q [[buffer(7)]],
    const constant int &num_seqs [[buffer(8)]],
    const device int64_t *partition_offsets
    [[buffer(9), function_constant(use_compact_scratch)]],
    const constant int &visible_window
    [[buffer(10), function_constant(use_visible_window)]],
    const constant int &runtime_partition_size
    [[buffer(11), function_constant(use_runtime_partition)]],
    threadgroup char *shared_mem [[threadgroup(0)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simd_tid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int num_heads = threadgroups_per_grid.x;
  const int head_idx = threadgroup_position_in_grid.x;
  const int q_token_idx = threadgroup_position_in_grid.y;
  const int seq_idx = find_seq_idx(cu_seqlens_q, q_token_idx, num_seqs);
  const int q_seq_start = cu_seqlens_q[seq_idx];
  const int q_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
  const int q_pos_in_seq = q_token_idx - q_seq_start;
  const uint32_t context_len = context_lens[seq_idx];
  const int effective_context_len = (int)context_len - q_len + q_pos_in_seq + 1;
  const int partitioned_len = use_visible_window
      ? MIN(effective_context_len, visible_window) : effective_context_len;
  const int psize =
      use_runtime_partition ? runtime_partition_size : PARTITION_SIZE;
  const int num_partitions = DIVIDE_ROUND_UP(MAX(partitioned_len, 0), psize);
  const int64_t out_offset = paged_attention_reduce_offset(
      q_token_idx, head_idx, num_heads, 1, HEAD_SIZE);
  const int64_t stats_offset = use_compact_scratch
      ? paged_attention_compact_offset(q_token_idx, head_idx, num_heads, partition_offsets)
      : paged_attention_reduce_offset(
          q_token_idx, head_idx, num_heads, max_num_partitions, 1);
  const int64_t partial_offset = stats_offset * HEAD_SIZE;

  constexpr int NUM_WARPS = NUM_THREADS / NUM_SIMD_LANES;
  const int warp_idx = simd_tid;
  const int lane = simd_lid;

  threadgroup float red_smem[2 * NUM_WARPS];

  if (num_partitions == 1 && !use_sinks) {
    device T *out_ptr = out + out_offset;
    const device T *tmp_out_ptr = tmp_out + partial_offset;
    for (int i = thread_position_in_threadgroup.x; i < HEAD_SIZE;
         i += threads_per_threadgroup.x) {
      out_ptr[i] = tmp_out_ptr[i];
    }
    return;
  }

  threadgroup float *shared_max_logits =
      reinterpret_cast<threadgroup float *>(shared_mem);
  const device float *max_logits_ptr = max_logits + stats_offset;
  float max_logit = -FLT_MAX;
  for (int i = thread_position_in_threadgroup.x; i < num_partitions;
       i += threads_per_threadgroup.x) {
    const float l = max_logits_ptr[i];
    shared_max_logits[i] = l;
    max_logit = max(max_logit, l);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (int mask = NUM_SIMD_LANES / 2; mask >= 1; mask /= 2) {
    max_logit = max(max_logit, simd_shuffle_xor(max_logit, mask));
  }
  if (lane == 0) {
    red_smem[warp_idx] = max_logit;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_logit = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    max_logit = max(max_logit, simd_shuffle_xor(max_logit, mask));
  }
  max_logit = simd_shuffle(max_logit, 0);

  if (use_sinks) {
    max_logit = max(
        max_logit,
        sinks[(use_query_sinks ? int64_t(q_token_idx) * num_heads : 0) + head_idx] *
            M_LOG2E_F);
  }

  threadgroup float *shared_exp_sums = reinterpret_cast<threadgroup float *>(
      shared_mem + sizeof(float) * num_partitions);
  const device float *exp_sums_ptr = exp_sums + stats_offset;
  float global_exp_sum = 0.0f;
  for (int i = thread_position_in_threadgroup.x; i < num_partitions;
       i += threads_per_threadgroup.x) {
    float l = shared_max_logits[i];
    float rescaled_exp_sum = exp_sums_ptr[i] * exp2(l - max_logit);
    global_exp_sum += rescaled_exp_sum;
    shared_exp_sums[i] = rescaled_exp_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  global_exp_sum = block_sum<NUM_WARPS, NUM_SIMD_LANES>(
      &red_smem[NUM_WARPS], global_exp_sum, simd_tid, simd_lid);

  if (use_sinks) {
    global_exp_sum += exp2(
        sinks[(use_query_sinks ? int64_t(q_token_idx) * num_heads : 0) + head_idx] *
            M_LOG2E_F -
        max_logit);
  }

  const float inv_global_exp_sum =
      1.0f / (global_exp_sum + kPagedAttentionSoftmaxEpsilon);

  const device T *tmp_out_ptr = tmp_out + partial_offset;
  device T *out_ptr = out + out_offset;

#pragma unroll
  for (int i = thread_position_in_threadgroup.x; i < HEAD_SIZE;
       i += NUM_THREADS) {
    float acc = 0.0f;
    for (int j = 0; j < num_partitions; ++j) {
      acc += float(tmp_out_ptr[j * HEAD_SIZE + i]) * shared_exp_sums[j] *
             inv_global_exp_sum;
    }
    out_ptr[i] = T(acc);
  }
}

inline uint32_t gqa_broadcast_page_id(device const uint32_t *bt, int page,
                                      uint lane) {
  uint32_t page_id = 0;
  if (lane == 0) {
    page_id = bt[page];
  }
  return simd_shuffle(page_id, 0);
}

inline float gqa_finalize_score(
    float raw_dot, float scale, float log2e_scale, float softcap) {
  if (use_softcap) {
    const float scaled = raw_dot * scale;
    return softcap * precise::tanh(scaled / softcap) * M_LOG2E_F;
  }
  return raw_dot * log2e_scale;
}

template <typename T, int HEAD_SIZE>
inline void gqa_load_slice(
    device const T *row_base, uint lane,
    thread float (&dst)[(HEAD_SIZE + 31) / 32]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device const T *p = row_base + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      dst[i] = float(p[i * 32]);
    }
    dst[FULL] = (static_cast<int>(lane) < TAIL) ? float(p[FULL * 32]) : 0.f;
  } else if (use_unit_stride) {
    device const T *p = row_base + lane;
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      dst[i] = float(p[i * 32]);
    }
  } else if constexpr (SLICE == 2 || SLICE == 3 || SLICE == 4 || SLICE == 8) {
    const vec<T, SLICE> v = *reinterpret_cast<device const vec<T, SLICE> *>(
        row_base + lane * SLICE);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      dst[i] = float(v[i]);
    }
  } else if constexpr (SLICE == 6) {
    device const T *p = row_base + lane * 6;
    const vec<T, 3> v0 = *reinterpret_cast<device const vec<T, 3> *>(p);
    const vec<T, 3> v1 = *reinterpret_cast<device const vec<T, 3> *>(p + 3);
#pragma unroll
    for (int i = 0; i < 3; i++) {
      dst[i] = float(v0[i]);
      dst[i + 3] = float(v1[i]);
    }
  } else if constexpr (SLICE == 16) {
    device const T *p = row_base + lane * 16;
    const vec<T, 8> v0 = *reinterpret_cast<device const vec<T, 8> *>(p);
    const vec<T, 8> v1 = *reinterpret_cast<device const vec<T, 8> *>(p + 8);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      dst[i] = float(v0[i]);
      dst[i + 8] = float(v1[i]);
    }
  }
}

template <typename T, int HEAD_SIZE>
inline void gqa_store_slice(
    device T *row_base, uint lane,
    thread const float (&src)[(HEAD_SIZE + 31) / 32], float inv_l) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device T *p = row_base + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      p[i * 32] = T(src[i] * inv_l);
    }
    if (static_cast<int>(lane) < TAIL) {
      p[FULL * 32] = T(src[FULL] * inv_l);
    }
  } else if (use_unit_stride) {
    device T *p = row_base + lane;
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      p[i * 32] = T(src[i] * inv_l);
    }
  } else if constexpr (SLICE == 2 || SLICE == 3 || SLICE == 4 || SLICE == 8) {
    vec<T, SLICE> v;
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      v[i] = T(src[i] * inv_l);
    }
    *reinterpret_cast<device vec<T, SLICE> *>(row_base + lane * SLICE) = v;
  } else if constexpr (SLICE == 6) {
    device T *p = row_base + lane * 6;
    vec<T, 3> v0, v1;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      v0[i] = T(src[i] * inv_l);
      v1[i] = T(src[i + 3] * inv_l);
    }
    *reinterpret_cast<device vec<T, 3> *>(p) = v0;
    *reinterpret_cast<device vec<T, 3> *>(p + 3) = v1;
  } else if constexpr (SLICE == 16) {
    device T *p = row_base + lane * 16;
    vec<T, 8> v0, v1;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      v0[i] = T(src[i] * inv_l);
      v1[i] = T(src[i + 8] * inv_l);
    }
    *reinterpret_cast<device vec<T, 8> *>(p) = v0;
    *reinterpret_cast<device vec<T, 8> *>(p + 8) = v1;
  }
}

template <typename T, int HEAD_SIZE>
inline void gqa_zero_slice(device T *row_base, uint lane) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  float zeros[SLICE] = {0.f};
  gqa_store_slice<T, HEAD_SIZE>(row_base, lane, zeros, 0.f);
}

template <typename T, int HEAD_SIZE>
inline void gqa_dot4_single(
    device const T *k_cache, int64_t r0, int64_t r1, int64_t r2, int64_t r3,
    uint lane, thread const float (&qv)[(HEAD_SIZE + 31) / 32],
    thread float &d0, thread float &d1, thread float &d2, thread float &d3) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device const T *k0 = k_cache + r0 + lane;
    device const T *k1 = k_cache + r1 + lane;
    device const T *k2 = k_cache + r2 + lane;
    device const T *k3 = k_cache + r3 + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      d0 += qv[i] * float(k0[i * 32]);
      d1 += qv[i] * float(k1[i * 32]);
      d2 += qv[i] * float(k2[i * 32]);
      d3 += qv[i] * float(k3[i * 32]);
    }
    if (static_cast<int>(lane) < TAIL) {
      d0 += qv[FULL] * float(k0[FULL * 32]);
      d1 += qv[FULL] * float(k1[FULL * 32]);
      d2 += qv[FULL] * float(k2[FULL * 32]);
      d3 += qv[FULL] * float(k3[FULL * 32]);
    }
  } else {
    // Load all four rows before using any. With bf16 on an M1 Pro, loading and
    // using one row at a time made decode 2x slower.
    float k0[SLICE], k1[SLICE], k2[SLICE], k3[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r0, lane, k0);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r1, lane, k1);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r2, lane, k2);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r3, lane, k3);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      d0 += qv[i] * k0[i];
      d1 += qv[i] * k1[i];
      d2 += qv[i] * k2[i];
      d3 += qv[i] * k3[i];
    }
  }
}

template <typename T, int HEAD_SIZE>
inline void gqa_acc4_single(
    device const T *v_cache, int64_t r0, int64_t r1, int64_t r2, int64_t r3,
    uint lane, float alpha, float p0, float p1, float p2, float p3,
    thread float (&acc)[(HEAD_SIZE + 31) / 32]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device const T *v0 = v_cache + r0 + lane;
    device const T *v1 = v_cache + r1 + lane;
    device const T *v2 = v_cache + r2 + lane;
    device const T *v3 = v_cache + r3 + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      acc[i] = acc[i] * alpha + p0 * float(v0[i * 32]) +
               p1 * float(v1[i * 32]) + p2 * float(v2[i * 32]) +
               p3 * float(v3[i * 32]);
    }
    if (static_cast<int>(lane) < TAIL) {
      acc[FULL] = acc[FULL] * alpha + p0 * float(v0[FULL * 32]) +
                  p1 * float(v1[FULL * 32]) + p2 * float(v2[FULL * 32]) +
                  p3 * float(v3[FULL * 32]);
    }
  } else {
    // Load first, as in gqa_dot4_single.
    float v0[SLICE], v1[SLICE], v2[SLICE], v3[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r0, lane, v0);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r1, lane, v1);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r2, lane, v2);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r3, lane, v3);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      acc[i] = acc[i] * alpha + p0 * v0[i] + p1 * v1[i] + p2 * v2[i] +
               p3 * v3[i];
    }
  }
}

template <typename T, int HEAD_SIZE, int W_ROWS>
inline void gqa_dot4_window(
    device const T *k_cache, int64_t r0, int64_t r1, int64_t r2, int64_t r3,
    uint lane, thread const float (&qv)[W_ROWS][(HEAD_SIZE + 31) / 32],
    thread float (&d0)[W_ROWS], thread float (&d1)[W_ROWS],
    thread float (&d2)[W_ROWS], thread float (&d3)[W_ROWS]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device const T *k0 = k_cache + r0 + lane;
    device const T *k1 = k_cache + r1 + lane;
    device const T *k2 = k_cache + r2 + lane;
    device const T *k3 = k_cache + r3 + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      const float fk0 = float(k0[i * 32]);
      const float fk1 = float(k1[i * 32]);
      const float fk2 = float(k2[i * 32]);
      const float fk3 = float(k3[i * 32]);
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        d0[r] += qv[r][i] * fk0;
        d1[r] += qv[r][i] * fk1;
        d2[r] += qv[r][i] * fk2;
        d3[r] += qv[r][i] * fk3;
      }
    }
    if (static_cast<int>(lane) < TAIL) {
      const float fk0 = float(k0[FULL * 32]);
      const float fk1 = float(k1[FULL * 32]);
      const float fk2 = float(k2[FULL * 32]);
      const float fk3 = float(k3[FULL * 32]);
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        d0[r] += qv[r][FULL] * fk0;
        d1[r] += qv[r][FULL] * fk1;
        d2[r] += qv[r][FULL] * fk2;
        d3[r] += qv[r][FULL] * fk3;
      }
    }
  } else if constexpr (SLICE <= 6) {
    // Load first, as in gqa_dot4_single.
    float k0[SLICE], k1[SLICE], k2[SLICE], k3[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r0, lane, k0);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r1, lane, k1);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r2, lane, k2);
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r3, lane, k3);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        d0[r] += qv[r][i] * k0[i];
        d1[r] += qv[r][i] * k1[i];
        d2[r] += qv[r][i] * k2[i];
        d3[r] += qv[r][i] * k3[i];
      }
    }
  } else {
    // Head size 256 keeps loading one row at a time. Holding four made windows
    // 2x slower on an M1 Pro.
    float fk[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r0, lane, fk);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) d0[r] += qv[r][i] * fk[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r1, lane, fk);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) d1[r] += qv[r][i] * fk[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r2, lane, fk);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) d2[r] += qv[r][i] * fk[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(k_cache + r3, lane, fk);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) d3[r] += qv[r][i] * fk[i];
    }
  }
}

template <typename T, int HEAD_SIZE, int W_ROWS>
inline void gqa_acc4_window(
    device const T *v_cache, int64_t r0, int64_t r1, int64_t r2, int64_t r3,
    uint lane, thread const float (&alpha_r)[W_ROWS],
    thread const float (&p0_r)[W_ROWS], thread const float (&p1_r)[W_ROWS],
    thread const float (&p2_r)[W_ROWS], thread const float (&p3_r)[W_ROWS],
    thread float (&acc)[W_ROWS][(HEAD_SIZE + 31) / 32]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  if constexpr (HEAD_SIZE % 32 != 0) {
    constexpr int FULL = HEAD_SIZE / 32;
    constexpr int TAIL = HEAD_SIZE % 32;
    device const T *v0 = v_cache + r0 + lane;
    device const T *v1 = v_cache + r1 + lane;
    device const T *v2 = v_cache + r2 + lane;
    device const T *v3 = v_cache + r3 + lane;
#pragma unroll
    for (int i = 0; i < FULL; i++) {
      const float fv0 = float(v0[i * 32]);
      const float fv1 = float(v1[i * 32]);
      const float fv2 = float(v2[i * 32]);
      const float fv3 = float(v3[i * 32]);
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        acc[r][i] = acc[r][i] * alpha_r[r] + p0_r[r] * fv0 +
                    p1_r[r] * fv1 + p2_r[r] * fv2 + p3_r[r] * fv3;
      }
    }
    if (static_cast<int>(lane) < TAIL) {
      const float fv0 = float(v0[FULL * 32]);
      const float fv1 = float(v1[FULL * 32]);
      const float fv2 = float(v2[FULL * 32]);
      const float fv3 = float(v3[FULL * 32]);
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        acc[r][FULL] = acc[r][FULL] * alpha_r[r] + p0_r[r] * fv0 +
                       p1_r[r] * fv1 + p2_r[r] * fv2 + p3_r[r] * fv3;
      }
    }
  } else if constexpr (SLICE <= 6) {
    // Load first, as in gqa_dot4_single.
    float v0[SLICE], v1[SLICE], v2[SLICE], v3[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r0, lane, v0);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r1, lane, v1);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r2, lane, v2);
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r3, lane, v3);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        acc[r][i] = acc[r][i] * alpha_r[r] + p0_r[r] * v0[i] +
                    p1_r[r] * v1[i] + p2_r[r] * v2[i] + p3_r[r] * v3[i];
      }
    }
  } else {
    // One row at a time, as in gqa_dot4_window.
    float fv[SLICE];
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r0, lane, fv);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++)
        acc[r][i] = acc[r][i] * alpha_r[r] + p0_r[r] * fv[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r1, lane, fv);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) acc[r][i] += p1_r[r] * fv[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r2, lane, fv);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) acc[r][i] += p2_r[r] * fv[i];
    }
    gqa_load_slice<T, HEAD_SIZE>(v_cache + r3, lane, fv);
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) acc[r][i] += p3_r[r] * fv[i];
    }
  }
}

#ifndef VLLM_METAL_GQA_MAX_SIMDGROUPS
#define VLLM_METAL_GQA_MAX_SIMDGROUPS 8
#endif

// ---------------------------------------------------------------------------
// Universal GQA-shared decode pass.
// ---------------------------------------------------------------------------
template <typename T, int HEAD_SIZE, int BLOCK_SIZE>
[[kernel, max_total_threads_per_threadgroup(32 * VLLM_METAL_GQA_MAX_SIMDGROUPS)]]
void paged_attention_gqa_decode(
    device float *exp_sums [[buffer(0), function_constant(use_partitioning)]],
    device float *max_logits [[buffer(1), function_constant(use_partitioning)]],
    device T *out [[buffer(2)]], device const T *q [[buffer(3)]],
    device const T *k_cache [[buffer(4)]], device const T *v_cache [[buffer(5)]],
    const constant int &num_heads [[buffer(6)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcap [[buffer(10), function_constant(use_softcap)]],
    device const uint32_t *block_tables [[buffer(11)]],
    device const uint32_t *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const constant int &kv_block_stride [[buffer(16)]],
    const constant int &kv_head_stride [[buffer(17)]],
    const device int64_t *partition_offsets
    [[buffer(18), function_constant(use_compact_scratch)]],
    const constant int &sliding_window [[buffer(19)]],
    const constant int &partition_size
    [[buffer(20), function_constant(use_partitioning)]],
    const device float *sinks
    [[buffer(21), function_constant(use_sinks)]],
    device const int32_t *cu_seqlens_q
    [[buffer(22), function_constant(use_varlen_q)]],
    const constant int &num_seqs
    [[buffer(23), function_constant(use_varlen_q)]],
    device const T *relative_bias
    [[buffer(30), function_constant(use_relative_bias)]],
    threadgroup char *shared_mem
    [[threadgroup(0), function_constant(use_kv_splits)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  constexpr int FULL_SLICE = HEAD_SIZE / 32;
  constexpr int TAIL_LANES = HEAD_SIZE % 32;
  const int partition_idx = static_cast<int>(tg_pos.x);
  const int q_token_idx = static_cast<int>(tg_pos.z);

  const int full_group = num_heads / num_kv_heads;
  const int total_sgs = static_cast<int>(tptg.x) / 32;
  const int sub_group = use_kv_splits ? (total_sgs / gqa_kv_splits) : total_sgs;
  const int split_idx = use_kv_splits ? (static_cast<int>(sg) / sub_group) : 0;
  const int head_in_sub = use_kv_splits
      ? (static_cast<int>(sg) % sub_group)
      : static_cast<int>(sg);
  const int head_idx = static_cast<int>(tg_pos.y) * sub_group + head_in_sub;
  if (!use_kv_splits && head_idx >= num_heads) {
    return;
  }
  const int kv_head_idx = (sub_group == full_group)
      ? static_cast<int>(tg_pos.y)
      : (head_idx / full_group);
  const int max_num_partitions = static_cast<int>(tg_per_grid.x);

  int seq_idx = q_token_idx;
  int context_len = 0;
  if (use_varlen_q) {
    seq_idx = find_seq_idx(cu_seqlens_q, q_token_idx, num_seqs);
    const int q_seq_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
    context_len = static_cast<int>(context_lens[seq_idx]) - q_len +
                  (q_token_idx - q_seq_start) + 1;
  } else {
    context_len = static_cast<int>(context_lens[seq_idx]);
  }
  const int window_start =
      sliding_window >= 0 ? max(context_len - sliding_window, 0) : 0;

  int t0 = 0;
  int t_end = 0;
  if (use_partitioning) {
    t0 = window_start + partition_idx * partition_size;
    if (t0 >= context_len) {
      return;
    }
    t_end = min(t0 + partition_size, context_len);
  } else if (use_kv_splits) {
    const int first_page = window_start / BLOCK_SIZE;
    const int end_page = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int num_pages = max(end_page - first_page, 0);
    const int pages_per_split = (num_pages + gqa_kv_splits - 1) / gqa_kv_splits;
    const int p_start = first_page + split_idx * pages_per_split;
    const int p_stop = min(p_start + pages_per_split, end_page);
    if (p_start < p_stop && window_start < context_len) {
      t0 = max(window_start, p_start * BLOCK_SIZE);
      t_end = min(context_len, p_stop * BLOCK_SIZE);
    }
  } else {
    t0 = window_start;
    if (t0 >= context_len) {
      device T *out_row =
          out + (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                    HEAD_SIZE;
      gqa_zero_slice<T, HEAD_SIZE>(out_row, lane);
      return;
    }
    t_end = context_len;
  }

  const int64_t kv_token_stride =
      static_cast<int64_t>(num_kv_heads) * kv_head_stride;

  float qv[SLICE];
  gqa_load_slice<T, HEAD_SIZE>(
      q + static_cast<int64_t>(q_token_idx) * q_stride + head_idx * HEAD_SIZE,
      lane, qv);

  device const uint32_t *bt =
      block_tables + static_cast<int64_t>(seq_idx) * max_num_blocks_per_seq;
  device const T *rb_head = use_relative_bias
      ? relative_bias +
            (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                relative_bias_extent
      : nullptr;

  float m = -FLT_MAX;
  float l = 0.f;
  float acc[SLICE] = {0.f};
  const float log2e_scale = scale * M_LOG2E_F;
  if (t0 < t_end) {
    const int page0 = t0 / BLOCK_SIZE;
    const int page_end = (t_end + BLOCK_SIZE - 1) / BLOCK_SIZE;
    uint32_t page_id = gqa_broadcast_page_id(bt, page0, lane);
    uint32_t next_page_id = page_id;
    if (page0 + 1 < page_end) {
      next_page_id = gqa_broadcast_page_id(bt, page0 + 1, lane);
    }
    for (int page = page0; page < page_end; page++) {
      const uint32_t cur_page = page_id;
      page_id = next_page_id;
      if (page + 2 < page_end) {
        next_page_id = gqa_broadcast_page_id(bt, page + 2, lane);
      }
      const int tok0 = page * BLOCK_SIZE;
      const int tok1 = min(tok0 + BLOCK_SIZE, t_end);
      const int64_t page_base =
          static_cast<int64_t>(cur_page) * kv_block_stride +
          kv_head_idx * kv_head_stride;
      int t = max(tok0, t0);
      for (; t + 4 <= tok1; t += 4) {
        const int64_t r0 = page_base + (t - tok0) * kv_token_stride;
        const int64_t r1 = r0 + kv_token_stride;
        const int64_t r2 = r1 + kv_token_stride;
        const int64_t r3 = r2 + kv_token_stride;
        float d0 = 0.f;
        float d1 = 0.f;
        float d2 = 0.f;
        float d3 = 0.f;
        gqa_dot4_single<T, HEAD_SIZE>(
            k_cache, r0, r1, r2, r3, lane, qv, d0, d1, d2, d3);
        float s0 = gqa_finalize_score(simd_sum(d0), scale, log2e_scale, softcap);
        float s1 = gqa_finalize_score(simd_sum(d1), scale, log2e_scale, softcap);
        float s2 = gqa_finalize_score(simd_sum(d2), scale, log2e_scale, softcap);
        float s3 = gqa_finalize_score(simd_sum(d3), scale, log2e_scale, softcap);
        if (use_relative_bias) {
          const int dist0 = context_len - 1 - t;
          if (dist0 < relative_bias_extent)
            s0 += float(rb_head[dist0]) * M_LOG2E_F;
          if (dist0 - 1 < relative_bias_extent)
            s1 += float(rb_head[dist0 - 1]) * M_LOG2E_F;
          if (dist0 - 2 < relative_bias_extent)
            s2 += float(rb_head[dist0 - 2]) * M_LOG2E_F;
          if (dist0 - 3 < relative_bias_extent)
            s3 += float(rb_head[dist0 - 3]) * M_LOG2E_F;
        }
        const float m_new = max(m, max(max(s0, s1), max(s2, s3)));
        const float alpha = exp2(m - m_new);
        const float p0 = exp2(s0 - m_new);
        const float p1 = exp2(s1 - m_new);
        const float p2 = exp2(s2 - m_new);
        const float p3 = exp2(s3 - m_new);
        l = l * alpha + p0 + p1 + p2 + p3;
        gqa_acc4_single<T, HEAD_SIZE>(
            v_cache, r0, r1, r2, r3, lane, alpha, p0, p1, p2, p3, acc);
        m = m_new;
      }
      for (; t < tok1; t++) {
        const int64_t row = page_base + (t - tok0) * kv_token_stride;
        float fk[SLICE];
        gqa_load_slice<T, HEAD_SIZE>(k_cache + row, lane, fk);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < SLICE; i++) {
          dot += qv[i] * fk[i];
        }
        float s = gqa_finalize_score(simd_sum(dot), scale, log2e_scale, softcap);
        if (use_relative_bias) {
          const int dist = context_len - 1 - t;
          if (dist < relative_bias_extent)
            s += float(rb_head[dist]) * M_LOG2E_F;
        }
        const float m_new = max(m, s);
        const float alpha = exp2(m - m_new);
        const float p = exp2(s - m_new);
        l = l * alpha + p;
        float fv[SLICE];
        gqa_load_slice<T, HEAD_SIZE>(v_cache + row, lane, fv);
#pragma unroll
        for (int i = 0; i < SLICE; i++) {
          acc[i] = acc[i] * alpha + p * fv[i];
        }
        m = m_new;
      }
    }
  }

  if (!use_partitioning) {
    if (use_kv_splits) {
      threadgroup float *sm_m = reinterpret_cast<threadgroup float *>(shared_mem);
      threadgroup float *sm_l = sm_m + sub_group * gqa_kv_splits;
      threadgroup float *sm_o = sm_l + sub_group * gqa_kv_splits;
      const int slot = head_in_sub * gqa_kv_splits + split_idx;
      if (lane == 0) {
        sm_m[slot] = m;
        sm_l[slot] = l;
      }
      threadgroup float *slot_o = sm_o + slot * HEAD_SIZE + lane;
#pragma unroll
      for (int i = 0; i < FULL_SLICE; i++) {
        slot_o[i * 32] = acc[i];
      }
      if constexpr (TAIL_LANES > 0) {
        if (static_cast<int>(lane) < TAIL_LANES) {
          slot_o[FULL_SLICE * 32] = acc[FULL_SLICE];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (split_idx > 0) {
        return;
      }
      const int base_slot = head_in_sub * gqa_kv_splits;
      float m_max = -FLT_MAX;
      for (int s = 0; s < gqa_kv_splits; s++) {
        m_max = max(m_max, sm_m[base_slot + s]);
      }
      float sink_val = -FLT_MAX;
      if (use_sinks) {
        const int64_t sink_idx =
            (use_query_sinks ? static_cast<int64_t>(q_token_idx) * num_heads : 0) +
            head_idx;
        sink_val = sinks[sink_idx] * M_LOG2E_F;
        m_max = max(m_max, sink_val);
      }
      device T *out_row =
          out + (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                    HEAD_SIZE;
      if (m_max == -FLT_MAX) {
        gqa_zero_slice<T, HEAD_SIZE>(out_row, lane);
        return;
      }
      float l_sum = 0.f;
      float merged[SLICE] = {0.f};
      for (int s = 0; s < gqa_kv_splits; s++) {
        const float ms = sm_m[base_slot + s];
        if (ms == -FLT_MAX) continue;
        const float w = exp2(ms - m_max);
        l_sum += sm_l[base_slot + s] * w;
        const threadgroup float *src_o =
            sm_o + (base_slot + s) * HEAD_SIZE + lane;
#pragma unroll
        for (int i = 0; i < FULL_SLICE; i++) {
          merged[i] += w * src_o[i * 32];
        }
        if constexpr (TAIL_LANES > 0) {
          if (static_cast<int>(lane) < TAIL_LANES) {
            merged[FULL_SLICE] += w * src_o[FULL_SLICE * 32];
          }
        }
      }
      if (use_sinks) {
        l_sum += exp2(sink_val - m_max);
      }
      const float inv_l = 1.f / (l_sum + kPagedAttentionSoftmaxEpsilon);
      gqa_store_slice<T, HEAD_SIZE>(out_row, lane, merged, inv_l);
      return;
    }

    if (use_sinks) {
      const int64_t sink_idx =
          (use_query_sinks ? static_cast<int64_t>(q_token_idx) * num_heads : 0) +
          head_idx;
      const float sink_val = sinks[sink_idx] * M_LOG2E_F;
      const float m_new = max(m, sink_val);
      const float alpha = (m == -FLT_MAX) ? 0.f : exp2(m - m_new);
#pragma unroll
      for (int i = 0; i < SLICE; i++) {
        acc[i] *= alpha;
      }
      l = l * alpha + exp2(sink_val - m_new);
      m = m_new;
    }
    const float inv_l = 1.f / (l + kPagedAttentionSoftmaxEpsilon);
    gqa_store_slice<T, HEAD_SIZE>(
        out + (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                  HEAD_SIZE,
        lane, acc, inv_l);
    return;
  }

  const float inv_l = 1.f / (l + kPagedAttentionSoftmaxEpsilon);
  const int64_t pidx = (use_compact_scratch
      ? paged_attention_compact_offset(q_token_idx, head_idx, num_heads, partition_offsets)
      : (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
          max_num_partitions) + partition_idx;
  if (lane == 0) {
    max_logits[pidx] = m;
    exp_sums[pidx] = l;
  }
  gqa_store_slice<T, HEAD_SIZE>(out + pidx * HEAD_SIZE, lane, acc, inv_l);
}

// ---------------------------------------------------------------------------
// GQA-shared multi-row window decode pass.
// ---------------------------------------------------------------------------
template <typename T, int HEAD_SIZE, int BLOCK_SIZE, int W_ROWS>
[[kernel, max_total_threads_per_threadgroup(32 * VLLM_METAL_GQA_MAX_SIMDGROUPS)]]
void paged_attention_gqa_window(
    device float *exp_sums [[buffer(0), function_constant(use_partitioning)]],
    device float *max_logits [[buffer(1), function_constant(use_partitioning)]],
    device T *out [[buffer(2)]], device const T *q [[buffer(3)]],
    device const T *k_cache [[buffer(4)]], device const T *v_cache [[buffer(5)]],
    const constant int &num_heads [[buffer(6)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcap [[buffer(10), function_constant(use_softcap)]],
    device const uint32_t *block_tables [[buffer(11)]],
    device const uint32_t *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const constant int &kv_block_stride [[buffer(16)]],
    const constant int &kv_head_stride [[buffer(17)]],
    const device int64_t *partition_offsets
    [[buffer(18), function_constant(use_compact_scratch)]],
    const constant int &sliding_window [[buffer(19)]],
    const constant int &partition_size
    [[buffer(20), function_constant(use_partitioning)]],
    const device float *sinks
    [[buffer(21), function_constant(use_sinks)]],
    device const int32_t *cu_seqlens_q [[buffer(22)]],
    const constant int &sub_windows [[buffer(23)]],
    device const T *relative_bias
    [[buffer(30), function_constant(use_relative_bias)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int SLICE = (HEAD_SIZE + 31) / 32;
  const int partition_idx = static_cast<int>(tg_pos.x);
  const int max_num_partitions = static_cast<int>(tg_per_grid.x);
  const int seq_idx = static_cast<int>(tg_pos.z) / sub_windows;
  const int row_start = (static_cast<int>(tg_pos.z) % sub_windows) * W_ROWS;

  const int q_seq_start = cu_seqlens_q[seq_idx];
  const int q_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
  const int valid_w = min(q_len - row_start, W_ROWS);
  if (valid_w <= 0) {
    return;
  }

  const int full_group = num_heads / num_kv_heads;
  const int sub_group = static_cast<int>(tptg.x) / 32;
  const int head_idx = static_cast<int>(tg_pos.y) * sub_group + static_cast<int>(sg);
  if (head_idx >= num_heads) {
    return;
  }
  const int kv_head_idx = (sub_group == full_group)
      ? static_cast<int>(tg_pos.y)
      : (head_idx / full_group);

  const int seq_ctx = static_cast<int>(context_lens[seq_idx]);
  int row_ctx[W_ROWS];
  int row_t0[W_ROWS];
  int row_tend[W_ROWS];
  bool any_active = false;
  bool all_active = (valid_w == W_ROWS);
  int min_t0 = INT_MAX;
  int max_tend = 0;

#pragma unroll
  for (int r = 0; r < W_ROWS; r++) {
    if (r < valid_w) {
      const int c = seq_ctx - q_len + row_start + r + 1;
      const int ws = sliding_window >= 0 ? max(c - sliding_window, 0) : 0;
      const int t0 = use_partitioning ? ws + partition_idx * partition_size : ws;
      const int tend = use_partitioning ? min(t0 + partition_size, c) : c;
      row_ctx[r] = c;
      row_t0[r] = t0;
      row_tend[r] = tend;
      if (t0 < tend) {
        any_active = true;
        min_t0 = min(min_t0, t0);
        max_tend = max(max_tend, tend);
      } else {
        all_active = false;
      }
    } else {
      row_ctx[r] = 0;
      row_t0[r] = 0;
      row_tend[r] = 0;
      all_active = false;
    }
  }

  if (!any_active) {
    if (!use_partitioning) {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        if (r < valid_w) {
          const int q_row = q_seq_start + row_start + r;
          gqa_zero_slice<T, HEAD_SIZE>(
              out + (static_cast<int64_t>(q_row) * num_heads + head_idx) *
                        HEAD_SIZE,
              lane);
        }
      }
    }
    return;
  }

  float qv[W_ROWS][SLICE];
  float m[W_ROWS];
  float l[W_ROWS];
  float acc[W_ROWS][SLICE];
#pragma unroll
  for (int r = 0; r < W_ROWS; r++) {
    m[r] = -FLT_MAX;
    l[r] = 0.f;
#pragma unroll
    for (int i = 0; i < SLICE; i++) {
      acc[r][i] = 0.f;
      qv[r][i] = 0.f;
    }
    if (r < valid_w) {
      const int q_row = q_seq_start + row_start + r;
      gqa_load_slice<T, HEAD_SIZE>(
          q + static_cast<int64_t>(q_row) * q_stride + head_idx * HEAD_SIZE,
          lane, qv[r]);
    }
  }

  const int64_t kv_token_stride =
      static_cast<int64_t>(num_kv_heads) * kv_head_stride;
  device const uint32_t *bt =
      block_tables + static_cast<int64_t>(seq_idx) * max_num_blocks_per_seq;
  const float log2e_scale = scale * M_LOG2E_F;

  const int page0 = min_t0 / BLOCK_SIZE;
  const int page_end = (max_tend + BLOCK_SIZE - 1) / BLOCK_SIZE;
  uint32_t page_id = gqa_broadcast_page_id(bt, page0, lane);
  uint32_t next_page_id = page_id;
  if (page0 + 1 < page_end) {
    next_page_id = gqa_broadcast_page_id(bt, page0 + 1, lane);
  }

  for (int page = page0; page < page_end; page++) {
    const uint32_t cur_page = page_id;
    page_id = next_page_id;
    if (page + 2 < page_end) {
      next_page_id = gqa_broadcast_page_id(bt, page + 2, lane);
    }
    const int tok0 = page * BLOCK_SIZE;
    const int64_t page_base =
        static_cast<int64_t>(cur_page) * kv_block_stride +
        kv_head_idx * kv_head_stride;
    const bool interior_shared =
        all_active && tok0 >= row_t0[W_ROWS - 1] &&
        (tok0 + BLOCK_SIZE) <= row_tend[0];

    if (interior_shared) {
      for (int t = tok0; t < tok0 + BLOCK_SIZE; t += 4) {
        const int64_t r0 = page_base + (t - tok0) * kv_token_stride;
        const int64_t r1 = r0 + kv_token_stride;
        const int64_t r2 = r1 + kv_token_stride;
        const int64_t r3 = r2 + kv_token_stride;
        float d0[W_ROWS] = {0.f};
        float d1[W_ROWS] = {0.f};
        float d2[W_ROWS] = {0.f};
        float d3[W_ROWS] = {0.f};
        gqa_dot4_window<T, HEAD_SIZE, W_ROWS>(
            k_cache, r0, r1, r2, r3, lane, qv, d0, d1, d2, d3);
        float alpha_r[W_ROWS];
        float p0_r[W_ROWS];
        float p1_r[W_ROWS];
        float p2_r[W_ROWS];
        float p3_r[W_ROWS];
#pragma unroll
        for (int r = 0; r < W_ROWS; r++) {
          float s0 = gqa_finalize_score(simd_sum(d0[r]), scale, log2e_scale, softcap);
          float s1 = gqa_finalize_score(simd_sum(d1[r]), scale, log2e_scale, softcap);
          float s2 = gqa_finalize_score(simd_sum(d2[r]), scale, log2e_scale, softcap);
          float s3 = gqa_finalize_score(simd_sum(d3[r]), scale, log2e_scale, softcap);
          if (use_relative_bias) {
            const int q_row = q_seq_start + row_start + r;
            device const T *rb_head =
                relative_bias +
                (static_cast<int64_t>(q_row) * num_heads + head_idx) *
                    relative_bias_extent;
            const int dist0 = row_ctx[r] - 1 - t;
            if (dist0 < relative_bias_extent)
              s0 += float(rb_head[dist0]) * M_LOG2E_F;
            if (dist0 - 1 < relative_bias_extent)
              s1 += float(rb_head[dist0 - 1]) * M_LOG2E_F;
            if (dist0 - 2 < relative_bias_extent)
              s2 += float(rb_head[dist0 - 2]) * M_LOG2E_F;
            if (dist0 - 3 < relative_bias_extent)
              s3 += float(rb_head[dist0 - 3]) * M_LOG2E_F;
          }
          const float m_new = max(m[r], max(max(s0, s1), max(s2, s3)));
          alpha_r[r] = exp2(m[r] - m_new);
          p0_r[r] = exp2(s0 - m_new);
          p1_r[r] = exp2(s1 - m_new);
          p2_r[r] = exp2(s2 - m_new);
          p3_r[r] = exp2(s3 - m_new);
          l[r] = l[r] * alpha_r[r] + p0_r[r] + p1_r[r] + p2_r[r] + p3_r[r];
          m[r] = m_new;
        }
        gqa_acc4_window<T, HEAD_SIZE, W_ROWS>(
            v_cache, r0, r1, r2, r3, lane, alpha_r, p0_r, p1_r, p2_r, p3_r, acc);
      }
    } else {
#pragma unroll
      for (int r = 0; r < W_ROWS; r++) {
        if (r < valid_w) {
          int t = max(tok0, row_t0[r]);
          const int tok1 = min(tok0 + BLOCK_SIZE, row_tend[r]);
          device const T *rb_head = use_relative_bias
              ? relative_bias +
                    (static_cast<int64_t>(q_seq_start + row_start + r) *
                         num_heads +
                     head_idx) *
                        relative_bias_extent
              : nullptr;
          for (; t + 4 <= tok1; t += 4) {
            const int64_t r0 = page_base + (t - tok0) * kv_token_stride;
            const int64_t r1 = r0 + kv_token_stride;
            const int64_t r2 = r1 + kv_token_stride;
            const int64_t r3 = r2 + kv_token_stride;
            float d0 = 0.f;
            float d1 = 0.f;
            float d2 = 0.f;
            float d3 = 0.f;
            gqa_dot4_single<T, HEAD_SIZE>(
                k_cache, r0, r1, r2, r3, lane, qv[r], d0, d1, d2, d3);
            float s0 = gqa_finalize_score(simd_sum(d0), scale, log2e_scale, softcap);
            float s1 = gqa_finalize_score(simd_sum(d1), scale, log2e_scale, softcap);
            float s2 = gqa_finalize_score(simd_sum(d2), scale, log2e_scale, softcap);
            float s3 = gqa_finalize_score(simd_sum(d3), scale, log2e_scale, softcap);
            if (use_relative_bias) {
              const int dist0 = row_ctx[r] - 1 - t;
              if (dist0 < relative_bias_extent)
                s0 += float(rb_head[dist0]) * M_LOG2E_F;
              if (dist0 - 1 < relative_bias_extent)
                s1 += float(rb_head[dist0 - 1]) * M_LOG2E_F;
              if (dist0 - 2 < relative_bias_extent)
                s2 += float(rb_head[dist0 - 2]) * M_LOG2E_F;
              if (dist0 - 3 < relative_bias_extent)
                s3 += float(rb_head[dist0 - 3]) * M_LOG2E_F;
            }
            const float m_new = max(m[r], max(max(s0, s1), max(s2, s3)));
            const float alpha = exp2(m[r] - m_new);
            const float p0 = exp2(s0 - m_new);
            const float p1 = exp2(s1 - m_new);
            const float p2 = exp2(s2 - m_new);
            const float p3 = exp2(s3 - m_new);
            l[r] = l[r] * alpha + p0 + p1 + p2 + p3;
            gqa_acc4_single<T, HEAD_SIZE>(
                v_cache, r0, r1, r2, r3, lane, alpha, p0, p1, p2, p3, acc[r]);
            m[r] = m_new;
          }
          for (; t < tok1; t++) {
            const int64_t row = page_base + (t - tok0) * kv_token_stride;
            float fk[SLICE];
            gqa_load_slice<T, HEAD_SIZE>(k_cache + row, lane, fk);
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < SLICE; i++) {
              dot += qv[r][i] * fk[i];
            }
            float s = gqa_finalize_score(simd_sum(dot), scale, log2e_scale, softcap);
            if (use_relative_bias) {
              const int dist = row_ctx[r] - 1 - t;
              if (dist < relative_bias_extent)
                s += float(rb_head[dist]) * M_LOG2E_F;
            }
            const float m_new = max(m[r], s);
            const float alpha = exp2(m[r] - m_new);
            const float p = exp2(s - m_new);
            l[r] = l[r] * alpha + p;
            float fv[SLICE];
            gqa_load_slice<T, HEAD_SIZE>(v_cache + row, lane, fv);
#pragma unroll
            for (int i = 0; i < SLICE; i++) {
              acc[r][i] = acc[r][i] * alpha + p * fv[i];
            }
            m[r] = m_new;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < W_ROWS; r++) {
    if (r < valid_w) {
      const int q_row = q_seq_start + row_start + r;
      if (!use_partitioning) {
        device T *out_row =
            out + (static_cast<int64_t>(q_row) * num_heads + head_idx) *
                      HEAD_SIZE;
        if (row_t0[r] >= row_tend[r]) {
          gqa_zero_slice<T, HEAD_SIZE>(out_row, lane);
        } else {
          if (use_sinks) {
            const int64_t sink_idx =
                (use_query_sinks ? static_cast<int64_t>(q_row) * num_heads
                                 : 0) +
                head_idx;
            const float sink_val = sinks[sink_idx] * M_LOG2E_F;
            const float m_new = max(m[r], sink_val);
            const float alpha = (m[r] == -FLT_MAX) ? 0.f : exp2(m[r] - m_new);
#pragma unroll
            for (int i = 0; i < SLICE; i++) {
              acc[r][i] *= alpha;
            }
            l[r] = l[r] * alpha + exp2(sink_val - m_new);
            m[r] = m_new;
          }
          const float inv_l = 1.f / (l[r] + kPagedAttentionSoftmaxEpsilon);
          gqa_store_slice<T, HEAD_SIZE>(out_row, lane, acc[r], inv_l);
        }
      } else if (row_t0[r] < row_tend[r]) {
        const float inv_l = 1.f / (l[r] + kPagedAttentionSoftmaxEpsilon);
        const int64_t pidx =
            (use_compact_scratch
                 ? paged_attention_compact_offset(
                       q_row, head_idx, num_heads, partition_offsets)
                 : (static_cast<int64_t>(q_row) * num_heads + head_idx) *
                       max_num_partitions) +
            partition_idx;
        if (lane == 0) {
          max_logits[pidx] = m[r];
          exp_sums[pidx] = l[r];
        }
        gqa_store_slice<T, HEAD_SIZE>(
            out + pidx * HEAD_SIZE, lane, acc[r], inv_l);
      }
    }
  }
}

// Tiled paged attention kernel (paged_attention_tiled) is in
// pagedattention_tiled.metal.

#define instantiate_paged_attention_v2_reduce_inner(                           \
    type, head_size, num_threads, num_simd_lanes, partition_size)              \
  template [[host_name("paged_attention_v2_reduce_" #type "_hs" #head_size     \
                       "_nt" #num_threads "_nsl" #num_simd_lanes               \
                       "_ps" #partition_size)]] [[kernel]] void                \
  paged_attention_v2_reduce<type, head_size, num_threads, num_simd_lanes,      \
                            partition_size>(                                   \
      device type * out [[buffer(0)]],                                         \
      const device float *exp_sums [[buffer(1)]],                              \
      const device float *max_logits [[buffer(2)]],                            \
      const device type *tmp_out [[buffer(3)]],                                \
      device uint32_t *context_lens [[buffer(4)]],                             \
      const constant int &max_num_partitions [[buffer(5)]],                    \
      const device float *sinks [[buffer(6), function_constant(use_sinks)]],   \
      device const int32_t *cu_seqlens_q [[buffer(7)]],                        \
      const constant int &num_seqs [[buffer(8)]],                              \
      const device int64_t *partition_offsets                                 \
      [[buffer(9), function_constant(use_compact_scratch)]],                   \
      const constant int &visible_window                                       \
      [[buffer(10), function_constant(use_visible_window)]],                   \
      const constant int &runtime_partition_size                               \
      [[buffer(11), function_constant(use_runtime_partition)]],                \
      threadgroup char *shared_mem [[threadgroup(0)]],                         \
      uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],     \
      uint3 threadgroups_per_grid [[threadgroups_per_grid]],                   \
      uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], \
      uint3 threads_per_threadgroup [[threads_per_threadgroup]],               \
      uint simd_tid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define instantiate_paged_attention_v2_reduce_head(                            \
    head_size, type, num_threads, num_simd_lanes, partition_size)              \
  instantiate_paged_attention_v2_reduce_inner(type, head_size, num_threads,    \
                                              num_simd_lanes, partition_size);

#define instantiate_paged_attention_v2_reduce_heads(                           \
    type, num_threads, num_simd_lanes, partition_size)                         \
  VLLM_METAL_KERNEL_HEAD_SIZES(instantiate_paged_attention_v2_reduce_head,     \
                               type, num_threads, num_simd_lanes,              \
                               partition_size)

#define instantiate_paged_attention_v2_reduce(type, num_simd_lanes)            \
  instantiate_paged_attention_v2_reduce_heads(                                 \
      type, 256, num_simd_lanes, VLLM_METAL_PARTITION_SIZE);

instantiate_paged_attention_v2_reduce(float, 32);
instantiate_paged_attention_v2_reduce(bfloat16_t, 32);
instantiate_paged_attention_v2_reduce(half, 32);

#define instantiate_gqa_decode_inner(type, head_size, block_size)            \
  template [[host_name("paged_attention_gqa_decode_" #type "_hs" #head_size  \
                       "_bs" #block_size)]]                                  \
  [[kernel]] void paged_attention_gqa_decode<type, head_size, block_size>(   \
      device float *exp_sums                                                 \
      [[buffer(0), function_constant(use_partitioning)]],                    \
      device float *max_logits                                               \
      [[buffer(1), function_constant(use_partitioning)]],                    \
      device type *out [[buffer(2)]],                                        \
      device const type *q [[buffer(3)]],                                    \
      device const type *k_cache [[buffer(4)]],                              \
      device const type *v_cache [[buffer(5)]],                              \
      const constant int &num_heads [[buffer(6)]],                           \
      const constant int &num_kv_heads [[buffer(8)]],                        \
      const constant float &scale [[buffer(9)]],                             \
      const constant float &softcap                                          \
      [[buffer(10), function_constant(use_softcap)]],                        \
      device const uint32_t *block_tables [[buffer(11)]],                    \
      device const uint32_t *context_lens [[buffer(12)]],                    \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],             \
      const constant int &q_stride [[buffer(15)]],                           \
      const constant int &kv_block_stride [[buffer(16)]],                    \
      const constant int &kv_head_stride [[buffer(17)]],                     \
      const device int64_t *partition_offsets                                \
      [[buffer(18), function_constant(use_compact_scratch)]],                \
      const constant int &sliding_window [[buffer(19)]],                     \
      const constant int &partition_size                                     \
      [[buffer(20), function_constant(use_partitioning)]],                   \
      const device float *sinks                                              \
      [[buffer(21), function_constant(use_sinks)]],                          \
      device const int32_t *cu_seqlens_q                                     \
      [[buffer(22), function_constant(use_varlen_q)]],                       \
      const constant int &num_seqs                                           \
      [[buffer(23), function_constant(use_varlen_q)]],                       \
      device const type *relative_bias                                       \
      [[buffer(30), function_constant(use_relative_bias)]],                  \
      threadgroup char *shared_mem                                           \
      [[threadgroup(0), function_constant(use_kv_splits)]],                  \
      uint3 tg_pos [[threadgroup_position_in_grid]],                         \
      uint3 tg_per_grid [[threadgroups_per_grid]],                           \
      uint3 tptg [[threads_per_threadgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define instantiate_gqa_decode_head(head_size, type, block_size)             \
  instantiate_gqa_decode_inner(type, head_size, block_size);

#define instantiate_gqa_decode(type)                                         \
  VLLM_METAL_KERNEL_HEAD_SIZES(instantiate_gqa_decode_head, type, 8)         \
  VLLM_METAL_KERNEL_HEAD_SIZES(instantiate_gqa_decode_head, type, 16)        \
  VLLM_METAL_KERNEL_HEAD_SIZES(instantiate_gqa_decode_head, type, 32)

instantiate_gqa_decode(float);
instantiate_gqa_decode(bfloat16_t);
instantiate_gqa_decode(half);

#define instantiate_gqa_window_inner(type, head_size, block_size, w_rows)     \
  template [[host_name("paged_attention_gqa_window_" #type "_hs" #head_size   \
                       "_bs" #block_size)]]                                   \
  [[kernel]] void                                                             \
  paged_attention_gqa_window<type, head_size, block_size, w_rows>(            \
      device float *exp_sums                                                  \
      [[buffer(0), function_constant(use_partitioning)]],                     \
      device float *max_logits                                                \
      [[buffer(1), function_constant(use_partitioning)]],                     \
      device type *out [[buffer(2)]],                                         \
      device const type *q [[buffer(3)]],                                     \
      device const type *k_cache [[buffer(4)]],                               \
      device const type *v_cache [[buffer(5)]],                               \
      const constant int &num_heads [[buffer(6)]],                            \
      const constant int &num_kv_heads [[buffer(8)]],                         \
      const constant float &scale [[buffer(9)]],                              \
      const constant float &softcap                                           \
      [[buffer(10), function_constant(use_softcap)]],                         \
      device const uint32_t *block_tables [[buffer(11)]],                     \
      device const uint32_t *context_lens [[buffer(12)]],                     \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],              \
      const constant int &q_stride [[buffer(15)]],                            \
      const constant int &kv_block_stride [[buffer(16)]],                     \
      const constant int &kv_head_stride [[buffer(17)]],                      \
      const device int64_t *partition_offsets                                 \
      [[buffer(18), function_constant(use_compact_scratch)]],                 \
      const constant int &sliding_window [[buffer(19)]],                      \
      const constant int &partition_size                                      \
      [[buffer(20), function_constant(use_partitioning)]],                    \
      const device float *sinks                                               \
      [[buffer(21), function_constant(use_sinks)]],                           \
      device const int32_t *cu_seqlens_q [[buffer(22)]],                      \
      const constant int &sub_windows [[buffer(23)]],                         \
      device const type *relative_bias                                        \
      [[buffer(30), function_constant(use_relative_bias)]],                   \
      uint3 tg_pos [[threadgroup_position_in_grid]],                          \
      uint3 tg_per_grid [[threadgroups_per_grid]],                            \
      uint3 tptg [[threads_per_threadgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                             \
      uint lane [[thread_index_in_simdgroup]]);

#ifndef VLLM_METAL_GQA_WINDOW_ROWS
#define VLLM_METAL_GQA_WINDOW_ROWS 2
#endif

#define instantiate_gqa_window_block(type, block_size)                         \
  instantiate_gqa_window_inner(type, 64, block_size,                           \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 80, block_size,                           \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 96, block_size,                           \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 112, block_size,                          \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 128, block_size,                          \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 192, block_size,                          \
                               VLLM_METAL_GQA_WINDOW_ROWS);                    \
  instantiate_gqa_window_inner(type, 256, block_size,                          \
                               VLLM_METAL_GQA_WINDOW_ROWS);

#define instantiate_gqa_window(type)                                          \
  instantiate_gqa_window_block(type, 8)                                       \
  instantiate_gqa_window_block(type, 16)                                      \
  instantiate_gqa_window_block(type, 32)

instantiate_gqa_window(float);
instantiate_gqa_window(bfloat16_t);
instantiate_gqa_window(half);
