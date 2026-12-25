// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from mlx-vlm 0.8.3 mlx_vlm/models/qwen4_exp/qsa_kernel.py.
// Copyright © 2025 Prince Canuma
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Sparse attention over the key groups a QSA indexer selected, on paged K/V.
// The 32-stripe reduction order matches mlx-vlm bit for bit; single-pass
// reduces all 32 stripes in one threadgroup, while split-KV distributes the
// same 32 stripes across NUM_SPLITS threadgroups and reduces them in pass 2.

#include <metal_simdgroup>

using namespace metal;

template <int HEADS_PER_TG>
using qsa_vec_t = metal::conditional_t<
    HEADS_PER_TG == 4,
    float4,
    metal::conditional_t<HEADS_PER_TG == 2, float2, float>>;

template <int D_SIZE, int HEADS_PER_TG, int BD, typename QPtr>
__attribute__((always_inline)) inline void qsa_load_q(
    QPtr qptr,
    float scale_val,
    thread qsa_vec_t<HEADS_PER_TG>* q) {
  using U = qsa_vec_t<HEADS_PER_TG>;
  constexpr int qk_per_thread = D_SIZE / BD;
  U s = U(scale_val);
  for (int i = 0; i < qk_per_thread; ++i) {
    if constexpr (HEADS_PER_TG == 4) {
      q[i] = s * U(qptr[i], qptr[D_SIZE + i], qptr[2 * D_SIZE + i],
                   qptr[3 * D_SIZE + i]);
    } else if constexpr (HEADS_PER_TG == 2) {
      q[i] = s * U(qptr[i], qptr[D_SIZE + i]);
    } else {
      q[i] = s * static_cast<U>(qptr[i]);
    }
  }
}

template <int D_SIZE, int HEADS_PER_TG, int GROUP, int BLOCK_SIZE,
          int TOPK_GROUPS, int BN, int BD, typename SelPtr, typename TablePtr,
          typename KPtr, typename VPtr>
__attribute__((always_inline)) inline void qsa_attend_stripe(
    int stripe,
    int first,
    int tail,
    int query_end,
    int groups_offset,
    SelPtr selected_groups,
    TablePtr table,
    KPtr k_cache,
    VPtr v_cache,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_head,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_head,
    const thread qsa_vec_t<HEADS_PER_TG>* q,
    uint simd_lid,
    thread qsa_vec_t<HEADS_PER_TG>* o,
    thread qsa_vec_t<HEADS_PER_TG>& max_score,
    thread qsa_vec_t<HEADS_PER_TG>& sum_exp_score) {
  using U = qsa_vec_t<HEADS_PER_TG>;
  constexpr int qk_per_thread = D_SIZE / BD;
  constexpr int v_per_thread = D_SIZE / BD;
  constexpr int selected_length = TOPK_GROUPS * GROUP;
  constexpr int tail_base = (selected_length + BN - 1) / BN * BN;

  max_score = -3.4028234663852886e38f;
  sum_exp_score = 0;
  for (int slot = first / BN * BN + stripe; slot < tail_base + tail;
       slot += BN) {
    int pos;
    if (slot < selected_length) {
      int group = int(selected_groups[groups_offset + slot / GROUP]);
      if (group < 0) continue;
      pos = group * GROUP + slot % GROUP;
      if (pos >= query_end) continue;
    } else {
      if (slot < tail_base) continue;
      pos = query_end - tail + (slot - tail_base);
    }

    int64_t page = int64_t(table[pos / BLOCK_SIZE]);
    int64_t token = int64_t(pos % BLOCK_SIZE);
    auto kptr = k_cache + page * k_stride0 + token * k_stride1 + k_head +
        int(simd_lid) * qk_per_thread;
    U score = 0;
    for (int j = 0; j < qk_per_thread; ++j) {
      score += q[j] * static_cast<U>(kptr[j]);
    }
    score = simd_sum(score);

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    auto vptr = v_cache + page * v_stride0 + token * v_stride1 + v_head +
        int(simd_lid) * v_per_thread;
    for (int j = 0; j < v_per_thread; ++j) {
      o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
    }
  }
}

template <typename T, int D_SIZE, int NUM_Q_HEADS, int GQA_FACTOR,
          int HEADS_PER_TG, int GROUP, int BLOCK_SIZE, int TOPK_GROUPS,
          int SIMD_SIZE, int NUM_SIMDGROUPS, typename QPtr, typename KPtr,
          typename VPtr, typename BTPtr, typename ReqPtr, typename SelPtr,
          typename EndPtr>
inline void qsa_single_pass(
    QPtr queries,
    KPtr k_cache,
    VPtr v_cache,
    BTPtr block_tables,
    ReqPtr row_requests,
    SelPtr selected_groups,
    EndPtr query_ends,
    float scale_val,
    device T* out,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2,
    int64_t bt_stride0,
    uint tg_row,
    uint simd_gid,
    uint simd_lid,
    threadgroup qsa_vec_t<HEADS_PER_TG>* outputs,
    threadgroup qsa_vec_t<HEADS_PER_TG>* max_scores,
    threadgroup qsa_vec_t<HEADS_PER_TG>* sum_exp_scores) {
  using U = qsa_vec_t<HEADS_PER_TG>;
  constexpr int BN = SIMD_SIZE;
  constexpr int BD = SIMD_SIZE;
  constexpr int stripes_per_simd = BN / NUM_SIMDGROUPS;
  constexpr int qk_per_thread = D_SIZE / BD;
  constexpr int v_per_thread = D_SIZE / BD;

  thread U q[qk_per_thread];
  thread U partial[stripes_per_simd][v_per_thread] = {};

  constexpr int tiles_per_row = NUM_Q_HEADS / HEADS_PER_TG;
  int row = int(tg_row) / tiles_per_row;
  int q_head_idx = (int(tg_row) % tiles_per_row) * HEADS_PER_TG;
  int kv_head_idx = q_head_idx / GQA_FACTOR;
  int query_end = int(query_ends[row]);
  auto table = block_tables + int64_t(row_requests[row]) * bt_stride0;
  int64_t k_head = int64_t(kv_head_idx) * k_stride2;
  int64_t v_head = int64_t(kv_head_idx) * v_stride2;
  int64_t head_base = int64_t(row) * NUM_Q_HEADS + q_head_idx;

  qsa_load_q<D_SIZE, HEADS_PER_TG, BD>(
      queries + head_base * D_SIZE + int(simd_lid) * qk_per_thread, scale_val,
      q);

  const int groups_offset = row * TOPK_GROUPS;
  const int tail = query_end % GROUP;
  const int first = max(TOPK_GROUPS - query_end / GROUP, 0) * GROUP;

  #pragma clang loop unroll(full)
  for (int part = 0; part < stripes_per_simd; ++part) {
    const int stripe = int(simd_gid) + part * NUM_SIMDGROUPS;
    U max_score;
    U sum_exp_score;
    qsa_attend_stripe<D_SIZE, HEADS_PER_TG, GROUP, BLOCK_SIZE, TOPK_GROUPS, BN,
                      BD>(
        stripe, first, tail, query_end, groups_offset, selected_groups, table,
        k_cache, v_cache, k_stride0, k_stride1, k_head, v_stride0, v_stride1,
        v_head, q, simd_lid, partial[part], max_score, sum_exp_score);
    if (simd_lid == 0) {
      max_scores[stripe] = max_score;
      sum_exp_scores[stripe] = sum_exp_score;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  U max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);
  total_sum = select(total_sum, U(1), total_sum == U(0));

  auto optr = out + head_base * D_SIZE;
  for (int i = 0; i < v_per_thread; ++i) {
    for (int part = 0; part < stripes_per_simd; ++part) {
      int stripe = int(simd_gid) + part * NUM_SIMDGROUPS;
      outputs[simd_lid * BD + stripe] = partial[part][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int part = 0; part < stripes_per_simd; ++part) {
      int col = int(simd_gid) + part * NUM_SIMDGROUPS;
      U result = simd_sum(outputs[col * BD + simd_lid] * factor) / total_sum;
      if (simd_lid == 0) {
        int dst = col * v_per_thread + i;
        if constexpr (HEADS_PER_TG == 4) {
          optr[dst] = static_cast<T>(result.x);
          optr[dst + D_SIZE] = static_cast<T>(result.y);
          optr[dst + 2 * D_SIZE] = static_cast<T>(result.z);
          optr[dst + 3 * D_SIZE] = static_cast<T>(result.w);
        } else if constexpr (HEADS_PER_TG == 2) {
          optr[dst] = static_cast<T>(result.x);
          optr[dst + D_SIZE] = static_cast<T>(result.y);
        } else {
          optr[dst] = static_cast<T>(result);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int D_SIZE, int NUM_Q_HEADS, int GQA_FACTOR, int HEADS_PER_TG,
          int GROUP, int BLOCK_SIZE, int TOPK_GROUPS, int SIMD_SIZE,
          int NUM_SIMDGROUPS, typename QPtr, typename KPtr, typename VPtr,
          typename BTPtr, typename ReqPtr, typename SelPtr, typename EndPtr>
inline void qsa_split_pass1(
    QPtr queries,
    KPtr k_cache,
    VPtr v_cache,
    BTPtr block_tables,
    ReqPtr row_requests,
    SelPtr selected_groups,
    EndPtr query_ends,
    float scale_val,
    device float* partials,
    device float* max_scores,
    device float* sum_scores,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2,
    int64_t bt_stride0,
    uint tg_row,
    uint split_id,
    uint simd_gid,
    uint simd_lid) {
  using U = qsa_vec_t<HEADS_PER_TG>;
  constexpr int BN = SIMD_SIZE;
  constexpr int BD = SIMD_SIZE;
  constexpr int qk_per_thread = D_SIZE / BD;
  constexpr int v_per_thread = D_SIZE / BD;

  thread U q[qk_per_thread];
  thread U o[v_per_thread] = {};

  constexpr int tiles_per_row = NUM_Q_HEADS / HEADS_PER_TG;
  int row = int(tg_row) / tiles_per_row;
  int q_head_idx = (int(tg_row) % tiles_per_row) * HEADS_PER_TG;
  int kv_head_idx = q_head_idx / GQA_FACTOR;
  int query_end = int(query_ends[row]);
  auto table = block_tables + int64_t(row_requests[row]) * bt_stride0;
  int64_t k_head = int64_t(kv_head_idx) * k_stride2;
  int64_t v_head = int64_t(kv_head_idx) * v_stride2;
  int64_t head_base = int64_t(row) * NUM_Q_HEADS + q_head_idx;

  qsa_load_q<D_SIZE, HEADS_PER_TG, BD>(
      queries + head_base * D_SIZE + int(simd_lid) * qk_per_thread, scale_val,
      q);

  const int groups_offset = row * TOPK_GROUPS;
  const int tail = query_end % GROUP;
  const int first = max(TOPK_GROUPS - query_end / GROUP, 0) * GROUP;
  const int stripe = int(split_id) * NUM_SIMDGROUPS + int(simd_gid);

  U max_score;
  U sum_exp_score;
  qsa_attend_stripe<D_SIZE, HEADS_PER_TG, GROUP, BLOCK_SIZE, TOPK_GROUPS, BN,
                    BD>(
      stripe, first, tail, query_end, groups_offset, selected_groups, table,
      k_cache, v_cache, k_stride0, k_stride1, k_head, v_stride0, v_stride1,
      v_head, q, simd_lid, o, max_score, sum_exp_score);

  constexpr int64_t h_stride = int64_t(BN) * D_SIZE;
  int64_t base_off =
      (head_base * BN + stripe) * D_SIZE + int(simd_lid) * v_per_thread;
  for (int j = 0; j < v_per_thread; ++j) {
    int64_t off = base_off + j;
    if constexpr (HEADS_PER_TG == 4) {
      partials[off] = o[j].x;
      partials[off + h_stride] = o[j].y;
      partials[off + 2 * h_stride] = o[j].z;
      partials[off + 3 * h_stride] = o[j].w;
    } else if constexpr (HEADS_PER_TG == 2) {
      partials[off] = o[j].x;
      partials[off + h_stride] = o[j].y;
    } else {
      partials[off] = o[j];
    }
  }
  if (simd_lid == 0) {
    int64_t stat_off = head_base * BN + stripe;
    if constexpr (HEADS_PER_TG == 4) {
      max_scores[stat_off] = max_score.x;
      max_scores[stat_off + BN] = max_score.y;
      max_scores[stat_off + 2 * BN] = max_score.z;
      max_scores[stat_off + 3 * BN] = max_score.w;
      sum_scores[stat_off] = sum_exp_score.x;
      sum_scores[stat_off + BN] = sum_exp_score.y;
      sum_scores[stat_off + 2 * BN] = sum_exp_score.z;
      sum_scores[stat_off + 3 * BN] = sum_exp_score.w;
    } else if constexpr (HEADS_PER_TG == 2) {
      max_scores[stat_off] = max_score.x;
      max_scores[stat_off + BN] = max_score.y;
      sum_scores[stat_off] = sum_exp_score.x;
      sum_scores[stat_off + BN] = sum_exp_score.y;
    } else {
      max_scores[stat_off] = max_score;
      sum_scores[stat_off] = sum_exp_score;
    }
  }
}

template <typename T, int D_SIZE, int SIMD_SIZE, int NUM_SIMDGROUPS,
          typename PPtr, typename StatPtr>
inline void qsa_split_reduce(
    PPtr partials,
    StatPtr max_scores,
    StatPtr sum_scores,
    device T* out,
    uint rh,
    uint d_chunk,
    uint simd_gid,
    uint simd_lid,
    threadgroup float* tile) {
  constexpr int BN = SIMD_SIZE;
  constexpr int BD = SIMD_SIZE;
  constexpr int stripes_per_simd = BN / NUM_SIMDGROUPS;

  int64_t stat_base = int64_t(rh) * BN;
  float max_score = max_scores[stat_base + simd_lid];
  float new_max = simd_max(max_score);
  float factor = fast::exp(max_score - new_max);
  float total_sum = simd_sum(sum_scores[stat_base + simd_lid] * factor);
  total_sum = select(total_sum, 1.0f, total_sum == 0.0f);

  int d0 = int(d_chunk) * BD;
  auto pptr = partials + int64_t(rh) * BN * D_SIZE + d0;
  auto optr = out + int64_t(rh) * D_SIZE + d0;

  #pragma clang loop unroll(full)
  for (int p = 0; p < stripes_per_simd; ++p) {
    int stripe = int(simd_gid) + p * NUM_SIMDGROUPS;
    tile[simd_lid * (BN + 1) + stripe] = pptr[stripe * D_SIZE + int(simd_lid)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int p = 0; p < stripes_per_simd; ++p) {
    int col = int(simd_gid) + p * NUM_SIMDGROUPS;
    float res = simd_sum(tile[col * (BN + 1) + simd_lid] * factor) / total_sum;
    if (simd_lid == 0) {
      optr[col] = static_cast<T>(res);
    }
  }
}
