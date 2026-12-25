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
// The reduction order is mlx-vlm's; rows are packed query tokens that read K/V
// through their request's block table, and the tail loop strides by BN.
//
// Template params: T, D_SIZE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_FACTOR, HEADS_PER_TG,
//   GROUP (tokens per compressed group), BLOCK_SIZE (tokens per cache block),
//   TOPK_GROUPS, SIMD_SIZE, NUM_SIMDGROUPS
// Inputs: queries [rows, NUM_Q_HEADS, D_SIZE],
//   k_cache, v_cache [num_blocks, BLOCK_SIZE, NUM_KV_HEADS, D_SIZE] (strided),
//   block_tables [requests, max_blocks], row_requests [rows],
//   selected_groups [rows, TOPK_GROUPS] (ascending, -1 unused),
//   query_ends [rows] (query position + 1), scale [1]
// Outputs: out [rows, NUM_Q_HEADS, D_SIZE]
// Grid: (SIMD_SIZE * NUM_SIMDGROUPS, rows * NUM_Q_HEADS / HEADS_PER_TG, 1)

uint tg_row = threadgroup_position_in_grid.y;
uint simd_gid = simdgroup_index_in_threadgroup;
uint simd_lid = thread_index_in_simdgroup;

constexpr int BN = SIMD_SIZE;
#if SPLIT_KV
constexpr int stripes_per_simd = 1;
#else
constexpr int stripes_per_simd = BN / NUM_SIMDGROUPS;
#endif
constexpr int BD = SIMD_SIZE;
constexpr int qk_per_thread = D_SIZE / BD;
constexpr int v_per_thread = D_SIZE / BD;
constexpr int selected_length = TOPK_GROUPS * GROUP;

// Paired heads share the selected rows and K/V loads. Each component
// carries its own dot product, online softmax and output accumulator.
using U = metal::conditional_t<
    HEADS_PER_TG == 4,
    float4,
    metal::conditional_t<HEADS_PER_TG == 2, float2, float>>;
thread U q[qk_per_thread];
thread U partial[stripes_per_simd][v_per_thread] = {};
#if !SPLIT_KV
threadgroup U outputs[BN * BD];
threadgroup U max_scores[BN];
threadgroup U sum_exp_scores[BN];
#endif

constexpr int tiles_per_row = NUM_Q_HEADS / HEADS_PER_TG;
int row = int(tg_row) / tiles_per_row;
int q_head_idx = (int(tg_row) % tiles_per_row) * HEADS_PER_TG;
int kv_head_idx = q_head_idx / GQA_FACTOR;
int query_end = int(query_ends[row]);
auto table = block_tables + int64_t(row_requests[row]) * block_tables_strides[0];
int64_t k_head = int64_t(kv_head_idx) * k_cache_strides[2];
int64_t v_head = int64_t(kv_head_idx) * v_cache_strides[2];

auto qptr = queries + ((row * NUM_Q_HEADS + q_head_idx) * D_SIZE) +
    int(simd_lid) * qk_per_thread;
#if !SPLIT_KV
auto optr = out + (row * NUM_Q_HEADS + q_head_idx) * D_SIZE;
#endif

U s = U(scale[0]);
for (int i = 0; i < qk_per_thread; ++i) {
    if constexpr (HEADS_PER_TG == 4) {
        q[i] = s * U(qptr[i], qptr[D_SIZE + i], qptr[2 * D_SIZE + i], qptr[3 * D_SIZE + i]);
    } else if constexpr (HEADS_PER_TG == 2) {
        q[i] = s * U(qptr[i], qptr[D_SIZE + i]);
    } else {
        q[i] = s * static_cast<U>(qptr[i]);
    }
}

// Skip leading sentinel groups in whole strides. Round up the selection so
// the open group starts on stripe zero, as in mlx-vlm's separate tail loop.
const int groups_offset = row * TOPK_GROUPS;
const int tail = query_end % GROUP;
const int first = max(TOPK_GROUPS - query_end / GROUP, 0) * GROUP;
constexpr int tail_base = (selected_length + BN - 1) / BN * BN;

#pragma clang loop unroll(full)
for (int part = 0; part < stripes_per_simd; ++part) {
#if SPLIT_KV
    const int stripe = int(threadgroup_position_in_grid.z) * NUM_SIMDGROUPS + int(simd_gid);
#else
    const int stripe = int(simd_gid) + part * NUM_SIMDGROUPS;
#endif
    thread U *o = partial[part];
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;
    for (int slot = first / BN * BN + stripe; slot < tail_base + tail; slot += BN) {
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
        auto kptr = k_cache + page * k_cache_strides[0] + token * k_cache_strides[1] +
            k_head + int(simd_lid) * qk_per_thread;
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
        auto vptr = v_cache + page * v_cache_strides[0] + token * v_cache_strides[1] +
            v_head + int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }
#if SPLIT_KV
    int64_t head_base = int64_t(row) * NUM_Q_HEADS + q_head_idx;
    int64_t off = (head_base * BN + stripe) * D_SIZE + int(simd_lid) * v_per_thread;
    for (int j = 0; j < v_per_thread; ++j) {
        qsa_store_heads<HEADS_PER_TG>(partials + off + j, int64_t(BN) * D_SIZE, o[j]);
    }
    if (simd_lid == 0) {
        int64_t stat_off = head_base * BN + stripe;
        qsa_store_heads<HEADS_PER_TG>(max_scores + stat_off, BN, max_score);
        qsa_store_heads<HEADS_PER_TG>(sum_scores + stat_off, BN, sum_exp_score);
    }
}
#else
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

// Transpose all 32 stripes before reducing them across the SIMD lanes.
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
            qsa_store_heads<HEADS_PER_TG>(optr + col * v_per_thread + i, D_SIZE, result);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif
