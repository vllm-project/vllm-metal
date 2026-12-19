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
//   TOPK_GROUPS, SIMD_SIZE
// Inputs: queries [rows, NUM_Q_HEADS, D_SIZE],
//   k_cache, v_cache [num_blocks, BLOCK_SIZE, NUM_KV_HEADS, D_SIZE] (strided),
//   block_tables [requests, max_blocks], row_requests [rows],
//   selected_groups [rows, TOPK_GROUPS] (ascending, -1 unused),
//   query_ends [rows] (query position + 1), scale [1]
// Outputs: out [rows, NUM_Q_HEADS, D_SIZE]
// Grid: (SIMD_SIZE * SIMD_SIZE, rows * NUM_Q_HEADS / HEADS_PER_TG, 1)

uint tg_row = threadgroup_position_in_grid.y;
uint simd_gid = simdgroup_index_in_threadgroup;
uint simd_lid = thread_index_in_simdgroup;

constexpr int BN = SIMD_SIZE;
constexpr int BD = SIMD_SIZE;
constexpr int qk_per_thread = D_SIZE / BD;
constexpr int v_per_thread = D_SIZE / BD;
constexpr int selected_length = TOPK_GROUPS * GROUP;

// Paired heads share the selected rows and K/V loads. Each component
// carries its own dot product, online softmax and output accumulator.
using U = metal::conditional_t<HEADS_PER_TG == 2, float2, float>;
thread U q[qk_per_thread];
thread U o[v_per_thread];
threadgroup U outputs[BN * BD];
threadgroup U max_scores[BN];
threadgroup U sum_exp_scores[BN];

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
auto optr = out + ((row * NUM_Q_HEADS + q_head_idx) * D_SIZE) +
    int(simd_gid) * v_per_thread;

U s = U(scale[0]);
for (int i = 0; i < qk_per_thread; ++i) {
    if constexpr (HEADS_PER_TG == 2) {
        q[i] = s * U(qptr[i], qptr[D_SIZE + i]);
    } else {
        q[i] = s * static_cast<U>(qptr[i]);
    }
}
for (int i = 0; i < v_per_thread; ++i) {
    o[i] = 0;
}

int groups_offset = row * TOPK_GROUPS;
U max_score = -3.4028234663852886e38f;
U sum_exp_score = 0;

// Each SIMD group owns an interleaved subset of the sorted selection and the
// final reduction combines their independent online-softmax states. A row
// keeps at most query_end / GROUP groups and -1 sorts first, so the slots
// before the first possible valid one are no-ops; skipping them in whole
// strides of BN keeps every SIMD group's order.
int first_valid = max(TOPK_GROUPS - query_end / GROUP, 0) * GROUP;
for (int selected_idx = first_valid / BN * BN + int(simd_gid);
     selected_idx < selected_length;
     selected_idx += BN) {
    int group_slot = selected_idx / GROUP;
    int group_offset = selected_idx - group_slot * GROUP;
    int group_idx = int(selected_groups[groups_offset + group_slot]);
    int key_pos = group_idx * GROUP + group_offset;
    bool valid = group_idx >= 0 && key_pos < query_end;

    U score = -3.4028234663852886e38f;
    int64_t row_offset = 0;
    if (valid) {
        row_offset = int64_t(table[key_pos / BLOCK_SIZE]) * k_cache_strides[0] +
            int64_t(key_pos % BLOCK_SIZE) * k_cache_strides[1];
        auto kptr = k_cache + row_offset + k_head + int(simd_lid) * qk_per_thread;
        score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);
    }

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = valid ? fast::exp(score - new_max) : U(0);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;

    if (valid) {
        int64_t v_row = int64_t(table[key_pos / BLOCK_SIZE]) * v_cache_strides[0] +
            int64_t(key_pos % BLOCK_SIZE) * v_cache_strides[1];
        auto vptr = v_cache + v_row + v_head + int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    } else {
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] *= factor;
        }
    }
}

// QSA also attends the open group's tokens up to and including the query.
int tail_start = (query_end / GROUP) * GROUP;
for (int tail_pos = tail_start + int(simd_gid); tail_pos < query_end;
     tail_pos += BN) {
    int64_t page = int64_t(table[tail_pos / BLOCK_SIZE]);
    int64_t token = int64_t(tail_pos % BLOCK_SIZE);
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

if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

max_score = max_scores[simd_lid];
U new_max = simd_max(max_score);
U factor = fast::exp(max_score - new_max);
U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);
total_sum = select(total_sum, U(1), total_sum == U(0));

for (int i = 0; i < v_per_thread; ++i) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] /= total_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; ++i) {
        if constexpr (HEADS_PER_TG == 2) {
            optr[i] = static_cast<T>(o[i].x);
            optr[D_SIZE + i] = static_cast<T>(o[i].y);
        } else {
            optr[i] = static_cast<T>(o[i]);
        }
    }
}
