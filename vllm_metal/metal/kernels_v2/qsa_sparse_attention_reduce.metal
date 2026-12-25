// SPDX-License-Identifier: Apache-2.0
// Reduce 32 split-KV QSA stripes across SIMD lanes in mlx-vlm's exact order.
// Grid: (SIMD_SIZE * NUM_SIMDGROUPS, rows * NUM_Q_HEADS, D_SIZE / SIMD_SIZE)

uint rh = threadgroup_position_in_grid.y;
uint d_chunk = threadgroup_position_in_grid.z;
uint simd_gid = simdgroup_index_in_threadgroup;
uint simd_lid = thread_index_in_simdgroup;

constexpr int BN = SIMD_SIZE;
constexpr int stripes_per_simd = BN / NUM_SIMDGROUPS;
threadgroup float tile[BN * (BN + 1)];

int64_t stat_base = int64_t(rh) * BN;
float max_score = max_scores[stat_base + simd_lid];
float new_max = simd_max(max_score);
float factor = fast::exp(max_score - new_max);
float total_sum = simd_sum(sum_scores[stat_base + simd_lid] * factor);
total_sum = select(total_sum, 1.0f, total_sum == 0.0f);

int d0 = int(d_chunk) * BN;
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
