// SPDX-License-Identifier: Apache-2.0
// One SIMD group merges one 32-column stripe. Empty splits have zero sum.
const int64_t rh = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const int d = int(threadgroup_position_in_grid.z) * 32 + int(lane);
const int splits = partials_shape[2];
const int64_t base = rh * splits;
float m = -INFINITY;
float sum = 0.0f;
if (int(lane) < splits) {
  m = stats[2 * (base + lane)];
  sum = stats[2 * (base + lane) + 1];
}
float largest = simd_max(m);
if (largest == -INFINITY) {
  out[rh * D_SIZE + d] = T(0);
  return;
}
float gain = sum > 0.0f ? fast::exp2((m - largest) * M_LOG2E_F) : 0.0f;
float denom = simd_sum(sum * gain);
float acc = 0.0f;
for (int s = 0; s < splits; ++s) {
  float weight = simd_shuffle(gain, ushort(s));
  if (weight != 0.0f) acc += weight * partials[(base + s) * D_SIZE + d];
}
out[rh * D_SIZE + d] = T(denom > 0.0f ? acc / denom : 0.0f);
