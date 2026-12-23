// Portions of this file are adapted from Apple's MLX framework
// (https://github.com/ml-explore/mlx)
// Licensed under the Apache License 2.0
// Copyright © 2023 Apple Inc.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

typedef bfloat bfloat16_t;

template <typename T>
struct Vec8 {
  vec<T, 4> x;
  vec<T, 4> y;
};

template <typename T, int VEC_SIZE> struct Vec {};
template <typename T> struct Vec<T, 1> { using Type = T; };
template <typename T> struct Vec<T, 2> { using Type = vec<T, 2>; };
template <typename T> struct Vec<T, 4> { using Type = vec<T, 4>; };
template <typename T> struct Vec<T, 8> { using Type = Vec8<T>; };

// NAX counts (token, local head) pairs. Tiled attention counts tokens.
// Reserve one extra block per sequence so partial tiles never overlap.
template <int BQ>
inline int first_q_block(int seq_start, int seq_idx, int group_size = 1) {
  return int(long(seq_start) * group_size / BQ) + seq_idx;
}

// Like vLLM's Triton find_seq_idx: search packed token starts by default,
// or query-block starts for find_seq_idx<BQ>. Equal starts skip empty sequences.
// Deduce the address space for MLX constant buffers and native device buffers.
template <int BQ = 0, typename SeqStarts>
inline int find_seq_idx(
    SeqStarts cu_seqlens, int target, int num_seqs, int group_size = 1) {
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    int start = cu_seqlens[mid];
    if constexpr (BQ > 0) {
      start = first_q_block<BQ>(start, mid, group_size);
    }
    if (start <= target) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}
