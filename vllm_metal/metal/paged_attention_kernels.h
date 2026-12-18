// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

// Host-side descriptions of the shared shaders. Stream ownership, feature
// eligibility and pipeline-cache keys remain in each framework's launcher.
namespace vllm_metal::kernels {

#ifndef VLLM_METAL_GQA_MAX_SIMDGROUPS
#define VLLM_METAL_GQA_MAX_SIMDGROUPS 8
#endif
// Every GQA-family kernel declares 32 * kGqaMaxSimdgroups threads as its
// threadgroup bound; see GQA_MAX_SIMDGROUPS in constants.py.
inline constexpr int kGqaMaxSimdgroups = VLLM_METAL_GQA_MAX_SIMDGROUPS;

// Query heads per threadgroup for a group of `group` heads: the largest
// divisor of the group within the bound, so its threadgroups split it evenly.
inline constexpr int gqa_group_part(int group) {
  for (int heads = std::min(group, kGqaMaxSimdgroups); heads > 1; --heads) {
    if (group % heads == 0) return heads;
  }
  return 1;
}

// Tiled kernel: Flash-Attention-style with simdgroup 8×8 MMA.
// One TileConfig per supported HEAD_SIZE. NUM_THREADS = NUM_SG * 32.
struct TileConfig {
  int BQ;
  int TILE_KV;
  int NUM_THREADS;
  // Simdgroups per 8-row group; > 1 splits the O columns between them
  // (see D_SPLIT in pagedattention_tiled.metal).
  int D_SPLIT = 1;
};

// ─ How to add a new HEAD_SIZE ────────────────────────────────────────────
// Budget: smem <= 32 KB (Apple Silicon per-threadgroup memory limit, M1-M4).
// Formula:
//   smem = (BQ + 2*TILE_KV) * (HEAD_SIZE + 8) * 2 bytes
//   where  BQ+2*TILE_KV = Q-rows + K-rows + V-rows
//          HEAD_SIZE+8  = row stride (+8 = SMEM_PAD for bank-conflict
//                                     avoidance; see pagedattention_tiled.metal)
//          *2           = sizeof(bf16/half); fp8 KV would change this
//
// Constraints on (BQ, TILE_KV):
//   BQ <= 2*TILE_KV       (O_smem fp32 reuses Q+K+V region at kernel exit)
//   BQ / NUM_SG == 8      (each simdgroup owns 8 Q rows; 8x8 MMA fragment)
//   HEAD_SIZE, TILE_KV multiples of 8
// NUM_THREADS = NUM_SG * 32 (one Apple simdgroup = 32 lanes).
//
// HEAD_SIZE -> (BQ, TILE_KV, NUM_THREADS, NUM_SG, smem):
//   64, 96, 128 -> (32, 32, 128, 4, 24-26 KB)
//   256         -> (16, 16,  64, 2,   25.3 KB)
//   512         -> ( 8,  8, 128, 4,   25.9 KB)  // D_SPLIT=4: four simdgroups share
//                                              // the 8 rows; each computes S over
//                                              // its 128 columns of Q/K (partials
//                                              // summed through a 1 KB exchange)
//                                              // and owns 128 O columns
// 80, 112 excluded by HD_TILES % NUM_SG(4) == 0.
// ─────────────────────────────────────────────────────────────────────────
inline std::optional<TileConfig> select_tile_config(int head_size) {
  switch (head_size) {
    case 64: case 96: case 128:
      return TileConfig{32, 32, 128};
    case 256:
      return TileConfig{16, 16, 64};
    case 512:
      return TileConfig{8, 8, 128, 4};
    default:
      return std::nullopt;
  }
}

inline constexpr int kNaxBQ = 64;        // (token, head) pairs per TG
inline constexpr int kNaxThreads = 128;  // 4 simdgroups x 32 lanes
inline constexpr int kNaxTileKV = 32;
inline constexpr int kNaxMaxSplits = 32;
// Each M5 GPU core holds up to 2 resident 128-thread NAX threadgroups.
// Split along KV only when the base grid underfills 1 resident wave
// (2 * gpu_cores), targeting 1.5 waves (3 * gpu_cores) to hide latency
// and wave quantization while keeping >= 4 KV tiles (128 tokens) per split.
inline constexpr int kNaxSplitMinGroupsPerCore = 2;
inline constexpr int kNaxSplitTargetGroupsPerCore = 3;
inline constexpr int kNaxSplitMinTilesPerSplit = 4;
inline constexpr size_t kNaxMaxSplitScratchBytes = 256ULL * 1024 * 1024;

inline constexpr int nax_value_slices(int head_size) {
  return head_size == 512 ? 2 : 1;
}

inline int nax_pair_blocks(int q_tokens, int group_size, int num_seqs) {
  if (q_tokens <= 0 || group_size <= 0 || num_seqs <= 0) return 0;
  const int64_t total_pairs = static_cast<int64_t>(q_tokens) * group_size;
  if (num_seqs == 1) {
    return static_cast<int>((total_pairs + kNaxBQ - 1) / kNaxBQ);
  }
  return static_cast<int>(total_pairs / kNaxBQ) + num_seqs;
}

inline int nax_pair_block_offset(
    int num_decode_tokens, int group_size, int num_decode_requests) {
  if (num_decode_requests <= 0 || num_decode_tokens <= 0 || group_size <= 0) {
    return 0;
  }
  return static_cast<int>(
      (static_cast<int64_t>(num_decode_tokens) * group_size) / kNaxBQ) +
      num_decode_requests;
}

inline int select_nax_split_kv(
    int num_heads, int num_kv_heads, int head_size, int prefill_tokens,
    int prefill_seqs, int max_seq_len, int sliding_window, int gpu_cores) {
  if (prefill_tokens <= 0 || prefill_seqs <= 0 || num_kv_heads <= 0 ||
      num_heads <= 0 || num_heads % num_kv_heads != 0 || gpu_cores <= 0 ||
      max_seq_len <= 0) {
    return 1;
  }
  const int group_size = num_heads / num_kv_heads;
  const int q_blocks = nax_pair_blocks(prefill_tokens, group_size, prefill_seqs);
  const int base_tgs = num_kv_heads * q_blocks * nax_value_slices(head_size);
  const int eff_kv = sliding_window >= 0
      ? std::min(max_seq_len, sliding_window) : max_seq_len;
  const int kv_tiles = (eff_kv + kNaxTileKV - 1) / kNaxTileKV;
  const int max_by_kv = kv_tiles / kNaxSplitMinTilesPerSplit;
  if (base_tgs >= kNaxSplitMinGroupsPerCore * gpu_cores || max_by_kv < 2) {
    return 1;
  }
  const int want =
      (kNaxSplitTargetGroupsPerCore * gpu_cores + base_tgs - 1) / base_tgs;
  const size_t bytes_per_split =
      static_cast<size_t>(prefill_tokens) * static_cast<size_t>(num_heads) *
      (static_cast<size_t>(head_size) * sizeof(float) + 2 * sizeof(float));
  if (bytes_per_split == 0) return 1;
  const int max_by_mem = static_cast<int>(
      std::min<size_t>(kNaxMaxSplits, kNaxMaxSplitScratchBytes / bytes_per_split));
  return std::max(1, std::min({want, max_by_kv, max_by_mem, kNaxMaxSplits}));
}

inline std::string tiled_name(
    const std::string& dtype, int head_size, int block_size, TileConfig cfg) {
  return "paged_attention_tiled_" + dtype +
      "_hs" + std::to_string(head_size) +
      "_bs" + std::to_string(block_size) +
      "_bq" + std::to_string(cfg.BQ) +
      "_tk" + std::to_string(cfg.TILE_KV) +
      "_nt" + std::to_string(cfg.NUM_THREADS) +
      "_ds" + std::to_string(cfg.D_SPLIT);
}

inline size_t tiled_shared_bytes(
    TileConfig cfg, int head_size, int t_size) {
  // S, O, m, l are register-resident, so no S/O/M/L threadgroup buffers.
  // Output staging reuses Q_smem as fp32 O_smem at exit; fits because
  // BQ*LD*4 <= (BQ+2*TILE_KV)*LD*2  <=>  BQ <= 2*TILE_KV.
  // A1: leading dim padded by 16 B for bank-conflict avoidance —
  // smem_pad/ld MUST match SMEM_PAD/LD in pagedattention_tiled.metal.
  const int smem_pad = 16 / t_size;
  const int ld       = head_size + smem_pad;
  size_t shmem = static_cast<size_t>(
      (cfg.BQ + 2 * cfg.TILE_KV) * ld * t_size);  // Q + K + V, padded
  if (cfg.D_SPLIT > 1) {
    // Partial-S exchange: [BQ/8 row groups][D_SPLIT][TILE_KV/8] fp32 8×8
    // fragments (mirrors S_xchg in pagedattention_tiled.metal).
    shmem += static_cast<size_t>(
        (cfg.BQ / 8) * cfg.D_SPLIT * (cfg.TILE_KV / 8) * 64 * sizeof(float));
  }
  return shmem;
}

inline std::string nax_name(
    const std::string& dtype, int head_size, int block_size) {
  return "paged_attention_nax_" + dtype +
      "_hs" + std::to_string(head_size) +
      "_bs" + std::to_string(block_size);
}

inline std::string nax_split_reduce_name(const std::string& dtype) {
  return "paged_attention_nax_split_reduce_" + dtype;
}

// Engage the split while the base decode grid (num_q_heads * num_seqs) stays
// below ~8 threadgroups per GPU core.  On a 14-core M1 Pro that is 112.  At 8K
// context with the fixed 512-token (16-way) split, this regime measured:
// conc=1 -33%, conc=2 -6.7%, conc=4 -5.3%, fading to ~-1.6% (noise) by conc=8 —
// so the split stays on through ~conc 6 and disengages beyond, where it stops
// paying.  Scales with core count.
// (An adaptive runtime split count was tried and reverted: this kernel is
// memory-bound, so it likes oversubscription — fewer splits hurt, and ~512-token
// partitions are the sweet spot, so a fixed size + a wider gate is simpler and
// just as fast.)
inline constexpr int kDecodeGroupsPerCore = 8;

inline bool should_split_decode(
    int heads, int query_tokens, int partitions, int gpu_cores) {
  return heads * query_tokens < gpu_cores * kDecodeGroupsPerCore
      && partitions >= 2;
}

inline size_t paged_threadgroup_bytes(
    int head_size, int block_size, int element_bytes,
    bool window, int window_rows) {
  constexpr int NUM_THREADS = 256;
  constexpr int NUM_SIMD_LANES = 32;
  constexpr int NUM_WARPS      = NUM_THREADS / NUM_SIMD_LANES;
  // Window mode widens the per-warp score slices to one BLOCK_SIZE slice
  // per row and stages the sub-window's query rows after them; the layout
  // must mirror the kernel's shared_mem carve exactly.
  const int rows_per_tg = window ? window_rows : 1;
  int warp_scores_bytes = NUM_WARPS * rows_per_tg * block_size
                          * static_cast<int>(sizeof(float));
  int q_window_bytes = window
      ? window_rows * head_size * element_bytes
      : 0;
  int merge_bytes = (2 * NUM_WARPS + NUM_WARPS * head_size)
                    * static_cast<int>(sizeof(float));
  size_t shmem = static_cast<size_t>(
      std::max(warp_scores_bytes + q_window_bytes, merge_bytes));
  shmem = (shmem + 15) & ~size_t(15);
  return shmem;
}

inline std::string paged_name(
    const std::string& dtype, const std::string& k_cache_dtype,
    const std::string& v_cache_dtype, int head_size, int block_size,
    int partition_size) {
  return "paged_attention_" + dtype + "_cache_" + k_cache_dtype + "_" + v_cache_dtype +
      "_hs" + std::to_string(head_size) +
      "_bs" + std::to_string(block_size) +
      "_nt256_nsl32_ps" + std::to_string(partition_size);
}

inline std::string reshape_and_cache_name(
    const std::string& dtype, const std::string& cache_dtype) {
  return "reshape_and_cache_kv_" + dtype + "_cache_" + cache_dtype;
}

inline std::string paged_reduce_kernel_name(
    const std::string& dtype, int head_size, int partition_size) {
  return "paged_attention_v2_reduce_" + dtype + "_hs" + std::to_string(head_size)
      + "_nt256_nsl32_ps" + std::to_string(partition_size);
}

inline size_t paged_reduce_threadgroup_bytes(int64_t num_partitions) {
  // Two FP32 statistics per partition; Metal requires 16-byte alignment.
  return (static_cast<size_t>(num_partitions) * 2 * sizeof(float) + 15) &
      ~size_t(15);
}

}  // namespace vllm_metal::kernels
