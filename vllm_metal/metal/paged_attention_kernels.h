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
//   64, 80, 96, 112, 128 -> (32, 32, 128, 4, 13.8-26.1 KB)
//   192, 256             -> (16, 16,  64, 2, 19.2-25.3 KB)
//   512                  -> ( 8,  8, 128, 4,   25.9 KB)  // D_SPLIT=4
// ─────────────────────────────────────────────────────────────────────────
inline std::optional<TileConfig> select_tile_config(int head_size) {
  switch (head_size) {
    case 64: case 80: case 96: case 112: case 128:
      return TileConfig{32, 32, 128};
    case 192: case 256:
      return TileConfig{16, 16, 64};
    case 512:
      return TileConfig{8, 8, 128, 4};
    default:
      return std::nullopt;
  }
}

// GQA groups (num_heads > num_kv_heads) share KV lines across sibling warps in
// L1 and benefit from single-instruction wide per-lane vector loads when
// head_size divides evenly across 32 lanes. Pure MHA (num_heads == num_kv_heads)
// has zero cross-head KV reuse and non-multiples of 32 (80, 112) cannot form
// full 32-lane slices, so both use 64-byte unit-stride coalesced scalar loads.
inline constexpr bool gqa_use_unit_stride(
    int num_heads, int num_kv_heads, int head_size) {
  return num_heads == num_kv_heads || (head_size % 32) != 0;
}

inline std::string gqa_decode_name(
    const std::string& dtype, int head_size, int block_size) {
  return "paged_attention_gqa_decode_" + dtype +
      "_hs" + std::to_string(head_size) +
      "_bs" + std::to_string(block_size);
}

inline size_t gqa_kv_splits_threadgroup_bytes(
    int sub_group, int kv_splits, int head_size) {
  if (kv_splits <= 1) return 0;
  const size_t raw = static_cast<size_t>(sub_group) *
      static_cast<size_t>(kv_splits) *
      static_cast<size_t>(2 + head_size) * sizeof(float);
  return (raw + 15) & ~size_t(15);
}

inline int select_gqa_sub_group(
    int num_heads, int num_kv_heads, int kv_splits, int head_size,
    size_t max_shmem = 16640) {
  const int full_group = num_heads / num_kv_heads;
  if (kv_splits > 1) {
    for (int sg = kGqaMaxSimdgroups / kv_splits; sg >= 1; --sg) {
      if (num_heads % sg != 0) continue;
      if (full_group >= 4 && (sg > full_group || full_group % sg != 0)) continue;
      if (full_group < 4 && (sg > 4 || sg % full_group != 0)) continue;
      if (gqa_kv_splits_threadgroup_bytes(sg, kv_splits, head_size) > max_shmem) {
        continue;
      }
      return sg;
    }
    return 0;
  }
  if (full_group >= 4) {
    return gqa_group_part(full_group);
  }
  for (int sg : {4, 3, 2}) {
    if (sg >= full_group && sg % full_group == 0 && num_heads % sg == 0) {
      return sg;
    }
  }
  return full_group;
}

inline int select_gqa_kv_splits(
    int num_heads, int num_kv_heads, int head_size, int block_size,
    int requests, int64_t visible_bound, int gpu_cores) {
  // Single-partition spans (<= 128) already run 1-pass with zero shmem/barriers.
  if (visible_bound <= 128 || visible_bound > 384 ||
      num_kv_heads <= 0 || num_heads <= 0 || requests <= 0) {
    return 1;
  }
  const int cores = std::max(gpu_cores, 14);
  if (int64_t(requests) * num_heads >= 12LL * cores) return 1;
  // Keep multi-request batches <= 8.5 KB shmem so 3+ threadgroups co-reside per core.
  const size_t max_shmem = requests > 2 ? 8448 : 16640;
  const int64_t num_pages = (visible_bound + block_size - 1) / block_size;
  // Heads first: sibling heads share each KV load, so splits only fill the
  // simdgroups the heads leave.
  for (int splits : {2, 4, 8}) {
    if (splits > num_pages) continue;
    if (select_gqa_sub_group(
            num_heads, num_kv_heads, splits, head_size, max_shmem) > 0) {
      return splits;
    }
  }
  return 1;
}

inline constexpr int kNaxBQ = 64;
inline constexpr int kNaxGroupedBQ = 16;
inline constexpr int kNaxThreads = 128;
// Each M5 GPU core holds up to 2 resident 128-thread (4-SG) NAX threadgroups.
// At 2 full waves per core (4 * gpu_cores threadgroups), wave quantization is
// small enough that 3-SG/4-SG L1 KV sharing beats finer 2-SG threadgroups.
inline constexpr int kNaxSaturatedGroupsPerCore = 4;

struct NaxConfig {
  int BQ;
  int HEADS_PER_TG;
  int NUM_THREADS;
};

inline constexpr NaxConfig kNaxBaseline{kNaxBQ, 1, kNaxThreads};

inline NaxConfig select_nax_config(
    int num_heads, int num_kv_heads, int head_size, int block_size,
    int query_tokens, int num_seqs, int max_seq_len, int q_block_offset,
    bool grouped_enabled, bool dtype_ok, bool unmasked, bool split_full,
    int gpu_cores) {
  if (!grouped_enabled || !dtype_ok || !unmasked ||
      (head_size != 128 && head_size != 256) ||
      (block_size != 8 && block_size != 16 && block_size != 32) ||
      num_seqs != 1 || q_block_offset != 0 || query_tokens <= 1 ||
      max_seq_len < query_tokens || num_heads <= 0 || num_kv_heads <= 0 ||
      num_heads % num_kv_heads != 0 || gpu_cores <= 0) {
    return kNaxBaseline;
  }

  // Pick the widest <= 128-thread group (W in {2, 3, 4}) that partitions one
  // KV head's query group without crossing the 128-thread occupancy cliff.
  const int ratio = num_heads / num_kv_heads;
  int max_width = 1;
  for (int w : {4, 3, 2}) {
    if (ratio % w == 0) {
      max_width = w;
      break;
    }
  }
  if (max_width == 1) return kNaxBaseline;

  // Grouped BQ=16 compiles the split (unguarded + guarded) loop body. Keep
  // partial 16-row tails on ordinary BQ=64 when BQ=64 runs unsplit.
  if (query_tokens % kNaxGroupedBQ != 0 && !split_full) {
    return kNaxBaseline;
  }

  // Split-full ordinary BQ=64 has zero tail waste and skips bounds checks;
  // keep it once its grid fills 2 full waves per core and cached prefix
  // dominates the causal triangle. Unsplit grouped kernels use a different
  // loop body and can remain faster past the same occupancy threshold.
  const int64_t saturated_groups =
      int64_t(kNaxSaturatedGroupsPerCore) * gpu_cores;
  const int prefix_tokens = max_seq_len - query_tokens;
  if (split_full && query_tokens % kNaxBQ == 0 &&
      prefix_tokens >= query_tokens &&
      int64_t(num_heads) * (query_tokens / kNaxBQ) >= saturated_groups) {
    return kNaxBaseline;
  }

  // Prefer W=2 (64 threads/TG, 2x finer grid) until the wider group fills 2
  // full waves per core.
  const int64_t q_blocks_16 =
      (int64_t(query_tokens) + kNaxGroupedBQ - 1) / kNaxGroupedBQ;
  const int width =
      (ratio % 2 == 0 &&
       int64_t(num_heads / max_width) * q_blocks_16 < saturated_groups)
          ? 2
          : max_width;
  return NaxConfig{kNaxGroupedBQ, width, 32 * width};
}

inline constexpr NaxConfig nax_config_for_pipeline(
    NaxConfig cfg, size_t max_threads) {
  return cfg.HEADS_PER_TG > 1 && static_cast<size_t>(cfg.NUM_THREADS) > max_threads
      ? kNaxBaseline : cfg;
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
    const std::string& dtype, int head_size, int block_size,
    NaxConfig cfg = kNaxBaseline) {
  std::string name = "paged_attention_nax_" + dtype +
      "_hs" + std::to_string(head_size) +
      "_bs" + std::to_string(block_size);
  if (cfg.HEADS_PER_TG > 1)
    name += "_h" + std::to_string(cfg.HEADS_PER_TG);
  return name;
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
