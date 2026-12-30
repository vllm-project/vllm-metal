// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

#ifndef VLLM_METAL_GQA_WINDOW_ROWS
#define VLLM_METAL_GQA_WINDOW_ROWS 2
#endif
inline constexpr int kGqaWindowRows = VLLM_METAL_GQA_WINDOW_ROWS;

#ifndef VLLM_METAL_PA_WINDOW_MAX_HEAD
#define VLLM_METAL_PA_WINDOW_MAX_HEAD 256
#endif
// Wider heads use one query row per threadgroup to limit register pressure.
// Zero selects the ordinary GQA decode shader, which also accepts varlen Q.
inline constexpr int gqa_sub_windows(int head_size, int window_seqlen_q) {
  if (window_seqlen_q <= 1 || head_size > VLLM_METAL_PA_WINDOW_MAX_HEAD) {
    return 0;
  }
  return 1 + (window_seqlen_q - 1) / kGqaWindowRows;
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

inline std::string gqa_window_name(
    const std::string& dtype, int head_size, int block_size) {
  return "paged_attention_gqa_window_" + dtype +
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
      if (full_group < 4 && (sg < full_group ? full_group % sg != 0
                                             : (sg > 4 || sg % full_group != 0))) {
        continue;
      }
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
  return full_group;
}

inline int select_gqa_kv_splits(
    int num_heads, int num_kv_heads, int head_size, int block_size,
    int requests, int64_t visible_bound, int gpu_cores) {
  if (visible_bound > 384 ||
      num_kv_heads <= 0 || num_heads <= 0 || requests <= 0) {
    return 1;
  }
  const int cores = std::max(gpu_cores, 14);
  if (int64_t(requests) * num_heads >= 12LL * cores) return 1;
  // Keep multi-request batches <= 8.5 KB shmem so 3+ threadgroups co-reside per core.
  const size_t max_shmem = requests > 2 ? 8448 : 16640;
  const int64_t num_pages = (visible_bound + block_size - 1) / block_size;
  // Keep sibling heads in one threadgroup, where they share each KV load,
  // while that still gives every core a threadgroup. Otherwise, or when only
  // one head fits and there is nothing to share, split the KV span as far as
  // the threadgroup allows.
  int most_splits = 1;
  for (int splits : {2, 4, 8}) {
    if (splits > num_pages) continue;
    const int sub_group = select_gqa_sub_group(
        num_heads, num_kv_heads, splits, head_size, max_shmem);
    if (sub_group == 0) continue;
    most_splits = splits;
    if (sub_group > 1 && int64_t(requests) * (num_heads / sub_group) >= cores) {
      return splits;
    }
  }
  return most_splits;
}

// A KV split walks its tokens serially, like a two-pass partition. Merge in
// one pass only while each split walks at most one 128-token partition.
inline bool gqa_kv_splits_cover(int kv_splits, int64_t visible_bound) {
  return visible_bound <= int64_t(kv_splits) * 128;
}

// One SIMD-group matrix kernel per dtype. Page size is a Metal function
// constant so the cache keeps the scheduler's physical page boundaries.
inline constexpr int kMlaRank = 512;
inline constexpr int kMlaRopeDim = 64;
inline constexpr int kMlaBlockH = 16;
inline constexpr int kMlaTileKV = 8;
inline constexpr int kMlaDSplit = 4;
inline constexpr int kMlaTargetSgsPerCore = 16;
inline constexpr int kMlaMinSplitLen = 4 * kMlaTileKV;
inline constexpr int kMlaSplitAlign = 2 * kMlaTileKV;
inline constexpr int kMlaSgsPerTg = (kMlaBlockH / 8) * kMlaDSplit;
inline constexpr int kMlaThreads = kMlaSgsPerTg * 32;
inline constexpr int kMlaReduceThreads = 128;

// Match the function constants in kernels_v2/mla.metal.
inline constexpr size_t kMlaUseSplitsIndex = 10;
inline constexpr size_t kMlaAlignedVecIndex = 11;
inline constexpr size_t kMlaBlockSizeIndex = 12;

inline std::string mla_decode_name(const std::string& dtype) {
  return "paged_mla_attention_" + dtype +
      "_kvr" + std::to_string(kMlaRank) +
      "_pe" + std::to_string(kMlaRopeDim) +
      "_bh" + std::to_string(kMlaBlockH) +
      "_tk" + std::to_string(kMlaTileKV) +
      "_ds" + std::to_string(kMlaDSplit);
}

inline std::string mla_reduce_name(const std::string& dtype) {
  return "paged_mla_reduce_" + dtype + "_kvr" + std::to_string(kMlaRank);
}

inline constexpr int mla_head_tiles(int num_heads) {
  return (num_heads + kMlaBlockH - 1) / kMlaBlockH;
}

// A short request contributes only its share of the longest request's work.
inline int select_mla_split_length(
    int max_seq_len, int64_t total_ctx_tokens, int num_tokens,
    int num_heads, int64_t max_slots, int num_kv_splits_override,
    int gpu_cores, size_t max_shmem_bytes) {
  const double b_eff = double(total_ctx_tokens) / max_seq_len;
  // K_smem (16-bit, padded) and S_xchg (float2) in paged_mla_attention.
  constexpr size_t shmem_bytes =
      kMlaTileKV * (kMlaRank + kMlaRopeDim + 8) * 2 +
      kMlaSgsPerTg * (kMlaTileKV / 8) * 32 * 8;
  // Empty SIMD groups in a partial tile skip the matrix multiplies.
  // Count useful heads for the work estimate, but launch whole threadgroups.
  const double head_tiles = std::max(1.0, double(num_heads) / kMlaBlockH);
  const int tgs_per_core = std::max(1, std::min(
      kMlaTargetSgsPerCore / kMlaSgsPerTg, int(max_shmem_bytes / shmem_bytes)));
  const int slots = gpu_cores * tgs_per_core;
  const int occ_splits = std::max(1, int(slots / (b_eff * head_tiles)));
  const int work_splits = max_seq_len / kMlaMinSplitLen;
  // Keep the dense split limit so packing changes no reduction boundaries.
  const int mem_splits = std::max(1, int(max_slots / num_tokens));
  const int splits = num_kv_splits_override > 0 ? num_kv_splits_override
      : std::min({occ_splits, work_splits, mem_splits});
  if (splits == 1) return max_seq_len;

  const int64_t raw = std::max<int64_t>(
      (int64_t(max_seq_len) + splits - 1) / splits, kMlaMinSplitLen);
  return int((raw + kMlaSplitAlign - 1) / kMlaSplitAlign * kMlaSplitAlign);
}

inline constexpr int kNaxBQ = 64;             // default (token, head) pairs per TG
inline constexpr int kNaxMaxValueCols = 128;  // <= 64 FP32 accumulator regs/lane
inline constexpr int kNaxThreads = 128;       // 4 simdgroups x 32 lanes

// Match TEAM_SIMDGROUPS and BQ in pagedattention_nax.metal.
inline constexpr int nax_team_simdgroups(int head_size) {
  return (head_size + kNaxMaxValueCols - 1) / kNaxMaxValueCols;
}

inline constexpr int nax_bq(int head_size) {
  return kNaxBQ / nax_team_simdgroups(head_size);
}

// Match first_q_block in utils.metal for both the grid and the decode prefix.
inline int64_t nax_pair_blocks(
    int tokens, int group_size, int num_seqs, int head_size) {
  return int64_t(tokens) * group_size / nax_bq(head_size) + num_seqs;
}

// Host query boundaries are exact. KV lengths only size the work, since
// an async runner can supply upper bounds. The shader reads the actual lengths.
struct NaxBatch {
  struct Lengths {
    int start, end, kv;
  };
  std::shared_ptr<const std::vector<Lengths>> requests;

  NaxBatch() = default;
  NaxBatch(const std::vector<int>& cu, const std::vector<int>& kv) {
    if (kv.empty() || cu.size() != kv.size() + 1 || cu.front() != 0)
      throw std::invalid_argument("NAX needs one KV length per query segment");
    auto rows = std::make_shared<std::vector<Lengths>>();
    rows->reserve(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
      if (cu[i + 1] < cu[i] || kv[i] < cu[i + 1] - cu[i])
        throw std::invalid_argument("Invalid NAX query or KV length");
      rows->push_back({cu[i], cu[i + 1], kv[i]});
    }
    requests = std::move(rows);
  }
};

// Prefixes in producer tiles, reducer tokens and FP32 scratch tokens.
// One record per prefill request, including direct writers (splits == 1).
struct NaxSpan {
  int first_tile, first_reduce, first_slot, splits, start, tokens;
};
static_assert(sizeof(NaxSpan) == 6 * sizeof(int32_t));

struct NaxPlan {
  std::vector<NaxSpan> spans;
  int tiles = 0;
  int reduce_tokens = 0;
  int slots = 0;

  bool split() const { return slots != 0; }
};

inline NaxPlan plan_nax_prefill(
    int heads, int kv_heads, int dim, int tokens, int seqs,
    int max_seq_len, int window, int cores, const NaxBatch& batch,
    int skip_seqs = 0, int skip_tokens = 0) {
  constexpr int groups_per_core = 4;
  constexpr int tile_kv = 32;
  constexpr int min_tiles = 128 / tile_kv;
  constexpr int max_splits = 32;  // One SIMD lane per partial in the reducer.
  const int n = seqs - skip_seqs;
  // Both launchers bind the plan inline with setBytes.
  if (cores <= 0 || n > int(4096 / sizeof(NaxSpan)) ||
      (seqs > 1 && !batch.requests))
    return {};
  if (batch.requests &&
      (int(batch.requests->size()) != seqs ||
       batch.requests->back().end != tokens ||
       (*batch.requests)[skip_seqs].start != skip_tokens))
    throw std::invalid_argument("NAX batch does not match the prefill range");

  const int group = heads / kv_heads;
  const int64_t budget = int64_t(groups_per_core) * cores;
  const int bq = nax_bq(dim);
  auto request = [&](int i) {
    return batch.requests ? (*batch.requests)[skip_seqs + i]
                          : NaxBatch::Lengths{0, tokens, max_seq_len};
  };
  auto blocks = [&](NaxBatch::Lengths r) {
    return (int64_t(r.end - r.start) * group + bq - 1) / bq;
  };
  auto visible = [&](NaxBatch::Lengths r) {
    if (r.start == r.end) return 0;
    const int length = window < 0 ? r.kv : std::min(r.kv, window);
    return int((int64_t(length) + tile_kv - 1) / tile_kv);
  };
  auto pieces = [&](int length, int chunk) {
    const int chunks = (length + chunk - 1) / chunk;
    return std::max(1, std::min({max_splits, length / min_tiles, chunks}));
  };

  // Find the smallest common chunk that fits the split-work budget.
  // Short direct writers finish early and must not hide long cached tails.
  int longest = 0;
  for (int i = 0; i < n; ++i)
    longest = std::max(longest, visible(request(i)));
  if (longest < 2 * min_tiles) return {};

  int lo = min_tiles, hi = longest;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    int64_t work = 0;
    for (int i = 0; i < n && work <= budget; ++i) {
      const auto r = request(i);
      const int s = pieces(visible(r), mid);
      if (s > 1) work += blocks(r) * kv_heads * s;
    }
    if (work > budget) lo = mid + 1;
    else hi = mid;
  }
  if (lo == longest) return {};

  NaxPlan plan;
  plan.spans.reserve(n);
  for (int i = 0; i < n; ++i) {
    const auto r = request(i);
    const int s = pieces(visible(r), lo);
    plan.spans.push_back({plan.tiles, plan.reduce_tokens, plan.slots, s,
                          r.start, r.end - r.start});
    plan.tiles += blocks(r) * s;
    if (s > 1) {
      plan.reduce_tokens += r.end - r.start;
      plan.slots += (r.end - r.start) * s;
    }
  }
  return plan;
}

inline std::string nax_split_reduce_name(const std::string& dtype) {
  return "paged_attention_nax_split_reduce_" + dtype;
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
