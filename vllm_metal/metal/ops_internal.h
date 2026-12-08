// SPDX-License-Identifier: Apache-2.0
// Shared internal types and declarations for the MLX ops translation units.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "metal_device.h"
#include "paged_attention_kernels.h"

#include "mlx/mlx.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace kernels = vllm_metal::kernels;
namespace hardware = vllm_metal::hardware;
using namespace mlx::core;

metal::CommandEncoder& kv_cache_command_encoder(Stream stream);

#ifndef VLLM_METAL_PARTITION_SIZE
#define VLLM_METAL_PARTITION_SIZE 512
#endif
constexpr int kPartitionSize = VLLM_METAL_PARTITION_SIZE;
// Process-wide diagnostic for tests; not a per-request trace or routing input.
enum class PagedDispatch {
  None, GqaDecode, PerToken, SplitKv, Window, WindowSplitKv, NaxPrefill,
  TiledPrefill, MixedPrefillDecode, MixedNaxPrefillDecode,
  NaxGroupedPrefill, TurboQuantDecode, Count
};
// Process-wide test diagnostic naming why a non-NAX/non-Tiled batch ran
// `paged_attention` instead of `GqaDecode`.
enum class PagedFallbackReason {
  None,
  SpecVerifyWindow,
  NonTiledPrefill,
  Disabled,
  UnmarkedDecodeRows,
  UnsupportedDtype,
  LogitSoftcap,
  ZeroSlidingWindow,
  UnsupportedGeometry,
  MissingLengthPlan,
  UnknownGpuCores,
  ScratchLimit,
  ReducerThreadgroupMemory,
};
using hardware::detected_gpu_core_count;
using hardware::gpu_core_count;
// One measured dispatch table, also exposed read-only to numerical/routing
// tests. Include the kernel page view so geometry and page admission cannot
// drift independently. Model names are not routing inputs; the calibrated
// work budget below is separate from functional geometry admission.
struct GqaDecodeGeometry {
  int num_heads;
  int num_kv_heads;
  int head_size;
  int block_size;
};
constexpr std::array<GqaDecodeGeometry, 11> kGqaDecodeGeometries = {{
    {32, 8, 128, 16},
    {24, 8, 128, 16},
    {24, 4, 256, 16},
    {24, 4, 256, 32},
    {16, 2, 128, 16},
    {16, 2, 256, 16},
    {16, 2, 256, 32},
    {8, 4, 256, 16},
    {8, 2, 256, 16},
    {16, 8, 256, 16},
    {32, 16, 128, 16},
}};

// A query head walks its partition serially, so partitions are the producer's
// only parallelism over context length: 128 tokens below the work budget, 256
// at it. A span that fits in one partition runs in a single pass.
constexpr int kGqaMinPartitionSize = 128;
constexpr int kGqaPartitionSize = 256;
constexpr int64_t kGqaSimdGroupsPerCore = 33;

// Bound partial outputs, both statistics and any compact-layout offsets.
// This is a per-invocation ceiling, not a reservation or a process memory limit.
constexpr size_t kGqaMaxScratchBytes = 512 * 1024 * 1024;
// Immutable CPU metadata shared by every attention layer of one forward.
// No device reads or geometry-dependent policy are captured here.
// Lengths are whole contexts. The planner applies a sliding layer's window,
// so one plan serves every layer of the forward.
struct GqaDecodeLengthPlan {
  int num_requests = 0;
  int max_length = 0;
  int64_t full_partitions = 0;
  std::shared_ptr<const std::vector<int64_t>> partition_offsets;
  // Each row's context length, for counting a sliding layer's visible work.
  std::shared_ptr<const std::vector<int>> lengths;

  bool operator==(const GqaDecodeLengthPlan& other) const {
    return num_requests == other.num_requests && max_length == other.max_length &&
        full_partitions == other.full_partitions &&
        same(partition_offsets, other.partition_offsets) &&
        same(lengths, other.lengths);
  }

 private:
  template <typename T>
  static bool same(const std::shared_ptr<const std::vector<T>>& a,
                   const std::shared_ptr<const std::vector<T>>& b) {
    return a == b || (a && b && *a == *b);
  }
};

extern std::atomic<PagedDispatch> g_last_dispatch;
extern std::atomic<PagedFallbackReason> g_last_fallback_reason;
extern std::atomic<int> g_last_gqa_partition;
extern std::atomic<int> g_last_gqa_partitions;
extern std::atomic<int> g_last_gqa_requests;
extern std::atomic<bool> g_dispatch_diagnostics_enabled;
extern std::atomic<int> g_last_nax_split;
extern std::atomic<int> g_last_nax_heads_per_tg;
extern bool nax_lib_ready_;
extern bool nax_enabled_;
template <typename Lengths>
static GqaDecodeLengthPlan gqa_decode_length_plan(const Lengths& context_lens) {
  GqaDecodeLengthPlan plan;
  auto lengths = std::make_shared<std::vector<int>>();
  lengths->reserve(context_lens.size());
  auto offsets = context_lens.size() > 1
      ? std::make_shared<std::vector<int64_t>>() : nullptr;
  if (offsets) {
    offsets->reserve(context_lens.size() + 1);
    offsets->push_back(0);
  }
  for (int length : context_lens) {
    if (length <= 0) return {};
    ++plan.num_requests;
    plan.max_length = std::max(plan.max_length, length);
    plan.full_partitions += length / kGqaPartitionSize;
    lengths->push_back(length);
    if (offsets) {
      offsets->push_back(offsets->back() +
          (int64_t(length) + kGqaPartitionSize - 1) / kGqaPartitionSize);
    }
  }
  if (plan.num_requests > 0) {
    plan.partition_offsets = std::move(offsets);
    plan.lengths = std::move(lengths);
  }
  return plan;
}

// A launch past the pipeline's thread limit writes nothing, so refuse it.
inline void check_threadgroup_size(
    const MTL::ComputePipelineState* kernel, int threads,
    const std::string& name) {
  const auto limit = kernel->maxTotalThreadsPerThreadgroup();
  if (static_cast<NS::UInteger>(threads) > limit) {
    throw std::runtime_error(
        name + " needs " + std::to_string(threads) +
        " threads per threadgroup, but its pipeline allows " +
        std::to_string(limit));
  }
}

void record_paged_dispatch(
    PagedDispatch family, int gqa_partition = 0, int gqa_requests = 0,
    int nax_heads_per_tg = 0,
    PagedFallbackReason fallback_reason = PagedFallbackReason::None,
    int gqa_partitions = 0);
void validate_window_seqlen_q(
    const array& query, const array& cu_seqlens_q, int window_seqlen_q);
void validate_gqa_length_plan(
    const GqaDecodeLengthPlan& plan, const array& query, const array& seq_lens,
    const array& cu_seqlens_q, int max_seq_len, int num_decode_requests,
    int num_decode_tokens, int max_decode_context_len);
bool gqa_scratch_fits(
    int requests, int heads, int64_t partitions, int head_size, size_t item_size,
    const std::vector<int64_t>* offsets = nullptr);
std::shared_ptr<const std::vector<int64_t>> gqa_compact_offsets(
    const GqaDecodeLengthPlan& plan, int partition_size, int64_t max_partitions);
array make_paged_attention_temp(
    metal::CommandEncoder& enc, Shape shape, Dtype dtype);
bool gqa_decode_geometry_supported(int num_heads, int num_kv_heads,
                                   int head_size, int block_size);
bool gqa_decode_kernel_supported(int num_heads, int num_kv_heads,
                                 int head_size, int block_size);
std::string gqa_decode_kernel_name(
    const std::string& dtype, int head_size, int block_size);
int gqa_decode_plan_for_lengths(
    int num_heads, int num_kv_heads, int head_size,
    const GqaDecodeLengthPlan& plan, int gpu_cores, int block_size,
    int max_seq_len = 0, int sliding_window = -1);
void init_library_path(const std::string& name, const std::string& path);
void init_nax_library_path(const std::string& path);
std::string dtype_to_metal(Dtype dt);
array paged_attention_primitive_fn(
    const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    int window_seqlen_q = 1,
    const array* sinks = nullptr,
    const array* mm_prefix_ranges = nullptr,
    int num_decode_requests = -1,
    int num_decode_tokens = 0,
    int max_decode_context_len = 0, bool gqa_disabled = false,
    bool force_gqa = false,
    const std::optional<GqaDecodeLengthPlan>& gqa_length_plan = std::nullopt,
    int nax_split_hint = -1, int nax_prefill_split_hint = -1,
    int forced_gqa_partition_size = 0,
    const array* relative_bias = nullptr,
    bool block_anchored_window = false);
array turboquant_paged_attention_primitive_fn(
    const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache, const array& v_centroids,
    const std::string& quant_type, int v_bits = 3,
    int window_seqlen_q = 1,
    const array* sinks = nullptr,
    const array* mm_prefix_ranges = nullptr,
    int num_decode_requests = -1,
    int num_decode_tokens = 0,
    int max_decode_context_len = 0,
    const std::optional<GqaDecodeLengthPlan>& gqa_length_plan = std::nullopt,
    int forced_partition_size = 0);
std::tuple<array, array, array, array, array> tq_encode_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache,
    const array& slot_mapping, const array& v_centroids,
    int v_bits, int k_bits, bool k_signed);
std::tuple<array, array> reshape_and_cache_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& slot_mapping);
std::tuple<array, array> gdn_conv1d_update_primitive_fn(
    const array& x, const array& pool, const array& weight, const array& slots);
array gdn_state_scatter_primitive_fn(
    const array& pool, const array& src, const array& dst_ids,
    bool zero = false, bool paged = false);
std::tuple<array, array> inkling_short_conv_primitive_fn(
    const array& x, const array& cache, const array& weight,
    const array& cu_seqlens, const array& history_slots,
    const array& slot_mapping, float divisor,
    const array* dynamic_weight = nullptr,
    const array* residual = nullptr,
    bool output_f32 = false, int num_heads = 0);
array mla_paged_attention_primitive_fn(
    const array& q_nope,
    const array& q_pe,
    const array& latent_cache,
    const array& block_tables,
    const array& context_lens,
    int block_size,
    float scale,
    int max_seq_len,
    int64_t total_ctx_tokens = 0,
    bool head_major_out = false,
    int num_kv_splits_override = 0);

array gumbel_sample_primitive_fn(
    const array& logits, const array& seeds, const array& positions,
    const array& temperatures, const std::optional<array>& token_ids);

array sampling_filter_primitive_fn(
    const array& logits, const array& temperatures, const array& top_k,
    const array& top_p, const array& min_p);
