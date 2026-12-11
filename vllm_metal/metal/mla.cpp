// SPDX-License-Identifier: Apache-2.0
// MLA paged attention validation, analytical Split-KV planning, and dispatch.
#include "ops_internal.h"
#include <cmath>
#include <limits>

// MLA dispatchers pick a single Metal specialization from one tensor's
// dtype (q_nope) but the kernel template binds the same `T` to every
// fp16/bf16 buffer (q_nope, q_pe, latent_cache, out). Validate up front so
// mismatched dtypes never silently reinterpret bytes.
static void mla_validate_t_dtypes(
    const char* dispatcher_name,
    std::initializer_list<std::pair<const char*, const array*>> tensors) {
  if (tensors.size() == 0) return;
  Dtype expected = tensors.begin()->second->dtype();
  if (expected != float16 && expected != bfloat16) {
    throw std::runtime_error(
        std::string(dispatcher_name) +
        ": T buffers must be fp16 or bf16; got " +
        dtype_to_metal(expected) + " on " + tensors.begin()->first);
  }
  for (const auto& [name, arr] : tensors) {
    if (arr->dtype() != expected) {
      throw std::runtime_error(
          std::string(dispatcher_name) +
          ": all T buffers must share the same dtype; got " +
          dtype_to_metal(expected) + " on " + tensors.begin()->first +
          " but " + dtype_to_metal(arr->dtype()) + " on " + name);
    }
  }
}

// ---------------------------------------------------------------------------
// MLA paged attention (RFC #360)
// ---------------------------------------------------------------------------
//
// Standard MSL simdgroup_matrix 8x8 MMA tier (Pre-M5 Apple7-Apple9, and fallback
// on M5 until a dedicated NAX MLA shader is validated on M5 hardware).

// Instantiated Pre-M5 MLA specialization space — one row per distinct shape
// declared by instantiate_mla in kernels_v2/mla.metal. Both the dispatch gate
// below and tests/test_block_size_translation.py read this table:
//   {kv_lora_rank, qk_rope_head_dim, block_size, block_h, tile_kv, d_split}
// Each row serves every head count H >= 1 (including odd H).
struct MlaKernelSpec {
  int kv_lora_rank;
  int qk_rope_head_dim;
  int block_size;
  int block_h;
  int tile_kv;
  int d_split;
};
static constexpr MlaKernelSpec kMlaKernelSpecs[] = {
    {512, 64, 16, 16, 8, 4},
    {512, 64, 32, 16, 8, 4},
};

// Cached pipeline staticThreadgroupMemoryLength() per (spec, dtype). Static
// shmem in mla.metal is invariant to mla_use_splits / mla_aligned_vec; the
// first cold dispatch for a specialization populates this cache (and may fetch
// the other split variant after planning), while steady-state dispatches do a
// single get_kernel lookup.
static std::array<std::atomic<size_t>, 2 * std::size(kMlaKernelSpecs)>
    g_mla_static_shmem_bytes{};

static constexpr int kMlaTargetSgsPerCore = 16;             // 512 threads/core
static constexpr int kMlaMinSplitLen = 32;                  // max MLA block_size
static constexpr int kMlaSplitAlign = 16;                   // min MLA block_size
static constexpr int64_t kMlaMaxScratchBytes = 128LL << 20; // 128 MiB cap

static const MlaKernelSpec& select_mla_kernel_spec(
    int kv_lora_rank, int qk_rope_head_dim, int block_size) {
  for (const auto& candidate : kMlaKernelSpecs) {
    if (candidate.kv_lora_rank == kv_lora_rank &&
        candidate.qk_rope_head_dim == qk_rope_head_dim &&
        candidate.block_size == block_size) {
      return candidate;
    }
  }
  throw std::runtime_error(
      "MLA kernel: no instantiation for kv_lora_rank=" +
      std::to_string(kv_lora_rank) + " qk_rope_head_dim=" +
      std::to_string(qk_rope_head_dim) + " block_size=" +
      std::to_string(block_size));
}

// Analytical hardware-agnostic Split-KV planner (zero chip/batch tables, zero
// GPU->CPU readbacks):
//   - Nonempty S == 1 writes strided `out` directly (zero scratch, no Stage 2);
//     nonempty S > 1 runs Stage 1 + Stage 2 in the same kv_cache_command_encoder;
//     max_seq_len == 0 short-circuits to Stage 2 zero-fill on the stream encoder.
//   - Effective batch size B_eff = clamp(sum(L_i) / max(L_i), 1, num_seqs)
//     discounts short requests beside a long straggler.
//   - Occupancy estimate caps TGs/core by both simdgroup target and
//     device maxThreadgroupMemoryLength / pipeline staticThreadgroupMemoryLength.
//   - Scratch is capped at 128 MiB (cf. vLLM cutlass_mla.py workspace cap).
MlaSplitPlan compute_mla_num_kv_splits(
    int gpu_cores,
    int sgs_per_tg,
    size_t static_shmem_bytes,
    size_t max_shmem_bytes,
    int max_seq_len,
    int64_t total_ctx_tokens,
    int per_seq_head_blocks,
    int num_seqs,
    int num_heads,
    int kv_lora_rank,
    int num_kv_splits_override) {
  auto aligned_split_len = [&](int splits) -> int {
    const int64_t raw = (max_seq_len > 0)
        ? std::max<int64_t>(
              (int64_t(max_seq_len) + splits - 1) / splits, kMlaMinSplitLen)
        : kMlaMinSplitLen;
    const int64_t aligned =
        ((raw + kMlaSplitAlign - 1) / kMlaSplitAlign) * kMlaSplitAlign;
    if (aligned > std::numeric_limits<int>::max()) {
      throw std::runtime_error("MLA kernel: split_len exceeds int32 range");
    }
    return static_cast<int>(aligned);
  };

  if (num_kv_splits_override > 0) {
    const int s = num_kv_splits_override;
    return {s, s > 1 ? aligned_split_len(s) : std::max(0, max_seq_len)};
  }
  if (num_seqs <= 0 || per_seq_head_blocks <= 0 ||
      max_seq_len <= kMlaMinSplitLen || gpu_cores <= 0 || num_heads <= 0 ||
      kv_lora_rank <= 0) {
    return {1, std::max(0, max_seq_len)};
  }

  const int64_t eff_total_ctx = total_ctx_tokens > 0
      ? total_ctx_tokens
      : int64_t(num_seqs) * max_seq_len;
  const double b_eff = std::clamp(
      double(eff_total_ctx) / double(max_seq_len), 1.0, double(num_seqs));
  const double base_tgs = std::max(1.0, b_eff * double(per_seq_head_blocks));

  int64_t tgs_per_core =
      std::max<int64_t>(1, kMlaTargetSgsPerCore / std::max(1, sgs_per_tg));
  if (static_shmem_bytes > 0 && max_shmem_bytes > 0) {
    const size_t shmem_tgs =
        std::max<size_t>(1, max_shmem_bytes / static_shmem_bytes);
    tgs_per_core = std::min<int64_t>(
        tgs_per_core,
        static_cast<int64_t>(std::min<size_t>(
            shmem_tgs,
            static_cast<size_t>(std::numeric_limits<int64_t>::max()))));
  }
  const int64_t slots = int64_t(gpu_cores) * tgs_per_core;

  const int work_splits = std::max(1, max_seq_len / kMlaMinSplitLen);
  const __int128 bytes_per_split =
      __int128(num_seqs) * num_heads * (int64_t(kv_lora_rank) * 4 + 4);
  const int mem_splits = bytes_per_split <= 0
      ? 1
      : static_cast<int>(std::clamp<__int128>(
            __int128(kMlaMaxScratchBytes) / bytes_per_split,
            1,
            std::numeric_limits<int>::max()));
  const int max_splits = std::min(work_splits, mem_splits);

  const int occ_splits = (base_tgs < double(slots))
      ? std::max(1, int(double(slots) / base_tgs))
      : 1;
  const int s = std::min(occ_splits, max_splits);
  if (s <= 1) {
    return {1, max_seq_len};
  }

  // Tighten S so kMlaSplitAlign never allocates empty trailing splits.
  const int per = aligned_split_len(s);
  const int actual_s =
      std::max(1, static_cast<int>((int64_t(max_seq_len) + per - 1) / per));
  return {actual_s, per};
}

static void validate_strided_q(const char* name, const array& q) {
  const int64_t s0 = q.strides(0);
  const int64_t s1 = q.strides(1);
  const int64_t s2 = q.strides(2);
  if (s2 != 1 || s0 < 0 || s1 < 0) {
    throw std::runtime_error(
        std::string("MLA kernel: ") + name +
        " must have contiguous inner dimension (stride(-1) == 1) and "
        "non-negative strides");
  }
  const int64_t d0 = q.shape(0);
  const int64_t d1 = q.shape(1);
  const int64_t d2 = q.shape(2);
  if (d0 > 0 && d1 > 0 && d2 > 0) {
    const __int128 max_elem =
        __int128(d0 - 1) * s0 + __int128(d1 - 1) * s1 + __int128(d2);
    const __int128 span_bytes = max_elem * static_cast<int64_t>(q.itemsize());
    const int64_t off = q.offset();
    const size_t buf_bytes = q.buffer_size();
    if (off < 0 || max_elem > std::numeric_limits<int64_t>::max() ||
        __int128(off) + span_bytes > __int128(buf_bytes)) {
      throw std::runtime_error(
          std::string("MLA kernel: strided ") + name +
          " backing span exceeds buffer size");
    }
  }
}

static bool validate_strided_latent_cache(
    const array& latent_cache, int block_size, int latent_dim) {
  const int64_t num_blocks = latent_cache.shape(0);
  const int64_t s0 = latent_cache.strides(0);
  const int64_t s1 = latent_cache.strides(1);
  const int64_t s2 = latent_cache.strides(2);
  if (s2 != 1) {
    throw std::runtime_error(
        "MLA kernel: latent_cache must have contiguous inner dimension "
        "(stride(2) == 1)");
  }
  if (s1 < latent_dim) {
    throw std::runtime_error(
        "MLA kernel: latent_cache token stride (" + std::to_string(s1) +
        ") must be >= latent_dim (" + std::to_string(latent_dim) + ")");
  }
  const __int128 min_page_stride =
      __int128(block_size - 1) * s1 + __int128(latent_dim);
  if (num_blocks > 1 && __int128(s0) < min_page_stride) {
    throw std::runtime_error(
        "MLA kernel: latent_cache page stride (" + std::to_string(s0) +
        ") overlaps adjacent blocks");
  }
  const int64_t item_bytes = static_cast<int64_t>(latent_cache.itemsize());
  if (num_blocks > 0 && block_size > 0 && latent_dim > 0) {
    const __int128 max_elem =
        __int128(num_blocks - 1) * s0 + min_page_stride;
    const __int128 span_bytes = max_elem * item_bytes;
    const int64_t off = latent_cache.offset();
    const size_t buf_bytes = latent_cache.buffer_size();
    if (off < 0 || max_elem > std::numeric_limits<int64_t>::max() ||
        (buf_bytes > 0 && __int128(off) + span_bytes > __int128(buf_bytes))) {
      throw std::runtime_error(
          "MLA kernel: strided latent_cache backing span exceeds buffer size");
    }
  }
  const uintptr_t base_addr =
      reinterpret_cast<uintptr_t>(latent_cache.data<char>());
  const uint64_t item_u = static_cast<uint64_t>(item_bytes);
  return (base_addr % 16 == 0) &&
         ((static_cast<uint64_t>(s1) * item_u) % 16 == 0) &&
         (num_blocks <= 1 ||
          ((static_cast<uint64_t>(s0) * item_u) % 16 == 0));
}

static void dispatch_mla_paged_attention(
    array& out,
    const array& q_nope,
    const array& q_pe,
    const array& latent_cache,
    const array& block_tables,
    const array& context_lens,
    int block_size,
    float scale,
    int max_seq_len,
    int64_t total_ctx_tokens,
    bool head_major_out,
    int num_kv_splits_override,
    Stream s) {
  auto& d = metal::device(s.device);

  const int num_seqs = static_cast<int>(q_nope.shape(0));
  const int num_heads = static_cast<int>(q_nope.shape(1));
  const int kv_lora_rank = static_cast<int>(q_nope.shape(2));
  const int qk_rope_head_dim = static_cast<int>(q_pe.shape(2));
  const int max_num_blocks_per_seq = static_cast<int>(block_tables.shape(1));

  // Always validate dtypes and kernel instantiation even on empty batches.
  mla_validate_t_dtypes("MLA kernel", {
      {"q_nope", &q_nope},
      {"q_pe", &q_pe},
      {"latent_cache", &latent_cache},
      {"out", &out},
  });
  const auto& spec =
      select_mla_kernel_spec(kv_lora_rank, qk_rope_head_dim, block_size);

  if (num_seqs == 0) {
    return;
  }

  validate_strided_q("q_nope", q_nope);
  validate_strided_q("q_pe", q_pe);
  const bool aligned_vec = validate_strided_latent_cache(
      latent_cache, block_size, kv_lora_rank + qk_rope_head_dim);
  const std::string dt = dtype_to_metal(q_nope.dtype());
  const int64_t stride_o_tok = head_major_out
      ? int64_t(kv_lora_rank)
      : int64_t(num_heads) * kv_lora_rank;
  const int64_t stride_o_head = head_major_out
      ? int64_t(num_seqs) * kv_lora_rank
      : int64_t(kv_lora_rank);
  const int32_t num_heads_i = static_cast<int32_t>(num_heads);
  auto* lib = d.get_library("paged_mla_kern");

  if (max_seq_len == 0) {
    if (num_kv_splits_override > 1) {
      const __int128 scratch_bytes =
          __int128(num_seqs) * num_heads * num_kv_splits_override *
          (int64_t(kv_lora_rank) * 4 + 4);
      if (scratch_bytes > kMlaMaxScratchBytes) {
        throw std::runtime_error(
            "MLA kernel: split-KV scratch exceeds 128 MiB cap");
      }
    }
    // Short-circuit empty-context dispatches without binding latent_cache or
    // block_tables (which may have 0 bytes / null MTL::Buffer when empty).
    // Stage 2 with max_seq_len == 0 computes num_active == 0, never reads
    // mid_out/mid_lse, and zero-fills `out` on GPU stream `s`.
    const std::string s2_name =
        "paged_mla_reduce_" + dt + "_kvr" + std::to_string(spec.kv_lora_rank);
    auto* s2_kernel = d.get_kernel(s2_name, lib, s2_name);
    array dummy(Shape{4}, float32, nullptr, std::vector<array>{});
    dummy.set_data(allocator::malloc(dummy.nbytes()));
    auto& enc = metal::get_command_encoder(s);
    enc.add_temporary(dummy);
    enc.set_compute_pipeline_state(s2_kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(dummy, 1);
    enc.set_input_array(dummy, 2);
    enc.set_input_array(context_lens, 3);
    const int32_t zero_i = 0;
    const int32_t one_i = 1;
    enc.set_bytes(num_heads_i, 4);
    enc.set_bytes(zero_i, 5);
    enc.set_bytes(one_i, 6);
    enc.set_bytes(one_i, 7);
    enc.set_bytes(stride_o_tok, 8);
    enc.set_bytes(stride_o_head, 9);
    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, num_seqs, 1),
        MTL::Size::Make(128, 1, 1));
    return;
  }

  const int sgs_per_tg = (spec.block_h / 8) * spec.d_split;
  const int threads_x = sgs_per_tg * 32;
  const int per_seq_rb =
      static_cast<int>((int64_t(num_heads) + spec.block_h - 1) / spec.block_h);

  const std::string s1_name =
      "paged_mla_attention_" + dt +
      "_kvr" + std::to_string(spec.kv_lora_rank) +
      "_pe" + std::to_string(spec.qk_rope_head_dim) +
      "_bs" + std::to_string(spec.block_size) +
      "_bh" + std::to_string(spec.block_h) +
      "_tk" + std::to_string(spec.tile_kv) +
      "_ds" + std::to_string(spec.d_split);

  auto get_s1_kernel = [&](bool use_sp) {
    const std::string s1_hash =
        s1_name +
        "_sp" + (use_sp ? "1" : "0") +
        "_av" + (aligned_vec ? "1" : "0");
    return d.get_kernel(
        s1_name,
        lib,
        s1_hash,
        {{&use_sp, MTL::DataType::DataTypeBool, NS::UInteger(10)},
         {&aligned_vec, MTL::DataType::DataTypeBool, NS::UInteger(11)}});
  };

  // Query real static threadgroup memory once per (dtype, block_size) so the
  // planner's shmem occupancy estimate (maxThreadgroupMemoryLength /
  // staticThreadgroupMemoryLength) reflects the compiled kernel on every Apple
  // GPU. The first cold call may probe the other split variant; steady-state
  // dispatches perform a single get_kernel lookup.
  const size_t shmem_cache_idx =
      static_cast<size_t>(&spec - kMlaKernelSpecs) * 2 +
      (q_nope.dtype() == bfloat16 ? 1 : 0);
  size_t static_shmem =
      g_mla_static_shmem_bytes[shmem_cache_idx].load(std::memory_order_relaxed);
  MTL::ComputePipelineState* s1_kernel = nullptr;
  bool probed_splits = false;
  if (static_shmem == 0) {
    probed_splits =
        (num_kv_splits_override > 1) ||
        (num_kv_splits_override == 0 && max_seq_len > kMlaMinSplitLen);
    s1_kernel = get_s1_kernel(probed_splits);
    static_shmem =
        static_cast<size_t>(s1_kernel->staticThreadgroupMemoryLength());
    g_mla_static_shmem_bytes[shmem_cache_idx].store(
        static_shmem, std::memory_order_relaxed);
  }

  const MlaSplitPlan split_plan = compute_mla_num_kv_splits(
      gpu_core_count(),
      sgs_per_tg,
      static_shmem,
      static_cast<size_t>(d.mtl_device()->maxThreadgroupMemoryLength()),
      max_seq_len,
      total_ctx_tokens,
      per_seq_rb,
      num_seqs,
      num_heads,
      kv_lora_rank,
      num_kv_splits_override);
  const bool use_splits = split_plan.num_kv_splits > 1;
  if (use_splits &&
      (split_plan.split_len <= 0 || split_plan.split_len % spec.tile_kv != 0)) {
    throw std::runtime_error(
        "MLA kernel: split_len must be a positive multiple of TILE_KV");
  }
  if (!s1_kernel || use_splits != probed_splits) {
    s1_kernel = get_s1_kernel(use_splits);
  }
  if (static_cast<int>(s1_kernel->maxTotalThreadsPerThreadgroup()) < threads_x) {
    throw std::runtime_error(
        "MLA kernel: threadgroup size (" + std::to_string(threads_x) +
        ") exceeds pipeline maxTotalThreadsPerThreadgroup (" +
        std::to_string(s1_kernel->maxTotalThreadsPerThreadgroup()) + ")");
  }

  const int64_t stride_page = latent_cache.strides(0);
  const int64_t stride_token = latent_cache.strides(1);
  const int64_t stride_qn_tok = q_nope.strides(0);
  const int64_t stride_qn_head = q_nope.strides(1);
  const int64_t stride_qp_tok = q_pe.strides(0);
  const int64_t stride_qp_head = q_pe.strides(1);

  const int32_t max_blocks_i = static_cast<int32_t>(max_num_blocks_per_seq);
  const int32_t max_seq_len_i = static_cast<int32_t>(max_seq_len);
  const int32_t num_splits_i = static_cast<int32_t>(split_plan.num_kv_splits);
  const int32_t split_len_i = static_cast<int32_t>(split_plan.split_len);

  auto& enc = kv_cache_command_encoder(s);
  enc.set_compute_pipeline_state(s1_kernel);

  std::optional<array> mid_out;
  std::optional<array> mid_lse;
  if (!use_splits) {
    enc.set_output_array(out, 0);
  } else {
    // Keep scratch alive until the command buffer finishes; MLX inserts the
    // intra-encoder barrier between Stage 1 (set_output_array) and Stage 2
    // (set_input_array) automatically (cf. paged_attention.cpp). Enforce the
    // 128 MiB scratch cap here as well so test-only num_kv_splits overrides
    // cannot allocate unbounded temporary buffers.
    const __int128 scratch_bytes =
        __int128(num_seqs) * num_heads * split_plan.num_kv_splits *
        (int64_t(kv_lora_rank) * 4 + 4);
    if (scratch_bytes > kMlaMaxScratchBytes) {
      throw std::runtime_error(
          "MLA kernel: split-KV scratch exceeds 128 MiB cap");
    }
    mid_out.emplace(
        Shape{num_seqs, num_heads, split_plan.num_kv_splits, kv_lora_rank},
        float32,
        nullptr,
        std::vector<array>{});
    mid_out->set_data(allocator::malloc(mid_out->nbytes()));
    enc.add_temporary(*mid_out);

    mid_lse.emplace(
        Shape{num_seqs, num_heads, split_plan.num_kv_splits},
        float32,
        nullptr,
        std::vector<array>{});
    mid_lse->set_data(allocator::malloc(mid_lse->nbytes()));
    enc.add_temporary(*mid_lse);

    enc.set_output_array(*mid_out, 1);
    enc.set_output_array(*mid_lse, 2);
  }

  enc.set_input_array(q_nope, 3);
  enc.set_input_array(q_pe, 4);
  enc.set_input_array(latent_cache, 5);
  enc.set_input_array(block_tables, 6);
  enc.set_input_array(context_lens, 7);

  enc.set_bytes(num_heads_i, 8);
  enc.set_bytes(max_blocks_i, 9);
  enc.set_bytes(max_seq_len_i, 10);
  enc.set_bytes(num_splits_i, 11);
  enc.set_bytes(split_len_i, 12);
  enc.set_bytes(scale, 13);
  enc.set_bytes(stride_page, 14);
  enc.set_bytes(stride_token, 15);
  enc.set_bytes(stride_qn_tok, 16);
  enc.set_bytes(stride_qn_head, 17);
  enc.set_bytes(stride_qp_tok, 18);
  enc.set_bytes(stride_qp_head, 19);
  enc.set_bytes(stride_o_tok, 20);
  enc.set_bytes(stride_o_head, 21);

  enc.dispatch_threadgroups(
      MTL::Size::Make(per_seq_rb, split_plan.num_kv_splits, num_seqs),
      MTL::Size::Make(threads_x, 1, 1));

  if (use_splits) {
    const std::string s2_name =
        "paged_mla_reduce_" + dt + "_kvr" + std::to_string(spec.kv_lora_rank);
    auto* s2_kernel = d.get_kernel(s2_name, lib, s2_name);

    enc.set_compute_pipeline_state(s2_kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(*mid_out, 1);
    enc.set_input_array(*mid_lse, 2);
    enc.set_input_array(context_lens, 3);
    enc.set_bytes(num_heads_i, 4);
    enc.set_bytes(max_seq_len_i, 5);
    enc.set_bytes(num_splits_i, 6);
    enc.set_bytes(split_len_i, 7);
    enc.set_bytes(stride_o_tok, 8);
    enc.set_bytes(stride_o_head, 9);

    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, num_seqs, 1),
        MTL::Size::Make(128, 1, 1));
  }
}

class MlaPagedAttentionPrimitive : public UnaryPrimitive {
 public:
  MlaPagedAttentionPrimitive(
      Stream stream,
      int block_size,
      float scale,
      int max_seq_len,
      int64_t total_ctx_tokens,
      bool head_major_out,
      int num_kv_splits_override)
      : UnaryPrimitive(stream),
        block_size_(block_size),
        scale_(scale),
        max_seq_len_(max_seq_len),
        total_ctx_tokens_(total_ctx_tokens),
        head_major_out_(head_major_out),
        num_kv_splits_override_(num_kv_splits_override) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("MlaPagedAttentionPrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    dispatch_mla_paged_attention(
        out,
        inputs[0], inputs[1], inputs[2],
        inputs[3], inputs[4],
        block_size_,
        scale_,
        max_seq_len_,
        total_ctx_tokens_,
        head_major_out_,
        num_kv_splits_override_,
        stream());
  }

  const char* name() const override { return "MlaPagedAttention"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const MlaPagedAttentionPrimitive*>(&other);
    return rhs &&
           rhs->block_size_ == block_size_ &&
           rhs->scale_ == scale_ &&
           rhs->max_seq_len_ == max_seq_len_ &&
           rhs->total_ctx_tokens_ == total_ctx_tokens_ &&
           rhs->head_major_out_ == head_major_out_ &&
           rhs->num_kv_splits_override_ == num_kv_splits_override_;
  }

 private:
  int block_size_;
  float scale_;
  int max_seq_len_;
  int64_t total_ctx_tokens_;
  bool head_major_out_;
  int num_kv_splits_override_;
};

array mla_paged_attention_primitive_fn(
    const array& q_nope,
    const array& q_pe,
    const array& latent_cache,
    const array& block_tables,
    const array& context_lens,
    int block_size,
    float scale,
    int max_seq_len,
    int64_t total_ctx_tokens,
    bool head_major_out,
    int num_kv_splits_override) {
  if (q_nope.ndim() != 3 || q_pe.ndim() != 3 || latent_cache.ndim() != 3 ||
      block_tables.ndim() != 2 || context_lens.ndim() != 1) {
    throw std::runtime_error(
        "MLA kernel: unexpected tensor rank (expected 3D q_nope/q_pe/"
        "latent_cache, 2D block_tables, 1D context_lens)");
  }
  if (num_kv_splits_override < 0) {
    throw std::runtime_error(
        "MLA kernel: num_kv_splits must be >= 0 (0 = analytical planner)");
  }
  if (max_seq_len < 0) {
    throw std::runtime_error("MLA kernel: max_seq_len must be >= 0");
  }
  const int64_t num_seqs = q_nope.shape(0);
  const int64_t num_heads = q_nope.shape(1);
  const int64_t kv_lora_rank = q_nope.shape(2);
  const int64_t qk_rope_head_dim = q_pe.shape(2);
  if (num_heads <= 0 || num_seqs < 0 ||
      q_pe.shape(0) != num_seqs || q_pe.shape(1) != num_heads ||
      latent_cache.shape(1) != block_size ||
      latent_cache.shape(2) != kv_lora_rank + qk_rope_head_dim ||
      block_tables.shape(0) != num_seqs ||
      context_lens.shape(0) != num_seqs) {
    throw std::runtime_error(
        "MLA kernel: decode inputs must agree on batch size (q_len == 1), "
        "heads, block_size, and latent dimensions");
  }
  if ((block_tables.dtype() != int32 && block_tables.dtype() != uint32) ||
      (context_lens.dtype() != uint32 && context_lens.dtype() != int32)) {
    throw std::runtime_error(
        "MLA kernel: metadata buffers must be int32/uint32 block_tables and "
        "context_lens");
  }
  if (max_seq_len >
      static_cast<int64_t>(block_tables.shape(1)) * block_size) {
    throw std::runtime_error(
        "MLA kernel: max_seq_len (" + std::to_string(max_seq_len) +
        ") exceeds block_tables capacity (" +
        std::to_string(block_tables.shape(1)) + " * " +
        std::to_string(block_size) + ")");
  }
  if (max_seq_len > 0 && latent_cache.shape(0) <= 0) {
    throw std::runtime_error(
        "MLA kernel: latent_cache must have at least one block when "
        "max_seq_len > 0");
  }

  Shape out_shape = head_major_out
      ? Shape{static_cast<int>(num_heads),
              static_cast<int>(num_seqs),
              static_cast<int>(kv_lora_rank)}
      : q_nope.shape();

  // Keep q_nope, q_pe, and latent_cache uncopied (strides and backing spans
  // validated in eval_gpu once inputs are materialized). Normalize signed
  // int32 context_lens lazily to non-negative uint32 so the shader clamps in
  // strictly unsigned arithmetic (zero extra ops on the uint32 hot path).
  array ctx_lens_u32 = (context_lens.dtype() == int32)
      ? astype(maximum(context_lens, array(0, int32)), uint32)
      : context_lens;
  std::vector<array> inputs = {
      q_nope,
      q_pe,
      latent_cache,
      contiguous(block_tables),
      contiguous(ctx_lens_u32),
  };

  auto prim = std::make_shared<MlaPagedAttentionPrimitive>(
      default_stream(Device::gpu),
      block_size,
      scale,
      max_seq_len,
      total_ctx_tokens,
      head_major_out,
      num_kv_splits_override);
  return array(
      std::move(out_shape), q_nope.dtype(), std::move(prim), std::move(inputs));
}
