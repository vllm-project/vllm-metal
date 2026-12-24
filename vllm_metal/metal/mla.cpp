// SPDX-License-Identifier: Apache-2.0
// MLA paged attention validation, analytical Split-KV planning, and dispatch.
#include "ops_internal.h"

// Validate that all T buffers share fp16 or bf16.
static void mla_validate_t_dtypes(
    const char* name,
    std::initializer_list<std::pair<const char*, const array*>> tensors) {
  Dtype expected = tensors.begin()->second->dtype();
  if (expected != float16 && expected != bfloat16) {
    throw std::runtime_error(
        std::string(name) + ": T buffers must be fp16 or bf16");
  }
  for (const auto& [tname, arr] : tensors) {
    if (arr->dtype() != expected) {
      throw std::runtime_error(
          std::string(name) + ": all T buffers must share the same dtype; "
          "mismatch on " + tname);
    }
  }
}

// One SIMD-group matrix kernel per dtype. Page size is a Metal function
// constant so the cache keeps the scheduler's physical page boundaries.
static constexpr int kMlaRank = 512;
static constexpr int kMlaRopeDim = 64;
static constexpr int kMlaBlockH = 16;
static constexpr int kMlaTileKV = 8;
static constexpr int kMlaDSplit = 4;
static constexpr int kMlaTargetSgsPerCore = 16;
static constexpr int kMlaMinSplitLen = 4 * kMlaTileKV;
static constexpr int kMlaSplitAlign = 2 * kMlaTileKV;
static constexpr int64_t kMlaMaxScratchBytes = 128LL << 20;

struct MlaSplitPlan {
  int num_kv_splits;
  int split_len;
};

// Analytical hardware-agnostic Split-KV planner (zero GPU->CPU readbacks):
//   - S == 1 writes strided `out` directly (zero scratch, no Stage 2);
//     S > 1 runs Stage 1 + Stage 2 in the same kv_cache_command_encoder.
//   - B_eff = clamp(sum(L_i) / max(L_i), 1, num_tokens) discounts short requests
//     beside a long straggler.
//   - Scratch is capped at 128 MiB (cf. vLLM cutlass_mla.py).
static MlaSplitPlan compute_mla_num_kv_splits(
    int gpu_cores,
    int sgs_per_tg,
    size_t shmem_bytes,
    size_t max_shmem_bytes,
    int max_seq_len,
    int64_t total_ctx_tokens,
    int block_h,
    int num_tokens,
    int num_heads,
    int kv_lora_rank,
    int num_kv_splits_override) {
  auto align_split_len = [&](int splits) -> int {
    const int64_t raw = std::max<int64_t>(
        (int64_t(max_seq_len) + splits - 1) / splits, kMlaMinSplitLen);
    return static_cast<int>(
        ((raw + kMlaSplitAlign - 1) / kMlaSplitAlign) * kMlaSplitAlign);
  };

  if (num_kv_splits_override > 0) {
    return {
        num_kv_splits_override,
        num_kv_splits_override > 1 ? align_split_len(num_kv_splits_override)
                                   : max_seq_len};
  }
  if (max_seq_len <= kMlaMinSplitLen) {
    return {1, max_seq_len};
  }

  const int64_t eff_total_ctx = total_ctx_tokens > 0
      ? total_ctx_tokens
      : int64_t(num_tokens) * max_seq_len;
  const double b_eff = std::clamp(
      double(eff_total_ctx) / double(max_seq_len), 1.0, double(num_tokens));
  // Empty SIMD groups in a partial tile skip the matrix multiplies.
  // Count useful heads for the work estimate, but launch whole threadgroups.
  const double head_tiles = std::max(1.0, double(num_heads) / block_h);
  const double base_tgs = b_eff * head_tiles;

  int64_t tgs_per_core = std::max<int64_t>(1, kMlaTargetSgsPerCore / sgs_per_tg);
  if (shmem_bytes > 0 && max_shmem_bytes > 0) {
    tgs_per_core = std::min<int64_t>(
        tgs_per_core, std::max<size_t>(1, max_shmem_bytes / shmem_bytes));
  }
  const int64_t slots = int64_t(gpu_cores) * tgs_per_core;

  const int work_splits = std::max(1, max_seq_len / kMlaMinSplitLen);
  const int64_t bytes_per_split =
      int64_t(num_tokens) * num_heads * (int64_t(kv_lora_rank) * 4 + 4);
  const int mem_splits = static_cast<int>(
      std::max<int64_t>(1, kMlaMaxScratchBytes / bytes_per_split));
  const int occ_splits = (base_tgs < double(slots))
      ? std::max(1, int(double(slots) / base_tgs))
      : 1;
  const int s = std::min(occ_splits, std::min(work_splits, mem_splits));
  if (s <= 1) {
    return {1, max_seq_len};
  }

  // Tighten S so kMlaSplitAlign never allocates empty trailing splits.
  const int per = align_split_len(s);
  const int actual_s =
      std::max(1, static_cast<int>((int64_t(max_seq_len) + per - 1) / per));
  return {actual_s, per};
}

static void validate_strided_q(const char* name, const array& q) {
  if (q.strides(2) != 1 || q.strides(0) < 0 || q.strides(1) < 0) {
    throw std::runtime_error(
        std::string("MLA kernel: ") + name +
        " must have stride(-1) == 1 and non-negative strides");
  }
}

static bool validate_strided_latent_cache(
    const array& cache, int block_size, int latent_dim) {
  const int64_t num_blocks = cache.shape(0);
  const int64_t s0 = cache.strides(0);
  const int64_t s1 = cache.strides(1);
  if (cache.strides(2) != 1 || s1 < latent_dim) {
    throw std::runtime_error(
        "MLA kernel: latent_cache must have stride(2) == 1 and "
        "stride(1) >= latent_dim");
  }
  const int64_t min_page_stride = int64_t(block_size - 1) * s1 + latent_dim;
  if (num_blocks > 1 && s0 < min_page_stride) {
    throw std::runtime_error(
        "MLA kernel: latent_cache page stride overlaps adjacent blocks");
  }
  const size_t item = cache.itemsize();
  return (reinterpret_cast<uintptr_t>(cache.data<char>()) % 16 == 0) &&
         ((static_cast<size_t>(s1) * item) % 16 == 0) &&
         (num_blocks <= 1 || ((static_cast<size_t>(s0) * item) % 16 == 0));
}

static void dispatch_mla_paged_attention(
    array& out,
    const array& q_nope,
    const array& q_pe,
    const array& latent_cache,
    const array& block_tables,
    const array& context_lens,
    const array& cu_seqlens_q,
    float scale,
    int max_seq_len,
    int64_t total_ctx_tokens,
    bool head_major_out,
    int num_kv_splits_override,
    Stream s) {
  validate_strided_q("q_nope", q_nope);
  validate_strided_q("q_pe", q_pe);
  const int32_t block_size = latent_cache.shape(1);
  const bool aligned_vec = validate_strided_latent_cache(
      latent_cache, block_size, kMlaRank + kMlaRopeDim);

  auto& d = metal::device(s.device);
  const int num_tokens = static_cast<int>(q_nope.shape(0));
  // Zero skips the request lookup for a batch of single-token queries.
  const int32_t packed_requests =
      num_tokens == context_lens.shape(0) ? 0 : context_lens.shape(0);
  const int num_heads = static_cast<int>(q_nope.shape(1));
  const int kv_lora_rank = kMlaRank;
  const int max_num_blocks_per_seq = static_cast<int>(block_tables.shape(1));

  const int sgs_per_tg = (kMlaBlockH / 8) * kMlaDSplit;
  const int threads_x = sgs_per_tg * 32;
  const int head_tiles = (num_heads + kMlaBlockH - 1) / kMlaBlockH;
  // Matches K_smem[TILE_KV, LATENT_DIM + 8] (16-bit) + S_xchg[NUM_SG, TK, 32] (float2).
  const size_t shmem_bytes =
      size_t(kMlaTileKV) * (kv_lora_rank + kMlaRopeDim + 8) * 2 +
      size_t(sgs_per_tg) * (kMlaTileKV / 8) * 32 * 8;

  const MlaSplitPlan split_plan = compute_mla_num_kv_splits(
      gpu_core_count(),
      sgs_per_tg,
      shmem_bytes,
      static_cast<size_t>(d.mtl_device()->maxThreadgroupMemoryLength()),
      max_seq_len,
      total_ctx_tokens,
      kMlaBlockH,
      num_tokens,
      num_heads,
      kv_lora_rank,
      num_kv_splits_override);
  const bool use_splits = split_plan.num_kv_splits > 1;
  if (use_splits) {
    const int64_t bytes_per_split =
        int64_t(num_tokens) * num_heads * (int64_t(kv_lora_rank) * 4 + 4);
    if (split_plan.num_kv_splits > kMlaMaxScratchBytes / bytes_per_split) {
      throw std::runtime_error(
          "MLA kernel: split-KV scratch exceeds 128 MiB cap");
    }
  }

  const std::string dt = dtype_to_metal(q_nope.dtype());
  const std::string s1_name =
      "paged_mla_attention_" + dt +
      "_kvr" + std::to_string(kv_lora_rank) +
      "_pe" + std::to_string(kMlaRopeDim) +
      "_bh" + std::to_string(kMlaBlockH) +
      "_tk" + std::to_string(kMlaTileKV) +
      "_ds" + std::to_string(kMlaDSplit);
  const std::string s1_hash =
      s1_name + "_bs" + std::to_string(block_size) +
      "_sp" + (use_splits ? "1" : "0") +
      "_av" + (aligned_vec ? "1" : "0");

  auto* lib = d.get_library("paged_mla_kern");
  auto* s1_kernel = d.get_kernel(
      s1_name, lib, s1_hash,
      {{&use_splits, MTL::DataType::DataTypeBool, NS::UInteger(10)},
       {&aligned_vec, MTL::DataType::DataTypeBool, NS::UInteger(11)},
       {&block_size, MTL::DataType::DataTypeInt, NS::UInteger(12)}});
  check_threadgroup_size(s1_kernel, threads_x, s1_name);
  MTL::ComputePipelineState* s2_kernel = nullptr;
  if (use_splits) {
    const std::string s2_name =
        "paged_mla_reduce_" + dt + "_kvr" + std::to_string(kv_lora_rank);
    s2_kernel = d.get_kernel(s2_name, lib, s2_name);
    check_threadgroup_size(s2_kernel, 128, s2_name);
  }

  const int64_t stride_o_tok = head_major_out
      ? int64_t(kv_lora_rank)
      : int64_t(num_heads) * kv_lora_rank;
  const int64_t stride_o_head = head_major_out
      ? int64_t(num_tokens) * kv_lora_rank
      : int64_t(kv_lora_rank);
  const int32_t num_heads_i = static_cast<int32_t>(num_heads);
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
    mid_out = make_paged_attention_temp(
        enc, {num_tokens, num_heads, split_plan.num_kv_splits, kv_lora_rank},
        float32);
    mid_lse = make_paged_attention_temp(
        enc, {num_tokens, num_heads, split_plan.num_kv_splits}, float32);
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
  enc.set_bytes(int64_t(latent_cache.strides(0)), 14);
  enc.set_bytes(int64_t(latent_cache.strides(1)), 15);
  enc.set_bytes(int64_t(q_nope.strides(0)), 16);
  enc.set_bytes(int64_t(q_nope.strides(1)), 17);
  enc.set_bytes(int64_t(q_pe.strides(0)), 18);
  enc.set_bytes(int64_t(q_pe.strides(1)), 19);
  enc.set_bytes(stride_o_tok, 20);
  enc.set_bytes(stride_o_head, 21);
  enc.set_input_array(cu_seqlens_q, 22);
  enc.set_bytes(packed_requests, 23);

  enc.dispatch_threadgroups(
      MTL::Size::Make(head_tiles, split_plan.num_kv_splits, num_tokens),
      MTL::Size::Make(threads_x, 1, 1));

  if (use_splits) {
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
    enc.set_input_array(cu_seqlens_q, 10);
    enc.set_bytes(packed_requests, 11);
    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, num_tokens, 1),
        MTL::Size::Make(128, 1, 1));
  }
}

class MlaPagedAttentionPrimitive : public UnaryPrimitive {
 public:
  MlaPagedAttentionPrimitive(
      Stream stream,
      float scale,
      int max_seq_len,
      int64_t total_ctx_tokens,
      bool head_major_out,
      int num_kv_splits_override)
      : UnaryPrimitive(stream),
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
        inputs[3], inputs[4], inputs[5],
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
           rhs->scale_ == scale_ &&
           rhs->max_seq_len_ == max_seq_len_ &&
           rhs->total_ctx_tokens_ == total_ctx_tokens_ &&
           rhs->head_major_out_ == head_major_out_ &&
           rhs->num_kv_splits_override_ == num_kv_splits_override_;
  }

 private:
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
    const array& cu_seqlens_q,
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
  if (num_kv_splits_override < 0 || max_seq_len < 0) {
    throw std::runtime_error(
        "MLA kernel: max_seq_len and num_kv_splits must be >= 0");
  }
  const int64_t num_tokens = q_nope.shape(0);
  const int num_requests = context_lens.shape(0);
  const int64_t num_heads = q_nope.shape(1);
  const int64_t kv_lora_rank = q_nope.shape(2);
  const int64_t qk_rope_head_dim = q_pe.shape(2);
  if (num_heads <= 0 ||
      q_pe.shape(0) != num_tokens || q_pe.shape(1) != num_heads ||
      latent_cache.shape(2) != kv_lora_rank + qk_rope_head_dim ||
      block_tables.shape(0) != num_requests ||
      num_tokens < num_requests || (num_tokens > 0 && num_requests == 0) ||
      cu_seqlens_q.ndim() != 1 || cu_seqlens_q.shape(0) != num_requests + 1 ||
      cu_seqlens_q.dtype() != int32) {
    throw std::runtime_error(
        "MLA kernel: expected one block table and context length per request, "
        "int32 cu_seqlens_q, and matching query and latent dimensions");
  }
  if (num_tokens != num_requests) {
    // Validate the host-built offsets before adding a lazy contiguous op.
    // Evaluating that op here would force a new evaluation at every layer.
    array cu = cu_seqlens_q;
    cu.eval();
    const auto* starts = cu.data<int32_t>();
    const auto stride = cu.strides(0);
    if (starts[0] != 0 || starts[num_requests * stride] != num_tokens) {
      throw std::runtime_error(
          "MLA kernel: cu_seqlens_q must start at zero and span all queries");
    }
    for (int i = 0; i < num_requests; ++i) {
      if (starts[i * stride] >= starts[(i + 1) * stride]) {
        throw std::runtime_error("MLA kernel: empty or reversed query segment");
      }
    }
  }
  mla_validate_t_dtypes("MLA kernel", {
      {"q_nope", &q_nope},
      {"q_pe", &q_pe},
      {"latent_cache", &latent_cache},
  });
  if ((block_tables.dtype() != int32 && block_tables.dtype() != uint32) ||
      (context_lens.dtype() != uint32 && context_lens.dtype() != int32)) {
    throw std::runtime_error(
        "MLA kernel: metadata buffers must be int32/uint32");
  }
  if (kv_lora_rank != kMlaRank || qk_rope_head_dim != kMlaRopeDim) {
    throw std::runtime_error(
        "MLA kernel: no instantiation for these latent and RoPE dimensions");
  }
  const int block_size = latent_cache.shape(1);
  if (block_size <= 0 || block_size % kMlaTileKV != 0) {
    throw std::runtime_error(
        "MLA kernel: each page must contain a positive whole number of KV tiles");
  }
  if (max_seq_len >
      static_cast<int64_t>(block_tables.shape(1)) * block_size) {
    throw std::runtime_error(
        "MLA kernel: max_seq_len (" + std::to_string(max_seq_len) +
        ") exceeds block_tables capacity");
  }

  Shape out_shape = head_major_out
      ? Shape{static_cast<int>(num_heads),
              static_cast<int>(num_tokens),
              static_cast<int>(kv_lora_rank)}
      : q_nope.shape();
  auto stream = default_stream(Device::gpu);
  if (num_tokens == 0 || max_seq_len == 0) {
    return zeros(std::move(out_shape), q_nope.dtype(), stream);
  }
  if (latent_cache.shape(0) <= 0) {
    throw std::runtime_error(
        "MLA kernel: latent_cache must have at least one block");
  }

  array ctx_lens = (context_lens.dtype() == int32)
      ? astype(maximum(context_lens, array(0, int32)), uint32)
      : context_lens;
  auto prim = std::make_shared<MlaPagedAttentionPrimitive>(
      stream,
      scale,
      max_seq_len,
      total_ctx_tokens,
      head_major_out,
      num_kv_splits_override);
  return array(
      std::move(out_shape),
      q_nope.dtype(),
      std::move(prim),
      {q_nope, q_pe, latent_cache, contiguous(block_tables),
       contiguous(ctx_lens), contiguous(cu_seqlens_q)});
}
