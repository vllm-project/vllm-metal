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

static constexpr int kMlaSgsPerTg = (kMlaBlockH / 8) * kMlaDSplit;

// A short request contributes only its share of the longest request's work.
// Keep split boundaries independent of the layout of the partial outputs.
static int mla_split_length(
    int max_seq_len, int64_t total_ctx_tokens, int num_tokens,
    int num_heads, int num_kv_splits_override) {
  if (max_seq_len <= kMlaMinSplitLen || num_kv_splits_override == 1) {
    return max_seq_len;
  }
  const double b_eff = double(total_ctx_tokens) / max_seq_len;
  // K_smem (16-bit, padded) and S_xchg (float2) in paged_mla_attention.
  constexpr size_t shmem_bytes =
      kMlaTileKV * (kMlaRank + kMlaRopeDim + 8) * 2 +
      kMlaSgsPerTg * (kMlaTileKV / 8) * 32 * 8;
  const size_t max_shmem_bytes =
      metal::device(Device::gpu).mtl_device()->maxThreadgroupMemoryLength();
  // Empty SIMD groups in a partial tile skip the matrix multiplies.
  // Count useful heads for the work estimate, but launch whole threadgroups.
  const double head_tiles = std::max(1.0, double(num_heads) / kMlaBlockH);
  const int tgs_per_core = std::max(1, std::min(
      kMlaTargetSgsPerCore / kMlaSgsPerTg, int(max_shmem_bytes / shmem_bytes)));
  const int slots = gpu_core_count() * tgs_per_core;
  const int occ_splits = std::max(1, int(slots / (b_eff * head_tiles)));
  const int work_splits = max_seq_len / kMlaMinSplitLen;
  // Preserve the automatic planner's split budget even for uneven batches.
  const int64_t max_slots = kMlaMaxScratchBytes / (num_heads * int64_t(kMlaRank + 1) * 4);
  const int mem_splits = std::max(1, int(max_slots / num_tokens));
  const int splits = num_kv_splits_override > 0 ? num_kv_splits_override
      : std::min({occ_splits, work_splits, mem_splits});
  if (splits == 1) return max_seq_len;

  const int64_t raw = std::max<int64_t>(
      (int64_t(max_seq_len) + splits - 1) / splits, kMlaMinSplitLen);
  return int((raw + kMlaSplitAlign - 1) / kMlaSplitAlign * kMlaSplitAlign);
}

MlaDecodePlan mla_decode_plan(
    const std::vector<int>& context_lens,
    const std::vector<int>& cu_seqlens_q,
    int num_heads, int num_kv_splits_override) {
  if (num_heads <= 0 || num_kv_splits_override < 0) {
    throw std::runtime_error("MLA kernel: invalid num_heads or num_kv_splits");
  }
  if (cu_seqlens_q.size() != context_lens.size() + 1 || cu_seqlens_q[0] != 0) {
    throw std::runtime_error("MLA kernel: expected cu_seqlens_q starting at zero "
                             "with one segment per request");
  }
  int max_len = 0;
  int64_t total = 0;
  for (size_t r = 0; r < context_lens.size(); ++r) {
    const int64_t width = int64_t(cu_seqlens_q[r + 1]) - cu_seqlens_q[r];
    const int length = context_lens[r];
    if (width <= 0 || (width > 1 && width > length)) {
      throw std::runtime_error("MLA kernel: invalid query length for context");
    }
    max_len = std::max(max_len, length);
    total += width * std::max(0, length) - width * (width - 1) / 2;
  }
  const int tokens = cu_seqlens_q.back();
  const int span = mla_split_length(
      max_len, total, tokens, num_heads, num_kv_splits_override);
  const bool split = span < max_len;
  const int64_t max_slots = kMlaMaxScratchBytes / (int64_t(num_heads) * (kMlaRank + 1) * 4);

  // One int4 per query: request, visible keys, first partial, partial count.
  // Enumerate only live splits so a single long prefix cannot inflate the grid.
  std::vector<int32_t> rows, owners;
  rows.reserve(size_t(tokens) * 4);
  for (size_t r = 0; r < context_lens.size(); ++r) {
    const int end = cu_seqlens_q[r + 1];
    for (int t = cu_seqlens_q[r]; t < end; ++t) {
      const int length = std::max(0, context_lens[r]) - (end - 1 - t);
      const int count = split && length > 0 ? 1 + (length - 1) / span : 0;
      const int first = int(owners.size());
      if (int64_t(first) + count > max_slots) {
        throw std::runtime_error("MLA kernel: split-KV scratch exceeds 128 MiB cap");
      }
      rows.insert(rows.end(), {int(r), length, first, count});
      owners.insert(owners.end(), count, t);
    }
  }
  MlaDecodePlan plan{int(context_lens.size()), num_heads, max_len, span,
                     array(rows.data(), Shape{tokens, 4}, int32), std::nullopt};
  if (split) {
    plan.split_tokens.emplace(owners.data(), Shape{int(owners.size())}, int32);
  }
  return plan;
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
    const array& rows,
    const array* split_tokens,
    float scale,
    int split_len,
    bool head_major_out,
    Stream s) {
  validate_strided_q("q_nope", q_nope);
  validate_strided_q("q_pe", q_pe);
  const int32_t block_size = latent_cache.shape(1);
  const bool aligned_vec = validate_strided_latent_cache(
      latent_cache, block_size, kMlaRank + kMlaRopeDim);

  auto& d = metal::device(s.device);
  const int num_tokens = static_cast<int>(q_nope.shape(0));
  const int num_heads = static_cast<int>(q_nope.shape(1));
  const int kv_lora_rank = kMlaRank;
  const int max_num_blocks_per_seq = static_cast<int>(block_tables.shape(1));

  const int threads_x = kMlaSgsPerTg * 32;
  const int head_tiles = (num_heads + kMlaBlockH - 1) / kMlaBlockH;
  const bool use_splits = split_tokens != nullptr;
  const int slots = use_splits ? split_tokens->shape(0) : num_tokens;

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
  auto& enc = kv_cache_command_encoder(s);
  enc.set_compute_pipeline_state(s1_kernel);

  std::optional<array> mid_out;
  std::optional<array> mid_lse;
  if (!use_splits) {
    enc.set_output_array(out, 0);
  } else {
    enc.set_input_array(*split_tokens, 10);
    mid_out = make_paged_attention_temp(
        enc, {slots, num_heads, kv_lora_rank},
        float32);
    mid_lse = make_paged_attention_temp(
        enc, {slots, num_heads}, float32);
    enc.set_output_array(*mid_out, 1);
    enc.set_output_array(*mid_lse, 2);
  }

  enc.set_input_array(q_nope, 3);
  enc.set_input_array(q_pe, 4);
  enc.set_input_array(latent_cache, 5);
  enc.set_input_array(block_tables, 6);
  enc.set_input_array(rows, 7);

  enc.set_bytes(num_heads_i, 8);
  enc.set_bytes(max_blocks_i, 9);
  enc.set_bytes(split_len, 11);
  enc.set_bytes(scale, 12);
  enc.set_bytes(int64_t(latent_cache.strides(0)), 13);
  enc.set_bytes(int64_t(latent_cache.strides(1)), 14);
  enc.set_bytes(int64_t(q_nope.strides(0)), 15);
  enc.set_bytes(int64_t(q_nope.strides(1)), 16);
  enc.set_bytes(int64_t(q_pe.strides(0)), 17);
  enc.set_bytes(int64_t(q_pe.strides(1)), 18);
  enc.set_bytes(stride_o_tok, 19);
  enc.set_bytes(stride_o_head, 20);

  enc.dispatch_threadgroups(
      MTL::Size::Make(head_tiles, slots, 1),
      MTL::Size::Make(threads_x, 1, 1));

  if (use_splits) {
    enc.set_compute_pipeline_state(s2_kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(*mid_out, 1);
    enc.set_input_array(*mid_lse, 2);
    enc.set_input_array(rows, 3);
    enc.set_bytes(num_heads_i, 4);
    enc.set_bytes(stride_o_tok, 5);
    enc.set_bytes(stride_o_head, 6);
    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, num_tokens, 1),
        MTL::Size::Make(128, 1, 1));
  }
}

class MlaPagedAttentionPrimitive : public UnaryPrimitive {
 public:
  MlaPagedAttentionPrimitive(
      Stream stream, float scale, int split_len, bool head_major_out)
      : UnaryPrimitive(stream), scale_(scale), split_len_(split_len),
        head_major_out_(head_major_out) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("MlaPagedAttentionPrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    dispatch_mla_paged_attention(
        out,
        inputs[0], inputs[1], inputs[2],
        inputs[3], inputs[4], inputs.size() == 6 ? &inputs[5] : nullptr,
        scale_, split_len_, head_major_out_, stream());
  }

  const char* name() const override { return "MlaPagedAttention"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const MlaPagedAttentionPrimitive*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->split_len_ == split_len_ &&
           rhs->head_major_out_ == head_major_out_;
  }

 private:
  float scale_;
  int split_len_;
  bool head_major_out_;
};

array mla_paged_attention_primitive_fn(
    const array& q_nope, const array& q_pe, const array& latent_cache,
    const array& block_tables, const MlaDecodePlan& plan,
    float scale, bool head_major_out) {
  if (q_nope.ndim() != 3 || q_pe.ndim() != 3 || latent_cache.ndim() != 3 ||
      block_tables.ndim() != 2) {
    throw std::runtime_error("MLA kernel: unexpected tensor rank");
  }
  const int num_tokens = q_nope.shape(0);
  const int num_heads = q_nope.shape(1);
  const int kv_lora_rank = q_nope.shape(2);
  const int qk_rope_head_dim = q_pe.shape(2);
  if (num_heads != plan.num_heads || num_tokens != plan.rows.shape(0) ||
      q_pe.shape(0) != num_tokens || q_pe.shape(1) != num_heads ||
      latent_cache.shape(2) != kv_lora_rank + qk_rope_head_dim ||
      block_tables.shape(0) != plan.num_requests) {
    throw std::runtime_error(
        "MLA kernel: expected one block table per request and matching query "
        "and latent dimensions");
  }
  mla_validate_t_dtypes("MLA kernel", {
      {"q_nope", &q_nope},
      {"q_pe", &q_pe},
      {"latent_cache", &latent_cache},
  });
  if (block_tables.dtype() != int32 && block_tables.dtype() != uint32) {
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
  if (plan.max_seq_len >
      static_cast<int64_t>(block_tables.shape(1)) * block_size) {
    throw std::runtime_error(
        "MLA kernel: max_seq_len (" + std::to_string(plan.max_seq_len) +
        ") exceeds block_tables capacity");
  }

  Shape out_shape = head_major_out
      ? Shape{static_cast<int>(num_heads),
              static_cast<int>(num_tokens),
              static_cast<int>(kv_lora_rank)}
      : q_nope.shape();
  auto stream = default_stream(Device::gpu);
  if (num_tokens == 0 || plan.max_seq_len == 0) {
    return zeros(std::move(out_shape), q_nope.dtype(), stream);
  }
  if (latent_cache.shape(0) <= 0) {
    throw std::runtime_error(
        "MLA kernel: latent_cache must have at least one block");
  }

  std::vector<array> inputs{
      q_nope, q_pe, latent_cache, contiguous(block_tables), plan.rows};
  if (plan.split_tokens) inputs.push_back(*plan.split_tokens);
  auto prim = std::make_shared<MlaPagedAttentionPrimitive>(
      stream, scale, plan.split_len, head_major_out);
  return array(std::move(out_shape), q_nope.dtype(), std::move(prim), std::move(inputs));
}
