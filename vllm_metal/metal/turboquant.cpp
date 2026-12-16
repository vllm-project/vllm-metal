// SPDX-License-Identifier: Apache-2.0
// Standalone TurboQuant KV-cache encode and GQA-shared paged attention ops.
#include "ops_internal.h"

#include <algorithm>
#include <unordered_map>

namespace {

int get_tq_bits(const std::string& quant_type) {
  static const std::unordered_map<std::string, int> kBits = {
      {"q8_0", 8}, {"int8", 8}, {"uint8", 8},
      {"q5_0", 5},
      {"q4_0", 4}, {"int4", 4}, {"uint4", 4},
      {"int2", 2}, {"uint2", 2},
  };
  auto it = kBits.find(quant_type);
  if (it == kBits.end()) {
    throw std::invalid_argument("Unknown TurboQuant quant_type: " + quant_type);
  }
  return it->second;
}

bool tq_head_size_supported(int head_size) {
  return head_size == 64 || head_size == 128 || head_size == 256 ||
         head_size == 512;
}

bool tq_block_size_supported(int block_size) {
  return block_size == 8 || block_size == 16 || block_size == 32;
}

array make_tq_temp(metal::CommandEncoder& enc, Shape shape, Dtype dtype) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(allocator::malloc(a.nbytes()));
  enc.add_temporary(a);
  return a;
}

bool tq_scratch_fits(
    int total_q_tokens, int heads, int64_t partitions, int head_size,
    size_t item_size, const std::vector<int64_t>* offsets = nullptr) {
  const size_t bytes_per_partition = head_size * item_size + 2 * sizeof(float);
  const size_t offset_bytes = offsets ? offsets->size() * sizeof(int64_t) : 0;
  if (offset_bytes >= kGqaMaxScratchBytes) return false;
  size_t remaining = (kGqaMaxScratchBytes - offset_bytes) / bytes_per_partition;
  const int64_t slots =
      offsets ? offsets->back() : int64_t(total_q_tokens) * partitions;
  for (int64_t count : {int64_t(heads), slots}) {
    if (count <= 0 || static_cast<uint64_t>(count) > remaining) return false;
    remaining /= static_cast<size_t>(count);
  }
  return true;
}

std::shared_ptr<const std::vector<int64_t>> tq_compact_offsets(
    const GqaDecodeLengthPlan& plan, int partition_size, int64_t max_partitions) {
  if (plan.num_requests <= 1 || !plan.lengths) return nullptr;
  const int64_t dense_slots = int64_t(plan.num_requests) * max_partitions;
  if (partition_size == kGqaPartitionSize && plan.partition_offsets) {
    return plan.partition_offsets->back() < dense_slots
        ? plan.partition_offsets : nullptr;
  }
  auto offsets = std::make_shared<std::vector<int64_t>>();
  offsets->reserve(plan.lengths->size() + 1);
  offsets->push_back(0);
  for (int row : *plan.lengths) {
    offsets->push_back(
        offsets->back() + (int64_t(row) + partition_size - 1) / partition_size);
  }
  return offsets->back() < dense_slots ? offsets : nullptr;
}

// ---------------------------------------------------------------------------
// tq_encode — fused TurboQuant encode + paged scatter
//
// Replaces the Python turbo_quant_encode() + 5 MLX scatters on the hot path.
// Supports all K quants in QUANT_PARAMS: signed 8-bit (q8_0/int8) and
// unsigned {8,5,4,2}-bit (uint8/q5_0/q4_0/int4/uint4/int2/uint2).  V supports
// any v_bits in [1, 8] via the v_centroids buffer.
//
// Wrapped in a proper MLX Primitive so that the five cache writes become
// new MLX-graph nodes with provenance pointing at this primitive.  This is
// critical: turboquant_paged_attention_primitive runs on a separate command
// buffer and reads the same cache arrays, and the downstream decode step
// re-reads them too.  Without a real graph edge, MLX's scheduler has no idea
// this op must complete before those readers — the primitives submit to
// their encoders out of order and the reader sees uninitialised / in-flight
// bytes (silent GPU fault → EngineCore crash on first real request).
//
// Each of the five outputs aliases the corresponding input cache buffer
// via copy_shared_buffer, so the kernel writes in place (no extra
// allocation) while MLX still gets clean graph provenance.  The caller
// rebinds kv_cache.key_caches[layer_idx] = new_k_cache so the next decode
// step's tq_encode input reads through this primitive's output.
// ---------------------------------------------------------------------------

struct TQEncodePlan {
  std::string kernel_name;
  std::string hash_name;
  int k_bits;
  int v_bits;
  bool k_signed;
  int grid_x;
  int grid_y;
  int threads_x;
};

TQEncodePlan make_tq_encode_plan(
    Dtype dtype, int num_tokens, int num_kv_heads, int head_size,
    int k_bits, int v_bits, bool k_signed) {
  auto kv_dt = dtype_to_metal(dtype);
  std::string kname = "tq_encode_" + kv_dt + "_hs" + std::to_string(head_size);
  // Function constants control bit widths + signedness used inside the
  // kernel.  The hash name MUST encode them so MLX caches the right
  // specialization per (k_bits, k_signed, v_bits) tuple.
  std::string hash_name = kname +
      "_kb" + std::to_string(k_bits) +
      "_ks" + (k_signed ? "1" : "0") +
      "_vb" + std::to_string(v_bits);
  return {std::move(kname), std::move(hash_name), k_bits, v_bits, k_signed,
          num_tokens, num_kv_heads, head_size};
}

class TQEncodePrimitive : public Primitive {
 public:
  TQEncodePrimitive(Stream stream, int v_bits, int k_bits, bool k_signed)
      : Primitive(stream),
        v_bits_(v_bits),
        k_bits_(k_bits),
        k_signed_(k_signed) {}

  void eval_cpu(
      const std::vector<array>&,
      std::vector<array>&) override {
    throw std::runtime_error("TQEncodePrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    // inputs:  0=key, 1=value,
    //          2=key_cache_in, 3=value_cache_in,
    //          4=key_scale_in, 5=value_scale_in, 6=key_zero_in,
    //          7=slot_mapping, 8=v_centroids
    // outputs: 0=new_key_cache, 1=new_value_cache,
    //          2=new_key_scale, 3=new_value_scale, 4=new_key_zero

    // Alias each output onto the corresponding input cache buffer.  The
    // kernel writes in place — the aliasing simply gives the output a
    // distinct graph identity (new ArrayDesc with primitive = this) while
    // sharing the underlying Metal buffer.  After eval, Python rebinds
    // kv_cache.<cache>[layer_idx] = outputs[i], so subsequent ops naturally
    // depend on this primitive via the MLX graph.
    outputs[0].copy_shared_buffer(inputs[2]);
    outputs[1].copy_shared_buffer(inputs[3]);
    outputs[2].copy_shared_buffer(inputs[4]);
    outputs[3].copy_shared_buffer(inputs[5]);
    outputs[4].copy_shared_buffer(inputs[6]);

    const array& key          = inputs[0];
    const array& value        = inputs[1];
    const array& slot_mapping = inputs[7];
    const array& v_centroids  = inputs[8];

    auto s = stream();
    auto& d = metal::device(s.device);

    // key shape: [num_tokens, num_kv_heads, head_size]
    int num_tokens   = static_cast<int>(key.shape(0));
    int num_kv_heads = static_cast<int>(key.shape(1));
    int head_size    = static_cast<int>(key.shape(2));
    int block_size   = static_cast<int>(inputs[2].shape(1));

    auto plan = make_tq_encode_plan(
        key.dtype(), num_tokens, num_kv_heads, head_size,
        k_bits_, v_bits_, k_signed_);

    auto* lib = d.get_library("turboquant_kern");
    auto* kernel = d.get_kernel(
        plan.kernel_name, lib, plan.hash_name,
        {{&plan.k_bits,   MTL::DataType::DataTypeInt,  NS::UInteger(80)},
         {&plan.k_signed, MTL::DataType::DataTypeBool, NS::UInteger(81)},
         {&plan.v_bits,   MTL::DataType::DataTypeInt,  NS::UInteger(90)}});

    int32_t num_kv_heads_i = static_cast<int32_t>(num_kv_heads);
    int32_t block_size_i   = static_cast<int32_t>(block_size);

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(key,          0);
    enc.set_input_array(value,        1);
    enc.set_output_array(outputs[0],  2);
    enc.set_output_array(outputs[1],  3);
    enc.set_output_array(outputs[2],  4);
    enc.set_output_array(outputs[3],  5);
    enc.set_output_array(outputs[4],  6);
    enc.set_input_array(slot_mapping, 7);
    enc.set_input_array(v_centroids,  8);
    enc.set_bytes(num_kv_heads_i,     9);
    enc.set_bytes(block_size_i,       10);
    int64_t k_block_stride = inputs[2].strides()[0];
    int64_t v_block_stride = inputs[3].strides()[0];
    int64_t scale_block_stride = inputs[4].strides()[0];
    enc.set_bytes(k_block_stride,     11);
    enc.set_bytes(v_block_stride,     12);
    enc.set_bytes(scale_block_stride, 13);
    int64_t k_head_stride = inputs[2].strides()[2];
    int64_t v_head_stride = inputs[3].strides()[2];
    int64_t scale_head_stride = inputs[4].strides()[2];
    enc.set_bytes(k_head_stride,      14);
    enc.set_bytes(v_head_stride,      15);
    enc.set_bytes(scale_head_stride,  16);

    enc.dispatch_threadgroups(
        MTL::Size::Make(plan.grid_x, plan.grid_y, 1),
        MTL::Size::Make(plan.threads_x, 1, 1));

    // Intentionally no add_temporary: inside a primitive, MLX's evaluator
    // manages array lifetimes via the completion handler.  add_temporary
    // here would strip outputs[0..4] from the encoder's tracking and
    // silently defeat the fence for downstream primitives.
  }

  const char* name() const override { return "TQEncode"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const TQEncodePrimitive*>(&other);
    return rhs && rhs->v_bits_ == v_bits_ &&
           rhs->k_bits_ == k_bits_ &&
           rhs->k_signed_ == k_signed_;
  }

 private:
  int v_bits_;
  int k_bits_;
  bool k_signed_;
};

class TurboQuantPagedAttentionPrimitive : public UnaryPrimitive {
 public:
  TurboQuantPagedAttentionPrimitive(
      Stream stream, int num_kv_heads, float scale, float softcap,
      int block_size, int max_seq_len, int sliding_window,
      int k_bits, int v_bits,
      const GqaDecodeLengthPlan& gqa_length_plan,
      int forced_partition_size)
      : UnaryPrimitive(stream),
        num_kv_heads_(num_kv_heads),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        max_seq_len_(max_seq_len),
        sliding_window_(sliding_window),
        k_bits_(k_bits),
        v_bits_(v_bits),
        gqa_length_plan_(gqa_length_plan),
        forced_partition_size_(forced_partition_size) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(
        "TurboQuantPagedAttentionPrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    // inputs: [0]=query, [1]=key_cache, [2]=value_cache,
    //         [3]=block_tables, [4]=seq_lens, [5]=cu_seqlens_q,
    //         [6]=key_scale_cache, [7]=value_scale_cache,
    //         [8]=key_zero_cache, [9]=v_centroids
    out.set_data(allocator::malloc(out.nbytes()));

    const array& query             = inputs[0];
    const array& key_cache         = inputs[1];
    const array& value_cache       = inputs[2];
    const array& block_tables      = inputs[3];
    const array& seq_lens          = inputs[4];
    const array& cu_seqlens_q      = inputs[5];
    const array& key_scale_cache   = inputs[6];
    const array& value_scale_cache = inputs[7];
    const array& key_zero_cache    = inputs[8];
    const array& v_centroids       = inputs[9];

    const int total_q_tokens = static_cast<int>(query.shape(0));
    const int num_heads      = static_cast<int>(query.shape(1));
    const int head_size      = static_cast<int>(query.shape(2));
    const int num_seqs       = static_cast<int>(cu_seqlens_q.shape(0)) - 1;
    const size_t item_size   = query.itemsize();

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("turboquant_kern");
    auto& enc = kv_cache_command_encoder(s);

    const std::string dt = dtype_to_metal(query.dtype());
    const std::string k_cache_dt = dtype_to_metal(key_cache.dtype());

    const bool single_token_decode = total_q_tokens == num_seqs;
    const bool has_plan = single_token_decode &&
        gqa_length_plan_.num_requests == num_seqs &&
        gqa_length_plan_.lengths != nullptr;
    int64_t visible_bound = has_plan
        ? std::max<int64_t>(max_seq_len_, gqa_length_plan_.max_length)
        : int64_t(max_seq_len_);
    if (sliding_window_ >= 0) {
      visible_bound = std::min<int64_t>(visible_bound, sliding_window_);
    }

    int psize = kGqaPartitionSize;
    int cores = detected_gpu_core_count();
    if (cores <= 0) cores = gpu_core_count();
    if (forced_partition_size_ > 0) {
      psize = forced_partition_size_;
    } else if (!single_token_decode && cores > 0 &&
               int64_t(total_q_tokens) * num_heads >=
                   kGqaSimdGroupsPerCore * cores &&
               visible_bound > kGqaPartitionSize) {
      // Multi-token query×head rows already saturate every core; run 1-pass
      // direct output so their scratch does not scale with query rows times
      // history. Decode batches keep their splits: in one pass the longest
      // request would set the time of the whole batch.
      psize = static_cast<int>(
          ((visible_bound + block_size_ - 1) / block_size_) * block_size_);
    } else {
      int64_t work = 0;
      if (has_plan) {
        if (sliding_window_ >= 0) {
          for (int row : *gqa_length_plan_.lengths) {
            work += std::min(row, sliding_window_) / kGqaPartitionSize;
          }
        } else {
          work = gqa_length_plan_.full_partitions;
        }
      } else {
        work = int64_t(total_q_tokens) * (visible_bound / kGqaPartitionSize);
      }
      psize = (cores > 0 && work * num_heads >= kGqaSimdGroupsPerCore * cores)
          ? kGqaPartitionSize
          : kGqaMinPartitionSize;
    }

    auto compute_partitions = [&](int part_size) -> int64_t {
      return std::max<int64_t>(1, (visible_bound + part_size - 1) / part_size);
    };
    int64_t partitions = compute_partitions(psize);
    auto offsets = (has_plan && sliding_window_ < 0 && partitions > 1)
        ? tq_compact_offsets(gqa_length_plan_, psize, partitions)
        : nullptr;

    if (forced_partition_size_ <= 0 && partitions > 1 &&
        psize < kGqaPartitionSize &&
        (kernels::paged_reduce_threadgroup_bytes(partitions) > 16384 ||
         !tq_scratch_fits(total_q_tokens, num_heads, partitions, head_size,
                          item_size, offsets.get()))) {
      psize = kGqaPartitionSize;
      partitions = compute_partitions(psize);
      offsets = (has_plan && sliding_window_ < 0 && partitions > 1)
          ? tq_compact_offsets(gqa_length_plan_, psize, partitions)
          : nullptr;
    }

    bool use_partitioning = forced_partition_size_ > 0 || partitions > 1;
    bool compact = use_partitioning && offsets != nullptr;
    const bool windowed = sliding_window_ >= 0;
    MTL::ComputePipelineState* rkernel = nullptr;
    size_t reduce_shmem = 0;
    if (use_partitioning) {
      const std::string rname =
          "turboquant_paged_attention_reduce_" + dt + "_hs" +
          std::to_string(head_size);
      auto load_reducer = [&](bool is_compact) {
        const std::string rhash = rname +
            "_compact" + (is_compact ? "1" : "0") +
            "_vw" + (windowed ? "1" : "0");
        return d.get_kernel(
            rname, lib, rhash,
            {{&is_compact, MTL::DataType::DataTypeBool, NS::UInteger(130)},
             {&windowed,   MTL::DataType::DataTypeBool, NS::UInteger(150)}});
      };
      rkernel = load_reducer(compact);
      const size_t capacity = d.mtl_device()->maxThreadgroupMemoryLength();
      const size_t static_shmem = rkernel->staticThreadgroupMemoryLength();

      if (forced_partition_size_ <= 0) {
        while ((kernels::paged_reduce_threadgroup_bytes(partitions) + static_shmem >
                    capacity ||
                !tq_scratch_fits(total_q_tokens, num_heads, partitions, head_size,
                                 item_size, offsets.get())) &&
               partitions > 1) {
          psize = ((psize * 2 + block_size_ - 1) / block_size_) * block_size_;
          partitions = compute_partitions(psize);
          offsets = (has_plan && sliding_window_ < 0 && partitions > 1)
              ? tq_compact_offsets(gqa_length_plan_, psize, partitions)
              : nullptr;
          if ((offsets != nullptr) != compact) {
            compact = offsets != nullptr;
            rkernel = load_reducer(compact);
          }
        }
        if (partitions <= 1) {
          use_partitioning = false;
          compact = false;
        }
      }
      if (use_partitioning) {
        reduce_shmem = kernels::paged_reduce_threadgroup_bytes(partitions);
        if (reduce_shmem > capacity || static_shmem > capacity - reduce_shmem) {
          throw std::invalid_argument(
              "TurboQuant paged attention reduction exceeds the device threadgroup memory limit");
        }
      }
    }

    const int max_num_partitions = use_partitioning ? static_cast<int>(partitions) : 1;
    record_paged_dispatch(
        PagedDispatch::TurboQuantDecode, psize, num_seqs, 0,
        PagedFallbackReason::None, max_num_partitions);

    const bool use_softcap = softcap_ > 0.f;
    const std::string pname =
        "turboquant_paged_attention_" + dt + "_cache_" + k_cache_dt +
        "_hs" + std::to_string(head_size) + "_bs" + std::to_string(block_size_);
    const std::string phash = pname +
        "_part" + (use_partitioning ? "1" : "0") +
        "_compact" + (compact ? "1" : "0") +
        "_sc" + (use_softcap ? "1" : "0") +
        "_kb" + std::to_string(k_bits_) +
        "_vb" + std::to_string(v_bits_);
    int k_bits = k_bits_;
    int v_bits = v_bits_;
    auto* pkernel = d.get_kernel(
        pname, lib, phash,
        {{&use_partitioning, MTL::DataType::DataTypeBool, NS::UInteger(10)},
         {&k_bits,           MTL::DataType::DataTypeInt,  NS::UInteger(60)},
         {&v_bits,           MTL::DataType::DataTypeInt,  NS::UInteger(70)},
         {&compact,          MTL::DataType::DataTypeBool, NS::UInteger(130)},
         {&use_softcap,      MTL::DataType::DataTypeBool, NS::UInteger(160)}});

    std::optional<array> tmp_out;
    std::optional<array> exp_sums;
    std::optional<array> max_logits;
    std::optional<array> offsets_arr;
    if (use_partitioning) {
      Shape stats_shape = offsets
          ? Shape{static_cast<int>(offsets->back()), num_heads}
          : Shape{total_q_tokens, num_heads, max_num_partitions};
      Shape output_shape = stats_shape;
      output_shape.push_back(head_size);
      tmp_out.emplace(make_tq_temp(enc, output_shape, query.dtype()));
      exp_sums.emplace(make_tq_temp(enc, stats_shape, float32));
      max_logits.emplace(make_tq_temp(enc, stats_shape, float32));
      if (compact) {
        offsets_arr.emplace(
            offsets->data(), Shape{static_cast<int>(offsets->size())}, int64);
        enc.add_temporary(*offsets_arr);
      }
    }

    const int full_group = num_heads / num_kv_heads_;
    const int sub_group = kernels::gqa_group_part(full_group);
    const int chunks_per_kv = (full_group + sub_group - 1) / sub_group;
    const int num_threads = 32 * sub_group;
    check_threadgroup_size(pkernel, num_threads, pname);

    int32_t num_heads_i = static_cast<int32_t>(num_heads);
    int32_t nkv_i = static_cast<int32_t>(num_kv_heads_);
    int32_t max_blocks_i = static_cast<int32_t>(block_tables.shape(1));
    int32_t q_stride = static_cast<int32_t>(query.shape(1) * query.shape(2));
    int32_t kv_block_stride = static_cast<int32_t>(key_cache.strides()[0]);
    if (static_cast<int>(key_cache.shape(1)) > block_size_) {
      kv_block_stride = static_cast<int32_t>(block_size_ * key_cache.strides()[1]);
    }
    int32_t kv_head_stride = static_cast<int32_t>(key_cache.strides()[2]);
    int32_t num_seqs_i = static_cast<int32_t>(num_seqs);
    int32_t sliding_window_i = static_cast<int32_t>(sliding_window_);
    int32_t v_block_stride_i = static_cast<int32_t>(value_cache.strides()[0]);
    if (static_cast<int>(value_cache.shape(1)) > block_size_) {
      v_block_stride_i = static_cast<int32_t>(block_size_ * value_cache.strides()[1]);
    }
    int32_t v_head_stride_i = static_cast<int32_t>(value_cache.strides()[2]);
    int64_t scale_block_stride = key_scale_cache.strides()[0];
    if (static_cast<int>(key_scale_cache.shape(1)) > block_size_) {
      scale_block_stride =
          static_cast<int64_t>(block_size_) * key_scale_cache.strides()[1];
    }
    int64_t scale_head_stride = key_scale_cache.strides()[2];
    int32_t psize_i = static_cast<int32_t>(psize);

    enc.set_compute_pipeline_state(pkernel);
    if (use_partitioning) {
      enc.set_output_array(*exp_sums,   0);
      enc.set_output_array(*max_logits, 1);
      enc.set_output_array(*tmp_out,    2);
    } else {
      enc.set_output_array(out,         2);
    }
    enc.set_input_array(query,       3);
    enc.set_input_array(key_cache,   4);
    enc.set_input_array(value_cache, 5);
    enc.set_bytes(num_heads_i,       6);
    enc.set_bytes(nkv_i,             8);
    enc.set_bytes(scale_,            9);
    enc.set_bytes(softcap_,          10);
    enc.set_input_array(block_tables, 11);
    enc.set_input_array(seq_lens,     12);
    enc.set_bytes(max_blocks_i,      13);
    enc.set_bytes(q_stride,          15);
    enc.set_bytes(kv_block_stride,   16);
    enc.set_bytes(kv_head_stride,    17);
    if (compact) enc.set_input_array(*offsets_arr, 18);
    enc.set_input_array(cu_seqlens_q, 19);
    enc.set_bytes(num_seqs_i,        20);
    enc.set_bytes(sliding_window_i,  21);
    enc.set_input_array(key_scale_cache,   22);
    enc.set_input_array(value_scale_cache, 23);
    enc.set_bytes(v_block_stride_i,  24);
    enc.set_bytes(v_head_stride_i,   25);
    enc.set_input_array(key_zero_cache,    26);
    enc.set_input_array(v_centroids,       27);
    enc.set_bytes(scale_block_stride, 28);
    enc.set_bytes(scale_head_stride,  29);
    if (use_partitioning) enc.set_bytes(psize_i, 30);

    enc.dispatch_threadgroups(
        MTL::Size::Make(max_num_partitions, num_kv_heads_ * chunks_per_kv,
                        total_q_tokens),
        MTL::Size::Make(num_threads, 1, 1));

    if (!use_partitioning) return;

    enc.set_compute_pipeline_state(rkernel);
    enc.set_threadgroup_memory_length(reduce_shmem, 0);
    enc.set_output_array(out,         0);
    enc.set_input_array(*exp_sums,    1);
    enc.set_input_array(*max_logits,  2);
    enc.set_input_array(*tmp_out,     3);
    enc.set_input_array(seq_lens,     4);
    int32_t max_parts_i = static_cast<int32_t>(max_num_partitions);
    enc.set_bytes(max_parts_i,        5);
    enc.set_input_array(cu_seqlens_q, 7);
    enc.set_bytes(num_seqs_i,         8);
    if (compact) enc.set_input_array(*offsets_arr, 9);
    if (windowed) enc.set_bytes(sliding_window_i, 10);
    enc.set_bytes(psize_i,            11);
    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, total_q_tokens, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "TurboQuantPagedAttention"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs =
        dynamic_cast<const TurboQuantPagedAttentionPrimitive*>(&other);
    return rhs && rhs->num_kv_heads_ == num_kv_heads_ &&
           rhs->scale_ == scale_ && rhs->softcap_ == softcap_ &&
           rhs->block_size_ == block_size_ &&
           rhs->max_seq_len_ == max_seq_len_ &&
           rhs->sliding_window_ == sliding_window_ &&
           rhs->k_bits_ == k_bits_ && rhs->v_bits_ == v_bits_ &&
           rhs->gqa_length_plan_ == gqa_length_plan_ &&
           rhs->forced_partition_size_ == forced_partition_size_;
  }

 private:
  int num_kv_heads_;
  float scale_;
  float softcap_;
  int block_size_;
  int max_seq_len_;
  int sliding_window_;
  int k_bits_;
  int v_bits_;
  GqaDecodeLengthPlan gqa_length_plan_;
  int forced_partition_size_;
};

}  // namespace

std::tuple<array, array, array, array, array> tq_encode_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache,
    const array& slot_mapping, const array& v_centroids,
    int v_bits, int k_bits, bool k_signed) {
  // Accept every bit width present in QUANT_PARAMS (2/3/4/5/8).  Signed is
  // only legal at bits=8 because Python stores signed sub-8-bit types as
  // unsigned for packability (e.g. int4 is signed:False in QUANT_PARAMS).
  if (k_bits != 2 && k_bits != 3 && k_bits != 4 && k_bits != 5 && k_bits != 8) {
    throw std::runtime_error(
        "tq_encode: k_bits must be 2, 3, 4, 5, or 8 (got " +
        std::to_string(k_bits) + ")");
  }
  if (k_signed && k_bits != 8) {
    throw std::runtime_error(
        "tq_encode: signed K is only supported at k_bits=8 "
        "(matches QUANT_PARAMS in turboquant.py).");
  }
  int head_size = static_cast<int>(key.shape(2));
  if (!tq_head_size_supported(head_size)) {
    throw std::runtime_error(
        "tq_encode: head_size must be 64, 128, 256, or 512 (got " +
        std::to_string(head_size) + ")");
  }

  auto prim = std::make_shared<TQEncodePrimitive>(
      default_stream(Device::gpu), v_bits, k_bits, k_signed);

  auto outputs = array::make_arrays(
      {key_cache.shape(), value_cache.shape(),
       key_scale_cache.shape(), value_scale_cache.shape(),
       key_zero_cache.shape()},
      {key_cache.dtype(), value_cache.dtype(),
       key_scale_cache.dtype(), value_scale_cache.dtype(),
       key_zero_cache.dtype()},
      prim,
      {key, value,
       key_cache, value_cache,
       key_scale_cache, value_scale_cache, key_zero_cache,
       slot_mapping, v_centroids});
  return std::make_tuple(
      std::move(outputs[0]), std::move(outputs[1]), std::move(outputs[2]),
      std::move(outputs[3]), std::move(outputs[4]));
}

array turboquant_paged_attention_primitive_fn(
    const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache, const array& v_centroids,
    const std::string& quant_type, int v_bits,
    int window_seqlen_q,
    const array* sinks,
    const array* mm_prefix_ranges,
    int num_decode_requests,
    int num_decode_tokens,
    int max_decode_context_len,
    const std::optional<GqaDecodeLengthPlan>& gqa_length_plan,
    int forced_partition_size,
    const array* relative_bias) {
  if (sinks != nullptr) {
    // Upstream MLX refuses the same combination
    // (mlx_lm/models/base.py: "Quantized SDPA does not support attention
    // sinks"), and the TurboQuant reduce already owns the deferred inverse
    // FWHT, so folding a sink there would need its own derivation.  Reject
    // rather than silently drop the sink term.
    throw std::invalid_argument(
        "attention sinks are not supported with TurboQuant quantized KV; "
        "pass sinks=None or disable TurboQuant for this layer");
  }
  if (relative_bias != nullptr) {
    throw std::invalid_argument(
        "relative_bias is not supported with TurboQuant quantized KV");
  }
  if (mm_prefix_ranges != nullptr) {
    throw std::invalid_argument(
        "mm_prefix ranges are not supported with TurboQuant quantized KV; "
        "the Gemma 4 vision sidecar refuses TurboQuant at load time");
  }
  if (query.ndim() != 3 ||
      (query.dtype() != float16 && query.dtype() != bfloat16 &&
       query.dtype() != float32)) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires 3-D float16, bfloat16, or float32 queries");
  }
  if ((key_cache.dtype() != int8 && key_cache.dtype() != uint8) ||
      value_cache.dtype() != uint8) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires int8/uint8 key_cache and uint8 value_cache");
  }
  const int num_heads = static_cast<int>(query.shape(1));
  const int head_size = static_cast<int>(query.shape(2));
  if (num_kv_heads <= 0 || num_heads < num_kv_heads ||
      num_heads % num_kv_heads != 0) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires num_heads divisible by num_kv_heads");
  }
  if (!tq_head_size_supported(head_size)) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires head_size in {64, 128, 256, 512}");
  }
  if (!tq_block_size_supported(block_size)) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires block_size in {8, 16, 32}");
  }
  if (v_bits < 1 || v_bits > 8) {
    throw std::invalid_argument(
        "TurboQuant paged attention requires v_bits in [1, 8]");
  }
  validate_window_seqlen_q(query, cu_seqlens_q, window_seqlen_q);

  const auto lengths =
      gqa_length_plan ? *gqa_length_plan : GqaDecodeLengthPlan{};
  if (gqa_length_plan) {
    const bool shaped = seq_lens.ndim() == 1 &&
        cu_seqlens_q.ndim() == 1 && lengths.num_requests > 0 &&
        lengths.max_length <= max_seq_len &&
        seq_lens.shape(0) + 1 == cu_seqlens_q.shape(0);
    const bool whole_decode = shaped &&
        lengths.num_requests == query.shape(0) &&
        lengths.num_requests == seq_lens.shape(0);
    const bool decode_prefix = shaped &&
        lengths.num_requests == num_decode_requests &&
        num_decode_tokens == num_decode_requests &&
        num_decode_requests < seq_lens.shape(0) &&
        lengths.max_length <= max_decode_context_len;
    if (!whole_decode && !decode_prefix) {
      throw std::invalid_argument(
          "gqa_length_plan requires one positive length per "
          "decode row (every row of a decode batch, or the leading ordinary "
          "decode rows of a mixed batch), bounded by max_seq_len and "
          "max_decode_context_len");
    }
  }

  const int k_bits = get_tq_bits(quant_type);
  auto prim = std::make_shared<TurboQuantPagedAttentionPrimitive>(
      default_stream(Device::gpu), num_kv_heads, scale, softcap,
      block_size, max_seq_len, sliding_window, k_bits, v_bits,
      lengths, forced_partition_size);
  std::vector<array> inputs = {
      query, key_cache, value_cache, block_tables, seq_lens, cu_seqlens_q,
      key_scale_cache, value_scale_cache, key_zero_cache, v_centroids};
  return array(query.shape(), query.dtype(), std::move(prim), std::move(inputs));
}
