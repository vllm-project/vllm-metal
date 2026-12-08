// SPDX-License-Identifier: Apache-2.0
// GDN state scatter and linear attention primitives.
#include "ops_internal.h"
#include <cmath>
#include <limits>
// ---------------------------------------------------------------------------
// GDN linear attention — in-place paged state
// ---------------------------------------------------------------------------

// MLX Scatter/SliceUpdate copy their destination unless it is donatable; GDN
// pools are aliased across sibling layers, so pool[ids] = rows copies the full
// pool. mx.fast.metal_kernel allocates fresh outputs, so this Primitive aliases
// the pool with copy_shared_buffer; callers rebind the output so downstream
// readers depend on the write. Destination slots must be distinct.

class GDNStateScatterPrimitive : public Primitive {
 public:
  explicit GDNStateScatterPrimitive(
      Stream stream, bool zero = false, bool paged = false)
      : Primitive(stream), zero_(zero), paged_(paged) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GDNStateScatterPrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    // inputs:  0=pool_in, 1=src_rows, 2=dst_ids
    // outputs: 0=pool_out (aliases pool_in; the kernel writes in place)
    const array& pool    = inputs[0];
    const array& src     = inputs[1];
    const array& dst_ids = inputs[2];
    outputs[0].copy_shared_buffer(pool);

    int n = static_cast<int>(dst_ids.size());
    if (n == 0) {
      return;
    }
    int tokens_per_page = paged_ ? pool.shape(1) : 1;
    int row_elems = static_cast<int>(
        pool.size() / pool.shape(0) / tokens_per_page);

    // Both GPU kernels scatter the same rows. Select four elements per thread
    // for dense, vector-aligned rows, or one element per thread for other views.
    // This selection happens before launch.
    bool dense_row = true;
    size_t inner_stride = 1;
    for (int axis = pool.ndim() - 1; axis >= (paged_ ? 2 : 1); --axis) {
      dense_row &= pool.shape(axis) == 1 || pool.strides()[axis] == inner_stride;
      inner_stride *= pool.shape(axis);
    }
    // Row sizes alone do not guarantee aligned vector access to sliced views.
    const size_t vector_bytes = 4 * pool.itemsize();
    bool vec4 = dense_row && (row_elems % 4) == 0 && (pool.strides()[0] % 4) == 0
        && (!paged_ || (pool.strides()[1] % 4) == 0)
        && reinterpret_cast<uintptr_t>(pool.data<char>()) % vector_bytes == 0
        && (zero_ || reinterpret_cast<uintptr_t>(src.data<char>()) % vector_bytes == 0);
    int lanes = vec4 ? row_elems / 4 : row_elems;

    auto s = stream();
    auto& d = metal::device(s.device);
    auto dt = dtype_to_metal(pool.dtype());
    std::string kname =
        std::string("gdn_state_scatter_rows_") + (vec4 ? "vec4_" : "") + dt;
    auto* lib = d.get_library("gdn_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_input_array(src,         1);
    enc.set_input_array(dst_ids,     2);
    enc.set_bytes(lanes,             3);
    int64_t row_stride = pool.strides()[0] / (vec4 ? 4 : 1);
    int64_t token_stride = paged_ ? pool.strides()[1] / (vec4 ? 4 : 1) : 0;
    enc.set_bytes(row_stride,        4);
    enc.set_bytes(zero_,             8);
    enc.set_bytes(tokens_per_page,   9);
    enc.set_bytes(token_stride,     10);
    if (!vec4) {
      auto row_shape = pool.shape();
      auto row_strides = pool.strides();
      if (paged_) {
        row_shape.erase(row_shape.begin());
        row_strides.erase(row_strides.begin());
      }
      enc.set_vector_bytes(row_shape, 5);
      enc.set_vector_bytes(row_strides, 6);
      int ndim = dense_row ? 0 : static_cast<int>(row_shape.size());
      enc.set_bytes(ndim, 7);
    }

    // 2D thread grid: x walks the row, y selects the update row. One
    // threadgroup per row leaves most of the GPU idle on a 1 MiB slab.
    //
    // dispatch_threads maps to Metal's non-uniform dispatchThreads, so exactly
    // `lanes` threads run along x and the kernels need no bounds check. This is
    // the only dispatch_threads call in this file; the others round up through
    // dispatch_threadgroups, which here would write past the end of a row.
    int tg_x = std::min<int>(
        lanes, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()));
    enc.dispatch_threads(
        MTL::Size::Make(lanes, n, 1),
        MTL::Size::Make(tg_x, 1, 1));
  }

  const char* name() const override { return "GDNStateScatter"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const GDNStateScatterPrimitive*>(&other);
    return rhs && rhs->zero_ == zero_ && rhs->paged_ == paged_;
  }
 private:
  bool zero_;
  bool paged_;
};

array gdn_state_scatter_primitive_fn(
    const array& pool, const array& src, const array& dst_ids,
    bool zero, bool paged) {
  if (pool.ndim() < (paged ? 3 : 2)) {
    throw std::runtime_error(
        "gdn_state_scatter: pool must be [num_slots, ...] or "
        "[num_blocks, block_size, ...] with paged=True");
  }
  if (paged && (zero || pool.shape(1) == 0)) {
    throw std::runtime_error(
        "gdn_state_scatter: paged writes require a positive block size and zero=False");
  }
  if (pool.dtype() != float16 &&
      pool.dtype() != bfloat16 &&
        pool.dtype() != float32 && pool.dtype() != uint8 && pool.dtype() != int8) {
    throw std::runtime_error(
        "gdn_state_scatter: pool dtype must be float16, bfloat16 or float32");
  }
  if (src.dtype() != pool.dtype()) {
    throw std::runtime_error("gdn_state_scatter: src and pool dtypes differ");
  }
  if (dst_ids.dtype() != int32) {
    throw std::runtime_error("gdn_state_scatter: dst_ids must be int32");
  }
  if (dst_ids.ndim() != 1) {
    throw std::runtime_error("gdn_state_scatter: dst_ids must be 1-D");
  }
  if (src.ndim() != pool.ndim() - (paged ? 1 : 0) ||
      !std::equal(
          pool.shape().begin() + (paged ? 2 : 1), pool.shape().end(),
          src.shape().begin() + 1)) {
    throw std::runtime_error(
        "gdn_state_scatter: src row shape does not match pool row shape");
  }
  if (!zero && static_cast<size_t>(src.shape(0)) != dst_ids.size()) {
    throw std::runtime_error(
        "gdn_state_scatter: one dst id per src row required");
  }
  // State components have dense inner rows but a padded physical page stride.
  // Never materialize the destination: that would break shared cache storage.
  auto contiguous_src = zero ? pool : contiguous(src);
  auto contiguous_ids = contiguous(dst_ids);
  auto prim = std::make_shared<GDNStateScatterPrimitive>(
      default_stream(Device::gpu), zero, paged);
  return array::make_arrays(
      {pool.shape()}, {pool.dtype()}, prim,
      {pool, contiguous_src, contiguous_ids})[0];
}

namespace {

struct GDNLinearAttentionPlan {
  std::string kernel_name;
  int grid_x, grid_z, threads_x;
};

void validate_gdn_key_dim(int Dk) {
  if (Dk <= 0 || Dk > 256 || Dk % 32 != 0)
    throw std::runtime_error(
        "GDN kernel requires Dk to be a positive multiple of 32, at most 256. "
        "Got Dk=" + std::to_string(Dk));
}

GDNLinearAttentionPlan make_gdn_linear_attention_plan(
    const std::string& dtype, const std::string& state_dtype,
    int num_requests, int Hk, int Hv, int Dk, int Dv,
    int64_t state_stride) {
  validate_gdn_key_dim(Dk);
  if (num_requests < 0 || Hk <= 0 || Hv <= 0 || Hv % Hk || Dv <= 0 ||
      int64_t(num_requests) * Hv > std::numeric_limits<int>::max() ||
      int64_t(Hv) * Dv * Dk > std::numeric_limits<int>::max() ||
      state_stride < int64_t(Hv) * Dv * Dk)
    throw std::invalid_argument("Invalid GDN heads, batch size or state stride");
  if ((dtype != "float" && dtype != "half" && dtype != "bfloat16_t") ||
      (state_dtype != dtype && state_dtype != "float"))
    throw std::invalid_argument("Unsupported GDN input/state dtype pair");
  auto name = "gdn_linear_attention_" + dtype;
  if (state_dtype != dtype) name += "_state_" + state_dtype;
  return {name, Dv, num_requests * Hv, 32};
}

}  // namespace

// TODO: Remove the Python per-request convolution once its batched replacement
// covers the required cases and its performance is verified.
// TODO: Once optimized recurrence covers every required case, remove the native
// fallback, this primitive, its kernel binding, and VLLM_METAL_GDN_LAZY_KERNELS.
class GDNLinearAttentionPrimitive : public Primitive {
 public:
  GDNLinearAttentionPrimitive(Stream stream, int Hk, int Hv, int Dk, int Dv)
      : Primitive(stream), Hk_(Hk), Hv_(Hv), Dk_(Dk), Dv_(Dv) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GDNLinearAttentionPrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    // Each recurrence owns its output; only persistent state aliases an input.
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(inputs[5]);
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    const auto& v = inputs[2];
    const auto& g = inputs[3];
    const auto& beta = inputs[4];
    const auto& cu_seqlens = inputs[6];
    const auto& slot_mapping = inputs[7];
    auto& y = outputs[0];
    auto& state_pool = outputs[1];
    int num_requests = static_cast<int>(cu_seqlens.shape(0)) - 1;
    auto s = stream();
    auto& d = metal::device(Device::gpu);

    auto plan = make_gdn_linear_attention_plan(
        dtype_to_metal(q.dtype()), dtype_to_metal(state_pool.dtype()),
        num_requests, Hk_, Hv_, Dk_, Dv_, state_pool.strides()[0]);
    auto* lib = d.get_library("gdn_kern");
    auto* kernel = d.get_kernel(
        plan.kernel_name, lib, plan.kernel_name, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);

    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    enc.set_input_array(g, 3);
    enc.set_input_array(beta, 4);
    enc.set_output_array(state_pool, 5);
    enc.set_input_array(cu_seqlens, 6);
    enc.set_input_array(slot_mapping, 7);
    enc.set_output_array(y, 8);

    enc.set_bytes(num_requests, 9);
    enc.set_bytes(Hk_, 10);
    enc.set_bytes(Hv_, 11);
    enc.set_bytes(Dk_, 12);
    enc.set_bytes(Dv_, 13);
    int64_t state_stride = state_pool.strides()[0];
    enc.set_bytes(state_stride, 14);

    // Grid: (Dv, 1, num_requests * Hv)  Threadgroup: (32, 1, 1)
    enc.dispatch_threadgroups(
        MTL::Size::Make(plan.grid_x, 1, plan.grid_z),
        MTL::Size::Make(plan.threads_x, 1, 1));
  }

  const char* name() const override { return "GDNLinearAttention"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const GDNLinearAttentionPrimitive*>(&other);
    return rhs && rhs->Hk_ == Hk_ && rhs->Hv_ == Hv_
        && rhs->Dk_ == Dk_ && rhs->Dv_ == Dv_;
  }

 private:
  int Hk_, Hv_, Dk_, Dv_;
};

std::tuple<array, array> gdn_linear_attention_primitive_fn(
    const array& q, const array& k, const array& v,
    const array& g, const array& beta, const array& state_pool,
    const array& cu_seqlens, const array& slot_mapping,
    int Hk, int Hv, int Dk, int Dv) {
  validate_gdn_key_dim(Dk);
  auto prim = std::make_shared<GDNLinearAttentionPrimitive>(
      default_stream(Device::gpu), Hk, Hv, Dk, Dv);
  auto outputs = array::make_arrays(
      {{q.shape(0), Hv, Dv}, state_pool.shape()},
      {q.dtype(), state_pool.dtype()}, prim,
      {q, k, v, g, beta, state_pool, cu_seqlens, slot_mapping});
  return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]));
}

// ---------------------------------------------------------------------------
// Ragged paged causal short convolution (static and dynamic)
// ---------------------------------------------------------------------------

class PagedShortConvPrimitive : public Primitive {
 public:
  PagedShortConvPrimitive(
      Stream stream, int kernel_size, int num_heads, float divisor,
      bool has_dynamic, bool has_residual, bool weight_f32, bool dynamic_f32,
      bool residual_f32, bool output_f32)
      : Primitive(stream),
        kernel_size_(kernel_size),
        num_heads_(num_heads),
        divisor_(divisor),
        has_dynamic_(has_dynamic),
        has_residual_(has_residual),
        weight_f32_(weight_f32),
        dynamic_f32_(dynamic_f32),
        residual_f32_(residual_f32),
        output_f32_(output_f32) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedShortConvPrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const array& cache = inputs[0];
    const array& x = inputs[1];
    const array& weight = inputs[2];
    const array& cu_seqlens = inputs[3];
    const array& history_slots = inputs[4];
    const array& slot_mapping = inputs[5];

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(cache);

    const int total_tokens = static_cast<int>(x.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int channels = static_cast<int>(x.shape(1));
    const int num_requests = static_cast<int>(cu_seqlens.shape(0)) - 1;
    const int block_size = static_cast<int>(cache.shape(1));
    const int64_t cache_block_stride = cache.strides()[0];
    const int64_t cache_token_stride = cache.strides()[1];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string base_name =
        "paged_short_conv_" + dtype_to_metal(x.dtype()) +
        "_cache_" + dtype_to_metal(cache.dtype());
    const std::string hash_name =
        base_name +
        "_d" + (has_dynamic_ ? "1" : "0") +
        "_r" + (has_residual_ ? "1" : "0") +
        "_wf" + (weight_f32_ ? "1" : "0") +
        "_df" + (dynamic_f32_ ? "1" : "0") +
        "_rf" + (residual_f32_ ? "1" : "0") +
        "_of" + (output_f32_ ? "1" : "0");
    auto* lib = d.get_library("gdn_kern");
    auto* kernel = d.get_kernel(
        base_name, lib, hash_name,
        {{&has_dynamic_, MTL::DataType::DataTypeBool, NS::UInteger(0)},
         {&has_residual_, MTL::DataType::DataTypeBool, NS::UInteger(1)},
         {&weight_f32_, MTL::DataType::DataTypeBool, NS::UInteger(2)},
         {&dynamic_f32_, MTL::DataType::DataTypeBool, NS::UInteger(3)},
         {&residual_f32_, MTL::DataType::DataTypeBool, NS::UInteger(4)},
         {&output_f32_, MTL::DataType::DataTypeBool, NS::UInteger(5)}});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_input_array(x, 2);
    enc.set_input_array(weight, 3);
    enc.set_input_array(cu_seqlens, 4);
    enc.set_input_array(history_slots, 5);
    enc.set_input_array(slot_mapping, 6);
    size_t opt_idx = 6;
    if (has_dynamic_) {
      enc.set_input_array(inputs[opt_idx++], 7);
    }
    if (has_residual_) {
      enc.set_input_array(inputs[opt_idx++], 8);
    }
    enc.set_bytes(num_requests, 9);
    enc.set_bytes(channels, 10);
    enc.set_bytes(kernel_size_, 11);
    enc.set_bytes(num_heads_, 12);
    enc.set_bytes(block_size, 13);
    enc.set_bytes(cache_block_stride, 14);
    enc.set_bytes(cache_token_stride, 15);
    enc.set_bytes(divisor_, 16);

    constexpr int kThreads = 256;
    const int channel_groups = (channels + kThreads - 1) / kThreads;
    enc.dispatch_threadgroups(
        MTL::Size::Make(channel_groups, total_tokens, 1),
        MTL::Size::Make(kThreads, 1, 1));
  }

  const char* name() const override { return "PagedShortConv"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const PagedShortConvPrimitive*>(&other);
    return rhs && rhs->kernel_size_ == kernel_size_ &&
        rhs->num_heads_ == num_heads_ && rhs->divisor_ == divisor_ &&
        rhs->has_dynamic_ == has_dynamic_ &&
        rhs->has_residual_ == has_residual_ &&
        rhs->weight_f32_ == weight_f32_ &&
        rhs->dynamic_f32_ == dynamic_f32_ &&
        rhs->residual_f32_ == residual_f32_ &&
        rhs->output_f32_ == output_f32_;
  }

 private:
  int kernel_size_;
  int num_heads_;
  float divisor_;
  bool has_dynamic_;
  bool has_residual_;
  bool weight_f32_;
  bool dynamic_f32_;
  bool residual_f32_;
  bool output_f32_;
};

std::tuple<array, array> paged_short_conv_primitive_fn(
    const array& x, const array& cache, const array& weight,
    const array& cu_seqlens, const array& history_slots,
    const array& slot_mapping, float divisor,
    const array* dynamic_weight, const array* residual,
    bool output_f32, int num_heads) {
  if (x.ndim() != 2 || x.shape(1) <= 0) {
    throw std::invalid_argument(
        "paged_short_conv: x must be 2-D [total_tokens, channels] with channels > 0");
  }
  if (x.dtype() != float16 && x.dtype() != bfloat16) {
    throw std::invalid_argument(
        "paged_short_conv: x dtype must be float16 or bfloat16");
  }
  if (cache.ndim() < 3 || cache.shape(0) <= 0 || cache.shape(1) <= 0) {
    throw std::invalid_argument(
        "paged_short_conv: cache must be [num_blocks, block_size, ...] with positive dimensions");
  }
  if (cache.dtype() != float16 && cache.dtype() != bfloat16) {
    throw std::invalid_argument(
        "paged_short_conv: cache dtype must be float16 or bfloat16");
  }
  const int total_tokens = x.shape(0);
  const int channels = x.shape(1);
  size_t inner_elems = 1;
  for (int axis = cache.ndim() - 1; axis >= 2; --axis) {
    if (cache.shape(axis) <= 0 ||
        (cache.shape(axis) != 1 &&
         cache.strides()[axis] != static_cast<int64_t>(inner_elems))) {
      throw std::invalid_argument(
          "paged_short_conv: cache token rows must be contiguous");
    }
    inner_elems *= static_cast<size_t>(cache.shape(axis));
  }
  if (inner_elems != static_cast<size_t>(channels)) {
    throw std::invalid_argument(
        "paged_short_conv: cache row width must match x channels");
  }
  if (!std::isfinite(divisor) || divisor <= 0.0f) {
    throw std::invalid_argument("paged_short_conv: divisor must be finite and positive");
  }
  if (cu_seqlens.ndim() != 1 || cu_seqlens.dtype() != int32 ||
      cu_seqlens.shape(0) < 1) {
    throw std::invalid_argument(
        "paged_short_conv: cu_seqlens must be 1-D int32 with length >= 1");
  }
  const int num_requests = cu_seqlens.shape(0) - 1;
  if (total_tokens > 0 && num_requests <= 0) {
    throw std::invalid_argument(
        "paged_short_conv: non-empty x requires at least one request in cu_seqlens");
  }
  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int32 ||
      slot_mapping.shape(0) != total_tokens) {
    throw std::invalid_argument(
        "paged_short_conv: slot_mapping must be 1-D int32 matching total_tokens");
  }
  if (weight.dtype() != x.dtype() && weight.dtype() != float32) {
    throw std::invalid_argument(
        "paged_short_conv: weight dtype must match x or be float32");
  }

  const bool has_dynamic = dynamic_weight != nullptr;
  int kernel_size = 0;
  if (has_dynamic) {
    if (num_heads <= 0 || channels % num_heads != 0) {
      throw std::invalid_argument(
          "paged_short_conv: dynamic convolution requires num_heads > 0 dividing channels");
    }
    if (weight.ndim() != 2 || weight.shape(0) < 1 ||
        weight.shape(1) != channels) {
      throw std::invalid_argument(
          "paged_short_conv: dynamic static_weight must have shape [kernel_size, channels]");
    }
    kernel_size = weight.shape(0);
    if (dynamic_weight->dtype() != x.dtype() &&
        dynamic_weight->dtype() != float32) {
      throw std::invalid_argument(
          "paged_short_conv: dynamic_weight dtype must match x or be float32");
    }
    const bool shape_2d = dynamic_weight->ndim() == 2 &&
        dynamic_weight->shape(0) == total_tokens &&
        dynamic_weight->shape(1) == num_heads * kernel_size;
    const bool shape_3d = dynamic_weight->ndim() == 3 &&
        dynamic_weight->shape(0) == total_tokens &&
        dynamic_weight->shape(1) == num_heads &&
        dynamic_weight->shape(2) == kernel_size;
    if (!shape_2d && !shape_3d) {
      throw std::invalid_argument(
          "paged_short_conv: dynamic_weight must be [total_tokens, num_heads * kernel_size] "
          "or [total_tokens, num_heads, kernel_size]");
    }
  } else {
    if (num_heads != 0) {
      throw std::invalid_argument(
          "paged_short_conv: num_heads must be 0 when dynamic_weight is omitted");
    }
    const bool weight_2d = weight.ndim() == 2 && weight.shape(0) == channels &&
        weight.shape(1) >= 1;
    const bool weight_3d = weight.ndim() == 3 && weight.shape(0) == channels &&
        weight.shape(1) >= 1 && weight.shape(2) == 1;
    if (!weight_2d && !weight_3d) {
      throw std::invalid_argument(
          "paged_short_conv: static weight must be [channels, kernel_size] or "
          "[channels, kernel_size, 1]");
    }
    kernel_size = weight.shape(1);
  }

  if (history_slots.ndim() != 2 || history_slots.dtype() != int32 ||
      history_slots.shape(0) != num_requests ||
      history_slots.shape(1) != kernel_size - 1) {
    throw std::invalid_argument(
        "paged_short_conv: history_slots must be int32 [num_requests, kernel_size - 1]");
  }

  const bool has_residual = residual != nullptr;
  if (has_residual) {
    if (residual->ndim() != 2 || residual->shape(0) != total_tokens ||
        residual->shape(1) != channels) {
      throw std::invalid_argument(
          "paged_short_conv: residual must match x shape [total_tokens, channels]");
    }
    if (residual->dtype() != x.dtype() && residual->dtype() != float32) {
      throw std::invalid_argument(
          "paged_short_conv: residual dtype must match x or be float32");
    }
  }

  // Never materialize `cache`: it aliases shared paged storage.
  std::vector<array> prim_inputs = {
      cache,
      contiguous(x),
      contiguous(weight),
      contiguous(cu_seqlens),
      contiguous(history_slots),
      contiguous(slot_mapping),
  };
  if (has_dynamic) {
    prim_inputs.push_back(contiguous(*dynamic_weight));
  }
  if (has_residual) {
    prim_inputs.push_back(contiguous(*residual));
  }

  auto prim = std::make_shared<PagedShortConvPrimitive>(
      default_stream(Device::gpu),
      kernel_size,
      num_heads,
      divisor,
      has_dynamic,
      has_residual,
      weight.dtype() == float32,
      has_dynamic && dynamic_weight->dtype() == float32,
      has_residual && residual->dtype() == float32,
      output_f32);
  const Dtype out_dt = output_f32 ? float32 : x.dtype();
  auto outputs = array::make_arrays(
      {x.shape(), cache.shape()},
      {out_dt, cache.dtype()},
      prim,
      std::move(prim_inputs));
  return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]));
}
