// SPDX-License-Identifier: Apache-2.0
// Inkling short convolution over paged per-token input history.
#include "ops_internal.h"
#include <cmath>

class InklingShortConvPrimitive : public Primitive {
 public:
  InklingShortConvPrimitive(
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
    throw std::runtime_error("InklingShortConvPrimitive only supports GPU");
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
        "inkling_short_conv_" + dtype_to_metal(x.dtype()) +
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

  const char* name() const override { return "InklingShortConv"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const InklingShortConvPrimitive*>(&other);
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

std::tuple<array, array> inkling_short_conv_primitive_fn(
    const array& x, const array& cache, const array& weight,
    const array& cu_seqlens, const array& history_slots,
    const array& slot_mapping, float divisor,
    const array* dynamic_weight, const array* residual,
    bool output_f32, int num_heads) {
  if (x.ndim() != 2 || x.shape(1) <= 0) {
    throw std::invalid_argument(
        "inkling_short_conv: x must be 2-D [total_tokens, channels] with channels > 0");
  }
  if (x.dtype() != float16 && x.dtype() != bfloat16) {
    throw std::invalid_argument(
        "inkling_short_conv: x dtype must be float16 or bfloat16");
  }
  if (cache.ndim() < 3 || cache.shape(0) <= 0 || cache.shape(1) <= 0) {
    throw std::invalid_argument(
        "inkling_short_conv: cache must be [num_blocks, block_size, ...] with positive dimensions");
  }
  if (cache.dtype() != float16 && cache.dtype() != bfloat16) {
    throw std::invalid_argument(
        "inkling_short_conv: cache dtype must be float16 or bfloat16");
  }
  const int total_tokens = x.shape(0);
  const int channels = x.shape(1);
  size_t inner_elems = 1;
  for (int axis = cache.ndim() - 1; axis >= 2; --axis) {
    if (cache.shape(axis) <= 0 ||
        (cache.shape(axis) != 1 &&
         cache.strides()[axis] != static_cast<int64_t>(inner_elems))) {
      throw std::invalid_argument(
          "inkling_short_conv: cache token rows must be contiguous");
    }
    inner_elems *= static_cast<size_t>(cache.shape(axis));
  }
  if (inner_elems != static_cast<size_t>(channels)) {
    throw std::invalid_argument(
        "inkling_short_conv: cache row width must match x channels");
  }
  if (!std::isfinite(divisor) || divisor <= 0.0f) {
    throw std::invalid_argument("inkling_short_conv: divisor must be finite and positive");
  }
  if (cu_seqlens.ndim() != 1 || cu_seqlens.dtype() != int32 ||
      cu_seqlens.shape(0) < 1) {
    throw std::invalid_argument(
        "inkling_short_conv: cu_seqlens must be 1-D int32 with length >= 1");
  }
  const int num_requests = cu_seqlens.shape(0) - 1;
  if (total_tokens > 0 && num_requests <= 0) {
    throw std::invalid_argument(
        "inkling_short_conv: non-empty x requires at least one request in cu_seqlens");
  }
  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int32 ||
      slot_mapping.shape(0) != total_tokens) {
    throw std::invalid_argument(
        "inkling_short_conv: slot_mapping must be 1-D int32 matching total_tokens");
  }
  if (weight.dtype() != x.dtype() && weight.dtype() != float32) {
    throw std::invalid_argument(
        "inkling_short_conv: weight dtype must match x or be float32");
  }

  const bool has_dynamic = dynamic_weight != nullptr;
  int kernel_size = 0;
  if (has_dynamic) {
    if (num_heads <= 0 || channels % num_heads != 0) {
      throw std::invalid_argument(
          "inkling_short_conv: dynamic convolution requires num_heads > 0 dividing channels");
    }
    if (weight.ndim() != 2 || weight.shape(0) < 1 ||
        weight.shape(1) != channels) {
      throw std::invalid_argument(
          "inkling_short_conv: dynamic static_weight must have shape [kernel_size, channels]");
    }
    kernel_size = weight.shape(0);
    if (dynamic_weight->dtype() != x.dtype() &&
        dynamic_weight->dtype() != float32) {
      throw std::invalid_argument(
          "inkling_short_conv: dynamic_weight dtype must match x or be float32");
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
          "inkling_short_conv: dynamic_weight must be [total_tokens, num_heads * kernel_size] "
          "or [total_tokens, num_heads, kernel_size]");
    }
  } else {
    if (num_heads != 0) {
      throw std::invalid_argument(
          "inkling_short_conv: num_heads must be 0 when dynamic_weight is omitted");
    }
    const bool weight_2d = weight.ndim() == 2 && weight.shape(0) == channels &&
        weight.shape(1) >= 1;
    const bool weight_3d = weight.ndim() == 3 && weight.shape(0) == channels &&
        weight.shape(1) >= 1 && weight.shape(2) == 1;
    if (!weight_2d && !weight_3d) {
      throw std::invalid_argument(
          "inkling_short_conv: static weight must be [channels, kernel_size] or "
          "[channels, kernel_size, 1]");
    }
    kernel_size = weight.shape(1);
  }

  if (history_slots.ndim() != 2 || history_slots.dtype() != int32 ||
      history_slots.shape(0) != num_requests ||
      history_slots.shape(1) != kernel_size - 1) {
    throw std::invalid_argument(
        "inkling_short_conv: history_slots must be int32 [num_requests, kernel_size - 1]");
  }

  const bool has_residual = residual != nullptr;
  if (has_residual) {
    if (residual->ndim() != 2 || residual->shape(0) != total_tokens ||
        residual->shape(1) != channels) {
      throw std::invalid_argument(
          "inkling_short_conv: residual must match x shape [total_tokens, channels]");
    }
    if (residual->dtype() != x.dtype() && residual->dtype() != float32) {
      throw std::invalid_argument(
          "inkling_short_conv: residual dtype must match x or be float32");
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

  auto prim = std::make_shared<InklingShortConvPrimitive>(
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
