// SPDX-License-Identifier: Apache-2.0
// GDN state scatter, recurrent scan and decode convolution primitives.
#include "ops_internal.h"
// ---------------------------------------------------------------------------
// GDN state scatter — in-place paged state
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

    auto& enc = kv_cache_command_encoder(s);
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
    // dispatch_threads launches exactly `lanes` threads along x. Rounding up
    // to whole threadgroups would write past the end of a row.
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

// ---------------------------------------------------------------------------
// Recurrent scan — in-place paged state of GDN, KDA and Mamba-2
// ---------------------------------------------------------------------------

// Each request's tokens advance the state in its own pool slot. Like the decode
// convolution, the pool output aliases its input, so callers rebind it to order
// later reads. With in_place=false the pool is only read, and the new rows come
// back compact, one per request.

constexpr int kScanSimdWidth = 32;
constexpr int kScanMaxKeyDim = 256;  // eight floats per lane
// Packed layout: eight value rows share a SIMD group, 32 floats per lane.
constexpr int kScanPackedKeyDim = 128;
constexpr int kScanPackedRows = 8;

class RecurrentScanPrimitive : public Primitive {
 public:
  RecurrentScanPrimitive(Stream stream, bool read_back, bool in_place)
      : Primitive(stream), read_back_(read_back), in_place_(in_place) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("RecurrentScanPrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs:  0=q, 1=k [L,Hk,Dk]; 2=v [L,Hv,Dv]; 3=g [L,Hv] or [L,Hk,Dk], 4=beta [L,Hv];
    //          5=pool [slot,Hv,Dv,Dk], with physical page gaps;
    //          6=cu_seqlens [B+1]; 7=slots [B]; 8=skip [Hv], optional.
    // outputs: 0=y [L,Hv,Dv]; 1=pool (aliases input 5) or rows [B,Hv,Dv,Dk]
    const auto& q = inputs[0];
    const auto& v = inputs[2];
    const auto& pool = inputs[5];
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    if (in_place_)
      outputs[1].copy_shared_buffer(pool);
    else
      outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    int num_requests = inputs[7].shape(0);
    if (num_requests == 0) return;
    int Hk = q.shape(1), Dk = q.shape(2), Hv = v.shape(1), Dv = v.shape(2);
    bool has_skip = inputs.size() > 8;
    bool vector_gate = inputs[3].ndim() == 3;
    bool one_token = q.shape(0) == num_requests;  // no request is empty
    // Packing gains nothing at one token each.
    bool packed =
        !one_token && Dk == kScanPackedKeyDim && Dv % kScanPackedRows == 0;

    auto name = "recurrent_scan_" + dtype_to_metal(q.dtype()) + "_state_" +
        dtype_to_metal(pool.dtype()) + (packed ? "_packed" : "");
    auto hash_name = name;
    for (int value : {Hk, Hv, Dk, Dv, int(read_back_), int(in_place_),
                      int(one_token), int(has_skip), int(vector_gate)})
      hash_name += "_" + std::to_string(value);
    auto s = stream();
    auto& device = metal::device(s.device);
    // Head counts and widths are fixed per model: specialize the pipeline on them.
    auto* kernel = device.get_kernel(
        name, device.get_library("gdn_kern"), hash_name,
        {{&Hk, MTL::DataType::DataTypeInt, 20},
         {&Hv, MTL::DataType::DataTypeInt, 21},
         {&Dk, MTL::DataType::DataTypeInt, 22},
         {&Dv, MTL::DataType::DataTypeInt, 23},
         {&read_back_, MTL::DataType::DataTypeBool, 24},
         {&in_place_, MTL::DataType::DataTypeBool, 25},
         {&one_token, MTL::DataType::DataTypeBool, 26},
         {&has_skip, MTL::DataType::DataTypeBool, 27},
         {&vector_gate, MTL::DataType::DataTypeBool, 28}});
    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 6; ++i) enc.set_input_array(inputs[i], i);
    enc.set_output_array(outputs[1], 6);
    enc.set_input_array(inputs[6], 7);
    enc.set_input_array(inputs[7], 8);
    if (has_skip) enc.set_input_array(inputs[8], 9);
    enc.set_output_array(outputs[0], 10);
    enc.set_bytes(num_requests, 11);
    // Only the slot stride varies: vLLM keeps the row inside a slot dense.
    int64_t state_stride = pool.strides()[0];
    enc.set_bytes(state_stride, 12);
    int rows_per_simdgroup = packed ? kScanPackedRows : 1;
    // Small threadgroups spread a long prompt over all GPU cores.
    int simdgroups_per_threadgroup = packed ? 1 : 4;
    enc.dispatch_threads(
        MTL::Size::Make(
            kScanSimdWidth, Dv / rows_per_simdgroup, num_requests * Hv),
        MTL::Size::Make(kScanSimdWidth, simdgroups_per_threadgroup, 1));
  }

  const char* name() const override { return "RecurrentScanPrimitive"; }
  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const RecurrentScanPrimitive*>(&other);
    return rhs && rhs->read_back_ == read_back_ && rhs->in_place_ == in_place_;
  }

 private:
  bool read_back_;
  bool in_place_;
};

std::tuple<array, array> recurrent_scan_primitive_fn(
    const array& q, const array& k, const array& v, const array& g,
    const array& beta, const array& pool, const array& cu_seqlens,
    const array& slots, bool read_back, const std::optional<array>& skip,
    bool in_place) {
  const bool vector_gate = g.ndim() == 3;  // one decay per key element, as in KDA
  if (q.ndim() != 3 || k.shape() != q.shape() || v.ndim() != 3 ||
      v.shape(0) != q.shape(0) || pool.ndim() != 4 ||
      beta.shape() != Shape{v.shape(0), v.shape(1)} ||
      g.shape() != (vector_gate ? q.shape() : beta.shape()) ||
      slots.ndim() != 1 || slots.dtype() != int32 ||
      cu_seqlens.shape() != Shape{slots.shape(0) + 1} ||
      cu_seqlens.dtype() != int32 || (skip && skip->shape() != Shape{v.shape(1)}))
    throw std::invalid_argument(
        "recurrent_scan: expected q/k [L,Hk,Dk], v [L,Hv,Dv], beta [L,Hv], "
        "g [L,Hv] or [L,Hk,Dk], "
        "pool [slot,Hv,Dv,Dk], int32 cu_seqlens [B+1] and slots [B], skip [Hv]");
  int Hk = q.shape(1), Dk = q.shape(2), Hv = v.shape(1), Dv = v.shape(2);
  if (Dk <= 0 || Dk > kScanMaxKeyDim || Dk % kScanSimdWidth != 0 || Hk <= 0 ||
      Hv % Hk != 0 || pool.shape(1) != Hv || pool.shape(2) != Dv ||
      pool.shape(3) != Dk)
    throw std::invalid_argument(
        "recurrent_scan: Dk must be a multiple of 32 up to 256, Hv a multiple "
        "of Hk, and the pool rows [Hv,Dv,Dk]");
  auto is_float = [](Dtype dt) {
    return dt == float32 || dt == float16 || dt == bfloat16;
  };
  if (k.dtype() != q.dtype() || v.dtype() != q.dtype() || !is_float(q.dtype()) ||
      !is_float(pool.dtype()) || g.dtype() != float32 || beta.dtype() != float32)
    throw std::invalid_argument(
        "recurrent_scan: q/k/v share fp32/fp16/bf16, g and beta are fp32, and "
        "the pool is fp32/fp16/bf16");
  // Never materialize the pool: that would break shared cache storage.
  std::vector<array> inputs = {
      contiguous(q), contiguous(k), contiguous(v), contiguous(g),
      contiguous(beta), pool, contiguous(cu_seqlens), contiguous(slots)};
  if (skip) inputs.push_back(contiguous(astype(*skip, q.dtype())));
  auto rows = in_place ? pool.shape() : Shape{slots.shape(0), Hv, Dv, Dk};
  auto prim = std::make_shared<RecurrentScanPrimitive>(
      default_stream(Device::gpu), read_back, in_place);
  auto outputs = array::make_arrays(
      {v.shape(), rows}, {q.dtype(), pool.dtype()}, prim, inputs);
  return {std::move(outputs[0]), std::move(outputs[1])};
}

class GDNConv1dUpdatePrimitive : public Primitive {
 public:
  using Primitive::Primitive;

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GDNConv1dUpdatePrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    const auto& x = inputs[0];
    const auto& pool = inputs[1];  // [slot, history, channel], with physical page gaps.
    const auto& weight = inputs[2];
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(pool);
    if (x.size() == 0) return;

    auto name = "gdn_conv1d_update_" + dtype_to_metal(x.dtype());
    if (pool.dtype() != x.dtype()) name += "_state_" + dtype_to_metal(pool.dtype());
    auto s = stream();
    auto& device = metal::device(s.device);
    auto* kernel = device.get_kernel(name, device.get_library("gdn_kern"), name, {});
    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_input_array(weight, 2);
    enc.set_input_array(inputs[3], 3);
    enc.set_output_array(outputs[0], 4);
    const int channels = x.shape(1);
    int64_t layout[] = {pool.strides()[0], pool.strides()[2], pool.strides()[1],
                        x.strides()[0], channels, weight.shape(1)};
    enc.set_bytes(layout, 6, 5);
    enc.dispatch_threads(MTL::Size::Make(channels, x.shape(0), 1),
                         MTL::Size::Make(std::min(256, channels), 1, 1));
  }

  const char* name() const override { return "GDNConv1dUpdatePrimitive"; }
  bool is_equivalent(const Primitive&) const override { return true; }
};

std::tuple<array, array> gdn_conv1d_update_primitive_fn(
    const array& x, const array& pool, const array& weight, const array& slots) {
  if (x.ndim() != 2 || pool.ndim() != 3 || weight.ndim() != 2 ||
      pool.shape(2) != x.shape(1) || weight.shape(0) != x.shape(1) ||
      weight.shape(1) != pool.shape(1) + 1)
    throw std::invalid_argument(
        "gdn_conv1d_update: expected x [B,C], pool [slots,K-1,C], weight [C,K]");
  if (slots.ndim() != 1 || slots.dtype() != int32 || slots.shape(0) != x.shape(0))
    throw std::invalid_argument("gdn_conv1d_update: expected one int32 slot per row");
  if ((pool.dtype() != float32 && pool.dtype() != float16 && pool.dtype() != bfloat16) ||
      (x.dtype() != float32 && x.dtype() != pool.dtype()) || weight.dtype() != x.dtype())
    throw std::invalid_argument("gdn_conv1d_update: invalid input or state dtype");

  // Only the activation is fresh. Preserve the external pool's offset and strides.
  auto prim = std::make_shared<GDNConv1dUpdatePrimitive>(default_stream(Device::gpu));
  auto outputs = array::make_arrays(
      {x.shape(), pool.shape()}, {x.dtype(), pool.dtype()}, prim,
      {contiguous(x), pool, contiguous(weight), contiguous(slots)});
  return {std::move(outputs[0]), std::move(outputs[1])};
}
