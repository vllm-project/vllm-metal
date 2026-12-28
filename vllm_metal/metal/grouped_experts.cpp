// SPDX-License-Identifier: Apache-2.0
// MLX graph adapters for grouped quantized MoE shaders shared with PyTorch MPS.
#include "ops_internal.h"

namespace {

// Must match kMaxTileExperts in expert_tiles.metal.
constexpr int kMaxTileExperts = 1024;
// Two 32-lane SIMD groups per projection threadgroup.
constexpr int kProjectionThreads = 64;

std::string format_tag(int bits, int group_size, bool affine) {
  if (affine) {
    if (bits == 4 && (group_size == 32 || group_size == 64 || group_size == 128)) {
      return "affine_g" + std::to_string(group_size);
    }
  } else if (bits == 4 && group_size == 32) {
    return "mxfp4";
  } else if (bits == 4 && group_size == 16) {
    return "nvfp4";
  } else if (bits == 8 && group_size == 32) {
    return "mxfp8";
  }
  throw std::invalid_argument(
      "grouped_projection: unsupported quantization format (bits=" +
      std::to_string(bits) + ", group_size=" + std::to_string(group_size) +
      ", affine=" + (affine ? "true" : "false") + ")");
}

void validate_offsets(
    const char* label,
    const std::optional<array>& offsets,
    const array& scales,
    int experts,
    int bits,
    int group_size,
    bool affine) {
  if (affine) {
    if (!offsets || offsets->shape() != scales.shape() ||
        offsets->dtype() != scales.dtype()) {
      throw std::invalid_argument(
          std::string("grouped_projection: affine ") + label +
          " must match scales shape and dtype");
    }
  } else if (bits == 4 && group_size == 16) {
    if (!offsets || offsets->ndim() != 1 || offsets->shape(0) != experts ||
        offsets->dtype() != float32) {
      throw std::invalid_argument(
          std::string("grouped_projection: NVFP4 ") + label +
          " must be float32 [experts]");
    }
  } else if (offsets.has_value()) {
    throw std::invalid_argument(
        std::string("grouped_projection: MXFP format does not accept ") + label);
  }
}

class ExpertTilesPrimitive : public Primitive {
 public:
  ExpertTilesPrimitive(Stream stream, int experts, int tile_rows)
      : Primitive(stream), experts_(experts), tile_rows_(tile_rows) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("ExpertTilesPrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    const array& routes = inputs[0];
    const int n = static_cast<int>(routes.shape(0));
    const int threads = ((std::max(experts_, n) + 31) / 32) * 32;
    const std::string kname = "pack_expert_tiles_r" +
        std::to_string(tile_rows_) +
        (routes.dtype() == int32 ? "_i32" : "_u32");

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("grouped_experts_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});
    check_threadgroup_size(kernel, threads, kname);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(routes, 0);
    enc.set_output_array(outputs[0], 1);
    const uint32_t n_u32 = static_cast<uint32_t>(n);
    const uint32_t experts_u32 = static_cast<uint32_t>(experts_);
    enc.set_bytes(n_u32, 2);
    enc.set_bytes(experts_u32, 3);
    enc.dispatch_threadgroups(
        MTL::Size::Make(1, 1, 1), MTL::Size::Make(threads, 1, 1));
  }

  const char* name() const override { return "ExpertTilesPrimitive"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const ExpertTilesPrimitive*>(&other);
    return rhs && rhs->experts_ == experts_ && rhs->tile_rows_ == tile_rows_;
  }

 private:
  int experts_;
  int tile_rows_;
};

class GroupedProjectionPrimitive : public Primitive {
 public:
  GroupedProjectionPrimitive(
      Stream stream,
      int bits,
      int group_size,
      bool affine,
      int lane_width,
      int rows_per_input,
      int tile_rows,
      bool paired)
      : Primitive(stream),
        bits_(bits),
        group_size_(group_size),
        affine_(affine),
        lane_width_(lane_width),
        rows_per_input_(rows_per_input),
        tile_rows_(tile_rows),
        paired_(paired) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GroupedProjectionPrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    for (auto& out : outputs) {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    const array& x = inputs[0];
    const array& tiles = inputs[1];
    const array& w = inputs[2];
    const int k = static_cast<int>(x.shape(1));
    const int n = static_cast<int>(w.shape(1));
    const int capacity =
        (static_cast<int>(tiles.shape(0)) - 1) / (tile_rows_ + 1);
    const std::string kname =
        std::string(paired_ ? "grouped_projection_pair_" : "grouped_projection_") +
        format_tag(bits_, group_size_, affine_) + "_p" +
        std::to_string(lane_width_) + "_" + dtype_to_metal(x.dtype());

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("grouped_experts_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});
    check_threadgroup_size(kernel, kProjectionThreads, kname);

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    if (!paired_) {
      for (int i = 0; i < 5; ++i) enc.set_input_array(inputs[i], i);
      enc.set_output_array(outputs[0], 5);
      enc.set_bytes(k, 6);
      enc.set_bytes(n, 7);
      enc.set_bytes(rows_per_input_, 8);
      enc.set_bytes(tile_rows_, 9);
    } else {
      for (int i = 0; i < 8; ++i) enc.set_input_array(inputs[i], i);
      enc.set_output_array(outputs[0], 8);
      enc.set_output_array(outputs[1], 9);
      enc.set_bytes(k, 10);
      enc.set_bytes(n, 11);
      enc.set_bytes(rows_per_input_, 12);
      enc.set_bytes(tile_rows_, 13);
    }
    const int out_blocks = (paired_ ? 2 : 1) * (n / 8);
    enc.dispatch_threadgroups(
        MTL::Size::Make(capacity, 1, out_blocks), MTL::Size::Make(32, 2, 1));
  }

  const char* name() const override { return "GroupedProjectionPrimitive"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const GroupedProjectionPrimitive*>(&other);
    return rhs && rhs->bits_ == bits_ && rhs->group_size_ == group_size_ &&
        rhs->affine_ == affine_ && rhs->lane_width_ == lane_width_ &&
        rhs->rows_per_input_ == rows_per_input_ &&
        rhs->tile_rows_ == tile_rows_ && rhs->paired_ == paired_;
  }

 private:
  int bits_;
  int group_size_;
  bool affine_;
  int lane_width_;
  int rows_per_input_;
  int tile_rows_;
  bool paired_;
};

}  // namespace

array pack_expert_tiles_primitive_fn(
    const array& routes, int experts, int tile_rows) {
  if (routes.ndim() != 1) {
    throw std::invalid_argument("pack_expert_tiles: routes must be 1-D");
  }
  const int n = routes.shape(0);
  if (n <= 0 || n > kMaxTileExperts || experts <= 0 ||
      experts > kMaxTileExperts) {
    throw std::invalid_argument(
        "pack_expert_tiles: expert and route counts must be in [1, 1024]");
  }
  if (tile_rows != 2 && tile_rows != 4) {
    throw std::invalid_argument("pack_expert_tiles: tile_rows must be 2 or 4");
  }
  auto s = default_stream(Device::gpu);
  array indices = routes;
  if (indices.dtype() != int32 && indices.dtype() != uint32) {
    if (!issubdtype(indices.dtype(), integer)) {
      throw std::invalid_argument(
          "pack_expert_tiles: routes must have an integer dtype");
    }
    indices = astype(indices, uint32, s);
  }
  const int capacity = (n + (tile_rows - 1) * std::min(experts, n)) / tile_rows;
  return array(
      {1 + capacity * (tile_rows + 1)},
      uint32,
      std::make_shared<ExpertTilesPrimitive>(s, experts, tile_rows),
      {contiguous(indices)});
}

std::vector<array> grouped_projection_primitive_fn(
    const array& x,
    const array& tiles,
    const array& w,
    const array& scales,
    int bits,
    int group_size,
    bool affine,
    int rows_per_input,
    int tile_rows,
    const std::optional<array>& offsets,
    const std::optional<array>& w2,
    const std::optional<array>& scales2,
    const std::optional<array>& offsets2) {
  if (x.ndim() != 2 || x.shape(0) <= 0 || x.shape(1) <= 0 ||
      (x.dtype() != float16 && x.dtype() != bfloat16)) {
    throw std::invalid_argument(
        "grouped_projection: x must be nonempty fp16/bf16 [rows, k]");
  }
  if (tile_rows != 2 && tile_rows != 4) {
    throw std::invalid_argument("grouped_projection: tile_rows must be 2 or 4");
  }
  if (tiles.ndim() != 1 || tiles.dtype() != uint32 || tiles.shape(0) <= 1 ||
      (tiles.shape(0) - 1) % (tile_rows + 1) != 0) {
    throw std::invalid_argument(
        "grouped_projection: tiles must be uint32 [1 + capacity * (tile_rows + 1)]");
  }
  if (rows_per_input <= 0) {
    throw std::invalid_argument(
        "grouped_projection: rows_per_input must be positive");
  }
  const int64_t routes64 = int64_t(x.shape(0)) * rows_per_input;
  if (routes64 <= 0 || routes64 > kMaxTileExperts) {
    throw std::invalid_argument(
        "grouped_projection: total routes must be in [1, 1024]");
  }
  const int routes = static_cast<int>(routes64);

  // Validates (bits, group_size, affine).
  (void)format_tag(bits, group_size, affine);

  const int k = x.shape(1);
  if (w.ndim() != 3 || w.dtype() != uint32 || w.shape(0) <= 0 ||
      w.shape(0) > kMaxTileExperts || w.shape(1) <= 0 || w.shape(1) % 8 != 0 ||
      int64_t(w.shape(2)) * 32 != int64_t(k) * bits || k % group_size != 0) {
    throw std::invalid_argument(
        "grouped_projection: w must be uint32 [experts, n, k * bits / 32] "
        "with n % 8 == 0 and k % group_size == 0");
  }
  const int experts = w.shape(0);
  const int n = w.shape(1);
  const int pack = 32 / bits;
  const int lane_width = (w.shape(2) % 64 == 0) ? (2 * pack) : pack;
  if (tile_rows * lane_width > 32) {
    throw std::invalid_argument(
        "grouped_projection: tile_rows * lane_width exceeds 32 values per lane");
  }

  const Dtype expected_scale_dt = affine ? x.dtype() : uint8;
  if (scales.ndim() != 3 || scales.shape(0) != experts ||
      scales.shape(1) != n || scales.shape(2) != k / group_size ||
      scales.dtype() != expected_scale_dt) {
    throw std::invalid_argument(
        "grouped_projection: scales must match [experts, n, k / group_size] "
        "and format dtype");
  }
  validate_offsets("offsets", offsets, scales, experts, bits, group_size, affine);

  const bool paired = w2.has_value();
  if (!paired) {
    if (scales2.has_value() || offsets2.has_value()) {
      throw std::invalid_argument(
          "grouped_projection: scales2/offsets2 require w2");
    }
  } else {
    if (!scales2.has_value() || w2->shape() != w.shape() ||
        w2->dtype() != uint32 || scales2->shape() != scales.shape() ||
        scales2->dtype() != scales.dtype()) {
      throw std::invalid_argument(
          "grouped_projection: paired projection must match primary shape and dtype");
    }
    validate_offsets(
        "offsets2", offsets2, *scales2, experts, bits, group_size, affine);
  }

  auto s = default_stream(Device::gpu);
  array cx = contiguous(x);
  array ctiles = contiguous(tiles);
  array cw = contiguous(w);
  array cscales = contiguous(scales);
  array coffsets = offsets ? contiguous(*offsets) : cscales;

  std::vector<array> prim_inputs = {cx, ctiles, cw, cscales, coffsets};
  std::vector<Shape> out_shapes = {{routes, n}};
  std::vector<Dtype> out_dtypes = {x.dtype()};
  if (paired) {
    array cw2 = contiguous(*w2);
    array cscales2 = contiguous(*scales2);
    array coffsets2 = offsets2 ? contiguous(*offsets2) : cscales2;
    prim_inputs.push_back(std::move(cw2));
    prim_inputs.push_back(std::move(cscales2));
    prim_inputs.push_back(std::move(coffsets2));
    out_shapes.push_back({routes, n});
    out_dtypes.push_back(x.dtype());
  }

  auto prim = std::make_shared<GroupedProjectionPrimitive>(
      s, bits, group_size, affine, lane_width, rows_per_input, tile_rows, paired);
  return array::make_arrays(
      out_shapes, out_dtypes, std::move(prim), std::move(prim_inputs));
}
