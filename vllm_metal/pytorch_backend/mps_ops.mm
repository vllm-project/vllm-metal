// SPDX-License-Identifier: Apache-2.0
// Host-only launcher for the SAME shaders used by metal/paged_attention.cpp.
// Encode on PyTorch's stream so projections, KV writes and attention are ordered
// without a framework bridge, a CPU round trip, or a per-layer GPU wait.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/native/mps/OperationUtils.h>
#include <atomic>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "../metal/metal_device.h"
#include "../metal/paged_attention_kernels.h"

using at::Tensor;
namespace kernels = vllm_metal::kernels;
namespace hardware = vllm_metal::hardware;

constexpr int kPartitionSize = VLLM_METAL_PARTITION_SIZE;

static bool nax_supported() {
  auto device = at::mps::getCurrentMPSStream()->device();
  return hardware::nax_supported(
      [device supportsFamily:static_cast<MTLGPUFamily>(hardware::kApple10)]);
}

// Tests inject aligned and unaligned limits through
// `_override_max_buffer_length_for_test`; -1 restores the device value.
static std::atomic<int64_t> g_test_max_buffer_length{-1};

static size_t max_buffer_length() {
  const int64_t override =
      g_test_max_buffer_length.load(std::memory_order_relaxed);
  if (override > 0) return static_cast<size_t>(override);
  return [at::mps::getCurrentMPSStream()->device() maxBufferLength];
}

static void override_max_buffer_length_for_test(int64_t nbytes) {
  if (nbytes != -1 && nbytes <= 0)
    throw std::invalid_argument(
        "test max buffer length override must be -1 or positive (got " +
        std::to_string(nbytes) + ")");
  g_test_max_buffer_length.store(nbytes, std::memory_order_relaxed);
}

class PagedAttention {
  id<MTLLibrary> library_;
  id<MTLLibrary> nax_library_ = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
  int gpu_cores_;

  id<MTLComputePipelineState> pipeline(const std::string& name, bool nax_split = false) {
    const auto key = nax_split ? name + "_split" : name;
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    auto constants = [[MTLFunctionConstantValues alloc] init];
    bool no = false;
    for (NSUInteger i : {10, 40, 120, 130, 141, 150, 151, 160, 170})
      [constants setConstantValue:&no type:MTLDataTypeBool atIndex:i];
    int zero = 0;
    [constants setConstantValue:&zero type:MTLDataTypeInt atIndex:140];
    [constants setConstantValue:&nax_split type:MTLDataTypeBool atIndex:42];
    auto lib = name.find("paged_attention_nax_") == 0 ? nax_library_ : library_;
    NSError* error = nil;
    auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                       constantValues:constants error:&error];
    [constants release];
    TORCH_CHECK(fn, "MPS attention function ", name, ": ",
                error ? error.localizedDescription.UTF8String : "missing function");
    auto pso = [at::mps::getCurrentMPSStream()->device()
        newComputePipelineStateWithFunction:fn error:&error];
    [fn release];
    TORCH_CHECK(pso, "MPS attention pipeline: ", error.localizedDescription.UTF8String);
    pipelines_[key] = pso;
    return pso;
  }

  id<MTLComputePipelineState> gqa_decode_pipeline(
      const std::string& name, bool split, int kv_splits, bool use_softcap,
      bool unit_stride) {
    const auto key = name + (split ? "_p1" : "_p0") +
        "_ks" + std::to_string(kv_splits) +
        (use_softcap ? "_sc1" : "_sc0") +
        (unit_stride ? "_us1" : "_us0");
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    auto constants = [[MTLFunctionConstantValues alloc] init];
    bool no = false;
    int zero = 0;
    [constants setConstantValue:&split type:MTLDataTypeBool atIndex:10];
    [constants setConstantValue:&kv_splits type:MTLDataTypeInt atIndex:15];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:40];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:130];
    [constants setConstantValue:&zero type:MTLDataTypeInt atIndex:140];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:141];
    [constants setConstantValue:&use_softcap type:MTLDataTypeBool atIndex:160];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:170];
    [constants setConstantValue:&unit_stride type:MTLDataTypeBool atIndex:180];
    NSError* error = nil;
    auto fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                             constantValues:constants error:&error];
    [constants release];
    TORCH_CHECK(fn, "MPS GQA decode function ", name, ": ",
                error ? error.localizedDescription.UTF8String : "missing function");
    auto pso = [at::mps::getCurrentMPSStream()->device()
        newComputePipelineStateWithFunction:fn error:&error];
    [fn release];
    TORCH_CHECK(pso, "MPS GQA decode pipeline: ", error.localizedDescription.UTF8String);
    pipelines_[key] = pso;
    return pso;
  }

  id<MTLComputePipelineState> gqa_reduce_pipeline(
      const std::string& name, bool windowed, bool runtime_psize) {
    const auto key = name + (windowed ? "_vw1" : "_vw0") +
        (runtime_psize ? "_rp1" : "_rp0");
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    auto constants = [[MTLFunctionConstantValues alloc] init];
    bool no = false;
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:40];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:130];
    [constants setConstantValue:&no type:MTLDataTypeBool atIndex:141];
    [constants setConstantValue:&windowed type:MTLDataTypeBool atIndex:150];
    [constants setConstantValue:&runtime_psize type:MTLDataTypeBool atIndex:151];
    NSError* error = nil;
    auto fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                             constantValues:constants error:&error];
    [constants release];
    TORCH_CHECK(fn, "MPS reduce function ", name, ": ",
                error ? error.localizedDescription.UTF8String : "missing function");
    auto pso = [at::mps::getCurrentMPSStream()->device()
        newComputePipelineStateWithFunction:fn error:&error];
    [fn release];
    TORCH_CHECK(pso, "MPS reduce pipeline: ", error.localizedDescription.UTF8String);
    pipelines_[key] = pso;
    return pso;
  }

  static void buffer(id<MTLComputeCommandEncoder> enc, int i, const Tensor& t) {
    [enc setBuffer:at::native::mps::getMTLBufferStorage(t)
            offset:t.storage_offset() * t.element_size() atIndex:i];
  }
  template<typename T>
  static void scalar(id<MTLComputeCommandEncoder> enc, int i, T value) {
    [enc setBytes:&value length:sizeof(T) atIndex:i];
  }

 public:
  PagedAttention(const std::string& path, const std::string& nax_path, int gpu_cores)
      : gpu_cores_(gpu_cores) {
    @autoreleasepool {
      auto device = at::mps::getCurrentMPSStream()->device();
      NSError* error = nil;
      library_ = [device newLibraryWithURL:[NSURL fileURLWithPath:
          [NSString stringWithUTF8String:path.c_str()]] error:&error];
      TORCH_CHECK(library_, "Cannot load paged attention metallib: ",
                  error.localizedDescription.UTF8String);
      if (!nax_path.empty()) {
        nax_library_ = [device newLibraryWithURL:[NSURL fileURLWithPath:
            [NSString stringWithUTF8String:nax_path.c_str()]] error:&error];
        if (!nax_library_)
          TORCH_WARN("Cannot load NAX metallib; using the non-NAX fallback: ",
                     error.localizedDescription.UTF8String);
      }
    }
  }
  ~PagedAttention() {
    for (auto& p : pipelines_) [p.second release];
    [library_ release];
    [nax_library_ release];
  }

  void forward(const Tensor& q, const std::optional<Tensor>& k,
               const std::optional<Tensor>& v, const Tensor& kc,
               const Tensor& vc, const Tensor& slots, const Tensor& blocks,
               const Tensor& lens, const Tensor& cu, const Tensor& out,
               int max_seq_len, double scale, int sliding_window,
               double softcap, int window_seqlen_q,
               const kernels::NaxBatch* batch) {
    for (auto* t : {&q, &kc, &vc, &slots, &blocks, &lens, &cu, &out})
      TORCH_CHECK(t->is_mps(), "All paged attention buffers must be on MPS");
    const int head_size = q.dim() == 3 ? static_cast<int>(q.size(2)) : 0;
    const auto tile_cfg = kernels::select_tile_config(head_size);
    TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && tile_cfg.has_value(),
                "MPS attention requires contiguous Q with a supported head_dim");
    TORCH_CHECK(kc.dim() == 4 &&
                (kc.size(1) == 8 || kc.size(1) == 16 || kc.size(1) == 32) &&
                kc.size(3) == head_size &&
                kc.stride(3) == 1 && vc.strides() == kc.strides() && kc.sizes() == vc.sizes(),
                "MPS attention requires [blocks,8/16/32,kv_heads,head_dim] KV");
    const int block_size = kc.size(1);
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "Experimental MPS attention requires fp16 or bf16");
    for (auto* t : {&kc, &vc, &out})
      TORCH_CHECK(t->scalar_type() == q.scalar_type(), "Q/K/V/cache/output dtype mismatch");
    TORCH_CHECK(slots.scalar_type() == at::kLong && blocks.scalar_type() == at::kInt &&
                lens.scalar_type() == at::kInt && cu.scalar_type() == at::kInt,
                "Invalid attention metadata dtype");
    TORCH_CHECK(slots.is_contiguous() && blocks.is_contiguous() &&
                lens.is_contiguous() && cu.is_contiguous(),
                "Attention metadata must be contiguous");
    const int tokens = q.size(0), heads = q.size(1), kv_heads = kc.size(2);
    const int seqs = lens.numel();
    const int kv_tokens = slots.numel();
    TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() &&
                blocks.dim() == 2 && blocks.size(0) == seqs &&
                cu.numel() == seqs + 1 && (tokens == 0 || seqs > 0) &&
                heads > 0 && kv_heads > 0 && heads % kv_heads == 0,
                "Inconsistent attention shapes/strides");
    TORCH_CHECK(k.has_value() == v.has_value(),
                "Key and value must both be provided or both be omitted");
    if (kv_tokens > 0) {
      TORCH_CHECK(k.has_value(),
                  "Non-empty slot_mapping requires key and value tensors");
      TORCH_CHECK(k->is_mps() && v->is_mps(),
                  "All paged attention buffers must be on MPS");
      TORCH_CHECK(k->scalar_type() == q.scalar_type() &&
                      v->scalar_type() == q.scalar_type(),
                  "Q/K/V/cache/output dtype mismatch");
      TORCH_CHECK(k->sizes() == v->sizes() && k->dim() == 3 &&
                      k->size(0) == kv_tokens && k->size(1) == kv_heads &&
                      k->size(2) == head_size && k->stride(2) == 1 &&
                      k->stride(1) == head_size && v->stride(2) == 1 &&
                      v->stride(1) == head_size,
                  "Inconsistent KV shapes/strides");
    } else if (k.has_value()) {
      TORCH_CHECK(k->size(0) == 0 && v->size(0) == 0,
                  "Empty slot_mapping cannot be paired with non-empty key/value");
    }
    // Reuse the same GQA verification-window shader mode as the MLX launcher.
    const bool window = tokens > seqs && window_seqlen_q > 1 &&
        head_size <= VLLM_METAL_PA_WINDOW_MAX_HEAD;
    const int sub_windows = window
        ? (window_seqlen_q + kernels::kGqaWindowRows - 1) / kernels::kGqaWindowRows
        : 1;
    const bool prefill = tokens > seqs && !window;
    const bool nax = prefill && nax_library_ != nil &&
        (head_size == 64 || head_size == 96 || head_size == 128 ||
         head_size == 256 || head_size == 512);
    const int group_size = heads / kv_heads;
    const std::string dt = q.scalar_type() == at::kHalf ? "half" : "bfloat16_t";
    const auto cfg = *tile_cfg;
    id<MTLComputePipelineState> scatter =
        kv_tokens > 0 ? pipeline(kernels::reshape_and_cache_name(dt, dt)) : nil;

    const int cores = std::max(gpu_cores_, 14);
    if (!prefill) {
      const int64_t visible = std::max<int64_t>(
          0, sliding_window >= 0 ? std::min(max_seq_len, sliding_window) : max_seq_len);
      int psize = 256;
      int kv_splits = 1;
      if (!window && int64_t(seqs) * heads >= 33LL * cores && visible > 256) {
        psize = static_cast<int>(((visible + block_size - 1) / block_size) * block_size);
      } else {
        const int64_t work = int64_t(tokens) * (visible / 256);
        psize = (work * heads >= 33LL * cores) ? 256 : 128;
        if (!window) {
          kv_splits = kernels::select_gqa_kv_splits(
              heads, kv_heads, head_size, block_size, seqs, visible, cores);
        }
      }
      const bool long_split =
          kv_splits > 1 && !kernels::gqa_kv_splits_cover(kv_splits, visible);
      int parts = (!long_split && (kv_splits > 1 || visible <= 384))
          ? 1
          : static_cast<int>(std::max<int64_t>(1, (visible + psize - 1) / psize));
      while (parts > 1 &&
             kernels::paged_reduce_threadgroup_bytes(parts) > 24576) {
        psize = ((psize * 2 + block_size - 1) / block_size) * block_size;
        parts = static_cast<int>(std::max<int64_t>(1, (visible + psize - 1) / psize));
      }
      const bool split = parts > 1;
      if (split) kv_splits = 1;
      const bool use_softcap = softcap > 0.0;
      const size_t max_shmem = tokens > 2 ? 8448 : 16640;
      const int sub_group = kernels::select_gqa_sub_group(
          heads, kv_heads, kv_splits, head_size, max_shmem);
      const int num_head_groups = (heads + sub_group - 1) / sub_group;
      const int gqa_threads = 32 * sub_group * kv_splits;
      const int grid_z = window ? (seqs * sub_windows) : tokens;
      const bool unit_stride = kernels::gqa_use_unit_stride(
          heads, kv_heads, head_size);
      auto attn = gqa_decode_pipeline(
          window ? kernels::gqa_window_name(dt, head_size, block_size)
                 : kernels::gqa_decode_name(dt, head_size, block_size),
          split, kv_splits, use_softcap, unit_stride);
      TORCH_CHECK(static_cast<NSUInteger>(gqa_threads) <=
                      attn.maxTotalThreadsPerThreadgroup,
                  "MPS GQA attention needs ", gqa_threads,
                  " threads per threadgroup, but its pipeline allows ",
                  attn.maxTotalThreadsPerThreadgroup);
      id<MTLComputePipelineState> reduce = nil;
      Tensor tmp, sums, maxes;
      const bool windowed = sliding_window > 0;
      if (split) {
        tmp = at::empty({tokens, heads, parts, head_size}, q.options());
        sums = at::empty({tokens, heads, parts}, q.options().dtype(at::kFloat));
        maxes = at::empty_like(sums);
        reduce = gqa_reduce_pipeline(
            kernels::paged_reduce_kernel_name(dt, head_size, kPartitionSize),
            windowed, psize != kPartitionSize);
      }
      auto stream = at::mps::getCurrentMPSStream();
      at::mps::dispatch_sync_with_rethrow(stream->queue(), ^{
        @autoreleasepool {
          auto enc = stream->commandEncoder();
          if (kv_tokens > 0) {
            [enc setComputePipelineState:scatter];
            buffer(enc, 0, *k); buffer(enc, 1, *v);
            buffer(enc, 2, kc); buffer(enc, 3, vc); buffer(enc, 4, slots);
            scalar<int>(enc, 7, k->stride(0)); scalar<int>(enc, 8, v->stride(0));
            scalar<int>(enc, 9, kv_heads); scalar<int>(enc, 10, head_size);
            scalar<int>(enc, 11, block_size);
            scalar<int64_t>(enc, 12, kc.stride(0));
            scalar<int64_t>(enc, 13, kc.stride(1));
            scalar<int64_t>(enc, 14, kc.stride(2));
            [enc dispatchThreadgroups:MTLSizeMake(kv_tokens, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
          [enc setComputePipelineState:attn];
          if (!split && kv_splits > 1) {
            [enc setThreadgroupMemoryLength:
                kernels::gqa_kv_splits_threadgroup_bytes(sub_group, kv_splits, head_size)
                atIndex:0];
          }
          if (split) { buffer(enc, 0, sums); buffer(enc, 1, maxes); }
          buffer(enc, 2, split ? tmp : out); buffer(enc, 3, q);
          buffer(enc, 4, kc); buffer(enc, 5, vc);
          scalar<int>(enc, 6, heads);
          scalar<int>(enc, 8, kv_heads); scalar<float>(enc, 9, scale);
          if (use_softcap) scalar<float>(enc, 10, softcap);
          buffer(enc, 11, blocks); buffer(enc, 12, lens);
          scalar<int>(enc, 13, blocks.size(1));
          scalar<int>(enc, 15, heads * head_size);
          scalar<int>(enc, 16, kc.stride(0)); scalar<int>(enc, 17, kc.stride(2));
          scalar<int>(enc, 19, sliding_window);
          if (split) scalar<int>(enc, 20, psize);
          if (window) {
            buffer(enc, 22, cu);
            scalar<int>(enc, 23, sub_windows);
          }
          [enc dispatchThreadgroups:MTLSizeMake(split ? parts : 1,
                                                num_head_groups,
                                                grid_z)
              threadsPerThreadgroup:MTLSizeMake(gqa_threads, 1, 1)];
          if (split) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:reduce];
            [enc setThreadgroupMemoryLength:
                kernels::paged_reduce_threadgroup_bytes(parts) atIndex:0];
            buffer(enc, 0, out); buffer(enc, 1, sums); buffer(enc, 2, maxes);
            buffer(enc, 3, tmp); buffer(enc, 4, lens); scalar<int>(enc, 5, parts);
            buffer(enc, 7, cu); scalar<int>(enc, 8, seqs);
            if (windowed) scalar<int>(enc, 10, sliding_window);
            if (psize != kPartitionSize) scalar<int>(enc, 11, psize);
            [enc dispatchThreadgroups:MTLSizeMake(heads, tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      });
      return;
    }

    auto name = nax ? kernels::nax_name(dt, head_size, block_size)
                    : kernels::tiled_name(dt, head_size, block_size, cfg);
    const auto plan = nax ? kernels::plan_nax_prefill(
        heads, kv_heads, head_size, tokens, seqs, max_seq_len, sliding_window,
        hardware::detected_gpu_core_count(),
        batch ? *batch : kernels::NaxBatch{}) : kernels::NaxPlan{};
    const bool nax_split = plan.split();
    auto attn = pipeline(name, nax_split);
    id<MTLComputePipelineState> reduce = nil;
    Tensor nax_partial, nax_stats;
    if (nax_split) {
      const auto fp32 = q.options().dtype(at::kFloat);
      nax_partial = at::empty({plan.slots, heads, head_size}, fp32);
      nax_stats = at::empty({plan.slots, heads, 2}, fp32);
      reduce = pipeline(kernels::nax_split_reduce_name(dt));
    }
    auto stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^{
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        if (kv_tokens > 0) {
          [enc setComputePipelineState:scatter];
          buffer(enc, 0, *k); buffer(enc, 1, *v);
          buffer(enc, 2, kc); buffer(enc, 3, vc); buffer(enc, 4, slots);
          scalar<int>(enc, 7, k->stride(0)); scalar<int>(enc, 8, v->stride(0));
          scalar<int>(enc, 9, kv_heads); scalar<int>(enc, 10, head_size);
          scalar<int>(enc, 11, block_size);
          scalar<int64_t>(enc, 12, kc.stride(0));
          scalar<int64_t>(enc, 13, kc.stride(1));
          scalar<int64_t>(enc, 14, kc.stride(2));
          [enc dispatchThreadgroups:MTLSizeMake(kv_tokens, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:attn];
        buffer(enc, 2, out); buffer(enc, 3, q);
        buffer(enc, 4, kc); buffer(enc, 5, vc);
        scalar<int>(enc, 8, kv_heads); scalar<float>(enc, 9, scale);
        scalar<float>(enc, 10, softcap);
        buffer(enc, 11, blocks); buffer(enc, 12, lens);
        scalar<int>(enc, 13, blocks.size(1));
        scalar<int>(enc, 15, heads * head_size);
        scalar<int>(enc, 16, kc.stride(0)); scalar<int>(enc, 17, kc.stride(2));
        buffer(enc, 19, cu); scalar<int>(enc, 20, seqs);
        scalar<int>(enc, 21, sliding_window);
        scalar<int>(enc, 30, 0);  // q_block_offset: this launch covers every block.
        int grid_x = heads;
        int grid_y = tokens / cfg.BQ + seqs;
        int threads = cfg.NUM_THREADS;
        if (nax) {
          scalar<int>(enc, 7, group_size);
          grid_x = kv_heads;
          grid_y = nax_split ? plan.tiles
              : kernels::nax_pair_blocks(tokens, group_size, seqs, head_size);
          threads = kernels::kNaxThreads;
          if (nax_split) {
            buffer(enc, 23, nax_partial); buffer(enc, 24, nax_stats);
            [enc setBytes:plan.spans.data()
                length:plan.spans.size() * sizeof(kernels::NaxSpan) atIndex:25];
            scalar<int>(enc, 26, 0);
          }
        } else {
          [enc setThreadgroupMemoryLength:
              kernels::tiled_shared_bytes(cfg, head_size, q.element_size()) atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (nax_split) {
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:reduce];
          buffer(enc, 0, out);
          buffer(enc, 1, nax_partial); buffer(enc, 2, nax_stats);
          [enc setBytes:plan.spans.data()
              length:plan.spans.size() * sizeof(kernels::NaxSpan) atIndex:3];
          scalar<int>(enc, 4, head_size);
          scalar<int>(enc, 5, plan.spans.size());
          [enc dispatchThreadgroups:MTLSizeMake(heads, plan.reduce_tokens, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
    });
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("detected_gpu_core_count", &hardware::detected_gpu_core_count);
  m.def("gpu_core_count", &hardware::gpu_core_count);
  m.def("_override_detected_gpu_core_count_for_test",
        &hardware::override_detected_gpu_core_count_for_test);
  m.def("nax_supported", &nax_supported);
  m.def("max_buffer_length", &max_buffer_length);
  m.def("exchange_low_watermark_ratio", [](double ratio) {
    auto* allocator = at::mps::getIMPSAllocator();
    const double previous = static_cast<double>(allocator->getLowWatermarkLimit()) /
        allocator->getRecommendedMaxMemory();
    allocator->setLowWatermarkRatio(ratio);
    return previous;
  });
  m.def("_override_max_buffer_length_for_test",
        &override_max_buffer_length_for_test);
  using pybind11::arg;
  pybind11::class_<kernels::NaxBatch>(m, "NaxBatch")
      .def(pybind11::init<const std::vector<int>&, const std::vector<int>&>());
  pybind11::class_<PagedAttention>(m, "PagedAttention")
      .def(pybind11::init<const std::string&, const std::string&, int>())
      .def("forward", &PagedAttention::forward,
           arg("q"), arg("k"), arg("v"), arg("kc"), arg("vc"), arg("slots"),
           arg("blocks"), arg("lens"), arg("cu"), arg("out"), arg("max_seq_len"),
           arg("scale"), arg("sliding_window"), arg("softcap"),
           arg("window_seqlen_q"), arg("nax_batch") = nullptr);
}
