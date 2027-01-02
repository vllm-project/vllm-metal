// MLX nanobind bindings and binding-only helpers.
// SPDX-License-Identifier: Apache-2.0
// C++ nanobind bridge for paged attention Metal kernels.
//
// Dispatches the v2 paged-attention / TurboQuant / GDN / MLA kernels through
// MLX's own Metal command encoder, eliminating the PyTorch MPS bridge.

#include "metal_device.h"
#include "ops_internal.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
void register_mlx_patch(nb::module_& m);
array tiled_prefill_key_range(
    const array&, const array&, const array&, const array&, const array&,
    const array&, float, int, int, int, bool, const array*);
std::optional<std::tuple<int, bool>> tiled_prefill_range_plan(
    const array&, const array&, const array&, int, int, int, int, int, int,
    const std::optional<GqaDecodeLengthPlan>&);
void register_kv_residency(nb::module_& m);
using hardware::override_detected_gpu_core_count_for_test;

static bool set_paged_dispatch_diagnostics(bool enabled) {
  // Call only while evaluation is idle. Clear stale observations on both
  // transitions so a disabled observer cannot report a previous request.
  const bool previous =
      g_dispatch_diagnostics_enabled.exchange(enabled, std::memory_order_relaxed);
  g_last_dispatch.store(PagedDispatch::None, std::memory_order_relaxed);
  g_last_gqa_partition.store(0, std::memory_order_relaxed);
  g_last_gqa_partitions.store(0, std::memory_order_relaxed);
  g_last_gqa_requests.store(0, std::memory_order_relaxed);
  return previous;
}
static int gqa_decode_plan_for_shape(int num_heads, int num_kv_heads,
                                     int head_size, int max_seq_len,
                                     int gpu_cores, int block_size) {
  return gqa_decode_plan_for_lengths(num_heads, num_kv_heads, head_size,
      gqa_decode_length_plan(std::array<int, 1>{max_seq_len}), gpu_cores, block_size);
}

static int gqa_decode_batch_plan_for_shape(
    int num_heads, int num_kv_heads, int head_size,
    const std::vector<int>& context_lens, int gpu_cores, int block_size,
    int max_seq_len = 0, int sliding_window = -1) {
  return gqa_decode_plan_for_lengths(num_heads, num_kv_heads, head_size,
      gqa_decode_length_plan(context_lens), gpu_cores, block_size, max_seq_len,
      sliding_window);
}

static void check_gqa_test_reducer_size(
    int max_seq_len, int partition_size = kGqaPartitionSize,
    bool always_run_reducer = false) {
  const int psize = partition_size > 0 ? partition_size : kGqaPartitionSize;
  const int64_t partitions = (static_cast<int64_t>(max_seq_len) + psize - 1) / psize;
  if (!always_run_reducer && partitions <= 1) return;
  if (kernels::paged_reduce_threadgroup_bytes(partitions) >
      metal::device(Device::gpu).mtl_device()->maxThreadgroupMemoryLength()) {
    throw std::invalid_argument("GQA test reducer exceeds the device threadgroup memory limit");
  }
}

static bool nax_hardware_supported() {
  auto* device = metal::device(Device::gpu).mtl_device();
  return hardware::nax_supported(
      device->supportsFamily(static_cast<MTL::GPUFamily>(hardware::kApple10)));
}

// ---------------------------------------------------------------------------
// nanobind module
// ---------------------------------------------------------------------------

NB_MODULE(_paged_ops, m) {
  register_mlx_patch(m);
  register_kv_residency(m);
  m.attr("PARTITION_SIZE") = nb::int_(kPartitionSize);
  m.def("detected_gpu_core_count", &detected_gpu_core_count,
        "Detected GPU core count, or zero when detection is unavailable.");
  m.def("_override_detected_gpu_core_count_for_test",
        &override_detected_gpu_core_count_for_test, nb::arg("cores"),
        "Test-only. A positive count replaces hardware detection; zero simulates "
        "failure and -1 restores detection. Production must not call this.");
  m.def("_set_paged_dispatch_diagnostics", &set_paged_dispatch_diagnostics,
        nb::arg("enabled"),
        "Private process-wide diagnostic opt-in; disabled by default. "
        "Call with evaluation idle, in the worker that executes attention. "
        "Clears the last family/partition and returns the previous enabled state. "
        "This does not change attention routing or numerical computation.");
  nb::class_<kernels::NaxBatch>(m, "NaxBatch")
      .def(nb::init<const std::vector<int>&, const std::vector<int>&>(),
           nb::arg("cu_seqlens"), nb::arg("kv_lengths"));
  nb::class_<GqaDecodeLengthPlan>(m, "GqaDecodeLengthPlan")
      .def_ro("num_requests", &GqaDecodeLengthPlan::num_requests)
      .def_ro("max_length", &GqaDecodeLengthPlan::max_length);
  m.def("gqa_decode_length_plan", &gqa_decode_length_plan<std::vector<int>>,
        nb::arg("context_lens"),
        "Immutable CPU length statistics and partition offsets shared across layers. "
        "Does not select a partition or read GPU arrays.");
  m.def("gqa_decode_partition_size", &gqa_decode_plan_for_shape,
        nb::arg("num_heads"), nb::arg("num_kv_heads"), nb::arg("head_size"),
        nb::arg("max_seq_len"), nb::arg("gpu_cores"), nb::arg("block_size") = 16,
        "Default GQA partition for a supported decode geometry, or zero. "
        "Geometry, work and scratch-budget planning; dtype, feature and reducer "
        "eligibility are enforced separately by gqa_decode dispatch.");
  m.def("gqa_decode_batch_partition_size", &gqa_decode_batch_plan_for_shape,
        nb::arg("num_heads"), nb::arg("num_kv_heads"), nb::arg("head_size"),
        nb::arg("context_lens"), nb::arg("gpu_cores"), nb::arg("block_size") = 16,
        nb::arg("max_seq_len") = 0, nb::arg("sliding_window") = -1,
        "GQA partition from per-request KV lengths, or zero. A positive "
        "sliding_window plans a sliding layer over its visible span. max_seq_len "
        "optionally supplies the dispatch bound; compact scratch uses actual "
        "lengths. Dispatch separately checks features and compiled reducer "
        "resources.");
  m.def("last_gqa_partition_size", []() {
    return g_last_gqa_partition.load(std::memory_order_relaxed);
  }, "Partition selected by the most recent recorded paged eval, or zero "
     "when disabled, cleared or on a fallback. "
     "Process-wide diagnostic; not a request trace or routing input.");
  m.def("last_gqa_num_partitions", []() {
    return g_last_gqa_partitions.load(std::memory_order_relaxed);
  }, "Partition count launched by the most recent recorded GQA dispatch "
     "(1 on the single-pass direct-output path, >1 on split-KV), or zero "
     "when disabled, cleared or on a fallback.");
  m.def("last_gqa_num_requests", []() {
    return g_last_gqa_requests.load(std::memory_order_relaxed);
  }, "Number of requests in the most recent recorded GQA dispatch, or zero "
     "when disabled, cleared or on a fallback. Not per-request telemetry.");
  m.def("_gqa_decode_config_for_test", []() {
    nb::dict config;
    nb::list head_sizes;
    for (int hs : {64, 80, 96, 112, 128, 192, 256, 512}) {
      head_sizes.append(hs);
    }
    nb::list block_sizes;
    for (int bs : {8, 16, 32}) {
      block_sizes.append(bs);
    }
    config["head_sizes"] = head_sizes;
    config["block_sizes"] = block_sizes;
    config["simd_groups_per_core"] = kGqaSimdGroupsPerCore;
    config["max_scratch_bytes"] = kGqaMaxScratchBytes;
    return config;
  }, "Read-only test metadata from the native GQA decode planner.");
  m.def("tile_config",
        [](int head_size) -> nb::object {
          auto cfg = kernels::select_tile_config(head_size);
          if (!cfg) return nb::none();
          return nb::make_tuple(cfg->BQ, cfg->TILE_KV);
        },
        nb::arg("head_size"),
        "The tiled-prefill kernel's (BQ, TILE_KV) tile config for a head "
        "size, or None when that head size has no tiled instantiation.");

  m.def("init_library_path", &init_library_path,
        nb::arg("name"), nb::arg("path"),
        "Load a precompiled .metallib from disk, cached under `name`.");

  m.def("init_nax_library_path", &init_nax_library_path,
        nb::arg("path"),
        "Load the precompiled NAX prefill .metallib from disk.");

  m.def("nax_supported", &nax_hardware_supported,
        "True when the OS and GPU expose NAX tensor units.");

  m.def("nax_ready", []() { return nax_lib_ready_ && nax_enabled_; },
        "True when the NAX prefill kernel is loaded and enabled.");

  m.def("set_nax_enabled", [](bool enabled) { nax_enabled_ = enabled; },
        nb::arg("enabled"),
        "Runtime kill-switch for the NAX prefill kernel (tests / A-B runs).");

  m.def("tq_encode", &tq_encode_primitive_fn,
        nb::arg("key"), nb::arg("value"),
        nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("key_scale_cache"), nb::arg("value_scale_cache"),
        nb::arg("key_zero_cache"),
        nb::arg("slot_mapping"),
        nb::arg("v_centroids"),
        nb::arg("v_bits"),
        nb::arg("k_bits"),
        nb::arg("k_signed"),
        "Fused TurboQuant encode + paged scatter.  Wraps a real MLX "
        "Primitive so its five cache writes carry graph provenance — "
        "downstream paged_attention_primitive and the next decode step's "
        "tq_encode depend on this op through the lazy graph instead of "
        "racing it on a separate command buffer.  Returns a 5-tuple "
        "(new_key_cache, new_value_cache, new_key_scale_cache, "
        "new_value_scale_cache, new_key_zero_cache); each aliases the "
        "corresponding input buffer in place and the caller MUST rebind "
        "kv_cache.<cache>[layer_idx] to the returned value so subsequent "
        "ops see the post-write provenance.  Supports all K quants in "
        "QUANT_PARAMS (signed q8_0/int8 at k_bits=8; unsigned uint8/q5_0/"
        "q4_0/int4/uint4/int2/uint2 at k_bits in {2,3,4,5,8}). V supports "
        "any v_bits in [1, 8] via the v_centroids buffer.");

  m.def("reshape_and_cache", &reshape_and_cache_primitive_fn,
        nb::arg("key"), nb::arg("value"),
        nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("slot_mapping"),
        "Fused K/V paged scatter for non-quantized (fp16/bf16/fp32) caches. "
        "Wraps an MLX Primitive whose two cache writes carry graph provenance "
        "for the downstream paged_attention read; each output aliases its input "
        "cache buffer in place, so the caller MUST rebind "
        "kv_cache.<cache>[layer_idx] to the returned value. key/value are "
        "[num_tokens, num_kv_heads, head_size]; caches are "
        "[num_blocks, block_size, num_kv_heads, head_size].");

  nb::class_<StopTokenMask>(m, "StopTokenMask")
      .def("__call__", &StopTokenMask::apply, nb::arg("logits"),
           "Consume sampling rows in place. Read only the returned array after masking.");
  m.def("make_stop_token_mask", &make_stop_token_mask, nb::arg("spans"),
        "Pack disjoint logits windows with their stop IDs and grammar flags.");
  m.def("sampling_filter", &sampling_filter_primitive_fn,
        nb::arg("logits"), nb::arg("temperatures"), nb::arg("top_k"),
        nb::arg("top_p"), nb::arg("min_p"),
        "Return filtered float32 logits in vocabulary order without changing the input.");
  m.def("gumbel_sample", &gumbel_sample_primitive_fn,
        nb::arg("logits"), nb::arg("seeds"), nb::arg("positions"),
        nb::arg("temperatures"), nb::arg("token_ids") = nb::none(),
        "Return one int64 token ID per row. Divide logits by each positive temperature. "
        "Pass 1 for pre-scaled logits and 0 for greedy selection.");
  m.def("pack_expert_tiles", &pack_expert_tiles_primitive_fn,
        nb::arg("routes"), nb::arg("experts"), nb::arg("tile_rows"),
        "Pack 1-D unmasked expert route IDs into GPU expert tiles.");
  m.def("grouped_projection", &grouped_projection_primitive_fn,
        nb::arg("x"), nb::arg("tiles"), nb::arg("w"), nb::arg("scales"),
        nb::arg("bits"), nb::arg("group_size"), nb::arg("affine"),
        nb::arg("rows_per_input"), nb::arg("tile_rows"),
        nb::arg("offsets") = nb::none(),
        nb::arg("w2") = nb::none(), nb::arg("scales2") = nb::none(),
        nb::arg("offsets2") = nb::none(),
        "Project routed inputs through one or two equal-shaped quantized expert "
        "weights, returning one output array per projection in route order.");
  m.def("gdn_conv1d_update", &gdn_conv1d_update_primitive_fn,
        nb::arg("x"), nb::arg("pool"), nb::arg("weight"), nb::arg("slots"),
        "Decode one token per distinct, valid slot. Rebind the returned pool "
        "to order later reads of its in-place history update.");
  m.def("recurrent_scan", &recurrent_scan_primitive_fn,
        nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("g"), nb::arg("beta"),
        nb::arg("pool"), nb::arg("cu_seqlens"), nb::arg("slots"), nb::kw_only(),
        nb::arg("read_back"), nb::arg("skip") = nb::none(),
        nb::arg("in_place") = true,
        "Advance each distinct, valid slot's state over its request's tokens and "
        "return (y, pool). Rebind the returned pool to order later reads of its "
        "in-place state update. in_place=False returns compact rows instead.");
  m.def("gdn_state_scatter", &gdn_state_scatter_primitive_fn,
        nb::arg("pool"), nb::arg("src"), nb::arg("dst_ids"), nb::arg("zero") = false,
        nb::arg("paged") = false,
        "In-place row scatter into a slot-indexed GDN state pool. Writes "
        "src[i] into pool[dst_ids[i]] without MLX's whole-pool copy preamble; "
        "source rows and indices are made contiguous; destination strides and "
        "backing storage are preserved, so the caller MUST rebind its pool "
        "reference. dst_ids must be distinct int32 slots; src is "
        "[n, *pool.shape[1:]] with pool's dtype. With paged=True, pool is "
        "[num_blocks, block_size, ...], src is [n, *pool.shape[2:]], and "
        "dst_ids address flattened token slots while preserving page padding.");

  m.def("inkling_short_conv",
        [](const array& x, const array& cache, const array& weight,
           const array& cu_seqlens, const array& history_slots,
           const array& slot_mapping, float divisor,
           const array* dynamic_weight, const array* residual,
           bool output_f32, int num_heads) {
          return inkling_short_conv_primitive_fn(
              x, cache, weight, cu_seqlens, history_slots, slot_mapping,
              divisor, dynamic_weight, residual, output_f32, num_heads);
        },
        nb::arg("x"), nb::arg("cache"), nb::arg("weight"),
        nb::arg("cu_seqlens"), nb::arg("history_slots"),
        nb::arg("slot_mapping"), nb::arg("divisor"),
        nb::arg("dynamic_weight").none() = nb::none(),
        nb::arg("residual").none() = nb::none(),
        nb::arg("output_f32") = false,
        nb::arg("num_heads") = 0,
        "Ragged paged causal short convolution returning (out, updated_cache). "
        "Reads pre-step history from `cache` at `history_slots` (< 0 zero-pads) "
        "and scatters `x` into `cache` at `slot_mapping` (< 0 skips) in one "
        "launch while preserving strided page backing; callers MUST rebind "
        "their cache handle to `updated_cache`.");

  // Private numerical-test entry: bypass only the performance selector, never
  // mutate process-wide policy or expose an override on the production API.
  m.def("_gqa_paged_attention_for_test",
        [](const array& q, const array& k, const array& v,
           float scale, const array& tables, const array& lengths,
           int block_size, int max_seq_len,
           const std::optional<GqaDecodeLengthPlan>& gqa_length_plan,
           int sliding_window, int partition_size,
           const array* sinks, const array* relative_bias,
           float softcap) {
          if (sliding_window < -1) {
            throw std::invalid_argument("GQA test sliding_window must be -1 or non-negative");
          }
          if (partition_size < 0 || (partition_size > 0 && partition_size % block_size != 0)) {
            throw std::invalid_argument("GQA test partition_size must be 0 or a positive multiple of block_size");
          }
          const bool shape_ok = q.ndim() == 3 && k.ndim() == 4 &&
              gqa_decode_kernel_supported(q.shape(1), k.shape(2),
                                          q.shape(2), block_size);
          if (q.ndim() != 3 || q.shape(0) < 1 || k.ndim() != 4 ||
              k.shape() != v.shape() || k.strides() != v.strides() ||
              (q.dtype() != float16 && q.dtype() != bfloat16 && q.dtype() != float32) ||
              k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
              k.shape(3) != q.shape(2) || !shape_ok ||
              k.shape(1) % block_size != 0 ||
              tables.ndim() != 2 || tables.shape(0) != q.shape(0) ||
              tables.dtype() != int32 || lengths.ndim() != 1 ||
              lengths.shape(0) != q.shape(0) || lengths.dtype() != int32 ||
              max_seq_len <= 0 ||
              max_seq_len > static_cast<int64_t>(tables.shape(1)) * block_size) {
            throw std::invalid_argument("GQA test entry requires supported one-token decode rows");
          }
          check_gqa_test_reducer_size(
              sliding_window >= 0 ? std::min(max_seq_len, sliding_window) : max_seq_len,
              partition_size, /*always_run_reducer=*/false);
          auto cu = arange(q.shape(0) + 1, int32);
          return paged_attention_primitive_fn(
              q, k, v, k.shape(2), scale, softcap, tables, lengths, cu,
              block_size, max_seq_len, sliding_window, 1, sinks, nullptr,
              q.shape(0), q.shape(0), max_seq_len,
              /*force_gqa=*/true,
              gqa_length_plan, partition_size, relative_bias);
        }, nb::arg("query"), nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("scale"), nb::arg("block_tables"), nb::arg("seq_lens"),
        nb::arg("block_size"), nb::arg("max_seq_len"),
        nb::arg("gqa_length_plan") = nb::none(), nb::arg("sliding_window") = -1,
        nb::arg("partition_size") = 0,
        nb::arg("sinks").none() = nb::none(),
        nb::arg("relative_bias").none() = nb::none(),
        nb::arg("softcap") = 0.f,
        "Force the GQA producer for one decode token per request.");

  m.def("_gqa_turboquant_paged_attention_for_test",
        [](const array& q, const array& k, const array& v,
           const array& key_scale_cache, const array& value_scale_cache,
           const array& key_zero_cache, const array& v_centroids,
           const std::string& quant_type, int v_bits,
           float scale, const array& tables, const array& lengths,
           int block_size, int max_seq_len,
           const std::optional<GqaDecodeLengthPlan>& gqa_length_plan,
           int partition_size) {
          if (partition_size < 0 || (partition_size > 0 && partition_size % block_size != 0)) {
            throw std::invalid_argument("GQA test partition_size must be 0 or a positive multiple of block_size");
          }
          if (q.ndim() != 3 || q.shape(0) < 1 || k.ndim() != 4 || v.ndim() != 4 ||
              (q.dtype() != float16 && q.dtype() != bfloat16 && q.dtype() != float32) ||
              (k.dtype() != int8 && k.dtype() != uint8) || v.dtype() != uint8 ||
              k.shape(0) != v.shape(0) || k.shape(1) != v.shape(1) ||
              k.shape(2) != v.shape(2) ||
              k.shape(1) % block_size != 0 ||
              key_scale_cache.ndim() != 4 ||
              key_scale_cache.shape() != value_scale_cache.shape() ||
              key_scale_cache.shape() != key_zero_cache.shape() ||
              key_scale_cache.strides() != value_scale_cache.strides() ||
              key_scale_cache.shape(3) * 32 != q.shape(2) ||
              tables.ndim() != 2 || tables.shape(0) != q.shape(0) ||
              tables.dtype() != int32 || lengths.ndim() != 1 ||
              lengths.shape(0) != q.shape(0) || lengths.dtype() != int32 ||
              max_seq_len <= 0 ||
              max_seq_len > static_cast<int64_t>(tables.shape(1)) * block_size) {
            throw std::invalid_argument(
                "GQA TurboQuant test entry requires supported one-token decode rows");
          }
          const int effective_psize = partition_size > 0 ? partition_size : kGqaPartitionSize;
          check_gqa_test_reducer_size(
              max_seq_len, effective_psize, /*always_run_reducer=*/true);
          auto cu = arange(q.shape(0) + 1, int32);
          return turboquant_paged_attention_primitive_fn(
              q, k, v, k.shape(2), scale, 0.f, tables, lengths, cu,
              block_size, max_seq_len, -1,
              key_scale_cache, value_scale_cache, key_zero_cache,
              v_centroids, quant_type, v_bits, 1,
              nullptr, nullptr, q.shape(0), q.shape(0), max_seq_len,
              gqa_length_plan, effective_psize);
        }, nb::arg("query"), nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("key_scale_cache"), nb::arg("value_scale_cache"),
        nb::arg("key_zero_cache"), nb::arg("v_centroids"),
        nb::arg("quant_type"), nb::arg("v_bits"),
        nb::arg("scale"), nb::arg("block_tables"), nb::arg("seq_lens"),
        nb::arg("block_size"), nb::arg("max_seq_len"),
        nb::arg("gqa_length_plan") = nb::none(),
        nb::arg("partition_size") = 0,
        "Force the standalone TurboQuant GQA producer for one decode token per request.");

  m.def("_tiled_prefill_range_plan", &tiled_prefill_range_plan,
        nb::arg("query"), nb::arg("key"), nb::arg("value"),
        nb::arg("num_seqs"), nb::arg("block_size"), nb::arg("max_seq_len"),
        nb::arg("num_decode_requests"), nb::arg("num_decode_tokens"),
        nb::arg("max_decode_context_len"),
        nb::arg("gqa_length_plan") = nb::none(),
        "Return full-causal key tile alignment and whether decode must run separately.");
  m.def("_tiled_prefill_key_range", &tiled_prefill_key_range,
        nb::arg("query"), nb::arg("key"), nb::arg("value"), nb::arg("table"),
        nb::arg("seq_lens"), nb::arg("cu_seqlens_q"), nb::arg("scale"),
        nb::arg("block_size"), nb::arg("key_begin"), nb::arg("key_end"),
        nb::arg("final_range"),
        nb::arg("previous_state").none() = nb::none());

  m.def("turboquant_paged_attention_primitive",
        [](const array& query,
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
           const std::optional<GqaDecodeLengthPlan>& gqa_length_plan) {
          return turboquant_paged_attention_primitive_fn(
              query, key_cache, value_cache,
              num_kv_heads, scale, softcap,
              block_tables, seq_lens, cu_seqlens_q,
              block_size, max_seq_len, sliding_window,
              key_scale_cache, value_scale_cache, key_zero_cache, v_centroids,
              quant_type, v_bits, window_seqlen_q,
              sinks, mm_prefix_ranges,
              num_decode_requests, num_decode_tokens, max_decode_context_len,
              gqa_length_plan);
        },
        nb::arg("query"),
        nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("num_kv_heads"), nb::arg("scale"), nb::arg("softcap"),
        nb::arg("block_tables"), nb::arg("seq_lens"),
        nb::arg("cu_seqlens_q"),
        nb::arg("block_size"), nb::arg("max_seq_len"),
        nb::arg("sliding_window"),
        nb::arg("key_scale_cache"), nb::arg("value_scale_cache"),
        nb::arg("key_zero_cache"), nb::arg("v_centroids"),
        nb::arg("quant_type"),
        nb::arg("v_bits") = 3,
        nb::arg("window_seqlen_q") = 1,
        nb::arg("sinks").none() = nb::none(),
        nb::arg("mm_prefix_ranges").none() = nb::none(),
        nb::arg("num_decode_requests") = -1,
        nb::arg("num_decode_tokens") = 0,
        nb::arg("max_decode_context_len") = 0,
        nb::arg("gqa_length_plan") = nb::none(),
        nb::call_guard<nb::gil_scoped_release>(),
        "Return a lazy TurboQuant paged attention array from turboquant_kern.");

  // Paged attention primitive (read-only): dispatches uncompressed paged attention.
  // Cache writes are handled by MLX-native scatter upstream.
  m.def("paged_attention_primitive",
        [](const array& query,
           const array& key_cache, const array& value_cache,
           int num_kv_heads, float scale, float softcap,
           const array& block_tables, const array& seq_lens,
           const array& cu_seqlens_q,
           int block_size, int max_seq_len, int sliding_window,
           int window_seqlen_q,
           const array* sinks,
           const array* mm_prefix_ranges,
           int num_decode_requests,
           int num_decode_tokens,
           int max_decode_context_len,
           const std::optional<GqaDecodeLengthPlan>& gqa_length_plan,
           const array* relative_bias,
           bool block_anchored_window,
           const kernels::NaxBatch* nax_batch) {
          return paged_attention_primitive_fn(
              query, key_cache, value_cache,
              num_kv_heads, scale, softcap,
              block_tables, seq_lens, cu_seqlens_q,
              block_size, max_seq_len, sliding_window,
              window_seqlen_q, sinks, mm_prefix_ranges, num_decode_requests,
              num_decode_tokens, max_decode_context_len,
              /*force_gqa=*/false, gqa_length_plan,
              /*forced_gqa_partition_size=*/0,
              relative_bias, block_anchored_window,
              nax_batch ? *nax_batch : kernels::NaxBatch{});
        },
        nb::arg("query"),
        nb::arg("key_cache"), nb::arg("value_cache"),
        nb::arg("num_kv_heads"), nb::arg("scale"), nb::arg("softcap"),
        nb::arg("block_tables"), nb::arg("seq_lens"),
        nb::arg("cu_seqlens_q"),
        nb::arg("block_size"), nb::arg("max_seq_len"),
        nb::arg("sliding_window"),
        nb::arg("window_seqlen_q") = 1,
        nb::arg("sinks").none() = nb::none(),
        nb::arg("mm_prefix_ranges").none() = nb::none(),
        nb::arg("num_decode_requests") = -1,
        nb::arg("num_decode_tokens") = 0,
        nb::arg("max_decode_context_len") = 0,
        nb::arg("gqa_length_plan") = nb::none(),
        nb::arg("relative_bias").none() = nb::none(),
        nb::arg("block_anchored_window") = false,
        nb::arg("nax_batch").none() = nb::none(),
        // Window validation may evaluate metadata with a Python-backed reader.
        nb::call_guard<nb::gil_scoped_release>(),
        "Return a lazy uncompressed paged attention array (read-only). "
        "Optional nax_batch must use the same query boundaries as cu_seqlens_q "
        "and one KV length bound per sequence. Cache "
        "writes are handled by MLX-native scatter upstream; TurboQuant caches "
        "use turboquant_paged_attention_primitive.  window_seqlen_q must equal "
        "the longest cu_seqlens_q segment (validated when > 1); spec-decode "
        "verification windows route to the GQA multi-row window kernel.  "
        "sinks is an optional float32 "
        "array [heads] or [query rows, heads] of logits (attention "
        "sinks); it joins the softmax denominator without contributing a "
        "value row.  "
        "relative_bias is an optional [query rows, heads, extent] array in query "
        "dtype: entry d is added after score scaling/softcap at distance d. "
        "Older keys receive zero bias; causal and window masks still apply. "
        "2-D sinks and relative_bias run on NAX or tiled prefill and GQA decode "
        "and verification-window kernels and are rejected with float32 queries.  "
        "mm_prefix_ranges is an optional (query rows, 2) int32 array of "
        "inclusive absolute image-block bounds per query row, (-1, -1) "
        "elsewhere (Gemma 4 vision): the tiled prefill kernel unmasks the "
        "block on top of the causal rule and ANDs the sliding window; "
        "rejected with float32 queries, verification windows and "
        "pure-decode batches.  "
        "max_decode_context_len must bound the decode rows' seq_lens: a "
        "mixed batch that splits its decode prefix sizes that prefix's "
        "split-KV work by it rather than by max_seq_len.  "
        "gqa_length_plan is per-row KV lengths for ordinary decode or "
        "verification-window rows, built once per forward with "
        "gqa_decode_length_plan; its immutable offsets are shared by the "
        "nodes. Without it, partitions and scratch are sized from max_seq_len.");

  m.def(
      "last_paged_dispatch",
      []() {
        static constexpr const char* names[] = {
            "", "gqa_decode", "gqa_window", "nax_prefill", "tiled_prefill",
            "mixed_prefill_decode", "mixed_nax_prefill_decode",
            "turboquant_decode"};
        static_assert(std::size(names) == static_cast<size_t>(PagedDispatch::Count),
                      "PagedDispatch and its diagnostic names must stay in sync");
        return names[static_cast<size_t>(
            g_last_dispatch.load(std::memory_order_relaxed))];
      },
      "Dispatch family chosen by the most recent recorded paged_attention_primitive "
      "eval (\"gqa_decode\", \"gqa_window\", \"nax_prefill\", \"tiled_prefill\", "
      "\"mixed_prefill_decode\", \"mixed_nax_prefill_decode\", "
      "\"turboquant_decode\"). "
      "Diagnostic surface for routing tests; empty "
      "when diagnostics are disabled, cleared or before the first recorded eval.");

  nb::class_<MlaDecodePlan>(m, "MlaDecodePlan")
      .def_ro("num_heads", &MlaDecodePlan::num_heads)
      .def_prop_ro("scratch_slots", [](const MlaDecodePlan& plan) {
        return plan.split_tokens ? plan.split_tokens->shape(0) : 0;
      });
  m.def("mla_decode_plan", &mla_decode_plan,
        nb::arg("context_lens"), nb::arg("cu_seqlens_q"),
        nb::arg("num_heads"), nb::arg("num_kv_splits") = 0,
        "Plan compact MLA splits from per-request host lengths and query offsets.");
  m.def("mla_paged_attention_primitive", &mla_paged_attention_primitive_fn,
        nb::arg("q_nope"), nb::arg("q_pe"), nb::arg("latent_cache"),
        nb::arg("block_tables"), nb::arg("plan"), nb::arg("scale"),
        nb::arg("head_major_out") = false,
        nb::call_guard<nb::gil_scoped_release>(),
        "Return a lazy head-tiled MLA paged decode attention array.");

}
