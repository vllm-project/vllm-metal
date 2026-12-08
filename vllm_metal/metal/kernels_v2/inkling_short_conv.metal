#include "utils.metal"
#include <metal_stdlib>

using namespace metal;

constant bool kShortConvHasDynamic [[function_constant(0)]];
constant bool kShortConvHasResidual [[function_constant(1)]];
constant bool kShortConvWeightF32 [[function_constant(2)]];
constant bool kShortConvDynamicF32 [[function_constant(3)]];
constant bool kShortConvResidualF32 [[function_constant(4)]];
constant bool kShortConvOutputF32 [[function_constant(5)]];

// Causal depthwise short convolution over packed variable-length sequences,
// reading pre-step history from a paged cache and scattering the step's inputs.
//
//   out:            [total_tokens, channels] (T or float)
//   cache:          [num_blocks, block_size, ...] (CacheT, strided pages)
//   x:              [total_tokens, channels] (T, row-contiguous)
//   weight:         [channels, kernel_size] static or [kernel_size, channels]
//                   dynamic (T or float, row-contiguous)
//   cu_seqlens:     [num_requests + 1] (int32)
//   history_slots:  [num_requests, kernel_size - 1] (int32; < 0 -> zero pad)
//   slot_mapping:   [total_tokens] (int32; < 0 -> skip cache write)
//   dynamic_weight: [total_tokens, num_heads * kernel_size] (T or float)
//   residual:       [total_tokens, channels] (T or float)
//
// Each 256-thread threadgroup serves one (channel_tile, token_idx) pair, so
// request lookup and history/write slot addressing are uniform across the group.
template <typename T, typename CacheT>
[[kernel]] void inkling_short_conv(
    device uchar *out [[buffer(0)]],
    device CacheT *cache [[buffer(1)]],
    const device T *x [[buffer(2)]],
    const device uchar *weight [[buffer(3)]],
    const device int *cu_seqlens [[buffer(4)]],
    const device int *history_slots [[buffer(5)]],
    const device int *slot_mapping [[buffer(6)]],
    const device uchar *dynamic_weight [[buffer(7)]],
    const device uchar *residual [[buffer(8)]],
    constant int &num_requests [[buffer(9)]],
    constant int &channels [[buffer(10)]],
    constant int &kernel_size [[buffer(11)]],
    constant int &num_heads [[buffer(12)]],
    constant int &block_size [[buffer(13)]],
    constant int64_t &cache_block_stride [[buffer(14)]],
    constant int64_t &cache_token_stride [[buffer(15)]],
    constant float &divisor [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
  const int c = int(tgid.x) * 256 + int(tid);
  if (c >= channels) {
    return;
  }
  const int tok = int(tgid.y);

  int lo = 0;
  int hi = num_requests;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu_seqlens[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int req_idx = lo;
  const int seq_start = cu_seqlens[req_idx];
  const int local_t = tok - seq_start;
  const int tail = kernel_size - 1;
  const device int *req_hist = history_slots + int64_t(req_idx) * tail;

  float value = 0.0f;
  if (kShortConvHasDynamic) {
    const int head_dim = channels / num_heads;
    const int head = c / head_dim;
    const int64_t dyn_base = (int64_t(tok) * num_heads + head) * kernel_size;
    for (int lag = 0; lag < kernel_size; ++lag) {
      const int p = local_t - lag;
      float xv = 0.0f;
      if (p >= 0) {
        xv = float(x[int64_t(seq_start + p) * channels + c]);
      } else {
        const int hist_slot = req_hist[p + tail];
        if (hist_slot >= 0) {
          const int64_t b = int64_t(hist_slot) / block_size;
          const int64_t r = int64_t(hist_slot) % block_size;
          xv = float(cache[b * cache_block_stride + r * cache_token_stride + c]);
        }
      }
      const int64_t w_idx = int64_t(lag) * channels + c;
      const float ws = kShortConvWeightF32
          ? reinterpret_cast<const device float *>(weight)[w_idx]
          : float(reinterpret_cast<const device T *>(weight)[w_idx]);
      const float wd = kShortConvDynamicF32
          ? reinterpret_cast<const device float *>(dynamic_weight)[dyn_base + lag]
          : float(reinterpret_cast<const device T *>(dynamic_weight)[dyn_base + lag]);
      value = value + xv * (ws + wd);
    }
  } else {
    const int64_t w_base = int64_t(c) * kernel_size;
    for (int j = 0; j < kernel_size; ++j) {
      const int p = local_t + j - tail;
      float xv = 0.0f;
      if (p >= 0) {
        xv = float(x[int64_t(seq_start + p) * channels + c]);
      } else {
        const int hist_slot = req_hist[p + tail];
        if (hist_slot >= 0) {
          const int64_t b = int64_t(hist_slot) / block_size;
          const int64_t r = int64_t(hist_slot) % block_size;
          xv = float(cache[b * cache_block_stride + r * cache_token_stride + c]);
        }
      }
      const float w = kShortConvWeightF32
          ? reinterpret_cast<const device float *>(weight)[w_base + j]
          : float(reinterpret_cast<const device T *>(weight)[w_base + j]);
      value = value + xv * w;
    }
  }

  const int64_t elem = int64_t(tok) * channels + c;
  const T own_val = x[elem];
  float result = float(T((value + float(own_val)) / divisor));
  if (kShortConvHasResidual) {
    const float res = kShortConvResidualF32
        ? reinterpret_cast<const device float *>(residual)[elem]
        : float(reinterpret_cast<const device T *>(residual)[elem]);
    result = result + res;
  }
  if (kShortConvOutputF32) {
    reinterpret_cast<device float *>(out)[elem] = result;
  } else {
    reinterpret_cast<device T *>(out)[elem] = T(result);
  }

  const int dst_slot = slot_mapping[tok];
  if (dst_slot >= 0) {
    const int64_t b = int64_t(dst_slot) / block_size;
    const int64_t r = int64_t(dst_slot) % block_size;
    cache[b * cache_block_stride + r * cache_token_stride + c] = CacheT(own_val);
  }
}

#define instantiate_inkling_short_conv(type, cache_type)                         \
  template [[host_name("inkling_short_conv_" #type "_cache_" #cache_type)]]      \
  [[kernel]] void inkling_short_conv<type, cache_type>(                          \
      device uchar *, device cache_type *, const device type *,                \
      const device uchar *, const device int *, const device int *,            \
      const device int *, const device uchar *, const device uchar *,          \
      constant int &, constant int &, constant int &, constant int &,          \
      constant int &, constant int64_t &, constant int64_t &,                  \
      constant float &, uint2, uint);

instantiate_inkling_short_conv(bfloat16_t, bfloat16_t);
instantiate_inkling_short_conv(half, half);
instantiate_inkling_short_conv(bfloat16_t, half);
instantiate_inkling_short_conv(half, bfloat16_t);
