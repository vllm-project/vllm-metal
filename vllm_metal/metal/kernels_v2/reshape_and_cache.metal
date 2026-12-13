#include "utils.metal"
#include <metal_stdlib>

using namespace metal;

// Cache layout: [num_blocks, block_size, num_heads, head_size]
// Both key and value caches use the same token-contiguous layout.
// Buffer indices 5 and 6 are left unassigned to preserve the host slot layout.
template <typename T>
[[kernel]] void reshape_and_cache(
    const device T *__restrict__ key [[buffer(0)]],
    const device T *__restrict__ value [[buffer(1)]],
    device T *__restrict__ key_cache [[buffer(2)]],
    device T *__restrict__ value_cache [[buffer(3)]],
    const device int64_t *__restrict__ slot_mapping [[buffer(4)]],
    device const int &key_stride [[buffer(7)]],
    device const int &value_stride [[buffer(8)]],
    device const int &num_heads [[buffer(9)]],
    device const int &head_size [[buffer(10)]],
    device const int &block_size [[buffer(11)]],
    constant int64_t &cache_block_stride [[buffer(12)]],
    constant int64_t &cache_token_stride [[buffer(13)]],
    constant int64_t &cache_head_stride [[buffer(14)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]]) {
  const int64_t token_idx = gid;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }

  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;

  const int n = num_heads * head_size;
  for (int i = tid; i < n; i += threads_per_threadgroup) {
    const int64_t src_key_idx = token_idx * key_stride + i;
    const int64_t src_value_idx = token_idx * value_stride + i;

    const int head_idx = i / head_size;
    const int head_offset = i % head_size;

    const int64_t tgt_idx =
        block_idx * cache_block_stride +
        block_offset * cache_token_stride +
        head_idx * cache_head_stride +
        head_offset;

    key_cache[tgt_idx] = key[src_key_idx];
    value_cache[tgt_idx] = value[src_value_idx];
  }
}

#define instantiate_reshape_and_cache(type)                                    \
  template [[host_name("reshape_and_cache_kv_" #type                           \
                       "_cache_" #type)]] [[kernel]] void                      \
  reshape_and_cache<type>(                                                     \
      const device type *__restrict__ key [[buffer(0)]],                       \
      const device type *__restrict__ value [[buffer(1)]],                     \
      device type *__restrict__ key_cache [[buffer(2)]],                       \
      device type *__restrict__ value_cache [[buffer(3)]],                     \
      const device int64_t *__restrict__ slot_mapping [[buffer(4)]],           \
      device const int &key_stride [[buffer(7)]],                              \
      device const int &value_stride [[buffer(8)]],                            \
      device const int &num_heads [[buffer(9)]],                               \
      device const int &head_size [[buffer(10)]],                              \
      device const int &block_size [[buffer(11)]],                             \
      constant int64_t &cache_block_stride [[buffer(12)]],                     \
      constant int64_t &cache_token_stride [[buffer(13)]],                     \
      constant int64_t &cache_head_stride [[buffer(14)]],                      \
      uint gid [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint threads_per_threadgroup [[threads_per_threadgroup]]);

instantiate_reshape_and_cache(float);
instantiate_reshape_and_cache(bfloat16_t);
instantiate_reshape_and_cache(half);
