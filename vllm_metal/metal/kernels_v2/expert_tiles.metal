// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

constexpr constant uint kMaxTileExperts = 1024u;

#define PACK_EXPERT_TILES_ARGS \
    const device uint* routes [[buffer(0)]], \
    device uint* tiles [[buffer(1)]], \
    constant uint& n [[buffer(2)]], \
    constant uint& experts [[buffer(3)]], \
    uint tid [[thread_index_in_threadgroup]]

// One thread per route or expert, rounded up to a full SIMD group.
// Valid expert IDs in [0, experts) have the same bits in int32 and uint32.
template <uint R>
kernel void pack_expert_tiles_kernel(PACK_EXPERT_TILES_ARGS) {
    threadgroup atomic_uint counts[kMaxTileExperts];
    threadgroup uint starts[kMaxTileExperts];
    threadgroup uint totals[32];
    const uint sid = tid / 32u;

    if (tid < experts)
        atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint expert = 0u, rank = 0u;
    if (tid < n) {
        expert = routes[tid];
        rank = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum of the number of tiles, first within each SIMD group.
    uint blocks = 0u;
    if (tid < experts)
        blocks = (atomic_load_explicit(counts + tid, memory_order_relaxed) + R - 1u) / R;
    uint prefix = simd_prefix_exclusive_sum(blocks);
    if (tid % 32u == 31u) totals[sid] = prefix + blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < experts) {
        for (uint i = 0u; i < sid; ++i) prefix += totals[i];
        starts[tid] = prefix;
        if (tid == experts - 1u) tiles[0] = prefix + blocks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each record has a packed (expert, row count) and at most R route IDs.
    if (tid < n) {
        const uint tile = starts[expert] + rank / R;
        const uint offset = 1u + tile * (R + 1u);
        if (rank % R == 0u) {
            const uint count = atomic_load_explicit(counts + expert, memory_order_relaxed);
            tiles[offset] = expert * R + min(R, count - rank) - 1u;
        }
        tiles[offset + 1u + rank % R] = tid;
    }
}

template [[host_name("pack_expert_tiles_r2")]]
kernel void pack_expert_tiles_kernel<2u>(PACK_EXPERT_TILES_ARGS);
template [[host_name("pack_expert_tiles_r4")]]
kernel void pack_expert_tiles_kernel<4u>(PACK_EXPERT_TILES_ARGS);
#undef PACK_EXPERT_TILES_ARGS
