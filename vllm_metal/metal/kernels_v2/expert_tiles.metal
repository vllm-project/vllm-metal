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
template <uint R, bool Mixed = false>
kernel void pack_expert_tiles_kernel(PACK_EXPERT_TILES_ARGS) {
    threadgroup atomic_uint counts[kMaxTileExperts];
    threadgroup uint starts[kMaxTileExperts];
    threadgroup uint totals[32];
    // At most 64 experts can have 16 or more of the 1024 routes.
    // One bit per route keeps the matrix/vector split stable across runs.
    threadgroup atomic_uint masks[Mixed ? 64 * 32 : 1];
    const uint sid = tid / 32u;

    if (Mixed && tid < n) {
        atomic_store_explicit(masks + tid, 0u, memory_order_relaxed);
        atomic_store_explicit(masks + tid + n, 0u, memory_order_relaxed);
    }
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
    if (tid < experts) {
        const uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
        // One scan. High 16 bits count matrix blocks, low bits count vector tiles.
        if constexpr (Mixed)
            blocks = ((count / 16u) << 16) + ((count % 16u + 1u) / 2u);
        else
            blocks = (count + R - 1u) / R;
    }
    uint prefix = simd_prefix_exclusive_sum(blocks);
    if (tid % 32u == 31u) totals[sid] = prefix + blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < experts) {
        for (uint i = 0u; i < sid; ++i) prefix += totals[i];
        starts[tid] = prefix;
        if (tid == experts - 1u) {
            tiles[0] = (prefix + blocks) & 0xffffu;
            if constexpr (Mixed) tiles[1 + 3 * n] = (prefix + blocks) >> 16;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (Mixed) {
        const uint count = atomic_load_explicit(counts + expert, memory_order_relaxed);
        const uint first = starts[expert] >> 16;
        threadgroup atomic_uint* mask = masks + 32 * first;
        const uint bit = 1u << (tid % 32u);
        const bool hot = tid < n && count >= 16;
        if (hot) atomic_fetch_or_explicit(mask + sid, bit, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hot) {
            rank = popcount(atomic_load_explicit(mask + sid, memory_order_relaxed) & (bit - 1));
            for (uint i = 0; i < sid; ++i)
                rank += popcount(atomic_load_explicit(mask + i, memory_order_relaxed));
            if (rank < count / 16u * 16u) {
                // Full blocks follow the reserved vector records.
                const uint offset = 2 + 3 * n + 17 * (first + rank / 16);
                if (rank % 16 == 0) tiles[offset] = expert;
                tiles[offset + 1 + rank % 16] = tid;
                return;
            }
        }
    }

    // Each record has a packed (expert, row count) and at most R route IDs.
    if (tid < n) {
        const uint tile = (starts[expert] & 0xffffu) + (Mixed ? rank % 16 : rank) / R;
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
template [[host_name("pack_expert_tiles_m16_r2")]]
kernel void pack_expert_tiles_kernel<2u, true>(PACK_EXPERT_TILES_ARGS);
#undef PACK_EXPERT_TILES_ARGS
