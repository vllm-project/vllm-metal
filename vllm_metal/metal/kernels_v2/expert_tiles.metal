// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

constexpr constant uint kMaxTileExperts = 1024u;

// One threadgroup counts routes per expert, then packs groups of R routes.
// Only independent products share a tile. Routing weights are applied in
// the original slot order after the down projection.
struct ExpertScratch {
    atomic_uint counts[kMaxTileExperts];
    uint starts[kMaxTileExperts];
    uint totals[32];
};

// One thread per route or expert, rounded up to a full SIMD group.
// Routes are unmasked, in [0, experts). The output stays on the GPU.
template <uint R, typename Indices>
inline void pack_expert_tiles(const device Indices* routes, device uint* tiles,
                              uint n, uint experts,
                              threadgroup ExpertScratch& scratch, uint tid) {
    const uint sid = tid / 32u;
    threadgroup auto* counts = scratch.counts;
    threadgroup auto* starts = scratch.starts;
    threadgroup auto* totals = scratch.totals;

    if (tid < experts)
        atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint expert = 0u, rank = 0u;
    if (tid < n) {
        expert = uint(routes[tid]);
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

#define PACK_EXPERT_TILES_ARGS(Indices) \
    const device Indices* routes [[buffer(0)]], \
    device uint* tiles [[buffer(1)]], \
    constant uint& n [[buffer(2)]], \
    constant uint& experts [[buffer(3)]], \
    uint tid [[thread_index_in_threadgroup]]

template <uint R, typename Indices>
kernel void pack_expert_tiles_kernel(PACK_EXPERT_TILES_ARGS(Indices)) {
    threadgroup ExpertScratch scratch;
    pack_expert_tiles<R>(routes, tiles, n, experts, scratch, tid);
}

template [[host_name("pack_expert_tiles_r2_i32")]]
kernel void pack_expert_tiles_kernel<2u, int>(PACK_EXPERT_TILES_ARGS(int));
template [[host_name("pack_expert_tiles_r2_u32")]]
kernel void pack_expert_tiles_kernel<2u, uint>(PACK_EXPERT_TILES_ARGS(uint));
template [[host_name("pack_expert_tiles_r4_i32")]]
kernel void pack_expert_tiles_kernel<4u, int>(PACK_EXPERT_TILES_ARGS(int));
template [[host_name("pack_expert_tiles_r4_u32")]]
kernel void pack_expert_tiles_kernel<4u, uint>(PACK_EXPERT_TILES_ARGS(uint));
#undef PACK_EXPERT_TILES_ARGS
