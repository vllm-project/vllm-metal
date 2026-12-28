// SPDX-License-Identifier: Apache-2.0
// One threadgroup counts routes per expert, then packs groups of R routes.
// Only independent products share a tile. Routing weights are applied in
// the original slot order after the down projection.
template <uint Experts>
struct ExpertScratch {
    atomic_uint counts[Experts];
    uint starts[Experts];
    uint totals[32];
};

// One thread per route or expert, rounded up to a full SIMD group.
// Routes are unmasked, in [0, Experts). The output stays on the GPU.
template <uint R, uint EXPERTS, typename Indices>
inline void pack_expert_tiles(Indices routes, device uint* tiles, uint n,
                              threadgroup ExpertScratch<EXPERTS>& scratch, uint tid) {
    const uint sid = tid / 32;
    threadgroup auto* counts = scratch.counts;
    threadgroup auto* starts = scratch.starts;
    threadgroup auto* totals = scratch.totals;

    if (tid < EXPERTS)
        atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint expert = 0, rank = 0;
    if (tid < n) {
        expert = routes[tid];
        rank = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum of the number of tiles, first within each SIMD group.
    uint blocks = 0;
    if (tid < EXPERTS)
        blocks = (atomic_load_explicit(counts + tid, memory_order_relaxed) + R - 1) / R;
    uint prefix = simd_prefix_exclusive_sum(blocks);
    if (tid % 32 == 31) totals[sid] = prefix + blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < EXPERTS) {
        for (uint i = 0; i < sid; ++i) prefix += totals[i];
        starts[tid] = prefix;
        if (tid == EXPERTS - 1) tiles[0] = prefix + blocks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each record has a packed (expert, row count) and at most R route IDs.
    if (tid < n) {
        const uint tile = starts[expert] + rank / R;
        const uint offset = 1 + tile * (R + 1);
        if (rank % R == 0) {
            const uint count = atomic_load_explicit(counts + expert, memory_order_relaxed);
            tiles[offset] = expert * R + min(uint(R), count - rank) - 1;
        }
        tiles[offset + 1 + rank % R] = tid;
    }
}
