// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

// Shared MLX/MPS filter. Top-k retains boundary ties; top-p keeps the shortest
// descending probability prefix, breaking cutoff ties by token ID.
// Selection uses bounded histograms and candidate storage, without a vocab sort.

// Histogram bins cover 1/16-logit intervals; large bins use radix selection.
constexpr constant uint SF_HISTOGRAM_BINS = 256u;
constexpr constant uint SF_LAST_BIN = SF_HISTOGRAM_BINS - 1u;
constexpr constant float SF_LOGIT_BIN_SCALE = 16.0f;
constexpr constant uint SF_CANDIDATE_CAPACITY = 1024u;
constexpr constant uint SF_THREADGROUP_SIZE = 512u;
constexpr constant int SF_SMALL_K_LIMIT = 128;  // Empirical limit to bound fallback overhead.
// Split 64-bit sums retain small weights without floating-point atomic rounding.
constexpr constant float SF_Q32_UNIT = 4294967296.0f;

struct SamplingRowSummary {
    float maximum;
    uint valid_count;
};

struct SamplingTopK {
    float minimum_logit;
    // Zero means the selected candidates are not available in sorted scratch.
    uint sorted_count;
};

struct SamplingCutoff {
    float minimum_logit;
    uint last_token_id;
    // Counts apply only when the cutoff tie group exceeds candidate storage.
    uint boundary_count;
    uint kept_boundary_count;
};

template <uint TG_SIZE>
struct SamplingFilterScratch {
    static constexpr constant uint NUM_SG = TG_SIZE / 32u;
    atomic_uint counts[SF_HISTOGRAM_BINS];
    atomic_uint mass_low[SF_HISTOGRAM_BINS];
    atomic_uint mass_high[SF_HISTOGRAM_BINS];
    float candidate_logits[SF_CANDIDATE_CAPACITY];
    uint candidate_token_ids[SF_CANDIDATE_CAPACITY];
    float group_maxima[NUM_SG];
    uint group_values[NUM_SG];
    ulong group_mass[NUM_SG];
    SamplingRowSummary row;
    uint radix_prefix;
    uint rank_in_bin;
    uint bin_count;
    uint mass_above_low;
    uint mass_above_high;
    ulong mass_budget;
    SamplingCutoff cutoff;
    atomic_uint candidate_count;
    int selected_bin;
    uint count_above_bin;
};

// Monotonic IEEE-754 float -> uint32 mapping (NaN -> 0 < -inf < finite < +inf).
inline uint sf_float_to_ordered(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;  // normalize -0.0f to +0.0f
    uint u = as_type<uint>(x);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline float sf_ordered_to_float(uint o) {
    uint mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(o ^ mask);
}

template <typename InPtr>
inline float sf_load_scaled(InPtr row, uint col, float temperature, bool scale_logits) {
    float logit = float(row[col]);
    return scale_logits ? (logit / temperature) : logit;
}

template <typename InPtr>
inline float4 sf_load4_scaled(InPtr row, uint base_col, float temperature, bool scale_logits) {
    float4 logit = float4(
        float(row[base_col]),
        float(row[base_col + 1u]),
        float(row[base_col + 2u]),
        float(row[base_col + 3u])
    );
    return scale_logits ? (logit / temperature) : logit;
}

// Pad only the final partial vector; callers exclude -inf from selection.
template <typename InPtr>
inline float4 sf_load4_padded(InPtr row, uint col, uint vocab_size, float temperature, bool scale_logits) {
    if (col + 3u < vocab_size) return sf_load4_scaled(row, col, temperature, scale_logits);
    float4 values = -INFINITY;
    for (uint lane = 0u; col + lane < vocab_size; ++lane) {
        values[lane] = sf_load_scaled(row, col + lane, temperature, scale_logits);
    }
    return values;
}

// Quantize non-negative value `x` into unsigned Q32.32 (hi: integer, lo: frac * 2^32).
inline void sf_float_to_q32(float x, thread uint& hi, thread uint& lo) {
    if (x <= 0.0f) {
        hi = 0u;
        lo = 0u;
        return;
    }
    hi = uint(x);
    float rem = (x - float(hi)) * SF_Q32_UNIT;
    if (rem >= SF_Q32_UNIT) {
        hi += 1u;
        lo = 0u;
    } else if (rem > 0.0f) {
        lo = uint(rem);
    } else {
        lo = 0u;
    }
}

inline ulong sf_probability_mass(float weight, float mass_scale) {
    uint hi, lo;
    sf_float_to_q32(weight * mass_scale, hi, lo);
    return (ulong(hi) << 32u) | lo;
}

inline ulong sf_top_p_budget(ulong total_mass, float top_p) {
    uint fraction = uint(top_p * SF_Q32_UNIT);
    return (total_mass >> 32u) * fraction
        + ((ulong(uint(total_mass)) * fraction) >> 32u);
}

// Scan 16-bit limbs so each SIMD uint32 sum stays below its overflow limit.
inline ulong sf_prefix_mass(ulong mass) {
    ulong prefix_mass = 0u;
    for (uint shift = 0u; shift < 64u; shift += 16u) {
        uint part = uint(mass >> shift) & 0xFFFFu;
        prefix_mass += ulong(simd_prefix_exclusive_sum(part)) << shift;
    }
    return prefix_mass;
}

inline void sf_atomic_add_u64(
    threadgroup atomic_uint* lo_ptr,
    threadgroup atomic_uint* hi_ptr,
    uint hi,
    uint lo
) {
    uint old = atomic_fetch_add_explicit(lo_ptr, lo, memory_order_relaxed);
    uint carry = (old + lo < old) ? 1u : 0u;
    if (hi + carry != 0u) {
        atomic_fetch_add_explicit(hi_ptr, hi + carry, memory_order_relaxed);
    }
}

inline void sf_add_u64(
    uint a_hi, uint a_lo,
    uint b_hi, uint b_lo,
    thread uint& out_hi, thread uint& out_lo
) {
    out_lo = a_lo + b_lo;
    uint carry = (out_lo < a_lo) ? 1u : 0u;
    out_hi = a_hi + b_hi + carry;
}

inline bool sf_ge_u64(uint a_hi, uint a_lo, uint b_hi, uint b_lo) {
    return (a_hi > b_hi) || (a_hi == b_hi && a_lo >= b_lo);
}

// Monotonic distance bin for d = row_max - logit >= 0: bin 255 is [0, 1/scale),
// bin 0 holds the tail d >= 255/scale.
inline uint sf_logit_distance_bin(float d, float scale) {
    // Equal +inf logits belong to the highest bin, just like finite ties.
    if (isnan(d)) return SF_LAST_BIN;
    float f = d * scale;
    if (f <= 0.0f) return SF_LAST_BIN;
    uint idx = (f >= float(SF_LAST_BIN)) ? SF_LAST_BIN : uint(f);
    return SF_LAST_BIN - idx;
}

// Only thread 0 selects a bin after the histogram writers synchronize.
template <uint TG_SIZE>
inline uint sf_select_count_bin(threadgroup SamplingFilterScratch<TG_SIZE>& scratch, uint rank_in_bin) {
    uint above = 0u;
    for (int bin = int(SF_LAST_BIN); bin >= 0; --bin) {
        uint count = atomic_load_explicit(&scratch.counts[bin], memory_order_relaxed);
        if (count >= rank_in_bin) {
            scratch.count_above_bin = above;
            scratch.rank_in_bin = rank_in_bin;
            scratch.bin_count = count;
            return uint(bin);
        }
        above += count;
        rank_in_bin -= count;
    }
    return 0u;
}

template <uint TG_SIZE>
inline uint sf_select_mass_bin(threadgroup SamplingFilterScratch<TG_SIZE>& scratch) {
    uint mass_high = scratch.mass_above_high;
    uint mass_low = scratch.mass_above_low;
    uint selected = 0u;
    for (int bin = int(SF_LAST_BIN); bin >= 0; --bin) {
        uint count = atomic_load_explicit(&scratch.counts[bin], memory_order_relaxed);
        if (count == 0u) continue;
        selected = uint(bin);
        scratch.mass_above_high = mass_high;
        scratch.mass_above_low = mass_low;
        scratch.bin_count = count;
        uint bin_hi = atomic_load_explicit(&scratch.mass_high[bin], memory_order_relaxed);
        uint bin_lo = atomic_load_explicit(&scratch.mass_low[bin], memory_order_relaxed);
        sf_add_u64(mass_high, mass_low, bin_hi, bin_lo, mass_high, mass_low);
        if (sf_ge_u64(mass_high, mass_low, uint(scratch.mass_budget >> 32u), uint(scratch.mass_budget))) break;
    }
    return selected;
}

// Gather a bounded bin range, optionally narrowed to a radix prefix.
template <uint TG_SIZE, typename InPtr>
inline uint sf_gather_candidates(
    InPtr row, uint vocab_size, float temperature, bool scale_logits, float min_logit,
    uint first_bin, uint last_bin, uint radix_prefix, uint radix_mask,
    uint thread_index, threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    if (thread_index == 0u) atomic_store_explicit(&scratch.candidate_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = thread_index * 4u; col < vocab_size; col += TG_SIZE * 4u) {
        float4 values = sf_load4_padded(row, col, vocab_size, temperature, scale_logits);
        for (uint lane = 0u; lane < 4u; ++lane) {
            float value = values[lane];
            if (isnan(value) || value <= -INFINITY || value < min_logit) continue;
            uint bin = sf_logit_distance_bin(scratch.row.maximum - value, SF_LOGIT_BIN_SCALE);
            if (bin < first_bin || bin > last_bin) continue;
            if ((sf_float_to_ordered(value) & radix_mask) != radix_prefix) continue;
            uint index = atomic_fetch_add_explicit(&scratch.candidate_count, 1u, memory_order_relaxed);
            if (index < SF_CANDIDATE_CAPACITY) {
                scratch.candidate_logits[index] = value;
                scratch.candidate_token_ids[index] = col + lane;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return min(atomic_load_explicit(&scratch.candidate_count, memory_order_relaxed), SF_CANDIDATE_CAPACITY);
}

// Parallel bitonic sort of (vals, cols) descending by value, ties broken by ascending col.
template <uint TG_SIZE>
inline void sf_bitonic_sort_desc(
    threadgroup float* vals,
    threadgroup uint* cols,
    uint n,
    uint thread_index
) {
    uint sort_n = 1u;
    while (sort_n < n) sort_n <<= 1u;
    for (uint i = n + thread_index; i < sort_n; i += TG_SIZE) {
        vals[i] = -INFINITY;
        cols[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= sort_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = thread_index; i < sort_n; i += TG_SIZE) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    float a = vals[i];
                    float b = vals[ixj];
                    uint ca = cols[i];
                    uint cb = cols[ixj];
                    bool asc = ((i & k) != 0u);
                    bool a_after_b = (a < b) || (a == b && ca > cb);
                    bool b_after_a = (a > b) || (a == b && ca < cb);
                    if (asc ? b_after_a : a_after_b) {
                        vals[i] = b;
                        vals[ixj] = a;
                        cols[i] = cb;
                        cols[ixj] = ca;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint TG_SIZE>
struct SamplingCandidateMass {
    ulong prefix[(SF_CANDIDATE_CAPACITY + TG_SIZE - 1u) / TG_SIZE];
    ulong total;
};

// Keep at most two prefixes per thread so total mass and cutoff share one scan.
template <uint TG_SIZE>
inline SamplingCandidateMass<TG_SIZE> sf_scan_candidate_mass(
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch,
    uint num_candidates, float minimum_logit, float row_max, float mass_scale,
    uint thread_index, uint simd_group, uint simd_lane
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    SamplingCandidateMass<TG_SIZE> result = {};
    for (uint base = 0u; base < num_candidates; base += TG_SIZE) {
        uint index = base + thread_index;
        float value = index < num_candidates ? scratch.candidate_logits[index] : -INFINITY;
        float weight = value >= minimum_logit ? exp(value - row_max) : 0.0f;
        ulong mass = sf_probability_mass(weight, mass_scale);
        ulong leading_mass = sf_prefix_mass(mass);
        if (simd_lane == 31u) scratch.group_mass[simd_group] = leading_mass + mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong chunk_mass = 0u;
        for (uint group = 0u; group < NUM_SG; ++group) {
            if (group < simd_group) leading_mass += scratch.group_mass[group];
            chunk_mass += scratch.group_mass[group];
        }
        result.prefix[base / TG_SIZE] = result.total + leading_mass;
        result.total += chunk_mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return result;
}

template <uint TG_SIZE>
inline void sf_select_sorted_top_p(
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch,
    uint num_candidates, float minimum_logit,
    const thread SamplingCandidateMass<TG_SIZE>& mass, ulong mass_budget,
    uint thread_index, uint simd_group, uint simd_lane
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    uint last_kept = 0u;
    for (uint index = thread_index; index < num_candidates; index += TG_SIZE) {
        if (scratch.candidate_logits[index] >= minimum_logit &&
            (index == 0u || mass.prefix[index / TG_SIZE] < mass_budget)) {
            last_kept = index;
        }
    }
    uint group_last = simd_max(last_kept);
    if (simd_lane == 0u) scratch.group_values[simd_group] = group_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        for (uint group = 0u; group < NUM_SG; ++group) {
            last_kept = max(last_kept, scratch.group_values[group]);
        }
        scratch.cutoff.minimum_logit = scratch.candidate_logits[last_kept];
        scratch.cutoff.last_token_id = scratch.candidate_token_ids[last_kept];
        // Sorted candidates use token IDs; radix selection uses tie counts.
        scratch.cutoff.kept_boundary_count = 0u;
        scratch.cutoff.boundary_count = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TG_SIZE, typename InPtr>
inline void sf_copy_row(
    InPtr input, device float* output, uint vocab_size,
    float temperature, bool scale_logits, uint thread_index
) {
    const uint vector_end = vocab_size & ~3u;
    for (uint col = thread_index * 4u; col < vector_end; col += TG_SIZE * 4u) {
        float4 values = sf_load4_scaled(input, col, temperature, scale_logits);
        output[col] = values.x;
        output[col + 1u] = values.y;
        output[col + 2u] = values.z;
        output[col + 3u] = values.w;
    }
    for (uint col = vector_end + thread_index; col < vocab_size; col += TG_SIZE) {
        output[col] = sf_load_scaled(input, col, temperature, scale_logits);
    }
}

// All threads enter each stage; shared results are read after a group barrier.
template <uint TG_SIZE, typename InPtr>
inline SamplingRowSummary sf_reduce_row(
    InPtr input_row, uint vocab_size, float temperature, bool scale_logits,
    thread float& local_max_out,
    uint thread_index, uint simd_group, uint simd_lane,
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    const uint vector_end = vocab_size & ~3u;
    float local_max = -INFINITY;
    uint local_valid_count = 0u;
    for (uint col = thread_index * 4u; col < vector_end; col += TG_SIZE * 4u) {
        float4 vector_logits = sf_load4_scaled(input_row, col, temperature, scale_logits);
        if (!isnan(vector_logits.x) && vector_logits.x > -INFINITY) { local_max = fmax(local_max, vector_logits.x); local_valid_count += 1u; }
        if (!isnan(vector_logits.y) && vector_logits.y > -INFINITY) { local_max = fmax(local_max, vector_logits.y); local_valid_count += 1u; }
        if (!isnan(vector_logits.z) && vector_logits.z > -INFINITY) { local_max = fmax(local_max, vector_logits.z); local_valid_count += 1u; }
        if (!isnan(vector_logits.w) && vector_logits.w > -INFINITY) { local_max = fmax(local_max, vector_logits.w); local_valid_count += 1u; }
    }
    for (uint col = vector_end + thread_index; col < vocab_size; col += TG_SIZE) {
        float logit = sf_load_scaled(input_row, col, temperature, scale_logits);
        if (!isnan(logit) && logit > -INFINITY) {
            local_max = fmax(local_max, logit);
            local_valid_count += 1u;
        }
    }

    local_max_out = local_max;
    float group_maximum = simd_max(local_max);
    uint group_valid_count = simd_sum(local_valid_count);
    if (simd_lane == 0u) {
        scratch.group_maxima[simd_group] = group_maximum;
        scratch.group_values[simd_group] = group_valid_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        float maximum = -INFINITY;
        uint valid_count = 0u;
        for (uint group = 0u; group < NUM_SG; ++group) {
            maximum = fmax(maximum, scratch.group_maxima[group]);
            valid_count += scratch.group_values[group];
        }
        scratch.row.maximum = maximum;
        scratch.row.valid_count = valid_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return scratch.row;
}

template <uint TG_SIZE, typename InPtr>
inline SamplingTopK sf_select_top_k(
    InPtr input_row, uint vocab_size, float temperature, bool scale_logits,
    int top_k, SamplingRowSummary row, float thread_max,
    uint thread_index, uint simd_group, uint simd_lane,
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    if (top_k <= 0 || uint(top_k) >= row.valid_count) return {-INFINITY, 0u};
    if (top_k == 1) return {row.maximum, 0u};
    const float row_max = row.maximum;
    if (top_k <= SF_SMALL_K_LIMIT && isfinite(row_max)) {
        static_assert(NUM_SG <= 32u);
        uint bucket = sf_logit_distance_bin(row_max - thread_max, SF_LOGIT_BIN_SCALE);
        bool in_head = thread_max > -INFINITY && bucket > 0u;
        uint votes = simd_sum(uint(in_head));
        if (simd_lane == 0u) scratch.group_values[simd_group] = votes;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total_head_votes = simd_sum(simd_lane < NUM_SG ? scratch.group_values[simd_lane] : 0u);
        if (total_head_votes >= uint(top_k)) {
            for (uint bin = thread_index; bin < SF_HISTOGRAM_BINS; bin += TG_SIZE) {
                atomic_store_explicit(&scratch.counts[bin], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (in_head) {
                atomic_fetch_add_explicit(&scratch.counts[bucket], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index == 0u) {
                scratch.selected_bin = int(sf_select_count_bin(scratch, uint(top_k)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // At least k distinct tokens reach this bound, one per selected thread.
            if (scratch.selected_bin > 0) {
                float group_bound = simd_min(bucket >= uint(scratch.selected_bin) ? thread_max : INFINITY);
                if (simd_lane == 0u) scratch.group_maxima[simd_group] = group_bound;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (thread_index == 0u) {
                    float bound = INFINITY;
                    for (uint group = 0u; group < NUM_SG; ++group) {
                        bound = fmin(bound, scratch.group_maxima[group]);
                    }
                    scratch.group_maxima[0] = bound;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float bound = scratch.group_maxima[0];
                if (bound == row_max) return {row_max, 0u};
                uint count = sf_gather_candidates<TG_SIZE>(
                    input_row, vocab_size, temperature, scale_logits, bound,
                    0u, SF_LAST_BIN, 0u, 0u, thread_index, scratch
                );
                uint raw = atomic_load_explicit(&scratch.candidate_count, memory_order_relaxed);
                if (raw >= uint(top_k) && raw <= SF_CANDIDATE_CAPACITY) {
                    sf_bitonic_sort_desc<TG_SIZE>(scratch.candidate_logits, scratch.candidate_token_ids, count, thread_index);
                    return {scratch.candidate_logits[uint(top_k) - 1u], count};
                }
            }
        }
    }
    for (uint bin = thread_index; bin < SF_HISTOGRAM_BINS; bin += TG_SIZE) {
        atomic_store_explicit(&scratch.counts[bin], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_tail_count = 0u;
    for (uint col = thread_index * 4u; col < vocab_size; col += TG_SIZE * 4u) {
        float4 vector_logits = sf_load4_padded(input_row, col, vocab_size, temperature, scale_logits);
        float logits[4] = {vector_logits.x, vector_logits.y, vector_logits.z, vector_logits.w};
        for (uint lane = 0u; lane < 4u; ++lane) {
            float logit = logits[lane];
            if (!isnan(logit) && logit > -INFINITY) {
                uint bin = sf_logit_distance_bin(row_max - logit, SF_LOGIT_BIN_SCALE);
                if (bin == 0u) {
                    local_tail_count += 1u;
                } else {
                    atomic_fetch_add_explicit(&scratch.counts[bin], 1u, memory_order_relaxed);
                }
            }
        }
    }
    uint group_tail_count = simd_sum(local_tail_count);
    if (simd_lane == 0u && group_tail_count != 0u) {
        atomic_fetch_add_explicit(&scratch.counts[0], group_tail_count, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (thread_index == 0u) {
        scratch.selected_bin = int(sf_select_count_bin(scratch, uint(top_k)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint selected_bin = uint(scratch.selected_bin);
    const uint count_above_bin = scratch.count_above_bin;
    const uint bin_count = scratch.bin_count;
    const uint rank_in_bin = scratch.rank_in_bin;
    const uint total_top_bins = count_above_bin + bin_count;

    if (total_top_bins <= SF_CANDIDATE_CAPACITY) {
        // Keep the sorted candidates for top-p, including all ties at the cutoff.
        const uint candidate_count = sf_gather_candidates<TG_SIZE>(
            input_row, vocab_size, temperature, scale_logits, -INFINITY,
            selected_bin, SF_LAST_BIN, 0u, 0u, thread_index, scratch
        );
        sf_bitonic_sort_desc<TG_SIZE>(scratch.candidate_logits, scratch.candidate_token_ids, candidate_count, thread_index);

        return {scratch.candidate_logits[uint(top_k) - 1u], candidate_count};
    } else if (bin_count <= SF_CANDIDATE_CAPACITY) {
        const uint candidate_count = sf_gather_candidates<TG_SIZE>(
            input_row, vocab_size, temperature, scale_logits, -INFINITY,
            selected_bin, selected_bin, 0u, 0u, thread_index, scratch
        );
        sf_bitonic_sort_desc<TG_SIZE>(scratch.candidate_logits, scratch.candidate_token_ids, candidate_count, thread_index);
        return {scratch.candidate_logits[rank_in_bin - 1u], 0u};
    } else {
        // Exact 4-pass 256-bin IEEE-754 radix select restricted to selected_bin.
        if (thread_index == 0u) {
            scratch.radix_prefix = 0u;
            scratch.rank_in_bin = rank_in_bin;
            scratch.bin_count = bin_count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint radix_prefix = scratch.radix_prefix;
            const uint remaining_rank = scratch.rank_in_bin;
            const uint current_bin_count = scratch.bin_count;
            const uint shift = 24u - pass * 8u;
            const uint radix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));

            if (remaining_rank == 1u || remaining_rank == current_bin_count) {
                const bool want_max = (remaining_rank == 1u);
                uint local_extreme = want_max ? 0u : 0xFFFFFFFFu;
                for (uint col = thread_index; col < vocab_size; col += TG_SIZE) {
                    float logit = sf_load_scaled(input_row, col, temperature, scale_logits);
                    if (!isnan(logit) && logit > -INFINITY && sf_logit_distance_bin(row_max - logit, SF_LOGIT_BIN_SCALE) == selected_bin) {
                        uint ordered_logit = sf_float_to_ordered(logit);
                        if ((ordered_logit & radix_mask) == radix_prefix) {
                            local_extreme = want_max ? max(local_extreme, ordered_logit) : min(local_extreme, ordered_logit);
                        }
                    }
                }
                uint group_extreme = want_max ? simd_max(local_extreme) : simd_min(local_extreme);
                if (simd_lane == 0u) scratch.group_values[simd_group] = group_extreme;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (thread_index == 0u) {
                    uint extreme = want_max ? 0u : 0xFFFFFFFFu;
                    for (uint group = 0u; group < NUM_SG; ++group) {
                        extreme = want_max ? max(extreme, scratch.group_values[group]) : min(extreme, scratch.group_values[group]);
                    }
                    scratch.radix_prefix = extreme;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                break;
            }

            for (uint bin = thread_index; bin < SF_HISTOGRAM_BINS; bin += TG_SIZE) {
                atomic_store_explicit(&scratch.counts[bin], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint col = thread_index; col < vocab_size; col += TG_SIZE) {
                float logit = sf_load_scaled(input_row, col, temperature, scale_logits);
                if (!isnan(logit) && logit > -INFINITY && sf_logit_distance_bin(row_max - logit, SF_LOGIT_BIN_SCALE) == selected_bin) {
                    uint ordered_logit = sf_float_to_ordered(logit);
                    if ((ordered_logit & radix_mask) == radix_prefix) {
                        atomic_fetch_add_explicit(&scratch.counts[(ordered_logit >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (thread_index == 0u) {
                scratch.radix_prefix = radix_prefix | (sf_select_count_bin(scratch, remaining_rank) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return {sf_ordered_to_float(scratch.radix_prefix), 0u};
    }
}

template <uint TG_SIZE, typename InPtr>
inline SamplingCutoff sf_select_top_p(
    InPtr input_row, uint vocab_size, float temperature, bool scale_logits,
    float row_max, float minimum_logit, float top_p, uint sorted_count,
    uint thread_index, uint simd_group, uint simd_lane,
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    // Bound the fixed-point sum by the vocabulary size.
    const float mass_scale = float(1u << clz(vocab_size));
    if (sorted_count != 0u) {
        auto mass = sf_scan_candidate_mass<TG_SIZE>(
            scratch, sorted_count, minimum_logit, row_max, mass_scale,
            thread_index, simd_group, simd_lane
        );
        sf_select_sorted_top_p<TG_SIZE>(
            scratch, sorted_count, minimum_logit, mass, sf_top_p_budget(mass.total, top_p),
            thread_index, simd_group, simd_lane
        );
        return scratch.cutoff;
    }

    // Bin 0 (distance >= 15.9375) accumulates in registers to avoid atomic contention.
    for (uint bin = thread_index; bin < SF_HISTOGRAM_BINS; bin += TG_SIZE) {
        atomic_store_explicit(&scratch.counts[bin], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.mass_low[bin], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.mass_high[bin], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_tail_count = 0u;
    float local_tail_mass = 0.0f;
    for (uint col = thread_index * 4u; col < vocab_size; col += TG_SIZE * 4u) {
        float4 vector_logits = sf_load4_padded(input_row, col, vocab_size, temperature, scale_logits);
        float logits[4] = {vector_logits.x, vector_logits.y, vector_logits.z, vector_logits.w};
        for (uint lane = 0u; lane < 4u; ++lane) {
            float logit = logits[lane];
            if (!isnan(logit) && logit >= minimum_logit && logit > -INFINITY) {
                float distance = row_max - logit;
                uint bin = sf_logit_distance_bin(distance, SF_LOGIT_BIN_SCALE);
                if (bin == 0u) {
                    local_tail_count += 1u;
                    local_tail_mass += exp(-distance);
                } else {
                    float weight = exp(-distance);
                    atomic_fetch_add_explicit(&scratch.counts[bin], 1u, memory_order_relaxed);
                    uint q_hi, q_lo;
                    sf_float_to_q32(weight * mass_scale, q_hi, q_lo);
                    if ((q_hi | q_lo) != 0u) {
                        sf_atomic_add_u64(&scratch.mass_low[bin], &scratch.mass_high[bin], q_hi, q_lo);
                    }
                }
            }
        }
    }
    uint group_tail_count = simd_sum(local_tail_count);
    float group_tail_mass = simd_sum(local_tail_mass);
    if (simd_lane == 0u) {
        if (group_tail_count != 0u) {
            atomic_fetch_add_explicit(&scratch.counts[0], group_tail_count, memory_order_relaxed);
        }
        if (group_tail_mass > 0.0f) {
            uint m_hi, m_lo;
            sf_float_to_q32(group_tail_mass * mass_scale, m_hi, m_lo);
            if ((m_hi | m_lo) != 0u) {
                sf_atomic_add_u64(&scratch.mass_low[0], &scratch.mass_high[0], m_hi, m_lo);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (thread_index == 0u) {
        // Sum histogram mass before applying the top-p budget.
        uint tot_hi = 0u;
        uint tot_lo = 0u;
        for (int bin = int(SF_HISTOGRAM_BINS) - 1; bin >= 0; --bin) {
            uint b_hi = atomic_load_explicit(&scratch.mass_high[bin], memory_order_relaxed);
            uint b_lo = atomic_load_explicit(&scratch.mass_low[bin], memory_order_relaxed);
            sf_add_u64(tot_hi, tot_lo, b_hi, b_lo, tot_hi, tot_lo);
        }
        scratch.mass_budget = sf_top_p_budget(
            (ulong(tot_hi) << 32u) | tot_lo, top_p
        );
        scratch.mass_above_high = 0u;
        scratch.mass_above_low = 0u;
        scratch.selected_bin = int(sf_select_mass_bin(scratch));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint selected_bin = uint(scratch.selected_bin);
    const uint bin_count = scratch.bin_count;

    bool sort_candidates = (bin_count <= SF_CANDIDATE_CAPACITY);
    uint candidate_count = bin_count;

    if (sort_candidates) {
        // Gather the cutoff bin without recomputing the mass of earlier bins.
        candidate_count = sf_gather_candidates<TG_SIZE>(
            input_row, vocab_size, temperature, scale_logits, minimum_logit,
            selected_bin, selected_bin, 0u, 0u, thread_index, scratch
        );
    } else {
        // Exact 4-pass IEEE-754 256-bin radix refinement restricted to selected_bin.
        if (thread_index == 0u) scratch.radix_prefix = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint radix_prefix = scratch.radix_prefix;
            const uint shift = 24u - pass * 8u;
            const uint radix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));

            for (uint bin = thread_index; bin < SF_HISTOGRAM_BINS; bin += TG_SIZE) {
                atomic_store_explicit(&scratch.counts[bin], 0u, memory_order_relaxed);
                atomic_store_explicit(&scratch.mass_low[bin], 0u, memory_order_relaxed);
                atomic_store_explicit(&scratch.mass_high[bin], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint col = thread_index; col < vocab_size; col += TG_SIZE) {
                float logit = sf_load_scaled(input_row, col, temperature, scale_logits);
                if (!isnan(logit) && logit >= minimum_logit && logit > -INFINITY) {
                    float distance = row_max - logit;
                    if (sf_logit_distance_bin(distance, SF_LOGIT_BIN_SCALE) == selected_bin) {
                        uint ordered_logit = sf_float_to_ordered(logit);
                        if ((ordered_logit & radix_mask) == radix_prefix) {
                            uint bin = (ordered_logit >> shift) & 0xFFu;
                            atomic_fetch_add_explicit(&scratch.counts[bin], 1u, memory_order_relaxed);
                            uint q_hi, q_lo;
                            sf_float_to_q32(exp(-distance) * mass_scale, q_hi, q_lo);
                            if ((q_hi | q_lo) != 0u) {
                                sf_atomic_add_u64(&scratch.mass_low[bin], &scratch.mass_high[bin], q_hi, q_lo);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (thread_index == 0u) {
                scratch.radix_prefix = radix_prefix | (sf_select_mass_bin(scratch) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (scratch.bin_count <= SF_CANDIDATE_CAPACITY && pass < 3u) {
                const uint next_prefix = scratch.radix_prefix;
                const uint next_mask = ~0u << shift;
                candidate_count = sf_gather_candidates<TG_SIZE>(
                    input_row, vocab_size, temperature, scale_logits, minimum_logit,
                    selected_bin, selected_bin, next_prefix, next_mask, thread_index, scratch
                );
                sort_candidates = true;
                break;
            }
        }
    }

    const ulong mass_above = (ulong(scratch.mass_above_high) << 32u) | scratch.mass_above_low;
    const ulong remaining_mass = scratch.mass_budget - mass_above;
    if (sort_candidates) {
        sf_bitonic_sort_desc<TG_SIZE>(scratch.candidate_logits, scratch.candidate_token_ids, candidate_count, thread_index);
        auto mass = sf_scan_candidate_mass<TG_SIZE>(
            scratch, candidate_count, minimum_logit, row_max, mass_scale,
            thread_index, simd_group, simd_lane
        );
        sf_select_sorted_top_p<TG_SIZE>(
            scratch, candidate_count, minimum_logit, mass, remaining_mass,
            thread_index, simd_group, simd_lane
        );
    } else {
        // All 4 radix passes ran: >SF_CANDIDATE_CAPACITY tokens share the exact boundary float.
        if (thread_index == 0u) {
            float cutoff = sf_ordered_to_float(scratch.radix_prefix);
            uint boundary_count = scratch.bin_count;
            uint tie_hi, tie_lo;
            sf_float_to_q32(exp(cutoff - row_max) * mass_scale, tie_hi, tie_lo);
            ulong tie_mass = (ulong(tie_hi) << 32u) | tie_lo;
            uint kept_boundary_count = boundary_count;
            if (tie_mass > 0u) {
                ulong required = remaining_mass == 0u ? 0u : 1u + (remaining_mass - 1u) / tie_mass;
                kept_boundary_count = uint(min(ulong(boundary_count), required));
            }
            if (mass_above == 0u && kept_boundary_count == 0u) kept_boundary_count = 1u;
            scratch.cutoff.minimum_logit = cutoff;
            scratch.cutoff.last_token_id = 0xFFFFFFFFu;
            scratch.cutoff.kept_boundary_count = kept_boundary_count;
            scratch.cutoff.boundary_count = boundary_count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch.cutoff;
}

inline float sf_mask_logit(float value, uint token_id, SamplingCutoff cutoff) {
    bool keep = !isnan(value) && value > -INFINITY && (
        value > cutoff.minimum_logit ||
        (value == cutoff.minimum_logit && token_id <= cutoff.last_token_id)
    );
    return keep ? value : -INFINITY;
}

template <uint TG_SIZE, typename InPtr>
inline void sf_write_filtered_row(
    InPtr input_row, device float* output_row, uint vocab_size,
    float temperature, bool scale_logits, SamplingCutoff cutoff,
    uint thread_index, uint simd_group, uint simd_lane,
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    const uint vector_end = vocab_size & ~3u;
    const float p_cutoff = cutoff.minimum_logit;
    const uint keep_ties = cutoff.kept_boundary_count;
    const uint tie_count = cutoff.boundary_count;

    // Large tie groups need a prefix count to retain the first boundary tokens.
    if (keep_ties >= tie_count) {
        for (uint col = thread_index * 4u; col < vector_end; col += TG_SIZE * 4u) {
            float4 vector_logits = sf_load4_scaled(input_row, col, temperature, scale_logits);
            output_row[col] = sf_mask_logit(vector_logits.x, col, cutoff);
            output_row[col + 1u] = sf_mask_logit(vector_logits.y, col + 1u, cutoff);
            output_row[col + 2u] = sf_mask_logit(vector_logits.z, col + 2u, cutoff);
            output_row[col + 3u] = sf_mask_logit(vector_logits.w, col + 3u, cutoff);
        }
        for (uint col = vector_end + thread_index; col < vocab_size; col += TG_SIZE) {
            float logit = sf_load_scaled(input_row, col, temperature, scale_logits);
            output_row[col] = sf_mask_logit(logit, col, cutoff);
        }
    } else {
        uint ties_seen = 0u;
        for (uint base = 0u; base < vocab_size; base += TG_SIZE) {
            uint col = base + thread_index;
            float logit = (col < vocab_size) ? sf_load_scaled(input_row, col, temperature, scale_logits) : -INFINITY;
            bool is_tie = (col < vocab_size) && !isnan(logit) && (logit == p_cutoff);
            uint lane_flag = is_tie ? 1u : 0u;
            uint lane_excl = simd_prefix_exclusive_sum(lane_flag);
            uint sg_tot = simd_sum(lane_flag);
            if (simd_lane == 0u) scratch.group_values[simd_group] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_offset = 0u;
            uint chunk_tot = 0u;
            for (uint s = 0u; s < NUM_SG; ++s) {
                uint c = scratch.group_values[s];
                if (s < simd_group) sg_offset += c;
                chunk_tot += c;
            }
            uint my_rank = ties_seen + sg_offset + lane_excl;

            if (col < vocab_size) {
                bool keep = !isnan(logit) && logit > -INFINITY && (
                    (logit > p_cutoff) || (is_tie && my_rank < keep_ties)
                );
                output_row[col] = keep ? logit : -INFINITY;
            }
            ties_seen += chunk_tot;
            if (base + TG_SIZE < vocab_size) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <uint TG_SIZE, typename InPtr>
inline void sampling_filter_row(
    InPtr input, device float* output, uint vocab_size,
    float temperature, int top_k, float top_p, float min_p, bool in_place,
    uint thread_index, uint simd_group, uint simd_lane,
    threadgroup SamplingFilterScratch<TG_SIZE>& scratch
) {
    const bool greedy = temperature <= 0.0f;
    const bool scale_logits = !greedy && temperature != 1.0f;
    const bool filter_top_k = top_k > 0 && uint(top_k) < vocab_size;
    if (greedy || (!filter_top_k && top_p >= 1.0f && min_p <= 0.0f)) {
        if (!in_place || scale_logits) {
            sf_copy_row<TG_SIZE>(input, output, vocab_size, temperature, scale_logits, thread_index);
        }
        return;
    }

    float thread_max;
    SamplingRowSummary row = sf_reduce_row<TG_SIZE>(
        input, vocab_size, temperature, scale_logits, thread_max,
        thread_index, simd_group, simd_lane, scratch
    );
    if (row.valid_count == 0u) {
        if (!in_place || scale_logits) {
            sf_copy_row<TG_SIZE>(input, output, vocab_size, temperature, scale_logits, thread_index);
        }
        return;
    }

    SamplingTopK selected = sf_select_top_k<TG_SIZE>(
        input, vocab_size, temperature, scale_logits, top_k, row, thread_max,
        thread_index, simd_group, simd_lane, scratch
    );
    float min_p_cutoff = min_p > 0.0f ? row.maximum + log(min_p) : -INFINITY;
    SamplingCutoff cutoff = {fmax(selected.minimum_logit, min_p_cutoff), 0xFFFFFFFFu, 0u, 0u};
    // Upstream softmax is NaN for +inf rows, so top-p leaves top-k intact.
    if (top_p < 1.0f && isfinite(row.maximum)) {
        cutoff = sf_select_top_p<TG_SIZE>(
            input, vocab_size, temperature, scale_logits,
            row.maximum, cutoff.minimum_logit, top_p, selected.sorted_count,
            thread_index, simd_group, simd_lane, scratch
        );
    }
    sf_write_filtered_row<TG_SIZE>(
        input, output, vocab_size, temperature, scale_logits, cutoff,
        thread_index, simd_group, simd_lane, scratch
    );
}

#define SAMPLING_FILTER_ARGS(T) \
    const device T* logits [[buffer(0)]], \
    const device float* temperatures [[buffer(1)]], \
    const device int* top_k [[buffer(2)]], \
    const device float* top_p [[buffer(3)]], \
    const device float* min_p [[buffer(4)]], \
    device float* output [[buffer(5)]], \
    constant uint& vocab_size [[buffer(6)]], \
    uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint simd_group [[simdgroup_index_in_threadgroup]], \
    uint simd_lane [[thread_index_in_simdgroup]]

template <typename T>
kernel void sampling_filter(SAMPLING_FILTER_ARGS(T)) {
    threadgroup SamplingFilterScratch<SF_THREADGROUP_SIZE> scratch;
    const ulong offset = ulong(row) * vocab_size;
    sampling_filter_row<SF_THREADGROUP_SIZE>(
        logits + offset, output + offset, vocab_size,
        temperatures[row], top_k[row], top_p[row], min_p[row], false,
        tid, simd_group, simd_lane, scratch
    );
}

template [[host_name("sampling_filter_half")]] kernel void sampling_filter<half>(SAMPLING_FILTER_ARGS(half));
template [[host_name("sampling_filter_bfloat16_t")]] kernel void sampling_filter<bfloat>(SAMPLING_FILTER_ARGS(bfloat));
template [[host_name("sampling_filter_float")]] kernel void sampling_filter<float>(SAMPLING_FILTER_ARGS(float));
#undef SAMPLING_FILTER_ARGS

kernel void mps_sampling_filter(
    device float* logits [[buffer(0)]],
    const device int* top_k [[buffer(1)]],
    const device float* top_p [[buffer(2)]],
    constant long& vocab_size [[buffer(3)]],
    constant long& row_stride [[buffer(4)]],
    constant long& has_k [[buffer(5)]],
    constant long& has_p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup SamplingFilterScratch<SF_THREADGROUP_SIZE> smem;
    device float* row_ptr = logits + uint64_t(row) * uint64_t(row_stride);
    int k_val = has_k ? top_k[row] : 0;
    float p_val = has_p ? top_p[row] : 1.0f;
    sampling_filter_row<SF_THREADGROUP_SIZE>(
        row_ptr,
        row_ptr,
        uint(vocab_size),
        1.0f,
        k_val,
        p_val,
        0.0f,
        true,
        tid,
        sg_id,
        lane_id,
        smem
    );
}
