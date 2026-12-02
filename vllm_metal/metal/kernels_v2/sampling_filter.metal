// SPDX-License-Identifier: Apache-2.0
// Unified per-row temperature, top-k, min-p, and top-p logit filtering kernel
// shared by MLX (mx.fast.metal_kernel) and PyTorch MPS (torch.mps.compile_shader).
//
// Semantics match upstream vLLM's apply_min_p + apply_top_k_top_p:
//   1. Greedy rows (temperature <= 0) pass through untouched.
//   2. Positive temperatures scale logits on the fly without an intermediate buffer.
//   3. top-k masks by value (>= k-th largest valid logit), keeping all ties
//      at the k-th value.
//   4. min-p masks in log space (< row_max + log(min_p)).
//   5. top-p keeps descending candidates while leading probability mass < p
//      (always keeping at least the top-1 candidate), with deterministic
//      vocabulary-order tie breaking when top-p cuts through a tie group.
//
// Algorithm (O(V) per row, zero full-vocab sort, zero global workspace):
//   - Pass 1: 4-wide coalesced row max and valid-token count (no atomics).
//   - Pass 2 (top-k): 256-bin uniform distance histogram over
//     d = row_max - v (width 1/16, bin 0 accumulated in registers). When all
//     elements in bins >= chosen_bin fit in SRAM (<= SF_CAND_CAP), gather
//     (value, col) pairs and bitonic-sort in threadgroup memory (also solving
//     top-p and exact tie cutoff_col in SRAM with zero extra global reads).
//     Otherwise refine chosen_bin via exact 4-pass 256-bin IEEE-754 radix select.
//   - Pass 3 (top-p): fused 256-bin uniform distance fixed-point mass histogram
//     computing total mass Z and the cutoff bin in one sweep. If chosen_bin
//     fits in SRAM, gather (no exp) and bitonic-sort; otherwise refine via exact
//     4-pass IEEE-754 radix search in the same fixed-point mass units.
//   - Pass 4: barrier-free 4-wide vectorized writeback of masked FP32 logits in
//     original vocabulary order (in-place safe when in_row == out_row).

// Histogram bins cover 1/16-logit intervals; large bins use radix selection.
constexpr constant uint SF_HISTOGRAM_BINS = 256u;
constexpr constant uint SF_LAST_BIN = SF_HISTOGRAM_BINS - 1u;
constexpr constant float SF_LOGIT_BIN_SCALE = 16.0f;
constexpr constant uint SF_CAND_CAP = 1024u;
// Split 64-bit sums retain small weights without floating-point atomic rounding.
constexpr constant float SF_Q32_UNIT = 4294967296.0f;

template <uint TG_SIZE>
struct SamplingFilterScratch {
    static constexpr constant uint NUM_SG = TG_SIZE / 32u;
    atomic_uint hist[SF_HISTOGRAM_BINS];
    atomic_uint mass_lo[SF_HISTOGRAM_BINS];
    atomic_uint mass_hi[SF_HISTOGRAM_BINS];
    float cand_val[SF_CAND_CAP];
    uint cand_col[SF_CAND_CAP];
    float sg_f[NUM_SG];
    uint sg_u[NUM_SG];
    ulong sg_mass[NUM_SG];
    float row_max;
    uint valid_count;
    uint prefix;
    uint remaining;
    uint bucket_cnt;
    uint mass_above_lo;
    uint mass_above_hi;
    ulong mass_budget;
    float k_cutoff;
    float p_cutoff;
    uint cutoff_col;
    uint tie_count;
    uint keep_ties;
    atomic_uint surv_cnt;
    int chosen_bin;
    uint above_cnt;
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
inline float sf_load_scaled(InPtr row, uint col, float temp, bool do_scale) {
    float v = float(row[col]);
    return do_scale ? (v / temp) : v;
}

template <typename InPtr>
inline float4 sf_load4_scaled(InPtr row, uint base_col, float temp, bool do_scale) {
    float4 v = float4(
        float(row[base_col]),
        float(row[base_col + 1u]),
        float(row[base_col + 2u]),
        float(row[base_col + 3u])
    );
    return do_scale ? (v / temp) : v;
}

// Pad only the final partial vector; callers exclude -inf from selection.
template <typename InPtr>
inline float4 sf_load4_padded(InPtr row, uint col, uint vocab_size, float temp, bool do_scale) {
    if (col + 3u < vocab_size) return sf_load4_scaled(row, col, temp, do_scale);
    float4 values = -INFINITY;
    for (uint lane = 0u; col + lane < vocab_size; ++lane) {
        values[lane] = sf_load_scaled(row, col + lane, temp, do_scale);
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
    ulong prefix = 0u;
    for (uint shift = 0u; shift < 64u; shift += 16u) {
        uint part = uint(mass >> shift) & 0xFFFFu;
        prefix += ulong(simd_prefix_exclusive_sum(part)) << shift;
    }
    return prefix;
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

// Monotonic distance bin for d = row_max - v >= 0: bin 255 is [0, 1/scale),
// bin 0 holds the tail d >= 255/scale.
inline uint sf_d_bin(float d, float scale) {
    // Equal +inf logits belong to the highest bin, just like finite ties.
    if (isnan(d)) return SF_LAST_BIN;
    float f = d * scale;
    if (f <= 0.0f) return SF_LAST_BIN;
    uint idx = (f >= float(SF_LAST_BIN)) ? SF_LAST_BIN : uint(f);
    return SF_LAST_BIN - idx;
}

// Only thread 0 selects a bin after the histogram writers synchronize.
template <uint TG_SIZE>
inline uint sf_select_count_bin(threadgroup SamplingFilterScratch<TG_SIZE>& smem, uint remaining) {
    uint above = 0u;
    for (int bin = int(SF_LAST_BIN); bin >= 0; --bin) {
        uint count = atomic_load_explicit(&smem.hist[bin], memory_order_relaxed);
        if (count >= remaining) {
            smem.above_cnt = above;
            smem.remaining = remaining;
            smem.bucket_cnt = count;
            return uint(bin);
        }
        above += count;
        remaining -= count;
    }
    return 0u;
}

template <uint TG_SIZE>
inline uint sf_select_mass_bin(threadgroup SamplingFilterScratch<TG_SIZE>& smem) {
    uint mass_hi = smem.mass_above_hi;
    uint mass_lo = smem.mass_above_lo;
    uint selected = 0u;
    for (int bin = int(SF_LAST_BIN); bin >= 0; --bin) {
        uint count = atomic_load_explicit(&smem.hist[bin], memory_order_relaxed);
        if (count == 0u) continue;
        selected = uint(bin);
        smem.mass_above_hi = mass_hi;
        smem.mass_above_lo = mass_lo;
        smem.bucket_cnt = count;
        uint bin_hi = atomic_load_explicit(&smem.mass_hi[bin], memory_order_relaxed);
        uint bin_lo = atomic_load_explicit(&smem.mass_lo[bin], memory_order_relaxed);
        sf_add_u64(mass_hi, mass_lo, bin_hi, bin_lo, mass_hi, mass_lo);
        if (sf_ge_u64(mass_hi, mass_lo, uint(smem.mass_budget >> 32u), uint(smem.mass_budget))) break;
    }
    return selected;
}

// Gather a bounded bin range, optionally narrowed to a radix prefix.
template <uint TG_SIZE, typename InPtr>
inline uint sf_gather_candidates(
    InPtr row, uint vocab_size, float temp, bool do_scale, float min_logit,
    uint first_bin, uint last_bin, uint radix_prefix, uint radix_mask,
    uint tid, threadgroup SamplingFilterScratch<TG_SIZE>& smem
) {
    if (tid == 0u) atomic_store_explicit(&smem.surv_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid * 4u; col < vocab_size; col += TG_SIZE * 4u) {
        float4 values = sf_load4_padded(row, col, vocab_size, temp, do_scale);
        for (uint lane = 0u; lane < 4u; ++lane) {
            float value = values[lane];
            if (isnan(value) || value <= -INFINITY || value < min_logit) continue;
            uint bin = sf_d_bin(smem.row_max - value, SF_LOGIT_BIN_SCALE);
            if (bin < first_bin || bin > last_bin) continue;
            if ((sf_float_to_ordered(value) & radix_mask) != radix_prefix) continue;
            uint index = atomic_fetch_add_explicit(&smem.surv_cnt, 1u, memory_order_relaxed);
            if (index < SF_CAND_CAP) {
                smem.cand_val[index] = value;
                smem.cand_col[index] = col + lane;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return min(atomic_load_explicit(&smem.surv_cnt, memory_order_relaxed), SF_CAND_CAP);
}

// Parallel bitonic sort of (vals, cols) descending by value, ties broken by ascending col.
template <uint TG_SIZE>
inline void sf_bitonic_sort_desc(
    threadgroup float* vals,
    threadgroup uint* cols,
    uint n,
    uint tid
) {
    uint sort_n = 1u;
    while (sort_n < n) sort_n <<= 1u;
    for (uint i = n + tid; i < sort_n; i += TG_SIZE) {
        vals[i] = -INFINITY;
        cols[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= sort_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < sort_n; i += TG_SIZE) {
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

// Candidates are sorted by score and then token ID. Scan their mass in parallel.
template <uint TG_SIZE>
inline void sf_select_sorted_top_p(
    threadgroup SamplingFilterScratch<TG_SIZE>& smem,
    uint num_candidates,
    float row_max,
    float mass_scale,
    ulong mass_budget,
    uint tid,
    uint sg_id,
    uint lane_id
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;
    ulong mass_before = 0u;
    uint last_kept = 0u;
    for (uint base = 0u; base < num_candidates; base += TG_SIZE) {
        uint index = base + tid;
        float weight = index < num_candidates ? exp(smem.cand_val[index] - row_max) : 0.0f;
        ulong mass = sf_probability_mass(weight, mass_scale);
        ulong leading_mass = sf_prefix_mass(mass);
        if (lane_id == 31u) smem.sg_mass[sg_id] = leading_mass + mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong chunk_mass = 0u;
        for (uint group = 0u; group < NUM_SG; ++group) {
            if (group < sg_id) leading_mass += smem.sg_mass[group];
            chunk_mass += smem.sg_mass[group];
        }
        if (index < num_candidates && (index == 0u || mass_before + leading_mass < mass_budget)) {
            last_kept = index;
        }
        mass_before += chunk_mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint group_last = simd_max(last_kept);
    if (lane_id == 0u) smem.sg_u[sg_id] = group_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint group = 0u; group < NUM_SG; ++group) {
            last_kept = max(last_kept, smem.sg_u[group]);
        }
        smem.p_cutoff = smem.cand_val[last_kept];
        smem.cutoff_col = smem.cand_col[last_kept];
        // Sorted candidates use cutoff_col; only the radix path needs tie counts.
        smem.keep_ties = 0u;
        smem.tie_count = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TG_SIZE, typename InPtr>
inline void sampling_filter_row(
    InPtr in_row,
    device float* out_row,
    uint vocab_size,
    float temp,
    int k_param,
    float p_param,
    float min_p_param,
    bool in_place,
    uint tid,
    uint sg_id,
    uint lane_id,
    threadgroup SamplingFilterScratch<TG_SIZE>& smem
) {
    constexpr uint NUM_SG = TG_SIZE / 32u;

    const bool is_greedy = (temp <= 0.0f);
    const bool do_scale = (!is_greedy && temp != 1.0f);
    const bool do_k = (!is_greedy && k_param > 0 && uint(k_param) < vocab_size);
    bool do_p = (!is_greedy && p_param < 1.0f);
    const bool do_min_p = (!is_greedy && min_p_param > 0.0f);

    const uint vec4_end = vocab_size & ~3u;

    if (is_greedy || (!do_k && !do_p && !do_min_p)) {
        if (!in_place || do_scale) {
            for (uint col = tid * 4u; col < vec4_end; col += TG_SIZE * 4u) {
                float4 v4 = sf_load4_scaled(in_row, col, temp, do_scale);
                out_row[col] = v4.x;
                out_row[col + 1u] = v4.y;
                out_row[col + 2u] = v4.z;
                out_row[col + 3u] = v4.w;
            }
            for (uint col = vec4_end + tid; col < vocab_size; col += TG_SIZE) {
                out_row[col] = sf_load_scaled(in_row, col, temp, do_scale);
            }
        }
        return;
    }

    // Pass 1: 4-wide coalesced row max and valid-token count (no atomics).
    float local_max = -INFINITY;
    uint local_valid = 0u;
    for (uint col = tid * 4u; col < vec4_end; col += TG_SIZE * 4u) {
        float4 v4 = sf_load4_scaled(in_row, col, temp, do_scale);
        if (!isnan(v4.x) && v4.x > -INFINITY) { local_max = fmax(local_max, v4.x); local_valid += 1u; }
        if (!isnan(v4.y) && v4.y > -INFINITY) { local_max = fmax(local_max, v4.y); local_valid += 1u; }
        if (!isnan(v4.z) && v4.z > -INFINITY) { local_max = fmax(local_max, v4.z); local_valid += 1u; }
        if (!isnan(v4.w) && v4.w > -INFINITY) { local_max = fmax(local_max, v4.w); local_valid += 1u; }
    }
    for (uint col = vec4_end + tid; col < vocab_size; col += TG_SIZE) {
        float v = sf_load_scaled(in_row, col, temp, do_scale);
        if (!isnan(v) && v > -INFINITY) {
            local_max = fmax(local_max, v);
            local_valid += 1u;
        }
    }

    float sg_m = simd_max(local_max);
    uint sg_c = simd_sum(local_valid);
    if (lane_id == 0u) {
        smem.sg_f[sg_id] = sg_m;
        smem.sg_u[sg_id] = sg_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = -INFINITY;
        uint c = 0u;
        for (uint s = 0u; s < NUM_SG; ++s) {
            m = fmax(m, smem.sg_f[s]);
            c += smem.sg_u[s];
        }
        smem.row_max = m;
        smem.valid_count = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float row_max = smem.row_max;
    const uint valid_count = smem.valid_count;

    // All -inf or all NaN: leave values unmasked (only scale/copy if needed).
    if (valid_count == 0u) {
        if (!in_place || do_scale) {
            for (uint col = tid; col < vocab_size; col += TG_SIZE) {
                out_row[col] = sf_load_scaled(in_row, col, temp, do_scale);
            }
        }
        return;
    }

    const float min_p_thresh = do_min_p ? (row_max + log(min_p_param)) : -INFINITY;

    // Upstream softmax is NaN for +inf rows, so top-p leaves top-k intact.
    do_p = do_p && isfinite(row_max);

    // Scale to the vocabulary bound without overflowing the summed fixed-point mass.
    const float mass_scale = float(1u << clz(vocab_size));

    // Pass 2: exact top-k cutoff (value threshold; keeps all ties at the k-th value).
    float kth_val = -INFINITY;
    bool top_p_already_solved = false;

    if (do_k && valid_count > uint(k_param)) {
        if (k_param == 1) {
            kth_val = row_max;
        } else {
            for (uint b = tid; b < SF_HISTOGRAM_BINS; b += TG_SIZE) {
                atomic_store_explicit(&smem.hist[b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint local_bin0 = 0u;
            for (uint col = tid * 4u; col < vocab_size; col += TG_SIZE * 4u) {
                float4 v4 = sf_load4_padded(in_row, col, vocab_size, temp, do_scale);
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                for (uint m = 0u; m < 4u; ++m) {
                    float v = vals[m];
                    if (!isnan(v) && v > -INFINITY) {
                        uint b = sf_d_bin(row_max - v, SF_LOGIT_BIN_SCALE);
                        if (b == 0u) {
                            local_bin0 += 1u;
                        } else {
                            atomic_fetch_add_explicit(&smem.hist[b], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            uint sg_b0 = simd_sum(local_bin0);
            if (lane_id == 0u && sg_b0 != 0u) {
                atomic_fetch_add_explicit(&smem.hist[0], sg_b0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                smem.chosen_bin = int(sf_select_count_bin(smem, uint(k_param)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint chosen_b = uint(smem.chosen_bin);
            const uint above_cnt = smem.above_cnt;
            const uint bcnt = smem.bucket_cnt;
            const uint rem_in_bin = smem.remaining;
            const uint total_top_bins = above_cnt + bcnt;

            if (total_top_bins <= SF_CAND_CAP) {
                // Fast path: all tokens in bins >= chosen_b fit in SRAM (includes every tie
                // at kth_val because equal floats map to the same distance bin).
                const uint n_gathered = sf_gather_candidates<TG_SIZE>(
                    in_row, vocab_size, temp, do_scale, -INFINITY,
                    chosen_b, SF_LAST_BIN, 0u, 0u, tid, smem
                );
                sf_bitonic_sort_desc<TG_SIZE>(smem.cand_val, smem.cand_col, n_gathered, tid);

                if (tid == 0u) {
                    float kv = smem.cand_val[uint(k_param) - 1u];
                    float lo_val = fmax(kv, min_p_thresh);
                    smem.k_cutoff = kv;
                    if (do_p) {
                        // Solve top-p and exact tie cutoff_col directly in SRAM.
                        ulong total_mass = 0u;
                        uint num_candidates = 0u;
                        for (uint i = 0u; i < n_gathered; ++i) {
                            float v = smem.cand_val[i];
                            if (v < lo_val) break;
                            float d = row_max - v;
                            total_mass += sf_probability_mass(exp(-d), mass_scale);
                            num_candidates = i + 1u;
                        }
                        smem.bucket_cnt = num_candidates;
                        smem.mass_budget = sf_top_p_budget(total_mass, p_param);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                kth_val = smem.k_cutoff;
                if (do_p) {
                    sf_select_sorted_top_p<TG_SIZE>(
                        smem, smem.bucket_cnt, row_max, mass_scale, smem.mass_budget,
                        tid, sg_id, lane_id
                    );
                }
                top_p_already_solved = do_p;
            } else if (bcnt <= SF_CAND_CAP) {
                const uint n_bin = sf_gather_candidates<TG_SIZE>(
                    in_row, vocab_size, temp, do_scale, -INFINITY,
                    chosen_b, chosen_b, 0u, 0u, tid, smem
                );
                sf_bitonic_sort_desc<TG_SIZE>(smem.cand_val, smem.cand_col, n_bin, tid);
                kth_val = smem.cand_val[rem_in_bin - 1u];
            } else {
                // Exact 4-pass 256-bin IEEE-754 radix select restricted to chosen_b.
                if (tid == 0u) {
                    smem.prefix = 0u;
                    smem.remaining = rem_in_bin;
                    smem.bucket_cnt = bcnt;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pass = 0u; pass < 4u; ++pass) {
                    const uint pref = smem.prefix;
                    const uint rem = smem.remaining;
                    const uint cur_bcnt = smem.bucket_cnt;
                    const uint shift = 24u - pass * 8u;
                    const uint pref_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));

                    if (rem == 1u || rem == cur_bcnt) {
                        const bool want_max = (rem == 1u);
                        uint local_ext = want_max ? 0u : 0xFFFFFFFFu;
                        for (uint col = tid; col < vocab_size; col += TG_SIZE) {
                            float v = sf_load_scaled(in_row, col, temp, do_scale);
                            if (!isnan(v) && v > -INFINITY && sf_d_bin(row_max - v, SF_LOGIT_BIN_SCALE) == chosen_b) {
                                uint o = sf_float_to_ordered(v);
                                if ((o & pref_mask) == pref) {
                                    local_ext = want_max ? max(local_ext, o) : min(local_ext, o);
                                }
                            }
                        }
                        uint sg_ext = want_max ? simd_max(local_ext) : simd_min(local_ext);
                        if (lane_id == 0u) smem.sg_u[sg_id] = sg_ext;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0u) {
                            uint ext = want_max ? 0u : 0xFFFFFFFFu;
                            for (uint s = 0u; s < NUM_SG; ++s) {
                                ext = want_max ? max(ext, smem.sg_u[s]) : min(ext, smem.sg_u[s]);
                            }
                            smem.prefix = ext;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        break;
                    }

                    for (uint b = tid; b < SF_HISTOGRAM_BINS; b += TG_SIZE) {
                        atomic_store_explicit(&smem.hist[b], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint col = tid; col < vocab_size; col += TG_SIZE) {
                        float v = sf_load_scaled(in_row, col, temp, do_scale);
                        if (!isnan(v) && v > -INFINITY && sf_d_bin(row_max - v, SF_LOGIT_BIN_SCALE) == chosen_b) {
                            uint o = sf_float_to_ordered(v);
                            if ((o & pref_mask) == pref) {
                                atomic_fetch_add_explicit(&smem.hist[(o >> shift) & 0xFFu], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tid == 0u) {
                        smem.prefix = pref | (sf_select_count_bin(smem, rem) << shift);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                kth_val = sf_ordered_to_float(smem.prefix);
            }
        }
    }

    const float lo = fmax(kth_val, min_p_thresh);

    if (!do_p) {
        for (uint col = tid * 4u; col < vec4_end; col += TG_SIZE * 4u) {
            float4 v4 = sf_load4_scaled(in_row, col, temp, do_scale);
            out_row[col]      = (!isnan(v4.x) && v4.x >= lo && v4.x > -INFINITY) ? v4.x : -INFINITY;
            out_row[col + 1u] = (!isnan(v4.y) && v4.y >= lo && v4.y > -INFINITY) ? v4.y : -INFINITY;
            out_row[col + 2u] = (!isnan(v4.z) && v4.z >= lo && v4.z > -INFINITY) ? v4.z : -INFINITY;
            out_row[col + 3u] = (!isnan(v4.w) && v4.w >= lo && v4.w > -INFINITY) ? v4.w : -INFINITY;
        }
        for (uint col = vec4_end + tid; col < vocab_size; col += TG_SIZE) {
            float v = sf_load_scaled(in_row, col, temp, do_scale);
            out_row[col] = (!isnan(v) && v >= lo && v > -INFINITY) ? v : -INFINITY;
        }
        return;
    }

    bool use_chunk_tie_mask = false;

    if (!top_p_already_solved) {
        // Pass 3: fused Z + 256-bin uniform distance fixed-point mass histogram.
        // Bin 0 (d >= 15.9375) accumulates in registers to avoid atomic contention.
        for (uint b = tid; b < SF_HISTOGRAM_BINS; b += TG_SIZE) {
            atomic_store_explicit(&smem.hist[b], 0u, memory_order_relaxed);
            atomic_store_explicit(&smem.mass_lo[b], 0u, memory_order_relaxed);
            atomic_store_explicit(&smem.mass_hi[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_b0_cnt = 0u;
        float local_b0_mass = 0.0f;
        for (uint col = tid * 4u; col < vocab_size; col += TG_SIZE * 4u) {
            float4 v4 = sf_load4_padded(in_row, col, vocab_size, temp, do_scale);
            float vals[4] = {v4.x, v4.y, v4.z, v4.w};
            for (uint m = 0u; m < 4u; ++m) {
                float v = vals[m];
                if (!isnan(v) && v >= lo && v > -INFINITY) {
                    float d = row_max - v;
                    uint b = sf_d_bin(d, SF_LOGIT_BIN_SCALE);
                    if (b == 0u) {
                        local_b0_cnt += 1u;
                        local_b0_mass += exp(-d);
                    } else {
                        float w = exp(-d);
                        atomic_fetch_add_explicit(&smem.hist[b], 1u, memory_order_relaxed);
                        uint q_hi, q_lo;
                        sf_float_to_q32(w * mass_scale, q_hi, q_lo);
                        if ((q_hi | q_lo) != 0u) {
                            sf_atomic_add_u64(&smem.mass_lo[b], &smem.mass_hi[b], q_hi, q_lo);
                        }
                    }
                }
            }
        }
        uint sg_b0_c = simd_sum(local_b0_cnt);
        float sg_b0_m = simd_sum(local_b0_mass);
        if (lane_id == 0u) {
            if (sg_b0_c != 0u) {
                atomic_fetch_add_explicit(&smem.hist[0], sg_b0_c, memory_order_relaxed);
            }
            if (sg_b0_m > 0.0f) {
                uint m_hi, m_lo;
                sf_float_to_q32(sg_b0_m * mass_scale, m_hi, m_lo);
                if ((m_hi | m_lo) != 0u) {
                    sf_atomic_add_u64(&smem.mass_lo[0], &smem.mass_hi[0], m_hi, m_lo);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            // Sum histogram mass before applying the top-p budget.
            uint tot_hi = 0u;
            uint tot_lo = 0u;
            for (int b = int(SF_HISTOGRAM_BINS) - 1; b >= 0; --b) {
                uint b_hi = atomic_load_explicit(&smem.mass_hi[b], memory_order_relaxed);
                uint b_lo = atomic_load_explicit(&smem.mass_lo[b], memory_order_relaxed);
                sf_add_u64(tot_hi, tot_lo, b_hi, b_lo, tot_hi, tot_lo);
            }
            smem.mass_budget = sf_top_p_budget(
                (ulong(tot_hi) << 32u) | tot_lo, p_param
            );
            smem.mass_above_hi = 0u;
            smem.mass_above_lo = 0u;
            smem.chosen_bin = int(sf_select_mass_bin(smem));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint chosen_b = uint(smem.chosen_bin);
        const uint bcnt = smem.bucket_cnt;

        bool use_sram_sort = (bcnt <= SF_CAND_CAP);
        uint sram_n = bcnt;

        if (use_sram_sort) {
            // Gather the cutoff bin without recomputing the mass of earlier bins.
            sram_n = sf_gather_candidates<TG_SIZE>(
                in_row, vocab_size, temp, do_scale, lo,
                chosen_b, chosen_b, 0u, 0u, tid, smem
            );
        } else {
            // Exact 4-pass IEEE-754 256-bin radix refinement restricted to chosen_b.
            if (tid == 0u) smem.prefix = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint pref = smem.prefix;
                const uint shift = 24u - pass * 8u;
                const uint pref_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));

                for (uint b = tid; b < SF_HISTOGRAM_BINS; b += TG_SIZE) {
                    atomic_store_explicit(&smem.hist[b], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem.mass_lo[b], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem.mass_hi[b], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint col = tid; col < vocab_size; col += TG_SIZE) {
                    float v = sf_load_scaled(in_row, col, temp, do_scale);
                    if (!isnan(v) && v >= lo && v > -INFINITY) {
                        float d = row_max - v;
                        if (sf_d_bin(d, SF_LOGIT_BIN_SCALE) == chosen_b) {
                            uint o = sf_float_to_ordered(v);
                            if ((o & pref_mask) == pref) {
                                uint b = (o >> shift) & 0xFFu;
                                atomic_fetch_add_explicit(&smem.hist[b], 1u, memory_order_relaxed);
                                uint q_hi, q_lo;
                                sf_float_to_q32(exp(-d) * mass_scale, q_hi, q_lo);
                                if ((q_hi | q_lo) != 0u) {
                                    sf_atomic_add_u64(&smem.mass_lo[b], &smem.mass_hi[b], q_hi, q_lo);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    smem.prefix = pref | (sf_select_mass_bin(smem) << shift);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (smem.bucket_cnt <= SF_CAND_CAP && pass < 3u) {
                    const uint next_pref = smem.prefix;
                    const uint next_mask = ~0u << shift;
                    sram_n = sf_gather_candidates<TG_SIZE>(
                        in_row, vocab_size, temp, do_scale, lo,
                        chosen_b, chosen_b, next_pref, next_mask, tid, smem
                    );
                    use_sram_sort = true;
                    break;
                }
            }
        }

        const ulong mass_above = (ulong(smem.mass_above_hi) << 32u) | smem.mass_above_lo;
        const ulong remaining_mass = smem.mass_budget - mass_above;
        if (use_sram_sort) {
            sf_bitonic_sort_desc<TG_SIZE>(smem.cand_val, smem.cand_col, sram_n, tid);
            sf_select_sorted_top_p<TG_SIZE>(
                smem, sram_n, row_max, mass_scale, remaining_mass, tid, sg_id, lane_id
            );
        } else {
            // All 4 radix passes ran: >SF_CAND_CAP tokens share the exact boundary float.
            use_chunk_tie_mask = true;
            if (tid == 0u) {
                float cutoff = sf_ordered_to_float(smem.prefix);
                uint t_ties = smem.bucket_cnt;
                uint tie_hi, tie_lo;
                sf_float_to_q32(exp(cutoff - row_max) * mass_scale, tie_hi, tie_lo);
                ulong tie_mass = (ulong(tie_hi) << 32u) | tie_lo;
                uint k_ties = t_ties;
                if (tie_mass > 0u) {
                    ulong required = remaining_mass == 0u ? 0u : 1u + (remaining_mass - 1u) / tie_mass;
                    k_ties = uint(min(ulong(t_ties), required));
                }
                if (mass_above == 0u && k_ties == 0u) k_ties = 1u;
                smem.p_cutoff = cutoff;
                smem.cutoff_col = 0xFFFFFFFFu;
                smem.keep_ties = k_ties;
                smem.tie_count = t_ties;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float p_cutoff = smem.p_cutoff;
    const uint cutoff_col = smem.cutoff_col;
    const uint keep_ties = smem.keep_ties;
    const uint tie_count = smem.tie_count;

    // Pass 4: barrier-free 4-wide vectorized writeback for SRAM-solved rows (including
    // boundary ties via `col <= cutoff_col`), falling back to chunk prefix-sum only
    // when >SF_CAND_CAP tokens share the exact boundary float.
    if (!use_chunk_tie_mask || keep_ties >= tie_count) {
        for (uint col = tid * 4u; col < vec4_end; col += TG_SIZE * 4u) {
            float4 v4 = sf_load4_scaled(in_row, col, temp, do_scale);
            out_row[col]      = (!isnan(v4.x) && v4.x > -INFINITY && (v4.x > p_cutoff || (v4.x == p_cutoff && col <= cutoff_col))) ? v4.x : -INFINITY;
            out_row[col + 1u] = (!isnan(v4.y) && v4.y > -INFINITY && (v4.y > p_cutoff || (v4.y == p_cutoff && (col + 1u) <= cutoff_col))) ? v4.y : -INFINITY;
            out_row[col + 2u] = (!isnan(v4.z) && v4.z > -INFINITY && (v4.z > p_cutoff || (v4.z == p_cutoff && (col + 2u) <= cutoff_col))) ? v4.z : -INFINITY;
            out_row[col + 3u] = (!isnan(v4.w) && v4.w > -INFINITY && (v4.w > p_cutoff || (v4.w == p_cutoff && (col + 3u) <= cutoff_col))) ? v4.w : -INFINITY;
        }
        for (uint col = vec4_end + tid; col < vocab_size; col += TG_SIZE) {
            float v = sf_load_scaled(in_row, col, temp, do_scale);
            out_row[col] = (!isnan(v) && v > -INFINITY && (v > p_cutoff || (v == p_cutoff && col <= cutoff_col))) ? v : -INFINITY;
        }
    } else {
        uint ties_seen = 0u;
        for (uint base = 0u; base < vocab_size; base += TG_SIZE) {
            uint col = base + tid;
            float v = (col < vocab_size) ? sf_load_scaled(in_row, col, temp, do_scale) : -INFINITY;
            bool is_tie = (col < vocab_size) && !isnan(v) && (v == p_cutoff);
            uint lane_flag = is_tie ? 1u : 0u;
            uint lane_excl = simd_prefix_exclusive_sum(lane_flag);
            uint sg_tot = simd_sum(lane_flag);
            if (lane_id == 0u) smem.sg_u[sg_id] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_offset = 0u;
            uint chunk_tot = 0u;
            for (uint s = 0u; s < NUM_SG; ++s) {
                uint c = smem.sg_u[s];
                if (s < sg_id) sg_offset += c;
                chunk_tot += c;
            }
            uint my_rank = ties_seen + sg_offset + lane_excl;

            if (col < vocab_size) {
                bool keep = !isnan(v) && v > -INFINITY && (
                    (v > p_cutoff) || (is_tie && my_rank < keep_ties)
                );
                out_row[col] = keep ? v : -INFINITY;
            }
            ties_seen += chunk_tot;
            if (base + TG_SIZE < vocab_size) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
