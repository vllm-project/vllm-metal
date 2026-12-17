// SPDX-License-Identifier: Apache-2.0
// Standalone TurboQuant KV-cache compression kernels:
//   - tq_encode: fused K/V quantization + FWHT rotation + paged scatter
//   - turboquant_paged_attention: GQA-shared online-softmax producer over compressed KV
//   - turboquant_paged_attention_reduce: partition log-sum-exp merge + deferred inverse FWHT

#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

constant constexpr float kTurboQuantSoftmaxEpsilon = 1e-6f;

#define TQ_DIVIDE_ROUND_UP(a, b) (((a) + (b) - 1) / (b))

// ========================================== Type traits for quantized K/V

template <typename T> inline constexpr bool is_char() { return false; }
template <> inline constexpr bool is_char<char>() { return true; }

template <typename T> inline constexpr bool is_uchar() { return false; }
template <> inline constexpr bool is_uchar<uchar>() { return true; }

// ========================================== Sub-8-bit unpacking

// Generic sub-8-bit unpack from a packed byte stream.
// Layout: element i occupies bits [i*bits, i*bits + bits) in the packed
// byte stream (little-endian within each byte). A value spans at most
// two consecutive bytes for any bits <= 8.
inline uint unpack_bits(const device uchar* bytes, int elem_idx, int bits) {
    int bit_pos = elem_idx * bits;
    int byte_idx = bit_pos >> 3;
    int bit_offset = bit_pos & 7;
    uint raw = uint(bytes[byte_idx]);
    if (bit_offset + bits > 8) {
        raw |= uint(bytes[byte_idx + 1]) << 8;
    }
    return (raw >> bit_offset) & ((1u << bits) - 1u);
}

// ========================================== FWHT random sign tables
// Deterministic random signs — matches Python: key=mx.random.key(42)

constant float FWHT_SIGNS_64[64] = {
     1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,
     1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f
};

constant float FWHT_SIGNS_128[128] = {
    -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,
    -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,
     1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,
     1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,
    -1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,
    -1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f
};

constant float FWHT_SIGNS_256[256] = {
    1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,
    1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,
    -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
    -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
    -1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,
    -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
     1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,
    -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f,
    -1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f,
    -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,
    -1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f,
     1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,
    -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f
};

constant float FWHT_SIGNS_512[512] = {
    -1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,
    -1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f,
    -1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,
    -1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,
    -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,
    -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,
     1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,
    -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
    -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f,
     1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,
     1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,
     1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,
     1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,
     1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
     1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,
    -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,
     1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,
    -1.f, -1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,
    -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,
     1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,
     1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f, -1.f,
     1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,
    -1.f, -1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f, -1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,
    -1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,
    -1.f, -1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f
};

// ========================================== K dequantization

inline float tq_dequant_k(uchar index, float scale, float zero_point) {
    return (float(index) + zero_point) * scale;
}

inline float tq_dequant_k(char index, float scale, float zero_point) {
    return (float(index) + zero_point) * scale;
}

inline float tq_dequant_k_raw(uint index, float scale, float zero_point) {
    return (float(index) + zero_point) * scale;
}

// ========================================== FWHT sign lookup

template<int HEAD_SIZE> inline float get_fwht_sign(uint) { return 1.f; }
template<> inline float get_fwht_sign<64>(uint idx)  { return FWHT_SIGNS_64[idx]; }
template<> inline float get_fwht_sign<128>(uint idx) { return FWHT_SIGNS_128[idx]; }
template<> inline float get_fwht_sign<256>(uint idx) { return FWHT_SIGNS_256[idx]; }
template<> inline float get_fwht_sign<512>(uint idx) { return FWHT_SIGNS_512[idx]; }

template<int HEAD_SIZE> inline constexpr int fwht_num_stages() { return 0; }
template<> inline constexpr int fwht_num_stages<64>() { return 6; }
template<> inline constexpr int fwht_num_stages<128>() { return 7; }
template<> inline constexpr int fwht_num_stages<256>() { return 8; }
template<> inline constexpr int fwht_num_stages<512>() { return 9; }

template<int HEAD_SIZE> inline constexpr float fwht_inv_sqrt_n() { return 1.f; }
template<> inline constexpr float fwht_inv_sqrt_n<64>() { return 0.125f; }
template<> inline constexpr float fwht_inv_sqrt_n<128>() { return 0.08838834764831843f; }
template<> inline constexpr float fwht_inv_sqrt_n<256>() { return 0.0625f; }
template<> inline constexpr float fwht_inv_sqrt_n<512>() { return 0.04419417382415922f; }

// ========================================== Inverse & Forward FWHT

template<int HEAD_SIZE, int ELEMS_PER_LANE>
inline void inverse_fwht_in_place(thread float* vals, uint lane) {
    static_assert(ELEMS_PER_LANE == HEAD_SIZE / 32,
        "inverse_fwht_in_place: ELEMS_PER_LANE must equal HEAD_SIZE/32");
    constexpr int NUM_STAGES = fwht_num_stages<HEAD_SIZE>();

    #pragma unroll
    for (int stage = 0; stage < 5; stage++) {
        const uint mask = 1u << stage;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            const float partner = simd_shuffle_xor(vals[e], mask);
            const uint  idx     = lane + uint(e) * 32u;
            vals[e] = (idx & mask) ? (partner - vals[e]) : (vals[e] + partner);
        }
    }
    #pragma unroll
    for (int stage = 5; stage < NUM_STAGES; stage++) {
        const uint mask = 1u << stage;
        float results[ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            const uint idx         = lane + uint(e) * 32u;
            const uint partner_idx = idx ^ mask;
            const int  partner_e   = int((partner_idx - lane) / 32u);
            const float partner_val = vals[partner_e];
            results[e] = (idx & mask) ? (partner_val - vals[e]) : (vals[e] + partner_val);
        }
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            vals[e] = results[e];
        }
    }

    constexpr float INV_SQRT_N = fwht_inv_sqrt_n<HEAD_SIZE>();
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) {
        const uint idx = lane + uint(e) * 32u;
        vals[e] *= INV_SQRT_N * get_fwht_sign<HEAD_SIZE>(idx);
    }
}

template<int HEAD_SIZE, int SLICE>
inline void inverse_fwht_contiguous(thread float* vals, uint lane) {
    static_assert(SLICE == HEAD_SIZE / 32,
        "inverse_fwht_contiguous: SLICE must equal HEAD_SIZE/32");
    for (int mask = 1; mask < SLICE; mask <<= 1) {
        float results[SLICE];
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            const float partner = vals[i ^ mask];
            results[i] = (i & mask) ? (partner - vals[i]) : (vals[i] + partner);
        }
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            vals[i] = results[i];
        }
    }
    #pragma unroll
    for (int stage = 0; stage < 5; stage++) {
        const uint lane_mask = 1u << stage;
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            const float partner = simd_shuffle_xor(vals[i], lane_mask);
            vals[i] = (lane & lane_mask) ? (partner - vals[i]) : (vals[i] + partner);
        }
    }
    constexpr float INV_SQRT_N = fwht_inv_sqrt_n<HEAD_SIZE>();
    const uint d0 = lane * uint(SLICE);
    #pragma unroll
    for (int i = 0; i < SLICE; i++) {
        vals[i] *= INV_SQRT_N * get_fwht_sign<HEAD_SIZE>(d0 + uint(i));
    }
}

template <int HEAD_SIZE>
inline float tg_forward_fwht_scalar(float x, threadgroup float* buf, uint t) {
    constexpr int   NUM_STAGES = fwht_num_stages<HEAD_SIZE>();
    constexpr float INV_SQRT_N = fwht_inv_sqrt_n<HEAD_SIZE>();

    x *= get_fwht_sign<HEAD_SIZE>(t);

    #pragma unroll
    for (int stage = 0; stage < 5; stage++) {
        const uint  mask    = 1u << stage;
        const float partner = simd_shuffle_xor(x, mask);
        x = (t & mask) ? (partner - x) : (x + partner);
    }

    if (NUM_STAGES > 5) {
        buf[t] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int stage = 5; stage < NUM_STAGES; stage++) {
            const uint  mask    = 1u << stage;
            const float me      = buf[t];
            const float partner = buf[t ^ mask];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[t] = (t & mask) ? (partner - me) : (me + partner);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        x = buf[t];
    }

    return x * INV_SQRT_N;
}

// ===========================================================================
// Function constants
// ===========================================================================

constant bool tq_use_partitioning_fc [[function_constant(10)]];
constant bool tq_use_partitioning =
    is_function_constant_defined(tq_use_partitioning_fc)
        ? tq_use_partitioning_fc : true;
constant int  tq_k_bits   [[function_constant(60)]];
constant int  tq_v_bits   [[function_constant(70)]];
constant int  tq_enc_k_bits   [[function_constant(80)]];
constant bool tq_enc_k_signed [[function_constant(81)]];
constant int  tq_enc_v_bits   [[function_constant(90)]];
constant bool tq_use_compact_scratch [[function_constant(130)]];
constant bool tq_use_visible_window_fc [[function_constant(150)]];
constant bool tq_use_visible_window =
    is_function_constant_defined(tq_use_visible_window_fc)
        ? tq_use_visible_window_fc : false;
constant bool tq_use_softcap_fc [[function_constant(160)]];
constant bool tq_use_softcap =
    is_function_constant_defined(tq_use_softcap_fc) ? tq_use_softcap_fc : false;

// ===========================================================================
// Fused encode-and-cache kernel
// ===========================================================================

constant float TQ_MIN_SCALE = 0x1.0p-14f;

inline uint tq_pack_byte(threadgroup const uchar* idx_buf,
                         int bit_start, int bits) {
    const int first_e = bit_start / bits;
    const int last_e  = (bit_start + 7) / bits;
    const uint mask   = (1u << bits) - 1u;
    uint byte = 0;
    for (int e = first_e; e <= last_e; e++) {
        const int  e_bit  = e * bits;
        const int  shift  = e_bit - bit_start;
        const uint idx_v  = uint(idx_buf[e]) & mask;
        if (shift >= 0) {
            byte |= idx_v << shift;
        } else {
            byte |= idx_v >> (-shift);
        }
    }
    return byte & 0xFFu;
}

template <typename T, int HEAD_SIZE>
[[kernel]] void tq_encode(
    const device T*       __restrict__ key                [[buffer(0)]],
    const device T*       __restrict__ value              [[buffer(1)]],
    device uchar*         __restrict__ key_cache          [[buffer(2)]],
    device uchar*         __restrict__ value_cache        [[buffer(3)]],
    device half*          __restrict__ key_scale_cache    [[buffer(4)]],
    device half*          __restrict__ value_scale_cache  [[buffer(5)]],
    device half*          __restrict__ key_zero_cache     [[buffer(6)]],
    const device int64_t* __restrict__ slot_mapping       [[buffer(7)]],
    const device float*   __restrict__ v_centroids        [[buffer(8)]],
    const constant int&   num_kv_heads                    [[buffer(9)]],
    const constant int&   block_size                      [[buffer(10)]],
    // per-cache strides: [block, head, token] for K, V, then the same
    // triple for key_scale, value_scale and key_zero
    const device int64_t* cache_strides [[buffer(11)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint  sid   [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    constexpr int SG_SIZE = 32;

    const uint t     = tid3.x;
    const int  token = int(tgid.x);
    const int  kvh   = int(tgid.y);

    const int64_t slot = slot_mapping[token];
    if (slot < 0) {
        return;
    }
    const int block_idx = int(slot / block_size);
    const int block_off = int(slot % block_size);

    constexpr int head_dim = HEAD_SIZE;
    const int     k_packed = (head_dim * tq_enc_k_bits + 7) / 8;
    const int     v_packed = (head_dim * tq_enc_v_bits + 7) / 8;

    const int64_t src_base =
        (int64_t(token) * num_kv_heads + kvh) * head_dim;
    const float k_val = float(key[src_base + t]);
    const float v_val = float(value[src_base + t]);

    threadgroup float fwht_buf[HEAD_SIZE];
    threadgroup uchar k_idx_buf[HEAD_SIZE];
    threadgroup uchar v_idx_buf[HEAD_SIZE];
    threadgroup float v_boundaries[255];

    const int num_centroids = 1 << tq_enc_v_bits;
    #pragma unroll 1
    for (int i = int(t); i < num_centroids - 1; i += HEAD_SIZE) {
        v_boundaries[i] = 0.5f * (v_centroids[i] + v_centroids[i + 1]);
    }

    const int64_t kc_base    = int64_t(block_idx) * cache_strides[0] +
        int64_t(block_off) * cache_strides[2] + int64_t(kvh) * cache_strides[1];
    const int64_t vc_base    = int64_t(block_idx) * cache_strides[3] +
        int64_t(block_off) * cache_strides[5] + int64_t(kvh) * cache_strides[4];
    const int64_t ks_base    = int64_t(block_idx) * cache_strides[6] +
        int64_t(block_off) * cache_strides[8] + int64_t(kvh) * cache_strides[7];
    const int64_t vs_base    = int64_t(block_idx) * cache_strides[9] +
        int64_t(block_off) * cache_strides[11] + int64_t(kvh) * cache_strides[10];
    const int64_t kz_base    = int64_t(block_idx) * cache_strides[12] +
        int64_t(block_off) * cache_strides[14] + int64_t(kvh) * cache_strides[13];

    const float k_min_f = simd_min(k_val);
    const float k_max_f = simd_max(k_val);

    half  k_scale_h;
    float k_zp_f;
    int   k_idx_i;

    const half k_abs_max_h = half(max(fabs(k_min_f), fabs(k_max_f)));
    if (tq_enc_k_signed) {
        const int max_val = (1 << (tq_enc_k_bits - 1)) - 1;
        k_scale_h = half(half(k_max_f - k_min_f) / half(2.0f * float(max_val)));
        if (k_scale_h < half(TQ_MIN_SCALE)) {
            k_scale_h = max(half(k_abs_max_h / half(2.0f * float(max_val))), half(TQ_MIN_SCALE));
        }
        const half k_sum_h = half(k_max_f + k_min_f);
        k_zp_f    = rint(float(k_sum_h / (half(2.0f) * k_scale_h)));
        k_idx_i   = int(rint(float(half(k_val) / k_scale_h) - k_zp_f));
        k_idx_i   = clamp(k_idx_i, -max_val, max_val);
    } else {
        const int max_val = (1 << tq_enc_k_bits) - 1;
        k_scale_h = half(half(k_max_f - k_min_f) / half(float(max_val)));
        if (k_scale_h < half(TQ_MIN_SCALE)) {
            k_scale_h = max(half(k_abs_max_h / half(float(max_val))), half(TQ_MIN_SCALE));
        }
        k_zp_f    = rint(float(half(k_min_f) / k_scale_h));
        k_idx_i   = int(rint(float(half(k_val) / k_scale_h) - k_zp_f));
        k_idx_i   = clamp(k_idx_i, 0, max_val);
    }

    if (lane == 0) {
        key_scale_cache[ks_base + int(sid)] = k_scale_h;
        key_zero_cache [kz_base + int(sid)] = half(k_zp_f);
    }

    if (tq_enc_k_bits == 8) {
        key_cache[kc_base + t] = uchar(uint(k_idx_i) & 0xFFu);
    } else {
        k_idx_buf[t] = uchar(uint(k_idx_i) & ((1u << tq_enc_k_bits) - 1u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) < k_packed) {
            const uint byte = tq_pack_byte(k_idx_buf, int(t) * 8, tq_enc_k_bits);
            key_cache[kc_base + t] = uchar(byte);
        }
    }

    const float v_rot_f   = tg_forward_fwht_scalar<HEAD_SIZE>(v_val, fwht_buf, t);
    const half  v_rot_h   = half(v_rot_f);
    const float v_sqsum   = simd_sum(float(v_rot_h) * float(v_rot_h));
    const half  v_scale_h = half(sqrt(v_sqsum * (1.0f / float(SG_SIZE))));
    const float v_norm    = float(v_rot_h / v_scale_h);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    int v_idx = 0;
    for (int i = 0; i < num_centroids - 1; i++) {
        if (v_norm > v_boundaries[i]) v_idx++;
    }
    v_idx_buf[t] = uchar(v_idx & ((1 << tq_enc_v_bits) - 1));

    if (lane == 0) {
        value_scale_cache[vs_base + int(sid)] = v_scale_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(t) < v_packed) {
        const uint byte = tq_pack_byte(v_idx_buf, int(t) * 8, tq_enc_v_bits);
        value_cache[vc_base + t] = uchar(byte);
    }
}

#define instantiate_tq_encode(T, HS)                                           \
  template [[host_name("tq_encode_" #T "_hs" #HS)]] [[kernel]] void            \
  tq_encode<T, HS>(                                                            \
      const device T*       __restrict__ key                [[buffer(0)]],     \
      const device T*       __restrict__ value              [[buffer(1)]],     \
      device uchar*         __restrict__ key_cache          [[buffer(2)]],     \
      device uchar*         __restrict__ value_cache        [[buffer(3)]],     \
      device half*          __restrict__ key_scale_cache    [[buffer(4)]],     \
      device half*          __restrict__ value_scale_cache  [[buffer(5)]],     \
      device half*          __restrict__ key_zero_cache     [[buffer(6)]],     \
      const device int64_t* __restrict__ slot_mapping       [[buffer(7)]],     \
      const device float*   __restrict__ v_centroids        [[buffer(8)]],     \
      const constant int&   num_kv_heads                    [[buffer(9)]],     \
      const constant int&   block_size                      [[buffer(10)]],    \
      const device int64_t* cache_strides [[buffer(11)]],                      \
      uint3 tgid  [[threadgroup_position_in_grid]],                            \
      uint3 tid3  [[thread_position_in_threadgroup]],                          \
      uint  sid   [[simdgroup_index_in_threadgroup]],                          \
      uint  lane  [[thread_index_in_simdgroup]]);

instantiate_tq_encode(half, 64)
instantiate_tq_encode(half, 128)
instantiate_tq_encode(half, 256)
instantiate_tq_encode(half, 512)
instantiate_tq_encode(bfloat16_t, 64)
instantiate_tq_encode(bfloat16_t, 128)
instantiate_tq_encode(bfloat16_t, 256)
instantiate_tq_encode(bfloat16_t, 512)
instantiate_tq_encode(float, 64)
instantiate_tq_encode(float, 128)
instantiate_tq_encode(float, 256)
instantiate_tq_encode(float, 512)

// ===========================================================================
// Standalone GQA-shared TurboQuant paged attention & FWHT reducer
// ===========================================================================

inline int64_t tq_compact_offset(
    int sequence, int head, int num_heads,
    const device int64_t *partition_offsets) {
    const int64_t start = partition_offsets[sequence];
    const int64_t count = partition_offsets[sequence + 1] - start;
    return start * num_heads + head * count;
}

inline uint32_t tq_broadcast_page_id(device const uint32_t *bt, int page,
                                     uint lane) {
    uint32_t page_id = 0;
    if (lane == 0) {
        page_id = bt[page];
    }
    return simd_shuffle(page_id, 0);
}

template <int SLICE>
inline void gqa_tq_unpack(thread uint *idx, const device uchar *row, int d0,
                          int bits) {
    const uint mask = (1u << bits) - 1u;
    if (SLICE * bits + 7 <= 32) {
        const int bit0 = d0 * bits;
        const int shift = bit0 & 7;
        const device uchar *p = row + (bit0 >> 3);
        const int bytes = (shift + SLICE * bits + 7) >> 3;
        uint window = 0;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            if (b < bytes) window |= uint(p[b]) << (8 * b);
        }
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            idx[i] = (window >> (shift + i * bits)) & mask;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            idx[i] = unpack_bits(row, d0 + i, bits);
        }
    }
}

template <typename T, typename K_CACHE_T, int SLICE>
inline void gqa_tq_load_k(thread float *k, const device K_CACHE_T *k_row,
                          int d0, float s, float z) {
    static_assert(SLICE == 2 || SLICE == 4 || SLICE == 8 || SLICE == 16,
                  "TurboQuant FWHT head sizes 64, 128, 256, and 512");
    if (is_char<K_CACHE_T>() || tq_k_bits >= 8) {
        if constexpr (SLICE <= 8) {
            using Bytes = typename Vec<K_CACHE_T, SLICE>::Type;
            const Bytes raw = *reinterpret_cast<const device Bytes *>(k_row + d0);
            const thread K_CACHE_T *values =
                reinterpret_cast<const thread K_CACHE_T *>(&raw);
            #pragma unroll
            for (int i = 0; i < SLICE; i++) {
                k[i] = float(T(tq_dequant_k(values[i], s, z)));
            }
        } else {
            using HalfBytes = typename Vec<K_CACHE_T, 8>::Type;
            const HalfBytes raw0 =
                *reinterpret_cast<const device HalfBytes *>(k_row + d0);
            const HalfBytes raw1 =
                *reinterpret_cast<const device HalfBytes *>(k_row + d0 + 8);
            const thread K_CACHE_T *v0 =
                reinterpret_cast<const thread K_CACHE_T *>(&raw0);
            const thread K_CACHE_T *v1 =
                reinterpret_cast<const thread K_CACHE_T *>(&raw1);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                k[i] = float(T(tq_dequant_k(v0[i], s, z)));
                k[i + 8] = float(T(tq_dequant_k(v1[i], s, z)));
            }
        }
    } else {
        uint idx[SLICE];
        gqa_tq_unpack<SLICE>(
            idx, reinterpret_cast<const device uchar *>(k_row), d0, tq_k_bits);
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            k[i] = float(T(tq_dequant_k_raw(idx[i], s, z)));
        }
    }
}

template <int SLICE>
inline void gqa_tq_load_v(thread float *v, const device uchar *v_row, int d0,
                          float vs, const device float *centroids) {
    uint idx[SLICE];
    gqa_tq_unpack<SLICE>(idx, v_row, d0, tq_v_bits);
    #pragma unroll
    for (int i = 0; i < SLICE; i++) {
        v[i] = centroids[idx[i]] * vs;
    }
}

inline float tq_finalize_score(float raw_dot, float scale, float log2e_scale,
                               float softcap) {
    if (tq_use_softcap) {
        const float scaled = raw_dot * scale;
        return softcap * precise::tanh(scaled / softcap) * M_LOG2E_F;
    }
    return raw_dot * log2e_scale;
}

#ifndef VLLM_METAL_GQA_MAX_SIMDGROUPS
#define VLLM_METAL_GQA_MAX_SIMDGROUPS 8
#endif

template <typename T, typename K_CACHE_T, int HEAD_SIZE, int BLOCK_SIZE>
[[kernel, max_total_threads_per_threadgroup(32 * VLLM_METAL_GQA_MAX_SIMDGROUPS)]]
void turboquant_paged_attention(
    device float *exp_sums [[buffer(0), function_constant(tq_use_partitioning)]],
    device float *max_logits [[buffer(1), function_constant(tq_use_partitioning)]],
    device T *tmp_out [[buffer(2)]],
    device const T *q [[buffer(3)]],
    device const K_CACHE_T *k_cache [[buffer(4)]],
    device const uchar *v_cache [[buffer(5)]],
    const constant int &num_heads [[buffer(6)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcap [[buffer(10)]],
    device const uint32_t *block_tables [[buffer(11)]],
    device const uint32_t *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const device int64_t *partition_offsets
    [[buffer(18), function_constant(tq_use_compact_scratch)]],
    device const int32_t *cu_seqlens_q [[buffer(19)]],
    const constant int &num_seqs [[buffer(20)]],
    const constant int &sliding_window [[buffer(21)]],
    const device half *key_scale_cache [[buffer(22)]],
    const device half *value_scale_cache [[buffer(23)]],
    const device half *key_zero_cache [[buffer(26)]],
    const device float *v_centroids [[buffer(27)]],
    // 0..30 are all bound, so the block/head strides and the five per-cache
    // token strides travel in one device array instead of new buffer slots.
    const device int64_t *cache_strides [[buffer(24)]],
    const constant int &partition_size
    [[buffer(30), function_constant(tq_use_partitioning)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    static_assert(HEAD_SIZE % 32 == 0, "one lane-strided slice per lane");
    constexpr int SLICE = HEAD_SIZE / 32;
    constexpr int SCALE_GROUP_SIZE = 32;
    static_assert(SCALE_GROUP_SIZE % SLICE == 0,
                  "a lane's slice stays inside one scale group");

    const int partition_idx = static_cast<int>(tg_pos.x);
    const int q_token_idx = static_cast<int>(tg_pos.z);
    const int full_group = num_heads / num_kv_heads;
    const int sub_group = static_cast<int>(tptg.x) / 32;
    const int chunks_per_kv = (full_group + sub_group - 1) / sub_group;
    const int kv_head_idx = static_cast<int>(tg_pos.y) / chunks_per_kv;
    const int head_in_group =
        (static_cast<int>(tg_pos.y) % chunks_per_kv) * sub_group +
        static_cast<int>(sg);
    if (head_in_group >= full_group) {
        return;
    }
    const int head_idx = kv_head_idx * full_group + head_in_group;
    const int max_num_partitions = static_cast<int>(tg_per_grid.x);

    const int seq_idx = (static_cast<int>(tg_per_grid.z) == num_seqs)
        ? q_token_idx
        : find_seq_idx(cu_seqlens_q, q_token_idx, num_seqs);
    const int q_seq_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
    const int q_pos_in_seq = q_token_idx - q_seq_start;
    const int context_len =
        static_cast<int>(context_lens[seq_idx]) - q_len + q_pos_in_seq + 1;
    const int window_start =
        sliding_window >= 0 ? max(context_len - sliding_window, 0) : 0;
    const int t0 = tq_use_partitioning
        ? window_start + partition_idx * partition_size
        : window_start;
    if (t0 >= context_len) {
        if (!tq_use_partitioning) {
            device T *out_ptr =
                tmp_out +
                (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                    HEAD_SIZE +
                static_cast<int>(lane) * SLICE;
            #pragma unroll
            for (int i = 0; i < SLICE; i++) {
                out_ptr[i] = T(0.f);
            }
        }
        return;
    }
    const int t_end =
        tq_use_partitioning ? min(t0 + partition_size, context_len) : context_len;

    // cache_strides layout: per-cache [block, head] pairs for K, V and the
    // scale cache group, then the per-cache token strides
    // [key, value, key_scale, value_scale, key_zero].
    const int64_t kv_block_stride_l = cache_strides[0];
    const int64_t kv_head_stride_l = cache_strides[1];
    const int64_t v_block_stride_l = cache_strides[2];
    const int64_t v_head_stride_l = cache_strides[3];
    const int64_t ks_block_stride = cache_strides[4];
    const int64_t ks_head_stride = cache_strides[5];
    const int64_t vs_block_stride = cache_strides[6];
    const int64_t vs_head_stride = cache_strides[7];
    const int64_t kz_block_stride = cache_strides[8];
    const int64_t kz_head_stride = cache_strides[9];
    const int64_t k_token_stride = cache_strides[10];
    const int64_t v_token_stride = cache_strides[11];
    const int64_t ks_token_stride = cache_strides[12];
    const int64_t vs_token_stride = cache_strides[13];
    const int64_t kz_token_stride = cache_strides[14];
    const int d0 = static_cast<int>(lane) * SLICE;
    const int scale_group = d0 / SCALE_GROUP_SIZE;

    device const T *q_ptr =
        q + static_cast<int64_t>(q_token_idx) * q_stride +
        head_idx * HEAD_SIZE + d0;
    float qv[SLICE];
    #pragma unroll
    for (int i = 0; i < SLICE; i++) {
        qv[i] = float(q_ptr[i]);
    }

    device const uint32_t *bt =
        block_tables + static_cast<int64_t>(seq_idx) * max_num_blocks_per_seq;

    float m = -FLT_MAX;
    float l = 0.f;
    float acc[SLICE] = {0.f};
    const float log2e_scale = scale * M_LOG2E_F;
    const int page0 = t0 / BLOCK_SIZE;
    const int page_end = (t_end + BLOCK_SIZE - 1) / BLOCK_SIZE;
    uint32_t page_id = tq_broadcast_page_id(bt, page0, lane);
    uint32_t next_page_id = page_id;
    if (page0 + 1 < page_end) {
        next_page_id = tq_broadcast_page_id(bt, page0 + 1, lane);
    }
    for (int page = page0; page < page_end; page++) {
        const int64_t cur_page = page_id;
        page_id = next_page_id;
        if (page + 2 < page_end) {
            next_page_id = tq_broadcast_page_id(bt, page + 2, lane);
        }
        const int tok0 = page * BLOCK_SIZE;
        const int tok1 = min(tok0 + BLOCK_SIZE, t_end);
        device const K_CACHE_T *k_page = k_cache +
            cur_page * kv_block_stride_l + kv_head_idx * kv_head_stride_l;
        device const uchar *v_page = v_cache +
            cur_page * v_block_stride_l + kv_head_idx * v_head_stride_l;
        const int64_t ks_page_base =
            cur_page * ks_block_stride + kv_head_idx * ks_head_stride +
            scale_group;
        const int64_t vs_page_base =
            cur_page * vs_block_stride + kv_head_idx * vs_head_stride +
            scale_group;
        const int64_t kz_page_base =
            cur_page * kz_block_stride + kv_head_idx * kz_head_stride +
            scale_group;
        int t = max(tok0, t0);
        for (; t + 4 <= tok1; t += 4) {
            float sc[4];
            float vv[4][SLICE];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int off = t + j - tok0;
                float kv[SLICE];
                gqa_tq_load_k<T, K_CACHE_T, SLICE>(
                    kv, k_page + off * k_token_stride, d0,
                    key_scale_cache[ks_page_base + off * ks_token_stride],
                    key_zero_cache[kz_page_base + off * kz_token_stride]);
                float dot = 0.f;
                #pragma unroll
                for (int i = 0; i < SLICE; i++) {
                    dot += qv[i] * kv[i];
                }
                sc[j] = dot;
                gqa_tq_load_v<SLICE>(
                    vv[j], v_page + off * v_token_stride, d0,
                    value_scale_cache[vs_page_base + off * vs_token_stride],
                    v_centroids);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                sc[j] = tq_finalize_score(
                    simd_sum(sc[j]), scale, log2e_scale, softcap);
            }
            const float m_new =
                max(m, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            const float alpha = exp2(m - m_new);
            float p[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                p[j] = exp2(sc[j] - m_new);
            }
            l = l * alpha + p[0] + p[1] + p[2] + p[3];
            #pragma unroll
            for (int i = 0; i < SLICE; i++) {
                acc[i] = acc[i] * alpha + p[0] * vv[0][i] + p[1] * vv[1][i] +
                         p[2] * vv[2][i] + p[3] * vv[3][i];
            }
            m = m_new;
        }
        for (; t < tok1; t++) {
            const int off = t - tok0;
            float kv[SLICE];
            gqa_tq_load_k<T, K_CACHE_T, SLICE>(
                kv, k_page + off * k_token_stride, d0,
                key_scale_cache[ks_page_base + off * ks_token_stride],
                key_zero_cache[kz_page_base + off * kz_token_stride]);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < SLICE; i++) {
                dot += qv[i] * kv[i];
            }
            const float s =
                tq_finalize_score(simd_sum(dot), scale, log2e_scale, softcap);
            const float m_new = max(m, s);
            const float alpha = exp2(m - m_new);
            const float p = exp2(s - m_new);
            l = l * alpha + p;
            float vv[SLICE];
            gqa_tq_load_v<SLICE>(
                vv, v_page + off * v_token_stride, d0,
                value_scale_cache[vs_page_base + off * vs_token_stride],
                v_centroids);
            #pragma unroll
            for (int i = 0; i < SLICE; i++) {
                acc[i] = acc[i] * alpha + p * vv[i];
            }
            m = m_new;
        }
    }

    const float inv_l = 1.f / (l + kTurboQuantSoftmaxEpsilon);
    if (!tq_use_partitioning) {
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            acc[i] *= inv_l;
        }
        inverse_fwht_contiguous<HEAD_SIZE, SLICE>(acc, lane);
        device T *out_ptr =
            tmp_out +
            (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                HEAD_SIZE +
            d0;
        #pragma unroll
        for (int i = 0; i < SLICE; i++) {
            out_ptr[i] = T(acc[i]);
        }
        return;
    }

    const int64_t pidx =
        (tq_use_compact_scratch
             ? tq_compact_offset(q_token_idx, head_idx, num_heads, partition_offsets)
             : (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
                   max_num_partitions) +
        partition_idx;
    if (lane == 0) {
        max_logits[pidx] = m;
        exp_sums[pidx] = l;
    }
    device T *out_ptr = tmp_out + pidx * HEAD_SIZE + d0;
    #pragma unroll
    for (int i = 0; i < SLICE; i++) {
        out_ptr[i] = T(acc[i] * inv_l);
    }
}

template <int NUM_WARPS, int NUM_SIMD_LANES>
inline float tq_block_sum(threadgroup float *red_smem, float sum,
                          uint simd_tid, uint simd_lid) {
    #pragma unroll
    for (int mask = NUM_SIMD_LANES / 2; mask >= 1; mask /= 2) {
        sum += simd_shuffle_xor(sum, mask);
    }
    if (simd_lid == 0) {
        red_smem[simd_tid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lid < NUM_WARPS) {
        sum = red_smem[simd_lid];
    }
    #pragma unroll
    for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
        sum += simd_shuffle_xor(sum, mask);
    }
    return simd_shuffle(sum, 0);
}

template <typename T, int HEAD_SIZE>
[[kernel]] void turboquant_paged_attention_reduce(
    device T *out [[buffer(0)]],
    const device float *exp_sums [[buffer(1)]],
    const device float *max_logits [[buffer(2)]],
    const device T *tmp_out [[buffer(3)]],
    device const uint32_t *context_lens [[buffer(4)]],
    const constant int &max_num_partitions [[buffer(5)]],
    device const int32_t *cu_seqlens_q [[buffer(7)]],
    const constant int &num_seqs [[buffer(8)]],
    const device int64_t *partition_offsets
    [[buffer(9), function_constant(tq_use_compact_scratch)]],
    const constant int &visible_window
    [[buffer(10), function_constant(tq_use_visible_window)]],
    const constant int &partition_size [[buffer(11)]],
    threadgroup char *shared_mem [[threadgroup(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_tid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    constexpr int NUM_THREADS = 256;
    constexpr int NUM_SIMD_LANES = 32;
    constexpr int NUM_WARPS = NUM_THREADS / NUM_SIMD_LANES;
    constexpr int ELEMS_PER_LANE = HEAD_SIZE / 32;

    const int num_heads = static_cast<int>(tg_per_grid.x);
    const int head_idx = static_cast<int>(tg_pos.x);
    const int q_token_idx = static_cast<int>(tg_pos.y);
    const int seq_idx = (static_cast<int>(tg_per_grid.y) == num_seqs)
        ? q_token_idx
        : find_seq_idx(cu_seqlens_q, q_token_idx, num_seqs);
    const int q_seq_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
    const int q_pos_in_seq = q_token_idx - q_seq_start;
    const int effective_context_len =
        static_cast<int>(context_lens[seq_idx]) - q_len + q_pos_in_seq + 1;
    const int partitioned_len = tq_use_visible_window
        ? min(effective_context_len, visible_window)
        : effective_context_len;
    const int num_partitions =
        partitioned_len > 0 ? TQ_DIVIDE_ROUND_UP(partitioned_len, partition_size) : 0;

    const int64_t out_offset =
        (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) * HEAD_SIZE;
    device T *out_ptr = out + out_offset;
    if (num_partitions <= 0) {
        for (int i = static_cast<int>(tid.x); i < HEAD_SIZE; i += NUM_THREADS) {
            out_ptr[i] = T(0.f);
        }
        return;
    }

    const int64_t stats_offset = tq_use_compact_scratch
        ? tq_compact_offset(q_token_idx, head_idx, num_heads, partition_offsets)
        : (static_cast<int64_t>(q_token_idx) * num_heads + head_idx) *
              max_num_partitions;
    const device T *tmp_out_ptr = tmp_out + stats_offset * HEAD_SIZE;

    threadgroup float red_smem[2 * NUM_WARPS];
    threadgroup float combined[HEAD_SIZE];

    const int warp_idx = static_cast<int>(simd_tid);
    const int lane = static_cast<int>(simd_lid);

    if (num_partitions == 1) {
        if (warp_idx == 0) {
            float v_accs[ELEMS_PER_LANE];
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; e++) {
                const int d = lane + e * 32;
                v_accs[e] = float(tmp_out_ptr[d]);
            }
            inverse_fwht_in_place<HEAD_SIZE, ELEMS_PER_LANE>(v_accs, lane);
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; e++) {
                out_ptr[lane + e * 32] = T(v_accs[e]);
            }
        }
        return;
    }

    threadgroup float *shared_max_logits =
        reinterpret_cast<threadgroup float *>(shared_mem);
    const device float *max_logits_ptr = max_logits + stats_offset;
    float max_logit = -FLT_MAX;
    for (int i = static_cast<int>(tid.x); i < num_partitions; i += NUM_THREADS) {
        const float l = max_logits_ptr[i];
        shared_max_logits[i] = l;
        max_logit = max(max_logit, l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int mask = NUM_SIMD_LANES / 2; mask >= 1; mask /= 2) {
        max_logit = max(max_logit, simd_shuffle_xor(max_logit, mask));
    }
    if (lane == 0) {
        red_smem[warp_idx] = max_logit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_logit = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
    #pragma unroll
    for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
        max_logit = max(max_logit, simd_shuffle_xor(max_logit, mask));
    }
    max_logit = simd_shuffle(max_logit, 0);

    threadgroup float *shared_exp_sums = reinterpret_cast<threadgroup float *>(
        shared_mem + sizeof(float) * num_partitions);
    const device float *exp_sums_ptr = exp_sums + stats_offset;
    float global_exp_sum = 0.0f;
    for (int i = static_cast<int>(tid.x); i < num_partitions; i += NUM_THREADS) {
        const float l = shared_max_logits[i];
        const float rescaled_exp_sum = exp_sums_ptr[i] * exp2(l - max_logit);
        global_exp_sum += rescaled_exp_sum;
        shared_exp_sums[i] = rescaled_exp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    global_exp_sum = tq_block_sum<NUM_WARPS, NUM_SIMD_LANES>(
        &red_smem[NUM_WARPS], global_exp_sum, simd_tid, simd_lid);

    const float inv_global_exp_sum =
        1.0f / (global_exp_sum + kTurboQuantSoftmaxEpsilon);

    for (int i = static_cast<int>(tid.x); i < HEAD_SIZE; i += NUM_THREADS) {
        float acc = 0.0f;
        for (int j = 0; j < num_partitions; ++j) {
            acc += float(tmp_out_ptr[j * HEAD_SIZE + i]) * shared_exp_sums[j] *
                   inv_global_exp_sum;
        }
        combined[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_idx == 0) {
        float v_accs[ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            v_accs[e] = combined[lane + e * 32];
        }
        inverse_fwht_in_place<HEAD_SIZE, ELEMS_PER_LANE>(v_accs, lane);
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            out_ptr[lane + e * 32] = T(v_accs[e]);
        }
    }
}

#define instantiate_tq_attn_inner(type, k_cache_type, head_size, block_size)   \
  template [[host_name("turboquant_paged_attention_" #type                     \
                       "_cache_" #k_cache_type "_hs" #head_size                \
                       "_bs" #block_size)]] [[kernel]] void                    \
  turboquant_paged_attention<type, k_cache_type, head_size, block_size>(       \
      device float *exp_sums                                                   \
      [[buffer(0), function_constant(tq_use_partitioning)]],                   \
      device float *max_logits                                                 \
      [[buffer(1), function_constant(tq_use_partitioning)]],                   \
      device type *tmp_out [[buffer(2)]],                                      \
      device const type *q [[buffer(3)]],                                      \
      device const k_cache_type *k_cache [[buffer(4)]],                        \
      device const uchar *v_cache [[buffer(5)]],                               \
      const constant int &num_heads [[buffer(6)]],                             \
      const constant int &num_kv_heads [[buffer(8)]],                          \
      const constant float &scale [[buffer(9)]],                               \
      const constant float &softcap [[buffer(10)]],                            \
      device const uint32_t *block_tables [[buffer(11)]],                      \
      device const uint32_t *context_lens [[buffer(12)]],                      \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],               \
      const constant int &q_stride [[buffer(15)]],                             \
      const device int64_t *partition_offsets                                  \
      [[buffer(18), function_constant(tq_use_compact_scratch)]],               \
      device const int32_t *cu_seqlens_q [[buffer(19)]],                       \
      const constant int &num_seqs [[buffer(20)]],                             \
      const constant int &sliding_window [[buffer(21)]],                       \
      const device half *key_scale_cache [[buffer(22)]],                       \
      const device half *value_scale_cache [[buffer(23)]],                     \
      const device half *key_zero_cache [[buffer(26)]],                        \
      const device float *v_centroids [[buffer(27)]],                          \
      const device int64_t *cache_strides [[buffer(24)]],                      \
      const constant int &partition_size                                       \
      [[buffer(30), function_constant(tq_use_partitioning)]],                  \
      uint3 tg_pos [[threadgroup_position_in_grid]],                           \
      uint3 tg_per_grid [[threadgroups_per_grid]],                             \
      uint3 tptg [[threads_per_threadgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]);

#define instantiate_tq_attn_head(head_size, type, k_cache_type, block_size)    \
  instantiate_tq_attn_inner(type, k_cache_type, head_size, block_size);

#define instantiate_tq_attn_blocks(type, k_cache_type)                         \
  VLLM_METAL_TQ_HEAD_SIZES(instantiate_tq_attn_head, type, k_cache_type, 8)    \
  VLLM_METAL_TQ_HEAD_SIZES(instantiate_tq_attn_head, type, k_cache_type, 16)   \
  VLLM_METAL_TQ_HEAD_SIZES(instantiate_tq_attn_head, type, k_cache_type, 32)

#define instantiate_tq_attn_type(type)                                         \
  instantiate_tq_attn_blocks(type, char)                                       \
  instantiate_tq_attn_blocks(type, uchar)

instantiate_tq_attn_type(float)
instantiate_tq_attn_type(bfloat16_t)
instantiate_tq_attn_type(half)

#define instantiate_tq_reduce_inner(type, head_size)                           \
  template [[host_name("turboquant_paged_attention_reduce_" #type              \
                       "_hs" #head_size)]] [[kernel]] void                     \
  turboquant_paged_attention_reduce<type, head_size>(                          \
      device type *out [[buffer(0)]],                                          \
      const device float *exp_sums [[buffer(1)]],                              \
      const device float *max_logits [[buffer(2)]],                            \
      const device type *tmp_out [[buffer(3)]],                                \
      device const uint32_t *context_lens [[buffer(4)]],                       \
      const constant int &max_num_partitions [[buffer(5)]],                    \
      device const int32_t *cu_seqlens_q [[buffer(7)]],                        \
      const constant int &num_seqs [[buffer(8)]],                              \
      const device int64_t *partition_offsets                                  \
      [[buffer(9), function_constant(tq_use_compact_scratch)]],                \
      const constant int &visible_window                                       \
      [[buffer(10), function_constant(tq_use_visible_window)]],                \
      const constant int &partition_size [[buffer(11)]],                       \
      threadgroup char *shared_mem [[threadgroup(0)]],                         \
      uint3 tg_pos [[threadgroup_position_in_grid]],                           \
      uint3 tg_per_grid [[threadgroups_per_grid]],                             \
      uint3 tid [[thread_position_in_threadgroup]],                            \
      uint simd_tid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define instantiate_tq_reduce_head(head_size, type)                            \
  instantiate_tq_reduce_inner(type, head_size);

#define instantiate_tq_reduce_type(type)                                       \
  VLLM_METAL_TQ_HEAD_SIZES(instantiate_tq_reduce_head, type)

instantiate_tq_reduce_type(float)
instantiate_tq_reduce_type(bfloat16_t)
instantiate_tq_reduce_type(half)
