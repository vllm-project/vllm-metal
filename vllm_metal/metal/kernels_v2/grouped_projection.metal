// SPDX-License-Identifier: Apache-2.0
// Rows selecting the same expert share weight reads. Each lane keeps its
// slice of K and accumulates the products in the original vector order.
#include <metal_stdlib>
using namespace metal;

// E4M3 values at bits 0 and 16. Half's exponent bias differs by eight.
inline float2 e4m3_pair(uint pair) {
    const uint mag = pair & 0x007f007fu;
    const uint special = (mag + 0x00010001u) & 0x00800080u;
    const uint bits = (mag << 7) | ((pair & 0x00800080u) << 8) | (special << 7);
    return float2(as_type<half2>(bits)) * 256.f;
}

template <int ROWS, int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offset>
inline void grouped_dot(
    const device T* x, const device uint* w, const device Scale* scales,
    const device Offset* offsets, device T* out, const device uint* order,
    int first, int expert, int channel, int lane, int k, int n,
    int rows_per_input) {
    constexpr int pack = 32 / BITS;
    w += size_t(expert) * size_t(n) * size_t(k / pack);
    scales += size_t(expert) * size_t(n) * size_t(k / GS);
    if constexpr (AFFINE) {
        offsets += size_t(expert) * size_t(n) * size_t(k / GS);
    } else if constexpr (!(BITS == 4 && GS == 16)) {
        (void)offsets;
    }
    float accum[ROWS][4] = {};
    int src[ROWS], dst[ROWS];
    #pragma unroll
    for (short r = 0; r < ROWS; ++r) {
        const uint route = order[first + r];
        src[r] = int(rows_per_input == 1 ? route : route / uint(rows_per_input));
        dst[r] = int(route);
    }

    #pragma clang loop unroll(disable)
    for (int col = lane * P; col < k; col += 32 * P) {
        float values[ROWS][P], sum[ROWS] = {};
        if constexpr (!AFFINE) (void)sum;
        #pragma unroll
        for (short r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (short i = 0; i < P; ++i)
                values[r][i] = float(x[src[r] * k + col + i]);
            if constexpr (AFFINE) {
                #pragma unroll
                for (short i = 0; i < P; i += 4) {
                    sum[r] += values[r][i] + values[r][i+1]
                            + values[r][i+2] + values[r][i+3];
                    // Compensate for leaving four nibbles in place in each
                    // 16-bit word. Reuse the adjusted inputs across outputs.
                    values[r][i+1] *= 1.f / 16.f;
                    values[r][i+2] *= 1.f / 256.f;
                    values[r][i+3] *= 1.f / 4096.f;
                }
            }
        }
        #pragma unroll
        for (short o = 0; o < 4; ++o) {
            const uint row = uint(channel + o);
            const uint idx = row * uint(k / GS) + uint(col / GS);
            float scale, offset = 0.f;
            if constexpr (AFFINE) {
                scale = float(scales[idx]);
                offset = float(offsets[idx]);
            } else if constexpr (BITS == 4 && GS == 16) {
                (void)offset;
                // E2M1 as half bits below has an implicit factor of 2^-14.
                scale = e4m3_pair(scales[idx]).x * 16384.f;
            } else {
                (void)offset;
                const uint e = scales[idx];
                scale = as_type<float>(e == 0 ? 0x00400000u : (e == 255 ? 0x7fc00000u : e << 23));
            }

            float decoded[P];
            #pragma unroll
            for (short i = 0; i < P / pack; ++i) {
                const uint codes = w[row * uint(k / pack) + uint(col / pack) + uint(i)];
                if constexpr (AFFINE) {
                    #pragma unroll
                    for (short j = 0; j < pack; ++j) {
                        const uint word = codes >> (16 * (j / 4));
                        decoded[i * pack + j] = float(word & (15u << (4 * (j % 4))));
                    }
                } else {
                    // Decode one code from each half-word with a single set
                    // of masks. Restore the original positions before the dot.
                    #pragma unroll
                    for (short j = 0; j < pack / 2; ++j) {
                        const uint pair = codes >> (j * BITS);
                        float2 v;
                        if constexpr (BITS == 4) {
                            const uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
                            v = float2(as_type<half2>(bits));
                            if constexpr (GS == 32) v *= 16384.f;
                        } else {
                            v = e4m3_pair(pair);
                        }
                        decoded[i * pack + j] = v.x;
                        decoded[i * pack + j + pack / 2] = v.y;
                    }
                }
            }
            #pragma unroll
            for (short r = 0; r < ROWS; ++r) {
                float dot = 0.f;
                if constexpr (BITS == 4) {
                    #pragma unroll
                    for (short i = 0; i < P; i += 4)
                        dot += values[r][i]   * decoded[i]   + values[r][i+1] * decoded[i+1]
                             + values[r][i+2] * decoded[i+2] + values[r][i+3] * decoded[i+3];
                } else {
                    #pragma unroll
                    for (short i = 0; i < P; ++i) dot += values[r][i] * decoded[i];
                }
                if constexpr (AFFINE) accum[r][o] += scale * dot + sum[r] * offset;
                else {
                    // Keep the intermediate rounded before the running addition.
                    const float product = dot * scale;
                    accum[r][o] += product;
                }
            }
        }
    }
    float factor = 1.f;
    if constexpr (!AFFINE && BITS == 4 && GS == 16) factor = float(offsets[expert]) / 2688.f;
    #pragma unroll
    for (short r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (short o = 0; o < 4; ++o) {
            const float value = simd_sum(accum[r][o]);
            if (lane == 0) out[dst[r] * n + channel + o] = T(value * factor);
        }
    }
}

// Grid x selects an expert tile, z a block of eight output channels.
// Two SIMD groups cover four channels each. Inputs are either one per
// token (rows_per_input = top-k) or one per routed slot (rows_per_input = 1).
template <int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offset>
inline void project_expert_tile(
    const device T* x, const device uint* tiles, const device uint* w,
    const device Scale* scales, const device Offset* offsets, device T* out,
    int k, int n, int rows_per_input, int tile_rows,
    uint3 group, uint simd, uint lane) {
    if (group.x >= tiles[0]) return;
    const int first = 2 + int(group.x) * (tile_rows + 1);
    const uint desc = tiles[first - 1];
    // tile_rows is 2 or 4; avoid an integer divide before entering the K loop.
    const uint shift = (tile_rows == 4) ? 2u : 1u;
    const int expert = int(desc >> shift);
    const uint rows = (desc & (uint(tile_rows) - 1u)) + 1u;
    const int channel = int(8u * group.z + 4u * simd);
    // Limit each lane to 32 activation values across all live rows.
#define PROJECT(ROWS) grouped_dot<ROWS, P, GS, BITS, AFFINE>( \
        x, w, scales, offsets, out, tiles, first, expert, channel, int(lane), \
        k, n, rows_per_input)
    switch (rows) {
        case 1u: PROJECT(1); break;
        case 2u: PROJECT(2); break;
        case 3u: if constexpr (32 / P >= 3) { PROJECT(3); } break;
        case 4u: if constexpr (32 / P >= 4) { PROJECT(4); } break;
    }
#undef PROJECT
}

#define GROUPED_PROJ_ARGS(T, Scale, Offset) \
    const device T* x [[buffer(0)]], \
    const device uint* tiles [[buffer(1)]], \
    const device uint* w [[buffer(2)]], \
    const device Scale* scales [[buffer(3)]], \
    const device Offset* offsets [[buffer(4)]], \
    device T* out [[buffer(5)]], \
    constant int& k [[buffer(6)]], \
    constant int& n [[buffer(7)]], \
    constant int& rows_per_input [[buffer(8)]], \
    constant int& tile_rows [[buffer(9)]], \
    uint3 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]

#define GROUPED_PAIR_ARGS(T, Scale, Offset) \
    const device T* x [[buffer(0)]], \
    const device uint* tiles [[buffer(1)]], \
    const device uint* w [[buffer(2)]], \
    const device Scale* scales [[buffer(3)]], \
    const device Offset* offsets [[buffer(4)]], \
    const device uint* w2 [[buffer(5)]], \
    const device Scale* scales2 [[buffer(6)]], \
    const device Offset* offsets2 [[buffer(7)]], \
    device T* out [[buffer(8)]], \
    device T* out2 [[buffer(9)]], \
    constant int& k [[buffer(10)]], \
    constant int& n [[buffer(11)]], \
    constant int& rows_per_input [[buffer(12)]], \
    constant int& tile_rows [[buffer(13)]], \
    uint3 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]

template <int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offset>
kernel void grouped_projection_kernel(GROUPED_PROJ_ARGS(T, Scale, Offset)) {
    project_expert_tile<P, GS, BITS, AFFINE>(
        x, tiles, w, scales, offsets, out, k, n, rows_per_input, tile_rows,
        group, simd, lane);
}

template <int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offset>
kernel void grouped_projection_pair_kernel(GROUPED_PAIR_ARGS(T, Scale, Offset)) {
    // Adjacent z blocks alternate projections without repacking weights.
    const bool second = (group.z & 1u) != 0u;
    group.z >>= 1u;
    project_expert_tile<P, GS, BITS, AFFINE>(
        x, tiles, second ? w2 : w, second ? scales2 : scales,
        second ? offsets2 : offsets, second ? out2 : out,
        k, n, rows_per_input, tile_rows, group, simd, lane);
}

#define INSTANTIATE_GROUPED_PROJ(FMT, P, GS, BITS, AFFINE, T, DT, Scale, Offset) \
    template [[host_name("grouped_projection_" #FMT "_p" #P "_" #DT)]] \
    kernel void grouped_projection_kernel<P, GS, BITS, AFFINE, T, Scale, Offset>( \
        GROUPED_PROJ_ARGS(T, Scale, Offset)); \
    template [[host_name("grouped_projection_pair_" #FMT "_p" #P "_" #DT)]] \
    kernel void grouped_projection_pair_kernel<P, GS, BITS, AFFINE, T, Scale, Offset>( \
        GROUPED_PAIR_ARGS(T, Scale, Offset));

#define INSTANTIATE_FORMAT_T(T, DT) \
    INSTANTIATE_GROUPED_PROJ(affine_g32, 8, 32, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(affine_g32, 16, 32, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(affine_g64, 8, 64, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(affine_g64, 16, 64, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(affine_g128, 8, 128, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(affine_g128, 16, 128, 4, true, T, DT, T, T) \
    INSTANTIATE_GROUPED_PROJ(mxfp4, 8, 32, 4, false, T, DT, uchar, uchar) \
    INSTANTIATE_GROUPED_PROJ(mxfp4, 16, 32, 4, false, T, DT, uchar, uchar) \
    INSTANTIATE_GROUPED_PROJ(nvfp4, 8, 16, 4, false, T, DT, uchar, float) \
    INSTANTIATE_GROUPED_PROJ(nvfp4, 16, 16, 4, false, T, DT, uchar, float) \
    INSTANTIATE_GROUPED_PROJ(mxfp8, 4, 32, 8, false, T, DT, uchar, uchar) \
    INSTANTIATE_GROUPED_PROJ(mxfp8, 8, 32, 8, false, T, DT, uchar, uchar)

INSTANTIATE_FORMAT_T(half, half)
INSTANTIATE_FORMAT_T(bfloat, bfloat16_t)

#undef INSTANTIATE_FORMAT_T
#undef INSTANTIATE_GROUPED_PROJ
#undef GROUPED_PAIR_ARGS

// Full 16-route blocks of symmetric INT4 experts. Two SIMD groups each
// compute 16 output channels. Keep dequantized weights and sums in FP32.
template <typename T, uint GS>
kernel void project_int4_m16(
    const device T* x [[buffer(0)]], const device uint* tiles [[buffer(1)]],
    const device uint* w [[buffer(2)]], const device T* scales [[buffer(3)]],
    device T* out [[buffer(4)]], constant uint& k [[buffer(5)]],
    constant uint& n [[buffer(6)]], constant uint& rows_per_input [[buffer(7)]],
    constant uint& routes [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]]) {
    tiles += 1 + 3 * routes;
    if (group.y >= tiles[0]) return;
    const device uint* block = tiles + 1 + 17 * group.y;
    const uint channel = 32 * group.x;
    const uint route = block[1 + tid / 4];
    const size_t src = size_t(route / rows_per_input) * k;
    const size_t row = size_t(block[0]) * n + channel + tid / 2;
    w += row * (k / 8) + 2 * (tid % 2);
    scales += row * (k / GS);

    constexpr uint ld = 40;
    threadgroup float a[16 * ld], b[32 * ld];
    simdgroup_float8x8 acc[2][2];
    for (ushort i = 0; i < 2; ++i)
        for (ushort j = 0; j < 2; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint col = 0; col < k; col += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Load each activation and each group of sixteen codes once.
        const uint ax = (tid % 4) * 8;
        const uint bx = (tid % 2) * 16;
        const float scale = float(scales[col / GS]);
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint bits = w[col / 8 + i];
            #pragma unroll
            for (ushort j = 0; j < 8; ++j) {
                const int code = int((bits >> (4 * j)) & 15u) - 8;
                b[(tid / 2) * ld + bx + 8 * i + j] = float(code) * scale;
            }
        }
        #pragma unroll
        for (ushort i = 0; i < 8; ++i)
            a[(tid / 4) * ld + ax + i] = float(x[src + col + ax + i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort p = 0; p < 32; p += 8) {
            simdgroup_float8x8 lhs[2], rhs[2];
            for (ushort i = 0; i < 2; ++i) {
                simdgroup_load(lhs[i], a + 8 * i * ld + p, ld);
                simdgroup_load(rhs[i], b + (16 * sid + 8 * i) * ld + p, ld, ulong2(0), true);
            }
            for (ushort i = 0; i < 2; ++i)
                for (ushort j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
    }
    // Reuse the activation tile to scatter in the original Top-K order.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < 2; ++i)
        for (ushort j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], a + 8 * i * ld + 16 * sid + 8 * j, ld);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < 8; ++i)
        out[size_t(route) * n + channel + (tid % 4) * 8 + i] =
            T(a[(tid / 4) * ld + (tid % 4) * 8 + i]);
}

#define INT4_M16(T, NAME, GS) \
    template [[host_name("grouped_int4_m16_g" #GS "_" #NAME)]] \
    kernel decltype(project_int4_m16<T, GS>) project_int4_m16<T, GS>;
INT4_M16(half, half, 32)
INT4_M16(half, half, 64)
INT4_M16(half, half, 128)
INT4_M16(bfloat, bfloat16_t, 32)
INT4_M16(bfloat, bfloat16_t, 64)
INT4_M16(bfloat, bfloat16_t, 128)
#undef INT4_M16
#undef GROUPED_PROJ_ARGS
