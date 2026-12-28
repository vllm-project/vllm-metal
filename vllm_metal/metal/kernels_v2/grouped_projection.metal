// SPDX-License-Identifier: Apache-2.0
// Rows selecting the same expert share weight reads. Each lane keeps its
// slice of K and accumulates the products in the original vector order.

// E4M3 values at bits 0 and 16. Half's exponent bias differs by eight.
inline float2 e4m3_pair(uint pair) {
    const uint mag = pair & 0x007f007fu;
    const uint special = (mag + 0x00010001u) & 0x00800080u;
    const uint bits = (mag << 7) | ((pair & 0x00800080u) << 8) | (special << 7);
    return float2(as_type<half2>(bits)) * 256.f;
}

// Deduce the offsets pointer type. MLX binds short per-expert NVFP4
// scale arrays in the constant address space.
template <int ROWS, int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offsets, typename Order>
inline void grouped_dot(
    const device T* x, const device uint* w, const device Scale* scales,
    Offsets offsets, device T* out, Order order,
    int first, int expert, int channel, int lane, int k, int n, int rows_per_input) {
    constexpr int pack = 32 / BITS;
    w += size_t(expert) * n * (k / pack);
    scales += size_t(expert) * n * (k / GS);
    if constexpr (AFFINE) offsets += size_t(expert) * n * (k / GS);
    float accum[ROWS][4] = {};
    int src[ROWS], dst[ROWS];
    #pragma unroll
    for (short r = 0; r < ROWS; ++r) {
        const int route = order[first + r];
        src[r] = route / rows_per_input;
        dst[r] = route;
    }

    #pragma clang loop unroll(disable)
    for (int col = lane * P; col < k; col += 32 * P) {
        float values[ROWS][P], sum[ROWS] = {};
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
            const uint row = channel + o;
            const uint idx = row * (k / GS) + col / GS;
            float scale, offset;
            if constexpr (AFFINE) {
                scale = float(scales[idx]);
                offset = float(offsets[idx]);
            } else if constexpr (BITS == 4 && GS == 16) {
                // E2M1 as half bits below has an implicit factor of 2^-14.
                scale = e4m3_pair(scales[idx]).x * 16384.f;
            } else {
                const uint e = scales[idx];
                scale = as_type<float>(e == 0 ? 0x00400000u : (e == 255 ? 0x7fc00000u : e << 23));
            }

            float decoded[P];
            #pragma unroll
            for (short i = 0; i < P / pack; ++i) {
                const uint codes = w[row * (k / pack) + col / pack + i];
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
                float dot = 0;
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
template <int R, int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offsets, typename Tiles>
inline void project_expert_tile(
    const device T* x, Tiles tiles, const device uint* w, const device Scale* scales,
    Offsets offsets, device T* out, int k, int n, int rows_per_input,
    uint3 group, uint simd, uint lane) {
    if (group.x >= tiles[0]) return;
    const int first = 2 + group.x * (R + 1);
    const uint desc = tiles[first - 1];
    const int expert = desc / R;
    const int channel = 8 * group.z + 4 * simd;
    // Specialize by the live row count to avoid padding small groups.
#define PROJECT(ROWS) grouped_dot<ROWS, P, GS, BITS, AFFINE>( \
        x, w, scales, offsets, out, tiles, first, expert, channel, lane, k, n, rows_per_input)
    switch (desc % R + 1) {
        case 1: PROJECT(1); break;
        case 2: PROJECT(2); break;
        case 3: if constexpr (R >= 3) { PROJECT(3); } break;
        case 4: if constexpr (R >= 4) { PROJECT(4); } break;
    }
#undef PROJECT
}

// Interleave equal-shaped projections in one dispatch, keeping their
// packed buffers separate so the loader never has to repack the weights.
template <int R, int P, int GS, int BITS, bool AFFINE,
          typename T, typename Scale, typename Offsets, typename Tiles>
inline void project_expert_pair(
    const device T* x, Tiles tiles, const device uint* w, const device Scale* scales,
    Offsets offsets, const device uint* w2, const device Scale* scales2,
    Offsets offsets2, device T* out, device T* out2,
    int k, int n, int top_k, uint3 group, uint simd, uint lane) {
    const bool second = group.z & 1;
    group.z /= 2;
    project_expert_tile<R, P, GS, BITS, AFFINE>(
        x, tiles, second ? w2 : w, second ? scales2 : scales,
        second ? offsets2 : offsets, second ? out2 : out,
        k, n, top_k, group, simd, lane);
}
