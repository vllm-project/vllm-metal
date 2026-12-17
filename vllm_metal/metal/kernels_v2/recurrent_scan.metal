// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from mlx-lm/models/gated_delta.py (mlx-lm#1559).
// Copyright © 2025 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The scan that GDN, KDA and Mamba-2 run over a packed step, for each request and
// value head:
//   state *= g;  state += beta * (v - state . k) * k;  y = state . q
// g is one decay per value head, or per key element in KDA (vector_gate).
// Mamba-2 (k = B, q = C, v = x, beta = dt) leaves out the state . k term and
// adds skip * v to y.

// A value row's Dk state elements are spread over one 32-lane SIMD group, or
// over four lanes when packed, so that a group holds eight rows (Dk == 128).
// Packed keeps the one-row layout's four-element partial sums, then does the
// first three reduction levels in the lane and the last two across four lanes.
template <bool Packed>
inline float reduce_partials(thread const float *part)
{
    if (!Packed) return simd_sum(part[0]);
    float sum = ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    return sum;
}

// One lane's share of a request's scan. The pointers start at the lane's own
// elements of the first token. No other lane touches its state elements, so
// state_in and state_out may be the same pool slot.
template <bool Packed, typename T, typename G, typename S, typename O>
inline void scan_lane(
    const device T *q, const device T *k, const device T *v,
    const device G *g, const device G *beta,
    const device S *state_in, device S *state_out, device O *y,
    int seq_len, int lane_values, int key_stride, int value_stride,
    int head_stride, bool vector_gate, bool load_state, bool writes_output,
    bool read_back, bool has_skip, float skip)
{
    constexpr int partials = Packed ? 8 : 1;
    const int width = lane_values / partials;
    float state[Packed ? 32 : 8];  // Dk is at most 256, or 128 when packed
    for (int i = 0; i < lane_values; ++i)
        state[i] = load_state ? float(state_in[i]) : 0.0f;

    const int gate_stride = vector_gate ? key_stride : head_stride;
    for (int t = 0; t < seq_len; ++t) {
        const float decay = vector_gate ? 0.0f : float(*g);
        const float value = float(*v);
        float part[partials];
        for (int p = 0; p < partials; ++p) {
            float acc = 0.0f;
            for (int i = p * width; i < (p + 1) * width; ++i) {
                state[i] = state[i] * (vector_gate ? float(g[i]) : decay);
                acc += state[i] * float(k[i]);
            }
            part[p] = acc;
        }
        const float held = read_back ? reduce_partials<Packed>(part) : 0.0f;
        const float delta = (value - held) * float(*beta);

        for (int p = 0; p < partials; ++p) {
            float acc = 0.0f;
            for (int i = p * width; i < (p + 1) * width; ++i) {
                state[i] = state[i] + float(k[i]) * delta;
                acc += state[i] * float(q[i]);
            }
            part[p] = acc;
        }
        float out = reduce_partials<Packed>(part);
        if (has_skip) out += skip * value;
        if (writes_output) *y = O(out);

        q += key_stride;
        k += key_stride;
        v += value_stride;
        y += value_stride;
        g += gate_stride;
        beta += head_stride;
    }

    for (int i = 0; i < lane_values; ++i) state_out[i] = S(state[i]);
}

constant int scan_hk [[function_constant(20)]];
constant int scan_hv [[function_constant(21)]];
constant int scan_dk [[function_constant(22)]];
constant int scan_dv [[function_constant(23)]];
constant bool scan_read_back [[function_constant(24)]];
constant bool scan_in_place [[function_constant(25)]];
constant bool scan_one_token [[function_constant(26)]];
constant bool scan_has_skip [[function_constant(27)]];
constant bool scan_vector_gate [[function_constant(28)]];

#define RECURRENT_SCAN_ARGS(T, S) \
    const device T *q [[buffer(0)]], \
    const device T *k [[buffer(1)]], \
    const device T *v [[buffer(2)]], \
    const device float *g [[buffer(3)]], \
    const device float *beta [[buffer(4)]], \
    const device S *state_in [[buffer(5)]], \
    device S *state_out [[buffer(6)]], \
    const device int *cu_seqlens [[buffer(7)]], \
    const device int *slot_mapping [[buffer(8)]], \
    const device T *skip [[buffer(9), function_constant(scan_has_skip)]], \
    device T *y [[buffer(10)]], \
    constant int &num_requests [[buffer(11)]], \
    constant int64_t &state_stride [[buffer(12)]], \
    uint3 gid [[thread_position_in_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]]

// MLX entry point. Grid (32, SIMD groups per head, num_requests * Hv). Slots must
// be distinct and valid. g and beta are fp32: half precision can round a decay
// to one.
template <typename T, typename S, bool Packed>
[[kernel]] void recurrent_scan(RECURRENT_SCAN_ARGS(T, S))
{
    const int Hk = scan_hk, Hv = scan_hv, Dk = scan_dk, Dv = scan_dv;
    constexpr int rows_per_simdgroup = Packed ? 8 : 1;
    constexpr int lanes_per_row = 32 / rows_per_simdgroup;
    const int lane = simd_lane % lanes_per_row;
    const int dv_idx = gid.y * rows_per_simdgroup + simd_lane / lanes_per_row;
    // Prompts come last in a step and take the longest. Start them first, so
    // that they spread over all GPU cores.
    const int head = num_requests * Hv - 1 - int(gid.z);
    const int req_idx = head / Hv;
    const int hv_idx = head % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);

    const int lane_values = Dk / lanes_per_row;
    const int dk_offset = lane * lane_values;
    const int row = (hv_idx * Dv + dv_idx) * Dk + dk_offset;
    const int64_t slot_row = int64_t(slot_mapping[req_idx]) * state_stride + row;
    const int64_t out_row =
        scan_in_place ? slot_row : int64_t(req_idx) * Hv * Dv * Dk + row;
    // Buffer arguments must not alias: in place, read the state through state_out.
    const device S *state = scan_in_place ? state_out : state_in;
    const int seq_start = cu_seqlens[req_idx];
    // A fixed length drops the token loop from one-token steps.
    const int seq_len = scan_one_token ? 1 : cu_seqlens[req_idx + 1] - seq_start;
    const int key_start = (seq_start * Hk + hk_idx) * Dk + dk_offset;
    const int head_start = seq_start * Hv + hv_idx;
    const int value_start = head_start * Dv + dv_idx;
    scan_lane<Packed>(
        q + key_start, k + key_start, v + value_start,
        g + (scan_vector_gate ? key_start : head_start),
        beta + head_start, state + slot_row, state_out + out_row,
        y + value_start, seq_len, lane_values, Hk * Dk, Hv * Dv, Hv,
        scan_vector_gate, /*load_state=*/true, /*writes_output=*/lane == 0,
        scan_read_back, scan_has_skip, scan_has_skip ? float(skip[hv_idx]) : 0.0f);
}

#define RECURRENT_SCAN_INSTANCE(name, T, S) \
    template [[host_name("recurrent_scan_" #name)]] \
    kernel void recurrent_scan<T, S, false>(RECURRENT_SCAN_ARGS(T, S)); \
    template [[host_name("recurrent_scan_" #name "_packed")]] \
    kernel void recurrent_scan<T, S, true>(RECURRENT_SCAN_ARGS(T, S));
#define RECURRENT_SCAN_STATES(name, T) \
    RECURRENT_SCAN_INSTANCE(name##_state_float, T, float) \
    RECURRENT_SCAN_INSTANCE(name##_state_half, T, half) \
    RECURRENT_SCAN_INSTANCE(name##_state_bfloat16_t, T, bfloat)

RECURRENT_SCAN_STATES(float, float)
RECURRENT_SCAN_STATES(half, half)
RECURRENT_SCAN_STATES(bfloat16_t, bfloat)
#undef RECURRENT_SCAN_STATES
#undef RECURRENT_SCAN_INSTANCE
#undef RECURRENT_SCAN_ARGS
