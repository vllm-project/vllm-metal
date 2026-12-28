// SPDX-License-Identifier: Apache-2.0
// One-token GDN recurrence that reads and writes its paged state slot in place.
// Dispatch threads (32, Dv, num_requests * Hv) in threadgroups (32, tg_dv, 1):
// each 32-lane SIMD group owns the Dk state elements of one
// (request, value head, dv) row. Slots must be distinct and valid.

constant int gdn_decode_hk [[function_constant(20)]];
constant int gdn_decode_hv [[function_constant(21)]];
constant int gdn_decode_dk [[function_constant(22)]];
constant int gdn_decode_dv [[function_constant(23)]];

#define GDN_DECODE_UPDATE_ARGS(T, S, G) \
    const device T *__restrict__ q [[buffer(0)]], \
    const device T *__restrict__ k [[buffer(1)]], \
    const device T *__restrict__ v [[buffer(2)]], \
    const device G *__restrict__ g [[buffer(3)]], \
    const device T *__restrict__ beta [[buffer(4)]], \
    device S *__restrict__ state_pool [[buffer(5)]], \
    const device int *__restrict__ slot_mapping [[buffer(6)]], \
    device T *__restrict__ y [[buffer(7)]], \
    constant int &num_requests [[buffer(8)]], \
    constant int64_t &state_stride [[buffer(9)]], \
    uint3 gid [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]

// G is the decay gate type: a half-precision gate can round a decay to one.
template <typename T, typename S, typename G>
[[kernel]] void gdn_recurrent_decode_update(GDN_DECODE_UPDATE_ARGS(T, S, G))
{
    const int Hk = gdn_decode_hk, Hv = gdn_decode_hv;
    const int Dk = gdn_decode_dk, Dv = gdn_decode_dv;
    // Dk is a multiple of 32, at most 256: up to 8 state elements per lane.
    const int n_per_t = Dk / 32;
    const uint req_idx = gid.z / Hv;
    const uint hv_idx = gid.z % Hv;
    const uint hk_idx = hv_idx / (Hv / Hk);
    const uint dv_idx = gid.y;
    if (req_idx >= uint(num_requests) || dv_idx >= uint(Dv)) return;

    device S *s = state_pool + int64_t(slot_mapping[req_idx]) * state_stride
        + (hv_idx * Dv + dv_idx) * Dk + n_per_t * lane;
    const device T *q_ = q + (req_idx * Hk + hk_idx) * Dk + n_per_t * lane;
    const device T *k_ = k + (req_idx * Hk + hk_idx) * Dk + n_per_t * lane;

    // Decay, then k . state.
    const float decay = float(g[req_idx * Hv + hv_idx]);
    float state[8];
    float kv_mem = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        state[i] = float(s[i]) * decay;
        kv_mem += state[i] * float(k_[i]);
    }
    kv_mem = simd_sum(kv_mem);

    const uint out_idx = (req_idx * Hv + hv_idx) * Dv + dv_idx;
    const float delta = (float(v[out_idx]) - kv_mem)
        * float(beta[req_idx * Hv + hv_idx]);

    // Delta update, then q . state.
    float out = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        state[i] += float(k_[i]) * delta;
        out += state[i] * float(q_[i]);
    }
    out = simd_sum(out);
    if (lane == 0) y[out_idx] = T(out);

    for (int i = 0; i < n_per_t; ++i) s[i] = S(state[i]);
}

#define GDN_DECODE_UPDATE_INSTANCE(name, T, S, G) \
    template [[host_name("gdn_recurrent_decode_update_" #name)]] \
    kernel void gdn_recurrent_decode_update<T, S, G>( \
        GDN_DECODE_UPDATE_ARGS(T, S, G));
#define GDN_DECODE_UPDATE_STATES(name, T, G) \
    GDN_DECODE_UPDATE_INSTANCE(name##_state_float, T, float, G) \
    GDN_DECODE_UPDATE_INSTANCE(name##_state_half, T, half, G) \
    GDN_DECODE_UPDATE_INSTANCE(name##_state_bfloat16_t, T, bfloat, G)

GDN_DECODE_UPDATE_STATES(float, float, float)
GDN_DECODE_UPDATE_STATES(half, half, half)
GDN_DECODE_UPDATE_STATES(half_g_float, half, float)
GDN_DECODE_UPDATE_STATES(bfloat16_t, bfloat, bfloat)
GDN_DECODE_UPDATE_STATES(bfloat16_t_g_float, bfloat, float)
#undef GDN_DECODE_UPDATE_STATES
#undef GDN_DECODE_UPDATE_INSTANCE
#undef GDN_DECODE_UPDATE_ARGS
