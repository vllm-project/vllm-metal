// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

// MLX rounds sigmoid before multiplying. Match its BF16 math overloads.
template <typename T>
inline T gdn_sigmoid(T x) {
    auto tail = 1 / (1 + precise::exp(metal::abs(x)));
    return T(x < 0 ? tail : 1 - tail);
}

inline bfloat gdn_sigmoid(bfloat x) {
    bfloat e = bfloat(precise::exp(metal::abs(float(x))));
    bfloat tail = bfloat(1) / (bfloat(1) + e);
    return x < bfloat(0) ? tail : bfloat(1) - tail;
}

#define GDN_CONV_ARGS(T, S) \
    const device T* x [[buffer(0)]], \
    device S* state [[buffer(1)]], \
    const device T* weight [[buffer(2)]], \
    const device int* slots [[buffer(3)]], \
    device T* out [[buffer(4)]], \
    constant long* layout [[buffer(5)]], \
    uint2 index [[thread_position_in_grid]]

// Launchers pass the slot, channel, tap, input and output strides, then the
// filter width. round_sigmoid rounds sigmoid to T before multiplying, as MLX's
// nn.silu does; otherwise SiLU runs in FP32 on the rounded convolution.
template <typename T, typename S, bool round_sigmoid>
kernel void gdn_conv1d_update(GDN_CONV_ARGS(T, S)) {
    const uint channel = index.x, row = index.y;
    const int slot = slots[row];
    if (slot < 0) return;

    const int width = int(layout[5]);
    const long tap = layout[2];
    device S* history = state + long(slot) * layout[0] + long(channel) * layout[1];
    const device T* w = weight + long(channel) * width;
    const T next = x[long(row) * layout[3] + channel];

    // Each live row owns a distinct slot. Read each tap before shifting it.
    float acc = 0.0f;
    for (int i = 0; i < width - 1; ++i) {
        const S prev = history[i * tap];
        acc += float(prev) * float(w[i]);
        if (i > 0) history[(i - 1) * tap] = prev;
    }
    acc += float(next) * float(w[width - 1]);
    if (width > 1) history[(width - 2) * tap] = S(float(next));

    const T conv = T(acc);
    out[long(row) * layout[4] + channel] = round_sigmoid
        ? conv * gdn_sigmoid(conv)
        : T(float(conv) / (1.0f + precise::exp(-float(conv))));
}

#define GDN_CONV_INSTANCE(name, T, S, round_sigmoid) \
    template [[host_name("gdn_conv1d_update_" #name)]] \
    kernel void gdn_conv1d_update<T, S, round_sigmoid>(GDN_CONV_ARGS(T, S));

GDN_CONV_INSTANCE(fp16, half, half, false)
GDN_CONV_INSTANCE(bf16, bfloat, bfloat, false)
GDN_CONV_INSTANCE(fp32, float, float, false)
GDN_CONV_INSTANCE(fp16_state_bf16, half, bfloat, false)
GDN_CONV_INSTANCE(fp16_state_fp32, half, float, false)
GDN_CONV_INSTANCE(bf16_state_fp16, bfloat, half, false)
GDN_CONV_INSTANCE(bf16_state_fp32, bfloat, float, false)
GDN_CONV_INSTANCE(fp32_state_fp16, float, half, false)
GDN_CONV_INSTANCE(fp32_state_bf16, float, bfloat, false)
GDN_CONV_INSTANCE(half, half, half, true)
GDN_CONV_INSTANCE(bfloat16_t, bfloat, bfloat, true)
GDN_CONV_INSTANCE(float, float, float, true)
GDN_CONV_INSTANCE(float_state_half, float, half, true)
GDN_CONV_INSTANCE(float_state_bfloat16_t, float, bfloat, true)
#undef GDN_CONV_INSTANCE
#undef GDN_CONV_ARGS
