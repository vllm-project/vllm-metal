// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

#define GDN_CONV_ARGS(T) \
    const device T* x [[buffer(0)]], \
    device T* state [[buffer(1)]], \
    const device T* weight [[buffer(2)]], \
    const device int* slots [[buffer(3)]], \
    device T* out [[buffer(4)]], \
    constant long* strides [[buffer(5)]], \
    uint2 index [[thread_position_in_grid]]

// The scheduler gives each live request a distinct slot. One thread owns its
// four-tap depthwise dot product and the three corresponding history values.
template <typename T>
kernel void gdn_conv1d_update(GDN_CONV_ARGS(T)) {
    const uint channel = index.x, row = index.y;
    const int slot = slots[row];
    if (slot < 0) return;

    device T* history = state + long(slot) * strides[0] + long(channel) * strides[1];
    const long tap = strides[2];
    const T h0 = history[0], h1 = history[tap], h2 = history[2 * tap];
    const T next = x[long(row) * strides[3] + channel];
    const device T* w = weight + long(channel) * 4;
    const float acc = float(h0) * float(w[0]) + float(h1) * float(w[1]) +
                      float(h2) * float(w[2]) + float(next) * float(w[3]);
    // Torch conv1d rounds before SiLU. SiLU uses opmath precision.
    const float conv = float(T(acc));
    out[long(row) * strides[4] + channel] = T(conv / (1.0f + precise::exp(-conv)));
    history[0] = h1;
    history[tap] = h2;
    history[2 * tap] = next;
}

template [[host_name("gdn_conv1d_update_fp16")]]
kernel void gdn_conv1d_update<half>(GDN_CONV_ARGS(half));
template [[host_name("gdn_conv1d_update_bf16")]]
kernel void gdn_conv1d_update<bfloat>(GDN_CONV_ARGS(bfloat));
#undef GDN_CONV_ARGS
