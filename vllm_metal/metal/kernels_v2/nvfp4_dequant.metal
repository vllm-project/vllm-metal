// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float decode_e4m3fn(uchar bits) {
    const uint sign = uint(bits & 0x80u) << 24;
    const uint exp = uint(bits >> 3) & 0x0Fu;
    const uint mant = uint(bits & 0x07u);
    if (exp == 0u) {
        return as_type<float>(as_type<uint>(float(mant) * (1.0f / 512.0f)) | sign);
    }
    if (exp == 15u && mant == 7u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

#define NVFP4_DEQUANT_ARGS(T) \
    const device uchar* packed [[buffer(0)]], \
    const device uchar* scale [[buffer(1)]], \
    const device float* global_scale [[buffer(2)]], \
    device T* output [[buffer(3)]], \
    constant long& total_groups [[buffer(4)]], \
    uint tid [[thread_position_in_grid]]

// Each thread decodes one 16-element group (8 packed bytes + 1 E4M3FN scale).
template <typename T>
kernel void nvfp4_dequant(NVFP4_DEQUANT_ARGS(T)) {
    const long group_idx = long(tid);
    if (group_idx >= total_groups) {
        return;
    }
    const float combined_scale = decode_e4m3fn(scale[group_idx]) * global_scale[0];
    const device uchar* src = packed + group_idx * 8;
    device T* dst = output + group_idx * 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uchar byte_val = src[i];
        dst[2 * i] = T(kE2M1[byte_val & 0x0Fu] * combined_scale);
        dst[2 * i + 1] = T(kE2M1[byte_val >> 4] * combined_scale);
    }
}

template [[host_name("nvfp4_dequant_fp16")]] kernel void nvfp4_dequant<half>(NVFP4_DEQUANT_ARGS(half));
template [[host_name("nvfp4_dequant_bf16")]] kernel void nvfp4_dequant<bfloat>(NVFP4_DEQUANT_ARGS(bfloat));
#undef NVFP4_DEQUANT_ARGS
