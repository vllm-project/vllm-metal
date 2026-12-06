// Portions of this file are adapted from Apple's MLX framework
// (https://github.com/ml-explore/mlx)
// Licensed under the Apache License 2.0
// Copyright © 2023 Apple Inc.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

typedef bfloat bfloat16_t;

template <typename T>
struct Vec8 {
  vec<T, 4> x;
  vec<T, 4> y;
};

template <typename T, int VEC_SIZE> struct Vec {};
template <typename T> struct Vec<T, 1> { using Type = T; };
template <typename T> struct Vec<T, 2> { using Type = vec<T, 2>; };
template <typename T> struct Vec<T, 4> { using Type = vec<T, 4>; };
template <typename T> struct Vec<T, 8> { using Type = Vec8<T>; };
