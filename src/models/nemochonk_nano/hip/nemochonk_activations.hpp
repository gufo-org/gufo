// The prompt-pass GEMMs' activations (nemochonk_prefill.hip), one value and
// eight at a time. The batched forms equal the plain ones bit for bit:
// tests/nemochonk_activations_test.hip compares them over all 2^32 inputs.
// Include with fp contraction off: the fused operations are the explicit ones.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>

namespace gufo::models::nemochonk::hipk {

/// As nemochonk_kernels.hip's (the same expression, the same flags).
__device__ inline float Silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ inline float Relu2(float v) {
  v = 16.0f * tanhf(v * (1.0f / 16.0f));
  v = fmaxf(v, 0.0f);
  return v * v;
}

/// Silu(x[e]) of eight values, bit for bit (nemochonk_nano.activations checks
/// all 2^32 inputs). Within (-80, 80), expf needs no range checks and the
/// division is a reciprocal with one correction step; a fragment with a larger
/// value takes the function.
__device__ __forceinline__ void Silu8(float (&x)[8]) {
  float t[8], r[8], f[8], d[8], q[8], y[8];
  const auto each = [](auto f) __attribute__((always_inline)) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
      f(e);
  };
  // expf(-x): x' = -x log2(e) as a rounded product and its remainder.
  constexpr float kLog2e = __builtin_bit_cast(float, 0x3fb8aa3bu);
  constexpr float kLog2eLo = __builtin_bit_cast(float, 0x32a5705fu);
  each([&](int e) { t[e] = -x[e] * kLog2e; });
  each([&](int e) { r[e] = __builtin_rintf(t[e]); });
  each([&](int e) { f[e] = __builtin_fmaf(-x[e], kLog2e, -t[e]); });
  each([&](int e) { f[e] = __builtin_fmaf(-x[e], kLog2eLo, f[e]); });
  each([&](int e) { f[e] = (t[e] - r[e]) + f[e]; });
  each([&](int e) { f[e] = __builtin_amdgcn_exp2f(f[e]); });
  each([&](int e) {
    d[e] = 1.0f + __builtin_ldexpf(f[e], static_cast<int>(r[e]));
  });
  each([&](int e) { r[e] = __builtin_amdgcn_rcpf(d[e]); });
  each([&](int e) { q[e] = x[e] * r[e]; });
  each([&](int e) { t[e] = __builtin_fmaf(-d[e], q[e], x[e]); });
  // (the sign of x: the correction turns -0 into +0)
  each([&](int e) {
    y[e] = __builtin_copysignf(__builtin_fmaf(t[e], r[e], q[e]), x[e]);
  });
  float top = fabsf(x[0]);
#pragma unroll
  for (int e = 1; e < 8; ++e)
    top = fmaxf(top, fabsf(x[e]));
  if (!(top < 80.0f))
    each([&](int e) {
      if (!(fabsf(x[e]) < 80.0f))
        y[e] = Silu(x[e]);
    });
  each([&](int e) { x[e] = y[e]; });
}

/// static_cast<_Float16>(Relu2(a[e])) for a fragment's eight values, bit for
/// bit (nemochonk_nano.activations checks
/// all 2^32 inputs). Below 10, tanhf is this
/// polynomial (its operations in its order; the powers of two of the /16 and
/// *16 are folded into the coefficients, which is exact) and a negative input
/// gives 0, so the values share their latency and need no branch; a fragment
/// with a larger value (rare) takes the function for it.
__device__ __forceinline__ void Relu2x8(const float (&a)[8], _Float16 (&r)[8],
                                        float (*f32)[8] = nullptr) {
  constexpr float k = 1.0f / 256.0f;
  constexpr float c0 =
      __builtin_bit_cast(float, 0xbbbac73du) * k * k * k * k * k;
  constexpr float c1 = __builtin_bit_cast(float, 0x3ca908c9u) * k * k * k * k;
  constexpr float c2 = __builtin_bit_cast(float, 0xbd5c1c4eu) * k * k * k;
  constexpr float c3 = __builtin_bit_cast(float, 0x3e088382u) * k * k;
  constexpr float c4 = __builtin_bit_cast(float, 0xbeaaaa99u) * k;
  float x[8], t[8], p[8], v[8];
  const auto each = [](auto f) __attribute__((always_inline)) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
      f(e);
  };
  each([&](int e) { x[e] = fmaxf(a[e], 0.0f); });
  each([&](int e) { t[e] = x[e] * x[e]; });
  each([&](int e) { p[e] = __builtin_fmaf(t[e], c0, c1); });
  each([&](int e) { p[e] = __builtin_fmaf(t[e], p[e], c2); });
  each([&](int e) { p[e] = __builtin_fmaf(t[e], p[e], c3); });
  each([&](int e) { p[e] = __builtin_fmaf(t[e], p[e], c4); });
  each([&](int e) { p[e] = x[e] * p[e]; });
  each([&](int e) { v[e] = __builtin_fmaf(t[e], p[e], x[e]); });
  each([&](int e) { v[e] = v[e] * v[e]; });
  float top = x[0];
#pragma unroll
  for (int e = 1; e < 8; ++e)
    top = fmaxf(top, x[e]);
  if (top >= 10.0f)
    each([&](int e) {
      if (x[e] >= 10.0f)
        v[e] = Relu2(a[e]);
    });
  each([&](int e) {
    // Two roundings (F32, then F16), as Relu2's callers compile: clang would
    // merge the square and the conversion into one v_fma_mix.
    asm("" : "+v"(v[e]));
    if (f32 != nullptr)  // the test compares these: F16 hides small errors
      (*f32)[e] = v[e];
    r[e] = static_cast<_Float16>(v[e]);
  });
}

}  // namespace gufo::models::nemochonk::hipk
