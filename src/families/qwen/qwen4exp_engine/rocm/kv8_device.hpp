#pragma once

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>

namespace gufo::models::qwen4exp::rocm {

// 16 half slots of signed bytes followed by one naturally aligned scale.
// Both helpers take the original allocation base and a logical element index.
static_assert(sizeof(__half) == 2);
__device__ __forceinline__ __half Kv8Read(const __half* base, std::size_t i) {
  const __half* block = base + (i / 32) * 17;
  const auto q = reinterpret_cast<const signed char*>(block)[i % 32];
  return __float2half_rn(__half2float(block[16]) * static_cast<float>(q));
}

// One full wave per group, with lane zero at a 32-channel boundary.
__device__ __forceinline__ void Kv8Write(__half* base, std::size_t i, float x) {
  float peak = fabsf(x);
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1)
    peak = fmaxf(peak, __shfl_xor(peak, delta, 32));
  const float scale = peak / 127.0f;
  const float q = scale > 0.0f ? nearbyintf(x / scale) : 0.0f;
  __half* block = base + (i / 32) * 17;
  reinterpret_cast<signed char*>(block)[i % 32] =
      static_cast<signed char>(fminf(127.0f, fmaxf(-127.0f, q)));
  if (i % 32 == 0)
    block[16] = __float2half_rn(scale);
}

}  // namespace gufo::models::qwen4exp::rocm
