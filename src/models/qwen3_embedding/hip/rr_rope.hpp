// rr_rope.hpp: qk-norm + RoPE of one 128-dim head, shared by the fused qkv
// epilogue (rr_gemm.hpp) and the trimmed last layer's K preparation
// (rr_kvprep.hpp), so both produce the same bits by construction (one written
// form, not two compiled separately).
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
namespace gufo::models::qwen3_embedding::rrc {
__device__ __forceinline__ float Bf2F(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}
// x: the four dims this lane owns (d = lane + 32 i) of one head; nw: bf16 norm
// weight; pos: RoPE position.
__device__ __forceinline__ void NormRope(float (&x)[4], const uint16_t* nw,
                                         int32_t pos, const float* inv_freq,
                                         float eps, int lane) {
  float ss = x[0] * x[0];
  ss = fmaf(x[1], x[1], ss);
  ss = fmaf(x[2], x[2], ss);
  ss = fmaf(x[3], x[3], ss);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ss += __shfl_xor(ss, o);
  // fmaf, not a*b+c: the same rounding in every kernel that normalizes,
  // whatever the compiler would contract (the bit-exactness guarantees depend
  // on it).
  const float inv = 1.0F / sqrtf(fmaf(ss, 1.0F / 128, eps));
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    y[i] = (x[i] * inv) * Bf2F(nw[lane + 32 * i]);
  const float a0 = static_cast<float>(pos) * inv_freq[lane],
              a1 = static_cast<float>(pos) * inv_freq[lane + 32];
  const float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
  // Explicit fused multiply-adds, so the result does not depend on how a
  // compiler contracts a * b - c * d in either kernel.
  x[0] = fmaf(y[0], c0, -(y[2] * s0));
  x[2] = fmaf(y[2], c0, y[0] * s0);
  x[1] = fmaf(y[1], c1, -(y[3] * s1));
  x[3] = fmaf(y[3], c1, y[1] * s1);
}
}  // namespace gufo::models::qwen3_embedding::rrc
