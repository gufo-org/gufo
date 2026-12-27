// rr_rope.hpp: qk-norm + RoPE of one 128-dim head, shared by the fused qkv
// epilogue (rr_gemm.hpp) and the trimmed last layer's K preparation
// (rr_kvprep.hpp), so both produce the same bits by construction (one written
// form, not two compiled separately).
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
namespace gufo::models::qwen3_reranker::rrc {
__device__ __forceinline__ float Bf2F(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}
// The value of lane ^ O (O = 1, 2, 4, 8, 16), with every lane active: one
// instruction, where __shfl_xor takes four and goes through the LDS unit.
template<int O>
__device__ __forceinline__ float LanePeer(float v) {
  const uint32_t u = __float_as_uint(v);
  if constexpr (O == 16) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(
        0U, u, 0x76543210u, 0xfedcba98u, true, false));
  } else {
    constexpr auto kSelect = [](uint32_t first) {
      uint32_t sel = 0;
      for (uint32_t i = 0; i < 8; ++i)
        sel |= ((first + i) ^ O) << (4 * i);
      return sel;
    };
    constexpr uint32_t kLow = kSelect(0), kHigh = kSelect(8);
    return __uint_as_float(
        __builtin_amdgcn_permlane16(0U, u, kLow, kHigh, true, false));
  }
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
  ss += LanePeer<16>(ss);
  ss += LanePeer<8>(ss);
  ss += LanePeer<4>(ss);
  ss += LanePeer<2>(ss);
  ss += LanePeer<1>(ss);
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
  // One range reduction per angle; the bits are those of sinf and cosf.
  float c0, s0, c1, s1;
  sincosf(a0, &s0, &c0);
  sincosf(a1, &s1, &c1);
  // Explicit fused multiply-adds, so the result does not depend on how a
  // compiler contracts a * b - c * d in either kernel.
  x[0] = fmaf(y[0], c0, -(y[2] * s0));
  x[2] = fmaf(y[2], c0, y[0] * s0);
  x[1] = fmaf(y[1], c1, -(y[3] * s1));
  x[3] = fmaf(y[3], c1, y[1] * s1);
}
}  // namespace gufo::models::qwen3_reranker::rrc
