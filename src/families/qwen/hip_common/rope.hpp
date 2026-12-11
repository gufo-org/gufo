#ifndef GUFO_MODELS_QWEN_VISION_ROPE_HPP_
#define GUFO_MODELS_QWEN_VISION_ROPE_HPP_
#include <cstdint>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
namespace gufo::models::qwen::vision {
struct DeviceRope {
  const std::int32_t* positions{
      nullptr};  ///< interleaved [physical token][T,H,W]
  std::uint32_t prefix_length{0};
  std::int32_t delta{0};
};

#if defined(__HIPCC__)
/// [11,11,10] interleaved mRoPE, shared by both Qwen3.8 language trunks.
/// Physical positions continue to index KV, SSM, PLE and causal masks.
__device__ inline float RopePosition(const DeviceRope* rope,
                                     std::uint32_t physical,
                                     std::uint32_t pair) {
  if (rope == nullptr)
    return static_cast<float>(physical);
  if (physical >= rope->prefix_length) {
    return static_cast<float>(static_cast<std::int64_t>(physical) +
                              rope->delta);
  }
  const auto axis = pair % 3 == 1 && pair < 33   ? 1
                    : pair % 3 == 2 && pair < 30 ? 2
                                                 : 0;
  return static_cast<float>(rope->positions[physical * 3 + axis]);
}

/// sincosf(x), bit for bit, without its lane-divergent branch.
///
/// The ROCm device library reduces |x| >= 2^17 on a separate path, so in a
/// wave whose lanes straddle that bound (rope pair 0 has frequency 1, the
/// others stay below) one lane runs alone under a partial execution mask. On
/// gfx1151 that lane now and then returned the right reduced angle with a
/// quadrant one off, a quarter turn of its rotary pair (#1756). Here every
/// lane evaluates both reductions and selects. The arithmetic follows ocml's
/// trigredsmall/trigredlarge/sincosred as the kernels compile them (hardware
/// FMA), with explicit FMAs so fast-math cannot regroup it.
__device__ __forceinline__ void RopeSinCos(float x, float* sine,
                                           float* cosine) {
#pragma clang fp reassociate(off) contract(off)
  const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, x);
  const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
  const float ax = __builtin_bit_cast(float, magnitude);
  const bool large = ax >= 0x1.0p+17F;

  // Small arguments: Cody-Waite with a three-part pi/2.
  const float fn = __builtin_rintf(ax * 0x1.45f306p-1F);
  const float small_r =
      __builtin_fmaf(fn, -0x1.846988p-48F,
                     __builtin_fmaf(fn, -0x1.4442d0p-24F,
                                    __builtin_fmaf(fn, -0x1.921fb4p+0F, ax)));
  const std::uint32_t small_quadrant =
      static_cast<std::uint32_t>(static_cast<std::int32_t>(fn)) & 3U;

  // Large arguments: Payne-Hanek against 224 bits of 2/pi. Lanes below the
  // bound compute it for a clamped exponent and discard the result.
  const std::uint32_t exponent = large ? (magnitude >> 23) - 127U : 17U;
  const std::uint64_t xm = (magnitude & 0x007FFFFFU) | 0x00800000U;
  constexpr std::uint32_t kTwoOverPi[7] = {
      0xFE5163ABU, 0x3C439041U, 0xDB629599U, 0xF534DDC0U,
      0xFC2757D1U, 0x4E441529U, 0xA2F9836EU};
  std::uint32_t p[8];
  std::uint64_t carry = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    carry += xm * kTwoOverPi[i];
    p[i] = static_cast<std::uint32_t>(carry);
    carry >>= 32;
  }
  p[7] = static_cast<std::uint32_t>(carry);
  // Bring the two low integer bits of |x| * 2/pi to the top of p[7].
  std::uint32_t shift = exponent + 7U;
  bool step = shift > 63U;
  p[7] = step ? p[5] : p[7];
  p[6] = step ? p[4] : p[6];
  p[5] = step ? p[3] : p[5];
  p[4] = step ? p[2] : p[4];
  p[3] = step ? p[1] : p[3];
  p[2] = step ? p[0] : p[2];
  shift -= step ? 64U : 0U;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    step = shift > 31U;
    p[7] = step ? p[6] : p[7];
    p[6] = step ? p[5] : p[6];
    p[5] = step ? p[4] : p[5];
    p[4] = step ? p[3] : p[4];
    p[3] = step ? p[2] : p[3];
    shift -= step ? 32U : 0U;
  }
  // (high:low) >> count, low word; count is taken modulo 32.
  const auto funnel = [](std::uint32_t high, std::uint32_t low,
                         std::uint32_t count) {
    count &= 31U;
    return count == 0U ? low : (low >> count) | (high << (32U - count));
  };
  const auto leading = [](std::uint32_t value) {
    return value == 0U ? 32U : static_cast<std::uint32_t>(__builtin_clz(value));
  };
  const std::uint32_t down = 32U - shift;
  const std::uint32_t shifted[3] = {funnel(p[5], p[4], down),
                                    funnel(p[6], p[5], down),
                                    funnel(p[7], p[6], down)};
  const bool whole = shift == 0U;
  p[5] = whole ? p[5] : shifted[0];
  p[6] = whole ? p[6] : shifted[1];
  p[7] = whole ? p[7] : shifted[2];
  const std::uint32_t top = p[7] >> 29;
  p[7] = funnel(p[7], p[6], 30U);
  p[6] = funnel(p[6], p[5], 30U);
  p[5] = funnel(p[5], p[4], 30U);
  // A fraction of at least one half becomes a negative one in the next
  // quadrant.
  const std::uint32_t flip = (top & 1U) != 0U ? 0xFFFFFFFFU : 0U;
  const std::uint32_t sign = flip & 0x80000000U;
  p[7] ^= flip;
  p[6] ^= flip;
  p[5] ^= flip;
  const std::uint32_t first = leading(p[7]) + 1U;
  p[7] = funnel(p[7], p[6], 32U - first);
  p[6] = funnel(p[6], p[5], 32U - first);
  const float q1 =
      __builtin_bit_cast(float, sign | ((127U - first) << 23) | (p[7] >> 9));
  p[7] = funnel(p[7], p[6], 9U);
  const std::uint32_t second = leading(p[7]) + 1U;
  p[7] = funnel(p[7], p[6], 32U - second);
  const float q0 = __builtin_bit_cast(
      float, sign | ((127U - (first + 23U + second)) << 23) | (p[7] >> 9));
  constexpr float kHalfPiHigh = 0x1.921fb4p+0F;
  constexpr float kHalfPiTail = 0x1.4442d0p-24F;
  const float rounded = q1 * kHalfPiHigh;
  const float tail =
      __builtin_fmaf(q0, kHalfPiHigh,
                     __builtin_fmaf(q1, kHalfPiTail,
                                    __builtin_fmaf(q1, kHalfPiHigh, -rounded)));
  const float large_r = rounded + tail;
  const std::uint32_t large_quadrant = ((top >> 1) + (top & 1U)) & 3U;

  const float r = large ? large_r : small_r;
  const std::uint32_t quadrant = large ? large_quadrant : small_quadrant;
  const float t = r * r;
  const float odd_series =
      t * __builtin_fmaf(t, __builtin_fmaf(t, -0x1.983304p-13F, 0x1.110388p-7F),
                         -0x1.55553ap-3F);
  const float s = __builtin_fmaf(r, odd_series, r);
  const float c = __builtin_fmaf(
      t,
      __builtin_fmaf(
          t,
          __builtin_fmaf(t,
                         __builtin_fmaf(t, 0x1.aea668p-16F, -0x1.6c9e76p-10F),
                         0x1.5557eep-5F),
          -0x1.000008p-1F),
      1.0F);
  const std::uint32_t turn = quadrant > 1U ? 0x80000000U : 0U;
  const bool swap = (quadrant & 1U) != 0U;
  const std::uint32_t s_bits = __builtin_bit_cast(std::uint32_t, s);
  const std::uint32_t c_bits = __builtin_bit_cast(std::uint32_t, c);
  *sine = __builtin_bit_cast(
      float, (swap ? c_bits : s_bits) ^ turn ^ (bits & 0x80000000U));
  *cosine =
      __builtin_bit_cast(float, (swap ? s_bits ^ 0x80000000U : c_bits) ^ turn);
}
#endif

}  // namespace gufo::models::qwen::vision
#endif
