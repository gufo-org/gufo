// Building blocks of the vision encoder's matrix kernels, for wave32.
#pragma once

#include <hip/hip_runtime.h>

#include <utility>

namespace gufo::models::nemochonk::vision::ops {

// A 16x16 FP16 fragment takes 512 bytes: the first eight values of its sixteen
// rows, then the last eight, so that both 128-bit loads of a wave read whole
// cache lines. Fragments stay in 32-bit registers: loads and casts of 16-bit
// vectors cost extra register moves.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using Half = __attribute__((ext_vector_type(4))) unsigned;
using Sums = __attribute__((ext_vector_type(8))) float;
using Values = __attribute__((ext_vector_type(4))) float;
using Bytes = const __attribute__((address_space(1))) char*;

constexpr int kFragmentBytes = 512;

// Lane 2i + 16h gets row 8h + i of a fragment whose rows are loaded in this
// order. Matrix instructions leave the even rows of their first operand in the
// lower half of the wave and the odd ones in the upper half, so every lane then
// holds eight adjacent rows of a result.
constexpr __device__ __forceinline__ unsigned Swizzle(unsigned slot) {
  return ((slot & 1U) << 3U) | (slot >> 1U);
}

__device__ __forceinline__ Half LoadHalf(Bytes at) {
  return *(const __attribute__((address_space(1))) Half*)at;
}
__device__ __forceinline__ Fragment Join(Half low, Half high) {
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}
__device__ __forceinline__ Fragment LoadFragment(Bytes fragment,
                                                 unsigned offset) {
  return Join(LoadHalf(fragment + offset), LoadHalf(fragment + 256 + offset));
}

// Text for the register constraints of inline assembly.
struct RegisterText {
  char text[16]{};
  unsigned length = 0;
  constexpr const char* data() const { return text; }
  constexpr unsigned size() const { return length; }
};
constexpr RegisterText FragmentRegisters(int first, const char* prefix) {
  RegisterText r;
  const auto put = [&](char c) { r.text[r.length++] = c; };
  const auto number = [&](int n) {
    if (n >= 100)
      put(static_cast<char>('0' + n / 100));
    if (n >= 10)
      put(static_cast<char>('0' + n / 10 % 10));
    put(static_cast<char>('0' + n % 10));
  };
  while (*prefix != 0)
    put(*prefix++);
  put('{');
  put('v');
  put('[');
  number(first);
  put(':');
  number(first + 7);
  put(']');
  put('}');
  return r;
}

// c[row of a][row of b] += a * b, with the operands in the registers from A, B
// and C on. The instruction issues up to 19% faster if its operands start in
// different register banks (the number modulo four), which the register
// allocator does not see to.
//
// The compiler cannot see this instruction, so it adds no wait state for one
// that multiplies the sums of the product right before it: do not write that.
template<int A, int B, int C>
__device__ __forceinline__ void Product([[maybe_unused]] Fragment a,
                                        [[maybe_unused]] Fragment b,
                                        [[maybe_unused]] Sums& c) {
  static_assert(A % 4 != B % 4 && B % 4 != C % 4 && A % 4 != C % 4);
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
      : (FragmentRegisters(C, "+"))(c)
      : (FragmentRegisters(A, ""))(a), (FragmentRegisters(B, ""))(b));
#endif
}

// Calls f with the constants 0 to N - 1.
template<int N, class F>
__device__ __forceinline__ void Repeat(const F& f) {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

// Hides a value from the optimizer, which would otherwise fold 64-bit
// addresses in vector registers.
template<class T>
__device__ __forceinline__ void OpaqueVector([[maybe_unused]] T& x) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+v"(x));
#endif
}
template<class T>
__device__ __forceinline__ void OpaqueScalar([[maybe_unused]] T& x) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+s"(x));
#endif
}

// Keeps instructions in source order.
__device__ __forceinline__ void Barrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// __syncthreads() for shared memory only: it does not discard the L0 cache,
// from which waves in step get the same fragments.
__device__ __forceinline__ void SynchronizeShared() {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ unsigned Exchange(unsigned x) {
  return __builtin_amdgcn_permlanex16(0U, x, 0x76543210U, 0xfedcba98U, true,
                                      false);
}
__device__ __forceinline__ float Exchange(float x) {
  return __uint_as_float(Exchange(__float_as_uint(x)));
}

// Two products a * b rounded once to FP16, the first one in the low half.
__device__ __forceinline__ unsigned PackProducts(
    [[maybe_unused]] float low, [[maybe_unused]] float high,
    [[maybe_unused]] float factor) {
  unsigned packed = 0;
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)"
      : "=v"(packed)
      : "v"(low), "v"(factor));
  asm("v_fma_mixhi_f16 %0, %1, %2, neg(0)"
      : "+v"(packed)
      : "v"(high), "v"(factor));
#endif
  return packed;
}
__device__ __forceinline__ unsigned Pack([[maybe_unused]] float low,
                                         [[maybe_unused]] float high) {
  unsigned packed = 0;
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_fma_mixlo_f16 %0, %1, 1.0, neg(0)" : "=v"(packed) : "v"(low));
  asm("v_fma_mixhi_f16 %0, %1, 1.0, neg(0)" : "+v"(packed) : "v"(high));
#endif
  return packed;
}
// Rounds towards zero.
__device__ __forceinline__ unsigned PackDown([[maybe_unused]] float low,
                                             [[maybe_unused]] float high) {
  unsigned packed = 0;
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_cvt_pk_rtz_f16_f32 %0, %1, %2" : "=v"(packed) : "v"(low), "v"(high));
#endif
  return packed;
}
// sum + low + high, of two packed FP16 values.
__device__ __forceinline__ float AddHalves(float sum,
                                           [[maybe_unused]] unsigned packed) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_dot2_f32_f16 %0, %1, %2, %0"
      : "+v"(sum)
      : "v"(packed), "v"(0x3c003c00U));
#endif
  return sum;
}
__device__ __forceinline__ Half Pack(Sums x) {
  return {Pack(x[0], x[1]), Pack(x[2], x[3]), Pack(x[4], x[5]),
          Pack(x[6], x[7])};
}

}  // namespace gufo::models::nemochonk::vision::ops
