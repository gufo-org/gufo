#ifndef GUFO_MODELS_MINIMAX_H3_WMMA_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_WMMA_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace gufo::minimax_h3::dit_ops {

// A packed 16x16 BF16 fragment is 512 bytes: the first eight values of its 16
// rows, then the last eight, so that both 128-bit loads of a wave read whole
// cache lines. Fragments stay in 32-bit registers: loads and casts of 16-bit
// vectors cost extra register moves.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using Accumulator = __attribute__((ext_vector_type(8))) float;
using Bytes = const __attribute__((address_space(1))) char*;

constexpr int kFragmentBytes = 512;

__device__ __forceinline__ Fragment LoadFragment(Bytes fragment,
                                                 unsigned offset) {
  using Half = __attribute__((ext_vector_type(4))) unsigned;
  using Source = const __attribute__((address_space(1))) Half*;
  const Half low = *(Source)(fragment + offset);
  const Half high = *(Source)(fragment + 256 + offset);
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}

// c[row of a][row of b] += a * b for row lane % 16 of b; lanes 0-15 hold the
// even rows of a and lanes 16-31 the odd ones.
__device__ __forceinline__ Accumulator Product(Fragment a, Fragment b,
                                               Accumulator c) {
  using Matrix = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((Matrix)a, (Matrix)b, c);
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

// Product with its operands in the registers from A, B and C on. A matrix
// instruction whose three operands start in different register banks (the
// number modulo four) issues up to 19% faster than one whose operands share
// a bank, which is what the register allocator tends to produce.
//
// The compiler cannot see this instruction, so it adds no wait state for one
// that multiplies the sums of the product right before it: do not write that.
template<int A, int B, int C>
__device__ __forceinline__ void PinnedProduct([[maybe_unused]] Fragment a,
                                              [[maybe_unused]] Fragment b,
                                              [[maybe_unused]] Accumulator& c) {
  static_assert(A % 4 != B % 4 && B % 4 != C % 4 && A % 4 != C % 4);
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
      : (FragmentRegisters(C, "+"))(c)
      : (FragmentRegisters(A, ""))(a), (FragmentRegisters(B, ""))(b));
#endif
}

// The same on top of sums that stay in the registers from Start on.
template<int A, int B, int Start, int C>
__device__ __forceinline__ void PinnedProduct(
    [[maybe_unused]] Fragment a, [[maybe_unused]] Fragment b,
    [[maybe_unused]] Accumulator start, [[maybe_unused]] Accumulator& c) {
  static_assert(A % 4 != B % 4 && B % 4 != Start % 4 && A % 4 != Start % 4);
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %3"
      : (FragmentRegisters(C, "=&"))(c)
      : (FragmentRegisters(A, ""))(a), (FragmentRegisters(B, ""))(b),
        (FragmentRegisters(Start, ""))(start));
#endif
}

// Calls f with the constants 0 to N - 1.
template<int N, class F>
__device__ __forceinline__ void Repeat(const F& f) {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

// A wave with a higher priority (0 to 3) issues first. Waves about to meet at a
// barrier raise theirs, so that their group does not wait for one that queues
// behind the long matrix instructions of other groups.
template<int Level>
__device__ __forceinline__ void SetPriority() {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("s_setprio %0" : : "n"(Level));
#endif
}

// A barrier that orders only LDS: __syncthreads would also invalidate the
// first-level cache that the waves of a group share.
__device__ __forceinline__ void LocalBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Orders what the lanes of one wave exchange through LDS. The compiler sees one
// lane, which never reads its own slot, and would move the load up.
__device__ __forceinline__ void LaneBarrier() {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : : : "memory");
#endif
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

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ unsigned Exchange(unsigned x) {
  return __builtin_amdgcn_permlanex16(0U, x, 0x76543210U, 0xfedcba98U, false,
                                      false);
}
__device__ __forceinline__ float Exchange(float x) {
  return __uint_as_float(Exchange(__float_as_uint(x)));
}

// Lanes 0-15 hold the even values of a row of sixteen and lanes 16-31 the odd
// ones, two per word. Returns the first or the last eight values of the row.
__device__ __forceinline__ uint4 HalfRow(const unsigned (&own)[4], int half) {
  const unsigned select = half ? 0x01000504U : 0x05040100U;
  unsigned row[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // The other half of the wave needs the words that this one does not.
    const unsigned mine = own[half * 2 + i / 2];
    const unsigned other = Exchange(own[(1 - half) * 2 + i / 2]);
    row[i] = __builtin_amdgcn_perm(other, mine, select + i % 2 * 0x02020202U);
  }
  return {row[0], row[1], row[2], row[3]};
}

// Two finite values rounded to BF16, the first one in the low half.
__device__ __forceinline__ unsigned PackBf16(float low, float high) {
  const unsigned a = __float_as_uint(low), b = __float_as_uint(high);
  return __builtin_amdgcn_perm(b + 0x7fffU + ((b >> 16U) & 1U),
                               a + 0x7fffU + ((a >> 16U) & 1U), 0x07060302U);
}

}  // namespace gufo::minimax_h3::dit_ops

#endif  // GUFO_MODELS_MINIMAX_H3_WMMA_HIP_HPP_
