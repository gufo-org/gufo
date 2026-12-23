#ifndef GUFO_MODELS_MINIMAX_H3_WMMA_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_WMMA_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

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
