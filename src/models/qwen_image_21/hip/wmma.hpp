#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_WMMA_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_WMMA_HPP_

#include <hip/hip_runtime.h>

namespace gufo::models::qwen_image_21::hip {

// A packed 16x16 fragment is 512 bytes: the first eight values of its 16
// rows, then the last eight, so that each 128-bit load of a wave reads whole
// cache lines. Fragments stay in 32-bit registers: loads and casts of 16-bit
// vectors cost extra register moves.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using Accumulator = __attribute__((ext_vector_type(8))) float;
using Bytes = const __attribute__((address_space(1))) char*;

__device__ __forceinline__ Fragment Load(Bytes low, unsigned low_offset,
                                         Bytes high, unsigned high_offset) {
  using Half = __attribute__((ext_vector_type(4))) unsigned;
  using Source = const __attribute__((address_space(1))) Half*;
  const Half a = *reinterpret_cast<Source>(low + low_offset);
  const Half b = *reinterpret_cast<Source>(high + high_offset);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}

__device__ __forceinline__ Fragment Load(Bytes fragment, unsigned offset) {
  return Load(fragment, offset, fragment + 256, offset);
}

__device__ __forceinline__ Accumulator Bf16Product(Fragment a, Fragment b,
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
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xfedcba98U, false,
                                      false);
}

__device__ __forceinline__ float Exchange(float x) {
  return __uint_as_float(Exchange(__float_as_uint(x)));
}

// Lanes 0-15 hold the even entries of a 16-entry BF16 row and lanes 16-31 the
// odd ones, two per word. Returns the first or the last eight entries.
__device__ __forceinline__ uint4 HalfRow(const unsigned (&own)[4], int half) {
  const unsigned select = half ? 0x01000504U : 0x05040100U;
  unsigned row[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // The other half needs the words this half does not.
    const unsigned mine = own[half * 2 + i / 2];
    const unsigned other = Exchange(own[(1 - half) * 2 + i / 2]);
    row[i] = __builtin_amdgcn_perm(other, mine, select + (i % 2) * 0x02020202U);
  }
  return {row[0], row[1], row[2], row[3]};
}

}  // namespace gufo::models::qwen_image_21::hip

#endif  // GUFO_MODELS_QWEN_IMAGE_21_HIP_WMMA_HPP_
