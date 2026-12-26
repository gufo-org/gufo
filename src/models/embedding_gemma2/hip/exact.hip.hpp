#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_EXACT_HIP_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_EXACT_HIP_HPP_

// Float32 inputs of the audio encoder's products, as BF16 parts.

#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {

// A float32 number is the sum of three BF16 ones: the first has its upper eight
// significant bits, and the others have eight of the remaining 16 each. A
// packed matrix has all columns of the first part, then those of the others.
constexpr int kExactParts = 3;

// Splits off the upper eight significant bits, as the bits of a float32.
__device__ __forceinline__ unsigned SplitUpper(float& rest) {
  const unsigned upper = __float_as_uint(rest) & 0xffff0000U;
  rest -= __uint_as_float(upper);
  return upper;
}

// Eight adjacent columns, from `column` on.
__device__ __forceinline__ void StoreExact(std::uint16_t* parts, int rows,
                                           int row, int width, int column,
                                           Sums x) {
#pragma unroll
  for (int p = 0; p < kExactParts; ++p) {
    HalfFragment part;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float low = x[2 * i], high = x[2 * i + 1];
      part[i] = SplitUpper(low) >> 16U | SplitUpper(high);
      x[2 * i] = low;
      x[2 * i + 1] = high;
    }
    *reinterpret_cast<HalfFragment*>(
        parts + PackedIndex(PaddedRows(rows), row, p * width + column)) = part;
  }
}

// One column for each lane, in the order of the lanes from an even one on.
__device__ __forceinline__ void StoreExactLanes(std::uint16_t* parts, int rows,
                                                int row, int width, int column,
                                                float x) {
#pragma unroll
  for (int p = 0; p < kExactParts; ++p) {
    // Two lanes share a 32-bit store.
    const unsigned upper = SplitUpper(x);
    const unsigned next = __builtin_amdgcn_mov_dpp8(
        upper, 1 | 0 << 3 | 3 << 6 | 2 << 9 | 5 << 12 | 4 << 15 | 7 << 18 |
                   6 << 21);
    if (threadIdx.x % 2 == 0)
      *reinterpret_cast<unsigned*>(
          parts + PackedIndex(PaddedRows(rows), row, p * width + column)) =
          upper >> 16U | next;
  }
}

}  // namespace gufo::models::embedding_gemma2::hip
#endif
