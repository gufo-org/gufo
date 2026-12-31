#ifndef DS41_DITHER_HPP_
#define DS41_DITHER_HPP_

/* The fixed dither of the sketches that bound a product: a number in [0, 1)
 * for each column, which depends on neither weights nor inputs. */

#include <hip/hip_runtime.h>

#include <cstdint>

/* Column j's dither bits (MurmurHash3's finalizer). */
__device__ __forceinline__ uint32_t ds41_dither_bits(uint32_t column) {
  uint32_t h = (column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h;
}
/* The upper half of the bits, for the weights. */
__device__ __forceinline__ float ds41_weight_dither(uint32_t column) {
  return ((float)(ds41_dither_bits(column) >> 16) + 0.5f) * 0x1p-16f;
}
/* The lower half, for the inputs. */
__device__ __forceinline__ float ds41_input_dither(uint32_t column) {
  return ((float)(ds41_dither_bits(column) & 0xFFFFu) + 0.5f) * 0x1p-16f;
}

#endif  // DS41_DITHER_HPP_
