/* MXFP4 rows whose blocks share their exponents' high bits
 * (DS41_V41_MXFP4_ROWS).
 *
 * An MXFP4 block is an exponent byte and 16 bytes of codes for 32 values. The
 * exponents of a row lie close together, so a row keeps its codes first, 16
 * bytes a block in the blocks' order, and then a word or two for each of eight
 * tasks: task t takes the blocks 8 b + t, and bits 3 b to 3 b + 2 of its words
 * are the exponent of that block above the row's lowest. The top four bits of
 * the last word are that lowest exponent less kLowest. The codes stay as they
 * are, so the values are those of the MXFP4 row, bit for bit;
 * ds41_v41_pack_mxfp4 checks every row. */
#ifndef DS41_MXFP4_ROWS_HPP_
#define DS41_MXFP4_ROWS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

namespace ds41_mxfp4_rows {

constexpr uint32_t kLowest = 112;  // see ds41_v41_mxfp4_row_fits

/* Codes of a row of `blocks` times 256 values, and the words of each task. */
__host__ __device__ constexpr uint32_t CodeBytes(uint32_t blocks) {
  return 128 * blocks;
}
__host__ __device__ constexpr uint32_t TaskWords(uint32_t blocks) {
  return blocks > DS41_V41_MXFP4_ROWS_K / 256 ? 0 : blocks > 9 ? 2 : 1;
}
__host__ __device__ constexpr uint32_t RowBytes(uint32_t blocks) {
  return CodeBytes(blocks) + 32 * TaskWords(blocks);
}
static_assert(RowBytes(9) == DS41_V41_MXFP4_ROW_BYTES(2304) &&
              RowBytes(20) == DS41_V41_MXFP4_ROW_BYTES(5120));

/* A task's exponents, from its words (a single word twice). */
struct Exponents {
  uint32_t low, high, base;

  Exponents() = default;
  __device__ __forceinline__ Exponents(uint32_t first, uint32_t last)
      : low(first), high(last), base(kLowest + (last >> 28)) {}

  /* Of block 8 b + t; Above is what it exceeds the row's lowest by. */
  __device__ __forceinline__ uint32_t Above(uint32_t b) const {
    const uint64_t fields = (uint64_t)high << 32 | low;
    return (uint32_t)(fields >> (3 * b)) & 7u;
  }
  __device__ __forceinline__ uint32_t At(uint32_t b) const {
    return base + Above(b);
  }
};

/* Task t's exponents of the row at `row`. */
__device__ __forceinline__ Exponents Load(const uint8_t* row, uint32_t blocks,
                                          uint32_t t) {
  const auto* words =
      reinterpret_cast<const uint32_t*>(row + CodeBytes(blocks));
  if (blocks > 9) {
    const uint2 v = reinterpret_cast<const uint2*>(words)[t];
    return {v.x, v.y};
  }
  const uint32_t v = words[t];
  return {v, v};
}

}  // namespace ds41_mxfp4_rows

#endif  // DS41_MXFP4_ROWS_HPP_
