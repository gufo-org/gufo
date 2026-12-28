/* Q8_0 blocks quantized from FP8 weights, in 28 bytes instead of 34
 * (DS41_V41_Q8_LEVELS).
 *
 * A Q8_0 value is round(127 v / max) for the block's largest magnitude max.
 * FP8 (E4M3) weights have a 3-bit mantissa, so v and max differ by one of few
 * ratios and at most 41 of the 128 magnitudes occur in a block. A value is
 * kept as its FP8 level L counted from a block-relative zero, 0 to 47: the
 * minifloat L * 2^-17 is the half with the bits L << 7. The block keeps max as
 * a power of two and its mantissa, from which the Q8_0 scale follows, so the
 * decoded floats are those of the Q8_0 block, bit for bit; ds41_v41_pack_q8_0
 * checks every block and leaves a matrix alone that has any other.
 *
 * Seven words hold 32 values. Values p and p + 16 share a register in decoding
 * and sit 16 bits apart in every word:
 *   0-3  the low four bits of L of values p = 4 word + (0 .. 3)
 *   4    the signs, bit p
 *   5-6  the high part of L, a trit: five to a byte as a fraction of 256, the
 *        first digit on top. Bytes 0 and 2 of word 5 hold p = 0 .. 4, its bytes
 *        1 and 3 p = 5, 6, 7, 13, 14, bytes 0 and 2 of word 6 p = 8 .. 12;
 *        bits 8-9 and 24-25 of word 6 are the digits of p = 15 themselves
 *   6    bits 10-12 the mantissa of max, bits 26-30 its exponent + 16 */
#ifndef DS41_Q8_LEVELS_HPP_
#define DS41_Q8_LEVELS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

namespace ds41_q8_levels {

typedef _Float16 half2 __attribute__((ext_vector_type(2)));

constexpr int kLevels = 48;
constexpr uint32_t kBlockBytes = DS41_V41_Q8_LEVELS_BLOCK_BYTES;
constexpr uint32_t kTritByte = 0x07F807F8u;  // a byte of trits, from bit 3
constexpr uint32_t kTritDigit = 0x18001800u;

/* Bytes from one row of k values to the next. Kernels read many rows side by
 * side, and rows a multiple of 512 bytes apart share few DRAM channels: with
 * attn_output_b's 7168 bytes a batch of 64 tokens took twice as long as with a
 * gap of 32 bytes after each row (gaps up to 256 bytes were no faster). */
__host__ __device__ constexpr uint32_t RowBytes(uint32_t k) {
  constexpr uint32_t kGap = 32;
  const uint32_t bytes = k / 32 * kBlockBytes;
  return bytes % 512 == 0 ? bytes + kGap : bytes;
}

/* What a block's values share. */
struct Scale {
  half2 factor;   // of the minifloat, for half the Q8_0 value
  uint32_t low;   // ORed into the minifloat
  _Float16 half;  // the Q8_0 scale
};

/* The exponent and mantissa of the block's largest value: exponent + 16 above
 * the three mantissa bits. */
__device__ __forceinline__ uint32_t MaxCode(uint32_t word6) {
  return ((word6 >> 10) & 7u) | ((word6 >> 23) & 0xF8u);
}

__device__ __forceinline__ Scale ScaleOf(uint32_t code) {
  /* 127 * 65536 / max as halves for the mantissas 8 to 15, rounded so that
   * with `low` every level lands on its Q8_0 value (exhaustively checked by
   * ds41_q8_levels_test). */
  constexpr uint64_t kFactors[2] = {0x79C57A5A7B0F7BF0ull,
                                    0x783B788978E2794Bull};
  const uint32_t mantissa = code & 7u;
  const auto factor = static_cast<uint32_t>(
      (mantissa & 4 ? kFactors[1] : kFactors[0]) >> (16 * (mantissa & 3)) &
      0xFFFFu);
  const float max = __uint_as_float((code << 20) + (111u << 23));
  return {__builtin_bit_cast(half2, factor | factor << 16),
          mantissa >= 5 ? 0x00010001u : 0u,
          static_cast<_Float16>(max * (1.0f / 127.0f))};
}

/* 768 + q / 2 for the pair of minifloats in `bits`: the sum's unit in the last
 * place is a half, so the addition rounds q to a whole number. */
__device__ __forceinline__ half2 Round(uint32_t bits, const Scale& s) {
#pragma clang fp reassociate(off)
  const half2 magic = {static_cast<_Float16>(768.0f),
                       static_cast<_Float16>(768.0f)};
  return __builtin_elementwise_fma(__builtin_bit_cast(half2, bits | s.low),
                                   s.factor, magic);
}

/* The minifloat bits of pair p but for its trit: `low` is word p / 4. */
__device__ __forceinline__ uint32_t LowBits(uint32_t low, uint32_t signs,
                                            int p) {
  const int left = 7 - 4 * (p & 3);
  return ((left >= 0 ? low << (left & 31) : low >> (-left & 31)) &
          0x07800780u) |
         ((signs << (15 - p)) & 0x80008000u);
}

/* The next digit of two bytes of trits, in place for the minifloat. */
__device__ __forceinline__ uint32_t NextTrit(uint32_t* rest) {
  const uint32_t v = *rest + (*rest << 1);
  *rest = v & kTritByte;
  return v & kTritDigit;
}

/* 768 + q / 2 of all 32 values, pair p in out[p]. */
__device__ __forceinline__ Scale Decode(const uint32_t (&r)[7],
                                        half2 (&out)[16]) {
  const Scale s = ScaleOf(MaxCode(r[6]));
  uint32_t first = (r[5] << 3) & kTritByte, second = (r[6] << 3) & kTritByte,
           shared = (r[5] >> 5) & kTritByte;
#pragma unroll
  for (int p = 0; p < 16; ++p) {
    const int in = p & 7;
    const uint32_t trit = p == 15   ? (r[6] << 3) & kTritDigit
                          : in >= 5 ? NextTrit(&shared)
                                    : NextTrit(p < 8 ? &first : &second);
    out[p] = Round(LowBits(r[p >> 2], r[4], p) | trit, s);
  }
  return s;
}

}  // namespace ds41_q8_levels

#endif  // DS41_Q8_LEVELS_HPP_
