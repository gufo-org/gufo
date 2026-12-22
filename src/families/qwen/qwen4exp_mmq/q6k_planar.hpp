// The planar Q6_K layout of a 2048-wide qwen4exp output head (qwen4exp_mmq.h,
// qwen4exp_mmq_q6_Kp_convert): the same bytes as Q6_K, arranged so that a
// screen reads each code's upper four bits alone, in whole cache lines.
//
// Eight rows of eight 210-byte superblocks are 13440 bytes, 105 lines (the
// head starts on one):
//   [8][1024] each row's upper bits: 32 bytes per chunk of 64 values, byte j
//             holding value j's in its low half and value 32 + j's in its
//             high half
//   [8][144]  each row's scales: the 128 int8 sub-block scales in value
//             order, then the 8 superblocks' F16 scales
//   [8][512]  each row's lower two bits: 16 bytes per chunk, byte j holding
//             values 16 s + j's at bits 2 s
// A lane of a one-wave row reader takes one chunk, four sub-blocks of 16
// values. A code is (upper << 2) | lower, so every reader rebuilds the Q6_K
// codes and scales exactly and keeps its arithmetic.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwen4exp_q6p {

constexpr int kCols = 2048;
constexpr int kGroupRows = 8;
constexpr int kSubs = kCols / 16;  // sub-blocks, one scale each
constexpr int kHiBytes = kCols / 2;
constexpr int kScaleBytes = 144;
constexpr int kLoBytes = kCols / 4;
constexpr int kRowBytes = kHiBytes + kScaleBytes + kLoBytes;
static_assert(kRowBytes == kCols / 256 * 210 &&
              kRowBytes * kGroupRows % 128 == 0);

/// One row's planes and scales.
struct Row {
  const std::uint8_t* hi;
  const std::uint8_t* scales;
  const std::uint8_t* lo;
};

__device__ __forceinline__ Row RowOf(const void* w, int row) {
  const int r = row % kGroupRows;
  const auto* base = static_cast<const std::uint8_t*>(w) +
                     static_cast<std::size_t>(row - r) * kRowBytes;
  return {base + kHiBytes * r, base + kGroupRows * kHiBytes + kScaleBytes * r,
          base + kGroupRows * (kHiBytes + kScaleBytes) + kLoBytes * r};
}

/// The upper-bit words of chunk `c`: sub-block s's four at word 4 (s % 2),
/// shifted by 4 (s / 2).
__device__ __forceinline__ const uint4* HiAt(const Row& row, int c) {
  return reinterpret_cast<const uint4*>(row.hi + 32 * c);
}
/// The lower-bit words of chunk `c`: sub-block s's shifted by 2 s.
__device__ __forceinline__ const uint4* LoAt(const Row& row, int c) {
  return reinterpret_cast<const uint4*>(row.lo + 16 * c);
}
/// Chunk `c`'s four int8 scales, sub-block s's in byte s.
__device__ __forceinline__ std::uint32_t Scales4(const Row& row, int c) {
  return reinterpret_cast<const std::uint32_t*>(row.scales)[c];
}
/// The F16 scale of chunk `c`'s superblock.
__device__ __forceinline__ float BlockScale(const Row& row, int c) {
  return __half2float(
      reinterpret_cast<const __half*>(row.scales + kSubs)[c / 4]);
}
__device__ __forceinline__ float SubScale(float d, std::uint32_t scales4,
                                          int s) {
  return d * static_cast<float>(static_cast<std::int8_t>(scales4 >> (8 * s)));
}

/// Four signed codes of sub-block s from its upper and lower words: q + 96
/// stays in [96, 159], so no byte carries, and flipping each sign bit then
/// gives q - 32.
template<class T>
__device__ __forceinline__ T Codes(T hi, T lo, int s) {
  const T q = (((hi >> (4 * (s / 2))) & 0x0F0F0F0Fu) << 2) |
              ((lo >> (2 * s)) & 0x03030303u);
  return (q + 0x60606060u) ^ 0x80808080u;
}

/// Value `i` of a row, formed as a stored row's: d * scale * (code - 32).
__device__ __forceinline__ float Value(const Row& row, int i) {
  const int c = i / 64;
  const int j = i % 64;
  const int hi = (row.hi[32 * c + j % 32] >> (4 * (j / 32))) & 15;
  const int lo = (row.lo[16 * c + j % 16] >> (2 * (j / 16))) & 3;
  return BlockScale(row, c) *
         static_cast<float>(static_cast<std::int8_t>(row.scales[i / 16])) *
         static_cast<float>(((hi << 2) | lo) - 32);
}

}  // namespace qwen4exp_q6p
