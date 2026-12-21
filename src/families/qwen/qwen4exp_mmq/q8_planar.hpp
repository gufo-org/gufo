// The planar Q8_0 layout of the qwen4exp output head (qwen4exp_mmq.h,
// qwen4exp_mmq_q8_0p_convert): the same bytes as Q8_0, arranged so that a
// screen reads each code's upper nibble alone, in whole cache lines.
//
// Rows of `blocks` 34-byte Q8_0 blocks go in parts of PartRows(blocks)
// rows, the fewest whose 34 * blocks * rows bytes are whole 128-byte lines
// (the head starts on one), and parts in groups of Parts(blocks). A part
// holds, in its own bytes:
//   [rows][32 * blocks] each row's blocks in chunks of eight: a 128-byte
//                 line of their upper nibbles, then one of their lower
//                 nibbles. Block b's 16 bytes of each are four words; byte k
//                 of word m holds the nibble of code 4 m + k in its low half
//                 and that of code 16 + 4 m + k in its high half
//   [2 * blocks * rows] its share of the group's scales: those of blocks
//                 [p * s, (p + 1) * s) for part p, s = blocks / Parts, as
//                 [block][group row]
// Each scale is the block's F16 scale, bits 0..12; bits 13..15 (always zero
// in the converted heads: non-negative scales below 2^-7) hold the block's
// error code (kPlanarCodeNorm). A row streams like a Q8_0 row (rows of one
// part apart keep the Q8_0 rows' stride), a screen reads every other line,
// and a tile of a group's rows reads a block's scales from one line. A code
// byte is (upper << 4) | lower, two's complement, so every reader rebuilds
// the Q8_0 bytes and scale exactly and keeps its arithmetic.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwen4exp_q8p {

/// Block b's error code c bounds the Euclidean norm of its lower nibbles
/// minus 7.5 by kPlanarCodeNorm[c]: the codes are the smallest c whose
/// integer kPlanarCodeThreshold[c] (4 x the squared norm, quantiles of a
/// head's blocks) holds sum (2 lo - 15)^2. The norms are sqrt(T) / 2
/// rounded up.
inline constexpr int kPlanarCodeThreshold[8] = {2344, 2536, 2687, 2824,
                                                2960, 3111, 3320, 7200};
inline constexpr float kPlanarCodeNorm[8] = {
    24.2075f, 25.1795f, 25.9183f, 26.5707f,
    27.2030f, 27.8882f, 28.8098f, 42.4265f};

/// Rows per part: the fewest whose 34 * blocks * rows bytes are whole
/// 128-byte lines, 8 / gcd(blocks / 8, 8) for blocks a multiple of 8.
__host__ __device__ constexpr int PartRows(int blocks) {
  return (blocks / 8) % 8 == 0   ? 1
         : (blocks / 8) % 4 == 0 ? 2
         : (blocks / 8) % 2 == 0 ? 4
                                 : 8;
}

/// Parts per group: rows of a whole number of lines (a multiple of 64
/// blocks) spread 34 KiB groups' scales over their rows, a power of two
/// blocks per share; other rows keep a part's scales after its rows.
__host__ __device__ constexpr int Parts(int blocks) {
  return blocks % 64 == 0 ? 1024 / blocks : 1;
}

/// Rows per group.
__host__ __device__ constexpr int GroupRows(int blocks) {
  return PartRows(blocks) * Parts(blocks);
}

/// log2 of the blocks per part's scale share (blocks / Parts), or 8 for a
/// single part (every block in it).
__host__ __device__ constexpr int ShareShift(int blocks) {
  int shift = 0;
  while (Parts(blocks) > 1 && (1 << shift) < blocks / Parts(blocks))
    ++shift;
  return Parts(blocks) > 1 ? shift : 8;
}

/// Bytes from a group's start to row r's planes, and to block b's scale of
/// row r.
__host__ __device__ constexpr std::size_t PlaneOffset(int r, int blocks) {
  const int h = PartRows(blocks);
  return std::size_t{34} * blocks * h * (r / h) +
         std::size_t{32} * blocks * (r % h);
}
__host__ __device__ constexpr std::size_t ScaleOffset(int r, int b,
                                                      int blocks) {
  const int h = PartRows(blocks);
  const int g = GroupRows(blocks);
  const int shift = ShareShift(blocks);
  const int part = b >> shift;
  const int in = b & ((1 << shift) - 1);
  return std::size_t{34} * blocks * h * part + std::size_t{32} * blocks * h +
         2 * (static_cast<std::size_t>(in) * g + r);
}

/// One row's planes and scales: block b's at
/// scales[(b >> shift) * part + (b & mask) * stride].
struct Row {
  const std::uint8_t* chunks;
  const std::uint16_t* scales;
  int part;
  int stride;
  int shift;
};

__device__ __forceinline__ Row RowOf(const void* w, int row, int blocks) {
  const int g = GroupRows(blocks);
  const int r = row & (g - 1);
  const std::uint8_t* base = static_cast<const std::uint8_t*>(w) +
                             static_cast<std::size_t>(row - r) * blocks * 34;
  return {base + PlaneOffset(r, blocks),
          reinterpret_cast<const std::uint16_t*>(base + ScaleOffset(r, 0, blocks)),
          17 * blocks * PartRows(blocks), g, ShareShift(blocks)};
}

/// Block b's 16 bytes of upper and lower nibbles.
__device__ __forceinline__ const std::uint8_t* HiAt(const Row& row, int b) {
  return row.chunks + 256 * (b >> 3) + 16 * (b & 7);
}
__device__ __forceinline__ const std::uint8_t* LoAt(const Row& row, int b) {
  return HiAt(row, b) + 128;
}

__device__ __forceinline__ std::uint16_t ScaleBits(const Row& row, int b) {
  return row.scales[(b >> row.shift) * row.part +
                    (b & ((1 << row.shift) - 1)) * row.stride];
}

/// The block's Q8_0 scale.
__device__ __forceinline__ __half Scale(std::uint16_t bits) {
  return __ushort_as_half(static_cast<unsigned short>(bits & 0x1FFFu));
}

__device__ __forceinline__ int Code(std::uint16_t bits) { return bits >> 13; }

/// Bytes 4 i .. 4 i + 3 of a block's codes from its words m = i % 4 of the
/// two planes (`upper`: i >= 4).
__device__ __forceinline__ int Codes(std::uint32_t hi, std::uint32_t lo,
                                     bool upper) {
  return static_cast<int>(
      upper ? (hi & 0xF0F0F0F0u) | ((lo >> 4) & 0x0F0F0F0Fu)
            : ((hi & 0x0F0F0F0Fu) << 4) | (lo & 0x0F0F0F0Fu));
}

/// Ints i and i + 1 (i even) of block b's codes.
__device__ __forceinline__ void CodePair(const Row& row, int b, int i,
                                         int* v) {
  const int m = i & 3;
  const uint2 hi = *reinterpret_cast<const uint2*>(HiAt(row, b) + 4 * m);
  const uint2 lo = *reinterpret_cast<const uint2*>(LoAt(row, b) + 4 * m);
  v[0] = Codes(hi.x, lo.x, i >= 4);
  v[1] = Codes(hi.y, lo.y, i >= 4);
}

/// All eight ints of block b's codes.
__device__ __forceinline__ void CodeBlock(const Row& row, int b, int* v) {
  const uint4 hi = *reinterpret_cast<const uint4*>(HiAt(row, b));
  const uint4 lo = *reinterpret_cast<const uint4*>(LoAt(row, b));
  const std::uint32_t h[4] = {hi.x, hi.y, hi.z, hi.w};
  const std::uint32_t l[4] = {lo.x, lo.y, lo.z, lo.w};
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    v[m] = Codes(h[m], l[m], false);
    v[4 + m] = Codes(h[m], l[m], true);
  }
}

/// Code j (0..31) of block b, as a signed byte.
__device__ __forceinline__ int CodeByte(const Row& row, int b, int j) {
  const int at = 4 * ((j % 16) / 4) + j % 4;
  const unsigned hi = HiAt(row, b)[at];
  const unsigned lo = LoAt(row, b)[at];
  const unsigned byte =
      j < 16 ? ((hi & 0x0Fu) << 4) | (lo & 0x0Fu) : (hi & 0xF0u) | (lo >> 4);
  return static_cast<int>(static_cast<std::int8_t>(byte));
}

}  // namespace qwen4exp_q8p
