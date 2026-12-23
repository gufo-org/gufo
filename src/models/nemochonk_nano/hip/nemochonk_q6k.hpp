// Self-contained Q6_K (256-value superblock, 16-value sub-scale) device
// helpers for NemoChonk Nano. Keeps nemochonk_nano independent of src/families.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// Raw GGML block_q6_K size in bytes: ql[128] + qh[64] + scales[16] + d(f16).
inline constexpr std::size_t kQ6BlockBytes = 210;

/// Carry-free 2-op SWAR unpack of four packed 6-bit weights from one dword of
/// `ql` and one dword of `qh` into four signed int8 bytes in [-32, 31].
__device__ __forceinline__ std::uint32_t Q6Unpack4(std::uint32_t ql_w,
                                                   std::uint32_t qh_w,
                                                   int ql_shift, int qh_shift) {
  const std::uint32_t lo = (ql_w >> ql_shift) & 0x0F0F0F0Fu;
  const std::uint32_t hi = (qh_w >> qh_shift) & 0x03030303u;
  const std::uint32_t q = lo | (hi << 4);
  // Each byte is in [0, 63]: +0x60 lands in [0x60, 0x9F] without cross-byte
  // carry, and ^0x80 maps [0..63] to two's-complement int8 [-32..31].
  return (q + 0x60606060u) ^ 0x80808080u;
}

/// Unpack 16 consecutive Q6_K weights (one 16-element sub-block) from 16-byte
/// `ql` and `qh` loads into 16 signed int8 bytes packed in an int4.
__device__ __forceinline__ int4 Q6Unpack16(uint4 ql4, uint4 qh4, int ql_shift,
                                           int qh_shift) {
  return make_int4(
      static_cast<int>(Q6Unpack4(ql4.x, qh4.x, ql_shift, qh_shift)),
      static_cast<int>(Q6Unpack4(ql4.y, qh4.y, ql_shift, qh_shift)),
      static_cast<int>(Q6Unpack4(ql4.z, qh4.z, ql_shift, qh_shift)),
      static_cast<int>(Q6Unpack4(ql4.w, qh4.w, ql_shift, qh_shift)));
}

/// Byte offset of the 16-byte `ql` slice for element offset `off` (off % 16 ==
/// 0).
__host__ __device__ __forceinline__ int Q6QlOffset16(int off) {
  const int sb = off >> 8;
  const int half = (off >> 7) & 1;
  const int r = (off >> 5) & 3;
  const int sub16 = (off >> 4) & 1;
  return sb * 128 + half * 64 + (r & 1) * 32 + sub16 * 16;
}

/// Byte offset of the 16-byte `qh` slice for element offset `off` (off % 16 ==
/// 0).
__host__ __device__ __forceinline__ int Q6QhOffset16(int off) {
  const int sb = off >> 8;
  const int half = (off >> 7) & 1;
  const int sub16 = (off >> 4) & 1;
  return sb * 64 + half * 32 + sub16 * 16;
}

/// Bit shift into `ql` (0 or 4) for element offset `off`.
__host__ __device__ __forceinline__ int Q6QlShift(int off) {
  return 4 * (((off >> 5) & 3) >> 1);
}

/// Bit shift into `qh` (0, 2, 4, or 6) for element offset `off`.
__host__ __device__ __forceinline__ int Q6QhShift(int off) {
  return 2 * ((off >> 5) & 3);
}

/// Dequantize one Q6_K weight at column `col` of a repacked row.
__device__ __forceinline__ float Q6DequantElement(
    const std::uint8_t* __restrict__ ql_row,
    const std::uint8_t* __restrict__ qh_row,
    const std::int8_t* __restrict__ scales_row,
    const __half* __restrict__ d_row, int col) {
  const int sb = col >> 8;
  const int idx = col & 255;
  const int half = idx >> 7;
  const int r = (idx >> 5) & 3;
  const int l = idx & 31;
  const std::uint32_t ql_b = ql_row[sb * 128 + half * 64 + (r & 1) * 32 + l];
  const std::uint32_t qh_b = qh_row[sb * 64 + half * 32 + l];
  const std::uint32_t lo = (ql_b >> (4 * (r >> 1))) & 0x0Fu;
  const std::uint32_t hi = (qh_b >> (2 * r)) & 0x03u;
  const int q = static_cast<int>(lo | (hi << 4)) - 32;
  const float sc =
      __half2float(d_row[sb]) * static_cast<float>(scales_row[col >> 4]);
  return sc * static_cast<float>(q);
}

}  // namespace gufo::models::nemochonk::hipk
