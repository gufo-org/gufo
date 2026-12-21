// Device reads of MXFP4 experts in their GGUF layout, as streamed experts
// arrive in the cache (gufo/ext/experimental/expert_stream.hpp): an expert is
// its rows back to back, a row its 32-value blocks, a block 17 bytes (the
// E8M0 exponent, then the 16 nibble bytes). HIP sources only.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::hipk {

inline constexpr int kMxfp4RawBlock = 17;

/// Chunk c (blocks 4 c .. 4 c + 3) of row `row` of a raw expert with `kb`
/// blocks a row. Its 68 bytes start at a multiple of 4 when the expert does,
/// and the reads below stay within them.
__device__ __forceinline__ const std::uint8_t* RawMxfp4Chunk(
    const std::uint8_t* expert, int row, int c, int kb) {
  return expert + (static_cast<std::size_t>(row) * kb + 4 * c) * kMxfp4RawBlock;
}

/// The 16 nibble bytes of block bb (0..3) of a chunk, as one uint4 (the
/// repacked layout's qs words).
template<int bb>
__device__ __forceinline__ uint4 RawMxfp4Q(const std::uint8_t* chunk) {
  constexpr int kByte = kMxfp4RawBlock * bb + 1, kShift = kByte % 4;
  const auto* p = reinterpret_cast<const std::uint32_t*>(chunk) + kByte / 4;
  if constexpr (kShift == 0) {
    return uint4{p[0], p[1], p[2], p[3]};
  } else {
    const std::uint32_t d0 = p[0], d1 = p[1], d2 = p[2], d3 = p[3], d4 = p[4];
    return uint4{__builtin_amdgcn_alignbyte(d1, d0, kShift),
                 __builtin_amdgcn_alignbyte(d2, d1, kShift),
                 __builtin_amdgcn_alignbyte(d3, d2, kShift),
                 __builtin_amdgcn_alignbyte(d4, d3, kShift)};
  }
}
/// Run-time bb (unrolled loops make it a constant).
__device__ __forceinline__ uint4 RawMxfp4Q(const std::uint8_t* chunk, int bb) {
  switch (bb) {
    case 0:
      return RawMxfp4Q<0>(chunk);
    case 1:
      return RawMxfp4Q<1>(chunk);
    case 2:
      return RawMxfp4Q<2>(chunk);
    default:
      return RawMxfp4Q<3>(chunk);
  }
}

/// The chunk's four exponents, block j in byte j (bytes 0, 17, 34, 51).
__device__ __forceinline__ unsigned RawMxfp4E(const std::uint8_t* chunk) {
  const auto* p = reinterpret_cast<const std::uint32_t*>(chunk);
  return (p[0] & 0xFFu) | (p[4] & 0xFF00u) | (p[8] & 0xFF0000u) |
         (p[12] & 0xFF000000u);
}

}  // namespace gufo::models::nemochonk::hipk
