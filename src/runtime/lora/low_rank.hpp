#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::hip {
/// Largest rank `LaunchLowRankAdd` accepts.
inline constexpr std::uint32_t kLowRankMaxRank = 64;

// Ranks reduced in one pass over the input row.
inline constexpr std::uint32_t kLowRankChunk = 4;

// Registration and dispatch agree on shapes that can use the matrix tile.
// Even a wide site below rank 16 can take the tile with F16 input.
inline constexpr bool TileShape(std::uint32_t in, std::uint32_t rank) {
  return rank > kLowRankChunk && in != 0 && in % 16 == 0;
}

// A short prefill tail still uses the matrix regime. Decode and verification
// use the small-row regime, including when several requests share a pass.
enum class LowRankRegime { SmallRows, Matrix };

/// One factor tensor in device memory, as IEEE half or float32; exactly one
/// pointer is set. The float32 kernels widen half values; the matrix tile
/// below takes them as half operands.
struct LowRankFactor {
  const __half* half{};
  const float* single{};
};

/// Adds a LoRA update beside a projection, for `rows` contiguous rows:
/// y[row][o] += multiplier * sum_k b[o][k] * (sum_i a[k][i] * x[row][i]),
/// with `a` as [rank][in] and `b` as [out][rank], in float32 arithmetic
/// except in the matrix tile.
/// Within a regime each row is bit-identical at any batch size. SmallRows
/// above kLowRankChunk needs device scratch of at least rows * rank floats,
/// reserved until both kernels complete on `stream`. Otherwise it is unused.
/// Matrix work above kLowRankChunk with both factors in half, `in` a nonzero
/// multiple of 16, |multiplier| in [2^-80, 2^24] and 16-byte aligned `x` and
/// `a` takes a row-tiled kernel with half operands and float32 accumulation,
/// unless FP32 input wider than 2048 has a rank below 16. F16 input enters it
/// as is; FP32 input and the rank vector are scaled by powers of two and
/// rounded to half. Its error bound holds for finite |x| < 2^64; beyond, a
/// row's results may be nonfinite. `tile_threads` (256, 512 or 1024; 0 picks
/// by width) sets its block size, which does not change the result. Requires
/// `in` to be a multiple of 4, 16-byte aligned `x` rows, `a` rows aligned to 16
/// bytes as float32 or 8 bytes as half, and 1 <= rank <= 64.
void LaunchLowRankAdd(const float* x, LowRankFactor a, LowRankFactor b,
                      float multiplier, float* y, std::uint32_t rows,
                      std::uint32_t in, std::uint32_t out, std::uint32_t rank,
                      LowRankRegime regime, std::span<float> scratch,
                      hipStream_t stream, std::uint32_t tile_threads = 0);

/// `LaunchLowRankAdd` reading IEEE half inputs `x` (rows 8-byte aligned).
void LaunchLowRankAddFp16(const void* x, LowRankFactor a, LowRankFactor b,
                          float multiplier, float* y, std::uint32_t rows,
                          std::uint32_t in, std::uint32_t out,
                          std::uint32_t rank, LowRankRegime regime,
                          std::span<float> scratch, hipStream_t stream,
                          std::uint32_t tile_threads = 0);

/// Each row selects its own expert's factor stack; a negative expert ID
/// (an inactive slot) leaves its row unchanged. Expert IDs, weights and
/// outputs are in original token/slot order. compact_to_pair, when non-null,
/// maps each FP16 input row to that order. A null weight leaves weighting to
/// the caller's combine. Both maps contain one entry per input row.
struct LowRankRoutes {
  const int* experts;
  const float* weights;
  const int* compact_to_pair;
};
void LaunchIndexedLowRankAdd(const float* x, LowRankFactor a, LowRankFactor b,
                             float multiplier, float* y, std::uint32_t rows,
                             std::uint32_t in, std::uint32_t out,
                             std::uint32_t rank, LowRankRoutes routes,
                             hipStream_t stream);
/// The indexed add with IEEE half inputs `x` and IEEE half output rows `y`:
/// each output is widened, updated in float32 and rounded back. Like the
/// float32 adds, a plan launches it once per selected term, so each term
/// rounds the row.
void LaunchIndexedLowRankAddFp16(const void* x, LowRankFactor a,
                                 LowRankFactor b, float multiplier, void* y,
                                 std::uint32_t rows, std::uint32_t in,
                                 std::uint32_t out, std::uint32_t rank,
                                 LowRankRoutes routes, hipStream_t stream);

/// Adds B times the selected vocabulary row of A to each unnormalized
/// embedding.
void LaunchEmbeddingLowRankAdd(const int* ids, LowRankFactor a, LowRankFactor b,
                               float multiplier, float* y, std::uint32_t rows,
                               std::uint32_t out, std::uint32_t rank,
                               hipStream_t stream);
// Adapted logits with any nonfinite entry invalidate the lease through the
// same checked token boundary as failed sampling.
void CheckLoraLogits(const float* logits, std::uint32_t* tokens,
                     std::size_t rows, std::size_t vocab, hipStream_t stream);

}  // namespace gufo::hip
