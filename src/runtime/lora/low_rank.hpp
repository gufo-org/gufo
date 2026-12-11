#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip {
/// Largest rank `LaunchLowRankAdd` accepts.
inline constexpr std::uint32_t kLowRankMaxRank = 64;

/// Adds a LoRA update beside a projection, for `rows` contiguous rows:
/// y[row][o] += multiplier * sum_k b[o][k] * (sum_i a[k][i] * x[row][i]),
/// with `a` as [rank][in] and `b` as [out][rank]. Each row is reduced in a
/// fixed order that does not depend on `rows`, without atomics, so a row's
/// result is bit-identical whatever the batch. Requires `in` to be a multiple
/// of 4, 16-byte aligned `x` rows and `a` rows, and 1 <= rank <= 64.
void LaunchLowRankAdd(const float* x, const float* a, const float* b,
                      float multiplier, float* y, std::uint32_t rows,
                      std::uint32_t in, std::uint32_t out, std::uint32_t rank,
                      hipStream_t stream);

/// `LaunchLowRankAdd` reading IEEE half inputs `x` (rows 8-byte aligned).
void LaunchLowRankAddFp16(const void* x, const float* a, const float* b,
                          float multiplier, float* y, std::uint32_t rows,
                          std::uint32_t in, std::uint32_t out,
                          std::uint32_t rank, hipStream_t stream);

// Adapted logits with any nonfinite entry invalidate the lease through the
// same checked token boundary as failed sampling.
void CheckLoraLogits(const float* logits, std::uint32_t* tokens,
                     std::size_t rows, std::size_t vocab, hipStream_t stream);

}  // namespace gufo::hip
