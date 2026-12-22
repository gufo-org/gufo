// What the output head screens share (head_screen.hip.cpp over a planar
// Q8_0 head, q6k_head_screen.hip.cpp over a planar Q6_K one): the scratch
// words, the nomination order and the threshold launch.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwen4exp_screen {

constexpr int kMaxTokens = 8;
/// Shards of the screen blocks: each nominates its best screened row, whose
/// exact logit is a threshold candidate.
constexpr int kShards = 256;
constexpr int kMaxTop = 64;

/// Device words of the screen scratch: each shard's best row per token
/// (zero between launches: the nominee kernel takes and clears them), its
/// exact logit, and each token's threshold.
struct Scratch {
  unsigned long long best[kMaxTokens][kShards];
  float exact[kMaxTokens][kShards];
  float threshold[kMaxTokens];
};

/// Order-preserving unsigned image of a float: a larger float, a larger
/// word, and every float above 0 (the empty word).
__device__ __forceinline__ std::uint32_t Order(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

/// The nomination word of a row: screen order, then the lowest row.
__device__ __forceinline__ unsigned long long Nomination(float v, int row) {
  return (static_cast<unsigned long long>(Order(v)) << 32) |
         (0xFFFFFFFFu - static_cast<std::uint32_t>(row));
}
__device__ __forceinline__ int NominatedRow(unsigned long long key) {
  return static_cast<int>(0xFFFFFFFFu - static_cast<std::uint32_t>(key));
}

/// Bit `row` of a row mask (none without one).
__device__ __forceinline__ bool InMask(const unsigned* __restrict__ mask,
                                       int row) {
  return mask != nullptr && ((mask[row / 32] >> (row % 32)) & 1u) != 0;
}

/// Inputs a screen block scores together, over the same weight registers:
/// more accumulators at once spill or cost waves.
constexpr int GroupInputs(int tokens) {
  return tokens < 3 ? tokens : 4;
}

/// A wave's twice screened values and slacks of a group of inputs, summed
/// over its lanes and turned into bounds. Lane kStride t finishes input t.
template <int kGroup>
struct Finish {
  static constexpr int kStride = 16 / kGroup;
  unsigned long long best = 0;

  __device__ __forceinline__ static int Input(int lane) {
    return lane < 16 && lane % kStride == 0 ? lane / kStride : kMaxTokens;
  }
  /// Writes the bound of `row` for input g + t to out[t's row], and keeps the
  /// best nominee: not a NaN screen value, nor a row of `exact`.
  __device__ __forceinline__ void Row(const float (&twice)[kGroup],
                                      const float (&slack)[kGroup], int lane,
                                      int input, bool valid, int row,
                                      float margin, float* __restrict__ out,
                                      size_t stride,
                                      const unsigned* __restrict__ exact) {
    float sums[2 * kGroup];
#pragma unroll
    for (int t = 0; t < kGroup; ++t) {
      sums[t] = twice[t];
      sums[kGroup + t] = slack[t];
    }
    const float sum = scatter_reduce_sum<2 * kGroup>(sums, lane);
    const float c = xor_lane<16>(sum);
    if (!valid)
      return;
    const float v = 0.5f * sum;
    out[static_cast<size_t>(input) * stride + row] =
        v + c + margin * (fabsf(v) + c);
    if (v == v && !InMask(exact, row))
      best = max(best, Nomination(v, row));
  }
};

/// Block t: input t's threshold, the `top`-th (or `*top_word`-th) largest
/// nominee logit (-inf when fewer are finite).
static __global__ __launch_bounds__(kShards) void ThresholdKernel(
    Scratch* __restrict__ scratch, int top,
    const unsigned* __restrict__ top_word) {
  __shared__ float e[kShards];
  if (top_word != nullptr)
    top = static_cast<int>(
        min(max(*top_word, 1u), static_cast<unsigned>(kMaxTop)));
  const int t = blockIdx.x;
  const int i = threadIdx.x;
  e[i] = scratch->exact[t][i];
  __syncthreads();
  const float v = e[i];
  // Rank in (value descending, shard ascending) order.
  int rank = 0;
  for (int j = 0; j < kShards; ++j)
    rank += e[j] > v || (e[j] == v && j < i);
  if (rank == top - 1)
    scratch->threshold[t] = v;
}

}  // namespace qwen4exp_screen
