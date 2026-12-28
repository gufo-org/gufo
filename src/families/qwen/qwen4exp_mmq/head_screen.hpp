// What the output head screens share (head_screen.hip.cpp over a planar
// Q8_0 head, q6k_head_screen.hip.cpp over a planar Q6_K one): the scratch
// words, the selections, the nomination order and the threshold launch.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

// The including file includes qwen4exp_mmq.h outside its namespace.

namespace qwen4exp_screen {

constexpr int kMaxTokens = 8;
/// Shards of the screen blocks: each nominates its best screened row, whose
/// exact logit is a threshold candidate.
constexpr int kShards = 256;
constexpr int kMaxTop = 64;
constexpr int kKeptStride = QWEN4EXP_MMQ_SCREEN_KEPT;

using Selection = qwen4exp_mmq_screen_selection;
using Entry = qwen4exp_mmq_screen_entry;

/// An input as a head's sketch takes it (head_sketch.hpp): its rotated values
/// k in kPlanes bits (two's complement, a value is k times `step`) and what
/// the bounds need of it.
constexpr int kPlanes = 5;
struct Query {
  static constexpr int kSteps = 20;  // of 128 values
  /// Bit b of the values 32 w to 32 w + 31, w = 4 j + c, at [j][b][c]; and
  /// their upper four bits, those of values g, g + 4, ..., g + 28, at
  /// [j][g][c].
  std::uint32_t planes[kSteps][kPlanes][4];
  std::uint32_t high[kSteps][4][4];
  float step;
  int sum;       // of k
  float shared;  // the dot product with the head's shared direction
  float norm;
  float code, input;  // squares of the bound's two terms, per unit of a row
};

/// Device words of the screen scratch: each shard's best row per token
/// (zero between launches: the nominee kernel takes and clears them), its
/// exact logit, each token's threshold and its count of kept rows, and the
/// inputs as the sketch takes them.
struct Scratch {
  unsigned long long best[kMaxTokens][kShards];
  float exact[kMaxTokens][kShards];
  float threshold[kMaxTokens];
  unsigned count[kMaxTokens];
  Query query[kMaxTokens];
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

/// Bits of the 32 rows from `base` (a multiple of 32) that a selection does
/// not leave out, and of its quiet ones.
__device__ __forceinline__ std::uint32_t AllowedRows(
    const Selection& s, const unsigned* __restrict__ masks, int rows,
    int base) {
  const size_t words = (rows + 31) / 32;
  return s.allowed < 0 ? ~0u : masks[s.allowed * words + base / 32];
}
__device__ __forceinline__ std::uint32_t QuietRows(
    const Selection& s, const unsigned* __restrict__ masks, int rows,
    int base) {
  const size_t words = (rows + 31) / 32;
  return s.quiet < 0 ? 0u : masks[s.quiet * words + base / 32];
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
  /// Writes the bound of `row` for the lane's input, and keeps the best row
  /// that nominates (not a NaN screen value), its value less `penalty`.
  __device__ __forceinline__ void Row(const float (&twice)[kGroup],
                                      const float (&slack)[kGroup], int lane,
                                      int input, bool valid, int row,
                                      float margin, float* __restrict__ out,
                                      size_t stride, bool nominates,
                                      float penalty) {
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
    if (v == v && nominates)
      best = max(best, Nomination(v - penalty, row));
  }
};

/// What a nominee of exact logit `v` counts for: no more than its logit
/// under any penalty of the selection.
__device__ __forceinline__ float NomineeLogit(const Selection& s,
                                              const unsigned* __restrict__ masks,
                                              int rows, int row, float v) {
  if (!isfinite(v))
    return -INFINITY;
  const bool quiet =
      (QuietRows(s, masks, rows, row / 32 * 32) >> (row % 32) & 1u) != 0;
  return quiet ? v - s.penalty : v;
}

/// Block t: input t's threshold, the `top`-th largest nominee logit (-inf
/// when fewer are finite) or the largest one less `span` if that is more,
/// also as the kept rows' header.
static __global__ __launch_bounds__(kShards) void ThresholdKernel(
    Scratch* __restrict__ scratch, const Selection* __restrict__ selections,
    Entry* __restrict__ kept) {
  __shared__ float e[kShards];
  const int t = blockIdx.x;
  const int top = static_cast<int>(
      min(max(selections[t].top, 1u), static_cast<unsigned>(kMaxTop)));
  const int i = threadIdx.x;
  e[i] = scratch->exact[t][i];
  __syncthreads();
  const float v = e[i];
  // Rank in (value descending, shard ascending) order.
  int rank = 0;
  float best = v;
  for (int j = 0; j < kShards; ++j) {
    rank += e[j] > v || (e[j] == v && j < i);
    best = fmaxf(best, e[j]);
  }
  if (rank == top - 1) {
    const float threshold = fmaxf(v, best - selections[t].span);
    scratch->threshold[t] = threshold;
    scratch->count[t] = 0;
    kept[static_cast<size_t>(t) * kKeptStride] = {0u, threshold};
  }
}

/// The head rows of one wave of the exact launch, a row per lane. A wave
/// computes the candidates of every input one after the other, each for all
/// of them: neighbouring inputs share many. A wide selection has many,
/// most of them among the low (common) tokens: its waves take rows spread
/// over the whole head. A greedy one has few, and reads its bounds faster in
/// neighbouring rows.
struct RescoreWave {
  int first{0}, step{1};
  /// Bit t: the lane's row is a candidate of input t, one that is not left out
  /// and has a bound that reaches the threshold (or is NaN).
  std::uint32_t inputs{0};
  /// Lanes with a candidate.
  std::uint32_t pending{0};

  __device__ __forceinline__ RescoreWave(
      int tokens, const float* __restrict__ bounds,
      const Selection* __restrict__ selections,
      const unsigned* __restrict__ masks, const float* __restrict__ thresholds,
      int rows, int wave, int waves, int lane) {
    bool wide = false;
    for (int t = 0; t < tokens; ++t)
      wide = wide || selections[t].top > 1;
    first = wide ? wave : 32 * wave;
    step = wide ? waves : 1;
    const int row = Row(lane);
    for (int t = 0; t < tokens; ++t) {
      const bool candidate =
          row < rows &&
          !(bounds[static_cast<size_t>(t) * rows + row] < thresholds[t]);
      inputs |= static_cast<std::uint32_t>(candidate) << t;
    }
    if (static_cast<std::uint32_t>(__ballot(inputs != 0)) == 0)
      return;
    for (int t = 0; t < tokens; ++t)
      if ((inputs >> t & 1u) != 0 && selections[t].allowed >= 0 &&
          (AllowedRows(selections[t], masks, rows, row / 32 * 32) >>
               (row % 32) &
           1u) == 0)
        inputs &= ~(1u << t);
    pending = static_cast<std::uint32_t>(__ballot(inputs != 0));
  }
  __device__ __forceinline__ int Row(int lane) const {
    return first + lane * step;
  }
  /// The next candidate row, with the inputs it is a candidate of.
  __device__ __forceinline__ int Next(std::uint32_t* of) {
    const int at = __builtin_ctz(pending);
    pending &= pending - 1;
    *of = __builtin_amdgcn_readlane(inputs, at);
    return Row(at);
  }
};

/// Appends input t's exact logit `v` of `row` when it reaches the threshold.
/// The count passes the last slot when they do not all fit.
__device__ __forceinline__ void Keep(Scratch* __restrict__ scratch,
                                     Entry* __restrict__ kept, int t, int row,
                                     float v) {
  if (!isfinite(v) || !(v >= scratch->threshold[t]))
    return;
  const unsigned at = 1 + atomicAdd(&scratch->count[t], 1u);
  if (at < static_cast<unsigned>(kKeptStride))
    kept[static_cast<size_t>(t) * kKeptStride + at] = {
        static_cast<std::uint32_t>(row), v};
}

}  // namespace qwen4exp_screen
