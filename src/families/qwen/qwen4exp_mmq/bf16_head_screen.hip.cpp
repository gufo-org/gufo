// The screen of a BF16 output head (qwen4exp_mmq.h): its sketch
// (head_sketch.hpp) bounds every logit, and only the rows that can be among a
// selection's largest are multiplied, in the engine's decode GEMV order. See
// head_screen.hip.cpp for the threshold, the penalties and the grammars.
#include "qwen4exp_mmq.h"
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "head_screen.hpp"
#include "vecdotq.hpp"
#include "head_sketch.hpp"

namespace {

using qwen4exp_screen::Entry;
using qwen4exp_screen::kShards;
using qwen4exp_screen::Selection;
using ScreenScratch = qwen4exp_screen::Scratch;

constexpr int kCols = 2048;
/// Lane l multiplies values 128 s + 4 l to 128 s + 4 l + 3 of step s.
constexpr int kSteps = kCols / 128;

/// A lane's weights of a head row, all loads issued at once.
struct LaneRow {
  uint2 w[kSteps];
  __device__ __forceinline__ LaneRow(const void* __restrict__ head, int row,
                                     int lane) {
    const auto* at = static_cast<const uint2*>(head) +
                     static_cast<size_t>(row) * (kCols / 4) + lane;
#pragma unroll
    for (int s = 0; s < kSteps; ++s)
      w[s] = at[32 * s];
  }
};
struct LaneInput {
  float4 x[kSteps];
  LaneInput() = default;
  __device__ __forceinline__ LaneInput(const float* __restrict__ input,
                                       int lane) {
    const auto* at = reinterpret_cast<const float4*>(input) + lane;
#pragma unroll
    for (int s = 0; s < kSteps; ++s)
      x[s] = at[32 * s];
  }
};

/// SmallGemmRow's logit of a row: one chain of fused products per lane, then
/// the wave's sum.
__device__ __forceinline__ float ExactLogit(const LaneRow& row,
                                            const LaneInput& input) {
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint2 w = row.w[s];
    const float4 x = input.x[s];
    acc = __builtin_fmaf(__uint_as_float(w.x << 16), x.x, acc);
    acc = __builtin_fmaf(__uint_as_float(w.x & 0xFFFF0000u), x.y, acc);
    acc = __builtin_fmaf(__uint_as_float(w.y << 16), x.z, acc);
    acc = __builtin_fmaf(__uint_as_float(w.y & 0xFFFF0000u), x.w, acc);
    asm volatile("" : "+v"(acc));
  }
  return warp_reduce_sum<32>(acc);
}

/// Block (s, t): the exact logit of shard s's best screened row for input
/// t (-inf for none, or a nonfinite one), less its penalty. Clears the
/// shard's word.
__global__ __launch_bounds__(32) void NomineeKernel(
    const void* __restrict__ w, const float* __restrict__ input,
    ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows) {
  const int lane = threadIdx.x;
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const unsigned long long key = scratch->best[t][s];
  float v = -INFINITY;
  const int row = key != 0 ? qwen4exp_screen::NominatedRow(key) : 0;
  if (key != 0)
    v = ExactLogit({w, row, lane},
                   {input + static_cast<size_t>(t) * kCols, lane});
  if (lane == 0) {
    scratch->best[t][s] = 0;
    scratch->exact[t][s] = qwen4exp_screen::NomineeLogit(
        selections[t], mask_words, rows, row, v);
  }
}

/// Block i: the exact logit of head row list[i].
__global__ __launch_bounds__(32) void ListedRowsKernel(
    const void* __restrict__ w, const float* __restrict__ input,
    const int32_t* __restrict__ list, float* __restrict__ out) {
  const int lane = threadIdx.x;
  const float v = ExactLogit({w, list[blockIdx.x], lane}, {input, lane});
  if (lane == 0)
    out[blockIdx.x] = v;
}

constexpr int kRescoreRows = 32;

/// One wave per kRescoreRows head rows: every row not left out whose bound
/// reaches an input's threshold (or is NaN) is computed exactly and kept when
/// its logit reaches it too.
template <int tokens>
__global__ __launch_bounds__(32) void RescoreKernel(
    const void* __restrict__ w, const void* __restrict__ sketch,
    const float* __restrict__ input, const float* __restrict__ bounds,
    ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, Entry* __restrict__ kept,
    int rows) {
  const int lane = threadIdx.x;
  qwen4exp_screen::RescoreWave wave(tokens, bounds, selections, mask_words,
                                    scratch->threshold, rows, blockIdx.x,
                                    gridDim.x, lane);
  while (wave.pending != 0) {
    uint32_t inputs;
    const int r = wave.Next(&inputs);
    inputs = qwen4exp_sketch::SecondScreen(
        qwen4exp_sketch::View(sketch, rows, kCols), bounds, scratch, rows,
        kCols / 32, r, inputs, lane);
    if (inputs == 0)
      continue;
    // The inputs stay in the caches; registers hold one of them at a time.
    const LaneRow row(w, r, lane);
    for (; inputs != 0; inputs &= inputs - 1) {
      const int t = __builtin_ctz(inputs);
      const float v =
          ExactLogit(row, {input + static_cast<size_t>(t) * kCols, lane});
      if (lane == 0)
        qwen4exp_screen::Keep(scratch, kept, t, r, v);
    }
  }
}

/// The head's values for its sketch.
struct Bf16Rows {
  __device__ __forceinline__ static void Block(const void* w, int row, int b,
                                               int blocks, float (&v)[32]) {
    const auto* at = static_cast<const uint32_t*>(w) +
                     (static_cast<size_t>(row) * blocks + b) * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint32_t pair = at[j];
      v[2 * j] = __uint_as_float(pair << 16);
      v[2 * j + 1] = __uint_as_float(pair & 0xFFFF0000u);
    }
  }
};

template <int tokens>
void LaunchScreen(const void* w, const void* sketch, const float* x,
                  float* out, ScreenScratch* scratch, int rows,
                  const Selection* selections, const unsigned* masks,
                  Entry* kept, hipStream_t stream,
                  qwen4exp_mmq_progress* progress) {
  qwen4exp_sketch::LaunchScreen<tokens, qwen4exp_sketch::FloatInput>(
      sketch, x, out, scratch, rows, kCols, selections, masks, kCols, stream, progress);
  NomineeKernel<<<dim3(kShards, tokens), 32, 0, stream>>>(
      w, x, scratch, selections, masks, rows);
  qwen4exp_screen::ThresholdKernel<<<tokens, kShards, 0, stream>>>(
      scratch, selections, kept);
  RescoreKernel<tokens>
      <<<(rows + kRescoreRows - 1) / kRescoreRows, 32, 0, stream>>>(
          w, sketch, x, out, scratch, selections, masks, kept, rows);
}

bool Aligned(const void* p) {
  return p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0;
}
bool HeadShape(const void* W, int M, int K) {
  return Aligned(W) && M >= 256 && K == kCols;
}

}  // namespace
}  // namespace qwen4exp_mmq

extern "C" int qwen4exp_mmq_bf16_head_sketch(const void* W, int M, int K,
                                             void* sketch,
                                             hipStream_t stream) {
  if (sketch == nullptr)
    return -1;
  if (!qwen4exp_mmq::HeadShape(W, M, K))
    return 1;
  return qwen4exp_mmq::qwen4exp_sketch::Build<qwen4exp_mmq::Bf16Rows>(
      W, M, K, sketch, stream);
}

extern "C" int qwen4exp_mmq_bf16_head_rows(const void* W, const float* X,
                                           int M, int K, const int32_t* rows,
                                           int count, float* logits,
                                           hipStream_t stream) {
  if (!qwen4exp_mmq::HeadShape(W, M, K) || !qwen4exp_mmq::Aligned(X) ||
      rows == nullptr || logits == nullptr || count < 1)
    return -1;
  qwen4exp_mmq::ListedRowsKernel<<<count, 32, 0, stream>>>(W, X, rows, logits);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_bf16_screen_head(
    const void* W, const void* sketch, const float* X, float* bounds,
    void* scratch, int M, int N, int K,
    const qwen4exp_mmq_screen_selection* selections, const unsigned* masks,
    qwen4exp_mmq_screen_entry* kept, hipStream_t stream, qwen4exp_mmq_progress* progress) {
  if (!qwen4exp_mmq::HeadShape(W, M, K) || sketch == nullptr ||
      !qwen4exp_mmq::Aligned(X) || bounds == nullptr || scratch == nullptr ||
      selections == nullptr || masks == nullptr || kept == nullptr)
    return -1;
  auto* s = static_cast<qwen4exp_mmq::ScreenScratch*>(scratch);
  switch (N) {
#define GUFO_SCREEN_CASE(n)                                                \
  case n:                                                                  \
    qwen4exp_mmq::LaunchScreen<n>(W, sketch, X, bounds, s, M, selections,  \
                                  masks, kept, stream, progress); \
    break;
    GUFO_SCREEN_CASE(1)
    GUFO_SCREEN_CASE(2)
    GUFO_SCREEN_CASE(3)
    GUFO_SCREEN_CASE(4)
    GUFO_SCREEN_CASE(5)
    GUFO_SCREEN_CASE(6)
    GUFO_SCREEN_CASE(7)
    GUFO_SCREEN_CASE(8)
#undef GUFO_SCREEN_CASE
    default:
      return -1;
  }
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
