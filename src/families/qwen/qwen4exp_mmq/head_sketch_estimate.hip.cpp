// Estimated logits from an output head's sketch (qwen4exp_mmq.h), for a
// drafter's shortlist: no bound, and no reading of the head. The first code
// estimates every row; the rows from about the best third of the groups of 32
// upwards then take the second code's estimate, whose error is half as large.
// Every sum is one of integers or a fixed order of fused products, so that a
// row's estimates depend on its input alone.
#include "qwen4exp_mmq.h"
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "head_screen.hpp"
#include "vecdotq.hpp"
#include "head_sketch.hpp"

namespace {

using qwen4exp_screen::kPlanes;
using qwen4exp_screen::Order;
using qwen4exp_screen::Query;
using qwen4exp_sketch::Coef;
using qwen4exp_sketch::kBlockRows;
using qwen4exp_sketch::kRotateThreads;
using qwen4exp_sketch::View;

constexpr int kMaxInputs = QWEN4EXP_MMQ_SKETCH_INPUTS;
/// Inputs of one pass over a block's codes.
constexpr int kTokens = 8;
static_assert(kMaxInputs % kTokens == 0);
constexpr int kGroup = 32;
constexpr int kBins = 256;

struct Scratch {
  Query query[kMaxInputs];
  float threshold[kMaxInputs];
};

/// The float of an Order word.
__device__ __forceinline__ float Ordered(std::uint32_t key) {
  return __uint_as_float((key & 0x80000000u) != 0 ? key & 0x7FFFFFFFu : ~key);
}

__device__ __forceinline__ float SharedPart(const Query& q, const Coef& coef) {
  return __uint_as_float(static_cast<std::uint32_t>(coef.c) << 16) * q.shared;
}

__device__ __forceinline__ float WaveMax(float v) {
  v = fmaxf(v, xor_lane<16>(v));
  v = fmaxf(v, xor_lane<8>(v));
  v = fmaxf(v, xor_lane<4>(v));
  v = fmaxf(v, xor_lane<2>(v));
  return fmaxf(v, xor_lane<1>(v));
}

/// The first code's estimate of every row (a lane each) and each group's
/// largest. More than kTokens inputs read the block's codes again.
template <int kCols>
__global__ __launch_bounds__(kBlockRows) void EstimateKernel(
    const void* __restrict__ sketch, const Scratch* __restrict__ scratch,
    float* __restrict__ out, std::uint32_t* __restrict__ peaks, int head_rows,
    int rows, int inputs, int stride) {
  const int row = blockIdx.x * kBlockRows + threadIdx.x;
  const int groups = (rows + kGroup - 1) / kGroup;
  const View view(sketch, head_rows, kCols);
  const uint4* at = view.first +
                    static_cast<std::size_t>(blockIdx.x) * (kCols / 128) *
                        kBlockRows +
                    threadIdx.x;
  const Coef coef = view.first_coef[row];
#pragma nounroll
  for (int first = 0; first < inputs; first += kTokens) {
    int low[kTokens] = {}, high[kTokens] = {};
    // Coarse inputs have no lowest bits: the other planes fit the scalar cache.
    qwen4exp_sketch::DotFirstCode<kTokens, kCols, false>(
        at, scratch->query + first, low, high);
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (first + t >= inputs)
        break;
      const Query& q = scratch->query[first + t];
      const float dot =
          q.step * static_cast<float>(4 * high[t] - q.sum);
      const float v =
          row < rows ? __builtin_fmaf(coef.f, dot, SharedPart(q, coef))
                     : -INFINITY;
      if (row < rows)
        out[static_cast<std::size_t>(first + t) * stride + row] = v;
      const float peak = WaveMax(v);
      if (row % kGroup == 0 && row < rows)
        peaks[static_cast<std::size_t>(first + t) * groups + row / kGroup] =
            Order(peak);
    }
  }
}

/// An input's threshold (a block each): a bin's edge that at least a third of
/// the groups' largest estimates reach.
__global__ __launch_bounds__(256) void EstimateThresholdKernel(
    const std::uint32_t* __restrict__ peaks, Scratch* __restrict__ scratch,
    int groups) {
  __shared__ unsigned bins[kBins];
  __shared__ float2 part[8];
  const int tid = threadIdx.x;
  const std::uint32_t* mine =
      peaks + static_cast<std::size_t>(blockIdx.x) * groups;
  float top = -INFINITY, bottom = INFINITY;
  for (int g = tid; g < groups; g += 256) {
    const float v = Ordered(mine[g]);
    top = fmaxf(top, v);
    bottom = fminf(bottom, v);
  }
  top = WaveMax(top);
  bottom = -WaveMax(-bottom);
  if (tid % 32 == 0)
    part[tid / 32] = make_float2(top, bottom);
  bins[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    top = fmaxf(top, part[w].x);
    bottom = fminf(bottom, part[w].y);
  }
  const float width = (top - bottom) / kBins;
  const float scale = width > 0.0f ? 1.0f / width : 0.0f;
  for (int g = tid; g < groups; g += 256) {
    const int bin = static_cast<int>((top - Ordered(mine[g])) * scale);
    atomicAdd(&bins[max(0, min(bin, kBins - 1))], 1u);
  }
  __syncthreads();
  if (tid != 0)
    return;
  int last = 0;
  for (unsigned seen = bins[0];
       last < kBins - 1 && 3 * seen < static_cast<unsigned>(groups);)
    seen += bins[++last];
  scratch->threshold[blockIdx.x] =
      __builtin_fmaf(-width, static_cast<float>(last + 1), top);
}

/// Refines the rows that reach the threshold and drops the rest: their
/// groups' largest become 0, the rows beside a refined one -inf. A lane looks
/// at one group, and the wave refines those left. Block (b, input).
constexpr int kLaneGroups = 16;
template <int kCols>
__global__ __launch_bounds__(256) void EstimateRefineKernel(
    const void* __restrict__ sketch, const Scratch* __restrict__ scratch,
    float* __restrict__ out, std::uint32_t* __restrict__ peaks, int head_rows,
    int rows, int stride) {
  constexpr int kWords = kCols / 32, kLaneWords = 3;
  static_assert(kWords <= 32 * kLaneWords);
  const View view(sketch, head_rows, kCols);
  const int lane = threadIdx.x % 32, input = blockIdx.y;
  const int wave = blockIdx.x * 8 + threadIdx.x / 32, waves = gridDim.x * 8;
  const int groups = (rows + kGroup - 1) / kGroup;
  const Query& q = scratch->query[input];
  const float threshold = scratch->threshold[input];
  float* estimates = out + static_cast<std::size_t>(input) * stride;
  std::uint32_t* mine = peaks + static_cast<std::size_t>(input) * groups;
  std::uint32_t planes[kLaneWords][kPlanes];
#pragma unroll
  for (int i = 0; i < kLaneWords; ++i) {
    const int w = lane + 32 * i;
#pragma unroll
    for (int b = 0; b < kPlanes; ++b)
      planes[i][b] = w < kWords ? q.planes[w / 4][b][w % 4] : 0u;
  }
  const int own = wave + lane * waves;
  bool reaches = false;
  if (lane < kLaneGroups && own < groups) {
    reaches = Ordered(mine[own]) >= threshold;
    if (!reaches)
      mine[own] = 0;
  }
  for (auto left = static_cast<std::uint32_t>(__ballot(reaches)); left != 0;
       left &= left - 1) {
    const int group = wave + __builtin_ctz(left) * waves;
    const int row0 = group * kGroup;
    float v = -INFINITY;
    const float first = row0 + lane < rows ? estimates[row0 + lane] : v;
    for (auto kept = static_cast<std::uint32_t>(__ballot(first >= threshold));
         kept != 0; kept &= kept - 1) {
      const int r = __builtin_ctz(kept), row = row0 + r;
      const std::uint32_t* codes =
          view.second + static_cast<std::size_t>(row) * kWords;
      std::uint32_t bits[kLaneWords];
#pragma unroll
      for (int i = 0; i < kLaneWords; ++i) {
        const int w = lane + 32 * i;
        bits[i] = w < kWords ? codes[w] : 0u;
      }
      const Coef one = view.first_coef[row], two = view.second_coef[row];
      int s = 0;
#pragma unroll
      for (int i = 0; i < kLaneWords; ++i)
#pragma unroll
        for (int b = 0; b < kPlanes; ++b)
          s += (b == kPlanes - 1 ? -(1 << b) : 1 << b) *
               __builtin_popcount(bits[i] & planes[i][b]);
      s = 2 * warp_reduce_sum<32>(s) - q.sum;
      if (lane != r)
        continue;
      // The codes' sum is twice the first one's and the second one's.
      const float shared = SharedPart(q, one);
      const float dot = one.f > 0.0f ? (first - shared) / one.f : 0.0f;
      v = __builtin_fmaf(
          two.f, __builtin_fmaf(2.0f, dot, q.step * static_cast<float>(s)),
          shared);
    }
    if (row0 + lane < rows)
      estimates[row0 + lane] = v;
    const float peak = WaveMax(v);
    if (lane == 0)
      mine[group] = Order(peak);
  }
}

template <int kCols>
void Launch(const void* sketch, const _Float16* x, int head_rows, int inputs,
            int rows, float* out, int stride, std::uint32_t* peaks,
            Scratch* scratch, hipStream_t stream) {
  const int groups = (rows + kGroup - 1) / kGroup;
  qwen4exp_sketch::PrepareKernel<qwen4exp_sketch::HalfInput, kCols, true>
      <<<inputs, kRotateThreads, 0, stream>>>(sketch, x, scratch->query,
                                              head_rows, kCols);
  EstimateKernel<kCols>
      <<<(rows + kBlockRows - 1) / kBlockRows, kBlockRows, 0, stream>>>(
          sketch, scratch, out, peaks, head_rows, rows, inputs, stride);
  EstimateThresholdKernel<<<inputs, 256, 0, stream>>>(peaks, scratch, groups);
  constexpr int kPerBlock = 8 * kLaneGroups;
  EstimateRefineKernel<kCols>
      <<<dim3((groups + kPerBlock - 1) / kPerBlock, inputs), 256, 0, stream>>>(
          sketch, scratch, out, peaks, head_rows, rows, stride);
}

}  // namespace
}  // namespace qwen4exp_mmq

extern "C" size_t qwen4exp_mmq_head_sketch_estimate_scratch_bytes(void) {
  return sizeof(qwen4exp_mmq::Scratch);
}

extern "C" int qwen4exp_mmq_head_sketch_estimate(
    const void* sketch, int M, int K, const void* X_f16, int N, int rows,
    float* estimates, int stride, uint32_t* peaks, void* scratch,
    hipStream_t stream) {
  if (sketch == nullptr || X_f16 == nullptr || estimates == nullptr ||
      peaks == nullptr || scratch == nullptr || N < 1 ||
      N > qwen4exp_mmq::kMaxInputs || rows < 1 || rows > M || stride < rows ||
      !qwen4exp_mmq::qwen4exp_sketch::Supported(M, K))
    return -1;
  const auto launch = K == 2048 ? qwen4exp_mmq::Launch<2048>
                                : qwen4exp_mmq::Launch<2560>;
  launch(sketch, static_cast<const _Float16*>(X_f16), M, N, rows, estimates,
         stride, peaks, static_cast<qwen4exp_mmq::Scratch*>(scratch), stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
