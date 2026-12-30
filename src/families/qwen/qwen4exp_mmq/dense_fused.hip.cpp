// A dense Q8_0 projection of one to eight token rows with waves that stay for
// the whole launch: the outputs of mul_mat_vec_q8 and mul_mat_vec_q8_ahead bit
// for bit. Those start a wave per weight row, which waits for the row's loads;
// here a wave always has its next rows loading while it multiplies the last.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace {

#include "row_formats.hpp"

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
/// More waves only lengthen every load's wait.
constexpr int kBlocks = 16;

/// Token rows whose input a wave of `columns`-wide rows holds in registers;
/// it reads the input of more from LDS, a step at a time.
constexpr int HeldTokens(int columns) {
  return columns == 2048   ? 8
         : columns == 2560 ? 6
         : columns == 4096 ? 3
                           : 2;
}
/// Weight rows a wave takes at a time.
constexpr int WaveRows(int columns, int tokens) {
  return columns <= 2560 && (tokens <= 3 || tokens > HeldTokens(columns)) ? 2
                                                                          : 1;
}
/// Most token rows for which these waves beat a wave per weight row: with
/// their input in LDS the wide shapes do not.
constexpr int MostTokens(int columns) {
  return columns <= 2560 ? 8 : HeldTokens(columns);
}

template<int kColumns, int kTokens, int kRows>
__launch_bounds__(kThreads) __global__
    void mul_mat_vec_q8_stay(const void* __restrict__ weights,
                             const block_q8_1* __restrict__ input,
                             float* __restrict__ output, const int rows,
                             const int stride, uint32_t* stage,
                             const uint32_t value, uint32_t* claims) {
  using R = Row<GGML_TYPE_Q8_0, kColumns>;
  using Input = RowInput<GGML_TYPE_Q8_0, kColumns>;
  constexpr bool kHeld = kTokens <= HeldTokens(kColumns);
  constexpr int kInputBlocks = kColumns / QK8_1;
  __shared__ block_q8_1 shared[kHeld ? 1 : kTokens * kInputBlocks];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int waves = gridDim.x * kWaves;
  if (stage != nullptr && blockIdx.x == 0 && tid == 0)
    __hip_atomic_store(stage, value, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  // A wave owns its first two units and claims each further one, a unit
  // ahead: waves beside other work fall behind. Without a counter it takes
  // every waves-th one.
  const int units = rows / kRows;
  int unit = blockIdx.x * kWaves + tid / 32;
  int after = unit + waves;
  uint32_t claimed = 0;
  const auto claim = [&] {
    if (claims != nullptr && lane == 0)
      claimed = atomicInc(claims, units - waves - 1);
  };
  R w[kRows];
  const auto load = [&](int first) {
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      w[r].Load(weights, first + r, lane);
  };
  load(unit * kRows);
  Input held[kHeld ? kTokens : 1];
  if constexpr (kHeld) {
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
      held[t].Load(input + t * stride, lane);
  } else {
    for (int i = tid; i < kTokens * kInputBlocks; i += kThreads)
      shared[i] = input[i / kInputBlocks * stride + i % kInputBlocks];
    __syncthreads();
  }
  claim();
#pragma unroll 1
  while (true) {
    float sum[kRows][kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
#pragma unroll
      for (int r = 0; r < kRows; ++r)
        sum[r][t] = 0.0f;
#pragma unroll
      for (int s = 0; s < R::kSteps; ++s) {
        typename R::F::Input in;
        if constexpr (kHeld)
          in = held[t].part[s];
        else
          in.Load(shared + t * kInputBlocks, lane, s);
#pragma unroll
        for (int r = 0; r < kRows; ++r)
          sum[r][t] = w[r].part[s].Add(sum[r][t], in, lane);
      }
    }
    const int row = unit * kRows;
    const bool more = after < units;
    if (more) {
      load(after * kRows);
      unit = after;
      after = claims != nullptr
                  ? 2 * waves + __builtin_amdgcn_readfirstlane(claimed)
                  : after + waves;
      if (after < units)
        claim();
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float value = warp_reduce_sum<32>(sum[r][t]);
        if (lane == 0)
          output[t * rows + row + r] = value;
      }
    if (!more)
      break;
  }
}

template<int kColumns, int kTokens = 1>
bool Launch(const void* weights, const block_q8_1* input, float* output,
            int rows, int stride, int tokens, hipStream_t stream,
            qwen4exp_mmq_progress* progress) {
  if constexpr (kTokens > MostTokens(kColumns)) {
    return false;
  } else if (tokens != kTokens) {
    return Launch<kColumns, kTokens + 1>(weights, input, output, rows, stride,
                                         tokens, stream, progress);
  } else {
    constexpr int kRows = WaveRows(kColumns, kTokens);
    constexpr int kAllWaves = kBlocks * kWaves;
    if (rows % kRows != 0 || rows / kRows < 2 * kAllWaves)
      return false;
    hipLaunchKernelGGL((mul_mat_vec_q8_stay<kColumns, kTokens, kRows>),
                       dim3(kBlocks), dim3(kThreads), 0, stream, weights,
                       input, output, rows, stride,
                       progress != nullptr ? progress->stage : nullptr,
                       progress != nullptr ? progress->value : 0,
                       progress != nullptr ? progress->done : nullptr);
    if (progress != nullptr)
      progress->blocks = rows / kRows - kAllWaves;
    return true;
  }
}

}  // namespace

bool mul_mat_vec_q8_stay_dispatch(const void* weights, const block_q8_1* input,
                                  float* output, int columns, int rows,
                                  int stride, int tokens, hipStream_t stream,
                                  qwen4exp_mmq_progress* progress) {
  switch (columns) {
    case 2048:
      return Launch<2048>(weights, input, output, rows, stride, tokens, stream,
                          progress);
    case 2560:
      return Launch<2560>(weights, input, output, rows, stride, tokens, stream,
                          progress);
    case 4096:
      return Launch<4096>(weights, input, output, rows, stride, tokens, stream,
                          progress);
    case 6144:
      return Launch<6144>(weights, input, output, rows, stride, tokens, stream,
                          progress);
    default:
      return false;
  }
}

}  // namespace qwen4exp_mmq
