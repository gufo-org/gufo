// The planar Q6_K output head (q6k_planar.hpp, qwen4exp_mmq.h) and its
// screen, as head_screen.hip.cpp's for Q8_0: the codes' upper four bits
// bound every logit, and only the rows that can be among the `top` largest
// get the exact logit of qwen4exp_mmq_q6_K_head_wmma_preq. The threshold and
// the row masks follow head_screen.hip.cpp.
//
// Bound. A code q = 4 hi + lo (lo in [0, 3]) is screened as 4 hi + 1.5, so
// with x the dequantized input and s a sub-block's scale, the sub-block's
// error is s sum_j (lo_j - 1.5) x_j, at most 1.5 |s| |x|_1. The full head's
// float logit adds 128 products in order: it lies within 131 u sum_b |s_b|
// 32 |x_b|_1 of the exact sum (u = 2^-24), and the screen's, of nine levels,
// within 12 u sum_b |s_b| 30.5 |x_b|_1. kRoundingSlack holds more than twice
// both, and kBoundMargin the float arithmetic of the bound itself.
#include "qwen4exp_mmq.h"
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "head_screen.hpp"
#include "mmvq.hpp"
#include "q6k_planar.hpp"
#include "vecdotq.hpp"
#include "head_sketch.hpp"

namespace {

namespace q6p = qwen4exp_q6p;
using qwen4exp_screen::Entry;
using qwen4exp_screen::kShards;
using qwen4exp_screen::Selection;
using ScreenScratch = qwen4exp_screen::Scratch;

constexpr int kSubs = q6p::kSubs;
constexpr int kInputBlocks = q6p::kCols / QK8_1;
constexpr int kMaxInputs = 32;
constexpr float kRoundingSlack = 6.25e-4f;
constexpr float kBoundMargin = 2e-5f;

/// Block `g`: rows 8 g .. 8 g + 7 (LDS), rewritten in place; a thread per
/// (row, chunk).
__global__ __launch_bounds__(256) void ConvertKernel(uint8_t* __restrict__ w) {
  constexpr int kBytes = q6p::kRowBytes * q6p::kGroupRows;
  __shared__ uint32_t src[kBytes / 4];
  uint8_t* base = w + static_cast<size_t>(blockIdx.x) * kBytes;
  for (int i = threadIdx.x; i < kBytes / 4; i += blockDim.x)
    src[i] = reinterpret_cast<const uint32_t*>(base)[i];
  __syncthreads();
  const int c = threadIdx.x % 32;
  const int r = threadIdx.x / 32;
  const uint8_t* sb = reinterpret_cast<const uint8_t*>(src) +
                      q6p::kRowBytes * r + 210 * (c / 4);
  const int h = c % 4 / 2;  // 128-value half of the superblock
  uint8_t hi[32] = {}, lo[16] = {};
  for (int j = 0; j < 64; ++j) {
    const int l = 64 * (c % 2) + j;  // value within the half
    const int q = l / 32;
    const int low4 = (sb[64 * h + 32 * (q % 2) + l % 32] >> (4 * (q / 2))) & 15;
    const int high2 = (sb[128 + 32 * h + l % 32] >> (2 * q)) & 3;
    const int code = (high2 << 4) | low4;
    hi[j % 32] |= static_cast<uint8_t>((code >> 2) << (4 * (j / 32)));
    lo[j % 16] |= static_cast<uint8_t>((code & 3) << (2 * (j / 16)));
  }
  const auto row = q6p::RowOf(base, r);
  __builtin_memcpy(const_cast<uint8_t*>(row.hi) + 32 * c, hi, sizeof(hi));
  __builtin_memcpy(const_cast<uint8_t*>(row.lo) + 16 * c, lo, sizeof(lo));
  uint8_t* scales = const_cast<uint8_t*>(row.scales);
  for (int s = 0; s < 4; ++s)
    scales[4 * c + s] = sb[192 + 4 * (c % 4) + s];
  if (c % 4 == 0) {
    scales[kSubs + c / 2] = sb[208];
    scales[kSubs + c / 2 + 1] = sb[209];
  }
}

/// A lane's 64 input values (chunk `lane`) by sub-block.
struct LaneInput {
  int q[4][4];
  float d[4];
  LaneInput() = default;
  __device__ __forceinline__ explicit LaneInput(
      const block_q8_1* __restrict__ x, int lane) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const block_q8_1& b = x[2 * lane + s / 2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        q[s][i] = get_int_b4(b.qs, 4 * (s % 2) + i);
      d[s] = __low2float(b.ds);
    }
  }
};

/// mul_mat_q6k_head_chain over a planar head: for one to three inputs, each
/// lane forms its four sub-blocks' exact dots and scale products, and lane p
/// of wave 0 adds pair p's 128 in order.
template <int inputs, int kRows, int waves>
__global__ __launch_bounds__(32 * waves) void ChainKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, int rows, int input_stride) {
  constexpr int kPairs = inputs * kRows;
  constexpr int kWaveRows = kRows / waves;
  static_assert(kPairs <= 32 && kRows % waves == 0);
  __shared__ int dots[kSubs][kPairs + 1];
  __shared__ float prods[kSubs][kPairs + 1];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row_base = blockIdx.x * kRows;
  int xq[inputs][4][4];
  float d8[inputs][4];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
    const LaneInput x(input + t * input_stride, lane);
    __builtin_memcpy(xq[t], x.q, sizeof(x.q));
    __builtin_memcpy(d8[t], x.d, sizeof(x.d));
  }
  uint4 hi[kWaveRows][2], lo[kWaveRows];
  uint32_t scales[kWaveRows];
  float d[kWaveRows];
#pragma unroll
  for (int rr = 0; rr < kWaveRows; ++rr) {
    const auto row =
        q6p::RowOf(w, min(row_base + wave * kWaveRows + rr, rows - 1));
    hi[rr][0] = q6p::HiAt(row, lane)[0];
    hi[rr][1] = q6p::HiAt(row, lane)[1];
    lo[rr] = *q6p::LoAt(row, lane);
    scales[rr] = q6p::Scales4(row, lane);
    d[rr] = q6p::BlockScale(row, lane);
  }
#pragma unroll
  for (int rr = 0; rr < kWaveRows; ++rr) {
    const int r = wave * kWaveRows + rr;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint4 h = hi[rr][s % 2];
      const int code[4] = {static_cast<int>(q6p::Codes(h.x, lo[rr].x, s)),
                           static_cast<int>(q6p::Codes(h.y, lo[rr].y, s)),
                           static_cast<int>(q6p::Codes(h.z, lo[rr].z, s)),
                           static_cast<int>(q6p::Codes(h.w, lo[rr].w, s))};
      const float ds = q6p::SubScale(d[rr], scales[rr], s);
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sum = ggml_hip_dp4a(code[i], xq[t][s][i], sum);
        dots[4 * lane + s][t * kRows + r] = sum;
        prods[4 * lane + s][t * kRows + r] = __fmul_rn(d8[t][s], ds);
      }
    }
  }
  __syncthreads();
  if (wave != 0 || lane >= kPairs)
    return;
  float acc = 0.0f;
#pragma unroll 16
  for (int i = 0; i < kSubs; ++i)
    acc = __fmaf_rn(static_cast<float>(dots[i][lane]), prods[i][lane], acc);
  const int row = row_base + lane % kRows;
  if (row < rows)
    out[static_cast<size_t>(lane / kRows) * rows + row] = acc;
}

/// mul_mat_q6k_head_wave over a planar head: 16 rows, and 16 inputs per
/// wave. The waves of one block read the same rows.
template <int waves>
__global__ __launch_bounds__(32 * waves) void WaveKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, int rows, int input_stride, int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  using UInt4 = __attribute__((ext_vector_type(4))) unsigned;
  const int sub = threadIdx.x % 16;
  const int half = threadIdx.x % 32 / 16;
  const int first = threadIdx.x / 32 * 16;
  const int row = blockIdx.x * 16 + sub;
  const auto wr = q6p::RowOf(w, min(row, rows - 1));
  const auto* x = input + min(first + sub, tokens - 1) * input_stride;
  float acc[8] = {};
#pragma unroll 1
  for (int b = 0; b < q6p::kCols / 256; ++b) {
    // A superblock's loads first: four chunks.
    UInt4 hi[4][2], lo[4];
    uint32_t scales[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int c = 4 * b + p;
      hi[p][0] = __builtin_bit_cast(UInt4, q6p::HiAt(wr, c)[0]);
      hi[p][1] = __builtin_bit_cast(UInt4, q6p::HiAt(wr, c)[1]);
      lo[p] = __builtin_bit_cast(UInt4, *q6p::LoAt(wr, c));
      scales[p] = q6p::Scales4(wr, c);
    }
    const float d = q6p::BlockScale(wr, 4 * b);
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      const int p = g / 4;
      const int s = g % 4;
      const UInt4 codes = q6p::Codes(hi[p][s % 2], lo[p], s);
      const auto& y = x[b * 8 + g / 2];
      const float ds = q6p::SubScale(d, scales[p], s);
      const float d8 = __low2float(y.ds);
#if defined(__GFX12__)
      using Int2 = __attribute__((ext_vector_type(2))) int;
      Int2 a;
      __builtin_memcpy(&a, y.qs + (g % 2) * 16 + half * 8, 8);
      const Int2 w2 = {static_cast<int>(codes[half * 2]),
                       static_cast<int>(codes[half * 2 + 1])};
      const Int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
          true, a, true, w2, Int8{}, false);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float prod = __fmul_rn(__shfl(d8, half * 8 + i, 32), ds);
        acc[i] = __fmaf_rn(static_cast<float>(dot[i]), prod, acc[i]);
      }
#else
      Int4 a;
      __builtin_memcpy(&a, y.qs + (g % 2) * 16, 16);
      const Int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, a, true, __builtin_bit_cast(Int4, codes), Int8{}, false);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float prod = __fmul_rn(__shfl(d8, 2 * i + half, 32), ds);
        acc[i] = __fmaf_rn(static_cast<float>(dot[i]), prod, acc[i]);
      }
#endif
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
    const int token = first + half * 8 + i;
#else
    const int token = first + 2 * i + half;
#endif
    if (row < rows && token < tokens)
      out[static_cast<size_t>(token) * rows + row] = acc[i];
  }
}

constexpr int kScreenWaves = 8;
constexpr int kMaxTokens = qwen4exp_screen::kMaxTokens;

/// One input's 64 values of a lane with what the screen needs of them: each
/// sub-block's scale, sum term and bound norm.
struct ScreenInput {
  int q[4][4];
  float d[4];
  int offset[4];
  float norm[4];
  __device__ __forceinline__ void Load(const block_q8_1* __restrict__ input,
                                       int lane) {
    const LaneInput x(input, lane);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int sum = 0, abs_sum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q[s][i] = x.q[s][i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int v = static_cast<int8_t>(x.q[s][i] >> (8 * b));
          sum += v;
          abs_sum += abs(v);
        }
      }
      d[s] = x.d[s];
      // 2 sum_j (4 hi_j + 1.5 - 32) q_j = 8 sum_j hi_j q_j - 61 sum_j q_j.
      offset[s] = -61 * sum;
      norm[s] =
          (1.5f + kRoundingSlack) * fabsf(x.d[s]) * static_cast<float>(abs_sum);
    }
  }
};

/// The inputs of a screen block in LDS: every array by lane last, so the 32
/// lanes of a wave read consecutive words. `scalars` holds a sub-block's
/// scale, sum term (as bits) and bound norm.
template <int tokens>
struct ScreenStage {
  int4 q[tokens][4][32];
  float4 scalars[tokens][4][32];
};

/// Bounds of `tokens` caller-quantized rows for kWaveRows head rows per wave,
/// written to out[t][row]; each block's best nominee per token goes to its
/// shard. One input stays in registers, more are staged in LDS.
template <int tokens, int kWaveRows>
__global__ __launch_bounds__(32 * kScreenWaves) void ScreenKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, int input_stride) {
  constexpr bool kStaged = tokens > 1;
  extern __shared__ int4 screen_lds[];
  auto* stage = reinterpret_cast<ScreenStage<tokens>*>(screen_lds);
  __shared__ unsigned long long block_best[kScreenWaves][tokens];
  constexpr int kWords = (kScreenWaves * kWaveRows + 31) / 32;
  __shared__ uint32_t nominating[tokens][kWords], quieted[tokens][kWords];
  // The mask words of the block's rows, read before the weights: loads
  // return in order.
  const int block_row = blockIdx.x * kScreenWaves * kWaveRows;
  if (threadIdx.x < tokens * kWords) {
    const int t = threadIdx.x / kWords;
    const int word = min(block_row, rows - 1) / 32 + threadIdx.x % kWords;
    const int base = min(word, (rows - 1) / 32) * 32;
    nominating[t][threadIdx.x % kWords] =
        qwen4exp_screen::AllowedRows(selections[t], mask_words, rows, base);
    quieted[t][threadIdx.x % kWords] =
        qwen4exp_screen::QuietRows(selections[t], mask_words, rows, base);
  }
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  ScreenInput x[kStaged ? 1 : tokens];
  if constexpr (kStaged) {
    // Wave k stages input k.
    if (wave < tokens) {
      x[0].Load(input + wave * input_stride, lane);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        stage->q[wave][s][lane] =
            make_int4(x[0].q[s][0], x[0].q[s][1], x[0].q[s][2], x[0].q[s][3]);
        stage->scalars[wave][s][lane] = make_float4(
            x[0].d[s], __int_as_float(x[0].offset[s]), x[0].norm[s], 0.0f);
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      x[t].Load(input + t * input_stride, lane);
  }
  __syncthreads();
  const int row0 = block_row + wave * kWaveRows;
  // Every row's loads first: a lane reads 38 bytes of each.
  uint4 hi[kWaveRows][2];
  uint32_t scales[kWaveRows];
  float d[kWaveRows];
#pragma unroll
  for (int r = 0; r < kWaveRows; ++r) {
    const auto wr = q6p::RowOf(w, min(row0 + r, rows - 1));
    hi[r][0] = q6p::HiAt(wr, lane)[0];
    hi[r][1] = q6p::HiAt(wr, lane)[1];
    scales[r] = q6p::Scales4(wr, lane);
    d[r] = q6p::BlockScale(wr, lane);
  }
  constexpr int kGroup = qwen4exp_screen::GroupInputs(tokens);
#pragma unroll 1
  for (int g = 0; g < tokens; g += kGroup) {
    qwen4exp_screen::Finish<kGroup> finish;
    const int input = g + finish.Input(lane);
    const uint32_t nominates =
        input < tokens ? nominating[input][(row0 - block_row) / 32] >> (row0 % 32) : 0u;
    const uint32_t quiet =
        input < tokens ? quieted[input][(row0 - block_row) / 32] >> (row0 % 32) : 0u;
    const float penalty = quiet != 0 ? selections[input].penalty : 0.0f;
#pragma unroll
    for (int r = 0; r < kWaveRows; ++r) {
      float acc[kGroup], slack[kGroup];
#pragma unroll
      for (int t = 0; t < kGroup; ++t)
        acc[t] = slack[t] = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4 h = hi[r][s % 2];
        const uint32_t words[4] = {h.x, h.y, h.z, h.w};
        int code[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          code[i] = static_cast<int>((words[i] >> (4 * (s / 2))) & 0x0F0F0F0Fu);
        const float ds = q6p::SubScale(d[r], scales[r], s);
#pragma unroll
        for (int t = 0; t < kGroup; ++t) {
          int xq[4], offset;
          float xd, norm;
          if constexpr (kStaged) {
            // The last group repeats the last input past the end.
            const int at = min(g + t, tokens - 1);
            const int4 v = stage->q[at][s][lane];
            const float4 f = stage->scalars[at][s][lane];
            xq[0] = v.x, xq[1] = v.y, xq[2] = v.z, xq[3] = v.w;
            xd = f.x, offset = __float_as_int(f.y), norm = f.z;
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              xq[i] = x[t].q[s][i];
            xd = x[t].d[s], offset = x[t].offset[s], norm = x[t].norm[s];
          }
          int sum = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            sum = ggml_hip_dp4a(code[i], xq[i], sum);
          acc[t] = fmaf(ds * xd, static_cast<float>(8 * sum + offset), acc[t]);
          slack[t] = fmaf(fabsf(ds), norm, slack[t]);
        }
      }
      finish.Row(acc, slack, lane, input, input < tokens && row0 + r < rows,
                 row0 + r, kBoundMargin, out, rows, ((nominates >> r) & 1u) != 0, ((quiet >> r) & 1u) != 0 ? penalty : 0.0f);
    }
    if (input < tokens)
      block_best[wave][input] = finish.best;
  }
  __syncthreads();
  if (threadIdx.x < tokens) {
    const int t = threadIdx.x;
    unsigned long long m = 0;
    for (int k = 0; k < kScreenWaves; ++k)
      m = max(m, block_best[k][t]);
    if (m != 0)
      atomicMax(&scratch->best[t][blockIdx.x % kShards], m);
  }
}

/// The full head's logits of one row (lane t holds input t's): the chain's
/// dots, products and order. A one-wave block's LDS needs no barrier.
template <int tokens = 1>
__device__ __forceinline__ float ExactLogit(const uint8_t* __restrict__ w,
                                            const LaneInput (&x)[tokens],
                                            int row, int lane, int* dots,
                                            float* prods) {
  const auto wr = q6p::RowOf(w, row);
  const uint4 hi[2] = {q6p::HiAt(wr, lane)[0], q6p::HiAt(wr, lane)[1]};
  const uint4 lo = *q6p::LoAt(wr, lane);
  const uint32_t scales = q6p::Scales4(wr, lane);
  const float d = q6p::BlockScale(wr, lane);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 h = hi[s % 2];
    const int code[4] = {static_cast<int>(q6p::Codes(h.x, lo.x, s)),
                         static_cast<int>(q6p::Codes(h.y, lo.y, s)),
                         static_cast<int>(q6p::Codes(h.z, lo.z, s)),
                         static_cast<int>(q6p::Codes(h.w, lo.w, s))};
    const float ds = q6p::SubScale(d, scales, s);
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      int sum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sum = ggml_hip_dp4a(code[i], x[t].q[s][i], sum);
      dots[kSubs * t + 4 * lane + s] = sum;
      prods[kSubs * t + 4 * lane + s] = __fmul_rn(x[t].d[s], ds);
    }
  }
  __syncthreads();
  float acc = 0.0f;
  if (lane < tokens) {
#pragma unroll 16
    for (int i = 0; i < kSubs; ++i)
      acc = __fmaf_rn(static_cast<float>(dots[kSubs * lane + i]),
                      prods[kSubs * lane + i], acc);
  }
  __syncthreads();
  return acc;
}

/// Block (s, t): the exact logit of shard s's best screened row for input t
/// (-inf for none, or a nonfinite one). Clears the shard's word.
__global__ __launch_bounds__(32) void NomineeKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, int input_stride) {
  __shared__ int dots[kSubs];
  __shared__ float prods[kSubs];
  const int lane = threadIdx.x;
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const unsigned long long key = scratch->best[t][s];
  float v = -INFINITY;
  const int row = key != 0 ? qwen4exp_screen::NominatedRow(key) : 0;
  if (key != 0)
    v = ExactLogit(w, {LaneInput(input + t * input_stride, lane)}, row, lane,
                   dots, prods);
  if (lane == 0) {
    scratch->best[t][s] = 0;
    scratch->exact[t][s] = qwen4exp_screen::NomineeLogit(selections[t], mask_words, rows, row, v);
  }
}

/// Block i: the exact logit of head row list[i].
__global__ __launch_bounds__(32) void ListedRowsKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    const int32_t* __restrict__ list, float* __restrict__ out) {
  __shared__ int dots[kSubs];
  __shared__ float prods[kSubs];
  const int lane = threadIdx.x;
  const float v = ExactLogit(w, {LaneInput(input, lane)}, list[blockIdx.x],
                             lane, dots, prods);
  if (lane == 0)
    out[blockIdx.x] = v;
}

constexpr int kRescoreRows = 32;

/// One wave per kRescoreRows head rows: every row not left out whose bound
/// reaches an input's threshold (or is NaN) is computed exactly and kept when
/// its logit reaches it too.
template <int tokens>
__global__ __launch_bounds__(32) void RescoreKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    const float* __restrict__ bounds, ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, Entry* __restrict__ kept,
    int rows, int input_stride) {
  __shared__ int dots[kSubs * tokens];
  __shared__ float prods[kSubs * tokens];
  const int lane = threadIdx.x;
  qwen4exp_screen::RescoreWave wave(tokens, bounds, selections, mask_words,
                                    scratch->threshold, rows, blockIdx.x,
                                    gridDim.x, lane);
  if (wave.pending == 0)
    return;
  LaneInput x[tokens];
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    x[t] = LaneInput(input + t * input_stride, lane);
  while (wave.pending != 0) {
    uint32_t inputs;
    const int r = wave.Next(&inputs);
    const float v = ExactLogit<tokens>(w, x, r, lane, dots, prods);
    if (lane < tokens && (inputs >> lane & 1u) != 0)
      qwen4exp_screen::Keep(scratch, kept, lane, r, v);
  }
}

/// The head's values for its sketch.
struct PlanarBlocks {
  __device__ __forceinline__ static void Block(const void* w, int row, int b,
                                               int, float (&v)[32]) {
    const auto r = q6p::RowOf(w, row);
#pragma unroll
    for (int j = 0; j < 32; ++j)
      v[j] = q6p::Value(r, 32 * b + j);
  }
};

template <int tokens>
void LaunchScreen(const uint8_t* w, const void* sketch, const block_q8_1* x,
                  float* out, ScreenScratch* scratch, int rows,
                  const Selection* selections, const unsigned* masks,
                  Entry* kept, hipStream_t stream) {
  constexpr int kWaveRows = tokens == 1 ? 8 : 4;
  constexpr int kBlockRows = kScreenWaves * kWaveRows;
  constexpr size_t kLds = tokens > 1 ? sizeof(ScreenStage<tokens>) : 0;
  if (sketch != nullptr)
    qwen4exp_sketch::LaunchScreen<tokens>(sketch, x, out, scratch, rows,
                                          q6p::kCols, selections, masks,
                                          kInputBlocks, stream);
  else
    ScreenKernel<tokens, kWaveRows>
      <<<(rows + kBlockRows - 1) / kBlockRows, 32 * kScreenWaves, kLds,
         stream>>>(w, x, out, scratch, selections, masks, rows,
                    kInputBlocks);
  NomineeKernel<<<dim3(kShards, tokens), 32, 0, stream>>>(
      w, x, scratch, selections, masks, rows, kInputBlocks);
  qwen4exp_screen::ThresholdKernel<<<tokens, kShards, 0, stream>>>(
      scratch, selections, kept);
  RescoreKernel<tokens>
      <<<(rows + kRescoreRows - 1) / kRescoreRows, 32, 0, stream>>>(
          w, x, out, scratch, selections, masks, kept, rows, kInputBlocks);
}

bool PlanarShape(const void* W, int M, int K) {
  const auto& device = ggml_hip_info().devices[ggml_hip_get_device()];
  return W != nullptr && M >= 256 && M % q6p::kGroupRows == 0 &&
         K == q6p::kCols && reinterpret_cast<uintptr_t>(W) % 128 == 0 &&
         (device.cc == GGML_HIP_CC_OFFSET_AMD + 0x1151 ||
          GGML_HIP_CC_IS_RDNA4(device.cc)) &&
         device.warp_size == 32;
}

}  // namespace
}  // namespace qwen4exp_mmq

using qwen4exp_mmq::block_q8_1;
namespace screen = qwen4exp_mmq::qwen4exp_screen;

extern "C" int qwen4exp_mmq_q6_Kp_convertible(const void* W, int M, int K) {
  return qwen4exp_mmq::PlanarShape(W, M, K) ? 1 : 0;
}

extern "C" int qwen4exp_mmq_q6_Kp_convert(void* W, int M, int K,
                                          hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K))
    return -1;
  qwen4exp_mmq::ConvertKernel
      <<<M / qwen4exp_mmq::q6p::kGroupRows, 256, 0, stream>>>(
          static_cast<uint8_t*>(W));
  return hipGetLastError() == hipSuccess &&
                 hipStreamSynchronize(stream) == hipSuccess
             ? 0
             : -3;
}

extern "C" int qwen4exp_mmq_q6_Kp_head_preq(const void* W, const void* X_q8,
                                            float* out, int M, int N, int K,
                                            hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      out == nullptr || N < 1 || N > qwen4exp_mmq::kMaxInputs)
    return -1;
  constexpr int stride = qwen4exp_mmq::kInputBlocks;
  const auto* w = static_cast<const uint8_t*>(W);
  const auto* x = static_cast<const block_q8_1*>(X_q8);
  if (N == 1)
    qwen4exp_mmq::ChainKernel<1, 32, 8><<<(M + 31) / 32, 256, 0, stream>>>(
        w, x, out, M, stride);
  else if (N == 2)
    qwen4exp_mmq::ChainKernel<2, 16, 8><<<(M + 15) / 16, 256, 0, stream>>>(
        w, x, out, M, stride);
  else if (N == 3)
    qwen4exp_mmq::ChainKernel<3, 8, 4><<<(M + 7) / 8, 128, 0, stream>>>(
        w, x, out, M, stride);
  else if (N <= 16)
    qwen4exp_mmq::WaveKernel<1><<<(M + 15) / 16, 32, 0, stream>>>(
        w, x, out, M, stride, N);
  else
    qwen4exp_mmq::WaveKernel<2><<<(M + 15) / 16, 64, 0, stream>>>(
        w, x, out, M, stride, N);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q6_Kp_head_rows_preq(
    const void* W, const void* X_q8, int M, int K, const int32_t* rows,
    int count, float* logits, hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      rows == nullptr || logits == nullptr || count < 1)
    return -1;
  qwen4exp_mmq::ListedRowsKernel<<<count, 32, 0, stream>>>(
      static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8),
      rows, logits);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q6_Kp_head_sketch(const void* W, int M, int K,
                                              void* sketch,
                                              hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || sketch == nullptr)
    return -1;
  if (!qwen4exp_mmq::qwen4exp_sketch::Supported(M, K))
    return 1;
  return qwen4exp_mmq::qwen4exp_sketch::Build<qwen4exp_mmq::PlanarBlocks>(
      W, M, K, sketch, stream);
}

extern "C" int qwen4exp_mmq_q6_Kp_screen_head_preq(
    const void* W, const void* sketch, const void* X_q8, float* bounds,
    void* scratch, int M,
    int N, int K, const qwen4exp_mmq_screen_selection* selections,
    const unsigned* masks, qwen4exp_mmq_screen_entry* kept,
    hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      bounds == nullptr || scratch == nullptr || selections == nullptr ||
      masks == nullptr || kept == nullptr || N < 1 ||
      N > qwen4exp_mmq::kMaxTokens)
    return -1;
  const auto* w = static_cast<const uint8_t*>(W);
  const auto* x = static_cast<const block_q8_1*>(X_q8);
  auto* s = static_cast<screen::Scratch*>(scratch);
  switch (N) {
#define GUFO_SCREEN_CASE(n)                                                    \
  case n:                                                                      \
    qwen4exp_mmq::LaunchScreen<n>(w, sketch, x, bounds, s, M, selections,      \
                                  masks, kept, stream);                        \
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
  }
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
