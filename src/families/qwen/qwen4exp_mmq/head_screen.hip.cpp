// The planar Q8_0 output head (q8_planar.hpp, qwen4exp_mmq.h) and its
// screen: the codes' upper nibbles bound every logit, and only the rows that
// can be among a row's `top` largest get the exact logit of
// qwen4exp_mmq_q8_0_dense_vec_preq. The launch returns those that reach its
// threshold, so each row's top-k selection (ties included), and the logits
// it selects, are those of the full head. The screen needs no bytes beyond
// the head's own.
//
// Bound. A code q = 16 hi + lo (hi its signed upper nibble, lo in [0, 15])
// is screened as 16 hi + 7.5, so with x the dequantized Q8_1 input and d a
// block's scale, the block's error is d sum_j (lo_j - 7.5) x_j. It is at
// most d min(n_c |x_b|_2, 7.5 |x_b|_1): Cauchy-Schwarz with the norm n_c of
// the block's error code c (q8_planar.hpp), and Hoelder with |lo - 7.5| <=
// 7.5. The full head's float logit lies within kRoundingMargin sum_b
// |w8_b| |x_b| of w8.x, and the screen's within kRoundingMargin sum_b |ws_b|
// |x_b| of ws.x: both sum a few dozen products of exact integer block dots
// per lane and reduction level (about 2^-24 each), far below that margin;
// |w8_b| <= 127 sqrt(32) d and |ws_b| <= 120.5 sqrt(32) d. kBoundMargin of
// the sums covers the float arithmetic of the bound itself.
//
// Threshold. Each of kShards shards nominates its best screened row; the
// `top`-th largest full head logit among those distinct rows is at most the
// row's `top`-th largest logit. A row whose bound stays below it can be
// neither among the `top` largest nor tied with the last of them; every
// other row (NaN bounds too) is computed exactly. Only finite logits count:
// the host selections skip infinite ones. A selection may also stop `span`
// below the best nominee, before its `top`-th row: the host then proves that
// the rows below the threshold cannot change what it selects
// (screened_row.hpp).
//
// Penalties and grammars. A penalty lowers the logit of a quiet row by at
// most the selection's `penalty`: such a nominee counts that much less, so
// `top` rows still reach the threshold after their penalties. A quiet row is
// kept like any other when its logit reaches the threshold; below it, a
// penalty that only lowers it cannot select it. Rows a grammar excludes neither
// nominate nor are kept.
#include "qwen4exp_mmq.h"
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "head_screen.hpp"
#include "mmvq.hpp"
#include "q8_planar.hpp"
#include "vecdotq.hpp"
#include "head_sketch.hpp"

namespace {

namespace q8p = qwen4exp_q8p;

constexpr int kScreenWaves = 8;
/// Head rows per wave: fewer when long rows and many inputs would share the
/// registers.
constexpr int ScreenWaveRows(int tokens, int lane_blocks) {
  if (lane_blocks > 3)
    return tokens > 2 ? 1 : 4;
  return tokens > 4 && lane_blocks > 2 ? 2 : 4;
}
constexpr int kScreenMaxTokens = qwen4exp_screen::kMaxTokens;
constexpr int kPlanarMaxBlocks = 128;  // K <= 4096 (LDS rows and inputs)
using qwen4exp_screen::Entry;
using qwen4exp_screen::kShards;
using qwen4exp_screen::Selection;
using ScreenScratch = qwen4exp_screen::Scratch;
constexpr float kRoundingMargin = 1e-5f;
/// kRoundingMargin (|w8_b| + |ws_b|) / (d |x_b|): (127 + 120.5) sqrt(32).
constexpr float kRoundingSlack = kRoundingMargin * 247.5f * 5.65686f;
constexpr float kBoundMargin = 2e-5f;

/// Sets *flag when a Q8_0 scale leaves the planar layout no code bits (a
/// negative or non-finite scale, or one of 2^-7 or more).
__global__ __launch_bounds__(256) void PlanarCheckKernel(
    const block_q8_0* __restrict__ w, size_t count, int* __restrict__ flag) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && (__half_as_ushort(w[i].d) & 0xE000u) != 0)
    atomicOr(flag, 1);
}

/// Block `group`: the group's Q8_0 rows (LDS), rewritten in place in the
/// planar layout with each block's error code; a thread per (row, block).
__global__ __launch_bounds__(256) void PlanarConvertKernel(
    uint8_t* __restrict__ w, int blocks) {
  extern __shared__ block_q8_0 src[];
  const int g = q8p::GroupRows(blocks);
  const int bytes = 34 * blocks * g;
  uint8_t* base = w + static_cast<size_t>(blockIdx.x) * bytes;
  for (int i = threadIdx.x; i < bytes; i += blockDim.x)
    reinterpret_cast<uint8_t*>(src)[i] = base[i];
  __syncthreads();
  for (int i = threadIdx.x; i < g * blocks; i += blockDim.x) {
    const int r = i / blocks;
    const int b = i % blocks;
    const block_q8_0& blk = src[i];
    uint8_t* hi = base + q8p::PlaneOffset(r, blocks) + 256 * (b / 8) + 16 * (b % 8);
    uint8_t* lo = hi + 128;
    int s4 = 0;
    // Byte j of the planes is word j / 4, byte j % 4: codes j and 16 + j.
    for (int j = 0; j < 16; ++j) {
      const uint8_t a = static_cast<uint8_t>(blk.qs[j]);
      const uint8_t c = static_cast<uint8_t>(blk.qs[16 + j]);
      hi[j] = static_cast<uint8_t>((a >> 4) | (c & 0xF0u));
      lo[j] = static_cast<uint8_t>((a & 0x0Fu) | (c << 4));
      const int la = 2 * (a & 0x0F) - 15;
      const int lc = 2 * (c & 0x0F) - 15;
      s4 += la * la + lc * lc;
    }
    int code = 7;
    for (int c = 6; c >= 0; --c)
      if (s4 <= q8p::kPlanarCodeThreshold[c])
        code = c;
    *reinterpret_cast<uint16_t*>(base + q8p::ScaleOffset(r, b, blocks)) =
        static_cast<uint16_t>(__half_as_ushort(blk.d) |
                              (static_cast<unsigned>(code) << 13));
  }
}

/// Row `row` of a planar head as Q8_0 blocks at dst (thread per block).
__global__ __launch_bounds__(128) void PlanarRowKernel(
    const uint8_t* __restrict__ w, int blocks, int row,
    uint8_t* __restrict__ dst) {
  const int b = threadIdx.x;
  if (b >= blocks)
    return;
  const auto r = q8p::RowOf(w, row, blocks);
  const uint16_t d = q8p::ScaleBits(r, b) & 0x1FFFu;
  uint8_t* out = dst + 34 * b;
  out[0] = static_cast<uint8_t>(d);
  out[1] = static_cast<uint8_t>(d >> 8);
  for (int j = 0; j < 32; ++j)
    out[2 + j] = static_cast<uint8_t>(q8p::CodeByte(r, b, j));
}

/// Bounds of `tokens` caller-quantized rows (inputs staged in LDS) for
/// ScreenWaveRows head rows per wave, written to out[t][row]; each
/// block's best nominee per token goes to its shard's 64-bit word (screen
/// order, then the lowest row).
/// `kLaneBlocks` is the most blocks of a row that a lane takes.
template <int tokens, int kLaneBlocks>
__global__ __launch_bounds__(32 * kScreenWaves) void ScreenKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, int blocks,
    int input_stride, int out_stride) {
  // The inputs' quants as [tokens][2][blocks] 16-byte halves (lane b reads
  // block b: consecutive banks), then as [tokens][blocks] each block's scale,
  // sum term (as bits), norm and Hoelder bound with the rounding slack.
  extern __shared__ int4 screen_lds[];
  int4* xq = screen_lds;
  float4* scalars = reinterpret_cast<float4*>(screen_lds + tokens * blocks * 2);
  __shared__ float norms[8];
  __shared__ unsigned long long block_best[kScreenWaves][tokens];
  __shared__ uint32_t nominating[tokens], quieted[tokens];
  constexpr int kWaveRows = ScreenWaveRows(tokens, kLaneBlocks);
  // The block's rows lie in one mask word, read before the weights: loads
  // return in order.
  static_assert(kScreenWaves * kWaveRows <= 32);
  const int block_row = blockIdx.x * kScreenWaves * kWaveRows;
  if (threadIdx.x < tokens) {
    const Selection& s = selections[threadIdx.x];
    const int base = block_row / 32 * 32;
    nominating[threadIdx.x] =
        qwen4exp_screen::AllowedRows(s, mask_words, rows, base);
    quieted[threadIdx.x] = qwen4exp_screen::QuietRows(s, mask_words, rows, base);
  }
  if (threadIdx.x < 8)
    norms[threadIdx.x] = q8p::kPlanarCodeNorm[threadIdx.x] + kRoundingSlack;
  for (int i = threadIdx.x; i < tokens * blocks; i += blockDim.x) {
    const int t = i / blocks;
    const int b = i % blocks;
    const block_q8_1& x = input[t * input_stride + b];
    int4 halves[2];
    __builtin_memcpy(halves, x.qs, sizeof(halves));
    xq[(t * 2) * blocks + b] = halves[0];
    xq[(t * 2 + 1) * blocks + b] = halves[1];
    const float d = __low2float(x.ds);
    int sum = 0, q1 = 0, q2 = 0;
    for (int j = 0; j < QK8_1; ++j) {
      const int q = x.qs[j];
      sum += q;
      q1 += abs(q);
      q2 += q * q;
    }
    // 2 sum_j (16 hi_j + 7.5) q_j = 32 sum_j u_j q_j - 241 sum_j q_j, with
    // u = hi + 8 the unsigned upper nibble.
    const float x2 = fabsf(d) * sqrtf(static_cast<float>(q2));
    const float x1 = 7.5f * fabsf(d) * static_cast<float>(q1);
    scalars[i] =
        make_float4(d, __int_as_float(-241 * sum), x2, x1 + kRoundingSlack * x2);
  }
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row0 = block_row + wave * kWaveRows;
  // Every row's loads first: a lane reads 18 bytes per block.
  uint4 hi[kWaveRows][kLaneBlocks];
  float d[kWaveRows][kLaneBlocks];
  float norm[kWaveRows][kLaneBlocks];
#pragma unroll
  for (int r = 0; r < kWaveRows; ++r) {
    const auto rb = q8p::RowOf(w, min(row0 + r, rows - 1), blocks);
#pragma unroll
    for (int i = 0; i < kLaneBlocks; ++i) {
      // A lane past the row's end adds nothing.
      const bool mine = lane + 32 * i < blocks;
      const int b = min(lane + 32 * i, blocks - 1);
      hi[r][i] = *reinterpret_cast<const uint4*>(q8p::HiAt(rb, b));
      const uint16_t bits = q8p::ScaleBits(rb, b);
      d[r][i] = mine ? __half2float(q8p::Scale(bits)) : 0.0f;
      norm[r][i] = norms[q8p::Code(bits)];
    }
  }
  constexpr int kGroup = qwen4exp_screen::GroupInputs(tokens);
#pragma unroll 1
  for (int g = 0; g < tokens; g += kGroup) {
    qwen4exp_screen::Finish<kGroup> finish;
    const int input = g + finish.Input(lane);
    const uint32_t nominates =
        input < tokens ? nominating[input] >> (row0 % 32) : 0u;
    const uint32_t quiet = input < tokens ? quieted[input] >> (row0 % 32) : 0u;
    const float penalty = quiet != 0 ? selections[input].penalty : 0.0f;
#pragma unroll
    for (int r = 0; r < kWaveRows; ++r) {
      float acc[kGroup], slack[kGroup];
#pragma unroll
      for (int t = 0; t < kGroup; ++t)
        acc[t] = slack[t] = 0.0f;
#pragma unroll
      for (int i = 0; i < kLaneBlocks; ++i) {
        const int b = min(lane + 32 * i, blocks - 1);
        const uint4 h = hi[r][i];
        const uint32_t words[4] = {h.x, h.y, h.z, h.w};
        int lo[4], up[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          lo[k] = static_cast<int>((words[k] & 0x0F0F0F0Fu) ^ 0x08080808u);
          up[k] =
              static_cast<int>(((words[k] >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u);
        }
#pragma unroll
        for (int t = 0; t < kGroup; ++t) {
          // The last group repeats the last input past the end.
          const int at = min(g + t, tokens - 1);
          const int4 xa = xq[(at * 2) * blocks + b];
          const int4 xb = xq[(at * 2 + 1) * blocks + b];
          const float4 f = scalars[at * blocks + b];
          const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
          int sumi = 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            sumi = ggml_hip_dp4a(lo[k], xv[k], sumi);
            sumi = ggml_hip_dp4a(up[k], xv[4 + k], sumi);
          }
          const int j = 32 * sumi + __float_as_int(f.y);
          acc[t] = fmaf(d[r][i] * f.x, static_cast<float>(j), acc[t]);
          slack[t] = fmaf(d[r][i], fminf(norm[r][i] * f.z, f.w), slack[t]);
        }
      }
      finish.Row(acc, slack, lane, input, input < tokens && row0 + r < rows,
                 row0 + r, kBoundMargin, out, out_stride, ((nominates >> r) & 1u) != 0, ((quiet >> r) & 1u) != 0 ? penalty : 0.0f);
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

/// The full head's logits of one row for `tokens` inputs (lane 0 holds
/// them): mul_mat_vec_q8's loop, arithmetic and reduction (one wave per
/// row), which every width of qwen4exp_mmq_q8_0_dense_vec_preq keeps per
/// input.
template <int tokens>
__device__ __forceinline__ void ExactLogits(const uint8_t* __restrict__ w,
                                            const block_q8_1* __restrict__ x,
                                            int row, int blocks,
                                            int input_stride, int lane,
                                            float (&sum)[tokens]) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const auto rb = q8p::RowOf(w, row, blocks);
  const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    sum[t] = 0.0f;
  for (int kbx = lane / (qi / vdr); kbx < blocks; kbx += blocks_per_iter) {
    int v[vdr];
    q8p::CodePair(rb, kbx, kqs, v);
    const float d = __half2float(q8p::Scale(q8p::ScaleBits(rb, kbx)));
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      const block_q8_1* y = x + t * input_stride + kbx;
      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[i], get_int_b4(y->qs, kqs + i), sumi);
      // The full head's form (mul_mat_vec_q8_ahead): d0 * sumi, then one fma
      // with d1 into the sum, kept from contracting otherwise.
      float p = d * static_cast<float>(sumi);
      asm volatile("" : "+v"(p));
      sum[t] = __builtin_fmaf(p, __half2float(__low2half(y->ds)), sum[t]);
      asm volatile("" : "+v"(sum[t]));
    }
  }
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    sum[t] = warp_reduce_sum<32>(sum[t]);
}

/// Block (s, t): the exact logit of shard s's best screened row for input
/// t (-inf for none, or a nonfinite one), less its penalty. Clears the
/// shard's word.
__global__ __launch_bounds__(32) void ScreenNomineeKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, int blocks,
    int input_stride) {
  const int lane = threadIdx.x;
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const unsigned long long key = scratch->best[t][s];
  float v[1] = {-INFINITY};
  int row = 0;
  if (key != 0) {
    row = qwen4exp_screen::NominatedRow(key);
    ExactLogits<1>(w, input + t * input_stride, row, blocks, input_stride,
                   lane, v);
  }
  if (lane == 0) {
    scratch->best[t][s] = 0;
    scratch->exact[t][s] = qwen4exp_screen::NomineeLogit(selections[t], mask_words, rows, row, v[0]);
  }
}

/// Block i: the exact logit of head row list[i].
__global__ __launch_bounds__(32) void ListedRowsKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    const int32_t* __restrict__ list, float* __restrict__ out, int blocks) {
  float v[1];
  ExactLogits<1>(w, input, list[blockIdx.x], blocks, 0, threadIdx.x, v);
  if (threadIdx.x == 0)
    out[blockIdx.x] = v[0];
}

/// One wave per kRescoreRows head rows: every row not left out whose bound
/// reaches an input's threshold (or is NaN) is computed exactly and kept when
/// its logit reaches it too.
constexpr int kRescoreRows = 32;

template <int tokens>
__global__ __launch_bounds__(32) void ScreenRescoreKernel(
    const uint8_t* __restrict__ w, const void* __restrict__ sketch,
    const block_q8_1* __restrict__ input,
    const float* __restrict__ bounds, ScreenScratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, Entry* __restrict__ kept,
    int rows, int blocks, int input_stride) {
  const int lane = threadIdx.x;
  qwen4exp_screen::RescoreWave wave(tokens, bounds, selections, mask_words,
                                    scratch->threshold, rows, blockIdx.x,
                                    gridDim.x, lane);
  while (wave.pending != 0) {
    uint32_t inputs;
    const int r = wave.Next(&inputs);
    if (sketch != nullptr) {
      inputs = qwen4exp_sketch::SecondScreen(
          qwen4exp_sketch::View(sketch, rows, 32 * blocks), bounds, scratch,
          rows, blocks, r, inputs, lane);
      if (inputs == 0)
        continue;
    }
    float v[tokens];
    ExactLogits<tokens>(w, input, r, blocks, input_stride, lane, v);
    if (lane != 0)
      continue;
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      if ((inputs >> t & 1u) != 0)
        qwen4exp_screen::Keep(scratch, kept, t, r, v[t]);
  }
}

/// The head's values for its sketch.
struct PlanarBlocks {
  __device__ __forceinline__ static void Block(const void* w, int row, int b,
                                               int blocks, float (&v)[32]) {
    const auto r = q8p::RowOf(w, row, blocks);
    const float d = __half2float(q8p::Scale(q8p::ScaleBits(r, b)));
#pragma unroll
    for (int j = 0; j < 32; ++j)
      v[j] = d * static_cast<float>(
                     static_cast<int8_t>(q8p::CodeByte(r, b, j)));
  }
};

template <int tokens>
void LaunchScreen(const uint8_t* w, const void* sketch, const block_q8_1* x,
                  float* out, ScreenScratch* scratch, int rows, int k,
                  const Selection* selections, const unsigned* masks,
                  Entry* kept, int input_stride, hipStream_t stream,
                  qwen4exp_mmq_progress* progress) {
  const int blocks = k / QK8_0;
  const size_t lds = static_cast<size_t>(tokens) * blocks *
                     (2 * sizeof(int4) + sizeof(float4));
  const auto screen = [&]<int kLaneBlocks>() {
    constexpr int kBlockRows =
        kScreenWaves * ScreenWaveRows(tokens, kLaneBlocks);
    ScreenKernel<tokens, kLaneBlocks>
        <<<(rows + kBlockRows - 1) / kBlockRows, 32 * kScreenWaves,
           lds, stream>>>(w, x, out, scratch, selections, masks, rows, blocks,
                          input_stride, rows);
  };
  if (sketch != nullptr)
    qwen4exp_sketch::LaunchScreen<tokens>(sketch, x, out, scratch, rows, k,
                                          selections, masks, input_stride,
                                          stream, progress);
  else if (blocks <= 64)
    screen.template operator()<2>();
  else if (blocks <= 96)
    screen.template operator()<3>();
  else
    screen.template operator()<4>();
  ScreenNomineeKernel<<<dim3(kShards, tokens), 32, 0, stream>>>(
      w, x, scratch, selections, masks, rows, blocks, input_stride);
  qwen4exp_screen::ThresholdKernel<<<tokens, kShards, 0, stream>>>(
      scratch, selections, kept);
  ScreenRescoreKernel<tokens>
      <<<(rows + kRescoreRows - 1) / kRescoreRows, 32, 0, stream>>>(
          w, sketch, x, out, scratch, selections, masks, kept, rows, blocks,
          input_stride);
}

bool PlanarShape(const void* W, int M, int K) {
  return W != nullptr && M >= 256 && K > 0 && K % 256 == 0 &&
         K / QK8_0 <= kPlanarMaxBlocks &&
         M % q8p::GroupRows(K / QK8_0) == 0 &&
         reinterpret_cast<uintptr_t>(W) % 128 == 0;
}

}  // namespace
}  // namespace qwen4exp_mmq

using qwen4exp_mmq::block_q8_0;
using qwen4exp_mmq::block_q8_1;

extern "C" int qwen4exp_mmq_q8_0p_convertible(const void* W, int M, int K,
                                              hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K))
    return 1;
  const int blocks = K / QK8_0;
  const size_t count = static_cast<size_t>(M) * blocks;
  int* flag = nullptr;
  if (hipMalloc(&flag, sizeof(int)) != hipSuccess)
    return -2;
  int host = 0;
  bool ok = hipMemsetAsync(flag, 0, sizeof(int), stream) == hipSuccess;
  if (ok) {
    qwen4exp_mmq::PlanarCheckKernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const block_q8_0*>(W), count, flag);
    ok = hipGetLastError() == hipSuccess &&
         hipMemcpyAsync(&host, flag, sizeof(int), hipMemcpyDeviceToHost,
                        stream) == hipSuccess &&
         hipStreamSynchronize(stream) == hipSuccess;
  }
  (void)hipFree(flag);
  if (!ok)
    return -3;
  return host != 0 ? 1 : 0;
}

extern "C" int qwen4exp_mmq_q8_0p_convert(void* W, int M, int K,
                                          hipStream_t stream) {
  const int status = qwen4exp_mmq_q8_0p_convertible(W, M, K, stream);
  if (status != 0)
    return status;
  const int blocks = K / QK8_0;
  const int g = qwen4exp_mmq::q8p::GroupRows(blocks);
  qwen4exp_mmq::PlanarConvertKernel<<<M / g, 256,
                                      static_cast<size_t>(34) * blocks * g,
                                      stream>>>(static_cast<uint8_t*>(W),
                                                blocks);
  return hipGetLastError() == hipSuccess &&
                 hipStreamSynchronize(stream) == hipSuccess
             ? 0
             : -3;
}

extern "C" int qwen4exp_mmq_q8_0p_dense_vec_preq(const void* W,
                                                 const void* X_q8,
                                                 float* out, int M, int N,
                                                 int K, hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      out == nullptr || N <= 0 || (N > 48 && N % 32 != 0))
    return -1;
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  qwen4exp_mmq::mul_mat_vec_q8p_dispatch(
      W, static_cast<const block_q8_1*>(X_q8), out, K, M, N, input_stride,
      stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q8_0p_row_to_q8_0(const void* W, int M, int K,
                                              int row, void* dst,
                                              hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || dst == nullptr || row < 0 ||
      row >= M)
    return -1;
  qwen4exp_mmq::PlanarRowKernel<<<1, 128, 0, stream>>>(
      static_cast<const uint8_t*>(W), K / QK8_0, row,
      static_cast<uint8_t*>(dst));
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q8_0p_head_rows_preq(
    const void* W, const void* X_q8, int M, int K, const int32_t* rows,
    int count, float* logits, hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      rows == nullptr || logits == nullptr || count < 1)
    return -1;
  qwen4exp_mmq::ListedRowsKernel<<<count, 32, 0, stream>>>(
      static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8),
      rows, logits, K / QK8_0);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" size_t qwen4exp_mmq_q8_0p_screen_scratch_bytes(void) {
  return sizeof(qwen4exp_mmq::ScreenScratch);
}

extern "C" int qwen4exp_mmq_q8_0p_screen_max_top(void) {
  return qwen4exp_mmq::qwen4exp_screen::kMaxTop;
}

extern "C" size_t qwen4exp_mmq_head_sketch_bytes(int M, int K) {
  return qwen4exp_mmq::qwen4exp_sketch::Supported(M, K)
             ? qwen4exp_mmq::qwen4exp_sketch::View::Bytes(M, K)
             : 0;
}

extern "C" int qwen4exp_mmq_q8_0p_head_sketch(const void* W, int M, int K,
                                              void* sketch,
                                              hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || sketch == nullptr)
    return -1;
  if (!qwen4exp_mmq::qwen4exp_sketch::Supported(M, K))
    return 1;
  return qwen4exp_mmq::qwen4exp_sketch::Build<qwen4exp_mmq::PlanarBlocks>(
      W, M, K, sketch, stream);
}

extern "C" int qwen4exp_mmq_q8_0p_screen_head_preq(
    const void* W, const void* sketch, const void* X_q8, float* bounds,
    void* scratch, int M,
    int N, int K, const qwen4exp_mmq_screen_selection* selections,
    const unsigned* masks, qwen4exp_mmq_screen_entry* kept,
    hipStream_t stream, qwen4exp_mmq_progress* progress) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      bounds == nullptr || scratch == nullptr || selections == nullptr ||
      masks == nullptr || kept == nullptr || N < 1 ||
      N > qwen4exp_mmq::kScreenMaxTokens)
    return -1;
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  const auto* w = static_cast<const uint8_t*>(W);
  const auto* x = static_cast<const block_q8_1*>(X_q8);
  auto* s = static_cast<qwen4exp_mmq::ScreenScratch*>(scratch);
  switch (N) {
#define GUFO_SCREEN_CASE(n)                                                \
  case n:                                                                  \
    qwen4exp_mmq::LaunchScreen<n>(w, sketch, x, bounds, s, M, K,           \
                                  selections, masks, kept, input_stride,   \
                                  stream, progress); \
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
