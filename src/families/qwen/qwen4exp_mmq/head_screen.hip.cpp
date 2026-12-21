// The planar Q8_0 output head (q8_planar.hpp, qwen4exp_mmq.h) and its
// screen: the codes' upper nibbles bound every logit, and only the rows that
// can be among a row's `top` largest get the exact logit of
// qwen4exp_mmq_q8_0_dense_vec_preq. Every other logit is -inf, so each
// row's top-k selection (ties included), and the logits it selects, are
// those of the full head. The screen needs no bytes beyond the head's own.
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
// the host selections skip infinite ones.
//
// Penalties. The rows of an `exact` mask (the tokens a selection may
// penalize) are always computed exactly and nominate nothing: every other
// row's selected value is its logit, so the threshold, the `top`-th largest
// logit among unpenalized rows, is at most the `top`-th largest selected
// value whatever the penalties do to the masked rows.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "mmvq.hpp"
#include "q8_planar.hpp"
#include "vecdotq.hpp"

namespace {

namespace q8p = qwen4exp_q8p;

constexpr int kScreenWaves = 8;
constexpr int kScreenRowsPerWave = 4;
constexpr int kScreenBlockRows = kScreenWaves * kScreenRowsPerWave;  // 32
constexpr int kScreenMaxTokens = 8;
constexpr int kPlanarMaxBlocks = 128;  // K <= 4096 (LDS rows and inputs)
/// Shards of the screen blocks: each nominates its best screened row, whose
/// exact logit is a threshold candidate.
constexpr int kShards = 256;
constexpr int kScreenMaxTop = 64;
constexpr float kRoundingMargin = 1e-5f;
/// kRoundingMargin (|w8_b| + |ws_b|) / (d |x_b|): (127 + 120.5) sqrt(32).
constexpr float kRoundingSlack = kRoundingMargin * 247.5f * 5.65686f;
constexpr float kBoundMargin = 2e-5f;

/// Device words of the screen scratch: each shard's best row per token
/// (zero between launches: the nominee kernel takes and clears them), its
/// exact logit, and each token's threshold.
struct ScreenScratch {
  unsigned long long best[kScreenMaxTokens][kShards];
  float exact[kScreenMaxTokens][kShards];
  float threshold[kScreenMaxTokens];
};

/// Order-preserving unsigned image of a float: a larger float, a larger
/// word, and every float above 0 (the empty word).
__device__ __forceinline__ uint32_t Order(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

/// Bit `row` of a row mask (none without one).
__device__ __forceinline__ bool InMask(const unsigned* __restrict__ mask,
                                       int row) {
  return mask != nullptr && ((mask[row / 32] >> (row % 32)) & 1u) != 0;
}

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
/// kScreenRowsPerWave head rows per wave, written to out[t][row]; each
/// block's best screened row per token goes to its shard's 64-bit word
/// (screen order, then the lowest row) unless it is a row of `exact`.
template <int tokens>
__global__ __launch_bounds__(32 * kScreenWaves) void ScreenKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, ScreenScratch* __restrict__ scratch,
    const unsigned* __restrict__ exact, int rows, int blocks,
    int input_stride, int out_stride) {
  // The inputs' quants as [tokens][2][blocks] 16-byte halves (lane b reads
  // block b: consecutive banks), then [tokens][blocks] scales, sum terms
  // and norms.
  extern __shared__ int4 screen_lds[];
  int4* xq = screen_lds;
  float* xd = reinterpret_cast<float*>(screen_lds + tokens * blocks * 2);
  int* xs = reinterpret_cast<int*>(xd + tokens * blocks);
  float* x2 = reinterpret_cast<float*>(xs + tokens * blocks);
  float* x1 = x2 + tokens * blocks;
  __shared__ float norms[8];
  __shared__ unsigned long long block_best[kScreenWaves][tokens];
  if (threadIdx.x < 8)
    norms[threadIdx.x] = q8p::kPlanarCodeNorm[threadIdx.x];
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
    xd[i] = d;
    // 2 sum_j (16 hi_j + 7.5) q_j = 32 sum_j u_j q_j - 241 sum_j q_j, with
    // u = hi + 8 the unsigned upper nibble.
    xs[i] = -241 * sum;
    x2[i] = fabsf(d) * sqrtf(static_cast<float>(q2));
    x1[i] = 7.5f * fabsf(d) * static_cast<float>(q1);
  }
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  unsigned long long best[tokens];
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    best[t] = 0;
  const int row0 = blockIdx.x * kScreenBlockRows + wave * kScreenRowsPerWave;
  for (int r = 0; r < kScreenRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    const auto rb = q8p::RowOf(w, row, blocks);
    float acc[tokens] = {};
    float slack[tokens] = {};
    for (int b = lane; b < blocks; b += 32) {
      const uint4 h = *reinterpret_cast<const uint4*>(q8p::HiAt(rb, b));
      const uint16_t bits = q8p::ScaleBits(rb, b);
      const float d = __half2float(q8p::Scale(bits));
      const float n = norms[q8p::Code(bits)];
      const uint32_t words[4] = {h.x, h.y, h.z, h.w};
      int lo[4], hi[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo[i] = static_cast<int>((words[i] & 0x0F0F0F0Fu) ^ 0x08080808u);
        hi[i] = static_cast<int>(((words[i] >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u);
      }
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        const int i = t * blocks + b;
        const int4 xa = xq[(t * 2) * blocks + b];
        const int4 xb = xq[(t * 2 + 1) * blocks + b];
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          sumi = ggml_hip_dp4a(lo[k], xv[k], sumi);
          sumi = ggml_hip_dp4a(hi[k], xv[4 + k], sumi);
        }
        const int j = 32 * sumi + xs[i];
        acc[t] = fmaf(d * xd[i], static_cast<float>(j), acc[t]);
        slack[t] = fmaf(d, fminf(n * x2[i], x1[i]) + kRoundingSlack * x2[i],
                        slack[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      const float v = 0.5f * warp_reduce_sum<32>(acc[t]);
      const float c = warp_reduce_sum<32>(slack[t]);
      if (lane == 0) {
        out[static_cast<size_t>(t) * out_stride + row] =
            v + c + kBoundMargin * (fabsf(v) + c);
        // A NaN screen value, or a row of `exact`, nominates nothing.
        if (v == v && !InMask(exact, row)) {
          const unsigned long long key =
              (static_cast<unsigned long long>(Order(v)) << 32) |
              (0xFFFFFFFFu - static_cast<uint32_t>(row));
          best[t] = max(best[t], key);
        }
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      block_best[wave][t] = best[t];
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
/// t (-inf for none, or a nonfinite one). Clears the shard's word.
__global__ __launch_bounds__(32) void ScreenNomineeKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    ScreenScratch* __restrict__ scratch, int blocks, int input_stride) {
  const int lane = threadIdx.x;
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const unsigned long long key = scratch->best[t][s];
  float v[1] = {-INFINITY};
  if (key != 0) {
    const int row =
        static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(key));
    ExactLogits<1>(w, input + t * input_stride, row, blocks, input_stride,
                   lane, v);
  }
  if (lane == 0) {
    scratch->best[t][s] = 0;
    scratch->exact[t][s] = isfinite(v[0]) ? v[0] : -INFINITY;
  }
}

/// Block t: input t's threshold, the `top`-th (or `*top_word`-th) largest
/// nominee logit (-inf when fewer are finite).
__global__ __launch_bounds__(kShards) void ScreenThresholdKernel(
    ScreenScratch* __restrict__ scratch, int top,
    const unsigned* __restrict__ top_word) {
  __shared__ float e[kShards];
  if (top_word != nullptr)
    top = static_cast<int>(min(max(*top_word, 1u),
                               static_cast<unsigned>(kScreenMaxTop)));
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

/// One wave per kRescoreRows head rows: a row of `exact`, or whose bound
/// reaches some input's threshold (or is NaN), gets every input's exact
/// logit, the others -inf.
constexpr int kRescoreRows = 16;

template <int tokens>
__global__ __launch_bounds__(32) void ScreenRescoreKernel(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ input,
    float* __restrict__ out, const ScreenScratch* __restrict__ scratch,
    const unsigned* __restrict__ exact, int rows, int blocks,
    int input_stride, int out_stride) {
  const int lane = threadIdx.x;
  const int base = blockIdx.x * kRescoreRows;
  const int row = base + lane;
  const bool mine = lane < kRescoreRows && row < rows;
  bool candidate = mine && InMask(exact, row);
  if (mine && !candidate) {
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      const float bound = out[static_cast<size_t>(t) * out_stride + row];
      candidate = candidate || !(bound < scratch->threshold[t]);
    }
  }
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  if (mine && !candidate) {
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      out[static_cast<size_t>(t) * out_stride + row] = -INFINITY;
  }
  while (pending != 0) {
    const int r = base + __builtin_ctz(pending);
    pending &= pending - 1;
    float v[tokens];
    ExactLogits<tokens>(w, input, r, blocks, input_stride, lane, v);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < tokens; ++t)
        out[static_cast<size_t>(t) * out_stride + r] = v[t];
    }
  }
}

template <int tokens>
void LaunchScreen(const uint8_t* w, const block_q8_1* x, float* out,
                  ScreenScratch* scratch, int rows, int k, int top,
                  const unsigned* top_word, const unsigned* exact,
                  int input_stride, hipStream_t stream) {
  const int blocks = k / QK8_0;
  const size_t lds = static_cast<size_t>(tokens) * blocks *
                     (2 * sizeof(int4) + 3 * sizeof(float) + sizeof(int));
  ScreenKernel<tokens>
      <<<(rows + kScreenBlockRows - 1) / kScreenBlockRows, 32 * kScreenWaves,
         lds, stream>>>(w, x, out, scratch, exact, rows, blocks, input_stride,
                        rows);
  ScreenNomineeKernel<<<dim3(kShards, tokens), 32, 0, stream>>>(
      w, x, scratch, blocks, input_stride);
  ScreenThresholdKernel<<<tokens, kShards, 0, stream>>>(scratch, top,
                                                        top_word);
  ScreenRescoreKernel<tokens>
      <<<(rows + kRescoreRows - 1) / kRescoreRows, 32, 0, stream>>>(
          w, x, out, scratch, exact, rows, blocks, input_stride, rows);
}

bool PlanarShape(const void* W, int M, int K) {
  return W != nullptr && M >= 256 && K > 0 && K % 256 == 0 &&
         K / QK8_0 <= kPlanarMaxBlocks &&
         M % q8p::GroupRows(K / QK8_0) == 0 &&
         reinterpret_cast<uintptr_t>(W) % 128 == 0;
}

}  // namespace
}  // namespace qwen4exp_mmq

#include "qwen4exp_mmq.h"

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

extern "C" size_t qwen4exp_mmq_q8_0p_screen_scratch_bytes(void) {
  return sizeof(qwen4exp_mmq::ScreenScratch);
}

extern "C" int qwen4exp_mmq_q8_0p_screen_max_top(void) {
  return qwen4exp_mmq::kScreenMaxTop;
}

extern "C" int qwen4exp_mmq_q8_0p_screen_head_preq(
    const void* W, const void* X_q8, float* out, void* scratch, int M, int N,
    int K, int top, const unsigned* top_word, const unsigned* exact,
    hipStream_t stream) {
  if (!qwen4exp_mmq::PlanarShape(W, M, K) || X_q8 == nullptr ||
      out == nullptr || scratch == nullptr || N < 1 ||
      N > qwen4exp_mmq::kScreenMaxTokens || top < 1 ||
      top > qwen4exp_mmq::kScreenMaxTop)
    return -1;
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  const auto* w = static_cast<const uint8_t*>(W);
  const auto* x = static_cast<const block_q8_1*>(X_q8);
  auto* s = static_cast<qwen4exp_mmq::ScreenScratch*>(scratch);
  switch (N) {
#define GUFO_SCREEN_CASE(n)                                                \
  case n:                                                                  \
    qwen4exp_mmq::LaunchScreen<n>(w, x, out, s, M, K, top, top_word, exact, \
                                  input_stride, stream);                   \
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
