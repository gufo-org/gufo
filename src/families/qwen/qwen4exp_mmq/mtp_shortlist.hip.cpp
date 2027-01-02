// Two-stage MALL-resident MTP draft-head shortlist over a sketched output head
// (qwen4exp_mmq.h). Reuses head_sketch_'s rotated 1-bit sign codes (split into
// a 1,024-dim contiguous lead and a row-major remainder), rescores shortlisted
// rows plus each session's draft table directly from the target head (planar
// Q6_K, planar Q8_0, or BF16), and emits greedy token + calibrated softmax
// confidence and/or top-64 candidates for up to 8 sessions in one batched pass.
#include "qwen4exp_mmq.h"
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "common.hpp"
#include "head_screen.hpp"
#include "head_sketch.hpp"
#include "mmvq.hpp"
#include "q6k_planar.hpp"
#include "q8_planar.hpp"
#include "vecdotq.hpp"

namespace {

using qwen4exp_screen::Order;
using qwen4exp_sketch::CoarseInput;
using qwen4exp_sketch::Coef;
using qwen4exp_sketch::DotNibbles;
using qwen4exp_sketch::kBlock;
using qwen4exp_sketch::kBlockRows;
using qwen4exp_sketch::kCoarseClip;
using qwen4exp_sketch::kInputMax;
using qwen4exp_sketch::kRotateThreads;
using qwen4exp_sketch::View;

namespace q6p = qwen4exp_q6p;
namespace q8p = qwen4exp_q8p;

constexpr int kMaxTokens = QWEN4EXP_MMQ_MTP_MAX_TOKENS;
constexpr int kBuckets = QWEN4EXP_MMQ_MTP_BUCKETS;
constexpr int kPerBucket = QWEN4EXP_MMQ_MTP_PER_BUCKET;
constexpr int kShortlist = QWEN4EXP_MMQ_MTP_SHORTLIST;
constexpr int kCandidates = QWEN4EXP_MMQ_MTP_CANDIDATES;
constexpr int kMaxSteps = 20;  // K <= 2560
constexpr int kLeadSteps = 8;  // 1,024 rotated dims (12 MiB for 98,304 rows)
constexpr int kLeadDims = kLeadSteps * 128;
constexpr float kKeepStd = 0.85f;

/// Two-stage 1-bit prefix table built from head_sketch_'s rotated first codes:
/// - `lead`: [PaddedBlocks(prefix)][kLeadSteps][kBlockRows] uint4 (12 MiB for
///           98,304 rows)
/// - `rest`: [PaddedBlocks(prefix) * kBlockRows][kRestSteps] uint4, row-major
///           (128 B/row for K=2048, 192 B/row for K=2560)
struct TableView {
  const uint4* lead;
  const uint4* rest;
  __host__ __device__ static std::size_t PaddedBlocks(int prefix) {
    return (static_cast<std::size_t>(prefix) + kBlockRows - 1) / kBlockRows;
  }
  __host__ __device__ static std::size_t LeadBytes(int prefix) {
    return PaddedBlocks(prefix) * kLeadSteps * kBlockRows * sizeof(uint4);
  }
  __host__ __device__ static std::size_t RestBytes(int prefix, int cols) {
    const std::size_t rest_steps =
        static_cast<std::size_t>(cols / 128 - kLeadSteps);
    return PaddedBlocks(prefix) * kBlockRows * rest_steps * sizeof(uint4);
  }
  __host__ __device__ static std::size_t Bytes(int prefix, int cols) {
    return LeadBytes(prefix) + RestBytes(prefix, cols);
  }
  __host__ __device__ TableView(const void* table, int prefix) {
    lead = static_cast<const uint4*>(table);
    rest = lead + PaddedBlocks(prefix) * kLeadSteps * kBlockRows;
  }
};

/// Step-major 4-bit quantized queries for up to kMaxTokens inputs.
/// Fits within the 16 KiB RDNA3.5 scalar L1 cache (8 KiB for K=2048, 10 KiB
/// for K=2560).
struct MtpQueries {
  std::uint32_t high[kMaxSteps][kMaxTokens][4][4];
  float step[kMaxTokens];
  int sum[kMaxTokens];
  int sum_lead[kMaxTokens];
  float shared[kMaxTokens];
  float norm[kMaxTokens];
};

/// Device scratch layout (variable tail for
/// table_exact[kMaxTokens][table_cap]).
struct MtpScratch {
  MtpQueries q;
  int32_t cand_ids[kMaxTokens][kShortlist];
  float cand_exact[kMaxTokens][kShortlist];
  float2 bucket_lse[kMaxTokens][kBuckets];
  float ext_top_vals[kMaxTokens][kCandidates];
  int32_t ext_top_ids[kMaxTokens][kCandidates];
  int32_t ext_top_ord[kMaxTokens][kCandidates];
  int32_t ext_top_count[kMaxTokens];
  // Followed by float table_exact[kMaxTokens * table_cap].
};

__host__ __device__ inline float* TableExactPtr(MtpScratch* s) {
  return reinterpret_cast<float*>(s + 1);
}

__host__ __device__ inline const float* TableExactPtr(const MtpScratch* s) {
  return reinterpret_cast<const float*>(s + 1);
}

__device__ __forceinline__ float SharedPart(float shared_q, const Coef& coef) {
  return __uint_as_float(static_cast<std::uint32_t>(coef.c) << 16) * shared_q;
}

__device__ __forceinline__ float WaveMax(float v) {
  v = fmaxf(v, xor_lane<16>(v));
  v = fmaxf(v, xor_lane<8>(v));
  v = fmaxf(v, xor_lane<4>(v));
  v = fmaxf(v, xor_lane<2>(v));
  return fmaxf(v, xor_lane<1>(v));
}

__device__ __forceinline__ float WaveSum(float v) {
  return warp_reduce_sum<32>(v);
}

/// Builds the two-stage prefix table from head_sketch_'s rotated first codes.
/// One block per kBlockRows rows; thread r handles row blockIdx.x * 256 + r.
template<int kCols>
__global__ __launch_bounds__(kBlockRows) void BuildTableKernel(
    const void* __restrict__ head_sketch, void* __restrict__ table,
    int head_rows, int prefix) {
  constexpr int kSteps = kCols / 128;
  constexpr int kRestSteps = kSteps - kLeadSteps;
  const View view(head_sketch, head_rows, kCols);
  const TableView tv(table, prefix);
  auto* lead_dst = const_cast<uint4*>(tv.lead);
  auto* rest_dst = const_cast<uint4*>(tv.rest);
  const int blk = blockIdx.x;
  const int r = threadIdx.x;
  const int row = blk * kBlockRows + r;
  const uint4* src =
      view.first + static_cast<std::size_t>(blk) * kSteps * kBlockRows + r;
  uint4* ldst =
      lead_dst + static_cast<std::size_t>(blk) * kLeadSteps * kBlockRows + r;
#pragma unroll
  for (int s = 0; s < kLeadSteps; ++s)
    ldst[s * kBlockRows] = src[s * kBlockRows];
  uint4* rdst = rest_dst + static_cast<std::size_t>(row) * kRestSteps;
#pragma unroll
  for (int s = 0; s < kRestSteps; ++s)
    rdst[s] = src[(kLeadSteps + s) * kBlockRows];
}

/// Rotates N F32 inputs (one block of 64 threads per token) and writes
/// step-major 4-bit queries into MtpScratch::q.
template<int kCols>
__global__ __launch_bounds__(kRotateThreads) void PrepareQueriesKernel(
    const void* __restrict__ head_sketch, const float* __restrict__ x_f32,
    MtpQueries* __restrict__ out, int head_rows) {
  constexpr int kBlocks = kCols / kBlock;
  constexpr int kLeadWords = kLeadDims / kBlock;
  __shared__ float a[kCols];
  __shared__ float2 part[2];
  const View view(head_sketch, head_rows, kCols);
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = x_f32 + static_cast<std::size_t>(t) * kCols;
  float shared = 0.0f, square = 0.0f;
  for (int b = tid; b < kBlocks; b += kRotateThreads) {
    const float* xb = x + b * kBlock;
    const float* db = view.direction + b * kBlock;
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      const float v = xb[j];
      a[b * kBlock + j] = v;
      shared += v * db[j];
      square += v * v;
    }
  }
  const float2 whole = qwen4exp_sketch::BlockSums(shared, square, part);
  qwen4exp_sketch::Rotate<kCols>(a);
  float top = 0.0f;
  for (int i = tid; i < kCols; i += kRotateThreads)
    top = fmaxf(top, fabsf(a[i]));
  top = WaveMax(top);
  if (tid % 32 == 0)
    part[tid / 32].x = top;
  __syncthreads();
  top = fmaxf(part[0].x, part[1].x);
  __syncthreads();
  top = fminf(top, kCoarseClip * sqrtf(whole.y / static_cast<float>(kCols)));
  const float step = top / static_cast<float>(kInputMax - 1);
  const float inverse = step > 0.0f ? 1.0f / step : 0.0f;
  int sum = 0, sum_lead = 0;
  for (int word = tid; word < kBlocks; word += kRotateThreads) {
    std::uint32_t high[4] = {};
    int word_sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int k = CoarseInput(a[32 * word + i] * inverse);
      word_sum += k;
      high[i % 4] |= (static_cast<std::uint32_t>(k >> 1) & 15u) << (i / 4 * 4);
    }
    sum += word_sum;
    if (word < kLeadWords)
      sum_lead += word_sum;
    const int s = word / 4;
    const int w = word % 4;
#pragma unroll
    for (int g = 0; g < 4; ++g)
      out->high[s][t][g][w] = high[g];
  }
  const float2 totals = qwen4exp_sketch::BlockSums(
      static_cast<float>(sum), static_cast<float>(sum_lead), part);
  if (tid != 0)
    return;
  out->step[t] = step;
  out->sum[t] = static_cast<int>(totals.x);
  out->sum_lead[t] = static_cast<int>(totals.y);
  out->shared[t] = whole.x;
  out->norm[t] = sqrtf(whole.y);
}

/// Evaluates `kChunk` steps of 128 rotated 1-bit weights loaded in `c` against
/// `kTokens` step-major 4-bit queries, accumulating into `acc[t]`.
template<int kTokens, int kChunk>
__device__ __forceinline__ void AccumulateChunk(
    const uint4 (&c)[kChunk], const MtpQueries* __restrict__ q, int from_step,
    int (&acc)[kTokens]) {
  const auto* qc = (const __attribute__((address_space(4))) MtpQueries*)q;
#pragma unroll
  for (int j = 0; j < kChunk; ++j) {
    const std::uint32_t bits[4] = {c[j].x, c[j].y, c[j].z, c[j].w};
    std::uint32_t ones[4][4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int w = 0; w < 4; ++w)
        ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          DotNibbles(ones[g][w], qc->high[from_step + j][t][g][w], acc[t]);
    }
  }
}

/// Same as AccumulateChunk, gated by per-lane `keep_mask` (only accumulates
/// for tokens where bit t is set; query loads remain scalar-uniform).
template<int kTokens, int kChunk>
__device__ __forceinline__ void AccumulateChunkMasked(
    const uint4 (&c)[kChunk], const MtpQueries* __restrict__ q, int from_step,
    std::uint32_t keep_mask, int (&acc)[kTokens]) {
  const auto* qc = (const __attribute__((address_space(4))) MtpQueries*)q;
#pragma unroll
  for (int j = 0; j < kChunk; ++j) {
    const std::uint32_t bits[4] = {c[j].x, c[j].y, c[j].z, c[j].w};
    std::uint32_t ones[4][4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int w = 0; w < 4; ++w)
        ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      int a = 0;
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          DotNibbles(ones[g][w], qc->high[from_step + j][t][g][w], a);
      if ((keep_mask >> t) & 1u)
        acc[t] += a;
    }
  }
}

__device__ __forceinline__ bool Better(float va, int ia, float vb, int ib) {
  return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void MergeLse(float& m, float& s, float bm,
                                         float bs) {
  if (!(bs > 0.0f) || !isfinite(bm))
    return;
  if (!(s > 0.0f) || !isfinite(m)) {
    m = bm;
    s = bs;
    return;
  }
  if (bm > m) {
    s = s * __expf(m - bm) + bs;
    m = bm;
  } else {
    s += bs * __expf(bm - m);
  }
}

/// Fused two-stage strided-bucket shortlist + non-shortlisted tail LSE kernel.
/// Grid: kBuckets (128) blocks of kBlockRows (256) threads.
/// Each bucket strides across [0, prefix) by kBuckets * 256, scanning the
/// 1,024-dim contiguous lead first, loading the row-major remainder only for
/// rows above the block threshold, and maintaining exact top-kPerBucket (4)
/// rows plus exact tail LSE over all non-top-4 rows for each of kTokens inputs.
template<int kCols, int kTokens>
__global__ __launch_bounds__(kBlockRows) void ShortlistKernel(
    const void* __restrict__ head_sketch, const void* __restrict__ draft_table,
    MtpScratch* __restrict__ scratch, int head_rows, int prefix) {
  constexpr int kSteps = kCols / 128;
  constexpr int kRestSteps = kSteps - kLeadSteps;
  constexpr float kLeadScale =
      static_cast<float>(kCols) / static_cast<float>(kLeadDims);
  constexpr int kWaves = kBlockRows / 32;  // 8

  __shared__ float s_wave_v[kWaves];
  __shared__ int s_wave_i[kWaves];
  __shared__ float s_wave_s[kWaves];
  __shared__ float s_thr;
  __shared__ float s_tail_m;
  __shared__ float s_top_v[kTokens][kPerBucket];
  __shared__ int s_top_i[kTokens][kPerBucket];
  __shared__ float s_lse_m[kTokens];
  __shared__ float s_lse_s[kTokens];
  __shared__ float s_blk_v[kPerBucket];
  __shared__ int s_blk_i[kPerBucket];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int bucket = blockIdx.x;
  const int n_blocks = (prefix + kBlockRows - 1) / kBlockRows;

  if (tid < kTokens) {
#pragma unroll
    for (int k = 0; k < kPerBucket; ++k) {
      s_top_v[tid][k] = -INFINITY;
      s_top_i[tid][k] = 0x7fffffff;
    }
    s_lse_m[tid] = -INFINITY;
    s_lse_s[tid] = 0.0f;
  }
  __syncthreads();

  const View view(head_sketch, head_rows, kCols);
  const TableView tv(draft_table, prefix);
  const MtpQueries* q = &scratch->q;

  for (int blk = bucket; blk < n_blocks; blk += kBuckets) {
    const int row = blk * kBlockRows + tid;
    const bool valid = row < prefix;
    const Coef coef = valid ? view.first_coef[row] : Coef{0.0f, 0u, 0u};

    int high_acc[kTokens] = {};
    const uint4* at =
        tv.lead + static_cast<std::size_t>(blk) * kLeadSteps * kBlockRows + tid;
#pragma nounroll
    for (int from = 0; from < kLeadSteps; from += 2) {
      uint4 c[2];
      c[0] = at[from * kBlockRows];
      c[1] = at[(from + 1) * kBlockRows];
      AccumulateChunk<kTokens, 2>(c, q, from, high_acc);
    }

    float v[kTokens];
    std::uint32_t keep_mask = 0u;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const float dot =
          q->step[t] * static_cast<float>(4 * high_acc[t] - q->sum_lead[t]);
      const float vt = valid ? __builtin_fmaf(coef.f * kLeadScale, dot,
                                              SharedPart(q->shared[t], coef))
                             : -INFINITY;
      v[t] = vt;
      // Block mean and std across valid rows for Stage-1 threshold.
      const float fv = valid && isfinite(vt) ? vt : 0.0f;
      const float ws = WaveSum(fv);
      const float ws2 = WaveSum(fv * fv);
      const float wc = WaveSum(valid && isfinite(vt) ? 1.0f : 0.0f);
      if (lane == 0) {
        s_wave_v[wave] = ws;
        s_wave_s[wave] = ws2;
        s_wave_i[wave] = static_cast<int>(wc);
      }
      __syncthreads();
      if (tid == 0) {
        float sum = 0.0f, sum2 = 0.0f, cnt = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
          sum += s_wave_v[w];
          sum2 += s_wave_s[w];
          cnt += static_cast<float>(s_wave_i[w]);
        }
        const float mean = cnt > 0.0f ? sum / cnt : 0.0f;
        const float var =
            cnt > 0.0f ? fmaxf(sum2 / cnt - mean * mean, 0.0f) : 0.0f;
        s_thr = mean + kKeepStd * sqrtf(var);
      }
      __syncthreads();
      if (valid && vt >= s_thr)
        keep_mask |= 1u << t;
    }

    if (__ballot(keep_mask != 0u) != 0u) {
      const uint4* rsrc = tv.rest + static_cast<std::size_t>(row) * kRestSteps;
      if (keep_mask != 0u) {
#pragma nounroll
        for (int from = 0; from < kRestSteps; from += 2) {
          uint4 c[2];
          c[0] = rsrc[from];
          c[1] = rsrc[from + 1];
          AccumulateChunkMasked<kTokens, 2>(c, q, kLeadSteps + from, keep_mask,
                                            high_acc);
        }
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          if ((keep_mask >> t) & 1u) {
            const float dot =
                q->step[t] * static_cast<float>(4 * high_acc[t] - q->sum[t]);
            v[t] = __builtin_fmaf(coef.f, dot, SharedPart(q->shared[t], coef));
          }
        }
      }
    }

    // Per token: extract this block's top-kPerBucket rows, compute tail LSE
    // over the remaining rows of this block, and merge into bucket running
    // top-kPerBucket + tail LSE in LDS.
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      float cur = valid && isfinite(v[t]) ? v[t] : -INFINITY;
      // Pick kPerBucket winners from this 256-row block.
#pragma unroll
      for (int k = 0; k < kPerBucket; ++k) {
        float bv = cur;
        int bi = row;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor(bv, o, 32);
          const int oi = __shfl_xor(bi, o, 32);
          if (Better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          s_wave_v[wave] = bv;
          s_wave_i[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
          float best_v = s_wave_v[0];
          int best_i = s_wave_i[0];
#pragma unroll
          for (int w = 1; w < kWaves; ++w) {
            if (Better(s_wave_v[w], s_wave_i[w], best_v, best_i)) {
              best_v = s_wave_v[w];
              best_i = s_wave_i[w];
            }
          }
          s_blk_v[k] = best_v;
          s_blk_i[k] = best_i;
        }
        __syncthreads();
        if (row == s_blk_i[k])
          cur = -INFINITY;
      }

      // Compute block tail LSE over the remaining (non-winner) rows.
      float bmax = WaveMax(cur);
      if (lane == 0)
        s_wave_v[wave] = bmax;
      __syncthreads();
      if (tid == 0) {
        float m = s_wave_v[0];
#pragma unroll
        for (int w = 1; w < kWaves; ++w)
          m = fmaxf(m, s_wave_v[w]);
        s_tail_m = m;
      }
      __syncthreads();
      const float tail_m = s_tail_m;
      const float e =
          isfinite(cur) && isfinite(tail_m) ? __expf(cur - tail_m) : 0.0f;
      const float wsum = WaveSum(e);
      if (lane == 0)
        s_wave_s[wave] = wsum;
      __syncthreads();

      if (tid == 0) {
        float tail_s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w)
          tail_s += s_wave_s[w];
        float bm = s_lse_m[t];
        float bs = s_lse_s[t];
        MergeLse(bm, bs, tail_m, tail_s);

        // Merge s_blk_[0..kPerBucket-1] into s_top_[t][0..kPerBucket-1];
        // any evicted finite entry folds directly into (bm, bs).
#pragma unroll
        for (int k = 0; k < kPerBucket; ++k) {
          const float nv = s_blk_v[k];
          const int ni = s_blk_i[k];
          if (!isfinite(nv))
            continue;
          // Find worst slot currently in s_top_[t].
          int worst = 0;
#pragma unroll
          for (int j = 1; j < kPerBucket; ++j) {
            if (Better(s_top_v[t][worst], s_top_i[t][worst], s_top_v[t][j],
                       s_top_i[t][j]))
              worst = j;
          }
          if (Better(nv, ni, s_top_v[t][worst], s_top_i[t][worst])) {
            const float ev = s_top_v[t][worst];
            if (isfinite(ev))
              MergeLse(bm, bs, ev, 1.0f);
            s_top_v[t][worst] = nv;
            s_top_i[t][worst] = ni;
          } else {
            MergeLse(bm, bs, nv, 1.0f);
          }
        }
        s_lse_m[t] = bm;
        s_lse_s[t] = bs;
      }
      __syncthreads();
    }
  }

  // Write bucket's kPerBucket candidate IDs and tail LSE.
  if (tid < kTokens * kPerBucket) {
    const int t = tid / kPerBucket;
    const int k = tid % kPerBucket;
    const int id = s_top_i[t][k];
    scratch->cand_ids[t][bucket * kPerBucket + k] = id < prefix ? id : -1;
  }
  if (tid < kTokens)
    scratch->bucket_lse[tid][bucket] = make_float2(s_lse_m[tid], s_lse_s[tid]);
}

/// Exact row dot product for planar Q6_K (K = 2048), one wave per row.
__device__ __forceinline__ float ExactDotQ6Kp(const uint8_t* __restrict__ head,
                                              const block_q8_1* __restrict__ x,
                                              int row, int lane) {
  const auto wr = q6p::RowOf(head, row);
  const uint4* hp = q6p::HiAt(wr, lane);
  const uint4 hi[2] = {hp[0], hp[1]};
  const uint4 lo = *q6p::LoAt(wr, lane);
  const uint32_t scales = q6p::Scales4(wr, lane);
  const float d = q6p::BlockScale(wr, lane);
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 h = hi[s % 2];
    const int code[4] = {static_cast<int>(q6p::Codes(h.x, lo.x, s)),
                         static_cast<int>(q6p::Codes(h.y, lo.y, s)),
                         static_cast<int>(q6p::Codes(h.z, lo.z, s)),
                         static_cast<int>(q6p::Codes(h.w, lo.w, s))};
    const float ds = q6p::SubScale(d, scales, s);
    const block_q8_1& xb = x[2 * lane + s / 2];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum = ggml_hip_dp4a(code[i], get_int_b4(xb.qs, 4 * (s % 2) + i), sum);
    acc = __builtin_fmaf(static_cast<float>(sum), __low2float(xb.ds) * ds, acc);
  }
  return WaveSum(acc);
}

/// Exact row dot product for planar Q8_0 (K = 2048 or 2560), one wave per row.
__device__ __forceinline__ float ExactDotQ8_0p(const uint8_t* __restrict__ head,
                                               const block_q8_1* __restrict__ x,
                                               int row, int blocks, int lane) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const auto rb = q8p::RowOf(head, row, blocks);
  const int kqs = vdr * (lane % (qi / vdr));
  float sum = 0.0f;
  for (int kbx = lane / (qi / vdr); kbx < blocks; kbx += blocks_per_iter) {
    int v[vdr];
    q8p::CodePair(rb, kbx, kqs, v);
    const float d = __half2float(q8p::Scale(q8p::ScaleBits(rb, kbx)));
    const block_q8_1* y = x + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < vdr; ++i)
      sumi = ggml_hip_dp4a(v[i], get_int_b4(y->qs, kqs + i), sumi);
    sum = __builtin_fmaf(d * static_cast<float>(sumi), __low2float(y->ds), sum);
  }
  return WaveSum(sum);
}

/// Exact row dot product for BF16 (K = 2048 or 2560), one wave per row.
template<int kCols>
__device__ __forceinline__ float ExactDotBF16(const void* __restrict__ head,
                                              const float* __restrict__ x,
                                              int row, int lane) {
  constexpr int kSteps = kCols / 128;
  const auto* wp = static_cast<const uint2*>(head) +
                   static_cast<std::size_t>(row) * (kCols / 4) + lane;
  const auto* xp = reinterpret_cast<const float4*>(x) + lane;
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint2 w = wp[32 * s];
    const float4 xv = xp[32 * s];
    acc = __builtin_fmaf(__uint_as_float(w.x << 16), xv.x, acc);
    acc = __builtin_fmaf(__uint_as_float(w.x & 0xFFFF0000u), xv.y, acc);
    acc = __builtin_fmaf(__uint_as_float(w.y << 16), xv.z, acc);
    acc = __builtin_fmaf(__uint_as_float(w.y & 0xFFFF0000u), xv.w, acc);
  }
  return WaveSum(acc);
}

/// Batched exact rescoring of the kShortlist prefix candidates AND each
/// session's non-empty draft table slots directly from target_head().
/// Grid: dim3((kShortlist + max_table + 3) / 4, N), block: 128 threads (4
/// waves).
template<int kFmt, int kCols>
__global__ __launch_bounds__(128) void RescoreAndTableKernel(
    const void* __restrict__ head, const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8, int x_q8_stride,
    qwen4exp_mmq_mtp_batch batch, MtpScratch* __restrict__ scratch,
    int head_rows, int table_cap) {
  const int t = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int slot = blockIdx.x * 4 + wave;
  const int t_rows = batch.seq[t].table_rows;
  if (slot >= kShortlist + t_rows)
    return;

  int row = -1;
  float* dst = nullptr;
  if (slot < kShortlist) {
    row = scratch->cand_ids[t][slot];
    dst = &scratch->cand_exact[t][slot];
  } else {
    const int k = slot - kShortlist;
    const int32_t* tids = batch.seq[t].table_ids;
    row = tids != nullptr ? tids[k] : -1;
    dst = TableExactPtr(scratch) + static_cast<std::size_t>(t) * table_cap + k;
  }

  if (row < 0 || row >= head_rows || !isfinite(scratch->q.norm[t])) {
    if (lane == 0)
      *dst = -INFINITY;
    return;
  }

  float v = -INFINITY;
  if constexpr (kFmt == QWEN4EXP_MMQ_MTP_HEAD_Q6_KP) {
    v = ExactDotQ6Kp(static_cast<const uint8_t*>(head),
                     x_q8 + static_cast<std::size_t>(t) * x_q8_stride, row,
                     lane);
  } else if constexpr (kFmt == QWEN4EXP_MMQ_MTP_HEAD_Q8_0P) {
    v = ExactDotQ8_0p(static_cast<const uint8_t*>(head),
                      x_q8 + static_cast<std::size_t>(t) * x_q8_stride, row,
                      kCols / 32, lane);
  } else {
    v = ExactDotBF16<kCols>(head, x_f32 + static_cast<std::size_t>(t) * kCols,
                            row, lane);
  }
  if (lane == 0)
    *dst = v;
}

/// Writes sketch_order(max_exact_prefix) into ext_max_words[t] for sessions
/// whose bit is set in ext_max_mask (for SketchedExtension).
__global__ __launch_bounds__(256) void WriteExtMaxKernel(
    const MtpScratch* __restrict__ scratch, std::uint32_t* __restrict__ words,
    std::uint32_t mask) {
  const int t = blockIdx.x;
  if (((mask >> t) & 1u) == 0u)
    return;
  __shared__ float smax[8];
  const int tid = threadIdx.x;
  float best = -INFINITY;
  for (int i = tid; i < kShortlist; i += 256) {
    const float v = scratch->cand_exact[t][i];
    if (isfinite(v))
      best = fmaxf(best, v);
  }
  best = WaveMax(best);
  if ((tid & 31) == 0)
    smax[tid >> 5] = best;
  __syncthreads();
  if (tid == 0) {
    float m = smax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      m = fmaxf(m, smax[w]);
    words[t] = isfinite(m) ? Order(m) : 0u;
  }
}

/// Extracts top-kCandidates (64) from a session's extension logits (only
/// launched when ext_rows > 0 and candidates are requested).
__global__ __launch_bounds__(256) void ExtTop64Kernel(
    qwen4exp_mmq_mtp_batch batch, int prefix,
    MtpScratch* __restrict__ scratch) {
  const int t = blockIdx.x;
  const auto& seq = batch.seq[t];
  if (seq.cand_ids_out == nullptr || seq.ext_rows <= 0 ||
      seq.ext_logits == nullptr)
    return;
  __shared__ float sw_v[8];
  __shared__ int sw_i[8];
  __shared__ float s_best_v;
  __shared__ int s_best_ord;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int n = seq.ext_rows;
  const int base_ord = prefix + seq.table_rows;

  // Iterative exact top-64 over extension logits (rare non-English path).
  float prev_v = INFINITY;
  int prev_ord = -1;
  int found = 0;
  for (int k = 0; k < kCandidates; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 256) {
      const float v = seq.ext_logits[i];
      if (!isfinite(v))
        continue;
      const int ord = base_ord + i;
      if ((v < prev_v || (v == prev_v && ord > prev_ord)) &&
          Better(v, ord, bv, bi)) {
        bv = v;
        bi = ord;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (Better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      sw_v[wave] = bv;
      sw_i[wave] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float m = sw_v[0];
      int mi = sw_i[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (Better(sw_v[w], sw_i[w], m, mi)) {
          m = sw_v[w];
          mi = sw_i[w];
        }
      }
      s_best_v = m;
      s_best_ord = mi;
    }
    __syncthreads();
    const float best_v = s_best_v;
    const int best_ord = s_best_ord;
    if (!isfinite(best_v))
      break;
    if (tid == 0) {
      const int idx = best_ord - base_ord;
      scratch->ext_top_vals[t][found] = best_v;
      scratch->ext_top_ids[t][found] =
          seq.ext_ids != nullptr ? seq.ext_ids[idx] : best_ord;
      scratch->ext_top_ord[t][found] = best_ord;
    }
    ++found;
    prev_v = best_v;
    prev_ord = best_ord;
  }
  if (tid == 0)
    scratch->ext_top_count[t] = found;
}

/// Finalizes greedy token + calibrated softmax confidence AND/OR top-64
/// candidates for all N sessions in one launch (1 block of 256 threads per
/// session).
__global__ __launch_bounds__(256) void FinishKernel(
    qwen4exp_mmq_mtp_batch batch, int prefix, const MtpScratch* __restrict__ s,
    int table_cap) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const auto& seq = batch.seq[t];
  const float* t_exact =
      TableExactPtr(s) + static_cast<std::size_t>(t) * table_cap;

  __shared__ float sw_v[8];
  __shared__ int sw_i[8];
  __shared__ int sw_tok[8];
  __shared__ float sw_s[8];
  __shared__ float s_best_v;
  __shared__ int s_best_ord;
  __shared__ int s_best_tok;
  __shared__ float s_max_all;

  // 1. Greedy token + calibrated softmax confidence.
  if (seq.token_out != nullptr) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    int btok = 0;

    for (int i = tid; i < kShortlist; i += 256) {
      const float v = s->cand_exact[t][i];
      const int id = s->cand_ids[t][i];
      if (id >= 0 && isfinite(v) && Better(v, id, bv, bi)) {
        bv = v;
        bi = id;
        btok = id;
      }
    }
    for (int k = tid; k < seq.table_rows; k += 256) {
      const float v = t_exact[k];
      const int ord = prefix + k;
      if (isfinite(v) && Better(v, ord, bv, bi)) {
        bv = v;
        bi = ord;
        btok = seq.table_ids[k];
      }
    }
    if (seq.ext_rows > 0 && seq.ext_logits != nullptr) {
      const int base_ord = prefix + seq.table_rows;
      for (int i = tid; i < seq.ext_rows; i += 256) {
        const float v = seq.ext_logits[i];
        const int ord = base_ord + i;
        if (isfinite(v) && Better(v, ord, bv, bi)) {
          bv = v;
          bi = ord;
          btok = seq.ext_ids != nullptr ? seq.ext_ids[i] : ord;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      const int ot = __shfl_xor(btok, o, 32);
      if (Better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        btok = ot;
      }
    }
    if (lane == 0) {
      sw_v[wave] = bv;
      sw_i[wave] = bi;
      sw_tok[wave] = btok;
    }
    __syncthreads();
    if (tid == 0) {
      float m = sw_v[0];
      int mi = sw_i[0];
      int mt = sw_tok[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (Better(sw_v[w], sw_i[w], m, mi)) {
          m = sw_v[w];
          mi = sw_i[w];
          mt = sw_tok[w];
        }
      }
      s_best_v = m;
      s_best_tok = mt;
    }
    __syncthreads();
    const float best_v = s_best_v;
    const int best_tok = s_best_tok;

    // Reduce tail LSE across the 128 buckets to find max_all for overflow-free
    // softmax denominator.
    float tmax = best_v;
    if (tid < kBuckets) {
      const float2 lse = s->bucket_lse[t][tid];
      if (lse.y > 0.0f && isfinite(lse.x))
        tmax = fmaxf(tmax, lse.x);
    }
    tmax = WaveMax(tmax);
    if (lane == 0)
      sw_s[wave] = tmax;
    __syncthreads();
    if (tid == 0) {
      float m = sw_s[0];
#pragma unroll
      for (int w = 1; w < 8; ++w)
        m = fmaxf(m, sw_s[w]);
      s_max_all = m;
    }
    __syncthreads();
    const float max_all = s_max_all;

    float sum = 0.0f;
    if (isfinite(max_all)) {
      for (int i = tid; i < kShortlist; i += 256) {
        const float v = s->cand_exact[t][i];
        if (s->cand_ids[t][i] >= 0 && isfinite(v))
          sum += __expf(v - max_all);
      }
      for (int k = tid; k < seq.table_rows; k += 256) {
        const float v = t_exact[k];
        if (isfinite(v))
          sum += __expf(v - max_all);
      }
      if (seq.ext_rows > 0 && seq.ext_logits != nullptr) {
        for (int i = tid; i < seq.ext_rows; i += 256) {
          const float v = seq.ext_logits[i];
          if (isfinite(v))
            sum += __expf(v - max_all);
        }
      }
      if (tid < kBuckets) {
        const float2 lse = s->bucket_lse[t][tid];
        if (lse.y > 0.0f && isfinite(lse.x))
          sum += lse.y * __expf(lse.x - max_all);
      }
    }
    sum = WaveSum(sum);
    if (lane == 0)
      sw_s[wave] = sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        total += sw_s[w];
      const float p = isfinite(best_v) && total > 0.0f
                          ? __expf(best_v - max_all) / total
                          : 0.0f;
      seq.token_out[0] = isfinite(best_v) ? best_tok : 0;
      seq.token_out[1] = __float_as_int(p);
    }
    __syncthreads();
  }

  // 2. Sampled top-64 candidates.
  if (seq.cand_ids_out != nullptr) {
    // Load each thread's share of shortlist (2) + table (<=4) + ext_top (<=1)
    // into registers for fast 64-step exact selection.
    constexpr int kMaxLocal = 8;
    float lv[kMaxLocal];
    int lo[kMaxLocal];
    int ltok[kMaxLocal];
    int nloc = 0;

    for (int i = tid; i < kShortlist && nloc < kMaxLocal; i += 256) {
      const float v = s->cand_exact[t][i];
      const int id = s->cand_ids[t][i];
      if (id >= 0 && isfinite(v)) {
        lv[nloc] = v;
        lo[nloc] = id;
        ltok[nloc] = id;
        ++nloc;
      }
    }
    for (int k = tid; k < seq.table_rows && nloc < kMaxLocal; k += 256) {
      const float v = t_exact[k];
      if (isfinite(v)) {
        lv[nloc] = v;
        lo[nloc] = prefix + k;
        ltok[nloc] = seq.table_ids[k];
        ++nloc;
      }
    }
    if (seq.ext_rows > 0 && seq.ext_logits != nullptr &&
        tid < s->ext_top_count[t] && nloc < kMaxLocal) {
      lv[nloc] = s->ext_top_vals[t][tid];
      lo[nloc] = s->ext_top_ord[t][tid];
      ltok[nloc] = s->ext_top_ids[t][tid];
      ++nloc;
    }

    int emitted = 0;
    for (int k = 0; k < kCandidates; ++k) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
      int btok = 0;
      for (int j = 0; j < nloc; ++j) {
        if (Better(lv[j], lo[j], bv, bi)) {
          bv = lv[j];
          bi = lo[j];
          btok = ltok[j];
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        const int ot = __shfl_xor(btok, o, 32);
        if (Better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
          btok = ot;
        }
      }
      if (lane == 0) {
        sw_v[wave] = bv;
        sw_i[wave] = bi;
        sw_tok[wave] = btok;
      }
      __syncthreads();
      if (tid == 0) {
        float m = sw_v[0];
        int mi = sw_i[0];
        int mt = sw_tok[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
          if (Better(sw_v[w], sw_i[w], m, mi)) {
            m = sw_v[w];
            mi = sw_i[w];
            mt = sw_tok[w];
          }
        }
        s_best_v = m;
        s_best_ord = mi;
        s_best_tok = mt;
      }
      __syncthreads();
      const float best_v = s_best_v;
      const int best_ord = s_best_ord;
      if (!isfinite(best_v))
        break;
      if (tid == 0) {
        seq.cand_ids_out[emitted] = static_cast<std::uint32_t>(s_best_tok);
        seq.cand_logits_out[emitted] = best_v;
      }
      ++emitted;
      for (int j = 0; j < nloc; ++j)
        if (lo[j] == best_ord)
          lv[j] = -INFINITY;
    }
    if (tid == 0)
      *seq.cand_size_out = static_cast<std::size_t>(emitted);
  }
}

template<int kCols>
void LaunchShortlist(const void* head_sketch, const void* draft_table,
                     MtpScratch* scratch, int head_rows, int prefix, int N,
                     hipStream_t stream) {
  switch (N) {
#define GUFO_MTP_SL_CASE(n)                                         \
  case n:                                                           \
    ShortlistKernel<kCols, n><<<kBuckets, kBlockRows, 0, stream>>>( \
        head_sketch, draft_table, scratch, head_rows, prefix);      \
    break;
    GUFO_MTP_SL_CASE(1)
    GUFO_MTP_SL_CASE(2)
    GUFO_MTP_SL_CASE(3)
    GUFO_MTP_SL_CASE(4)
    GUFO_MTP_SL_CASE(5)
    GUFO_MTP_SL_CASE(6)
    GUFO_MTP_SL_CASE(7)
    GUFO_MTP_SL_CASE(8)
#undef GUFO_MTP_SL_CASE
  }
}

}  // namespace
}  // namespace qwen4exp_mmq

extern "C" size_t qwen4exp_mmq_mtp_draft_table_bytes(int prefix, int K) {
  if (prefix <= 0 || !qwen4exp_mmq::qwen4exp_sketch::Supported(prefix, K))
    return 0;
  return qwen4exp_mmq::TableView::Bytes(prefix, K);
}

extern "C" size_t qwen4exp_mmq_mtp_draft_lead_bytes(int prefix, int K) {
  if (prefix <= 0 || !qwen4exp_mmq::qwen4exp_sketch::Supported(prefix, K))
    return 0;
  return qwen4exp_mmq::TableView::LeadBytes(prefix);
}

extern "C" int qwen4exp_mmq_mtp_draft_table_build(const void* head_sketch,
                                                  int head_rows, int prefix,
                                                  int K, void* table,
                                                  hipStream_t stream) {
  if (head_sketch == nullptr || table == nullptr || prefix <= 0 ||
      prefix > head_rows ||
      !qwen4exp_mmq::qwen4exp_sketch::Supported(head_rows, K))
    return -1;
  const int blocks =
      (prefix + qwen4exp_mmq::kBlockRows - 1) / qwen4exp_mmq::kBlockRows;
  if (K == 2048)
    qwen4exp_mmq::BuildTableKernel<2048>
        <<<blocks, qwen4exp_mmq::kBlockRows, 0, stream>>>(head_sketch, table,
                                                          head_rows, prefix);
  else
    qwen4exp_mmq::BuildTableKernel<2560>
        <<<blocks, qwen4exp_mmq::kBlockRows, 0, stream>>>(head_sketch, table,
                                                          head_rows, prefix);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" size_t qwen4exp_mmq_mtp_shortlist_scratch_bytes(int table_cap) {
  const int cap = table_cap > 0 ? table_cap : 1;
  return sizeof(qwen4exp_mmq::MtpScratch) +
         static_cast<size_t>(qwen4exp_mmq::kMaxTokens) * cap * sizeof(float);
}

extern "C" int qwen4exp_mmq_mtp_shortlist_score(
    const void* head_sketch, const void* draft_table, const void* head,
    int head_fmt, int head_rows, int prefix, int K, const float* X_f32,
    const void* X_q8, int N, const qwen4exp_mmq_mtp_batch* batch, void* scratch,
    int table_cap, uint32_t* ext_max_words, uint32_t ext_max_mask,
    hipStream_t stream) {
  if (head_sketch == nullptr || draft_table == nullptr || head == nullptr ||
      X_f32 == nullptr || batch == nullptr || scratch == nullptr || N < 1 ||
      N > qwen4exp_mmq::kMaxTokens || batch->count != N || prefix < 1 ||
      prefix > head_rows || table_cap < 0 || table_cap > 1280 ||
      !qwen4exp_mmq::qwen4exp_sketch::Supported(head_rows, K))
    return -1;
  if (head_fmt != QWEN4EXP_MMQ_MTP_HEAD_Q8_0P &&
      head_fmt != QWEN4EXP_MMQ_MTP_HEAD_Q6_KP &&
      head_fmt != QWEN4EXP_MMQ_MTP_HEAD_BF16)
    return -1;
  if (head_fmt == QWEN4EXP_MMQ_MTP_HEAD_Q6_KP && K != 2048)
    return -1;
  if (head_fmt != QWEN4EXP_MMQ_MTP_HEAD_BF16 && X_q8 == nullptr)
    return -1;
  int max_table = 0;
  for (int t = 0; t < N; ++t) {
    if (batch->seq[t].table_rows < 0 || batch->seq[t].table_rows > table_cap)
      return -1;
    if (batch->seq[t].table_rows > 0 && batch->seq[t].table_ids == nullptr)
      return -1;
    if (batch->seq[t].table_rows > max_table)
      max_table = batch->seq[t].table_rows;
  }

  auto* sc = static_cast<qwen4exp_mmq::MtpScratch*>(scratch);
  if (K == 2048) {
    qwen4exp_mmq::PrepareQueriesKernel<2048>
        <<<N, qwen4exp_mmq::kRotateThreads, 0, stream>>>(head_sketch, X_f32,
                                                         &sc->q, head_rows);
    qwen4exp_mmq::LaunchShortlist<2048>(head_sketch, draft_table, sc, head_rows,
                                        prefix, N, stream);
  } else {
    qwen4exp_mmq::PrepareQueriesKernel<2560>
        <<<N, qwen4exp_mmq::kRotateThreads, 0, stream>>>(head_sketch, X_f32,
                                                         &sc->q, head_rows);
    qwen4exp_mmq::LaunchShortlist<2560>(head_sketch, draft_table, sc, head_rows,
                                        prefix, N, stream);
  }

  const int total_slots = qwen4exp_mmq::kShortlist + max_table;
  const dim3 rescore_grid((total_slots + 3) / 4, N);
  const int x_q8_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  const auto* xq8 = static_cast<const qwen4exp_mmq::block_q8_1*>(X_q8);
  if (head_fmt == QWEN4EXP_MMQ_MTP_HEAD_Q6_KP) {
    qwen4exp_mmq::RescoreAndTableKernel<QWEN4EXP_MMQ_MTP_HEAD_Q6_KP, 2048>
        <<<rescore_grid, 128, 0, stream>>>(head, X_f32, xq8, x_q8_stride,
                                           *batch, sc, head_rows, table_cap);
  } else if (head_fmt == QWEN4EXP_MMQ_MTP_HEAD_Q8_0P) {
    if (K == 2048)
      qwen4exp_mmq::RescoreAndTableKernel<QWEN4EXP_MMQ_MTP_HEAD_Q8_0P, 2048>
          <<<rescore_grid, 128, 0, stream>>>(head, X_f32, xq8, x_q8_stride,
                                             *batch, sc, head_rows, table_cap);
    else
      qwen4exp_mmq::RescoreAndTableKernel<QWEN4EXP_MMQ_MTP_HEAD_Q8_0P, 2560>
          <<<rescore_grid, 128, 0, stream>>>(head, X_f32, xq8, x_q8_stride,
                                             *batch, sc, head_rows, table_cap);
  } else if (head_fmt == QWEN4EXP_MMQ_MTP_HEAD_BF16) {
    if (K == 2048)
      qwen4exp_mmq::RescoreAndTableKernel<QWEN4EXP_MMQ_MTP_HEAD_BF16, 2048>
          <<<rescore_grid, 128, 0, stream>>>(head, X_f32, xq8, x_q8_stride,
                                             *batch, sc, head_rows, table_cap);
    else
      qwen4exp_mmq::RescoreAndTableKernel<QWEN4EXP_MMQ_MTP_HEAD_BF16, 2560>
          <<<rescore_grid, 128, 0, stream>>>(head, X_f32, xq8, x_q8_stride,
                                             *batch, sc, head_rows, table_cap);
  } else {
    return -1;
  }

  if (ext_max_words != nullptr && ext_max_mask != 0u)
    qwen4exp_mmq::WriteExtMaxKernel<<<N, 256, 0, stream>>>(sc, ext_max_words,
                                                           ext_max_mask);

  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_mtp_shortlist_finish(
    int N, int prefix, const qwen4exp_mmq_mtp_batch* batch, void* scratch,
    int table_cap, hipStream_t stream) {
  if (batch == nullptr || scratch == nullptr || N < 1 ||
      N > qwen4exp_mmq::kMaxTokens || batch->count != N || prefix < 1 ||
      table_cap < 0 || table_cap > 1280)
    return -1;
  auto* sc = static_cast<qwen4exp_mmq::MtpScratch*>(scratch);
  bool need_ext_cand = false;
  for (int t = 0; t < N; ++t) {
    if (batch->seq[t].table_rows < 0 || batch->seq[t].table_rows > table_cap)
      return -1;
    if (batch->seq[t].table_rows > 0 && batch->seq[t].table_ids == nullptr)
      return -1;
    if (batch->seq[t].cand_ids_out != nullptr &&
        (batch->seq[t].cand_logits_out == nullptr ||
         batch->seq[t].cand_size_out == nullptr))
      return -1;
    if (batch->seq[t].cand_ids_out != nullptr && batch->seq[t].ext_rows > 0 &&
        batch->seq[t].ext_logits != nullptr)
      need_ext_cand = true;
  }
  if (need_ext_cand)
    qwen4exp_mmq::ExtTop64Kernel<<<N, 256, 0, stream>>>(*batch, prefix, sc);
  qwen4exp_mmq::FinishKernel<<<N, 256, 0, stream>>>(*batch, prefix, sc,
                                                    table_cap);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
