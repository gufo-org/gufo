// Batched decode and verification kernels (see nemochonk_mega_batch.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: every value is
// computed by the device code the separate kernels run.
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_sign_keep.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_waits.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kBWaves = kGemvWaves;  // 256-thread blocks
constexpr int kBThreads = kBWaves * kWave;
constexpr int kBPairs = kGdpHeads / 2;
constexpr int kBGateOff = kGdpChannels;
constexpr int kBAbOff = kBGateOff + kGdpHeads * kGdpValue;
constexpr int kBProjRows = kBAbOff + kGdpHeads + kGdpSteps * kGdpHeads;
constexpr int kBPairConv = 2 + 2 * kGdpSteps + kGdpSteps;  // 11 conv groups
constexpr int kBPairRecur = 2 * kRecurBlocksPerHead;       // 32 waves
constexpr int kBStripes = 3;
constexpr int kBMaxRows = 16;

/// Projection blocks of kPR rows a wave (counts at 2; half at 4).
template<int kPR>
struct BatchProj {
  static constexpr int kRows = kBWaves * kPR;                 // 16
  static constexpr int kAb = (kBProjRows - kBAbOff) / kRows;  // 6
  static constexpr int kQ = 2 * kGdpKey / kRows;              // 16: a pair's q
  static constexpr int kV = 2 * kGdpValue / kRows;  // 8: a pair's v of a step
  static constexpr int kPair = kQ + kGdpSteps * (kQ + kV);     // 88
  static constexpr int kGate = kGdpHeads * kGdpValue / kRows;  // 96
  static constexpr int kStripeGate = kGate / kBStripes;        // 32
  static_assert((kBProjRows - kBAbOff) % kRows == 0 &&
                2 * kGdpKey % kRows == 0 && 2 * kGdpValue % kRows == 0 &&
                kGate % kBStripes == 0);
};

enum : int {
  kBSyncAb = 0,  // alpha/beta projection blocks done
  kBSyncPrep,    // GdpPrep rows done
  kBSyncExit = 3,
  kBSyncPair = 8,
  kBSyncConv = kBSyncPair + kBPairs,
  kBSyncHead = kBSyncConv + kBPairs,
  kBSyncGate = kBSyncHead + kGdpHeads,
  kBSyncWords = kBSyncGate + kBStripes,
};

/// GdpMegaKernel's PairProjRow: first output row of projection block lb of
/// head pair p (its q rows, then its k and v rows of each step).
template<int kPR>
__device__ inline int BatchPairProjRow(int p, int lb) {
  using P = BatchProj<kPR>;
  if (lb < P::kQ)
    return 2 * p * kGdpKey + P::kRows * lb;
  constexpr int kKEnd = P::kQ + kGdpSteps * P::kQ;
  if (lb < kKEnd) {
    const int j = lb - P::kQ, s = j / P::kQ, r = j % P::kQ;
    return kGdpQ + (s * kGdpHeads + 2 * p) * kGdpKey + P::kRows * r;
  }
  const int j = lb - kKEnd, s = j / P::kV, r = j % P::kV;
  return kGdpVOff + (s * kGdpHeads + 2 * p) * kGdpValue + P::kRows * r;
}

/// GdpMegaKernel's PairConvGroup: conv group of unit u of pair p.
__device__ inline int BatchPairConvGroup(int p, int u) {
  if (u < 2)
    return 2 * p + u;
  if (u < 8) {
    const int s = (u - 2) / 2, hh = (u - 2) % 2;
    return kGdpHeads + s * kGdpHeads + 2 * p + hh;
  }
  return 4 * kGdpHeads + (u - 8) * (kGdpHeads / 2) + p;
}

/// A block's head pair and its index among the pair's blocks: `proj`
/// projection blocks, then `gdp` conv and recurrence blocks.
struct BatchPairBlock {
  int pair, lb;
};

/// Block b of the pairs' range: a pair's conv and recurrence blocks come after
/// the next pair's projection. Right behind their own projection they fill the
/// wave slots while they wait for it, and no block is left to read weights.
__device__ inline BatchPairBlock BatchPairAt(int b, int proj, int gdp) {
  if (b < proj)
    return {0, b};
  b -= proj;
  const int p = b / (proj + gdp), r = b % (proj + gdp);
  if (p + 1 == kBPairs)  // no next pair
    return {p, proj + r};
  return r < proj ? BatchPairBlock{p + 1, r} : BatchPairBlock{p, r};
}

/// Blocks in index order; a wave only waits for lower-indexed blocks (or
/// earlier waves of its own block):
///   [P::kAb * nch]  projection rows alpha and beta (nch token chunks)
///   [prep]              GdpPrep, a wave per row
///   per head pair p, ordered by BatchPairAt:
///     [P::kPair * nch]  the pair's q, k and v projection rows
///     [gdp]   per lane its 11 GdpConv waves, then per lane its 32 GdpRecur
///             waves
///   [P::kGate * nch]  the gate projection rows, stripe by stripe
///   [norm]  GdpGateNorm, a wave per (row, head)
/// Projection blocks are GemvQ8Kernel<kPT, kPR, 8, kExact>'s blocks (block
/// (row block, chunk)), the GDP waves GdpConvKernel's, GdpPrepKernel's,
/// GdpRecurKernel's and GdpGateNormKernel's for the lane's rows. The last
/// wave to finish zeroes the counters.
/// kOne: every lane has one row (decode), a constant that keeps the
/// recurrence in few registers.
/// kLog: a verification (delta, replays), as GdpMegaKernel's.
template<int kPT, int kPR, bool kExact, bool kLog, bool kOne, bool kTail>
__global__ __launch_bounds__(kBThreads) __attribute__((
    amdgpu_waves_per_eu(kPR == 4 ? 8
                        : kLog   ? 12
                                 : 16))) void GdpBatchKernel(GdpBatchArgs A) {
  using P = BatchProj<kPR>;
  constexpr int kLds = kPT >= 3 ? kPT * 4 * kWave : 2 * kWave;  // float4s
  __shared__ __attribute__((aligned(16))) float4 lds[kLds];
  auto* sx = reinterpret_cast<float4(*)[4][kWave]>(lds);
  unsigned* sync = A.sync;
  const WaitBound waits = A.waits;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave;
  // Uniform, so that a wave's rows and head address from scalar registers.
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int R = A.rows, nl = A.nlanes;
  const int nch = (R + kPT - 1) / kPT;
  const int prep_blocks = (R + kBWaves - 1) / kBWaves;
  const int pair_proj = P::kPair * nch;
  const int pair_units = (kBPairConv + kBPairRecur) * nl;
  const int pair_blocks = pair_proj + (pair_units + kBWaves - 1) / kBWaves;
  const int ab_end = P::kAb * nch;
  const int pairs_begin = ab_end + prep_blocks;
  const int pairs_end = pairs_begin + kBPairs * pair_blocks;
  const int gate_end = pairs_end + P::kGate * nch;
  const unsigned total_waves =
      static_cast<unsigned>(gridDim.x) * static_cast<unsigned>(kBWaves);
  const auto finish = [&](unsigned waves) {
    const unsigned old = __hip_atomic_fetch_add(
        sync + kBSyncExit, waves, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old + waves == total_waves)
      for (int i = 0; i < kBSyncWords; ++i)
        sync[i] = 0;
  };
  const auto wave_signal = [&](unsigned* word) {
    __threadfence();
    if (lane == 0)
      __hip_atomic_fetch_add(word, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT);
  };
  const auto wave_done = [&]() {
    if (lane == 0)
      finish(1);
  };
  // The projection blocks first, through one call site.
  const int b0 = static_cast<int>(blockIdx.x);
  BatchPairBlock at{};
  if (b0 >= pairs_begin && b0 < pairs_end)
    at = BatchPairAt(b0 - pairs_begin, pair_proj, pair_blocks - pair_proj);
  int pb = -1;  // projection block within its range
  int row_base = 0;
  unsigned* word = nullptr;
  if (b0 < ab_end) {
    pb = b0;
    row_base = kBAbOff + P::kRows * (pb / nch);
    word = sync + kBSyncAb;
  } else if (b0 >= pairs_begin && b0 < pairs_end) {
    if (at.lb < pair_proj) {
      pb = at.lb;
      row_base = BatchPairProjRow<kPR>(at.pair, pb / nch);
      word = sync + kBSyncPair + at.pair;
    }
  } else if (b0 >= pairs_end && b0 < gate_end) {
    pb = b0 - pairs_end;
    row_base = kBGateOff + P::kRows * (pb / nch);
    word = sync + kBSyncGate + (pb / nch) / P::kStripeGate;
  }
  if (pb >= 0) {
    // Block-uniform: keep the GEMV's addressing in scalar registers.
    GemvQ8Rows<kPT, kPR, kBWaves, kExact, 0, kTail, 0, kPR == 4>(
        __builtin_amdgcn_readfirstlane(row_base),
        __builtin_amdgcn_readfirstlane((pb % nch) * kPT), lane, wave, sx,
        A.proj_w.qs, A.proj_w.d, A.proj_w.n, A.proj_w.k, A.proj_w.ldq, A.x,
        A.ldx, A.proj, A.ld_proj, R, static_cast<int>(Epilogue::kStore));
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      __hip_atomic_fetch_add(word, 1u, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_AGENT);
      finish(kBWaves);
    }
    return;
  }
  if (b0 < pairs_begin) {
    const int t = (b0 - ab_end) * kBWaves + wave;
    if (t < R) {
      WaitAtLeast<2>(sync + kBSyncAb, static_cast<unsigned>(ab_end), waits);
      GdpPrepRow(t, lane, A.proj, A.ld_proj, A.alpha_off, A.beta_off, A.a,
                 A.dt_bias, A.beta, A.g);
      wave_signal(sync + kBSyncPrep);
    }
    wave_done();
    return;
  }
  if (b0 < pairs_end) {
    const int p = at.pair;
    const int u = (at.lb - pair_proj) * kBWaves + wave;
    if (u < kBPairConv * nl) {
      const GdpBatchLane& L = A.lane[u / kBPairConv];
      const std::size_t t = static_cast<std::size_t>(L.row0);
      WaitAtLeast<2>(sync + kBSyncPair + p, static_cast<unsigned>(pair_proj),
                     waits);
      GdpConvWave<kLog>(BatchPairConvGroup(p, u % kBPairConv), 0, lane, !kLog,
                        A.proj + t * A.ld_proj, A.ld_proj, L.hist, A.conv_w,
                        A.conv + t * kGdpChannels, kGdpChannels,
                        kOne ? 1 : L.rows, 0, L.replay);
      wave_signal(sync + kBSyncConv + p);
    } else if (u < pair_units) {
      const int r = u - kBPairConv * nl;
      const GdpBatchLane& L = A.lane[r / kBPairRecur];
      const int rr = r % kBPairRecur;
      const int h = 2 * p + rr / kRecurBlocksPerHead;
      const std::size_t t = static_cast<std::size_t>(L.row0);
      const auto ready = [&]() {
        WaitAtLeast<2>(sync + kBSyncConv + p,
                       static_cast<unsigned>(kBPairConv * nl), waits);
        WaitAtLeast<2>(sync + kBSyncPrep, static_cast<unsigned>(R), waits);
      };
      float* wl = reinterpret_cast<float*>(lds) + wave * kWave;
      const auto recur = [&](const auto& log) __attribute__((always_inline)) {
        GdpRecurBlock<1>(h, rr % kRecurBlocksPerHead, lane, wl, L.state,
                         A.conv + t * kGdpChannels,
                         A.beta + t * kGdpSteps * kGdpHeads,
                         A.g + t * kGdpHeads, A.out + t * A.ldo, A.ldo,
                         kOne ? 1 : L.rows, 0, log);
      };
      if constexpr (kLog) {
        recur(GdpRecurLog<decltype(ready)>{L.replay, A.delta + t * kGdpLogDelta,
                                           nullptr, ready});
      } else {
        ready();
        recur(nullptr);
      }
      wave_signal(sync + kBSyncHead + h);
    }
    wave_done();
    return;
  }
  const int n = (b0 - gate_end) * kBWaves + wave;
  if (n < R * kGdpHeads) {
    const int t = n / kGdpHeads, h = n % kGdpHeads;
    WaitAtLeast<2>(sync + kBSyncHead + h,
                   static_cast<unsigned>(kRecurBlocksPerHead * nl), waits);
    WaitAtLeast<2>(sync + kBSyncGate + h / (kGdpHeads / kBStripes),
                   static_cast<unsigned>(P::kStripeGate * nch), waits);
    GdpGateNormHead(h, t, lane, A.out, A.ldo, A.gate, A.ld_gate, A.norm, A.eps,
                    nullptr);
  }
  wave_done();
}

}  // namespace

bool GdpBatchMega(hipStream_t s, const GdpBatchArgs& a) {
  const int rows = a.rows;
  const bool log = a.delta != nullptr;
  if (rows < (log ? 1 : 2) || rows > kBMaxRows || a.nlanes < 1 ||
      a.nlanes > kBatchMaxLanes || a.sync == nullptr ||
      a.waits.gave_up == nullptr || a.proj_w.n != kBProjRows ||
      a.proj_w.k % 512 != 0)
    return false;
  bool one = true;
  int next = 0;
  for (int l = 0; l < a.nlanes; ++l) {
    const GdpBatchLane& L = a.lane[l];
    if (L.row0 != next || L.rows < 1 || L.rows > kConvRows)
      return false;
    next += L.rows;
    if (!log && L.replay.n > 0)
      return false;
    one = one && L.rows == 1;
  }
  if (next != rows)
    return false;
  // Decode of 5 to 7 lanes is about 1% faster in separate kernels.
  if (!log && (!one || (rows > 4 && rows < 8)))
    return false;
  const auto launch =
      [&]<int kPT, int kPR, bool kExact, bool kLog, bool kTail>() {
        using P = BatchProj<kPR>;
        const int nch = (rows + kPT - 1) / kPT;
        const int pair_units = (kBPairConv + kBPairRecur) * a.nlanes;
        const int pair_blocks =
            P::kPair * nch + (pair_units + kBWaves - 1) / kBWaves;
        const auto blocks = static_cast<unsigned>(
            P::kAb * nch + (rows + kBWaves - 1) / kBWaves +
            kBPairs * pair_blocks + P::kGate * nch +
            (rows * kGdpHeads + kBWaves - 1) / kBWaves);
        GdpBatchKernel<kPT, kPR, kExact, kLog, !kLog, kTail>
            <<<blocks, kBThreads, 0, s>>>(a);
      };
  const auto run = [&]<bool kLog>() {
    if (!a.proj_w.tail)
      return launch.template operator()<8, 2, false, kLog, false>();
    // Up to 10 tokens in one block, which reads and decodes each weight once;
    // past it (verifications), two blocks of 8 tokens with four rows a wave
    // are faster.
    switch (rows) {
      case 1:
      case 2:
        return launch.template operator()<2, 2, false, kLog, true>();
      case 3:
        return launch.template operator()<3, 2, true, kLog, true>();
      case 4:
        return launch.template operator()<4, 2, true, kLog, true>();
      case 5:
        if constexpr (kLog)
          return launch.template operator()<5, 2, true, true, true>();
        break;
      case 6:
        if constexpr (kLog)
          return launch.template operator()<6, 2, true, true, true>();
        break;
      case 7:
        if constexpr (kLog)
          return launch.template operator()<7, 2, true, true, true>();
        break;
      case 8:
        return launch.template operator()<8, 2, true, kLog, true>();
      case 9:
      case 10:
        return launch.template operator()<10, 2, false, kLog, true>();
      default:
        return launch.template operator()<8, 4, false, kLog, true>();
    }
  };
  if (log)
    run.template operator()<true>();
  else
    run.template operator()<false>();
  return true;
}

// ---- Draft shortlist of several rows ----------------------------------------

namespace {

constexpr int kSThreads = kSignChunk / 2;
constexpr int kSWords = kSignDims / 32;  // sign words of a row
// The sign table: 96 words' groups (8 a word) of 16 patterns.
constexpr int kSLutFloats = 96 * 128;

/// Entry e of each row r of the sign table into acc[r]: the rows in pairs,
/// a pair's two entries side by side (plane r / 2 of `plane` pairs).
template<int kR>
__device__ __forceinline__ void SignLookup(const float* lut, int plane,
                                           unsigned e, float (&acc)[kR]) {
  if constexpr (kR == 1) {
    acc[0] += lut[e];
  } else {
#pragma unroll
    for (int q = 0; q < kR / 2; ++q) {
      const float2 v = reinterpret_cast<const float2*>(lut)[q * plane + e];
      acc[2 * q] += v.x;
      acc[2 * q + 1] += v.y;
    }
  }
}

/// SignScoresChunkTopKernel for `rows` (at most kR: 1 or even) rows at
/// once. The sign table holds each entry of two rows side by side (one
/// conflict-free 8-byte LDS read for both) in slices of
/// kSLutFloats / 128 / kR words, so all rows' slices fit one 48 KiB table; each
/// row still adds its group entries in group order, and its selection is the
/// single-row kernel's.
template<int kR>
__global__ __launch_bounds__(kSThreads, 1) void SignChunkTopLanesKernel(
    const std::uint32_t* __restrict__ bits, const float* __restrict__ scale,
    const std::int32_t* __restrict__ dims, const float* __restrict__ spread,
    int n, const float* __restrict__ x, int ldx, int rows, int k,
    std::int32_t* __restrict__ ids, int ld_ids) {
  constexpr int kTable = kSLutFloats / 128 / kR;
  constexpr int kSlice = kTable < kSWords ? kTable : kSWords;
  static_assert(kR * kSlice * 128 <= kSLutFloats);
  __shared__ __align__(16) float lut[kR * kSlice * 128];
  __shared__ float s_v[kR][kSThreads / kWave];
  __shared__ int s_i[kR][kSThreads / kWave];
  __shared__ int s_pick[kR];
  __shared__ float s_sums[2][kSignChunk / 64];
  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int num_chunks = (n + 2 * kSThreads - 1) / (2 * kSThreads);
  for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
    const int base = chunk * (2 * kSThreads);
    // Adjacent rows (n is even): one 8-byte load a word for both.
    const int r0 = base + 2 * tid;
    const int r1 = r0 + 1;
    const bool valid0 = r1 < n;
    const bool valid1 = valid0;
    float acc0[kR], acc1[kR];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      acc0[r] = 0.0f;
      acc1[r] = 0.0f;
    }
    float scale0 = 0.0f, scale1 = 0.0f;
    bool keep0[kR], keep1[kR], any0 = false, any1 = false;
    for (int w0 = 0, nw; w0 < kSWords; w0 += nw) {
      // The lead's words, then the rest's.
      const bool lead = w0 < kSignLeadWords;
      nw = min(kSlice, (lead ? kSignLeadWords : kSWords) - w0);
      if (w0 == kSignLeadWords) {
        scale0 = valid0 ? scale[r0] : 0.0f;
        scale1 = valid1 ? scale[r1] : 0.0f;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          const float a = scale0 * acc0[r], b = scale1 * acc1[r];
          __syncthreads();  // the previous row's readers
          const float least = SignThreshold(a, b, s_sums);
          keep0[r] = valid0 && a >= least;
          keep1[r] = valid1 && b >= least;
          any0 = any0 || keep0[r];
          any1 = any1 || keep1[r];
        }
      }
      __syncthreads();             // the previous slice's (or chunk's) readers
      const int plane = nw * 128;  // entries of a slice
      for (int e = tid; e < kR * plane; e += kSThreads) {
        // Padding rows (r >= rows) repeat row 0; nothing reads them.
        const int pair = e / (2 * plane), rem = e % (2 * plane);
        const int r = kR == 1 ? 0 : 2 * pair + rem % 2;
        const int ge = kR == 1 ? e : rem / 2;
        const int g = ge / 16, v = ge % 16;
        const float* xp = x + static_cast<std::size_t>(r < rows ? r : 0) * ldx;
        lut[e] = SignEntry(
            xp, reinterpret_cast<const int4*>(dims)[w0 * 8 + g],
            reinterpret_cast<const float4*>(spread)[w0 * 8 + g], v);
      }
      __syncthreads();
      if (!lead) {
        const auto rest = [&](int slot, float (&acc)[kR]) {
          const std::uint32_t* p =
              bits + static_cast<std::size_t>(kSignLeadWords) * n +
              static_cast<std::size_t>(slot) * kSignRestWords + w0 -
              kSignLeadWords;
          for (int w = 0; w < nw; ++w) {
            const std::uint32_t word = p[w];
#pragma unroll
            for (int j = 0; j < 8; ++j)
              SignLookup<kR>(lut, plane,
                             w * 128 + j * 16 + ((word >> (4 * j)) & 15u), acc);
          }
        };
        if (any0)
          rest(r0, acc0);
        if (any1)
          rest(r1, acc1);
        continue;
      }
      for (int w = 0; w < nw; ++w) {
        const std::size_t woff = static_cast<std::size_t>(w0 + w) * n;
        const uint2 pair =
            valid0 ? *reinterpret_cast<const uint2*>(bits + woff + r0)
                   : uint2{0u, 0u};
        const std::uint32_t word0 = pair.x, word1 = pair.y;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          SignLookup<kR>(lut, plane,
                         w * 128 + j * 16 + ((word0 >> (4 * j)) & 15u), acc0);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          SignLookup<kR>(lut, plane,
                         w * 128 + j * 16 + ((word1 >> (4 * j)) & 15u), acc1);
      }
    }
    // Every row's selection in each round: the same picks as row by row
    // (the largest value, then the lowest id: one order, any reduction).
    float v0[kR], v1[kR];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      v0[r] = keep0[r] ? scale0 * acc0[r] : -INFINITY;
      v1[r] = keep1[r] ? scale1 * acc1[r] : -INFINITY;
      if (v0[r] != v0[r])
        v0[r] = -INFINITY;
      if (v1[r] != v1[r])
        v1[r] = -INFINITY;
    }
    for (int round = 0; round < k; ++round) {
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (r >= rows)
          break;
        float bv = v0[r];
        int bi = r0;
        if (v1[r] > bv || (v1[r] == bv && r1 < bi)) {
          bv = v1[r];
          bi = r1;
        }
#pragma unroll
        for (int off = kWave / 2; off > 0; off /= 2) {
          const float ov = __shfl_xor(bv, off, kWave);
          const int oi = __shfl_xor(bi, off, kWave);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          s_v[r][wave] = bv;
          s_i[r][wave] = bi;
        }
      }
      __syncthreads();
      if (wave < rows) {
        float bv = s_v[wave][lane];
        int bi = s_i[wave][lane];
#pragma unroll
        for (int off = kWave / 2; off > 0; off /= 2) {
          const float ov = __shfl_xor(bv, off, kWave);
          const int oi = __shfl_xor(bi, off, kWave);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          const int pick = bi < n ? bi : base;
          ids[static_cast<std::size_t>(wave) * ld_ids + chunk * k + round] =
              SignRow(pick, n);
          s_pick[wave] = pick;
        }
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (r >= rows)
          break;
        const int pick = s_pick[r];
        if (r0 == pick)
          v0[r] = -INFINITY;
        if (r1 == pick)
          v1[r] = -INFINITY;
      }
    }
  }
}

}  // namespace

void SignScoresChunkTopLanes(hipStream_t s, const SignMatrix& w, const float* x,
                             int ldx, int lanes, int k, std::int32_t* ids,
                             int ld_ids) {
  if (w.n <= 0 || w.n % 2 != 0 || k <= 0 || lanes < 1 || lanes > kSignMaxLanes)
    return;
  // SignScoresChunkTop's grid: at most one block a WGP, the same number of
  // chunks each.
  const unsigned chunks =
      (static_cast<unsigned>(w.n) + 2 * kSThreads - 1) / (2 * kSThreads);
  constexpr unsigned kWgps = 40;
  const unsigned per = (chunks + kWgps - 1) / kWgps;
  const unsigned grid = (chunks + per - 1) / per;
  const auto run = [&]<int kR>() {
    SignChunkTopLanesKernel<kR><<<grid, kSThreads, 0, s>>>(
        w.bits, w.scale, w.dims, w.spread, w.n, x, ldx, lanes, k, ids, ld_ids);
  };
  if (lanes == 1)
    run.template operator()<1>();
  else if (lanes <= 2)
    run.template operator()<2>();
  else if (lanes <= 4)
    run.template operator()<4>();
  else if (lanes <= 6)
    run.template operator()<6>();
  else
    run.template operator()<8>();
}

std::size_t GdpBatchSyncBytes() {
  return kBSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
