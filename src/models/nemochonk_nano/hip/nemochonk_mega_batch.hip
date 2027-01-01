// Batched decode and verification kernels (see nemochonk_mega_batch.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: every value is
// computed by the device code the separate kernels run.
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"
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

std::size_t GdpBatchSyncBytes() {
  return kBSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
