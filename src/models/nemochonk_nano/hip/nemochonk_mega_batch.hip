// Batched decode and verification kernels (see nemochonk_mega_batch.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: every value is
// computed by the device code the separate kernels run.
#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kBWaves = kGemvWaves;  // 256-thread blocks
constexpr int kBThreads = kBWaves * kWave;
constexpr int kBProjBlockRows = kBWaves * kGemvRowsPerWave;  // 16
constexpr int kBPairs = kGdpHeads / 2;
constexpr int kBGateOff = kGdpChannels;
constexpr int kBAbOff = kBGateOff + kGdpHeads * kGdpValue;
constexpr int kBProjRows = kBAbOff + kGdpHeads + kGdpSteps * kGdpHeads;
constexpr int kBAbBlocks = (kBProjRows - kBAbOff) / kBProjBlockRows;  // 6
constexpr int kBPairProjBlocks =
    2 * (kGdpKey + kGdpSteps * kGdpKey + kGdpSteps * kGdpValue) /
    kBProjBlockRows;                                       // 88
constexpr int kBPairConv = 2 + 2 * kGdpSteps + kGdpSteps;  // 11 conv groups
constexpr int kBPairRecur = 2 * kRecurBlocksPerHead;       // 32 waves
constexpr int kBGateBlocks = kGdpHeads * kGdpValue / kBProjBlockRows;  // 96
constexpr int kBStripes = 3;
constexpr int kBStripeGateBlocks = kBGateBlocks / kBStripes;  // 32
constexpr int kBMaxRows = 16;

enum : int {
  kBSyncAb = 0,  // alpha/beta projection blocks done
  kBSyncPrep,    // GdpPrep rows done
  kBSyncExit = 3,
  kBSyncErr = 4,  // a wait gave up (sticky; never expected)
  kBSyncPair = 8,
  kBSyncConv = kBSyncPair + kBPairs,
  kBSyncHead = kBSyncConv + kBPairs,
  kBSyncGate = kBSyncHead + kGdpHeads,
  kBSyncWords = kBSyncGate + kBStripes,
};

/// Waits (the whole wave, uniformly) until *w >= target. Bounded: after
/// about a second it sets the error word and returns instead of hanging.
__device__ inline void BatchWait(unsigned* w, unsigned target, unsigned* err) {
  for (unsigned i = 0; i < (1u << 24); ++i) {
    if (__hip_atomic_load(w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
        target)
      return;
    __builtin_amdgcn_s_sleep(2);
  }
  __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// GdpMegaKernel's PairProjRow: first output row of projection block lb of
/// head pair p (its q rows, then its k and v rows of each step).
__device__ inline int BatchPairProjRow(int p, int lb) {
  if (lb < 16)
    return 2 * p * kGdpKey + kBProjBlockRows * lb;
  if (lb < 64) {
    const int j = lb - 16, s = j / 16, r = j % 16;
    return kGdpQ + (s * kGdpHeads + 2 * p) * kGdpKey + kBProjBlockRows * r;
  }
  const int j = lb - 64, s = j / 8, r = j % 8;
  return kGdpVOff + (s * kGdpHeads + 2 * p) * kGdpValue + kBProjBlockRows * r;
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

/// Blocks in index order; a wave only waits for lower-indexed blocks (or
/// earlier waves of its own block):
///   [kBAbBlocks * nch]  projection rows alpha and beta (nch token chunks)
///   [prep]              GdpPrep, a wave per row
///   per head pair p:
///     [kBPairProjBlocks * nch]  the pair's q, k and v projection rows
///     [gdp]   per lane its 11 GdpConv waves, then per lane its 32 GdpRecur
///             waves
///   [kBGateBlocks * nch]  the gate projection rows, stripe by stripe
///   [norm]  GdpGateNorm, a wave per (row, head)
/// Projection blocks are GemvQ8Kernel<kPT, 2, 8, kExact>'s blocks (block
/// (row block, chunk)), the GDP waves GdpConvKernel's, GdpPrepKernel's,
/// GdpRecurKernel's and GdpGateNormKernel's for the lane's rows. The last
/// wave to finish zeroes the counters.
/// kOne: every lane has one row (decode), a constant that keeps the
/// recurrence in few registers.
template<int kPT, bool kExact, bool kSnap, bool kOne>
__global__ __launch_bounds__(kBThreads) __attribute__((
    amdgpu_waves_per_eu(kExact ? 16 : 1))) void GdpBatchKernel(GdpBatchArgs A) {
  constexpr int kLds = kPT >= 3 ? kPT * 4 * kWave : 2 * kWave;  // float4s
  __shared__ __attribute__((aligned(16))) float4 lds[kLds];
  auto* sx = reinterpret_cast<float4(*)[4][kWave]>(lds);
  unsigned* sync = A.sync;
  unsigned* err = sync + kBSyncErr;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave, wave = tid / kWave;
  const int R = A.rows, nl = A.nlanes;
  const int nch = (R + kPT - 1) / kPT;
  const int prep_blocks = (R + kBWaves - 1) / kBWaves;
  const int pair_proj = kBPairProjBlocks * nch;
  const int pair_units = (kBPairConv + kBPairRecur) * nl;
  const int pair_blocks = pair_proj + (pair_units + kBWaves - 1) / kBWaves;
  const int ab_end = kBAbBlocks * nch;
  const int pairs_begin = ab_end + prep_blocks;
  const int pairs_end = pairs_begin + kBPairs * pair_blocks;
  const int gate_end = pairs_end + kBGateBlocks * nch;
  const unsigned total_waves =
      static_cast<unsigned>(gridDim.x) * static_cast<unsigned>(kBWaves);
  const auto finish = [&](unsigned waves) {
    const unsigned old = __hip_atomic_fetch_add(
        sync + kBSyncExit, waves, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old + waves == total_waves)
      for (int i = 0; i < kBSyncWords; ++i)
        if (i != kBSyncErr)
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
  int pb = -1;  // projection block within its range
  int row_base = 0;
  unsigned* word = nullptr;
  if (b0 < ab_end) {
    pb = b0;
    row_base = kBAbOff + kBProjBlockRows * (pb / nch);
    word = sync + kBSyncAb;
  } else if (b0 >= pairs_begin && b0 < pairs_end) {
    const int p = (b0 - pairs_begin) / pair_blocks;
    const int lb = (b0 - pairs_begin) % pair_blocks;
    if (lb < pair_proj) {
      pb = lb;
      row_base = BatchPairProjRow(p, pb / nch);
      word = sync + kBSyncPair + p;
    }
  } else if (b0 >= pairs_end && b0 < gate_end) {
    pb = b0 - pairs_end;
    row_base = kBGateOff + kBProjBlockRows * (pb / nch);
    word = sync + kBSyncGate + (pb / nch) / kBStripeGateBlocks;
  }
  if (pb >= 0) {
    // Block-uniform: keep the GEMV's addressing in scalar registers.
    GemvQ8Rows<kPT, kGemvRowsPerWave, kBWaves, kExact>(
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
      BatchWait(sync + kBSyncAb, static_cast<unsigned>(ab_end), err);
      GdpPrepRow(t, lane, A.proj, A.ld_proj, A.alpha_off, A.beta_off, A.a,
                 A.dt_bias, A.beta, A.g);
      wave_signal(sync + kBSyncPrep);
    }
    wave_done();
    return;
  }
  if (b0 < pairs_end) {
    const int p = (b0 - pairs_begin) / pair_blocks;
    const int u =
        ((b0 - pairs_begin) % pair_blocks - pair_proj) * kBWaves + wave;
    if (u < kBPairConv * nl) {
      const GdpBatchLane& L = A.lane[u / kBPairConv];
      const std::size_t t = static_cast<std::size_t>(L.row0);
      BatchWait(sync + kBSyncPair + p, static_cast<unsigned>(pair_proj), err);
      GdpConvWave(BatchPairConvGroup(p, u % kBPairConv), 0, lane, true,
                  A.proj + t * A.ld_proj, A.ld_proj, L.hist, A.conv_w,
                  A.conv + t * kGdpChannels, kGdpChannels, kOne ? 1 : L.rows,
                  L.conv_snap, 0);
      wave_signal(sync + kBSyncConv + p);
    } else if (u < pair_units) {
      const int r = u - kBPairConv * nl;
      const GdpBatchLane& L = A.lane[r / kBPairRecur];
      const int rr = r % kBPairRecur;
      const int h = 2 * p + rr / kRecurBlocksPerHead;
      const std::size_t t = static_cast<std::size_t>(L.row0);
      BatchWait(sync + kBSyncConv + p, static_cast<unsigned>(kBPairConv * nl),
                err);
      BatchWait(sync + kBSyncPrep, static_cast<unsigned>(R), err);
      float* wl = reinterpret_cast<float*>(lds) + wave * kWave;
      GdpRecurBlock<kSnap, 1>(h, rr % kRecurBlocksPerHead, lane, wl, L.state,
                              A.conv + t * kGdpChannels,
                              A.beta + t * kGdpSteps * kGdpHeads,
                              A.g + t * kGdpHeads, A.out + t * A.ldo, A.ldo,
                              kOne ? 1 : L.rows, L.state_snap, 0);
      wave_signal(sync + kBSyncHead + h);
    }
    wave_done();
    return;
  }
  const int n = (b0 - gate_end) * kBWaves + wave;
  if (n < R * kGdpHeads) {
    const int t = n / kGdpHeads, h = n % kGdpHeads;
    BatchWait(sync + kBSyncHead + h,
              static_cast<unsigned>(kRecurBlocksPerHead * nl), err);
    BatchWait(sync + kBSyncGate + h / (kGdpHeads / kBStripes),
              static_cast<unsigned>(kBStripeGateBlocks * nch), err);
    GdpGateNormHead(h, t, lane, A.out, A.ldo, A.gate, A.ld_gate, A.norm, A.eps,
                    nullptr);
  }
  wave_done();
}

}  // namespace

bool GdpBatchMega(hipStream_t s, const GdpBatchArgs& a) {
  const int rows = a.rows;
  if (rows < 8 || rows > kBMaxRows || a.nlanes < 1 ||
      a.nlanes > kBatchMaxLanes || a.sync == nullptr ||
      a.proj_w.n != kBProjRows || a.proj_w.k % 512 != 0)
    return false;
  bool snap = false, one = true;
  int next = 0;
  for (int l = 0; l < a.nlanes; ++l) {
    const GdpBatchLane& L = a.lane[l];
    if (L.row0 != next || L.rows < 1 || L.rows > kConvRows)
      return false;
    next += L.rows;
    snap = snap || L.state_snap != nullptr;
    one = one && L.rows == 1;
  }
  if (next != rows)
    return false;
  constexpr int kPT = 8;
  const int nch = (rows + kPT - 1) / kPT;
  const int pair_units = (kBPairConv + kBPairRecur) * a.nlanes;
  const int pair_blocks =
      kBPairProjBlocks * nch + (pair_units + kBWaves - 1) / kBWaves;
  const unsigned blocks =
      static_cast<unsigned>(kBAbBlocks * nch + (rows + kBWaves - 1) / kBWaves +
                            kBPairs * pair_blocks + kBGateBlocks * nch +
                            (rows * kGdpHeads + kBWaves - 1) / kBWaves);
  const bool exact = rows % kPT == 0;
  const auto run = [&]<bool kExact>() {
    if (snap)
      GdpBatchKernel<kPT, kExact, true, false><<<blocks, kBThreads, 0, s>>>(a);
    else if (one)
      GdpBatchKernel<kPT, kExact, false, true><<<blocks, kBThreads, 0, s>>>(a);
    else
      GdpBatchKernel<kPT, kExact, false, false><<<blocks, kBThreads, 0, s>>>(a);
  };
  if (exact)
    run.template operator()<true>();
  else
    run.template operator()<false>();
  return true;
}

std::size_t GdpBatchSyncBytes() {
  return kBSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
