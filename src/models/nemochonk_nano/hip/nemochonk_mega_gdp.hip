// Decode and verification GDP mixer in one launch (see nemochonk_mega_gdp.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: every value is
// computed by the device code the separate kernels run.
#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kMegaWaves = kGemvWaves;  // 256-thread blocks
constexpr int kMegaThreads = kMegaWaves * kWave;
constexpr int kProjBlockRows = kMegaWaves * kGemvRowsPerWave;  // 16
constexpr int kGdpPairs = kGdpHeads / 2;
constexpr int kGdpGateOff = kGdpChannels;                       // 16896
constexpr int kGdpAbOff = kGdpGateOff + kGdpHeads * kGdpValue;  // 18432
constexpr int kGdpProjRows = kGdpAbOff + kGdpHeads + kGdpSteps * kGdpHeads;
constexpr int kAbBlocks = (kGdpProjRows - kGdpAbOff) / kProjBlockRows;  // 6
/// A head pair's q, k and v rows (both heads, every step).
constexpr int kPairProjBlocks =
    2 * (kGdpKey + kGdpSteps * kGdpKey + kGdpSteps * kGdpValue) /
    kProjBlockRows;                                       // 88
constexpr int kPairConv = 2 + 2 * kGdpSteps + kGdpSteps;  // 11 conv groups
constexpr int kPairUnits = kPairConv + 2 * kRecurBlocksPerHead;  // 43 waves
constexpr int kPairGdpBlocks = (kPairUnits + kMegaWaves - 1) / kMegaWaves;
constexpr int kPairBlocks = kPairProjBlocks + kPairGdpBlocks;
constexpr int kGateBlocks = kGdpHeads * kGdpValue / kProjBlockRows;  // 96
constexpr int kNormBlocks = kGdpHeads / kMegaWaves;                  // 3
constexpr int kGdpOutK = kGdpHeads * kGdpValue;                      // 1536
constexpr int kOutRows = 1;  // gdp_out rows a wave: GemvQ8's one_row shape
constexpr int kOutBlocks = kEmbd / (kMegaWaves * kOutRows);  // 384
constexpr int kMaxRows = 6;  // more rows' recurrence would spill
static_assert(kNormBlocks * kMegaWaves == kGdpHeads, "a wave per head");

enum : int {
  kSyncAb = 0,  // alpha/beta projection blocks done
  kSyncPrep,    // GdpPrep rows done
  kSyncGate,    // gate projection blocks done
  kSyncNorm,    // heads normalized
  kSyncOut,     // gdp_out blocks done
  kSyncExit,    // waves finished
  kSyncErr,     // a wait gave up (sticky; never expected)
  kSyncPair = 8,
  kSyncConv = kSyncPair + kGdpPairs,
  kSyncHead = kSyncConv + kGdpPairs,
  kMegaSyncWords = kSyncHead + kGdpHeads,
};

/// Waits (the whole wave, uniformly) until *w >= target. Bounded: after
/// about a second it sets the error word and returns instead of hanging.
__device__ inline void MegaWait(unsigned* w, unsigned target, unsigned* err) {
  for (unsigned i = 0; i < (1u << 24); ++i) {
    if (__hip_atomic_load(w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
        target)
      return;
    __builtin_amdgcn_s_sleep(2);
  }
  __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// MegaWait for a whole block: wave 0 polls (fewer requests on the
/// counter's cache line), the others acquire after the barrier.
__device__ inline void MegaBlockWait(unsigned* w, unsigned target,
                                     unsigned* err) {
  if (threadIdx.x < kWave)
    MegaWait(w, target, err);
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

/// First output row of projection block lb < kPairProjBlocks of head pair
/// p: the pair's q rows, then its k and v rows of each step.
__device__ inline int PairProjRow(int p, int lb) {
  if (lb < 16)
    return 2 * p * kGdpKey + kProjBlockRows * lb;
  if (lb < 64) {
    const int j = lb - 16, s = j / 16, r = j % 16;
    return kGdpQ + (s * kGdpHeads + 2 * p) * kGdpKey + kProjBlockRows * r;
  }
  const int j = lb - 64, s = j / 8, r = j % 8;
  return kGdpVOff + (s * kGdpHeads + 2 * p) * kGdpValue + kProjBlockRows * r;
}

/// GdpConvWave group of conv unit u < kPairConv of pair p: the two q
/// groups, the two k groups of each step, the v group of each step (128
/// channels: both heads' 64).
__device__ inline int PairConvGroup(int p, int u) {
  if (u < 2)
    return 2 * p + u;
  if (u < 8) {
    const int s = (u - 2) / 2, hh = (u - 2) % 2;
    return kGdpHeads + s * kGdpHeads + 2 * p + hh;
  }
  return 4 * kGdpHeads + (u - 8) * (kGdpHeads / 2) + p;
}

/// Blocks run in index order, so a wave only waits for lower-indexed blocks
/// (or its own block's waves), which are resident or done:
///   [kAbBlocks]   projection rows alpha and beta
///   [1]           GdpPrep, wave t for row t
///   per head pair p (heads 2p, 2p + 1):
///     [kPairProjBlocks] the pair's q, k and v projection rows
///     [kPairGdpBlocks]  its 11 GdpConv waves, then its 32 GdpRecur waves
///   [kGateBlocks] the gate projection rows (the GDP above runs meanwhile)
///   [kNormBlocks] GdpGateNorm, a wave per head
///   kTail (one row): [kOutBlocks] gdp_out, then [hc] the HC write/read
/// Each projection and gdp_out block is GemvQ8Kernel's block for the same
/// rows, each GDP wave GdpDecodeFusedKernel's, each HC block
/// HcWriteReadKernel's. The last wave to finish zeroes the counters.
template<int R, bool kSnap, bool kTail>
__global__ __launch_bounds__(kMegaThreads) void GdpMegaKernel(GdpMegaArgs A) {
  // GemvQ8's shapes: rows 3 runs the 4-token block, inexact.
  constexpr int kPT = R == 3 ? 4 : R;
  // One row: the recurrence of a known row count unrolls into few registers
  // (95 VGPRs in all); more rows load one row ahead (kRecurAhead would cost
  // occupancy that the projection needs). Same values either way.
  constexpr int kAhead = R == 1 ? kRecurAhead : 1;
  constexpr int kLds = kPT >= 3 ? kPT * 4 * kWave : 2 * kWave;  // float4s
  __shared__ __attribute__((aligned(16))) float4 lds[kLds];
  auto* sx = reinterpret_cast<float4(*)[4][kWave]>(lds);
  unsigned* sync = A.sync;
  unsigned* err = sync + kSyncErr;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave, wave = tid / kWave;
  const unsigned total_waves =
      static_cast<unsigned>(gridDim.x) * static_cast<unsigned>(kMegaWaves);
  // One lane per call; the call that completes the count resets every word.
  const auto finish = [&](unsigned waves) {
    const unsigned old = __hip_atomic_fetch_add(
        sync + kSyncExit, waves, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old + waves == total_waves)
      for (int i = 0; i < kMegaSyncWords; ++i)
        if (i != kSyncErr)
          sync[i] = 0;
  };
  const auto block_done = [&](unsigned* word) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      if (word != nullptr)
        __hip_atomic_fetch_add(word, 1u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
      finish(kMegaWaves);
    }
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
  const auto proj = [&](int row_base) {
    GemvQ8Rows<kPT, kGemvRowsPerWave, kMegaWaves, R != 3>(
        row_base, 0, lane, wave, sx, A.proj_w.qs, A.proj_w.d, A.proj_w.n,
        A.proj_w.k, A.proj_w.ldq, A.x, A.ldx, A.proj, A.ld_proj, R,
        static_cast<int>(Epilogue::kStore));
  };
  int b = static_cast<int>(blockIdx.x);
  if (b < kAbBlocks) {
    proj(kGdpAbOff + kProjBlockRows * b);
    block_done(sync + kSyncAb);
    return;
  }
  b -= kAbBlocks;
  if (b == 0) {
    if (wave < R) {
      MegaWait(sync + kSyncAb, kAbBlocks, err);
      GdpPrepRow(wave, lane, A.proj, A.ld_proj, A.alpha_off, A.beta_off, A.a,
                 A.dt_bias, A.beta, A.g);
      wave_signal(sync + kSyncPrep);
    }
    wave_done();
    return;
  }
  b -= 1;
  if (b < kGdpPairs * kPairBlocks) {
    const int p = b / kPairBlocks, lb = b % kPairBlocks;
    if (lb < kPairProjBlocks) {
      proj(PairProjRow(p, lb));
      block_done(sync + kSyncPair + p);
      return;
    }
    const int u = (lb - kPairProjBlocks) * kMegaWaves + wave;
    if (u < kPairConv) {
      MegaWait(sync + kSyncPair + p, kPairProjBlocks, err);
      GdpConvWave(PairConvGroup(p, u), 0, lane, true, A.proj, A.ld_proj, A.hist,
                  A.conv_w, A.conv, kGdpChannels, R, A.conv_snap, A.tree_mode);
      wave_signal(sync + kSyncConv + p);
    } else if (u < kPairUnits) {
      const int r = u - kPairConv;
      const int h = 2 * p + r / kRecurBlocksPerHead;
      MegaWait(sync + kSyncConv + p, kPairConv, err);
      MegaWait(sync + kSyncPrep, R, err);
      GdpRecurBlock<kSnap, kAhead>(h, r % kRecurBlocksPerHead, lane,
                                   reinterpret_cast<float*>(lds) + wave * kWave,
                                   A.state, A.conv, A.beta, A.g, A.out, A.ldo,
                                   R, A.state_snap, A.tree_mode);
      wave_signal(sync + kSyncHead + h);
    }
    wave_done();
    return;
  }
  b -= kGdpPairs * kPairBlocks;
  if (b < kGateBlocks) {
    proj(kGdpGateOff + kProjBlockRows * b);
    block_done(sync + kSyncGate);
    return;
  }
  b -= kGateBlocks;
  if (b < kNormBlocks) {
    const int h = b * kMegaWaves + wave;
    MegaWait(sync + kSyncHead + h, kRecurBlocksPerHead, err);
    MegaWait(sync + kSyncGate, kGateBlocks, err);
    for (int t = 0; t < R; ++t)
      GdpGateNormHead(h, t, lane, A.out, A.ldo, A.gate, A.ld_gate, A.norm,
                      A.eps, nullptr);
    wave_signal(sync + kSyncNorm);
    wave_done();
    return;
  }
  b -= kNormBlocks;
  if constexpr (kTail) {
    if (b < kOutBlocks) {
      MegaBlockWait(sync + kSyncNorm, kGdpHeads, err);
      GemvQ8Rows<R, kOutRows, kMegaWaves, true>(
          b * kMegaWaves * kOutRows, 0, lane, wave, sx, A.out_w.qs, A.out_w.d,
          A.out_w.n, A.out_w.k, A.out_w.ldq, A.out, A.ldo, A.y, A.ldy, R,
          static_cast<int>(Epilogue::kStore));
      block_done(sync + kSyncOut);
      return;
    }
    b -= kOutBlocks;
    MegaBlockWait(sync + kSyncOut, kOutBlocks, err);
    HcWriteReadRow<false, false>(b, reinterpret_cast<float*>(lds), A.streams,
                                 nullptr, nullptr, nullptr, A.mix, A.write, A.y,
                                 A.hc_read, A.hc_norm, A.xf, nullptr, nullptr,
                                 nullptr, A.hc_eps, A.ldxf, A.ldy, 0);
    block_done(nullptr);
  }
}

}  // namespace

GdpMegaRan GdpLayerMega(hipStream_t s, const GdpMegaArgs& a) {
  const int rows = a.rows;
  if (rows < 1 || rows > kMaxRows || a.sync == nullptr ||
      a.proj_w.n != kGdpProjRows || a.proj_w.k % 512 != 0)
    return GdpMegaRan::kNo;
  // gdp_out and the HC write in the launch: one row (verification rows'
  // higher register count makes that gdp_out slower than its own launch).
  const bool tail = rows == 1 && a.out_w.qs != nullptr &&
                    a.streams != nullptr && a.out_w.n == kEmbd &&
                    a.out_w.k == kGdpOutK;
  const unsigned blocks = static_cast<unsigned>(
      kAbBlocks + 1 + kGdpPairs * kPairBlocks + kGateBlocks + kNormBlocks +
      (tail ? kOutBlocks + rows : 0));
  const auto run = [&]<int kR, bool kTail>() {
    if (a.state_snap != nullptr)
      GdpMegaKernel<kR, true, kTail><<<blocks, kMegaThreads, 0, s>>>(a);
    else
      GdpMegaKernel<kR, false, kTail><<<blocks, kMegaThreads, 0, s>>>(a);
  };
  switch (rows) {
    case 1:
      if (tail)
        run.template operator()<1, true>();
      else
        run.template operator()<1, false>();
      break;
    case 2:
      run.template operator()<2, false>();
      break;
    case 3:
      run.template operator()<3, false>();
      break;
    case 4:
      run.template operator()<4, false>();
      break;
    case 5:
      run.template operator()<5, false>();
      break;
    default:
      run.template operator()<6, false>();
      break;
  }
  return tail ? GdpMegaRan::kAll : GdpMegaRan::kMixer;
}

std::size_t GdpMegaSyncBytes() {
  return kMegaSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
