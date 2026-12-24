// Decode and verification GDP mixer in one launch (see nemochonk_mega_gdp.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: every value is
// computed by the device code the separate kernels run.
#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_waits.hpp"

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
/// gdp_out rows a wave: four, so that the 96 blocks are resident (with
/// their rows' weights loaded) before the norm completes.
constexpr int kOutGroups = 4;
constexpr int kOutBlocks = kEmbd / (kMegaWaves * kOutGroups);  // 96
constexpr int kMaxRows = 7;  // eight rows: faster as separate launches
static_assert(kNormBlocks * kMegaWaves == kGdpHeads, "a wave per head");
static_assert(kGdpLogProj == kGdpProjRows && kGdpLogConv == kGdpChannels &&
                  kGdpLogDelta == kGdpSteps * kGdpHeads * kGdpValue &&
                  kGdpLogG == kGdpHeads,
              "GdpRowLog's row strides");
/// Stripe s: heads 8s..8s+7, gdp_out's k chunk s of 512, norm block s.
constexpr int kStripes = kNormBlocks;
constexpr int kStripeGateBlocks = kGateBlocks / kStripes;  // 32
static_assert(kGdpOutK == kStripes * 512, "a GemvQ8 k chunk per stripe");

enum : int {
  kSyncAb = 0,  // alpha/beta projection blocks done
  kSyncPrep,    // GdpPrep rows done
  kSyncOut,     // gdp_out blocks done
  kSyncExit,    // waves finished
  kSyncPair = 8,
  kSyncConv = kSyncPair + kGdpPairs,
  kSyncHead = kSyncConv + kGdpPairs,
  kSyncGate = kSyncHead + kGdpHeads,  // a stripe's gate blocks done
  kSyncNorm = kSyncGate + kStripes,   // a stripe's heads normalized
  kMegaSyncWords = kSyncNorm + kStripes,
};

/// WaitAtLeast for a whole block: wave 0 polls (fewer requests on the
/// counter's cache line), the others acquire after the barrier.
__device__ inline void MegaBlockWait(unsigned* w, unsigned target,
                                     const WaitBound& waits) {
  if (threadIdx.x < kWave)
    WaitAtLeast<2>(w, target, waits);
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

/// gdp_out of one token, rows row0 + g * kMegaWaves (g < kGroups): the
/// loads, products and sums of GemvQ8Rows<1, 1, kMegaWaves, true>, in its
/// order. Its three 512-wide k chunks are stripes; the rows' weights load
/// first, then chunk s waits for `wait(s)` before reading x.
template<int kGroups, class Wait>
__device__ __forceinline__ void OutGemvStriped(
    int row0, int lane, const std::int8_t* __restrict__ qs,
    const __half* __restrict__ d, int ldq, const float* __restrict__ x,
    float* __restrict__ y, Wait wait) {
  constexpr int kb = kGdpOutK / 32;
  int4 q[kGroups][kStripes];
  float sc[kGroups][kStripes];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const std::size_t row = row0 + g * kMegaWaves;
#pragma unroll
    for (int it = 0; it < kStripes; ++it) {
      const int off = it * 512 + lane * 16;
      q[g][it] = *reinterpret_cast<const int4*>(qs + row * ldq + off);
      sc[g][it] = __half2float(d[row * kb + off / 32]);
    }
  }
  float acc[kGroups] = {};
#pragma unroll
  for (int it = 0; it < kStripes; ++it) {
    const int off = it * 512 + lane * 16;
    wait(it);
    const float4* xp = reinterpret_cast<const float4*>(x + off);
    float xv[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = xp[i];
      xv[4 * i] = v.x;
      xv[4 * i + 1] = v.y;
      xv[4 * i + 2] = v.z;
      xv[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int w4[4] = {q[g][it].x, q[g][it].y, q[g][it].z, q[g][it].w};
      float s = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float qv = static_cast<float>(
            static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
        s = fmaf(qv, xv[i], s);
      }
      acc[g] = fmaf(sc[g][it], s, acc[g]);
    }
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const float v = WaveSum(acc[g]);
    if (lane == 0)
      y[row0 + g * kMegaWaves] = v;
  }
}

/// Q6_K counterpart of OutGemvStriped: loads and SWAR-unpacks all kGroups x
/// kStripes Q6_K slices into registers before waiting on wait(s), matching
/// GemvQ6Rows<1, 1, kMegaWaves, true> bit-for-bit.
template<int kGroups, class Wait>
__device__ __forceinline__ void OutGemvStripedQ6(
    int row0, int lane, const std::uint8_t* __restrict__ ql,
    const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d,
    int ld_ql, const float* __restrict__ x, float* __restrict__ y, Wait wait) {
  constexpr int k_qh = Q6QhStride(kGdpOutK);
  constexpr int k_sc = Q6ScStride(kGdpOutK);
  constexpr int k_sb = kGdpOutK / 256;
  const int lane_off = lane * 16;
  const int ql_lane = Q6QlOffset16(lane_off);
  const int qh_lane = Q6QhOffset16(lane_off);
  const int ql_shift = Q6QlShift(lane_off);
  const int qh_shift = Q6QhShift(lane_off);
  int4 q[kGroups][kStripes];
  float sc[kGroups][kStripes];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const std::size_t row = row0 + g * kMegaWaves;
#pragma unroll
    for (int it = 0; it < kStripes; ++it) {
      const int off0 = it * 512;
      const int off = off0 + lane_off;
      const uint4 ql4 = *reinterpret_cast<const uint4*>(
          ql + row * ld_ql + (off0 >> 1) + ql_lane);
      const uint4 qh4 = *reinterpret_cast<const uint4*>(
          qh + row * k_qh + (off0 >> 2) + qh_lane);
      q[g][it] = Q6Unpack16(ql4, qh4, ql_shift, qh_shift);
      sc[g][it] = __half2float(d[row * k_sb + (off >> 8)]) *
                  static_cast<float>(scales[row * k_sc + (off >> 4)]);
    }
  }
  float acc[kGroups] = {};
#pragma unroll
  for (int it = 0; it < kStripes; ++it) {
    const int off = it * 512 + lane_off;
    wait(it);
    const float4* xp = reinterpret_cast<const float4*>(x + off);
    float xv[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = xp[i];
      xv[4 * i] = v.x;
      xv[4 * i + 1] = v.y;
      xv[4 * i + 2] = v.z;
      xv[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int w4[4] = {q[g][it].x, q[g][it].y, q[g][it].z, q[g][it].w};
      float s = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float qv = static_cast<float>(
            static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
        s = fmaf(qv, xv[i], s);
      }
      acc[g] = fmaf(sc[g][it], s, acc[g]);
    }
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const float v = WaveSum(acc[g]);
    if (lane == 0)
      y[row0 + g * kMegaWaves] = v;
  }
}

/// Compile-time k for Q6_K projection at one row (unrolls the stripe loop
/// without spilling on R >= 2).
template<int R>
constexpr int kProjQ6K = R == 1 ? kEmbd : 0;

/// Stripes of the projection whose weight loads issue together
/// (GemvQ8Rows): all at one row, which has the registers.
template<int R>
constexpr int kProjAhead = R == 1 ? 6 : 1;

/// Waves per SIMD the kernel is compiled for (at least): 12 (120 VGPRs)
/// where that spills nothing.
template<int R>
constexpr unsigned kMegaMinWaves = R == 1   ? 1
                                   : R == 3 ? 10
                                            : 12;

/// Blocks run in index order, so a wave only waits for lower-indexed blocks
/// (or its own block's waves), which are resident or done:
///   [kAbBlocks]   projection rows alpha and beta
///   [1]           GdpPrep, wave t for row t
///   per head pair p (heads 2p, 2p + 1):
///     [kPairProjBlocks] the pair's q, k and v projection rows
///     [kPairGdpBlocks]  its 11 GdpConv waves, then its 32 GdpRecur waves
///   [kGateBlocks] the gate projection rows (the GDP above runs meanwhile),
///                 stripe by stripe
///   [kNormBlocks] GdpGateNorm, a wave per head, block s for stripe s
///   kTail (one row): [kOutBlocks] gdp_out, then [hc] the HC write/read
/// Each projection block is GemvQ8Kernel's block for the same rows, each
/// gdp_out wave computes GemvQ8Kernel's values for its rows, each GDP wave
/// GdpDecodeFusedKernel's (seven rows: GdpRecurBlockLds, the same values),
/// each HC block HcWriteReadKernel's. The last wave to finish zeroes the
/// counters. kLog: a verification's row log (delta) and the replay of the
/// last one's kept rows, which the conv and recurrence waves do before they
/// wait for this launch's rows.
template<int R, bool kLog, bool kTail, bool kProjQ6 = false,
         bool kOutQ6 = false>
__global__ __launch_bounds__(kMegaThreads) __attribute__((
    amdgpu_waves_per_eu(kMegaMinWaves<R>))) void GdpMegaKernel(GdpMegaArgs A) {
  // GemvQ8's shapes: rows 3 runs the 4-token block, inexact.
  constexpr int kPT = R == 3 ? 4 : R;
  // One row: the recurrence of a known row count unrolls into few
  // registers (95 VGPRs in all). Up to six rows load one row ahead
  // (kRecurAhead would cost occupancy that the projection needs); seven
  // stage each row's keys in LDS instead (GdpRecurBlock spills there;
  // GdpRecurBlockLds is slightly slower below). Same values in all.
  constexpr int kAhead = R == 1 ? kRecurAhead : 1;
  constexpr bool kLdsRec = R > 6;
  constexpr int kRecLds =
      kLdsRec ? kMegaWaves * kRecurLdsFloats / 4 : 2 * kWave;
  // Four rows may be a tree: the state of row 3's parent, a wave each.
  constexpr int kParentLds = kLog && R == 4 ? kMegaWaves * kWave * 4 : 0;
  constexpr int kLds = kPT >= 3 && kPT * 4 * kWave > kRecLds + kParentLds
                           ? kPT * 4 * kWave
                           : kRecLds + kParentLds;  // float4s
  __shared__ __attribute__((aligned(16))) float4 lds[kLds];
  auto* sx = reinterpret_cast<float4(*)[4][kWave]>(lds);
  unsigned* sync = A.sync;
  const WaitBound waits = A.waits;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave;
  // Uniform, so that a wave's rows and head address from scalar registers.
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const unsigned total_waves =
      static_cast<unsigned>(gridDim.x) * static_cast<unsigned>(kMegaWaves);
  // One lane per call; the call that completes the count resets every word.
  const auto finish = [&](unsigned waves) {
    const unsigned old = __hip_atomic_fetch_add(
        sync + kSyncExit, waves, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old + waves == total_waves)
      for (int i = 0; i < kMegaSyncWords; ++i)
        sync[i] = 0;
  };
  const auto block_done = [&](unsigned* word) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      if (word != nullptr) {
        const unsigned old = __hip_atomic_fetch_add(word, 1u, __ATOMIC_RELEASE,
                                                    __HIP_MEMORY_SCOPE_AGENT);
        if (A.pairs_done != nullptr && word >= sync + kSyncPair &&
            word < sync + kSyncConv && old == kPairProjBlocks - 1)
          __hip_atomic_fetch_add(A.pairs_done, 1u, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
      }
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
  // The projection blocks first, through one call site (each inlined copy
  // of the GEMV costs registers).
  const int b0 = static_cast<int>(blockIdx.x);
  constexpr int kPairsEnd = kAbBlocks + 1 + kGdpPairs * kPairBlocks;
  int row_base = -1;
  unsigned* word = nullptr;
  if (b0 < kAbBlocks) {
    row_base = kGdpAbOff + kProjBlockRows * b0;
    word = sync + kSyncAb;
  } else if (b0 > kAbBlocks && b0 < kPairsEnd) {
    const int p = (b0 - kAbBlocks - 1) / kPairBlocks;
    const int lb = (b0 - kAbBlocks - 1) % kPairBlocks;
    if (lb < kPairProjBlocks) {
      row_base = PairProjRow(p, lb);
      word = sync + kSyncPair + p;
    }
  } else if (b0 >= kPairsEnd && b0 < kPairsEnd + kGateBlocks) {
    row_base = kGdpGateOff + kProjBlockRows * (b0 - kPairsEnd);
    word = sync + kSyncGate + (b0 - kPairsEnd) / kStripeGateBlocks;
  }
  if (row_base >= 0) {
    if constexpr (kProjQ6) {
      GemvQ6Rows<kPT, kGemvRowsPerWave, kMegaWaves, R != 3, kProjQ6K<R>>(
          row_base, 0, lane, wave, sx, A.proj_w.q6.ql, A.proj_w.q6.qh,
          A.proj_w.q6.scales, A.proj_w.q6.d, A.proj_w.q6.n, A.proj_w.q6.k,
          A.proj_w.q6.ld_ql, A.x, A.ldx, A.proj, A.ld_proj, R,
          static_cast<int>(Epilogue::kStore));
    } else {
      GemvQ8Rows<kPT, kGemvRowsPerWave, kMegaWaves, R != 3, kEmbd, true,
                 kProjAhead<R>>(
          row_base, 0, lane, wave, sx, A.proj_w.q8.qs, A.proj_w.q8.d,
          A.proj_w.q8.n, A.proj_w.q8.k, A.proj_w.q8.ldq, A.x, A.ldx, A.proj,
          A.ld_proj, R, static_cast<int>(Epilogue::kStore));
    }
    block_done(word);
    return;
  }
  int b = b0 - kAbBlocks;
  if (b == 0) {
    if (wave < R) {
      WaitAtLeast<2>(sync + kSyncAb, kAbBlocks, waits);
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
    const int u = (lb - kPairProjBlocks) * kMegaWaves + wave;
    if (u < kPairConv) {
      WaitAtLeast<2>(sync + kSyncPair + p, kPairProjBlocks, waits);
      GdpConvWave<kLog>(PairConvGroup(p, u), 0, lane, A.delta == nullptr,
                        A.proj, A.ld_proj, A.hist, A.conv_w, A.conv,
                        kGdpChannels, R, A.tree_mode, A.replay);
      wave_signal(sync + kSyncConv + p);
    } else if (u < kPairUnits) {
      const int r = u - kPairConv;
      const int h = 2 * p + r / kRecurBlocksPerHead;
      const auto ready = [&]() {
        WaitAtLeast<2>(sync + kSyncConv + p, kPairConv, waits);
        WaitAtLeast<2>(sync + kSyncPrep, R, waits);
      };
      float* wl = reinterpret_cast<float*>(lds);
      const int by = r % kRecurBlocksPerHead;
      if constexpr (!kLog) {
        ready();
        GdpRecurBlock<kAhead>(h, by, lane, wl + wave * kWave, A.state, A.conv,
                              A.beta, A.g, A.out, A.ldo, R);
      } else {
        float* parent = kParentLds > 0
                            ? wl + kRecLds * 4 + wave * kWave * kRecurKeys
                            : nullptr;
        const GdpRecurLog<decltype(ready)> log{A.replay, A.delta, parent,
                                               ready};
        if constexpr (!kLdsRec)
          GdpRecurBlock<kAhead>(h, by, lane, wl + wave * kWave, A.state, A.conv,
                                A.beta, A.g, A.out, A.ldo, R, A.tree_mode, log);
        else
          GdpRecurBlockLds(h, by, lane, wl + wave * kRecurLdsFloats, A.state,
                           A.conv, A.beta, A.g, A.out, A.ldo, R, log);
      }
      wave_signal(sync + kSyncHead + h);
    }
    wave_done();
    return;
  }
  b -= kGdpPairs * kPairBlocks;
  b -= kGateBlocks;
  if (b < kNormBlocks) {
    const int h = b * kMegaWaves + wave;
    WaitAtLeast<2>(sync + kSyncHead + h, kRecurBlocksPerHead, waits);
    WaitAtLeast<2>(sync + kSyncGate + b, kStripeGateBlocks, waits);
    for (int t = 0; t < R; ++t)
      GdpGateNormHead(h, t, lane, A.out, A.ldo, A.gate, A.ld_gate, A.norm,
                      A.eps, nullptr);
    wave_signal(sync + kSyncNorm + b);
    wave_done();
    return;
  }
  b -= kNormBlocks;
  if constexpr (kTail) {
    if (b < kOutBlocks) {
      static_assert(R == 1, "gdp_out of one row");
      if constexpr (kOutQ6) {
        OutGemvStripedQ6<kOutGroups>(
            b * kMegaWaves * kOutGroups + wave, lane, A.out_w.q6.ql,
            A.out_w.q6.qh, A.out_w.q6.scales, A.out_w.q6.d, A.out_w.q6.ld_ql,
            A.out, A.y, [&](int st) {
              MegaBlockWait(sync + kSyncNorm + st, kMegaWaves, waits);
            });
      } else {
        OutGemvStriped<kOutGroups>(
            b * kMegaWaves * kOutGroups + wave, lane, A.out_w.q8.qs,
            A.out_w.q8.d, A.out_w.q8.ldq, A.out, A.y, [&](int st) {
              MegaBlockWait(sync + kSyncNorm + st, kMegaWaves, waits);
            });
      }
      block_done(sync + kSyncOut);
      return;
    }
    b -= kOutBlocks;
    MegaBlockWait(sync + kSyncOut, kOutBlocks, waits);
    HcWriteReadRow<false, false>(b, reinterpret_cast<float*>(lds), A.streams,
                                 nullptr, nullptr, nullptr, A.mix, A.write, A.y,
                                 A.hc_read, A.hc_norm, A.xf, nullptr, nullptr,
                                 nullptr, A.hc_eps, A.ldxf, A.ldy, 0);
    block_done(nullptr);
  }
}

static_assert(kGdpMegaPairs == kGdpPairs);

__global__ __launch_bounds__(kWave) void GdpWaitPairsKernel(
    const unsigned* done, unsigned target) {
  for (int i = 0; i < (1 << 16); ++i) {
    if (static_cast<int>(__hip_atomic_load(done, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT) -
                         target) >= 0)
      return;
    __builtin_amdgcn_s_sleep(4);
  }
}

}  // namespace

void GdpWaitPairs(hipStream_t s, const unsigned* pairs_done, unsigned target) {
  GdpWaitPairsKernel<<<1, kWave, 0, s>>>(pairs_done, target);
}

GdpMegaRan GdpLayerMega(hipStream_t s, const GdpMegaArgs& a) {
  const int rows = a.rows;
  if (rows < 1 || rows > kMaxRows || a.sync == nullptr ||
      a.waits.gave_up == nullptr || a.proj_w.empty() ||
      a.proj_w.n() != kGdpProjRows || a.proj_w.k() != kEmbd ||
      (!a.proj_w.is_q6 && !a.proj_w.q8.tail))
    return GdpMegaRan::kNo;
  // gdp_out and the HC write in the launch: one row (with more, holding
  // the gdp_out rows' weights costs the projection occupancy, and the tail
  // gains nothing over its own launches).
  const bool tail = rows == 1 && !a.out_w.empty() && a.streams != nullptr &&
                    a.out_w.n() == kEmbd && a.out_w.k() == kGdpOutK;
  const bool proj_q6 = a.proj_w.is_q6;
  const bool out_q6 = tail && a.out_w.is_q6;
  const unsigned blocks = static_cast<unsigned>(
      kAbBlocks + 1 + kGdpPairs * kPairBlocks + kGateBlocks + kNormBlocks +
      (tail ? kOutBlocks + rows : 0));
  const auto run_no_tail = [&]<int kR, bool kLog>() {
    if (proj_q6)
      GdpMegaKernel<kR, kLog, false, true, false>
          <<<blocks, kMegaThreads, 0, s>>>(a);
    else
      GdpMegaKernel<kR, kLog, false, false, false>
          <<<blocks, kMegaThreads, 0, s>>>(a);
  };
  const auto run_tail = [&]<bool kLog>() {
    if (proj_q6 && out_q6)
      GdpMegaKernel<1, kLog, true, true, true>
          <<<blocks, kMegaThreads, 0, s>>>(a);
    else if (proj_q6)
      GdpMegaKernel<1, kLog, true, true, false>
          <<<blocks, kMegaThreads, 0, s>>>(a);
    else if (out_q6)
      GdpMegaKernel<1, kLog, true, false, true>
          <<<blocks, kMegaThreads, 0, s>>>(a);
    else
      GdpMegaKernel<1, kLog, true, false, false>
          <<<blocks, kMegaThreads, 0, s>>>(a);
  };
  switch (rows) {
    case 1:
      if (a.delta != nullptr)
        return GdpMegaRan::kNo;  // one row: always kept
      if (a.replay.n > 0) {
        if (tail)
          run_tail.template operator()<true>();
        else
          run_no_tail.template operator()<1, true>();
      } else {
        if (tail)
          run_tail.template operator()<false>();
        else
          run_no_tail.template operator()<1, false>();
      }
      break;
    case 2:
      run_no_tail.template operator()<2, true>();
      break;
    case 3:
      run_no_tail.template operator()<3, true>();
      break;
    case 4:
      run_no_tail.template operator()<4, true>();
      break;
    case 5:
      run_no_tail.template operator()<5, true>();
      break;
    case 6:
      run_no_tail.template operator()<6, true>();
      break;
    default:
      run_no_tail.template operator()<7, true>();
      break;
  }
  return tail ? GdpMegaRan::kAll : GdpMegaRan::kMixer;
}

std::size_t GdpMegaSyncBytes() {
  return kMegaSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
