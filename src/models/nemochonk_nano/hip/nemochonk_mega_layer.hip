// Decode and verification MoE layer launches merged with device-side counters
// (see nemochonk_mega_layer.hpp). Compiled without -ffast-math, like
// nemochonk_kernels.hip: every value is computed with the separate kernels'
// arithmetic.
#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_layer.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kRouteWaves = kGemvWaves;  // 256-thread blocks
constexpr int kRouteThreads = kRouteWaves * kWave;
constexpr int kRouteExperts = 512, kRouteUsed = 10;
constexpr int kRouterBlocks = kRouteExperts / kRouteWaves;  // 64
constexpr int kLatRows = 768;
constexpr int kRouteK = 3072;  // the router's and latent down's columns
/// A latent down row a wave (GemvQ8 takes kGemvRowsPerWave; a row's
/// values do not depend on it).
constexpr int kLatBlocks = kLatRows / kRouteWaves;  // 96
/// Experts a selection thread: i * 256 + t for thread t.
constexpr int kSelPer = kRouteExperts / kRouteThreads;  // 2
/// Selection candidates: kRouteUsed of each group of 32 experts.
constexpr int kCands = kRouteExperts / kWave * kRouteUsed;  // 160
constexpr int kRouteMaxRows = 8;

/// MoeRouteKernel's blocks for R rows.
constexpr int MoeRouteBlocks(int r) {
  return kRouterBlocks + r + kLatBlocks;
}

enum : int {
  kRouteSyncRouter = 0,  // router blocks done
  kRouteSyncExit = 1,    // blocks finished
  kRouteSyncErr = 4,     // a wait gave up (sticky; never expected)
  kRouteSyncWords = 8,
};

/// Waits (the whole wave, uniformly) until *w >= target. Bounded: after
/// about a second it sets the error word and returns instead of hanging.
__device__ inline void RouteWait(unsigned* w, unsigned target, unsigned* err) {
  for (unsigned i = 0; i < (1u << 24); ++i) {
    if (__hip_atomic_load(w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
        target)
      return;
    __builtin_amdgcn_s_sleep(2);
  }
  __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// GemvDenseRows<true, R, exact> for one wave's row of a bf16 matrix with
/// kK columns: every weight load issued before the first FMA (the separate
/// kernel's loop keeps one stripe in flight), then each token's
/// GemvDenseRows products and sums in its order (x read from global memory;
/// the kernel stages it in LDS from the same addresses at R >= 3).
template<int R, int kK>
__device__ __forceinline__ void DenseRowAhead(
    int row, int lane, const std::uint16_t* __restrict__ w,
    const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy) {
  constexpr int kS = kK / 256;
  uint4 u[kS];
#pragma unroll
  for (int s = 0; s < kS; ++s)
    u[s] = *reinterpret_cast<const uint4*>(
        w + static_cast<std::size_t>(row) * kK + s * 256 + lane * 8);
  // Tokens outer: a token's x stripes are loaded as its sums need them.
#pragma unroll 1
  for (int tt = 0; tt < R; ++tt) {
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      const int off = s * 256 + lane * 8;
      const std::uint32_t uu[4] = {u[s].x, u[s].y, u[s].z, u[s].w};
      float wv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[2 * i] = __uint_as_float(uu[i] << 16);
        wv[2 * i + 1] = __uint_as_float(uu[i] & 0xFFFF0000u);
      }
      const float4* xp = reinterpret_cast<const float4*>(
          x + static_cast<std::size_t>(tt) * ldx + off);
      const float4 a = xp[0], b = xp[1];
      const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc = fmaf(wv[i], xv[i], acc);
    }
    const float v = WaveSum(acc);
    if (lane == 0)
      y[static_cast<std::size_t>(tt) * ldy + row] = v;
  }
}

/// One wave's row of a Q8 matrix with kK columns held in registers: lane
/// l's 16 values and scale of each 512-value stripe (GemvQ8Rows' lanes; at
/// a partial last stripe only the lanes inside it).
template<int kK>
struct Q8RowRegs {
  static constexpr int kS = (kK + 511) / 512, kb = kK / 32;
  int4 q[kS];
  float sc[kS];
  static __device__ __forceinline__ bool In(int s, int lane) {
    return kK % 512 == 0 || s * 512 + lane * 16 < kK;
  }
  /// Issues every load of the row.
  __device__ __forceinline__ void Load(int row, int lane,
                                       const std::int8_t* __restrict__ qs,
                                       const __half* __restrict__ d, int ldq) {
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      const int off = s * 512 + lane * 16;
      if (In(s, lane)) {
        q[s] = *reinterpret_cast<const int4*>(
            qs + static_cast<std::size_t>(row) * ldq + off);
        sc[s] = __half2float(d[static_cast<std::size_t>(row) * kb + off / 32]);
      }
    }
  }
  /// GemvQ8Rows' products and sums of each of R tokens, in its order (the
  /// 16-term dot in order, scaled into the accumulator; stripes outside a
  /// lane add nothing), then its kStore or kAdd epilogue.
  template<int R, bool kAdd>
  __device__ __forceinline__ void Dot(int row, int lane,
                                      const float* __restrict__ x, int ldx,
                                      float* __restrict__ y, int ldy) const {
#pragma unroll 1
    for (int tt = 0; tt < R; ++tt) {
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < kS; ++s) {
        if (!In(s, lane))
          continue;
        const int off = s * 512 + lane * 16;
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(tt) * ldx + off);
        float xv[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 v = xp[i];
          xv[4 * i] = v.x;
          xv[4 * i + 1] = v.y;
          xv[4 * i + 2] = v.z;
          xv[4 * i + 3] = v.w;
        }
        const int w4[4] = {q[s].x, q[s].y, q[s].z, q[s].w};
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float qv = static_cast<float>(
              static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
          sum = fmaf(qv, xv[i], sum);
        }
        acc = fmaf(sc[s], sum, acc);
      }
      const float v = WaveSum(acc);
      if (lane == 0) {
        float* out = y + static_cast<std::size_t>(tt) * ldy + row;
        *out = kAdd ? *out + v : v;
      }
    }
  }
};

/// Blocks run in index order; a block only waits for lower-indexed ones:
///   [kRouterBlocks]  the router logits: a row a wave (GemvDenseKernel's
///                    values)
///   [R]              block t: token t's selection and weights
///                    (RouterSelectKernel's), once the router blocks are done
///   [kLatBlocks]     the latent down: a row a wave (GemvQ8Kernel's values)
/// The GEMV waves issue all their weight loads at once (the separate
/// kernels' loops keep one stripe in flight: latency-bound at these sizes).
/// The last block to finish zeroes the counters.
template<int R>
__global__ __launch_bounds__(kRouteThreads) void MoeRouteKernel(
    MoeRouteArgs A) {
  const int b = static_cast<int>(blockIdx.x);
  // Selection candidates, two levels' sets.
  __shared__ float ckey[2][kCands], cp[2][kCands];
  __shared__ int cidx[2][kCands];
  unsigned* sync = A.sync;
  unsigned* err = sync + kRouteSyncErr;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave, wave = tid / kWave;
  const auto finish = [&]() {
    __syncthreads();
    if (tid == 0) {
      const unsigned old =
          __hip_atomic_fetch_add(sync + kRouteSyncExit, 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT);
      if (old + 1 == gridDim.x)
        for (int i = 0; i < kRouteSyncWords; ++i)
          if (i != kRouteSyncErr)
            sync[i] = 0;
    }
  };
  if (b < kRouterBlocks) {
    DenseRowAhead<R, kRouteK>(b * kRouteWaves + wave, lane,
                              static_cast<const std::uint16_t*>(A.router.data),
                              A.x, A.ldx, A.logits, kRouteExperts);
    __threadfence();
    __syncthreads();
    if (tid == 0)
      __hip_atomic_fetch_add(sync + kRouteSyncRouter, 1u, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_AGENT);
    finish();
    return;
  }
  if (b >= kRouterBlocks + R) {
    const int row = (b - kRouterBlocks - R) * kRouteWaves + wave;
    Q8RowRegs<kRouteK> w;
    w.Load(row, lane, A.lat_w.qs, A.lat_w.d, A.lat_w.ldq);
    w.template Dot<R, false>(row, lane, A.x, A.ldx, A.lat, A.ld_lat);
    finish();
    return;
  }
  // RouterSelectKernel's selection: expert e's sigmoid score p, key
  // p + bias, and rank (the experts ahead: larger key, or the same key and
  // a lower index); the kRouteUsed first ranks in order, found by merging
  // candidate sets. Level 0 keeps the experts of rank below kRouteUsed in
  // their group of 32 (a wave's lanes), each further level those of rank
  // below kRouteUsed in the union of two sets, until one set of 32 groups
  // remains. Everything ahead of an expert of global rank r < kRouteUsed is
  // in every set that holds it (an expert dropped from a set has
  // kRouteUsed ahead of it there, so ahead of e too), so its rank in the
  // last set is r: the ranks taken are RouterSelectKernel's, with the same
  // float compares.
  const int t = b - kRouterBlocks;
  float bias[kSelPer];
#pragma unroll
  for (int i = 0; i < kSelPer; ++i)
    bias[i] = A.bias[i * kRouteThreads + tid];
  if (tid < kWave)
    RouteWait(sync + kRouteSyncRouter, kRouterBlocks, err);
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  const float* lg = A.logits + static_cast<std::size_t>(t) * kRouteExperts;
  // Level 0: groups i * 8 + wave; slot (group, local rank).
#pragma unroll
  for (int i = 0; i < kSelPer; ++i) {
    const int ei = i * kRouteThreads + tid;
    const float p = 1.0f / (1.0f + expf(-lg[ei]));
    const float key = p + bias[i];
    const int kbits = __float_as_int(key);
    int lr = 0;
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float kj = __int_as_float(__builtin_amdgcn_readlane(kbits, j));
      lr += (kj > key || (kj == key && j < lane)) ? 1 : 0;
    }
    if (lr < kRouteUsed) {
      const int c = (ei / kWave) * kRouteUsed + lr;
      ckey[0][c] = key;
      cidx[0][c] = ei;
      cp[0][c] = p;
    }
  }
  // Levels 1..4: set q of the level merges sets 2q, 2q + 1 of the one
  // below (wave q, a candidate per lane < 2 kRouteUsed).
  int src = 0;
#pragma unroll
  for (int sets = kRouteExperts / kWave / 2; sets >= 1; sets /= 2) {
    __syncthreads();
    if (wave < sets) {
      const int c = wave * 2 * kRouteUsed + lane;
      const bool live = lane < 2 * kRouteUsed;
      const float key = live ? ckey[src][c] : 0.0f;
      const int e = live ? cidx[src][c] : 0;
      const float p = live ? cp[src][c] : 0.0f;
      const int kbits = __float_as_int(key);
      int rank = 0;
#pragma unroll
      for (int j = 0; j < 2 * kRouteUsed; ++j) {
        const float kj = __int_as_float(__builtin_amdgcn_readlane(kbits, j));
        const int ej = __builtin_amdgcn_readlane(e, j);
        rank += (kj > key || (kj == key && ej < e)) ? 1 : 0;
      }
      if (live && rank < kRouteUsed) {
        const int d = wave * kRouteUsed + rank;
        ckey[src ^ 1][d] = key;
        cidx[src ^ 1][d] = e;
        cp[src ^ 1][d] = p;
      }
    }
    src ^= 1;
  }
  // The last set: cidx[src][r], cp[src][r] in rank order.
  const int* sel = cidx[src];
  const float* sp = cp[src];
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0f;
    for (int r = 0; r < kRouteUsed; ++r)
      sum += sp[r];
    sum = fmaxf(sum, 6.103515625e-5f);
    for (int r = 0; r < kRouteUsed; ++r) {
      A.ids[t * kRouteUsed + r] = sel[r];
      A.weights[t * kRouteUsed + r] = (sp[r] / sum) * A.scale;
    }
  }
  finish();
}

}  // namespace

bool MoeRouteSupported(int rows, const DenseMatrix& router,
                       const Q8Matrix& lat_w) {
  return rows >= 1 && rows <= kRouteMaxRows && router.data != nullptr &&
         router.bf16 && router.n == kRouteExperts && router.k == kRouteK &&
         lat_w.n == kLatRows && lat_w.k == kRouteK;
}

bool MoeRouteMega(hipStream_t s, const MoeRouteArgs& a) {
  const int rows = a.rows;
  if (a.sync == nullptr || !MoeRouteSupported(rows, a.router, a.lat_w))
    return false;
  const unsigned blocks = static_cast<unsigned>(MoeRouteBlocks(rows));
  const auto run = [&]<int kR>() {
    MoeRouteKernel<kR><<<blocks, kRouteThreads, 0, s>>>(a);
  };
  switch (rows) {
    case 1:
      run.template operator()<1>();
      break;
    case 2:
      run.template operator()<2>();
      break;
    case 3:
      run.template operator()<3>();
      break;
    case 4:
      run.template operator()<4>();
      break;
    case 5:
      run.template operator()<5>();
      break;
    case 6:
      run.template operator()<6>();
      break;
    case 7:
      run.template operator()<7>();
      break;
    default:
      run.template operator()<8>();
      break;
  }
  return true;
}

std::size_t MoeRouteSyncBytes() {
  return kRouteSyncWords * sizeof(unsigned);
}

}  // namespace gufo::models::nemochonk::hipk
