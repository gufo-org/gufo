// WIP copy of hip/nemochonk_prefill.hip (namespace hipkw), compiled only
// into nemochonk_nano_prefill_bench while a kernel is being developed.
// NemoChonk prefill GEMMs (see nemochonk_prefill.hpp). Compiled without
// -ffast-math and with contraction off: the only fused operations are the
// explicit fmaf calls, so every tile variant issues the same arithmetic per
// output element.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "src/models/nemochonk_nano/tests/bench/nemochonk_moe_wip.hpp"

#pragma clang fp contract(off)

namespace gufo::models::nemochonk::hipkw {

namespace {

constexpr int kWave = 32;
constexpr int kExperts = 512, kUsed = 10, kLatent = 768;
constexpr float kFoldUnscale = 1.0f / 512.0f;  // 2^(128 - kFoldBias)
static_assert(kFoldBias == 119, "kFoldUnscale");
constexpr bool kPowTest = false;  // POWER TEST (bench only)
constexpr int kGroupTokens = kMoePassTokens;

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v16h_a16 = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using v4h = _Float16 __attribute__((ext_vector_type(4)));
using v8f = float __attribute__((ext_vector_type(8)));
using v8u = unsigned __attribute__((ext_vector_type(8)));

// clang promotes small plain arrays of fragments to one wide vector and
// extracts through integers; a struct per fragment keeps them in registers.
struct Frag {
  v16h v;
};

/// Workgroup barrier for LDS hand-offs only: __syncthreads() also fences
/// global memory, which waits for every load in flight (vmcnt(0)) and drains
/// the prefetch pipelines; the staged data here is LDS only.
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

/// As nemochonk_kernels.hip's (the same expression, the same flags).
__device__ inline float Silu(float x) {
  return x / (1.0f + expf(-x));
}

/// GdpConvKernel's taps as its build contracts them, spelled out: the
/// first add has two products and the compiler fuses the first (measured:
/// the other way is 1 ulp off).
__device__ inline float ConvTaps(float h0, float h1, float h2, float x,
                                 float4 w) {
  float a = __builtin_fmaf(h0, w.x, h1 * w.y);
  a = __builtin_fmaf(h2, w.z, a);
  return __builtin_fmaf(x, w.w, a);
}

__device__ inline float Relu2(float v) {
  v = 16.0f * tanhf(v * (1.0f / 16.0f));
  v = fmaxf(v, 0.0f);
  return v * v;
}

/// 2^(e - 128) as ggml's GGML_E8M0_TO_FP32_HALF.
__device__ inline float E8m0Half(std::uint32_t e) {
  const std::uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1u) << 23);
  return __uint_as_float(bits);
}

/// 16 int8 weights -> their exact F16 values: 0x6400 | (q + 128) is
/// 1024 + q + 128, minus 1152 (all integers below 2048, exact).
__device__ __forceinline__ v16h Q8ToHalf(uint4 q) {
  const unsigned w[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u,
                         q.z ^ 0x80808080u, q.w ^ 0x80808080u};
  v8u r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r[2 * i] = __builtin_amdgcn_perm(0x64646464u, w[i], 0x04010400u);
    r[2 * i + 1] = __builtin_amdgcn_perm(0x64646464u, w[i], 0x04030402u);
  }
  return __builtin_bit_cast(v16h, r) - static_cast<_Float16>(1152.0f);
}

/// 16 MXFP4 nibbles (the low or high nibbles of a block's 16 bytes) -> the
/// exact F16 kvalues {0, 1, 2, 3, 4, 6, 8, 12} with sign; every value's low
/// byte is zero, so a byte table gives the high byte. Zero stays +0.
__device__ __forceinline__ v16h Fp4ToHalf(uint4 q, int shift) {
  const unsigned w[4] = {q.x, q.y, q.z, q.w};
  v8u r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned n = (w[i] >> shift) & 0x0F0F0F0Fu;
    const unsigned mag =
        __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, n & 0x07070707u);
    const unsigned sgn = (n << 4) & (mag + 0x7F7F7F7Fu) & 0x80808080u;
    const unsigned m = mag | sgn;
    r[2 * i] = __builtin_amdgcn_perm(0u, m, 0x010C000Cu);
    r[2 * i + 1] = __builtin_amdgcn_perm(0u, m, 0x030C020Cu);
  }
  return __builtin_bit_cast(v16h, r);
}

/// The fold mode's weight for E8M0 exponent e: its F16 kvalue times
/// 2^(e - kFoldBias), by adding e - kFoldBias to the exponents of the byte
/// table (zero stays zero). Exact while every nonzero kvalue stays a normal
/// F16 (1 * 2^(e-119) >= 2^-14, 12 * 2^(e-119) <= 65504: e in
/// [kFoldMinE, kFoldMaxE]); outside, the shift is clamped there (inexact,
/// never a wrapped sign or an Inf).
__device__ __forceinline__ uint2 FoldTables(unsigned e) {
  const int d = min(max(static_cast<int>(e) - kFoldBias, kFoldMinE - kFoldBias),
                    kFoldMaxE - kFoldBias);
  // Exponent field = bits 2..6 of the high byte; no byte under- or
  // overflows for d in [-14, 12], so the per-byte adds never carry.
  const unsigned d4 = static_cast<unsigned>(d * 4);
  return make_uint2(0x42403C00u + d4 * 0x01010100u,
                    0x4A484644u + d4 * 0x01010101u);
}

/// FoldTables for a row bias b: kvalue * 2^(e - b), clamped as there.
__device__ __forceinline__ uint2 FoldTablesBias(unsigned e, int b) {
  const int d = min(max(static_cast<int>(e) - b, kFoldMinE - kFoldBias),
                    kFoldMaxE - kFoldBias);
  const unsigned d4 = static_cast<unsigned>(d * 4);
  return make_uint2(0x42403C00u + d4 * 0x01010100u,
                    0x4A484644u + d4 * 0x01010101u);
}

/// The fold bias of a row, centred on its first chunk's exponents e0 / e1:
/// a block of the row is exact while its exponent is in [fb + kFoldMinE -
/// kFoldBias, fb + kFoldMaxE - kFoldBias] = [mean - 13, mean + 13]
/// (Mxfp4ScaleRange checks every nonzero block). Any exact bias gives the
/// same outputs (a power of two scales every F32 rounding alike), so rows
/// whose bias is kFoldBias match the plain fold bit for bit.
__device__ __forceinline__ int FoldRowBias(unsigned e0, unsigned e1) {
  return static_cast<int>((e0 + e1) >> 1) + 1;
}

/// 2^(fb - 128): undoes the weights' 2^(e - fb) scaling (exact).
__device__ __forceinline__ float FoldUnscale(int fb) {
  return __uint_as_float(static_cast<unsigned>(fb - 1) << 23);
}

/// Fp4ToHalf with the tables of FoldTables.
__device__ __forceinline__ v16h Fp4ToHalfFold(uint4 q, int shift, uint2 t) {
  const unsigned w[4] = {q.x, q.y, q.z, q.w};
  v8u r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned n = (w[i] >> shift) & 0x0F0F0F0Fu;
    const unsigned mag = __builtin_amdgcn_perm(t.y, t.x, n & 0x07070707u);
    const unsigned sgn = (n << 4) & (mag + 0x7F7F7F7Fu) & 0x80808080u;
    const unsigned m = mag | sgn;
    r[2 * i] = __builtin_amdgcn_perm(0u, m, 0x010C000Cu);
    r[2 * i + 1] = __builtin_amdgcn_perm(0u, m, 0x030C020Cu);
  }
  return __builtin_bit_cast(v16h, r);
}

struct GemmArgs {
  const std::uint8_t* wq;  // Q8 int8 rows, or MXFP4 nibbles [e][n][k/32][16]
  const std::uint8_t* ws;  // Q8 F16 scales [n][k/32], or E8M0 [e][n][k/32]
  int n, k, ldq;           // ldq: Q8 bytes between rows
  const float* x;
  int ldx;
  float* y;
  int ldy;
  int rows;
  int ep;
  // MoE: bucket of pair indices per expert, tiles {expert, start, count};
  // an input row is bucket[i] / in_div, an output row bucket[i].
  const std::int32_t* bucket;
  const int4* tiles;
  const int* ntiles;
  int in_div;
  // Dense: token tiles per panel (see GemmQ8Kernel).
  int panel;
  int xh;  // dense Reg-W: x holds F16 values (the F32 ones rounded once)
  // GemmQ8GdpConv: conv weights [cch][4], conv_out [rows][cch], columns
  // below cnorm L2-normalized per 128.
  const float* cw;
  float* cout;
  int cch, cnorm;
  // Its row captures: raw rows R - 2..R (pass rows; row0 is this launch's
  // first) also stored to proj.
  int row0, ncap;
  int cap_rows[RowCaptures::kMax];
  // GemmQ8Pair: the second segment (same n, x in F32), y = acc1 + acc2.
  const std::uint8_t *wq2, *ws2;
  int k2, ldq2;
  const float* x2;
  int ldx2;
  int interleave;  // WIP: Mixed MoE tile interleave
};

/// 256 threads as WM (tokens) x WN (weight rows) waves; a wave owns TM x TN
/// 16 x 16 fragments. Per K stage the block stages, in LDS: activations as
/// F16 (hi, and lo when Split), the weights' exact integer values as F16 and
/// the F32 block scales.
template<bool Split, int WM, int TM, int TN, int KC, int NW>
struct Cfg {
  // K per pipeline stage (one or two quantization blocks) and the LDS row
  // stride in halves (+8: consecutive rows start 4 banks apart).
  static constexpr int kKc = KC, kStride = KC + 8, kBlocks = KC / 32;
  static constexpr int kThreads = NW * kWave, kWm = WM, kWn = NW / WM;
  static constexpr int kDepth = 2;           // weight stages in flight
  static constexpr int kBm = kWm * 16 * TM;  // tokens per tile
  static constexpr int kBn = kWn * 16 * TN;  // weight rows per tile
  static constexpr int kWRow = kKc;          // weight bytes per row and stage
  static constexpr int kAPlane = kBm * kStride * 2;  // bytes
  static constexpr int kAOff = 0;
  static constexpr int kWOff = (Split ? 2 : 1) * kAPlane;
  static constexpr int kSOff = kWOff + kBn * kStride * 2;
  static constexpr int kStage = kSOff + kBn * 4 * kBlocks;
  static constexpr int kLds = 2 * kStage;
  static constexpr int kPf = kBm * kKc / 4 / kThreads;     // float4 / thread
  static constexpr int kPw = kBn * kWRow / 16 / kThreads;  // uint4 / thread
  static_assert(kBm * kKc / 4 % kThreads == 0, "activation stage split");
  static_assert(kBn * kWRow / 16 % kThreads == 0 && kBn * kWRow >= 4096,
                "weight stage split");
  static_assert(kBn <= kThreads, "one scale pair per thread");
  static_assert(kLds <= 65536, "LDS");
};

/// One (token tile, row tile) of `count` tokens from `start`, weight rows
/// from row0. NA of the
/// wave's TM token fragments hold tokens (0: the wave only stages data).
template<bool Split, int WM, int TM, int TN, int KC, int NW, int NA>
__device__ __forceinline__ void Tile(const GemmArgs& g,
                                     const std::uint8_t* __restrict__ wq,
                                     const std::uint8_t* __restrict__ ws,
                                     int row0, int start, int count,
                                     std::uint8_t* lds) {
  using C = Cfg<Split, WM, TM, TN, KC, NW>;
  constexpr int kKc = C::kKc, kLdsStride = C::kStride;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int wm = wave / C::kWn, wn = wave % C::kWn;
  const int kb = g.k / 32;
  const int nc = g.k / kKc;

  // Staging sources; rows past the tile are clamped to valid ones.
  const float* xs[C::kPf];
  int aofs[C::kPf];
#pragma unroll
  for (int p = 0; p < C::kPf; ++p) {
    const int f = tid + p * C::kThreads;
    const int lr = f / (kKc / 4), c4 = f % (kKc / 4);
    const int r = min(lr, count - 1);
    xs[p] = g.x + static_cast<std::size_t>(start + r) * g.ldx + c4 * 4;
    aofs[p] = C::kAOff + (lr * kLdsStride + c4 * 4) * 2;
  }
  const std::uint8_t* wsrc[C::kPw];
  int wofs[C::kPw];
#pragma unroll
  for (int p = 0; p < C::kPw; ++p) {
    const int u = tid + p * C::kThreads;
    const int lr = u / (C::kWRow / 16), part = u % (C::kWRow / 16);
    const std::size_t row = min(row0 + lr, g.n - 1);
    wsrc[p] = wq + row * g.ldq + part * 16;
    wofs[p] = C::kWOff + (lr * kLdsStride + part * 16) * 2;
  }
  const bool has_scale = tid < C::kBn;
  const std::uint8_t* ssrc;
  {
    const std::size_t row = min(row0 + tid, g.n - 1);
    ssrc = ws + row * kb * 2;
  }

  // Weights are loaded kDepth stages ahead (a register ring), activations
  // one stage ahead and issued first, so the wait before staging stage c + 1
  // leaves the younger weight loads in flight.
  struct StagedW {
    uint4 w[C::kPw];
    unsigned s;
  };
  struct StagedA {
    float4 a[C::kPf];
  };
  const auto load_w = [&](int c, StagedW& st) {
#pragma unroll
    for (int p = 0; p < C::kPw; ++p)
      st.w[p] = *reinterpret_cast<const uint4*>(wsrc[p] + c * C::kWRow);
    if (has_scale) {
      if constexpr (C::kBlocks == 2)
        st.s = *reinterpret_cast<const unsigned*>(ssrc + c * 4);
      else
        st.s = *reinterpret_cast<const unsigned short*>(ssrc + c * 2);
    }
  };
  const auto load_a = [&](int c, StagedA& st) {
#pragma unroll
    for (int p = 0; p < C::kPf; ++p)
      st.a[p] = *reinterpret_cast<const float4*>(xs[p] + c * kKc);
  };
  const auto store = [&](int buf, const StagedW& st, const StagedA& sa) {
    std::uint8_t* base = lds + buf * C::kStage;
#pragma unroll
    for (int p = 0; p < C::kPw; ++p)
      *reinterpret_cast<v16h_a16*>(base + wofs[p]) = Q8ToHalf(st.w[p]);
    if (has_scale) {
      float* sp = reinterpret_cast<float*>(base + C::kSOff) + tid * C::kBlocks;
#pragma unroll
      for (int b = 0; b < C::kBlocks; ++b)
        sp[b] = __half2float(
            __ushort_as_half(static_cast<unsigned short>(st.s >> (16 * b))));
    }
#pragma unroll
    for (int p = 0; p < C::kPf; ++p) {
      const float f[4] = {sa.a[p].x, sa.a[p].y, sa.a[p].z, sa.a[p].w};
      v4h h, l;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i] = static_cast<_Float16>(f[i]);
        if constexpr (Split)
          l[i] = static_cast<_Float16>(f[i] - static_cast<float>(h[i]));
      }
      *reinterpret_cast<v4h*>(base + aofs[p]) = h;
      if constexpr (Split)
        *reinterpret_cast<v4h*>(base + C::kAPlane + aofs[p]) = l;
    }
  };

  v8f acc[NA > 0 ? NA : 1][TN];
#pragma unroll
  for (int i = 0; i < (NA > 0 ? NA : 1); ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  const v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};

  const auto epilogue = [&](int r0) {
#pragma unroll
    for (int i = 0; i < NA; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = r0 + (wn * TN + j) * 16 + ln;
        if (col >= g.n)
          continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int tl = (wm * TM + i) * 16 + 2 * e + hi;
          if (tl >= count)
            continue;
          float* out = g.y + static_cast<std::size_t>(start + tl) * g.ldy + col;
          const float v = acc[i][j][e];
          if (g.ep == static_cast<int>(Epilogue::kAdd))
            *out = *out + v;
          else if (g.ep == static_cast<int>(Epilogue::kRelu2))
            *out = Relu2(v);
          else
            *out = v;
        }
      }
    }
  };
  const auto compute = [&](int buf) {
    const std::uint8_t* base = lds + buf * C::kStage;
#pragma unroll
    for (int b = 0; b < kKc / 32; ++b) {
      Frag bw[TN][2];
      float sc[TN];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int r = (wn * TN + j) * 16 + ln;
        const _Float16* wp =
            reinterpret_cast<const _Float16*>(base + C::kWOff) +
            r * kLdsStride + b * 32;
        bw[j][0].v = *reinterpret_cast<const v16h_a16*>(wp);
        bw[j][1].v = *reinterpret_cast<const v16h_a16*>(wp + 16);
        sc[j] =
            reinterpret_cast<const float*>(base + C::kSOff)[C::kBlocks * r + b];
      }
#pragma unroll
      for (int i = 0; i < NA; ++i) {
        const _Float16* ap = reinterpret_cast<const _Float16*>(base) +
                             ((wm * TM + i) * 16 + ln) * kLdsStride + b * 32;
        const v16h a0 = *reinterpret_cast<const v16h_a16*>(ap);
        const v16h a1 = *reinterpret_cast<const v16h_a16*>(ap + 16);
        v16h l0, l1;
        if constexpr (Split) {
          const _Float16* lp = ap + C::kAPlane / 2;
          l0 = *reinterpret_cast<const v16h_a16*>(lp);
          l1 = *reinterpret_cast<const v16h_a16*>(lp + 16);
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          v8f t = Wmma(a0, bw[j][0].v, zero);
          if constexpr (Split)
            t = Wmma(l0, bw[j][0].v, t);
          t = Wmma(a1, bw[j][1].v, t);
          if constexpr (Split)
            t = Wmma(l1, bw[j][1].v, t);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            acc[i][j][e] = __builtin_fmaf(sc[j], t[e], acc[i][j][e]);
        }
      }
    }
  };

  // Prefetches are unconditional (chunk indices clamped; the extra stage
  // after the last is never read): conditional loads make the compiler wait
  // for all of them at the loop latch.
  constexpr int kD = C::kDepth;
  StagedW ring[kD];
  StagedA sa;
#pragma unroll
  for (int d = 0; d < kD; ++d)
    load_w(min(d, nc - 1), ring[d]);
  load_a(0, sa);
  store(0, ring[0], sa);
#pragma unroll
  for (int d = 0; d + 1 < kD; ++d)
    ring[d] = ring[d + 1];
  LdsBarrier();
  for (int c = 0; c < nc; ++c) {
    load_a(min(c + 1, nc - 1), sa);
    load_w(min(c + kD, nc - 1), ring[kD - 1]);
    if constexpr (NA > 0)
      compute(c & 1);
    store((c + 1) & 1, ring[0], sa);
    LdsBarrier();
#pragma unroll
    for (int d = 0; d + 1 < kD; ++d)
      ring[d] = ring[d + 1];
  }

  epilogue(row0);
}

/// Picks the wave's body by how many of its token fragments hold tokens
/// (wave-uniform; every body stages the same data and meets the same
/// barriers).
template<bool Split, int WM, int TM, int TN, int KC, int NW>
__device__ __forceinline__ void Dispatch(const GemmArgs& g, int row0, int start,
                                         int count, std::uint8_t* lds) {
  const int wm = (threadIdx.x / kWave) / Cfg<Split, WM, TM, TN, KC, NW>::kWn;
  const int na = min(TM, max(0, (count - wm * 16 * TM + 15) / 16));
  if (na <= 0)
    Tile<Split, WM, TM, TN, KC, NW, 0>(g, g.wq, g.ws, row0, start, count, lds);
  else if (na == 1)
    Tile<Split, WM, TM, TN, KC, NW, 1>(g, g.wq, g.ws, row0, start, count, lds);
  else if constexpr (TM >= 2) {
    if (na == 2)
      Tile<Split, WM, TM, TN, KC, NW, 2>(g, g.wq, g.ws, row0, start, count,
                                         lds);
  }
  static_assert(TM <= 2, "fragment-count dispatch");
}

/// Panel swizzle of a 1-D grid (see below): block id -> (first token,
/// first row).
__device__ __forceinline__ int2 PanelTile(const GemmArgs& g, int bm, int bn) {
  const int tt = (g.rows + bm - 1) / bm;
  const int rt = (g.n + bn - 1) / bn;
  const int id = blockIdx.x;
  const int p0 = id / (g.panel * rt) * g.panel;
  const int pw = min(g.panel, tt - p0);  // tiles in this panel
  const int in = id - p0 * rt;
  return make_int2((p0 + in % pw) * bm, in / pw * bn);
}

/// 1-D grid over (token tile, row tile), swizzled in panels of g.panel token
/// tiles: a panel's tiles of one row tile run together (sharing the weight
/// rows in L2) and the panel sweeps all row tiles before the next, so the
/// panel's activations stay MALL resident instead of being re-streamed per
/// row tile. The order changes no value.
template<bool Split, int WM, int TM, int TN, int KC, int NW>
__global__ __launch_bounds__(NW* kWave) void GemmQ8Kernel(GemmArgs g) {
  using C = Cfg<Split, WM, TM, TN, KC, NW>;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[C::kLds];
  const int2 tile = PanelTile(g, C::kBm, C::kBn);
  const int t0 = tile.x, r0 = tile.y;
  const int count = min(C::kBm, g.rows - t0);
  Dispatch<Split, WM, TM, TN, KC, NW>(g, r0, t0, count, lds);
}

/// GemmQ8GdpConv's epilogue for a tile of conv channels (whole 256-channel
/// tiles: wave w holds channels r0 + 16 w + ln, rows 16 m + 2 e + hi). The
/// GDP causal conv of rows 3.. of the tile from the tile's own raw rows
/// (row t - 1 is the partner half-wave's, so permlanex16), as GdpConvKernel
/// computes it: a = h0 w.x + h1 w.y + h2 w.z + x w.w, SiLU, then for q / k
/// channels the L2 norm over each 128-channel head row, its sum of squares
/// in a fixed order: a 16-lane butterfly per wave (xor 1, 2, 4, 8), then the
/// 8 waves' sums in ascending order (GdpConvFixKernel spells out the same
/// order). Rows 0..2 need the previous tile's rows: their raw values and the
/// tile's last 3 are stored to proj for GdpConvFixKernel and the history.
template<int NA, int NW, int kBm>
__device__ __forceinline__ void ConvEpilogue(const GemmArgs& g,
                                             v8f (&acc)[NA][1], int t0, int r0,
                                             int count, float* red) {
  static_assert(NW == 16 && kBm == 16 * 8, "conv: 256-channel tiles");
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int col = r0 + wave * 16 + ln;
  const float4 cw = *reinterpret_cast<const float4*>(g.cw + 4 * col);
  const bool norm = r0 < g.cnorm;
  const auto swap = [](float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
                                         0, __builtin_bit_cast(int, v),
                                         0x76543210, 0xfedcba98, false, false));
  };
  constexpr int kQ = 8 * NA;  // rows 2 q + hi
  const auto each = [&](auto f) {
    [&]<int... Q>(std::integer_sequence<int, Q...>) {
      (f(std::integral_constant<int, Q>{}), ...);
    }(std::make_integer_sequence<int, kQ>{});
  };
  // A tile holding a captured row (rare) stores all its raw rows; the
  // test is per tile, uniform.
  bool all = false;
  for (int i = 0; i < g.ncap; ++i) {
    const int r = g.cap_rows[i] - g.row0 - t0;  // rows r - 2..r
    all = all || (r >= 0 && r - 2 < count);
  }
  each([&](auto qc) {
    constexpr int q = decltype(qc)::value;
    const int tl = 2 * q + hi;
    if (tl < count && (all || tl < 3 || tl >= count - 3))
      g.y[static_cast<std::size_t>(t0 + tl) * g.ldy + col] =
          acc[q / 8][0][q % 8];
  });
  // Row 2 q + hi from rows 2 q + hi - 1..3 (all lanes run every swap; rows
  // 0..2 come out unused).
  // Rows one after another: each row's inputs pass an opaque step that
  // depends on the previous row's result, so the swaps of all rows are not
  // hoisted together (registers).
  float chain = 0.0f;
  const auto conv = [&](auto qc) -> float {
    constexpr int q = decltype(qc)::value;
    constexpr int q1 = q > 0 ? q - 1 : 0, q2 = q > 1 ? q - 2 : 0;
    float x0 = acc[q / 8][0][q % 8];
    float own1 = acc[q1 / 8][0][q1 % 8];
    float own2 = acc[q2 / 8][0][q2 % 8];
    asm volatile("" : "+v"(x0), "+v"(own1), "+v"(own2) : "v"(chain));
    const float p0 = swap(x0), p1 = swap(own1), p2 = swap(own2);
    const float x1 = hi ? p0 : p1;  // row t - 1
    const float x2 = own1;          // row t - 2
    const float x3 = hi ? p1 : p2;  // row t - 3
    const float v = Silu(ConvTaps(x3, x2, x1, x0, cw));
    chain = v;
    return v;
  };
  float* out = g.cout;
  if (norm) {
    // Each row's v replaces its raw value once no later row needs that
    // (two rows on), so pass 2 rescales without recomputing.
    float pend0 = 0.0f, pend1 = 0.0f;
    each([&](auto qc) {
      constexpr int q = decltype(qc)::value;
      const float v = conv(qc);
      float sq = v * v;
      // xor 1, 2, 4, 8 within each 16-lane row (DPP row_xmask).
      const auto xm = [](float v, auto oc) {
        return __builtin_bit_cast(
            float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                               0x160 | decltype(oc)::value, 0xf,
                                               0xf, false));
      };
      sq = sq + xm(sq, std::integral_constant<int, 1>{});
      sq = sq + xm(sq, std::integral_constant<int, 2>{});
      sq = sq + xm(sq, std::integral_constant<int, 4>{});
      sq = sq + xm(sq, std::integral_constant<int, 8>{});
      if (ln == 0)
        red[(2 * q + hi) * NW + wave] = sq;
      if constexpr (q >= 2)
        acc[(q - 2) / 8][0][(q - 2) % 8] = pend0;
      pend0 = pend1;
      pend1 = v;
    });
    acc[(kQ - 2) / 8][0][(kQ - 2) % 8] = pend0;
    acc[(kQ - 1) / 8][0][(kQ - 1) % 8] = pend1;
    LdsBarrier();
    const float inv = 1.0f / sqrtf(static_cast<float>(128));
    const int g0 = wave / 8 * 8;
    each([&](auto qc) {
      constexpr int q = decltype(qc)::value;
      const int tl = 2 * q + hi;
      const float v = acc[q / 8][0][q % 8];
      if (tl >= 3 && tl < count) {
        const float4* rp = reinterpret_cast<const float4*>(red + tl * NW + g0);
        const float4 r0v = rp[0], r1v = rp[1];
        const float r[8] = {r0v.x, r0v.y, r0v.z, r0v.w,
                            r1v.x, r1v.y, r1v.z, r1v.w};
        float ss = r[0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
          ss = ss + r[w];
        const float scale = 1.0f / sqrtf(ss / 128 + 1e-6f / 128);
        out[static_cast<std::size_t>(t0 + tl) * g.cch + col] =
            (v * scale) * inv;
      }
    });
  } else {
    each([&](auto qc) {
      constexpr int q = decltype(qc)::value;
      const int tl = 2 * q + hi;
      const float v = conv(qc);
      if (tl >= 3 && tl < count)
        out[static_cast<std::size_t>(t0 + tl) * g.cch + col] = v;
    });
  }
}

/// Rows t0..t0 + 2 of every 128-row tile (t0 = 128 blockIdx.y), one
/// 128-channel group per block: ConvEpilogue's arithmetic from the raw rows
/// in proj (the history before row 0).
__global__ __launch_bounds__(128) void GdpConvFixKernel(
    const float* __restrict__ proj, int ldp, const float* __restrict__ hist,
    const float* __restrict__ w, float* __restrict__ out, int channels,
    int norm_channels, int rows) {
  __shared__ float sq[128];
  const int c = blockIdx.x * 128 + threadIdx.x;
  const int t0 = blockIdx.y * 128;
  const float4 cw = *reinterpret_cast<const float4*>(w + 4 * c);
  const bool norm = static_cast<int>(blockIdx.x) * 128 < norm_channels;
  const auto in = [&](int t) {
    return t >= 0 ? proj[static_cast<std::size_t>(t) * ldp + c]
                  : hist[(3 + t) * channels + c];
  };
  const float inv = 1.0f / sqrtf(static_cast<float>(128));
  for (int t = t0; t < min(t0 + 3, rows); ++t) {
    const float v = Silu(ConvTaps(in(t - 3), in(t - 2), in(t - 1), in(t), cw));
    float o = v;
    if (norm) {
      sq[threadIdx.x] = v * v;
      __syncthreads();
      float ss = 0.0f;
      for (int k = 0; k < 8; ++k) {
        const float* s = sq + 16 * k;
        const float c4[4] = {
            (s[0] + s[1]) + (s[2] + s[3]), (s[4] + s[5]) + (s[6] + s[7]),
            (s[8] + s[9]) + (s[10] + s[11]), (s[12] + s[13]) + (s[14] + s[15])};
        const float ck = (c4[0] + c4[1]) + (c4[2] + c4[3]);
        ss = k == 0 ? ck : ss + ck;
      }
      __syncthreads();
      const float scale = 1.0f / sqrtf(ss / 128 + 1e-6f / 128);
      o = (v * scale) * inv;
    }
    out[static_cast<std::size_t>(t) * channels + c] = o;
  }
}

/// GdpConvCaptureKernel's (nemochonk_kernels.hip) from the fused path's
/// proj, which holds the captured rows' raw values.
__global__ __launch_bounds__(256) void GdpConvCaptureFromKernel(
    const float* __restrict__ proj, int ldp, const float* __restrict__ hist,
    int channels, RowCaptures cap) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= channels)
    return;
  const int i = blockIdx.y;
  int r = 0;
  float* dst = nullptr;
#pragma unroll
  for (int c = 0; c < RowCaptures::kMax; ++c)
    if (c == static_cast<int>(blockIdx.z)) {
      r = cap.rows[c] - 2 + i;
      dst = cap.dst[c];
    }
  dst[i * channels + ch] = r >= 0 ? proj[static_cast<std::size_t>(r) * ldp + ch]
                                  : hist[(3 + r) * channels + ch];
}

/// The history after `rows` inputs (any rows >= 1): the last three, from
/// proj and, for rows < 3, the old history (read before it is overwritten).
__global__ __launch_bounds__(256) void GdpConvHistFromKernel(
    const float* __restrict__ proj, int ldp, float* __restrict__ hist,
    int channels, int rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int t = rows - 3 + i;
    hist[i * channels + c] = t >= 0
                                 ? proj[static_cast<std::size_t>(t) * ldp + c]
                                 : hist[(3 + t) * channels + c];
  }
}

/// kF16 Q8 GEMM with the weights in registers ("Reg-W"): a block of NW waves
/// covers 16 TMW tokens x 16 NW TN rows; each wave loads its 16 TN weight
/// rows straight from memory one 32-value block ahead (a register ring),
/// decodes them to F16 B fragments once and multiplies NA token fragments
/// from LDS with them (activations staged per K64, double buffered). NA is
/// a template parameter (whole tiles TMW, the tail tile fewer) so every loop
/// is unrolled without per-fragment branches. The per-output arithmetic is
/// GemmQ8Kernel's (verified byte-identical), so values do not change.
template<int TMW, int TN, int NW, int NA, bool Occ1 = false, bool XH = false,
         bool Conv = false, bool W16 = false, bool Two = false>
__global__ __launch_bounds__(NW* kWave) void GemmQ8RegWKernel(GemmArgs g) {
  // Occ1: claim all 256 VGPRs, so one block per WGP (the code is the same).
  if constexpr (Occ1)
    asm volatile("" ::: "v255");
  constexpr int kKc = 64, kStride = kKc + 8;  // halves
  constexpr int kThreads = NW * kWave;
  constexpr int kBm = 16 * TMW, kBn = NW * 16 * TN;
  constexpr int kPf = kBm * kKc / 4 / kThreads;  // float4 per thread / stage
  static_assert(kBm * kKc / 4 % kThreads == 0, "activation stage split");
  __shared__ __attribute__((aligned(16))) _Float16 lds[2][kBm * kStride];
  const int2 tile = PanelTile(g, kBm, kBn);
  const int t0 = tile.x, r0 = tile.y;
  const int count = min(kBm, g.rows - t0);
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  v8f acc[NA][TN];
  v8f acc1[Two ? NA : 1][TN];  // Two: segment 1's sums
  for (int seg = 0; seg < (Two ? 2 : 1); ++seg) {
    // Segment seg's weights and activations (Two: the second GEMM's).
    const std::uint8_t* const swq = seg == 0 ? g.wq : g.wq2;
    const std::uint8_t* const sws = seg == 0 ? g.ws : g.ws2;
    const int sk = seg == 0 ? g.k : g.k2, sldq = seg == 0 ? g.ldq : g.ldq2;
    const float* const sx = seg == 0 ? g.x : g.x2;
    const int sldx = seg == 0 ? g.ldx : g.ldx2;
    const int kb = sk / 32, nc = sk / kKc;

    // 32-bit offsets from the uniform bases (fewer address registers).
    unsigned xs[kPf];
    int aofs[kPf];
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      const int f = tid + p * kThreads;
      const int lr = f / (kKc / 4), c4 = f % (kKc / 4);
      xs[p] = static_cast<unsigned>(t0 + min(lr, count - 1)) * sldx + c4 * 4;
      aofs[p] = lr * kStride + c4 * 4;
    }
    unsigned wr[TN], sr[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const unsigned row = min(r0 + (wave * TN + j) * 16 + ln, g.n - 1);
      wr[j] = row * sldq;
      sr[j] = row * kb;
    }
    struct WB {
      uint4 q[TN][2];
      unsigned short s[TN];
    };
    const auto load_w = [&](int b, WB& w) {
      b = min(b, kb - 1);  // unconditional loads (see Tile)
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const uint4* q = reinterpret_cast<const uint4*>(swq + wr[j] + b * 32);
        w.q[j][0] = q[0];
        w.q[j][1] = q[1];
        w.s[j] = reinterpret_cast<const unsigned short*>(sws)[sr[j] + b];
      }
    };
    std::conditional_t<XH, v4h, float4> av[kPf];
    const auto load_a = [&](int c) {
      c = min(c, nc - 1);
#pragma unroll
      for (int p = 0; p < kPf; ++p) {
        if constexpr (XH)
          av[p] = *reinterpret_cast<const v4h*>(
              reinterpret_cast<const _Float16*>(sx) + xs[p] + c * kKc);
        else
          av[p] = *reinterpret_cast<const float4*>(sx + xs[p] + c * kKc);
      }
    };
    const auto store_a = [&](int buf) {
#pragma unroll
      for (int p = 0; p < kPf; ++p) {
        v4h h;
        if constexpr (XH)
          h = av[p];
        else
          h = v4h{
              static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
              static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
        *reinterpret_cast<v4h*>(&lds[buf][aofs[p]]) = h;
      }
    };

#pragma unroll
    for (int m = 0; m < NA; ++m)
#pragma unroll
      for (int j = 0; j < TN; ++j)
        acc[m][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    // Opaque, so the zero C operand stays in registers instead of being
    // rematerialized before every chain.
    v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    asm volatile("" : "+v"(zero));

    // One 32-value block: t = WMMA(a0, b0); t = WMMA(a1, b1, t);
    // acc = fma(scale, t, acc), for every token fragment.
    const auto block = [&](int buf, int kk, const WB& w) {
      Frag b0[TN], b1[TN];
      float sc[TN];
      if constexpr (W16) {
        // kF16W: w = f16(q * d), one WMMA chain through K into acc.
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          const _Float16 d = kPowTest ? static_cast<_Float16>(1.0f)
                                      : __builtin_bit_cast(_Float16, w.s[j]);
          b0[j].v = Q8ToHalf(w.q[j][0]) * d;
          b1[j].v = Q8ToHalf(w.q[j][1]) * d;
        }
        constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
        for (int m0 = 0; m0 < NA; m0 += kG) {
          Frag a0[kG], a1[kG];
#pragma unroll
          for (int u = 0; u < kG; ++u) {
            const _Float16* ap = &lds[buf][((m0 + u) * 16 + ln) * kStride + kk];
            a0[u].v = *reinterpret_cast<const v16h_a16*>(ap);
            a1[u].v = *reinterpret_cast<const v16h_a16*>(ap + 16);
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
#pragma unroll
            for (int u = 0; u < kG; ++u)
              acc[m0 + u][j] = Wmma(a0[u].v, b0[j].v, acc[m0 + u][j]);
#pragma unroll
            for (int u = 0; u < kG; ++u)
              acc[m0 + u][j] = Wmma(a1[u].v, b1[j].v, acc[m0 + u][j]);
          }
        }
        return;
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        b0[j].v = Q8ToHalf(w.q[j][0]);
        b1[j].v = Q8ToHalf(w.q[j][1]);
        sc[j] = __half2float(__ushort_as_half(w.s[j]));
        asm volatile("" : "+v"(sc[j]));  // F32 operand: dual-issue FMACs
      }
      // Fragments in pairs: their A loads issue together and their WMMA
      // chains interleave (the latency of one hides behind the other).
      constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
      for (int m0 = 0; m0 < NA; m0 += kG) {
        Frag a0[kG], a1[kG];
#pragma unroll
        for (int u = 0; u < kG; ++u) {
          const _Float16* ap = &lds[buf][((m0 + u) * 16 + ln) * kStride + kk];
          a0[u].v = *reinterpret_cast<const v16h_a16*>(ap);
          a1[u].v = *reinterpret_cast<const v16h_a16*>(ap + 16);
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          v8f t[kG];
#pragma unroll
          for (int u = 0; u < kG; ++u)
            t[u] = Wmma(a0[u].v, b0[j].v, zero);
#pragma unroll
          for (int u = 0; u < kG; ++u)
            t[u] = Wmma(a1[u].v, b1[j].v, t[u]);
#pragma unroll
          for (int u = 0; u < kG; ++u)
#pragma unroll
            for (int e = 0; e < 8; ++e)
              acc[m0 + u][j][e] =
                  __builtin_fmaf(sc[j], t[u][e], acc[m0 + u][j][e]);
        }
      }
    };

    // kAdd: touch every 128-byte line of the output tile now, so the old
    // values are cache resident by the epilogue (each output's load there
    // otherwise waits on DRAM once y outgrows the MALL).
    constexpr int kLines = kBm * (kBn / 32);  // 32 floats per line
    constexpr int kPref = (kLines + kThreads - 1) / kThreads;
    float pref[kPref] = {};
    const int ep = g.ep;
    if (ep == static_cast<int>(Epilogue::kAdd)) {
#pragma unroll
      for (int i = 0; i < kPref; ++i) {
        const int l = tid + i * kThreads;
        if (l < kLines) {
          const int tl = min(l / (kBn / 32), count - 1);
          const int col = min(r0 + (l % (kBn / 32)) * 32, g.n - 1);
          pref[i] = g.y[static_cast<std::size_t>(t0 + tl) * g.ldy + col];
        }
      }
    }
    WB w0, w1;
    load_w(0, w0);
    load_w(1, w1);
    load_a(0);
    store_a(0);
    LdsBarrier();
    for (int c = 0; c < nc; ++c) {
      load_a(c + 1);
      block(c & 1, 0, w0);
      load_w(2 * c + 2, w0);
      block(c & 1, 32, w1);
      load_w(2 * c + 3, w1);
      store_a((c + 1) & 1);
      LdsBarrier();
    }
#pragma unroll
    for (int i = 0; i < kPref; ++i)
      asm volatile("" ::"v"(pref[i]));

    if constexpr (Conv) {
      if (r0 < g.cch) {
        ConvEpilogue<NA, NW, kBm>(g, acc, t0, r0, count,
                                  reinterpret_cast<float*>(&lds[0][0]));
        return;
      }
    }

    if constexpr (Two) {
      if (seg == 0) {
#pragma unroll
        for (int m = 0; m < NA; ++m)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc1[m][j] = acc[m][j];
        continue;
      }
    }
    // Two: y = acc1 + acc2, one F32 add, as kStore then kAdd launches.
#pragma unroll
    for (int m = 0; m < NA; ++m) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = r0 + (wave * TN + j) * 16 + ln;
        if (col >= g.n)
          continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int tl = m * 16 + 2 * e + hi;
          if (tl >= count)
            continue;
          float* out = g.y + static_cast<std::size_t>(t0 + tl) * g.ldy + col;
          const float v = Two ? acc1[m][j][e] + acc[m][j][e] : acc[m][j][e];
          if (ep == static_cast<int>(Epilogue::kAdd))
            *out = *out + v;
          else if (ep == static_cast<int>(Epilogue::kRelu2))
            *out = Relu2(v);
          else
            *out = v;
        }
      }
    }
  }  // seg
}

/// kF16W (Loom's numerics and tile): 128 tokens x 256 channels, 8 waves of
/// 32 channels x NA token fragments, so each A fragment read from LDS feeds
/// two WMMAs. Each lane loads and decodes its own channel's Q8 block only,
/// w = f16(q * d); v_permlanex16 hands each half-wave the other's values and
/// a select per dword forms the two B fragments. No per-block F32 scale.
template<int NA, bool XH>
__global__ __launch_bounds__(256) void GemmQ8W16Kernel(GemmArgs g) {
  constexpr int kKc = 64, kStride = kKc + 8;  // halves
  constexpr int kThreads = 256;
  constexpr int kBm = 128, kBn = 256;
  constexpr int kRows = 16 * NA;                 // staged rows
  constexpr int kPf = 128 * kKc / 4 / kThreads;  // 4-value loads per thread
  __shared__ __attribute__((aligned(16))) _Float16 lds[2][kBm * kStride];
  const int2 tile = PanelTile(g, kBm, kBn);
  const int t0 = tile.x, r0 = tile.y;
  const int count = min(kBm, g.rows - t0);
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int kb = g.k / 32, nc = g.k / kKc;

  // Buffer loads: a wave-uniform resource per operand (based at this
  // tile), 32-bit per-lane offsets and uniform scalar offsets (the row step
  // of load p, the block of a weight load), so no 64-bit address registers.
  constexpr int kEl = XH ? 2 : 4;  // activation bytes
  constexpr int kRowStep = kThreads / (kKc / 4);
  const int lr0 = tid / (kKc / 4), c4 = tid % (kKc / 4);
  const char* xb = reinterpret_cast<const char*>(g.x) +
                   static_cast<std::size_t>(t0) * g.ldx * kEl;
  const auto xr = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<char*>(xb), (short)0, 0x7FFFFFFF, 0x31004000);
  const int xo0 = (lr0 * g.ldx + c4 * 4) * kEl;
  const auto xo = [&](int p) {
    if constexpr (NA == 8)
      return xo0;
    else
      return (min(lr0 + p * kRowStep, count - 1) * g.ldx + c4 * 4) * kEl;
  };
  const auto xso = [&](int p) {
    return NA == 8 ? p * kRowStep * g.ldx * kEl : 0;
  };
  const int aofs0 = lr0 * kStride + c4 * 4;
  const int rrow = min(r0 + wave * 32 + lane, g.n - 1) - r0;
  const auto wr = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<std::uint8_t*>(g.wq) + static_cast<std::size_t>(r0) * g.ldq,
      (short)0, 0x7FFFFFFF, 0x31004000);
  const auto sres = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<std::uint16_t*>(reinterpret_cast<const std::uint16_t*>(g.ws)) +
          static_cast<std::size_t>(r0) * kb,
      (short)0, 0x7FFFFFFF, 0x31004000);
  const int wo = rrow * g.ldq, so = rrow * kb * 2;
  struct WB {
    uint4 q[2];
    unsigned short s;
  };
  const auto load_w = [&](int b, WB& w) {
    b = min(b, kb - 1);
    w.q[0] = __builtin_bit_cast(
        uint4, __builtin_amdgcn_raw_buffer_load_b128(wr, wo, b * 32, 0));
    w.q[1] = __builtin_bit_cast(
        uint4, __builtin_amdgcn_raw_buffer_load_b128(wr, wo + 16, b * 32, 0));
    w.s = __builtin_amdgcn_raw_buffer_load_b16(sres, so, b * 2, 0);
  };
  std::conditional_t<XH, v4h, float4> av[kPf];
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      if (kRows < 128 && (tid + p * kThreads) / (kKc / 4) >= kRows)
        continue;
      const int so2 = xso(p) + c * kKc * kEl;
      if constexpr (XH)
        av[p] = __builtin_bit_cast(
            v4h, __builtin_amdgcn_raw_buffer_load_b64(xr, xo(p), so2, 0));
      else
        av[p] = __builtin_bit_cast(
            float4, __builtin_amdgcn_raw_buffer_load_b128(xr, xo(p), so2, 0));
    }
  };
  const auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      if (kRows < 128 && (tid + p * kThreads) / (kKc / 4) >= kRows)
        continue;
      v4h h;
      if constexpr (XH)
        h = av[p];
      else
        h = v4h{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
                static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
      *reinterpret_cast<v4h*>(&lds[buf][aofs0 + p * kRowStep * kStride]) = h;
    }
  };
  v8f acc[NA][2];
#pragma unroll
  for (int m = 0; m < NA; ++m)
    acc[m][0] = acc[m][1] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

  const auto xswap = [](unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
        0, static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
  };
  // Own 16 values -> (frag 0, frag 1) B operands: frag j holds channels
  // 32 w + 16 j + ln in both half-waves.
  const auto split = [&](v16h own, Frag& f0, Frag& f1) {
    const v8u o = __builtin_bit_cast(v8u, own);
    v8u a, b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned x = xswap(o[i]);
      a[i] = hi ? x : o[i];
      b[i] = hi ? o[i] : x;
    }
    f0.v = __builtin_bit_cast(v16h, a);
    f1.v = __builtin_bit_cast(v16h, b);
  };
  // One 32-value block: per K16 half, own = f16(q * d) (exact q, one RNE
  // F16 multiply), both N fragments from it, then for every token fragment
  // acc = WMMA(a, b, acc): the WMMA chain runs straight through K into the
  // F32 accumulators (one fixed order per output, any tile).
  const auto block = [&](int buf, int kk, WB w) {
    // Opaque: this block's decode is not hoisted above the previous block.
    asm volatile(""
                 : "+v"(w.q[0].x), "+v"(w.q[0].y), "+v"(w.q[0].z),
                   "+v"(w.q[0].w), "+v"(w.q[1].x), "+v"(w.q[1].y),
                   "+v"(w.q[1].z), "+v"(w.q[1].w), "+v"(w.s));
    const _Float16 d = __builtin_bit_cast(_Float16, w.s);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      Frag b0, b1;
      split(Q8ToHalf(w.q[h]) * d, b0, b1);
      // A fragments kD ahead; fragment m + kD's LDS address depends on
      // fragment m - 1's WMMA, so at most kD + 1 are live (otherwise all NA).
      constexpr int kD = NA < 2 ? NA : 2;
      int ao = (ln * kStride + kk + 16 * h) * 2;
      const auto lda = [&](int m) {
        Frag a;
        a.v = *reinterpret_cast<const v16h_a16*>(
            reinterpret_cast<const char*>(&lds[buf][m * 16 * kStride]) + ao);
        return a;
      };
      Frag a[kD];
#pragma unroll
      for (int m = 0; m < kD; ++m)
        a[m] = lda(m);
#pragma unroll
      for (int m = 0; m < NA; ++m) {
        Frag& am = a[m % kD];
        acc[m][0] = Wmma(am.v, b0.v, acc[m][0]);
        acc[m][1] = Wmma(am.v, b1.v, acc[m][1]);
        if (m + kD < NA) {
          // (on fragment m - 1, complete by now: no wait on m's WMMAs)
          if (m > 0)
            asm volatile("" : "+v"(ao) : "v"(acc[m - 1][1][0]));
          am = lda(m + kD);
        }
      }
    }
  };

  constexpr int kLines = kBm * (kBn / 32);
  constexpr int kPref = (kLines + kThreads - 1) / kThreads;
  float pref[kPref] = {};
  if (g.ep == static_cast<int>(Epilogue::kAdd)) {
#pragma unroll
    for (int i = 0; i < kPref; ++i) {
      const int l = tid + i * kThreads;
      const int tl = min(l / (kBn / 32), count - 1);
      const int col = min(r0 + (l % (kBn / 32)) * 32, g.n - 1);
      pref[i] = g.y[static_cast<std::size_t>(t0 + tl) * g.ldy + col];
    }
  }
  WB w0, w1;
  load_w(0, w0);
  load_w(1, w1);
  load_a(0);
  store_a(0);
  LdsBarrier();
  for (int c = 0; c < nc; ++c) {
    load_a(c + 1);
    block(c & 1, 0, w0);
    load_w(2 * c + 2, w0);
    block(c & 1, 32, w1);
    load_w(2 * c + 3, w1);
    store_a((c + 1) & 1);
    LdsBarrier();
  }
#pragma unroll
  for (int i = 0; i < kPref; ++i)
    asm volatile("" ::"v"(pref[i]));

#pragma unroll
  for (int m = 0; m < NA; ++m) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = r0 + wave * 32 + j * 16 + ln;
      if (col >= g.n)
        continue;
      float* out =
          g.y + static_cast<std::size_t>(t0 + m * 16 + hi) * g.ldy + col;
      if (g.ep == static_cast<int>(Epilogue::kAdd)) {
        // All 8 old values first (one memory wait per fragment).
        float old[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          old[e] = m * 16 + 2 * e + hi < count ? out[2 * e * g.ldy] : 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (m * 16 + 2 * e + hi < count)
            out[2 * e * g.ldy] = old[e] + acc[m][j][e];
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (m * 16 + 2 * e + hi >= count)
            continue;
          const float v = acc[m][j][e];
          out[2 * e * g.ldy] =
              g.ep == static_cast<int>(Epilogue::kRelu2) ? Relu2(v) : v;
        }
      }
    }
  }
}

// ---- MoE: activation-stationary, weight-streaming --------------------------

/// MoE units are memory bound (about ten tokens per expert at 512 tokens), so
/// each wave streams its own expert rows straight from memory into a register
/// ring of U slots (no LDS, no barrier per weight stage), decodes them once,
/// and multiplies the token tile's activations from LDS. A slot holds 2 QB
/// consecutive blocks of a row: the low half-wave loads the first QB, the
/// high half the next QB (contiguous bytes per row; permlanex16 hands each
/// half the other's blocks). Long rows (down, 2 KiB) need whole 128-byte lines
/// per slot (QB 4): partial lines of hundreds of rows in flight thrash L2.
/// With Whole the tile's activations over all of K (KS = k) are staged once
/// per unit; otherwise per K segment of KS, double buffered, one barrier per
/// segment. A unit is (tile, a range of `rows` rows) walked in groups of 8
/// waves x TQ x 16 rows; the arithmetic per output is the same block
/// sequence as the dense kernels.
template<bool Split, int TM, int TQ, int KS, int U, int QB, bool Whole>
struct MoeCfg {
  static constexpr int kBm = 16 * TM;
  static constexpr int kStride = KS + 8;  // halves
  static constexpr int kPlane = kBm * kStride;
  static constexpr int kBuf = (Split ? 2 : 1) * kPlane;
  static constexpr int kLds = (Whole ? 1 : 2) * kBuf;  // halves
  // float4 per thread per staging pass; a segment is one pass.
  static constexpr int kPf = Whole ? 4 : kBm * KS / 1024;
  static constexpr int kPass = kPf * 256 * 4;  // floats per pass
  static constexpr int kPasses = kBm * KS / kPass;
  static constexpr int kGroupRows = 8 * 16 * TQ;
  static constexpr int kSlot = 2 * QB;  // blocks per ring slot
  static_assert(kBm * KS % kPass == 0 && (Whole || kPasses == 1), "staging");
  static_assert((KS / 32) % kSlot == 0, "slots within segments");
  static_assert(kLds * 2 <= 65536, "LDS");
};

template<int QB>
struct SlotW {
  uint4 q[QB];
  unsigned e[(2 * QB + 3) / 4];  // the slot's 2 QB exponents
};

// The intermediate h between the f16 MoE GEMMs: up writes f16(relu2(acc)),
// the value down would round it to, in bucket order (row i = bucket entry
// i), so down reads contiguous rows of half the bytes without a gather.
enum HMode : int { kHF32 = 0, kHWriteF16 = 1, kHReadF16 = 2 };

template<bool Split, int TM, int TQ, int KS, int U, int QB, bool Whole, int HB,
         bool Fold, int NA>
__device__ __forceinline__ void MoeUnit(const GemmArgs& g,
                                        const std::uint8_t* __restrict__ wq,
                                        const std::uint8_t* __restrict__ ws,
                                        int row0, int rows, int start,
                                        int count, _Float16* lds) {
  using C = MoeCfg<Split, TM, TQ, KS, U, QB, Whole>;
  static_assert(HB == kHF32 || !Split, "f16 h only without the split");
  static_assert(!Fold || (!Split && C::kSlot % 2 == 0),
                "fold: kF16, 64-K chunks within slots");
  constexpr bool kXh = HB == kHReadF16;
  constexpr int kSb = KS / 32;  // blocks per segment
  constexpr int kSlot = C::kSlot;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int kb = g.k / 32;
  const int segs = g.k / KS;
  const int groups = rows / C::kGroupRows;
  const int steps = groups * kb;  // blocks of this wave's stream
  const int slots = steps / kSlot;

  // Activation staging (rows clamped into the tile), kPasses passes of kPf
  // float4 per thread. The gathered rows are resolved once: a bucket load in
  // the loop would make its dependent loads wait for the whole weight ring.
  int src[C::kPasses][C::kPf];
#pragma unroll
  for (int pass = 0; pass < C::kPasses; ++pass)
#pragma unroll
    for (int p = 0; p < C::kPf; ++p) {
      const int f = tid + (pass * C::kPf + p) * 256;
      const int i = start + min(f / (KS / 4), count - 1);
      src[pass][p] = kXh ? i : g.bucket[i] / g.in_div;
    }
  float4 av[C::kPf];
  v4h avh[kXh ? C::kPf : 1];
  const auto load_a = [&](int seg, int pass) {
    const int k0 = (seg % segs) * KS;
#pragma unroll
    for (int p = 0; p < C::kPf; ++p) {
      const int f = tid + (pass * C::kPf + p) * 256;
      const std::size_t at = static_cast<std::size_t>(src[pass][p]) * g.ldx +
                             (f % (KS / 4)) * 4 + k0;
      if constexpr (kXh)
        avh[p] = *reinterpret_cast<const v4h*>(
            reinterpret_cast<const _Float16*>(g.x) + at);
      else
        av[p] = *reinterpret_cast<const float4*>(g.x + at);
    }
  };
  const auto store_a = [&](int buf, int pass) {
    _Float16* base = lds + buf * C::kBuf;
#pragma unroll
    for (int p = 0; p < C::kPf; ++p) {
      const int f = tid + (pass * C::kPf + p) * 256;
      const int ofs = (f / (KS / 4)) * C::kStride + (f % (KS / 4)) * 4;
      if constexpr (kXh) {
        *reinterpret_cast<v4h*>(base + ofs) = avh[p];
        continue;
      }
      const float v[4] = {av[p].x, av[p].y, av[p].z, av[p].w};
      v4h h, l;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i] = static_cast<_Float16>(v[i]);
        if constexpr (Split)
          l[i] = static_cast<_Float16>(v[i] - static_cast<float>(h[i]));
      }
      *reinterpret_cast<v4h*>(base + ofs) = h;
      if constexpr (Split)
        *reinterpret_cast<v4h*>(base + C::kPlane + ofs) = l;
    }
  };

  // This lane's weight row for (group, q): row0 + group * kGroupRows +
  // q * 128 + wave * 16 + ln.
  const auto row_of = [&](int grp, int q) {
    return row0 + grp * C::kGroupRows + q * 128 + wave * 16 + ln;
  };
  SlotW<QB> ring[U][TQ];
  const auto issue = [&](int slot_idx, int u) {
    slot_idx = min(slot_idx, slots - 1);  // unconditional loads (see Tile)
    const int b0 = slot_idx * kSlot;
    const int grp = b0 / kb, blk = b0 % kb;
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
      const std::size_t r = min(row_of(grp, q), g.n - 1);
      const uint4* wp =
          reinterpret_cast<const uint4*>(wq + (r * kb + blk + hi * QB) * 16);
#pragma unroll
      for (int i = 0; i < QB; ++i)
        ring[u][q].q[i] = wp[i];
      const std::uint8_t* ep = ws + r * kb + blk;
      if constexpr (kSlot == 2)
        ring[u][q].e[0] = *reinterpret_cast<const unsigned short*>(ep);
      else
#pragma unroll
        for (int i = 0; i < kSlot / 4; ++i)
          ring[u][q].e[i] = reinterpret_cast<const unsigned*>(ep)[i];
    }
  };
  const auto swap_halves = [](unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
        0, static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
  };

  v8f acc[NA][TQ];
  const auto reset = [&] {
#pragma unroll
    for (int i = 0; i < NA; ++i)
#pragma unroll
      for (int q = 0; q < TQ; ++q)
        acc[i][q] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  };
  reset();
  const v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  // Fold: the running WMMA chain of the current 64-K chunk.
  v8f chain[Fold ? NA : 1][Fold ? TQ : 1];

#pragma unroll
  for (int u = 0; u < U; ++u)
    issue(u, u);
  for (int pass = 0; pass < C::kPasses; ++pass) {
    load_a(0, pass);
    store_a(0, pass);
  }
  LdsBarrier();
  const int total_segs = groups * segs;
  for (int step = 0; step < steps; step += U * kSlot) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s0 = step + u * kSlot;  // first block of the slot
      const int sg = Whole ? 0 : s0 / kSb;
      const int in_seg = Whole ? s0 % kb : s0 % kSb;
      if constexpr (!Whole)
        if (in_seg == 0)
          load_a(min(sg + 1, total_segs - 1), 0);
      const _Float16* base = lds + (sg & 1) * C::kBuf;
#pragma unroll
      for (int bb = 0; bb < kSlot; ++bb) {
        const int kk = (in_seg + bb) * 32;
        v16h a0[NA], a1[NA], l0[NA], l1[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) {
          const _Float16* ap = base + (i * 16 + ln) * C::kStride + kk;
          a0[i] = *reinterpret_cast<const v16h_a16*>(ap);
          a1[i] = *reinterpret_cast<const v16h_a16*>(ap + 16);
          if constexpr (Split) {
            l0[i] = *reinterpret_cast<const v16h_a16*>(ap + C::kPlane);
            l1[i] = *reinterpret_cast<const v16h_a16*>(ap + C::kPlane + 16);
          }
        }
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
          // Block bb of the slot: in this half-wave's own registers or the
          // other half's. (The swap runs on every lane; a cross-lane read
          // needs its source lanes active.)
          const uint4 own = ring[u][q].q[bb % QB];
          const uint4 other = {swap_halves(own.x), swap_halves(own.y),
                               swap_halves(own.z), swap_halves(own.w)};
          const uint4 blkq = bb / QB == hi ? own : other;
          const unsigned ex = (ring[u][q].e[bb / 4] >> (8 * (bb % 4))) & 0xFFu;
          if constexpr (Fold) {
            // One WMMA chain per 64-K chunk (4 WMMAs, from zero), added to
            // acc in F32: a longer chain does not round to nearest.
            const uint2 tb = FoldTables(ex);
            const v16h b0 = Fp4ToHalfFold(blkq, 0, tb);
            const v16h b1 = Fp4ToHalfFold(blkq, 4, tb);
#pragma unroll
            for (int i = 0; i < NA; ++i) {
              v8f t = Wmma(a0[i], b0, bb % 2 == 0 ? zero : chain[i][q]);
              t = Wmma(a1[i], b1, t);
              if (bb % 2 == 0)
                chain[i][q] = t;
              else
#pragma unroll
                for (int e = 0; e < 8; ++e)
                  acc[i][q][e] += t[e];
            }
            continue;
          }
          const v16h b0 = Fp4ToHalf(blkq, 0);
          const v16h b1 = Fp4ToHalf(blkq, 4);
          const float sc = E8m0Half(ex);
#pragma unroll
          for (int i = 0; i < NA; ++i) {
            v8f t = Wmma(a0[i], b0, zero);
            if constexpr (Split)
              t = Wmma(l0[i], b0, t);
            t = Wmma(a1[i], b1, t);
            if constexpr (Split)
              t = Wmma(l1[i], b1, t);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              acc[i][q][e] = __builtin_fmaf(sc, t[e], acc[i][q][e]);
          }
        }
      }
      issue(s0 / kSlot + U, u);
      if constexpr (!Whole) {
        if (in_seg + kSlot == kSb) {  // segment end
          store_a((sg + 1) & 1, 0);
          LdsBarrier();
        }
      }
      if ((s0 + kSlot) % kb == 0) {  // group end
        const int grp = s0 / kb;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
          const int col = row_of(grp, q);
#pragma unroll
          for (int i = 0; i < NA; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int tl = i * 16 + 2 * e + hi;
              if (tl >= count || col >= g.n)
                continue;
              // Fold: undo the 2^(kFoldBias - 128) of the weights (exact).
              const float a = Fold ? acc[i][q][e] * kFoldUnscale : acc[i][q][e];
              const float v =
                  g.ep == static_cast<int>(Epilogue::kRelu2) ? Relu2(a) : a;
              if constexpr (HB == kHWriteF16)
                reinterpret_cast<_Float16*>(
                    g.y)[static_cast<std::size_t>(start + tl) * g.ldy + col] =
                    static_cast<_Float16>(v);
              else
                g.y[static_cast<std::size_t>(g.bucket[start + tl]) * g.ldy +
                    col] = v;
            }
        }
        reset();
      }
    }
  }
  if constexpr (Whole)
    LdsBarrier();  // the next unit restages the same buffer
}

/// kF16 MoE GEMM with the weights in registers (the dense Reg-W design): a
/// unit is (tile of up to 16 NA bucket tokens of one expert, 256 rows); 16
/// waves of 16 rows each load their rows straight from memory, one 128-value
/// slot (4 blocks, 64 B per row) ahead in a 2-slot ring that runs across
/// units, decode each block once and multiply all NA token fragments from
/// LDS (activations staged per K128, double buffered, one barrier). Tiles
/// are grouped by NA (one launch per NA, no per-fragment branches), so an
/// expert's weights are read once per pass for up to 96 tokens. The
/// per-output arithmetic is MoeUnit's kF16 block sequence.
constexpr int kMoeRegWNa = 6;  // fragments of the largest tile (96 tokens)

template<int NA, bool Up, int NW, int KC, bool Pair, bool Fold = false,
         bool Mixed = false>
__global__ __launch_bounds__(NW* kWave) void MoeRegWKernel(GemmArgs g) {
  constexpr int kThreads = NW * kWave, kUnitRows = 16 * NW;
  constexpr int kKc = KC, kStride = kKc + 8;  // halves
  constexpr int kCb = KC / 32;                // blocks per chunk
  static_assert(kCb == 2 || kCb == 4, "chunk exponents: one u16 / u32");
  constexpr int kRows = 16 * NA;
  constexpr int kPf = kRows * kKc / 4 / kThreads;  // 4-value loads / thread
  static_assert(kRows * kKc / 4 % kThreads == 0, "staging split");
  __shared__ __attribute__((aligned(16))) _Float16 lds[2][kRows * kStride];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int kb = g.k / 32, nc = g.k / kKc;
  const int parts = g.n / kUnitRows;
  // Mixed: every tile (up to NA fragments each, any class) in one launch;
  // fragment pairs past a tile's count are skipped (wave-uniform branches),
  // so each output's arithmetic is its class kernel's.
  const int t_begin = Mixed ? 0 : g.ntiles[NA];
  const int t_end = g.ntiles[NA + 1];  // Mixed: classes 1 .. NA
  const int units = (t_end - t_begin) * parts;
  if (static_cast<int>(blockIdx.x) >= units)
    return;

  struct Unit {
    int start, count, col;  // col: this lane's row within the expert
    unsigned row;           // its row of all experts' weights
  };
  // Mixed: the light tiles (classes below NA, first) and the heavy ones
  // (class NA) alternate, so the device runs weight-bound and compute-bound
  // units side by side.
  const int nl = Mixed ? g.ntiles[NA] : 0, nh = t_end - t_begin - nl;
  const auto tile_of = [&](int ts) {
    if (!Mixed || g.interleave == 0)
      return ts;
    const int m = min(nl, nh);
    if (ts < 2 * m)
      return (ts & 1) ? ts >> 1 : nl + (ts >> 1);
    return nh > nl ? nl + ts - m : ts - m;
  };
  const auto unit_of = [&](int u) {
    u = min(u, units - 1);  // past the end: a valid unit (loads unused)
    const int4 td = g.tiles[t_begin + tile_of(u / parts)];
    const int col = (u % parts) * kUnitRows + wave * 16 + ln;
    return Unit{td.y, td.z, col, static_cast<unsigned>(td.x * g.n + col)};
  };
  // Chunk c of a row: its kCb blocks and their exponents.
  const auto wq_at = [&](unsigned row, int c) {
    return reinterpret_cast<const uint4*>(g.wq) + row * kb + c * kCb;
  };
  const auto ex_at = [&](unsigned row, int c) {
    const std::uint8_t* p = g.ws + row * kb + c * kCb;
    if constexpr (kCb == 4)
      return *reinterpret_cast<const unsigned*>(p);
    else
      return static_cast<unsigned>(*reinterpret_cast<const unsigned short*>(p));
  };
  // One slot (a chunk's 4 blocks and their exponents) prefetched a whole
  // chunk ahead: each block's registers are reloaded with the same block of
  // the next chunk as soon as they are copied out (next unit's chunk 0 after
  // the last chunk).
  struct Slot {
    uint4 q[kCb];
    unsigned e;
  };

  using Elem = std::conditional_t<Up, float4, v4h>;
  int src[kPf];
  Elem av[kPf];
  const auto set_src = [&](const Unit& un) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      const int i =
          un.start + min((tid + p * kThreads) / (kKc / 4), un.count - 1);
      // (32-bit offsets below: rows * ldx < 2^31)
      src[p] = Up ? g.bucket[i] / g.in_div : i;
    }
  };
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      const unsigned at = static_cast<unsigned>(src[p] * g.ldx) +
                          ((tid + p * kThreads) % (kKc / 4)) * 4 + c * kKc;
      if constexpr (Up)
        av[p] = *reinterpret_cast<const float4*>(g.x + at);
      else
        av[p] = *reinterpret_cast<const v4h*>(
            reinterpret_cast<const _Float16*>(g.x) + at);
    }
  };
  const auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      const int f = tid + p * kThreads;
      v4h h;
      if constexpr (Up)
        h = v4h{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
                static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
      else
        h = av[p];
      *reinterpret_cast<v4h*>(
          &lds[buf][(f / (kKc / 4)) * kStride + (f % (kKc / 4)) * 4]) = h;
    }
  };

  v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  asm volatile("" : "+v"(zero));
  struct Acc {
    v8f v;
  } acc[NA];    // a struct per fragment (see Frag)
  int nf = NA;  // Mixed: the unit's fragments, rounded up to the pair size
  // One 32-value block of the slot: t = WMMA(a0, b0); t = WMMA(a1, b1, t);
  // acc = fma(scale, t, acc), for every token fragment (in pairs).
  const auto block = [&](int buf, int bb, uint4 q, unsigned ex) {
    // Opaque per block, so neither this block's decode nor its LDS loads
    // are hoisted above the previous block (which would hold the fragments
    // of all 4 blocks of a slot at once).
    int aofs = (ln * kStride + bb * 32) * 2;
    // (after all of the previous block's FMAs: its WMMA results die there)
#pragma unroll
    for (int m = 0; m < NA; ++m)
      asm volatile("" : "+v"(acc[m].v));
    asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(aofs));
    Frag b0, b1;
    b0.v = Fp4ToHalf(q, 0);
    b1.v = Fp4ToHalf(q, 4);
    float sc = E8m0Half((ex >> (8 * bb)) & 0xFFu);
    asm volatile("" : "+v"(sc));
    constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
    for (int m0 = 0; m0 < NA; m0 += kG) {
      if (Mixed && m0 >= nf)
        break;
      Frag a0[kG], a1[kG];
#pragma unroll
      for (int u = 0; u < kG; ++u) {
        const _Float16* ap = reinterpret_cast<const _Float16*>(
            reinterpret_cast<const char*>(&lds[buf][(m0 + u) * 16 * kStride]) +
            aofs);
        a0[u].v = *reinterpret_cast<const v16h_a16*>(ap);
        a1[u].v = *reinterpret_cast<const v16h_a16*>(ap + 16);
      }
      Acc t[kG];
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a0[u].v, b0.v, zero);
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a1[u].v, b1.v, t[u].v);
#pragma unroll
      for (int u = 0; u < kG; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          acc[m0 + u].v[e] = __builtin_fmaf(sc, t[u].v[e], acc[m0 + u].v[e]);
    }
  };

  // Fold: a pair of blocks (one 64-K chunk) as one WMMA chain from zero on
  // weights pre-scaled by 2^(e - fb) (FoldTablesBias, fb the row's bias),
  // added to acc in F32: MoeUnit's fold sequence, without a scale FMA per
  // block; the epilogue multiplies by 2^(fb - 128) (exact).
  int fb = kFoldBias;
  const auto block2 = [&](int buf, int bb, uint4 q0, uint4 q1, unsigned ex) {
    int aofs = (ln * kStride + bb * 32) * 2;
#pragma unroll
    for (int m = 0; m < NA; ++m)
      asm volatile("" : "+v"(acc[m].v));
    asm volatile(""
                 : "+v"(q0.x), "+v"(q0.y), "+v"(q0.z), "+v"(q0.w), "+v"(q1.x),
                   "+v"(q1.y), "+v"(q1.z), "+v"(q1.w), "+v"(aofs));
    const uint2 t0 = FoldTablesBias((ex >> (8 * bb)) & 0xFFu, fb);
    const uint2 t1 = FoldTablesBias((ex >> (8 * (bb + 1))) & 0xFFu, fb);
    Frag b0, b1, b2, b3;
    b0.v = Fp4ToHalfFold(q0, 0, t0);
    b1.v = Fp4ToHalfFold(q0, 4, t0);
    b2.v = Fp4ToHalfFold(q1, 0, t1);
    b3.v = Fp4ToHalfFold(q1, 4, t1);
    constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
    for (int m0 = 0; m0 < NA; m0 += kG) {
      if (Mixed && m0 >= nf)
        break;
      Frag a[kG][4];
#pragma unroll
      for (int u = 0; u < kG; ++u) {
        const _Float16* ap = reinterpret_cast<const _Float16*>(
            reinterpret_cast<const char*>(&lds[buf][(m0 + u) * 16 * kStride]) +
            aofs);
#pragma unroll
        for (int h = 0; h < 4; ++h)
          a[u][h].v = *reinterpret_cast<const v16h_a16*>(ap + 16 * h);
      }
      Acc t[kG];
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a[u][0].v, b0.v, zero);
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a[u][1].v, b1.v, t[u].v);
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a[u][2].v, b2.v, t[u].v);
#pragma unroll
      for (int u = 0; u < kG; ++u)
        t[u].v = Wmma(a[u][3].v, b3.v, t[u].v);
#pragma unroll
      for (int u = 0; u < kG; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          acc[m0 + u].v[e] += t[u].v[e];
    }
  };

  // Pair: the slot holds a chunk pair, the low half-wave chunk 2p, the high
  // half 2p + 1, so every load instruction reads whole 128-byte lines of 16
  // rows (partial lines of long rows thrash L2); permlanex16 hands each half
  // the other's blocks, and the pair is reloaded with the next one block by
  // block during its second chunk. Otherwise each lane loads its row's
  // chunk, a full chunk ahead. Both run across units.
  const auto swap = [](unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
        0, static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
  };
  const auto swap4 = [&](uint4 v) {
    return uint4{swap(v.x), swap(v.y), swap(v.z), swap(v.w)};
  };
  Unit cur = unit_of(blockIdx.x);
  Unit nxt = unit_of(blockIdx.x + gridDim.x);
  Slot sl;
  {
    const int c0 = Pair ? hi : 0;
    const uint4* q = wq_at(cur.row, c0);
#pragma unroll
    for (int i = 0; i < kCb; ++i)
      sl.q[i] = q[i];
    sl.e = ex_at(cur.row, c0);
  }
  for (int u = blockIdx.x; u < units; u += gridDim.x) {
#pragma unroll
    for (int m = 0; m < NA; ++m)
      acc[m].v = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (Mixed) {
      constexpr int kG = NA % 2 == 0 ? 32 : 16;
      nf = __builtin_amdgcn_readfirstlane((cur.count + kG - 1) / kG * kG / 16);
    }
    if constexpr (Fold) {
      // The row's bias from its first chunk (the slot holds it; with Pair
      // the low half-wave's; swap on the whole wave, outside the select).
      const unsigned eo = Pair ? swap(sl.e) : sl.e;
      const unsigned e01 = hi == 0 ? sl.e : eo;
      fb = FoldRowBias(e01 & 0xFFu, (e01 >> 8) & 0xFFu);
    }
    set_src(cur);
    load_a(0);
    store_a(0);
    LdsBarrier();
    if constexpr (Pair) {
#pragma unroll 1
      for (int c = 0; c < nc; c += 2) {
        // Chunk c (buffer 0): the low half's blocks.
        load_a(c + 1);
        {
          const unsigned eo = swap(sl.e);
          const unsigned ex = hi == 0 ? sl.e : eo;
          if constexpr (Fold) {
#pragma unroll
            for (int bb = 0; bb < kCb; bb += 2) {
              const uint4 o0 = sl.q[bb], x0 = swap4(o0);
              const uint4 o1 = sl.q[bb + 1], x1 = swap4(o1);
              block2(0, bb, hi == 0 ? o0 : x0, hi == 0 ? o1 : x1, ex);
            }
          } else {
#pragma unroll
            for (int bb = 0; bb < kCb; ++bb) {
              const uint4 own = sl.q[bb], oth = swap4(own);
              block(0, bb, hi == 0 ? own : oth, ex);
            }
          }
        }
        store_a(1);
        LdsBarrier();
        // Chunk c + 1 (buffer 1): the high half's; reload the next pair.
        load_a(c + 2);
        {
          const bool last = c + 2 == nc;
          const unsigned nrow = last ? nxt.row : cur.row;
          const int nch = (last ? 0 : c + 2) + hi;
          const uint4* wn = wq_at(nrow, nch);
          const unsigned eo = swap(sl.e);
          const unsigned ex = hi == 1 ? sl.e : eo;
          sl.e = ex_at(nrow, nch);
          if constexpr (Fold) {
#pragma unroll
            for (int bb = 0; bb < kCb; bb += 2) {
              const uint4 o0 = sl.q[bb], x0 = swap4(o0);
              const uint4 o1 = sl.q[bb + 1], x1 = swap4(o1);
              sl.q[bb] = wn[bb];
              sl.q[bb + 1] = wn[bb + 1];
              block2(1, bb, hi == 1 ? o0 : x0, hi == 1 ? o1 : x1, ex);
            }
          } else {
#pragma unroll
            for (int bb = 0; bb < kCb; ++bb) {
              const uint4 own = sl.q[bb], oth = swap4(own);
              sl.q[bb] = wn[bb];
              block(1, bb, hi == 1 ? own : oth, ex);
            }
          }
          if (!last)
            store_a(0);
        }
        LdsBarrier();
      }
    } else {
#pragma unroll 1
      for (int c = 0; c < nc; ++c) {
        load_a(c + 1);
        const bool last = c + 1 == nc;
        const unsigned nrow = last ? nxt.row : cur.row;
        const int nch = last ? 0 : c + 1;
        const uint4* wn = wq_at(nrow, nch);
        const unsigned ex = sl.e;
        sl.e = ex_at(nrow, nch);
        if constexpr (Fold) {
#pragma unroll
          for (int bb = 0; bb < kCb; bb += 2) {
            const uint4 q0 = sl.q[bb], q1 = sl.q[bb + 1];
            sl.q[bb] = wn[bb];
            sl.q[bb + 1] = wn[bb + 1];
            block2(c & 1, bb, q0, q1, ex);
          }
        } else {
#pragma unroll
          for (int bb = 0; bb < kCb; ++bb) {
            const uint4 q = sl.q[bb];
            sl.q[bb] = wn[bb];
            block(c & 1, bb, q, ex);
          }
        }
        if (!last)
          store_a((c + 1) & 1);
        LdsBarrier();
      }
    }
    const int col = cur.col;
#pragma unroll
    for (int m = 0; m < NA; ++m)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tl = m * 16 + 2 * e + hi;
        if (tl >= cur.count)
          continue;
        if constexpr (Up) {
          // MoeUnit's epilogue expression: another shape of the same source
          // compiles to different roundings of relu2 (measured: 1-ulp h).
          // Fold: undo the 2^(fb - 128) of the weights (exact).
          const float a = Fold ? acc[m].v[e] * FoldUnscale(fb) : acc[m].v[e];
          const float v =
              g.ep == static_cast<int>(Epilogue::kRelu2) ? Relu2(a) : a;
          reinterpret_cast<_Float16*>(
              g.y)[static_cast<std::size_t>(cur.start + tl) * g.ldy + col] =
              static_cast<_Float16>(v);
        } else
          g.y[static_cast<std::size_t>(g.bucket[cur.start + tl]) * g.ldy +
              col] = Fold ? acc[m].v[e] * FoldUnscale(fb) : acc[m].v[e];
      }
    cur = nxt;
    nxt = unit_of(u + 2 * gridDim.x);
  }
}

/// Persistent: units (tile, row range), tile-major, so the row units of a
/// tile run together and share its activation rows in L2.
template<bool Split, int TM, int TQ, int KS, int U, int QB, bool Whole, int HB,
         bool Fold>
__global__ __launch_bounds__(256) void MoeStreamKernel(GemmArgs g,
                                                       int rows_per_unit) {
  using C = MoeCfg<Split, TM, TQ, KS, U, QB, Whole>;
  __shared__ __attribute__((aligned(16))) _Float16 lds[C::kLds];
  const int parts = g.n / rows_per_unit;
  const int total = *g.ntiles * parts;
  const std::size_t kb = static_cast<std::size_t>(g.k / 32);
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int tile = unit / parts, part = unit % parts;
    const int4 td = g.tiles[tile];
    const std::size_t e = static_cast<std::size_t>(td.x);
    const std::uint8_t* wq = g.wq + e * g.n * kb * 16;
    const std::uint8_t* ws = g.ws + e * g.n * kb;
    const int row0 = part * rows_per_unit;
    if (TM == 1 || td.z <= 16)
      MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 1>(
          g, wq, ws, row0, rows_per_unit, td.y, td.z, lds);
    else if (TM == 2 || td.z <= 32) {
      if constexpr (TM >= 2)
        MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 2>(
            g, wq, ws, row0, rows_per_unit, td.y, td.z, lds);
    } else if (TM == 3 || td.z <= 48) {
      if constexpr (TM >= 3)
        MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 3>(
            g, wq, ws, row0, rows_per_unit, td.y, td.z, lds);
    } else if constexpr (TM >= 4) {
      MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 4>(
          g, wq, ws, row0, rows_per_unit, td.y, td.z, lds);
    }
    static_assert(TM <= 4, "fragment-count dispatch");
  }
}

/// Stable counting sort of the (token, slot) pairs of up to kGroupTokens
/// tokens by expert. A token selects 10 distinct experts, so a pair's rank in
/// its bucket is the number of earlier tokens that selected the same expert:
/// popcounts of an [expert][token] bit matrix, built per chunk of 512 tokens
/// (twice: counts, then ranks). Buckets are cut into tiles of at most `bm`
/// pairs.
__global__ __launch_bounds__(kExperts) void MoeGroupKernel(
    const std::int32_t* __restrict__ ids, int rows, int bm, bool classes,
    std::int32_t* __restrict__ bucket, int4* __restrict__ tiles,
    int* __restrict__ ntiles) {
  constexpr int kChunk = 512, kWords = kChunk / 32;
  constexpr int kChunks = kGroupTokens / kChunk;
  __shared__ unsigned bits[kExperts][kWords];
  __shared__ int cnt[kExperts], tcnt[kExperts];
  const int tid = threadIdx.x;
  const auto build = [&](int c0) {
    for (int i = tid; i < kExperts * kWords; i += kExperts)
      (&bits[0][0])[i] = 0u;
    __syncthreads();
    const int t = c0 + tid;
    if (t < rows)
      for (int s = 0; s < kUsed; ++s)
        atomicOr(&bits[ids[t * kUsed + s]][tid / 32], 1u << (tid % 32));
    __syncthreads();
  };
  // Pass 1: per-chunk counts of this thread's expert.
  __shared__ int cls[kMoeRegWNa + 2];
  int cpos[kMoeRegWNa + 1];
  int cbase[kChunks];
  int c = 0;
#pragma unroll
  for (int ch = 0; ch < kChunks; ++ch) {
    cbase[ch] = c;
    if (ch * kChunk < rows) {
      build(ch * kChunk);
#pragma unroll
      for (int w = 0; w < kWords; ++w)
        c += __popc(bits[tid][w]);
      __syncthreads();
    }
  }
  const int nt = (c + bm - 1) / bm;
  cnt[tid] = c;
  tcnt[tid] = nt;
  __syncthreads();
  for (int off = 1; off < kExperts; off <<= 1) {
    const int a = tid >= off ? cnt[tid - off] : 0;
    const int b = tid >= off ? tcnt[tid - off] : 0;
    __syncthreads();
    cnt[tid] += a;
    tcnt[tid] += b;
    __syncthreads();
  }
  const int off = cnt[tid] - c;
  if (!classes) {
    const int toff = tcnt[tid] - nt;
    for (int q = 0; q < nt; ++q)
      tiles[toff + q] = make_int4(tid, off + q * bm, min(bm, c - q * bm), 0);
    if (tid == kExperts - 1)
      *ntiles = tcnt[tid];
  } else {
    // Tiles grouped by their 16-token fragment count f (1..bm / 16):
    // ntiles[f] .. ntiles[f + 1] (ntiles[0] the total), expert-major.
    constexpr int kf = kMoeRegWNa;  // bm == 16 kf
    const int full = c / bm, rem = c % bm, rf = (rem + 15) / 16;
#pragma unroll
    for (int f = 1; f <= kf; ++f) {
      const int mine = (f == kf ? full : 0) + (rf == f ? 1 : 0);
      tcnt[tid] = mine;
      __syncthreads();
      for (int o = 1; o < kExperts; o <<= 1) {
        const int b = tid >= o ? tcnt[tid - o] : 0;
        __syncthreads();
        tcnt[tid] += b;
        __syncthreads();
      }
      if (tid == kExperts - 1)
        cls[f] = tcnt[tid];
      cpos[f] = tcnt[tid] - mine;  // this expert's first tile in class f
      __syncthreads();
    }
    if (tid == 0) {
      int b = 0;
      for (int f = 1; f <= kf; ++f) {
        ntiles[f] = b;
        b += cls[f];
      }
      ntiles[kf + 1] = b;
      ntiles[0] = b;
      cls[0] = 0;
      for (int f = 1, a = 0; f <= kf; ++f) {
        const int v = cls[f];
        cls[f] = a;  // class base
        a += v;
      }
    }
    __syncthreads();
    for (int q = 0; q < full; ++q)
      tiles[cls[kf] + cpos[kf] + q] = make_int4(tid, off + q * bm, bm, 0);
    int rpos = 0;
#pragma unroll
    for (int f = 1; f <= kf; ++f)
      rpos = rf == f ? cpos[f] : rpos;
    if (rem > 0)
      tiles[cls[rf] + rpos + (rf == kf ? full : 0)] =
          make_int4(tid, off + full * bm, rem, 0);
  }
  __syncthreads();
  // Pass 2: ranks.
#pragma unroll
  for (int ch = 0; ch < kChunks; ++ch) {
    if (ch * kChunk >= rows)
      break;
    cnt[tid] = off + cbase[ch];
    build(ch * kChunk);
    const int t = ch * kChunk + tid;
    if (t < rows) {
      const int w = tid / 32;
      const unsigned below = (1u << (tid % 32)) - 1u;
      for (int s = 0; s < kUsed; ++s) {
        const int e = ids[t * kUsed + s];
        int rank = __popc(bits[e][w] & below);
        for (int v = 0; v < w; ++v)
          rank += __popc(bits[e][v]);
        bucket[cnt[e] + rank] = t * kUsed + s;
      }
    }
    __syncthreads();
  }
}

/// MoeDown's combine, operation for operation. Its source reads
/// v = w0 y0; v = v + wj yj, which clang (HIP default contraction) emits as
/// v = w1 y1; v = fma(w0, y0, v); v = fma(wj, yj, v) for j = 2..9. That
/// sequence is spelled out here; the bench checks the bytes against MoeDown.
__global__ __launch_bounds__(256) void MoeCombineKernel(
    const float* __restrict__ yslot, const float* __restrict__ weights,
    float* __restrict__ out, int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int t = idx / kLatent, m = idx % kLatent;
  const float* y = yslot + static_cast<std::size_t>(t) * kUsed * kLatent + m;
  const float* w = weights + t * kUsed;
  float v = w[1] * y[kLatent];
  v = __builtin_fmaf(w[0], y[0], v);
  for (int j = 2; j < kUsed; ++j)
    v = __builtin_fmaf(w[j], y[j * kLatent], v);
  out[idx] = v;
}

unsigned Blocks(std::size_t n, unsigned per) {
  return static_cast<unsigned>((n + per - 1) / per);
}

// ---- configurations ------------------------------------------------------

/// Panel size (token tiles) for tiles of bm tokens: one panel while all of x
/// fits the MALL beside the streamed weights; otherwise one token tile when
/// the weights fit it (each tile sweeps all row tiles, x streams once), else
/// panels of about 12 MiB of x (fewer re-reads of the weights).
int PanelTiles(const GemmArgs& g, int bm) {
  if (static_cast<std::size_t>(g.rows) * g.k * sizeof(float) <=
      (std::size_t{24} << 20))
    return Blocks(g.rows, bm);
  if (static_cast<std::size_t>(g.n) * g.ldq <= (std::size_t{20} << 20))
    return 1;
  const std::size_t tile_bytes =
      static_cast<std::size_t>(bm) * g.k * sizeof(float);
  return static_cast<int>(
      std::max<std::size_t>(1, (std::size_t{12} << 20) / tile_bytes));
}

// Tile shapes are chosen from (n, k) only; any shape gives the same values.
template<bool Split, int WM, int TM, int TN, int KC, int NW>
void LaunchQ8(hipStream_t s, const GemmArgs& g) {
  using C = Cfg<Split, WM, TM, TN, KC, NW>;
  GemmArgs a = g;
  a.panel = PanelTiles(g, C::kBm);
  const int blocks = Blocks(g.rows, C::kBm) * Blocks(g.n, C::kBn);
  GemmQ8Kernel<Split, WM, TM, TN, KC, NW><<<blocks, C::kThreads, 0, s>>>(a);
}

/// One block per WGP instead of two for long K (6144 and up measured
/// faster: dense_down -11%, eh_proj -5%, mqa_out K 4096 +3% slower), or
/// when one block per WGP quantizes the grid into rounds much better
/// (latent_down: 96 blocks, 4.8 of 5 rounds against 2.4 of 3).
bool OneBlockPerWgp(int k, int blocks) {
  static const int wgps = [] {
    int dev = 0, n = 20;
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev);
    return n;
  }();
  if (k >= 6144)
    return true;
  const auto eff = [&](int per) {
    const int slots = wgps * per;
    return static_cast<double>(blocks) /
           (static_cast<double>((blocks + slots - 1) / slots) * slots);
  };
  return eff(1) > 1.1 * eff(2);
}

template<int TMW, int TN, int NW, bool XH, bool Conv = false, bool W16 = false,
         bool Two = false, int NA = TMW>
void LaunchQ8RegWTail(hipStream_t s, const GemmArgs& g, int na) {
  if constexpr (NA > 0) {
    if (na != NA)
      return LaunchQ8RegWTail<TMW, TN, NW, XH, Conv, W16, Two, NA - 1>(s, g,
                                                                       na);
    GemmArgs a = g;
    a.panel = 1;
    GemmQ8RegWKernel<TMW, TN, NW, NA, false, XH, Conv, W16, Two>
        <<<Blocks(g.n, NW * 16 * TN), NW * kWave, 0, s>>>(a);
  }
}

/// Whole token tiles in one launch (all fragments live), a partial last tile
/// in a second launch with only its live fragments: the same per-output
/// arithmetic, so the split changes no value.
template<int TMW, int TN, int NW, bool XH = false, bool Conv = false,
         bool W16 = false, bool Two = false>
void LaunchQ8RegWX(hipStream_t s, const GemmArgs& g) {
  constexpr int kBm = 16 * TMW, kBn = NW * 16 * TN;
  const int full = g.rows / kBm, rem = g.rows % kBm;
  if (full > 0) {
    GemmArgs a = g;
    a.rows = full * kBm;
    a.panel = PanelTiles(a, kBm);
    // Long K: one block per WGP.
    if (OneBlockPerWgp(g.k, full * Blocks(g.n, kBn)))
      GemmQ8RegWKernel<TMW, TN, NW, TMW, true, XH, Conv, W16, Two>
          <<<full * Blocks(g.n, kBn), NW * kWave, 0, s>>>(a);
    else
      GemmQ8RegWKernel<TMW, TN, NW, TMW, false, XH, Conv, W16, Two>
          <<<full * Blocks(g.n, kBn), NW * kWave, 0, s>>>(a);
  }
  if (rem > 0) {
    GemmArgs a = g;
    const std::size_t off = static_cast<std::size_t>(full) * kBm;
    if constexpr (XH)
      a.x = reinterpret_cast<const float*>(
          reinterpret_cast<const _Float16*>(g.x) + off * g.ldx);
    else
      a.x += off * g.ldx;
    if (a.x2 != nullptr)
      a.x2 += off * g.ldx2;
    a.y += off * g.ldy;
    if (a.cout != nullptr)
      a.cout += off * g.cch;
    a.row0 += static_cast<int>(off);
    a.rows = rem;
    LaunchQ8RegWTail<TMW, TN, NW, XH, Conv, W16, Two>(s, a, Blocks(rem, 16));
  }
}

template<int TMW, int TN, int NW>
void LaunchQ8RegW(hipStream_t s, const GemmArgs& g) {
  if (g.xh)
    LaunchQ8RegWX<TMW, TN, NW, true>(s, g);
  else
    LaunchQ8RegWX<TMW, TN, NW, false>(s, g);
}

template<bool XH, int NA = 8>
void LaunchQ8W16Tail(hipStream_t s, const GemmArgs& g, int na) {
  if constexpr (NA > 0) {
    if (na != NA)
      return LaunchQ8W16Tail<XH, NA - 1>(s, g, na);
    GemmArgs a = g;
    a.panel = 1;
    GemmQ8W16Kernel<NA, XH><<<Blocks(g.n, 256), 256, 0, s>>>(a);
  }
}

template<bool XH>
void LaunchQ8W16X(hipStream_t s, const GemmArgs& g) {
  constexpr int kBm = 128, kBn = 256;
  const int full = g.rows / kBm, rem = g.rows % kBm;
  if (full > 0) {
    GemmArgs a = g;
    a.rows = full * kBm;
    a.panel = PanelTiles(a, kBm);
    GemmQ8W16Kernel<8, XH><<<full * Blocks(g.n, kBn), 256, 0, s>>>(a);
  }
  if (rem > 0) {
    GemmArgs a = g;
    const std::size_t off = static_cast<std::size_t>(full) * kBm;
    if constexpr (XH)
      a.x = reinterpret_cast<const float*>(
          reinterpret_cast<const _Float16*>(g.x) + off * g.ldx);
    else
      a.x += off * g.ldx;
    a.y += off * g.ldy;
    a.row0 += static_cast<int>(off);
    a.rows = rem;
    LaunchQ8W16Tail<XH>(s, a, Blocks(rem, 16));
  }
}

void LaunchQ8W16(hipStream_t s, const GemmArgs& g) {
  if (g_w16_tile == 1) {
    if (g.xh)
      LaunchQ8W16X<true>(s, g);
    else
      LaunchQ8W16X<false>(s, g);
  } else if (g.xh)
    LaunchQ8RegWX<8, 1, 16, true, false, true>(s, g);
  else
    LaunchQ8RegWX<8, 1, 16, false, false, true>(s, g);
}

/// kF16: the Reg-W kernel (another tile would give the same values; 128 x
/// 256 measured best at 2048 rows).
template<bool Split>
void DispatchQ8(hipStream_t s, const GemmArgs& g) {
  if constexpr (Split)
    LaunchQ8<true, 2, 2, 2, 32, 8>(s, g);
  else
    LaunchQ8RegW<8, 1, 16>(s, g);  // 128 tokens x 256 rows, 16 waves
}

// MoE up (n 4096, k 768): tiles of up to 32 tokens (16 with the hi / lo
// split), the whole K staged once per unit of 2048 rows, waves of 2 x 16
// rows, slots of 2 blocks, 4 slots in flight. Down (n 768, k 4096), units of
// 128 rows (a tile's 6 units share its h rows in L2): kF16 tiles of 64
// tokens (from the F16 bucket-order h), waves of 16 rows, slots of 4 blocks,
// K segments of 128; kF16x2 tiles of 16 tokens, slots of a whole 128-byte
// line per row, K segments of 256. The grouping uses the tile of the call.
template<bool Split>
constexpr int kMoeUpTm = Split ? 1 : 2;
template<bool Split>
constexpr int kMoeDownTm = Split ? 1 : 4;
template<bool Split, bool Up>
constexpr int kMoeBm = 16 * (Up ? kMoeUpTm<Split> : kMoeDownTm<Split>);
constexpr int kMoeMaxTiles = kGroupTokens * kUsed / 16 + kExperts;

// ---- attention -------------------------------------------------------------

constexpr int kHeads = 16, kHeadDim = 256;
constexpr int kKeyBlock = 64;            // keys per online-softmax step
constexpr int kQStride = kHeadDim + 8;   // halves
constexpr int kVStride = kKeyBlock + 8;  // halves (16-byte rows)
constexpr int kPStride = kKeyBlock + 8;

struct AttnLds {
  _Float16 qh[kHeads][kQStride], ql[kHeads][kQStride];
  _Float16 vt[kHeadDim][kVStride];  // V block transposed: [dim][key]
  union {
    float s[2][kHeads][kKeyBlock];  // score halves (dims 0..127, 128..255)
    struct {
      _Float16 ph[kHeads][kPStride], pl[kHeads][kPStride];
    } p;
  } u;
  float corr[kHeads];
  float l[kHeads];
};
static_assert(sizeof(AttnLds) <= 65536, "LDS");

/// One query token per block of 8 waves; its 16 heads are the M rows of
/// every WMMA (one shared K/V head). Keys are taken in blocks of 64 by their
/// index j in the token's key list (key j itself when dense), so the blocks,
/// and all arithmetic, depend only on the token's own keys. Per block:
///   S = Q K^T: wave (kt, dh) multiplies key tile kt (16 keys) over dims
///     dh*128..+128, Q as F16 hi + lo (exact K; lo scaled by 2^11 into its
///     own accumulator, S_dh = hi + lo / 2048); S = (S_0 + S_1) / 16;
///   online softmax per head: m' = max(m, max_j s_j), c = exp(m - m'),
///     p_j = exp(s_j - m'), l = l c + sum_j p_j (fixed butterfly);
///   O = O c + P V: wave w owns dims 32w..32w+32, P as F16 hi + lo (exact V)
///     over the 64 keys in ascending order, the lo products (lo scaled by
///     2^11) in a second accumulator.
/// out = (O_hi + O_lo / 2048) / l.
template<bool Split>
__global__ __launch_bounds__(256) void AttentionPrefillKernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, float* __restrict__ out,
    int ldo) {
  __shared__ __attribute__((aligned(16))) AttnLds L;
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int n = sel != nullptr ? count[t] : pos0 + t + 1;
  const std::int32_t* ids =
      sel != nullptr ? sel + static_cast<std::size_t>(t) * sel_ld : nullptr;
  const auto key_of = [&](int j) {
    j = min(j, n - 1);  // padding keys: valid rows, weight 0
    return ids != nullptr ? ids[j] : j;
  };
  const auto kh = reinterpret_cast<const _Float16*>(kc);
  const auto vh = reinterpret_cast<const _Float16*>(vc);

  {  // Q hi / lo
    const float* qr = q + static_cast<std::size_t>(t) * ldq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int f = tid + i * 256;  // float4 index
      const int h = f / (kHeadDim / 4), d = (f % (kHeadDim / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(qr + h * kHeadDim + d);
      const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const _Float16 x = static_cast<_Float16>(a[c]);
        L.qh[h][d + c] = x;
        if constexpr (Split)
          L.ql[h][d + c] =
              static_cast<_Float16>((a[c] - static_cast<float>(x)) * 2048.0f);
      }
    }
  }

  // Softmax role: head sh, keys 4 sk..4 sk+4 of the block.
  const int sh = tid / 16, sk = tid % 16;
  float m_run = -INFINITY, l_run = 0.0f;
  // S role.
  const int kt = wave & 3, dh = wave >> 2;
  // PV role: dim tiles 2 wave, 2 wave + 1.
  // O = o + ol / 2048: P's low halves are scaled by 2^11 into their own
  // accumulator (unscaled they would be F16 subnormals for small p).
  v8f o[2] = {v8f{0, 0, 0, 0, 0, 0, 0, 0}, v8f{0, 0, 0, 0, 0, 0, 0, 0}};
  v8f ol[2] = {o[0], o[1]};
  const v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  const int nb = (n + kKeyBlock - 1) / kKeyBlock;
  LdsBarrier();

  for (int b = 0; b < nb; ++b) {
    const int j0 = b * kKeyBlock;
    // V block loads: items (key pair, 16-dim chunk), two per thread.
    uint4 va[2][2][2];
    int vkp[2], vdc[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int item = tid + it * 256;
      vkp[it] = item % (kKeyBlock / 2);
      vdc[it] = item / (kKeyBlock / 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint4* src = reinterpret_cast<const uint4*>(
            vh +
            static_cast<std::size_t>(key_of(j0 + 2 * vkp[it] + r)) * kHeadDim +
            vdc[it] * 16);
        va[it][r][0] = src[0];
        va[it][r][1] = src[1];
      }
    }
    // S partial of key tile kt over dims dh*128..+128.
    {
      const _Float16* kr =
          kh + static_cast<std::size_t>(key_of(j0 + kt * 16 + ln)) * kHeadDim +
          dh * 128;
      v16h kb[8];
#pragma unroll
      for (int st = 0; st < 8; ++st)
        kb[st] = *reinterpret_cast<const v16h_a16*>(kr + st * 16);
      v8f acc = zero, accl = zero;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int d = dh * 128 + st * 16;
        const v16h a = *reinterpret_cast<const v16h_a16*>(&L.qh[ln][d]);
        acc = Wmma(a, kb[st], acc);
        if constexpr (Split) {
          const v16h al = *reinterpret_cast<const v16h_a16*>(&L.ql[ln][d]);
          accl = Wmma(al, kb[st], accl);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        L.u.s[dh][2 * e + hi][kt * 16 + ln] =
            Split ? acc[e] + accl[e] * (1.0f / 2048.0f) : acc[e];
    }
    // V^T store (the previous block's PV finished at the last barrier).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const v16h v0 = __builtin_bit_cast(
          v16h, (v8u{va[it][0][0].x, va[it][0][0].y, va[it][0][0].z,
                     va[it][0][0].w, va[it][0][1].x, va[it][0][1].y,
                     va[it][0][1].z, va[it][0][1].w}));
      const v16h v1 = __builtin_bit_cast(
          v16h, (v8u{va[it][1][0].x, va[it][1][0].y, va[it][1][0].z,
                     va[it][1][0].w, va[it][1][1].x, va[it][1][1].y,
                     va[it][1][1].z, va[it][1][1].w}));
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        *reinterpret_cast<h2*>(&L.vt[vdc[it] * 16 + i][2 * vkp[it]]) =
            h2{v0[i], v1[i]};
      }
    }
    LdsBarrier();
    // Online softmax.
    float sv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int kk = sk * 4 + c;
      const float v = (L.u.s[0][sh][kk] + L.u.s[1][sh][kk]) * (1.0f / 16.0f);
      sv[c] = j0 + kk < n ? v : -INFINITY;
    }
    float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bm = fmaxf(bm, __shfl_xor(bm, x, kWave));
    const float m_new = fmaxf(m_run, bm);
    const float corr = expf(m_run - m_new);
    float pv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      pv[c] = expf(sv[c] - m_new);
    float bs = ((pv[0] + pv[1]) + pv[2]) + pv[3];
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bs = bs + __shfl_xor(bs, x, kWave);
    l_run = l_run * corr + bs;
    m_run = m_new;
    LdsBarrier();  // scores read: P overwrites them
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const _Float16 x = static_cast<_Float16>(pv[c]);
      L.u.p.ph[sh][sk * 4 + c] = x;
      if constexpr (Split)
        L.u.p.pl[sh][sk * 4 + c] =
            static_cast<_Float16>((pv[c] - static_cast<float>(x)) * 2048.0f);
    }
    if (sk == 0)
      L.corr[sh] = corr;
    LdsBarrier();
    // O = O c + P V.
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = L.corr[2 * e + hi];
        o[jt][e] = o[jt][e] * c;
        if constexpr (Split)
          ol[jt][e] = ol[jt][e] * c;
      }
    }
#pragma unroll
    for (int ks = 0; ks < kKeyBlock / 16; ++ks) {
      const v16h a = *reinterpret_cast<const v16h_a16*>(&L.u.p.ph[ln][ks * 16]);
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        const int d = (2 * wave + jt) * 16 + ln;
        const v16h bv = *reinterpret_cast<const v16h_a16*>(&L.vt[d][ks * 16]);
        o[jt] = Wmma(a, bv, o[jt]);
        if constexpr (Split) {
          const v16h al =
              *reinterpret_cast<const v16h_a16*>(&L.u.p.pl[ln][ks * 16]);
          ol[jt] = Wmma(al, bv, ol[jt]);
        }
      }
    }
    LdsBarrier();  // V^T and P free for the next block
  }
  if (sk == 0)
    L.l[sh] = l_run;
  LdsBarrier();
#pragma unroll
  for (int jt = 0; jt < 2; ++jt) {
    const int d = (2 * wave + jt) * 16 + ln;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = 2 * e + hi;
      const float v =
          Split ? o[jt][e] + ol[jt][e] * (1.0f / 2048.0f) : o[jt][e];
      out[static_cast<std::size_t>(t) * ldo + h * kHeadDim + d] = v / L.l[h];
    }
  }
}

struct MoeScratch {
  std::int32_t* bucket;
  int4* tiles;
  int* ntiles;
};

MoeScratch Carve(void* scratch) {
  auto* base = static_cast<std::uint8_t*>(scratch);
  MoeScratch m;
  m.tiles = reinterpret_cast<int4*>(base);
  base += sizeof(int4) * kMoeMaxTiles;
  m.bucket = reinterpret_cast<std::int32_t*>(base);
  base += sizeof(std::int32_t) * kGroupTokens * kUsed;
  m.ntiles = reinterpret_cast<int*>(base);
  return m;
}

/// Resident blocks of a persistent kernel over the whole device.
template<typename K>
int PersistentGrid(K kernel, int threads = 256) {
  int dev = 0, cus = 40, per = 1;
  (void)hipGetDevice(&dev);
  (void)hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev);
  (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, 0);
  return std::max(1, cus * std::max(1, per));
}

template<bool Split, bool Up, bool Fold = false>
void LaunchMoe(hipStream_t s, const GemmArgs& g) {
  constexpr int kTm = Up ? kMoeUpTm<Split> : kMoeDownTm<Split>;
  // Up: whole K staged per unit, 2 x 16 rows per wave. Down (kF16): 64-token
  // tiles (a 2048-token call's ~40 tokens per expert in one tile), one
  // 16-row fragment per wave, K segments of 128.
  constexpr int kTq = Up ? 2 : 1;
  constexpr int kU = Up ? 4 : 2;
  constexpr int kQb = Up ? 1 : (Split ? 4 : 2);
  constexpr bool kWhole = Up;
  constexpr int kKs = Up ? 768 : (Split ? 256 : 128);
  constexpr int kHb = Split ? kHF32 : (Up ? kHWriteF16 : kHReadF16);
  constexpr auto kernel =
      MoeStreamKernel<Split, kTm, kTq, kKs, kU, kQb, kWhole, kHb, Fold>;
  static const int grid = PersistentGrid(kernel);
  kernel<<<grid, 256, 0, s>>>(g, Up ? 2048 : 128);
}

/// kF16: one Reg-W launch per tile class, the largest tiles first.
template<bool Up, bool Fold = false, int NA = kMoeRegWNa, int Stop = 0>
void LaunchMoeRegW(hipStream_t s, const GemmArgs& g) {
  if constexpr (NA > Stop) {
    constexpr int kNw = 16, kKc = 128;
    // Down rows are 2 KiB long: whole lines per load (Pair).
    constexpr auto kernel = MoeRegWKernel<NA, Up, kNw, kKc, !Up, Fold>;
    static const int grid = PersistentGrid(kernel, kNw * kWave);
    kernel<<<grid, kNw * kWave, 0, s>>>(g);
    LaunchMoeRegW<Up, Fold, NA - 1, Stop>(s, g);
  }
}

/// kF16 Mixed: the tiles of classes 1 .. NA in one Reg-W launch.
template<bool Up, bool Fold = false, int NA = kMoeRegWNa>
void LaunchMoeRegWMixed(hipStream_t s, const GemmArgs& g) {
  constexpr int kNw = 16, kKc = 128;
  constexpr auto kernel = MoeRegWKernel<NA, Up, kNw, kKc, !Up, Fold, true>;
  static const int grid = PersistentGrid(kernel, kNw * kWave);
  kernel<<<grid, kNw * kWave, 0, s>>>(g);
}

void MoeGemm(hipStream_t s, const Mxfp4Experts& w, const float* x, int ldx,
             float* y, int ldy, int rows, int in_div, int ep,
             const MoeScratch& m, ActPrecision p) {
  GemmArgs g{};
  g.wq = w.qs;
  g.ws = w.e;
  g.n = w.n;
  g.k = w.k;
  g.x = x;
  g.ldx = ldx;
  g.y = y;
  g.ldy = ldy;
  g.rows = rows;
  g.ep = ep;
  g.bucket = m.bucket;
  g.tiles = m.tiles;
  g.ntiles = m.ntiles;
  g.in_div = in_div;
  const bool up = w.k == kLatent;  // up: n 4096, k 768; down: n 768, k 4096
  if (p == ActPrecision::kF16x2) {
    if (up)
      LaunchMoe<true, true>(s, g);
    else
      LaunchMoe<true, false>(s, g);
  } else if (g_moe_mixed == 3 && up) {
    // Class NA alone, the light classes in one launch.
    if (p == ActPrecision::kF16Fold) {
      LaunchMoeRegW<true, true, kMoeRegWNa, kMoeRegWNa - 1>(s, g);
      LaunchMoeRegWMixed<true, true, kMoeRegWNa - 1>(s, g);
    } else {
      LaunchMoeRegW<true, false, kMoeRegWNa, kMoeRegWNa - 1>(s, g);
      LaunchMoeRegWMixed<true, false, kMoeRegWNa - 1>(s, g);
    }
  } else if (g_moe_mixed == 1 || (g_moe_mixed >= 2 && !up)) {
    g.interleave = g_moe_interleave;
    if (p == ActPrecision::kF16Fold)
      up ? LaunchMoeRegWMixed<true, true>(s, g)
         : LaunchMoeRegWMixed<false, true>(s, g);
    else
      up ? LaunchMoeRegWMixed<true>(s, g) : LaunchMoeRegWMixed<false>(s, g);
  } else if (p == ActPrecision::kF16Fold) {
    if (up)
      LaunchMoeRegW<true, true>(s, g);
    else
      LaunchMoeRegW<false, true>(s, g);
  } else if (up) {
    LaunchMoeRegW<true>(s, g);
  } else {
    LaunchMoeRegW<false>(s, g);
  }
}

void Group(hipStream_t s, const std::int32_t* ids, int rows,
           const MoeScratch& m, ActPrecision p, bool up) {
  const bool regw = p != ActPrecision::kF16x2;
  const int bm = regw ? 16 * kMoeRegWNa
                 : p == ActPrecision::kF16x2
                     ? (up ? kMoeBm<true, true> : kMoeBm<true, false>)
                     : (up ? kMoeBm<false, true> : kMoeBm<false, false>);
  MoeGroupKernel<<<1, kExperts, 0, s>>>(ids, rows, bm, regw, m.bucket, m.tiles,
                                        m.ntiles);
}

}  // namespace

namespace {

/// out[0..3] = min / max E8M0 over blocks with a nonzero nibble, min / max
/// over all blocks; out[4] = the largest distance of a nonzero block outside
/// the exact window of its row's fold bias, 0 when the fold is exact. One
/// thread per block (coalesced); a workgroup reduces in LDS and issues one
/// atomic per value (atomics on the reduction only; no GEMM value uses them).
__global__ __launch_bounds__(256) void E8m0RangeKernel(
    const uint4* __restrict__ qs, const std::uint8_t* __restrict__ e,
    std::size_t blocks, int bpr, int* out) {
  // Stored negated where the reduction is a min: all five reduce by max.
  int v5[5] = {-255, 0, -255, 0, -255};
  for (std::size_t b = blockIdx.x * std::size_t{256} + threadIdx.x; b < blocks;
       b += std::size_t{256} * gridDim.x) {
    const std::size_t b0 = b - b % static_cast<unsigned>(bpr);
    const int fb = FoldRowBias(e[b0], e[b0 + 1]);
    const uint4 q = qs[b];
    // A nibble is +-0 when its 3 magnitude bits are zero.
    const bool nz = ((q.x | q.y | q.z | q.w) & 0x77777777u) != 0;
    const int v = e[b];
    v5[2] = max(v5[2], -v);
    v5[3] = max(v5[3], v);
    if (nz) {
      v5[0] = max(v5[0], -v);
      v5[1] = max(v5[1], v);
      v5[4] = max(v5[4], max(fb + (kFoldMinE - kFoldBias) - v,
                             v - (fb + (kFoldMaxE - kFoldBias))));
    }
  }
  __shared__ int red[5][256];
#pragma unroll
  for (int i = 0; i < 5; ++i)
    red[i][threadIdx.x] = v5[i];
  __syncthreads();
  for (int w = 128; w > 0; w >>= 1) {
    if (static_cast<int>(threadIdx.x) < w)
#pragma unroll
      for (int i = 0; i < 5; ++i)
        red[i][threadIdx.x] = max(red[i][threadIdx.x], red[i][threadIdx.x + w]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicMin(out + 0, -red[0][0]);
    atomicMax(out + 1, red[1][0]);
    atomicMin(out + 2, -red[2][0]);
    atomicMax(out + 3, red[3][0]);
    atomicMax(out + 4, red[4][0]);
  }
}

}  // namespace

E8m0Range Mxfp4ScaleRange(hipStream_t s, const Mxfp4Experts& w, int experts) {
  const std::size_t blocks =
      static_cast<std::size_t>(experts) * w.n * (w.k / 32);
  const int init[5] = {255, 0, 255, 0, -255};
  int host[5] = {255, 0, 255, 0, -255};
  int* dev = nullptr;
  if (hipMalloc(&dev, sizeof(init)) != hipSuccess)
    return {};
  (void)hipMemcpyAsync(dev, init, sizeof(init), hipMemcpyHostToDevice, s);
  const int bpr = w.k / 32;
  E8m0RangeKernel<<<1024, 256, 0, s>>>(reinterpret_cast<const uint4*>(w.qs),
                                       w.e, blocks, bpr, dev);
  (void)hipMemcpyAsync(host, dev, sizeof(host), hipMemcpyDeviceToHost, s);
  (void)hipStreamSynchronize(s);
  (void)hipFree(dev);
  E8m0Range r;
  r.lo = host[0];
  r.hi = host[1];
  r.lo_all = host[2];
  r.hi_all = host[3];
  r.fold_excess = host[4];
  return r;
}

void GemmQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep, ActPrecision p) {
  if (rows <= 0)
    return;
  GemmArgs g{};
  g.wq = reinterpret_cast<const std::uint8_t*>(w.qs);
  g.ws = reinterpret_cast<const std::uint8_t*>(w.d);
  g.n = w.n;
  g.k = w.k;
  g.ldq = w.ldq;
  g.x = x;
  g.ldx = ldx;
  g.y = y;
  g.ldy = ldy;
  g.rows = rows;
  g.ep = static_cast<int>(ep);
  if (p == ActPrecision::kF16x2)
    DispatchQ8<true>(s, g);
  else if (p == ActPrecision::kF16W)
    LaunchQ8W16(s, g);
  else
    DispatchQ8<false>(s, g);
}

void GemmQ8Pair(hipStream_t s, const Q8Matrix& w1, const float* x1, int ldx1,
                const Q8Matrix& w2, const float* x2, int ldx2, float* y,
                int ldy, int rows) {
  if (rows <= 0)
    return;
  GemmArgs g{};
  g.wq = reinterpret_cast<const std::uint8_t*>(w1.qs);
  g.ws = reinterpret_cast<const std::uint8_t*>(w1.d);
  g.n = w1.n;
  g.k = w1.k;
  g.ldq = w1.ldq;
  g.x = x1;
  g.ldx = ldx1;
  g.wq2 = reinterpret_cast<const std::uint8_t*>(w2.qs);
  g.ws2 = reinterpret_cast<const std::uint8_t*>(w2.d);
  g.k2 = w2.k;
  g.ldq2 = w2.ldq;
  g.x2 = x2;
  g.ldx2 = ldx2;
  g.y = y;
  g.ldy = ldy;
  g.rows = rows;
  g.ep = static_cast<int>(Epilogue::kStore);
  LaunchQ8RegWX<8, 1, 16, false, false, false, true>(s, g);
}

void GemmQ8GdpConv(hipStream_t s, const Q8Matrix& w, const float* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap) {
  if (rows <= 0)
    return;
  const bool caps = cap != nullptr && cap->n > 0;
  GemmArgs g{};
  g.wq = reinterpret_cast<const std::uint8_t*>(w.qs);
  g.ws = reinterpret_cast<const std::uint8_t*>(w.d);
  g.n = w.n;
  g.k = w.k;
  g.ldq = w.ldq;
  g.x = x;
  g.ldx = ldx;
  g.y = proj;
  g.ldy = ldp;
  g.rows = rows;
  g.ep = static_cast<int>(Epilogue::kStore);
  g.cw = conv_w;
  g.cout = conv_out;
  g.cch = channels;
  g.cnorm = norm_channels;
  if (caps) {
    g.ncap = cap->n;
    for (int i = 0; i < cap->n; ++i)
      g.cap_rows[i] = cap->rows[i];
  }
  LaunchQ8RegWX<8, 1, 16, false, true>(s, g);
  GdpConvFixKernel<<<dim3(channels / 128, Blocks(rows, 128)), 128, 0, s>>>(
      proj, ldp, hist, conv_w, conv_out, channels, norm_channels, rows);
  if (caps)
    GdpConvCaptureFromKernel<<<dim3(Blocks(channels, 256), 3, cap->n), 256, 0,
                               s>>>(proj, ldp, hist, channels, *cap);
  GdpConvHistFromKernel<<<Blocks(channels, 256), 256, 0, s>>>(proj, ldp, hist,
                                                              channels, rows);
}

void GemmQ8(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
            float* y, int ldy, int rows, Epilogue ep, ActPrecision p) {
  if (rows <= 0)
    return;
  GemmArgs g{};
  g.wq = reinterpret_cast<const std::uint8_t*>(w.qs);
  g.ws = reinterpret_cast<const std::uint8_t*>(w.d);
  g.n = w.n;
  g.k = w.k;
  g.ldq = w.ldq;
  g.x = reinterpret_cast<const float*>(x);
  g.xh = 1;
  g.ldx = ldx;
  g.y = y;
  g.ldy = ldy;
  g.rows = rows;
  g.ep = static_cast<int>(ep);
  if (p == ActPrecision::kF16W)
    LaunchQ8W16(s, g);
  else
    DispatchQ8<false>(s, g);
}

std::size_t MoeGemmScratchBytes() {
  return sizeof(int4) * kMoeMaxTiles +
         sizeof(std::int32_t) * kGroupTokens * kUsed + 256;
}

void MoeUpGemm(hipStream_t s, const Mxfp4Experts& up, const float* latent,
               const std::int32_t* ids, float* h, int rows, void* scratch,
               ActPrecision p) {
  const MoeScratch m = Carve(scratch);
  for (int t0 = 0; t0 < rows; t0 += kGroupTokens) {
    const int n = std::min(kGroupTokens, rows - t0);
    Group(s, ids + static_cast<std::size_t>(t0) * kUsed, n, m, p, true);
    MoeGemm(s, up, latent + static_cast<std::size_t>(t0) * up.k, up.k,
            h + static_cast<std::size_t>(t0) * kUsed * up.n, up.n, n * kUsed,
            kUsed, static_cast<int>(Epilogue::kRelu2), m, p);
  }
}

void MoeDownGemm(hipStream_t s, const Mxfp4Experts& down, const float* h,
                 const std::int32_t* ids, const float* weights, float* yslot,
                 float* out, int rows, void* scratch, ActPrecision p) {
  const MoeScratch m = Carve(scratch);
  // Reg-W up and down tile alike (bm 16 kMoeRegWNa, classes): a one-pass
  // call reuses MoeUpGemm's grouping, still in the scratch.
  const bool reuse = p != ActPrecision::kF16x2 && rows <= kGroupTokens;
  for (int t0 = 0; t0 < rows; t0 += kGroupTokens) {
    const int n = std::min(kGroupTokens, rows - t0);
    if (!reuse)
      Group(s, ids + static_cast<std::size_t>(t0) * kUsed, n, m, p, false);
    MoeGemm(s, down, h + static_cast<std::size_t>(t0) * kUsed * down.k, down.k,
            yslot + static_cast<std::size_t>(t0) * kUsed * down.n, down.n,
            n * kUsed, 1, static_cast<int>(Epilogue::kStore), m, p);
  }
  MoeCombine(s, yslot, weights, out, rows);
}

void MoeCombine(hipStream_t s, const float* yslot, const float* weights,
                float* out, int rows) {
  if (rows <= 0)
    return;
  const int total = rows * kLatent;
  MoeCombineKernel<<<Blocks(total, 256), 256, 0, s>>>(yslot, weights, out,
                                                      total);
}

void AttentionPrefill(hipStream_t s, const float* q, int ldq,
                      const __half* k_cache, const __half* v_cache, int pos0,
                      int rows, const std::int32_t* sel,
                      const std::int32_t* count, int sel_ld, float* out,
                      ActPrecision p, int ldo) {
  if (rows <= 0)
    return;
  if (p == ActPrecision::kF16x2)
    AttentionPrefillKernel<true><<<rows, 256, 0, s>>>(
        q, ldq, k_cache, v_cache, pos0, sel, count, sel_ld, out, ldo);
  else
    AttentionPrefillKernel<false><<<rows, 256, 0, s>>>(
        q, ldq, k_cache, v_cache, pos0, sel, count, sel_ld, out, ldo);
}

namespace {

constexpr int kGdpHeads = 24, kGdpKey = 128, kGdpValue = 64, kGdpSteps = 3;
constexpr int kGdpQ = kGdpHeads * kGdpKey;
constexpr int kGdpK = kGdpSteps * kGdpQ;
constexpr int kGdpVOff = kGdpQ + kGdpK;
constexpr int kGdpChannels = kGdpVOff + kGdpSteps * kGdpHeads * kGdpValue;

constexpr int kRecurLanes = 8;
constexpr int kRecurKeys = kGdpKey / kRecurLanes;
constexpr int kRecurThreads = 32;
constexpr int kRecurAhead = 3;
constexpr int kRecurRowsPerBlock = kRecurThreads / kRecurLanes;

/// v + (v of lane ^ o), o = 4, 2, 1 within groups of 8: Red 0 ds_bpermute
/// (__shfl_xor), Red 1 DPP (row_xmask, a VALU operand: no LDS round trip).
/// The same adds in the same order (fp add commutes), so the same bits.
template<int Red>
__device__ __forceinline__ float RecurSum8(float v) {
  if constexpr (Red == 0) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
      v += __shfl_xor(v, o, 32);
  } else {
    v += __int_as_float(__builtin_amdgcn_update_dpp(
        0, __float_as_int(v), 0x164, 0xF, 0xF, false));  // row_xmask:4
    v += __int_as_float(__builtin_amdgcn_update_dpp(
        0, __float_as_int(v), 0x162, 0xF, 0xF, false));  // row_xmask:2
    v += __int_as_float(__builtin_amdgcn_update_dpp(
        0, __float_as_int(v), 0x161, 0xF, 0xF, false));  // row_xmask:1
  }
  return v;
}

template<int Red>
__global__ __launch_bounds__(kRecurThreads) void GdpRecurWKernel(
    float* __restrict__ state, const float* __restrict__ conv,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ out, int ldo, int rows) {
  const int h = blockIdx.x;
  const int j = blockIdx.y * kRecurRowsPerBlock + threadIdx.x / kRecurLanes;
  const int sub = threadIdx.x % kRecurLanes;
  float* st = state + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
              sub * kRecurKeys;
  float s[kRecurKeys];
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    s[i] = st[i];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  struct In {
    float k[kGdpSteps][kRecurKeys];
    float q[kRecurKeys];
    float v[kGdpSteps];
    float b[kGdpSteps];
    float g;
  };
  auto load = [&](int t, In& in) {
    const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      const float4* kr = reinterpret_cast<const float4*>(
          c + kGdpQ + (step * kGdpHeads + h) * kGdpKey + sub * kRecurKeys);
#pragma unroll
      for (int i = 0; i < kRecurKeys / 4; ++i) {
        const float4 v = kr[i];
        in.k[step][4 * i] = v.x;
        in.k[step][4 * i + 1] = v.y;
        in.k[step][4 * i + 2] = v.z;
        in.k[step][4 * i + 3] = v.w;
      }
      in.v[step] = c[kGdpVOff + (step * kGdpHeads + h) * kGdpValue + j];
      in.b[step] = beta[t * kGdpSteps * kGdpHeads + step * kGdpHeads + h];
    }
    const float4* qr =
        reinterpret_cast<const float4*>(c + h * kGdpKey + sub * kRecurKeys);
#pragma unroll
    for (int i = 0; i < kRecurKeys / 4; ++i) {
      const float4 v = qr[i];
      in.q[4 * i] = v.x;
      in.q[4 * i + 1] = v.y;
      in.q[4 * i + 2] = v.z;
      in.q[4 * i + 3] = v.w;
    }
    in.g = g[t * kGdpHeads + h];
  };
  In buf[kRecurAhead];
  if (rows <= 0)
    return;
#pragma unroll
  for (int d = 0; d < kRecurAhead; ++d)
    load(min(d, rows - 1), buf[d]);
  for (int t0 = 0; t0 < rows; t0 += kRecurAhead) {
#pragma unroll
    for (int d = 0; d < kRecurAhead; ++d) {
      const int t = t0 + d;
      if (t < rows) {
        const In& cur = buf[d];
        const float decay = expf(cur.g);
#pragma unroll
        for (int i = 0; i < kRecurKeys; ++i)
          s[i] *= decay;
#pragma unroll
        for (int step = 0; step < kGdpSteps; ++step) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            dot = fmaf(s[i], cur.k[step][i], dot);
          dot = RecurSum8<Red>(dot);
          const float delta = (cur.v[step] - dot) * cur.b[step];
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            s[i] = fmaf(cur.k[step][i], delta, s[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < kRecurKeys; ++i)
          o = fmaf(s[i], cur.q[i], o);
        o = RecurSum8<Red>(o);
        if (sub == 0)
          out[static_cast<std::size_t>(t) * ldo + h * kGdpValue + j] =
              o * qscale;
      }
      load(min(t + kRecurAhead, rows - 1), buf[d]);
    }
  }
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    st[i] = s[i];
}

/// Four lanes per value row (8 rows a wave, 192 blocks): lane u holds the
/// key chunks u and u + 4 (16 keys each) of the eight-lane kernel, so each
/// chunk's partial is the same 16-FMA chain; the xor-4 round of the sum is
/// in-lane (p_u + p_{u+4}) and xor 2, 1 are DPP quad permutes: the same adds
/// in the same order. k and q (shared by the head's rows) are staged per
/// token in an LDS ring by the whole wave, A tokens ahead in registers.
constexpr int kR4Rows = 8;  // value rows a wave
constexpr int kR4Ahead = 3;
constexpr int kR4Slot = (kGdpSteps + 1) * kGdpKey;  // k[3][128], q[128]

__global__ __launch_bounds__(32) void GdpRecur4Kernel(
    float* __restrict__ state, const float* __restrict__ conv,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ out, int ldo, int rows) {
  __shared__ __attribute__((aligned(16))) float ring[2][kR4Slot];
  const int h = blockIdx.x, lane = threadIdx.x;
  const int j = blockIdx.y * kR4Rows + lane / 4;
  const int u = lane % 4;
  float* st = state + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey;
  float s[2][16];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      s[c][i] = st[(u + 4 * c) * 16 + i];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  // Staged (k, q) of one token: lane l loads floats 16 l .. 16 l + 15 of
  // the slot (k step = l / 8, or q for l >= 24).
  using f4 = float __attribute__((ext_vector_type(4)));
  struct Stage {
    f4 x[4];
  };
  struct Small {
    float v[kGdpSteps];
    float b[kGdpSteps];
    float g;
  };
  const auto load_stage = [&](int t, Stage& sg) __attribute__((always_inline)) {
    const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
    const int step = lane / 8;
    const float* src = step < kGdpSteps
                           ? c + kGdpQ + (step * kGdpHeads + h) * kGdpKey
                           : c + h * kGdpKey;
    const f4* p = reinterpret_cast<const f4*>(src + (lane % 8) * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sg.x[i] = p[i];
  };
  const auto load_small = [&](int t, Small& sm) __attribute__((always_inline)) {
    const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      sm.v[step] = c[kGdpVOff + (step * kGdpHeads + h) * kGdpValue + j];
      sm.b[step] = beta[t * kGdpSteps * kGdpHeads + step * kGdpHeads + h];
    }
    sm.g = g[t * kGdpHeads + h];
  };
  const auto put = [&](int slot, const Stage& sg) __attribute__((always_inline)) {
    f4* d = reinterpret_cast<f4*>(&ring[slot][lane * 16]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      d[i] = sg.x[i];
  };
  if (rows <= 0)
    return;
  Stage sg0, sg1, sg2;
  Small sm0, sm1, sm2;
  const auto sg_at = [&](auto dc) -> Stage& {
    if constexpr (decltype(dc)::value == 0)
      return sg0;
    else if constexpr (decltype(dc)::value == 1)
      return sg1;
    else
      return sg2;
  };
  const auto sm_at = [&](auto dc) -> Small& {
    if constexpr (decltype(dc)::value == 0)
      return sm0;
    else if constexpr (decltype(dc)::value == 1)
      return sm1;
    else
      return sm2;
  };
  // Token 0 staged now; sg_at(dc) holds token d + 1, sm_at(dc) token d.
  {
    Stage s0;
    load_stage(0, s0);
    put(0, s0);
  }
  load_stage(min(1, rows - 1), sg0);
  load_small(0, sm0);
  load_stage(min(2, rows - 1), sg1);
  load_small(min(1, rows - 1), sm1);
  load_stage(min(3, rows - 1), sg2);
  load_small(min(2, rows - 1), sm2);
  const auto sum4 = [](float v) {
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
  };
  int t0 = 0;
  const auto token = [&](auto dc) __attribute__((always_inline)) {
    {
      constexpr int d = decltype(dc)::value;
      const int t = t0 + d;
      if (t < rows) {
        const float* sl = ring[t & 1];
        // The next token's (k, q) into the other slot (read last token).
        put((t + 1) & 1, sg_at(dc));
        const Small& cur = sm_at(dc);
        const float decay = expf(cur.g);
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int i = 0; i < 16; ++i)
            s[c][i] *= decay;
#pragma unroll
        for (int step = 0; step < kGdpSteps; ++step) {
          float k[2][16];
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
              const float4 v = *reinterpret_cast<const float4*>(
                  sl + step * kGdpKey + (u + 4 * c) * 16 + i);
              k[c][i] = v.x;
              k[c][i + 1] = v.y;
              k[c][i + 2] = v.z;
              k[c][i + 3] = v.w;
            }
          float p[2] = {0.0f, 0.0f};
#pragma unroll
          for (int i = 0; i < 16; ++i)
#pragma unroll
            for (int c = 0; c < 2; ++c)
              p[c] = fmaf(s[c][i], k[c][i], p[c]);
          const float dot = sum4(p[0] + p[1]);
          const float delta = (cur.v[step] - dot) * cur.b[step];
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i)
              s[c][i] = fmaf(k[c][i], delta, s[c][i]);
        }
        float q[2][16];
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int i = 0; i < 16; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(
                sl + kGdpSteps * kGdpKey + (u + 4 * c) * 16 + i);
            q[c][i] = v.x;
            q[c][i + 1] = v.y;
            q[c][i + 2] = v.z;
            q[c][i + 3] = v.w;
          }
        float p[2] = {0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
          for (int c = 0; c < 2; ++c)
            p[c] = fmaf(s[c][i], q[c][i], p[c]);
        const float o = sum4(p[0] + p[1]);
        if (u == 0)
          out[static_cast<std::size_t>(t) * ldo + h * kGdpValue + j] =
              o * qscale;
      }
      load_stage(min(t + 1 + kR4Ahead, rows - 1), sg_at(dc));
      load_small(min(t + kR4Ahead, rows - 1), sm_at(dc));
    }
  };
  static_assert(kR4Ahead == 3, "token unroll");
  for (; t0 < rows; t0 += kR4Ahead) {
    token(std::integral_constant<int, 0>{});
    token(std::integral_constant<int, 1>{});
    token(std::integral_constant<int, 2>{});
  }
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      st[(u + 4 * c) * 16 + i] = s[c][i];
}

}  // namespace

void GdpRecurW(hipStream_t s, int variant, float* state, const float* conv,
               const float* beta, const float* g, float* out, int rows,
               int ldo) {
  if (rows <= 0)
    return;
  const dim3 grid(kGdpHeads, kGdpValue / kRecurRowsPerBlock);
  if (variant >= 10)  // timing probe: only (variant - 10) of 24 heads
    GdpRecurWKernel<0><<<dim3(variant - 10, grid.y), kRecurThreads, 0, s>>>(
        state, conv, beta, g, out, ldo, rows);
  else if (variant == 2)
    GdpRecur4Kernel<<<dim3(kGdpHeads, kGdpValue / kR4Rows), 32, 0, s>>>(
        state, conv, beta, g, out, ldo, rows);
  else if (variant == 1)
    GdpRecurWKernel<1>
        <<<grid, kRecurThreads, 0, s>>>(state, conv, beta, g, out, ldo, rows);
  else
    GdpRecurWKernel<0>
        <<<grid, kRecurThreads, 0, s>>>(state, conv, beta, g, out, ldo, rows);
}

}  // namespace gufo::models::nemochonk::hipkw
