// NemoChonk prefill GEMMs (see nemochonk_prefill.hpp). Compiled without
// -ffast-math and with contraction off: the only fused operations are the
// explicit fmaf calls, so every tile variant issues the same arithmetic per
// output element.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mxfp4_raw.hpp"

#pragma clang fp contract(off)

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;
constexpr int kExperts = 512, kUsed = 10, kLatent = 768;
constexpr float kFoldUnscale = 1.0f / 512.0f;  // 2^(128 - kFoldBias)
static_assert(kFoldBias == 119, "kFoldUnscale");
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
  const uint2* we2;        // optional 2-bit delta-packed E8M0 [e][n] (k == 768)
  // Streamed MoE experts: device [e] addresses in their GGUF layout
  // (nemochonk_mxfp4_raw.hpp); wq, ws and we2 are then unused.
  const void* const* wtable;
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
  // Stores from the tile's uniform row-0 bases with 32-bit lane offsets
  // (scalar-base stores, no 64-bit address math per element).
  float* const ybase = g.y + static_cast<std::size_t>(t0) * g.ldy;
  float* const obase = g.cout + static_cast<std::size_t>(t0) * g.cch;
  const auto yat = [&](int tl) -> float& {
    return ybase[static_cast<unsigned>(tl * g.ldy + col)];
  };
  const auto oat = [&](int tl) -> float& {
    return obase[static_cast<unsigned>(tl * g.cch + col)];
  };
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
      yat(tl) = acc[q / 8][0][q % 8];
  });
  // Row 2 q + hi from rows 2 q + hi - 1..3 (all lanes run every swap; rows
  // 0..2 come out unused).
  // Rows in kChains interleaved chains: each row's inputs pass an opaque
  // step that depends on the result kChains rows back, so the swaps of all
  // rows are not hoisted together (registers), while kChains rows' latency
  // overlaps (one chain of 8 NA rows serialized the epilogue).
  constexpr int kChains = 4;
  float chain[kChains] = {};
  const auto conv = [&](auto qc) -> float {
    constexpr int q = decltype(qc)::value;
    constexpr int q1 = q > 0 ? q - 1 : 0, q2 = q > 1 ? q - 2 : 0;
    float x0 = acc[q / 8][0][q % 8];
    float own1 = acc[q1 / 8][0][q1 % 8];
    float own2 = acc[q2 / 8][0][q2 % 8];
    asm volatile(""
                 : "+v"(x0), "+v"(own1), "+v"(own2)
                 : "v"(chain[q % kChains]));
    const float p0 = swap(x0), p1 = swap(own1), p2 = swap(own2);
    const float x1 = hi ? p0 : p1;  // row t - 1
    const float x2 = own1;          // row t - 2
    const float x3 = hi ? p1 : p2;  // row t - 3
    const float v = Silu(ConvTaps(x3, x2, x1, x0, cw));
    chain[q % kChains] = v;
    return v;
  };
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
    // Each (row, 128-channel group) scale once a block (thread i: row i / 2,
    // group i % 2), not once per wave: the same sum order and expression.
    float* scl = red + kBm * NW;
    static_assert(2 * kBm <= NW * kWave, "one scale a thread");
    {
      const int i = threadIdx.x;
      if (i < 2 * kBm) {
        const float* rp = red + (i / 2) * NW + (i % 2) * 8;
        float ss = rp[0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
          ss = ss + rp[w];
        scl[i] = 1.0f / sqrtf(ss / 128 + 1e-6f / 128);
      }
    }
    LdsBarrier();
    const float inv = 1.0f / sqrtf(static_cast<float>(128));
    const int grp = wave / 8;
    each([&](auto qc) {
      constexpr int q = decltype(qc)::value;
      const int tl = 2 * q + hi;
      const float v = acc[q / 8][0][q % 8];
      if (tl >= 3 && tl < count) {
        const float scale = scl[tl * 2 + grp];
        oat(tl) = (v * scale) * inv;
      }
    });
  } else {
    each([&](auto qc) {
      constexpr int q = decltype(qc)::value;
      const int tl = 2 * q + hi;
      const float v = conv(qc);
      if (tl >= 3 && tl < count)
        oat(tl) = v;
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
         bool Conv = false, bool YH = false>
__global__ __launch_bounds__(NW* kWave) void GemmQ8RegWKernel(GemmArgs g) {
  // YH: y holds F16 (ldy halves), each value stored once rounded (kStore).
  static_assert(!(YH && Conv), "F16 output: plain epilogue");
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
  const int kb = g.k / 32, nc = g.k / kKc;

  // 32-bit offsets from the uniform bases (fewer address registers).
  unsigned xs[kPf];
  int aofs[kPf];
#pragma unroll
  for (int p = 0; p < kPf; ++p) {
    const int f = tid + p * kThreads;
    const int lr = f / (kKc / 4), c4 = f % (kKc / 4);
    xs[p] = static_cast<unsigned>(t0 + min(lr, count - 1)) * g.ldx + c4 * 4;
    aofs[p] = lr * kStride + c4 * 4;
  }
  unsigned wr[TN], sr[TN];
#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const unsigned row = min(r0 + (wave * TN + j) * 16 + ln, g.n - 1);
    wr[j] = row * g.ldq;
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
      const uint4* q = reinterpret_cast<const uint4*>(g.wq + wr[j] + b * 32);
      w.q[j][0] = q[0];
      w.q[j][1] = q[1];
      w.s[j] = reinterpret_cast<const unsigned short*>(g.ws)[sr[j] + b];
    }
  };
  std::conditional_t<XH, v4h, float4> av[kPf];
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      if constexpr (XH)
        av[p] = *reinterpret_cast<const v4h*>(
            reinterpret_cast<const _Float16*>(g.x) + xs[p] + c * kKc);
      else
        av[p] = *reinterpret_cast<const float4*>(g.x + xs[p] + c * kKc);
    }
  };
  const auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      v4h h;
      if constexpr (XH)
        h = av[p];
      else
        h = v4h{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
                static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
      *reinterpret_cast<v4h*>(&lds[buf][aofs[p]]) = h;
    }
  };

  v8f acc[NA][TN];
#pragma unroll
  for (int m = 0; m < NA; ++m)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[m][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};


  // One 32-value block: t = WMMA(a0, b0); t = WMMA(a1, b1, t);
  // acc = fma(scale, t, acc), for every token fragment.
  const auto block = [&](int buf, int kk, const WB& w) {
    Frag b0[TN], b1[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const _Float16 d = static_cast<_Float16>(__ushort_as_half(w.s[j]));
      const v16h dv = {d, d, d, d, d, d, d, d, d, d, d, d, d, d, d, d};
      b0[j].v = Q8ToHalf(w.q[j][0]) * dv;
      b1[j].v = Q8ToHalf(w.q[j][1]) * dv;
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
#pragma unroll
        for (int u = 0; u < kG; ++u)
          acc[m0 + u][j] = Wmma(a0[u].v, b0[j].v, acc[m0 + u][j]);
#pragma unroll
        for (int u = 0; u < kG; ++u)
          acc[m0 + u][j] = Wmma(a1[u].v, b1[j].v, acc[m0 + u][j]);
      }
    }
  };

  // kAdd: touch every 128-byte line of the output tile now, so the old
  // values are cache resident by the epilogue (each output's load there
  // otherwise waits on DRAM once y outgrows the MALL).
  constexpr int kLines = kBm * (kBn / 32);  // 32 floats per line
  constexpr int kPref = (kLines + kThreads - 1) / kThreads;
  float pref[kPref] = {};
  if (g.ep == static_cast<int>(Epilogue::kAdd)) {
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
        const float v = acc[m][j][e];
        if constexpr (YH) {
          reinterpret_cast<_Float16*>(
              g.y)[static_cast<std::size_t>(t0 + tl) * g.ldy + col] =
              static_cast<_Float16>(
                  g.ep == static_cast<int>(Epilogue::kRelu2) ? Relu2(v) : v);
          continue;
        }
        float* out = g.y + static_cast<std::size_t>(t0 + tl) * g.ldy + col;
        if (g.ep == static_cast<int>(Epilogue::kAdd))
          *out = *out + v;
        else if (g.ep == static_cast<int>(Epilogue::kRelu2))
          *out = Relu2(v);
        else
          *out = v;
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

/// Unpack 2 or 4 consecutive E8M0 exponents starting at block `blk` (multiple
/// of 2 or 4) from a 2-bit delta-packed uint2 (k == 768, kb == 24).
template<int kCount>
__device__ inline unsigned UnpackE2(uint2 pk, int blk) {
  static_assert(kCount == 2 || kCount == 4, "kCount must be 2 or 4");
  const unsigned base = pk.x & 0xFFu;
  const unsigned d = (blk < 12) ? (pk.x >> (8 + 2 * blk))
                                : (pk.y >> (2 * (blk - 12)));
  if constexpr (kCount == 2) {
    return (base + (d & 3u)) | ((base + ((d >> 2) & 3u)) << 8);
  } else {
    const unsigned spread = (d & 3u) | ((d & 0xCu) << 6) | ((d & 0x30u) << 12) |
                            ((d & 0xC0u) << 18);
    return base * 0x01010101u + spread;
  }
}

template<bool Split, int TM, int TQ, int KS, int U, int QB, bool Whole, int HB,
         bool Fold, int NA>
__device__ __forceinline__ void MoeUnit(const GemmArgs& g,
                                        const std::uint8_t* __restrict__ wq,
                                        const std::uint8_t* __restrict__ ws,
                                        const uint2* __restrict__ we2, int row0,
                                        int rows, int start, int count,
                                        _Float16* lds) {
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
      // Within the expert's block (Mxfp4Index order): QB <= 4 blocks from
      // a multiple of QB stay inside one 4-block chunk.
      static_assert(QB <= 4 && kSlot % 2 == 0, "slot within chunks");
      const uint4* wp = reinterpret_cast<const uint4*>(
          wq + Mxfp4Index(0, r, blk + hi * QB, g.n, kb) * 16);
#pragma unroll
      for (int i = 0; i < QB; ++i)
        ring[u][q].q[i] = wp[i];
      if constexpr (kSlot == 2)
        ring[u][q].e[0] =
            we2 ? UnpackE2<2>(we2[r], blk)
                : static_cast<unsigned>(*reinterpret_cast<const unsigned short*>(
                      ws + Mxfp4Index(0, r, blk, g.n, kb)));
      else
#pragma unroll
        for (int i = 0; i < kSlot / 4; ++i)
          ring[u][q].e[i] = we2 ? UnpackE2<4>(we2[r], blk + 4 * i)
                                : *reinterpret_cast<const unsigned*>(
                                      ws + Mxfp4Index(0, r, blk + 4 * i, g.n,
                                                      kb));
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

/// Lane l (of each 16) reads lane l ^ N.
template<int N>
__device__ inline unsigned Xmask(unsigned v) {
  return static_cast<unsigned>(__builtin_amdgcn_update_dpp(
      0, static_cast<int>(v), 0x160 + N, 0xF, 0xF, false));
}
/// The lane-dependent v_perm selectors of Transpose4 (perm(a, b, sel):
/// bytes 0-3 of b, 4-7 of a), computed once per lane.
struct Transpose4Sel {
  unsigned send2, lo2, hi2, send1, lo1, hi1;
};
__device__ inline Transpose4Sel MakeTranspose4Sel(int l) {
  const bool h2 = (l & 2) != 0, h1 = (l & 1) != 0;
  // Each merge is perm(d, r, sel): r bytes 0-3, d bytes 4-7.
  return Transpose4Sel{
      h2 ? 0x05040100u : 0x07060302u, h2 ? 0x07060100u : 0x01000504u,
      h2 ? 0x07060302u : 0x03020504u, h1 ? 0x06040200u : 0x07050301u,
      h1 ? 0x07010500u : 0x01060004u, h1 ? 0x07030502u : 0x03060204u};
}
/// Word i of lane l (of each 4) is row l of a 4 x 4 byte matrix; returns
/// column l of each: butterfly exchanges of 2- and 1-byte blocks with lanes
/// l ^ 2 and l ^ 1 (the low lane of a pair keeps its low block and takes
/// the high lane's low one).
__device__ inline uint4 Transpose4(uint4 v, const Transpose4Sel& t) {
  unsigned d0 = v.x, d1 = v.y, d2 = v.z, d3 = v.w;
  {
    const unsigned r0 = Xmask<2>(__builtin_amdgcn_perm(d1, d0, t.send2));
    const unsigned r1 = Xmask<2>(__builtin_amdgcn_perm(d3, d2, t.send2));
    d0 = __builtin_amdgcn_perm(d0, r0, t.lo2);
    d1 = __builtin_amdgcn_perm(d1, r0, t.hi2);
    d2 = __builtin_amdgcn_perm(d2, r1, t.lo2);
    d3 = __builtin_amdgcn_perm(d3, r1, t.hi2);
  }
  {
    const unsigned r0 = Xmask<1>(__builtin_amdgcn_perm(d1, d0, t.send1));
    const unsigned r1 = Xmask<1>(__builtin_amdgcn_perm(d3, d2, t.send1));
    d0 = __builtin_amdgcn_perm(d0, r0, t.lo1);
    d1 = __builtin_amdgcn_perm(d1, r0, t.hi1);
    d2 = __builtin_amdgcn_perm(d2, r1, t.lo1);
    d3 = __builtin_amdgcn_perm(d3, r1, t.hi1);
  }
  return uint4{d0, d1, d2, d3};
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
         bool Mixed = false, bool XH = false, bool E2 = false, bool Raw = false>
__global__ __launch_bounds__(NW* kWave) void MoeRegWKernel(GemmArgs g) {
  // Raw: streamed experts (g.wtable), read in their GGUF layout.
  static_assert(!Raw || (!Pair && !E2 && !Fold && KC == 128),
                "streamed experts: unpaired 4-block chunks, own exponents");
  // XH: up's latent already F16 (the values staging rounds F32 to).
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
  const Transpose4Sel tsel = MakeTranspose4Sel(ln);
  // Mixed: every tile (up to NA fragments each, any class) in one launch;
  // fragment pairs past a tile's count are skipped (wave-uniform branches),
  // so each output's arithmetic is its class kernel's.
  const int t_begin = Mixed ? 0 : g.ntiles[NA];
  const int t_end = Mixed ? g.ntiles[0] : g.ntiles[NA + 1];
  const int units = (t_end - t_begin) * parts;
  if (static_cast<int>(blockIdx.x) >= units)
    return;

  struct Unit {
    int start, count, col;  // col: this lane's row within the expert
    unsigned row;           // its row of all experts' weights
  };
  const auto unit_of = [&](int u) {
    u = min(u, units - 1);  // past the end: a valid unit (loads unused)
    const int4 td = g.tiles[t_begin + u / parts];
    const int col = (u % parts) * kUnitRows + wave * 16 + ln;
    return Unit{td.y, td.z, col, static_cast<unsigned>(td.x * g.n + col)};
  };
  // Chunk c of a row: its kCb blocks and their exponents.
  // `row` counts the rows of all experts (Mxfp4Index order).
  const auto at = [&](unsigned row, int c) {
    const unsigned e = row / g.n;
    return static_cast<unsigned>(
        Mxfp4Index(e, row - e * g.n, c * kCb, g.n, kb));
  };
  // Down (Pair) experts are paired (Mxfp4PairIndex): a block's 16 bytes
  // and a chunk's exponents are gathered byte by byte from their planes
  // (the 16 lanes of a half-wave read 16 contiguous bytes of each).
  const auto wq_at = [&](unsigned row, int c) {
    return reinterpret_cast<const uint4*>(g.wq) + at(row, c);
  };
  // Raw: chunk c of `row` (its expert from the table).
  const auto raw_at = [&](unsigned row, int c) {
    const unsigned e = row / g.n;
    return RawMxfp4Chunk(static_cast<const std::uint8_t*>(g.wtable[e]),
                         static_cast<int>(row - e * g.n), c, kb);
  };
  const auto q_at = [&](unsigned row, int c, int bb) {
    if constexpr (Raw) {
      return RawMxfp4Q(raw_at(row, c), bb);
    } else if constexpr (Pair) {
      // Lane ln = 4 q + a loads word i of pair plane 4 i + a for rows
      // 4 q .. 4 q + 3 of its 16; each quad transposes its 4 x 4 bytes
      // when the block is used (Transpose4), so the load stays a chunk
      // ahead.
      const unsigned e = row / g.n, r = row - e * g.n - ln + 4 * (ln >> 2);
      const std::uint8_t* p =
          g.wq + Mxfp4PairIndex(e, r, c * kCb + bb, ln & 3, g.n, kb);
      unsigned w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w[i] = *reinterpret_cast<const unsigned*>(p + 4 * i * g.n);
      return uint4{w[0], w[1], w[2], w[3]};
    } else
      return wq_at(row, c)[bb];
  };
  const auto ex_at = [&](unsigned row, int c) {
    if constexpr (Raw) {
      return RawMxfp4E(raw_at(row, c));
    } else if constexpr (Pair) {
      static_assert(!Pair || kCb == 4, "paired chunks of 4 blocks");
      const unsigned e = row / g.n, r = row - e * g.n;
      return *reinterpret_cast<const unsigned*>(
          g.ws + Mxfp4PairScale(e, r, c * kCb, g.n, kb));
    } else if constexpr (E2) {
      return UnpackE2<kCb>(g.we2[row], c * kCb);
    } else {
      const std::uint8_t* p = g.ws + at(row, c);
      if constexpr (kCb == 4)
        return *reinterpret_cast<const unsigned*>(p);
      else
        return static_cast<unsigned>(
            *reinterpret_cast<const unsigned short*>(p));
    }
  };
  // One slot (a chunk's 4 blocks and their exponents) prefetched a whole
  // chunk ahead: each block's registers are reloaded with the same block of
  // the next chunk as soon as they are copied out (next unit's chunk 0 after
  // the last chunk).
  struct Slot {
    uint4 q[kCb];
    unsigned e;
  };

  constexpr bool kXf32 = Up && !XH;  // x in F32, rounded at staging
  using Elem = std::conditional_t<kXf32, float4, v4h>;
  int src[Up ? kPf : 1];
  int cur_start = 0, cur_count = 0;
  Elem av[kPf];
  const auto set_src = [&](const Unit& un) {
    if constexpr (Up) {
#pragma unroll
      for (int p = 0; p < kPf; ++p) {
        const int i =
            un.start + min((tid + p * kThreads) / (kKc / 4), un.count - 1);
        // (32-bit offsets below: rows * ldx < 2^31)
        src[p] = g.bucket[i] / g.in_div;
      }
    } else {
      cur_start = un.start;
      cur_count = un.count;
    }
  };
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      const int row_idx =
          Up ? src[p]
             : cur_start + min((tid + p * kThreads) / (kKc / 4), cur_count - 1);
      const unsigned at = static_cast<unsigned>(row_idx * g.ldx) +
                          ((tid + p * kThreads) % (kKc / 4)) * 4 + c * kKc;
      if constexpr (kXf32)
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
      if constexpr (kXf32)
        h = v4h{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
                static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
      else
        h = av[p];
      *reinterpret_cast<v4h*>(
          &lds[buf][(f / (kKc / 4)) * kStride + (f % (kKc / 4)) * 4]) = h;
    }
  };

  v8f zero = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  if constexpr (!Fold)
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

  // Fold: weights pre-scaled by 2^(e - fb) (FoldTablesBias, fb the row's bias),
  // accumulated straight into acc in F32 (exact bit-for-bit match to block2,
  // but keeping only one 32-value block of A/B fragments live at a time to
  // cut VGPR pressure and double WGP occupancy on MoE Down).
  int fb = kFoldBias;
  const auto block_fold = [&](int buf, int bb, uint4 q, unsigned ex) {
    int aofs = (ln * kStride + bb * 32) * 2;
#pragma unroll
    for (int m = 0; m < NA; ++m)
      asm volatile("" : "+v"(acc[m].v));
    asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(aofs));
    const uint2 t = FoldTablesBias((ex >> (8 * bb)) & 0xFFu, fb);
    if constexpr ((Pair && NA == 6) || (Up && NA == 4)) {
      Frag b0;
      b0.v = Fp4ToHalfFold(q, 0, t);
#pragma unroll
      for (int m = 0; m < NA; ++m) {
        if (Mixed && m >= nf)
          break;
        const _Float16* ap = reinterpret_cast<const _Float16*>(
            reinterpret_cast<const char*>(&lds[buf][m * 16 * kStride]) + aofs);
        const Frag a0 = {*reinterpret_cast<const v16h_a16*>(ap)};
        acc[m].v = Wmma(a0.v, b0.v, acc[m].v);
      }
#pragma unroll
      for (int m = 0; m < NA; ++m)
        asm volatile("" : "+v"(acc[m].v));
      Frag b1;
      b1.v = Fp4ToHalfFold(q, 4, t);
#pragma unroll
      for (int m = 0; m < NA; ++m) {
        if (Mixed && m >= nf)
          break;
        const _Float16* ap = reinterpret_cast<const _Float16*>(
            reinterpret_cast<const char*>(&lds[buf][m * 16 * kStride]) + aofs);
        const Frag a1 = {*reinterpret_cast<const v16h_a16*>(ap + 16)};
        acc[m].v = Wmma(a1.v, b1.v, acc[m].v);
      }
      return;
    }
    Frag b0, b1;
    b0.v = Fp4ToHalfFold(q, 0, t);
    b1.v = Fp4ToHalfFold(q, 4, t);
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
#pragma unroll
      for (int u = 0; u < kG; ++u)
        acc[m0 + u].v = Wmma(a0[u].v, b0.v, acc[m0 + u].v);
#pragma unroll
      for (int u = 0; u < kG; ++u)
        acc[m0 + u].v = Wmma(a1[u].v, b1.v, acc[m0 + u].v);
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
#pragma unroll
    for (int i = 0; i < kCb; ++i)
      sl.q[i] = q_at(cur.row, c0, i);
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
#pragma unroll
          for (int bb = 0; bb < kCb; ++bb) {
            const uint4 own = Transpose4(sl.q[bb], tsel), oth = swap4(own);
            if constexpr (Fold)
              block_fold(0, bb, hi == 0 ? own : oth, ex);
            else
              block(0, bb, hi == 0 ? own : oth, ex);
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
          const unsigned eo = swap(sl.e);
          const unsigned ex = hi == 1 ? sl.e : eo;
          sl.e = ex_at(nrow, nch);
#pragma unroll
          for (int bb = 0; bb < kCb; ++bb) {
            const uint4 own = Transpose4(sl.q[bb], tsel), oth = swap4(own);
            sl.q[bb] = q_at(nrow, nch, bb);
            if constexpr (Fold)
              block_fold(1, bb, hi == 1 ? own : oth, ex);
            else
              block(1, bb, hi == 1 ? own : oth, ex);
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
        const unsigned ex = sl.e;
        sl.e = ex_at(nrow, nch);
#pragma unroll
        for (int bb = 0; bb < kCb; ++bb) {
          const uint4 q = sl.q[bb];
          sl.q[bb] = q_at(nrow, nch, bb);
          if constexpr (Fold)
            block_fold(c & 1, bb, q, ex);
          else
            block(c & 1, bb, q, ex);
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
    const uint2* we2 = g.we2 ? g.we2 + e * g.n : nullptr;
    const int row0 = part * rows_per_unit;
    if (TM == 1 || td.z <= 16)
      MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 1>(
          g, wq, ws, we2, row0, rows_per_unit, td.y, td.z, lds);
    else if (TM == 2 || td.z <= 32) {
      if constexpr (TM >= 2)
        MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 2>(
            g, wq, ws, we2, row0, rows_per_unit, td.y, td.z, lds);
    } else if (TM == 3 || td.z <= 48) {
      if constexpr (TM >= 3)
        MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 3>(
            g, wq, ws, we2, row0, rows_per_unit, td.y, td.z, lds);
    } else if constexpr (TM >= 4) {
      MoeUnit<Split, TM, TQ, KS, U, QB, Whole, HB, Fold, 4>(
          g, wq, ws, we2, row0, rows_per_unit, td.y, td.z, lds);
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
  (void)k;
  const auto eff = [&](int per) {
    const int slots = wgps * per;
    return static_cast<double>(blocks) /
           (static_cast<double>((blocks + slots - 1) / slots) * slots);
  };
  return eff(1) > 1.1 * eff(2);
}

template<int TMW, int TN, int NW, bool XH, bool Conv = false, bool YH = false,
         int NA = TMW>
void LaunchQ8RegWTail(hipStream_t s, const GemmArgs& g, int na) {
  if constexpr (NA > 0) {
    if (na != NA)
      return LaunchQ8RegWTail<TMW, TN, NW, XH, Conv, YH, NA - 1>(s, g, na);
    GemmArgs a = g;
    a.panel = 1;
    GemmQ8RegWKernel<TMW, TN, NW, NA, false, XH, Conv, YH>
        <<<Blocks(g.n, NW * 16 * TN), NW * kWave, 0, s>>>(a);
  }
}

/// Whole token tiles in one launch (all fragments live), a partial last tile
/// in a second launch with only its live fragments: the same per-output
/// arithmetic, so the split changes no value.
template<int TMW, int TN, int NW, bool XH = false, bool Conv = false,
         bool YH = false>
void LaunchQ8RegWX(hipStream_t s, const GemmArgs& g) {
  constexpr int kBm = 16 * TMW, kBn = NW * 16 * TN;
  const int full = g.rows / kBm, rem = g.rows % kBm;
  if (full > 0) {
    GemmArgs a = g;
    a.rows = full * kBm;
    a.panel = PanelTiles(a, kBm);
    // Long K: one block per WGP.
    if (OneBlockPerWgp(g.k, full * Blocks(g.n, kBn)))
      GemmQ8RegWKernel<TMW, TN, NW, TMW, true, XH, Conv, YH>
          <<<full * Blocks(g.n, kBn), NW * kWave, 0, s>>>(a);
    else
      GemmQ8RegWKernel<TMW, TN, NW, TMW, false, XH, Conv, YH>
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
    if constexpr (YH)
      a.y = reinterpret_cast<float*>(reinterpret_cast<_Float16*>(g.y) +
                                     off * g.ldy);
    else
      a.y += off * g.ldy;
    if (a.cout != nullptr)
      a.cout += off * g.cch;
    a.row0 += static_cast<int>(off);
    a.rows = rem;
    LaunchQ8RegWTail<TMW, TN, NW, XH, Conv, YH>(s, a, Blocks(rem, 16));
  }
}

template<int TMW, int TN, int NW>
void LaunchQ8RegW(hipStream_t s, const GemmArgs& g) {
  if (g.xh)
    LaunchQ8RegWX<TMW, TN, NW, true>(s, g);
  else
    LaunchQ8RegWX<TMW, TN, NW, false>(s, g);
}

/// kF16: 192 tokens a tile read each weight block for 1.5x the tokens; that
/// wins for long K (k >= 4096: -3..-10% on n 3072) and for n 4736 at >= 8192
/// rows (-17%), else 128 tokens (n 12288 / 18528 or k 1536 lose 2..12%).
/// F16 x: long K only (k >= 4096 on n 3072: -1..-9% against 128 tokens).
/// Every tile gives the same values (the block sequence per output is fixed).
inline bool RegW192(const GemmArgs&) { return false; }

template<bool Split>
void DispatchQ8(hipStream_t s, const GemmArgs& g) {
  if constexpr (Split)
    LaunchQ8<true, 2, 2, 2, 32, 8>(s, g);
  else if (RegW192(g) && g.xh)
    LaunchQ8RegWX<12, 1, 16, true>(s, g);
  else if (RegW192(g))
    LaunchQ8RegWX<12, 1, 16>(s, g);  // 192 tokens x 256 rows, 16 waves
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
constexpr int kKeyBlock = 64;           // keys per online-softmax step
constexpr int kQStride = kHeadDim + 8;  // halves
constexpr int kPStride = kKeyBlock + 8;

template<bool Split>
struct AttnLds;

template<>
struct AttnLds<true> {
  _Float16 qh[kHeads][kQStride], ql[kHeads][kQStride];
  _Float16 vt[kHeadDim][kKeyBlock];  // V^T [dim][key], 8-half chunk XOR-swizzled
  union {
    float s[2][kHeads][kKeyBlock];  // score halves (dims 0..127, 128..255)
    struct {
      _Float16 ph[kHeads][kPStride], pl[kHeads][kPStride];
    } p;
  } u;
  float corr[kHeads];
  float l[kHeads];
};

template<>
struct AttnLds<false> {
  _Float16 qh[kHeads][kQStride];
  union {
    float s[2][kHeads][kKeyBlock];     // score halves (dims 0..127, 128..255)
    _Float16 vt[kHeadDim][kKeyBlock];  // V^T [dim][key], 8-half XOR-swizzled
  } u;
  _Float16 ph[kHeads][kPStride];
  float corr[kHeads];
  float l[kHeads];
};

static_assert(sizeof(AttnLds<true>) <= 65536, "LDS");
static_assert(sizeof(AttnLds<false>) * 3 <= 131072, "3 blocks/WGP LDS");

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
  __shared__ __attribute__((aligned(16))) AttnLds<Split> L;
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
  // V load role: 8 consecutive lanes (vdc = lane & 7) read 128 B (64 halves)
  // contiguously from the same key pair vkp = tid >> 3 (0..31); 4 passes cover
  // all 256 dims.
  const int vdc = lane & 7;
  const int vkp = tid >> 3;  // 0..31 (wave * 4 + (lane >> 3))
  const int vc_base = vkp >> 2;  // 8-half key chunk (0..7)
  const int vsub = (vkp & 3) * 2;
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
    // Coalesced V block loads: 8 lanes read 64 contiguous halves (128 B) of
    // key 2*vkp + r across 4 chunks of 64 dims.
    const std::size_t vk0 =
        static_cast<std::size_t>(key_of(j0 + 2 * vkp + 0)) * kHeadDim;
    const std::size_t vk1 =
        static_cast<std::size_t>(key_of(j0 + 2 * vkp + 1)) * kHeadDim;
    uint4 va[4][2];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int d0 = ch * 64 + vdc * 8;
      va[ch][0] = *reinterpret_cast<const uint4*>(vh + vk0 + d0);
      va[ch][1] = *reinterpret_cast<const uint4*>(vh + vk1 + d0);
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
    LdsBarrier();  // scores read: P and (for !Split) V^T overwrite u.s
    auto& vt_arr = [&]() -> _Float16 (&)[kHeadDim][kKeyBlock] {
      if constexpr (Split)
        return L.vt;
      else
        return L.u.vt;
    }();
    auto& ph_arr = [&]() -> _Float16 (&)[kHeads][kPStride] {
      if constexpr (Split)
        return L.u.p.ph;
      else
        return L.ph;
    }();
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const _Float16 x = static_cast<_Float16>(pv[c]);
      ph_arr[sh][sk * 4 + c] = x;
      if constexpr (Split)
        L.u.p.pl[sh][sk * 4 + c] =
            static_cast<_Float16>((pv[c] - static_cast<float>(x)) * 2048.0f);
    }
    if (sk == 0)
      L.corr[sh] = corr;
    // V^T store with bank-conflict-free 8-half chunk XOR swizzle:
    // chunk c = k >> 3 stored at c ^ (d & 7) ^ ((d >> 3) & 7).
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      using v8h = _Float16 __attribute__((ext_vector_type(8)));
      using h2 = _Float16 __attribute__((ext_vector_type(2)));
      const v8h v0 = __builtin_bit_cast(v8h, va[ch][0]);
      const v8h v1 = __builtin_bit_cast(v8h, va[ch][1]);
      const int d0 = ch * 64 + vdc * 8;
      const int sw_base = vc_base ^ vdc;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int sw = sw_base ^ i;
        *reinterpret_cast<h2*>(&vt_arr[d0 + i][sw * 8 + vsub]) =
            h2{v0[i], v1[i]};
      }
    }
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
      const v16h a = *reinterpret_cast<const v16h_a16*>(&ph_arr[ln][ks * 16]);
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        const int d = (2 * wave + jt) * 16 + ln;
        const int dsw = (d & 7) ^ ((d >> 3) & 7);
        const uint4 lo =
            *reinterpret_cast<const uint4*>(&vt_arr[d][((2 * ks) ^ dsw) * 8]);
        const uint4 hi4 = *reinterpret_cast<const uint4*>(
            &vt_arr[d][((2 * ks + 1) ^ dsw) * 8]);
        const v16h bv = __builtin_bit_cast(
            v16h, (v8u{lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w}));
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
template<bool Up, bool Fold = false, bool XH = false, bool E2 = false,
         bool Raw = false, int NA = kMoeRegWNa>
void LaunchMoeRegW(hipStream_t s, const GemmArgs& g) {
  if constexpr (NA > 0) {
    constexpr int kNw = 16, kKc = 128;
    // Down rows are 2 KiB long: whole lines per load (Pair).
    constexpr auto kernel =
        MoeRegWKernel<NA, Up, kNw, kKc, !Up && !Raw, Fold, false, XH, E2, Raw>;
    static const int grid = PersistentGrid(kernel, kNw * kWave);
    kernel<<<grid, kNw * kWave, 0, s>>>(g);
    LaunchMoeRegW<Up, Fold, XH, E2, Raw, NA - 1>(s, g);
  }
}

/// kF16 Mixed: all tiles in one Reg-W launch.
template<bool Up, bool Fold = false, bool Raw = false>
void LaunchMoeRegWMixed(hipStream_t s, const GemmArgs& g) {
  constexpr int kNw = 16, kKc = 128;
  constexpr auto kernel = MoeRegWKernel<kMoeRegWNa, Up, kNw, kKc, !Up && !Raw,
                                        Fold, true, false, false, Raw>;
  static const int grid = PersistentGrid(kernel, kNw * kWave);
  kernel<<<grid, kNw * kWave, 0, s>>>(g);
}

void MoeGemm(hipStream_t s, const Mxfp4Experts& w, const float* x, int ldx,
             float* y, int ldy, int rows, int in_div, int ep,
             const MoeScratch& m, ActPrecision p, bool xh = false) {
  GemmArgs g{};
  g.wq = w.qs;
  g.ws = w.e;
  g.we2 = w.e2;
  g.wtable = w.table;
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
  if (w.table != nullptr) {
    // Streamed experts: the kF16 Reg-W kernels, read in the GGUF layout.
    if (p != ActPrecision::kF16 || (up && !xh))
      throw std::logic_error(
          "nemochonk: streamed MoE experts run at kF16 on F16 latents");
    if (up)
      LaunchMoeRegW<true, false, true, false, true>(s, g);
    else
      LaunchMoeRegWMixed<false, false, true>(s, g);
    return;
  }
  if (w.pairs != !up)
    throw std::logic_error("nemochonk: MoE GEMM expects paired down experts");
  if (p == ActPrecision::kF16x2) {
    if (!up)
      throw std::logic_error("nemochonk: F16x2 MoE reads unpaired experts");
    LaunchMoe<true, true>(s, g);
  } else if (up) {
    // xh: x holds F16 (kF16 / kF16Fold only).
    const bool e2 = w.e2 != nullptr;
    if (p == ActPrecision::kF16Fold) {
      if (e2)
        xh ? LaunchMoeRegW<true, true, true, true>(s, g)
           : LaunchMoeRegW<true, true, false, true>(s, g);
      else
        xh ? LaunchMoeRegW<true, true, true, false>(s, g)
           : LaunchMoeRegW<true, true, false, false>(s, g);
    } else {
      if (e2)
        xh ? LaunchMoeRegW<true, false, true, true>(s, g)
           : LaunchMoeRegW<true, false, false, true>(s, g);
      else
        xh ? LaunchMoeRegW<true, false, true, false>(s, g)
           : LaunchMoeRegW<true, false, false, false>(s, g);
    }
  } else {
    // Down: all classes in one launch (the tail classes' short launches
    // under-fill the device; measured -1 ms per layer on real routing).
    if (p == ActPrecision::kF16Fold)
      LaunchMoeRegWMixed<false, true>(s, g);
    else
      LaunchMoeRegWMixed<false>(s, g);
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
    std::size_t blocks, int bpr, int n, bool pairs, int* out) {
  // Stored negated where the reduction is a min: all five reduce by max.
  int v5[5] = {-255, 0, -255, 0, -255};
  for (std::size_t b = blockIdx.x * std::size_t{256} + threadIdx.x; b < blocks;
       b += std::size_t{256} * gridDim.x) {
    // b counts the blocks in (expert, row, block) order (paired: (expert,
    // block, row), along the planes); the row's first two exponents set
    // its fold bias.
    const std::size_t rows = b / bpr;
    const std::size_t ex = pairs ? b / (n * std::size_t(bpr)) : rows / n;
    const std::size_t row = pairs ? b % n : rows % n;
    std::size_t i, b0, b1;
    uint4 q;
    if (pairs) {
      const std::size_t blk = b / n % bpr;
      i = Mxfp4PairScale(ex, row, blk, n, bpr);
      b0 = Mxfp4PairScale(ex, row, 0, n, bpr);
      b1 = b0 + 1;
      const auto* p = reinterpret_cast<const std::uint8_t*>(qs) +
                      Mxfp4PairIndex(ex, row, blk, 0, n, bpr);
      unsigned w[4] = {};
      for (int j = 0; j < 16; ++j)
        w[j / 4] |= static_cast<unsigned>(p[j * n]) << (8 * (j % 4));
      q = uint4{w[0], w[1], w[2], w[3]};
    } else {
      i = Mxfp4Index(ex, row, b % bpr, n, bpr);
      b0 = Mxfp4Index(ex, row, 0, n, bpr);
      b1 = b0 + 1;
      q = qs[i];
    }
    const int fb = FoldRowBias(e[b0], e[b1]);
    // A nibble is +-0 when its 3 magnitude bits are zero.
    const bool nz = ((q.x | q.y | q.z | q.w) & 0x77777777u) != 0;
    const int v = e[i];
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
                                       w.e, blocks, bpr, w.n, w.pairs, dev);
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
  else
    DispatchQ8<false>(s, g);
}

namespace {

void GdpConvGemm(hipStream_t s, const Q8Matrix& w, const void* x, bool xh,
                 int ldx, float* proj, int ldp, const float* conv_w,
                 float* hist, float* conv_out, int channels, int norm_channels,
                 int rows, const RowCaptures* cap) {
  if (rows <= 0)
    return;
  const bool caps = cap != nullptr && cap->n > 0;
  GemmArgs g{};
  g.wq = reinterpret_cast<const std::uint8_t*>(w.qs);
  g.ws = reinterpret_cast<const std::uint8_t*>(w.d);
  g.n = w.n;
  g.k = w.k;
  g.ldq = w.ldq;
  g.x = static_cast<const float*>(x);
  g.xh = xh ? 1 : 0;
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
  if (xh)
    LaunchQ8RegWX<8, 1, 16, true, true>(s, g);
  else
    LaunchQ8RegWX<8, 1, 16, false, true>(s, g);
  GdpConvFixKernel<<<dim3(channels / 128, Blocks(rows, 128)), 128, 0, s>>>(
      proj, ldp, hist, conv_w, conv_out, channels, norm_channels, rows);
  if (caps)
    GdpConvCaptureFromKernel<<<dim3(Blocks(channels, 256), 3, cap->n), 256, 0,
                               s>>>(proj, ldp, hist, channels, *cap);
  GdpConvHistFromKernel<<<Blocks(channels, 256), 256, 0, s>>>(proj, ldp, hist,
                                                              channels, rows);
}

}  // namespace

void GemmQ8GdpConv(hipStream_t s, const Q8Matrix& w, const float* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap) {
  GdpConvGemm(s, w, x, false, ldx, proj, ldp, conv_w, hist, conv_out, channels,
              norm_channels, rows, cap);
}

void GemmQ8GdpConv(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap) {
  GdpConvGemm(s, w, x, true, ldx, proj, ldp, conv_w, hist, conv_out, channels,
              norm_channels, rows, cap);
}

void GemmQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx,
            _Float16* y, int ldy, int rows) {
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
  g.y = reinterpret_cast<float*>(y);
  g.ldy = ldy;
  g.rows = rows;
  g.ep = static_cast<int>(Epilogue::kStore);
  LaunchQ8RegWX<8, 1, 16, false, false, true>(s, g);
}

void GemmQ8(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
            float* y, int ldy, int rows, Epilogue ep) {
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
  DispatchQ8<false>(s, g);
}

void GemmQ8(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
            _Float16* y, int ldy, int rows, Epilogue ep) {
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
  g.y = reinterpret_cast<float*>(y);
  g.ldy = ldy;
  g.rows = rows;
  g.ep = static_cast<int>(ep);
  LaunchQ8RegWX<8, 1, 16, true, false, true>(s, g);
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

void MoeUpGemm(hipStream_t s, const Mxfp4Experts& up, const _Float16* latent,
               const std::int32_t* ids, float* h, int rows, void* scratch,
               ActPrecision p) {
  const MoeScratch m = Carve(scratch);
  for (int t0 = 0; t0 < rows; t0 += kGroupTokens) {
    const int n = std::min(kGroupTokens, rows - t0);
    Group(s, ids + static_cast<std::size_t>(t0) * kUsed, n, m, p, true);
    MoeGemm(s, up,
            reinterpret_cast<const float*>(latent +
                                           static_cast<std::size_t>(t0) * up.k),
            up.k, h + static_cast<std::size_t>(t0) * kUsed * up.n, up.n,
            n * kUsed, kUsed, static_cast<int>(Epilogue::kRelu2), m, p, true);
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

}  // namespace gufo::models::nemochonk::hipk
