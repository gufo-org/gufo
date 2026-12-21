// NemoChonk device kernels (see nemochonk_kernels.hpp). Compiled without
// -ffast-math: every sum below has one fixed order, which is what makes a
// row's result independent of the rows that share its launch.
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;

__device__ inline float WaveSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

template<int kGroup>
__device__ inline float GroupSum(float v) {
#pragma unroll
  for (int o = kGroup / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

/// Block sum of `v` over blockDim.x threads (a multiple of 32, <= 1024), in
/// a fixed order; every thread receives it. `red` holds 32 floats.
__device__ inline float BlockSum(float v, float* red) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int waves = blockDim.x / kWave;
  v = WaveSum(v);
  __syncthreads();
  if (lane == 0)
    red[wave] = v;
  __syncthreads();
  float t = lane < waves ? red[lane] : 0.0f;
  t = WaveSum(t);
  return t;
}

__device__ inline float Relu2(float v) {
  v = 16.0f * tanhf(v * (1.0f / 16.0f));
  v = fmaxf(v, 0.0f);
  return v * v;
}

__device__ inline float Silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ inline float Bf16ToF32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

/// 2^(e - 128) as ggml's GGML_E8M0_TO_FP32_HALF.
__device__ inline float E8m0Half(std::uint32_t e) {
  const std::uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1u) << 23);
  return __uint_as_float(bits);
}

/// ggml's kvalues_mxfp4 (twice the E2M1 values).
__device__ inline float Fp4(std::uint32_t nib) {
  constexpr float kV[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                            0, -1, -2, -3, -4, -6, -8, -12};
  return kV[nib & 15];
}

// ---- GEMV --------------------------------------------------------------

constexpr int kGemvWaves = 8;
constexpr int kGemvRowsPerWave = 2;
/// Tokens per block: 4, or 8 when more rows would make a second token
/// block re-read the weights. Each (row, token) result is computed the same
/// way at either width.
constexpr int kGemvTokensWide = 8;

/// One wave computes kGemvRowsPerWave rows for up to kGemvTokens tokens.
/// Lane l reads 16 consecutive values of each 512-value stripe; per stripe
/// it forms the 16-term dot in order, scales it by the block scale and adds
/// it to its accumulator; the wave then sums its lanes in a fixed tree.
template<int kTokens, int kRows = kGemvRowsPerWave, int kWaves = kGemvWaves,
         bool kExact = false>
__global__ __launch_bounds__(kWaves* kWave) void GemvQ8Kernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, const float* __restrict__ x, int ldx, float* __restrict__ y,
    int ldy, int rows, int ep) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row0 = (blockIdx.x * kWaves + wave) * kRows;
  const int t0 = blockIdx.y * kTokens;
  const int nt = kExact ? kTokens : min(kTokens, rows - t0);
  const int kb = k / 32;
  __shared__ float4 sx[kTokens >= 3 ? kTokens : 1][4][kWave];
  float acc[kRows][kTokens] = {};
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane * 16;
    if constexpr (kTokens >= 3) {
      if (wave < kTokens && (kExact || wave < nt) && off < k) {
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t0 + wave) * ldx + off);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sx[wave][i][lane] = xp[i];
      }
      __syncthreads();
    }
    if (off < k) {
      int4 q[kRows];
      float sc[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = min(row0 + r, n - 1);
        q[r] = *reinterpret_cast<const int4*>(
            qs + static_cast<std::size_t>(row) * ldq + off);
        sc[r] = __half2float(d[static_cast<std::size_t>(row) * kb + off / 32]);
      }
      if constexpr (kTokens >= 3) {
        float qw[kRows][16];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
          for (int i = 0; i < 16; ++i)
            qw[r][i] = static_cast<float>(
                static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
        }
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          if constexpr (!kExact) {
            if (tt >= nt)
              break;
          }
          float s[kRows] = {};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 v = sx[tt][i][lane];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              s[r] = fmaf(qw[r][4 * i + 0], v.x, s[r]);
              s[r] = fmaf(qw[r][4 * i + 1], v.y, s[r]);
              s[r] = fmaf(qw[r][4 * i + 2], v.z, s[r]);
              s[r] = fmaf(qw[r][4 * i + 3], v.w, s[r]);
            }
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r)
            acc[r][tt] = fmaf(sc[r], s[r], acc[r][tt]);
        }
      } else {
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          if constexpr (!kExact) {
            if (tt >= nt)
              break;
          }
          const float4* xp = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(t0 + tt) * ldx + off);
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
          for (int r = 0; r < kRows; ++r) {
            const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const float qv = static_cast<float>(
                  static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
              s = fmaf(qv, xv[i], s);
            }
            acc[r][tt] = fmaf(sc[r], s, acc[r][tt]);
          }
        }
      }
    }
    if constexpr (kTokens >= 3)
      __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = row0 + r;
#pragma unroll
    for (int tt = 0; tt < kTokens; ++tt) {
      const float v = WaveSum(acc[r][tt]);
      if (lane == 0 && row < n && (kExact || tt < nt)) {
        float* out = y + static_cast<std::size_t>(t0 + tt) * ldy + row;
        if (ep == static_cast<int>(Epilogue::kAdd))
          *out = *out + v;
        else if (ep == static_cast<int>(Epilogue::kRelu2))
          *out = Relu2(v);
        else
          *out = v;
      }
    }
  }
}

/// grid (blocks, regions): region blockIdx.y, float4s strided by the grid.
__global__ __launch_bounds__(256) void CopyRegionsKernel(CopyList list) {
  const int r = blockIdx.y;
  const float4* src = reinterpret_cast<const float4*>(list.src[r]);
  float4* dst = reinterpret_cast<float4*>(list.dst[r]);
  const unsigned n = list.floats[r] / 4;
  for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < n;
       i += gridDim.x * 256)
    dst[i] = src[i];
}

/// Dense rows (F32 or BF16, exact BF16 copies give the same bytes): lane l
/// reads 8 consecutive values of each 256-value stripe.
template<bool kBf16, int kTokens, bool kExact = false>
__global__ __launch_bounds__(256) void GemvDenseKernel(
    const void* __restrict__ w, int n, int k, const float* __restrict__ x,
    int ldx, float* __restrict__ y, int ldy, int rows) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row = blockIdx.x * kGemvWaves + wave;
  const int t0 = blockIdx.y * kTokens;
  const int nt = kExact ? kTokens : min(kTokens, rows - t0);
  const int rr = min(row, n - 1);
  __shared__ float4 sx[kTokens >= 3 ? kTokens : 1][2][kWave];
  float acc[kTokens] = {};
  for (int off0 = 0; off0 < k; off0 += 256) {
    const int off = off0 + lane * 8;
    if constexpr (kTokens >= 3) {
      if (wave < kTokens && (kExact || wave < nt) && off < k) {
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t0 + wave) * ldx + off);
        sx[wave][0][lane] = xp[0];
        sx[wave][1][lane] = xp[1];
      }
      __syncthreads();
    }
    if (off < k) {
      float wv[8];
      if constexpr (kBf16) {
        const uint4 u = *reinterpret_cast<const uint4*>(
            static_cast<const std::uint16_t*>(w) +
            static_cast<std::size_t>(rr) * k + off);
        const std::uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[2 * i] = __uint_as_float(uu[i] << 16);
          wv[2 * i + 1] = __uint_as_float(uu[i] & 0xFFFF0000u);
        }
      } else {
        const float4* p = reinterpret_cast<const float4*>(
            static_cast<const float*>(w) + static_cast<std::size_t>(rr) * k +
            off);
        const float4 a = p[0], b = p[1];
        wv[0] = a.x;
        wv[1] = a.y;
        wv[2] = a.z;
        wv[3] = a.w;
        wv[4] = b.x;
        wv[5] = b.y;
        wv[6] = b.z;
        wv[7] = b.w;
      }
#pragma unroll
      for (int tt = 0; tt < kTokens; ++tt) {
        if constexpr (!kExact) {
          if (tt >= nt)
            break;
        }
        float4 a, b;
        if constexpr (kTokens >= 3) {
          a = sx[tt][0][lane];
          b = sx[tt][1][lane];
        } else {
          const float4* xp = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(t0 + tt) * ldx + off);
          a = xp[0];
          b = xp[1];
        }
        const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float s = acc[tt];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s = fmaf(wv[i], xv[i], s);
        acc[tt] = s;
      }
    }
    if constexpr (kTokens >= 3)
      __syncthreads();
  }
#pragma unroll
  for (int tt = 0; tt < kTokens; ++tt) {
    const float v = WaveSum(acc[tt]);
    if (lane == 0 && row < n && (kExact || tt < nt))
      y[static_cast<std::size_t>(t0 + tt) * ldy + row] = v;
  }
}

using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
constexpr int kSplitCols = 4;    // 16-column fragments per wave
constexpr int kSplitChunk = 64;  // columns summed inside the matrix cores
constexpr int kSplitM = 2;       // 16-token fragments per wave

/// One wave: 16 tokens x 64 columns. Lanes 16-31 hold the same A and B
/// fragments as lanes 0-15 (the gfx11 WMMA operand layout); output element e
/// of lane l is token 2e + l / 16, column l % 16 of its fragment. The block's
/// 32 tokens are split into their three BF16 parts once per 64-column chunk,
/// in LDS, for all eight waves.
constexpr int kSplitLds = kSplitChunk + 8;  // shorts per LDS row (16 B pad)
__global__ __launch_bounds__(256) void GemmBf16SplitKernel(
    const std::uint16_t* __restrict__ w, int n, int k,
    const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
    int rows) {
  __shared__ __attribute__((aligned(16)))
  std::uint16_t sa[2][2][16 * kSplitM][kSplitLds];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int t0 = blockIdx.y * 16 * kSplitM;
  const int c0 = (blockIdx.x * kGemvWaves + wave) * kSplitCols * 16;
  // Staging: thread -> token threadIdx / 8, 8 columns at (threadIdx % 8) * 8.
  const int st = threadIdx.x / 8, sc = (threadIdx.x % 8) * 8;
  const float* xs =
      x + static_cast<std::size_t>(min(t0 + st, rows - 1)) * ldx + sc;
  const std::uint16_t* wr[kSplitCols];
#pragma unroll
  for (int f = 0; f < kSplitCols; ++f)
    wr[f] = w + static_cast<std::size_t>(min(c0 + f * 16 + ln, n - 1)) * k;
  using v16s_a16 = short __attribute__((ext_vector_type(16), aligned(16)));
  v8f acc[kSplitM][kSplitCols] = {};
  const auto load_x = [&](int kc, int buf) {
    const float4 v0 = *reinterpret_cast<const float4*>(xs + kc);
    const float4 v1 = *reinterpret_cast<const float4*>(xs + kc + 4);
    const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    std::uint16_t p[2][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // x ~= p0 + p1 (16 bits of mantissa, wider than F16).
      const std::uint32_t b0 = __float_as_uint(vv[i]) & 0xFFFF0000u;
      const float r1 = vv[i] - __uint_as_float(b0);
      const std::uint32_t b1 = __float_as_uint(r1) & 0xFFFF0000u;
      p[0][i] = static_cast<std::uint16_t>(b0 >> 16);
      p[1][i] = static_cast<std::uint16_t>(b1 >> 16);
    }
#pragma unroll
    for (int part = 0; part < 2; ++part)
      *reinterpret_cast<uint4*>(&sa[buf][part][st][sc]) =
          *reinterpret_cast<const uint4*>(p[part]);
  };
  load_x(0, 0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  for (int kc = 0; kc < k; kc += kSplitChunk) {
    const int buf = (kc / kSplitChunk) & 1;
    const int next_kc = kc + kSplitChunk;
    if (next_kc < k)
      load_x(next_kc, buf ^ 1);
#pragma unroll
    for (int k1 = 0; k1 < kSplitChunk; k1 += 16) {
      v16s a[kSplitM][2];
#pragma unroll
      for (int m = 0; m < kSplitM; ++m)
#pragma unroll
        for (int part = 0; part < 2; ++part)
          a[m][part] = *reinterpret_cast<const v16s_a16*>(
              &sa[buf][part][m * 16 + ln][k1]);
#pragma unroll
      for (int f = 0; f < kSplitCols; ++f) {
        const v16s b = *reinterpret_cast<const v16s_a16*>(wr[f] + kc + k1);
#pragma unroll
        for (int m = 0; m < kSplitM; ++m) {
          acc[m][f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[m][0], b,
                                                                  acc[m][f]);
          acc[m][f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[m][1], b,
                                                                  acc[m][f]);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
  if (c0 >= n)
    return;
#pragma unroll
  for (int m = 0; m < kSplitM; ++m)
#pragma unroll
    for (int f = 0; f < kSplitCols; ++f) {
      const int col = c0 + f * 16 + ln;
      if (col >= n)
        continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = t0 + m * 16 + 2 * e + hi;
        if (t < rows)
          y[static_cast<std::size_t>(t) * ldy + col] = acc[m][f][e];
      }
    }
}

// ---- elementwise and norms -----------------------------------------------

constexpr int kEmbd = 3072;
constexpr int kStreams = 3;

__global__ __launch_bounds__(256) void EmbedQ8Kernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int k,
    int ldq, const std::int32_t* __restrict__ ids, float* __restrict__ streams,
    int copies) {
  const int t = blockIdx.x;
  const std::size_t row = static_cast<std::size_t>(ids[t]);
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const float v = __half2float(d[row * (k / 32) + i / 32]) *
                    static_cast<float>(qs[row * ldq + i]);
    float* s = streams + static_cast<std::size_t>(t) * copies * k;
    for (int c = 0; c < copies; ++c)
      s[c * k + i] = v;
  }
}

__global__ __launch_bounds__(256) void AddKernel(const float* __restrict__ a,
                                                 const float* __restrict__ b,
                                                 float* __restrict__ out,
                                                 std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}

constexpr int kPerThread = kEmbd / 256;  // 12

/// Stores row element i of an HC read: F32, or F16 (rounded once, as the
/// matrix-core GEMMs round their F32 inputs) when `f16`.
__device__ inline void HcStore(float* out, bool f16, int i, float v) {
  if (f16)
    reinterpret_cast<_Float16*>(out)[i] = static_cast<_Float16>(v);
  else
    out[i] = v;
}

/// Row t of an HC read output of row stride ldo (elements of its type).
__device__ inline float* HcRow(float* out, bool f16, int t, int ldo) {
  const std::size_t at = static_cast<std::size_t>(t) * ldo;
  return f16 ? reinterpret_cast<float*>(reinterpret_cast<_Float16*>(out) + at)
             : out + at;
}

__device__ inline void HcReadOne(const float* s, const float* r,
                                 const float* norm, float* out, float eps,
                                 float* red, bool f16 = false) {
  float v[kPerThread];
  float ss = 0.0f;
  const float r0 = r[0], r1 = r[1], r2 = r[2];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = threadIdx.x + j * 256;
    float a = r0 * s[i];
    a = fmaf(r1, s[kEmbd + i], a);
    a = fmaf(r2, s[2 * kEmbd + i], a);
    v[j] = a;
    ss = fmaf(a, a, ss);
  }
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / kEmbd + eps);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = threadIdx.x + j * 256;
    HcStore(out, f16, i, (v[j] * scale) * norm[i]);
  }
}

__global__ __launch_bounds__(256) void HcReadKernel(
    const float* __restrict__ streams, const float* __restrict__ r,
    const float* __restrict__ norm, float* __restrict__ out,
    const float* __restrict__ r2, const float* __restrict__ norm2,
    float* __restrict__ out2, float eps, int ldo, int out_f16) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const float* s = streams + static_cast<std::size_t>(t) * kStreams * kEmbd;
  HcReadOne(s, r, norm, HcRow(out, out_f16 != 0, t, ldo), eps, red,
            out_f16 != 0);
  if (r2 != nullptr)
    HcReadOne(s, r2, norm2, out2 + static_cast<std::size_t>(t) * ldo, eps, red);
}

__global__ __launch_bounds__(256) void HcWriteKernel(
    float* __restrict__ streams, const float* __restrict__ mix,
    const float* __restrict__ w, const float* __restrict__ u, int ldu,
    int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int t = idx / kEmbd, i = idx % kEmbd;
  float* s = streams + static_cast<std::size_t>(t) * kStreams * kEmbd + i;
  const float s0 = s[0], s1 = s[kEmbd], s2 = s[2 * kEmbd];
  const float uv = u[static_cast<std::size_t>(t) * ldu + i];
#pragma unroll
  for (int m = 0; m < kStreams; ++m) {
    float a = mix[m * 3] * s0;
    a = fmaf(mix[m * 3 + 1], s1, a);
    a = fmaf(mix[m * 3 + 2], s2, a);
    s[m * kEmbd] = fmaf(w[m], uv, a);
  }
}

/// Reads the streams as HcReadOne reads them, from registers (float4 groups).
__device__ inline void HcReadRegs(const float (&s)[kStreams][kPerThread],
                                  const float* r, const float* norm, float* out,
                                  float eps, float* red, bool f16 = false) {
  float v[kPerThread];
  float ss = 0.0f;
  const float r0 = r[0], r1 = r[1], r2 = r[2];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    float a = r0 * s[0][j];
    a = fmaf(r1, s[1][j], a);
    a = fmaf(r2, s[2][j], a);
    v[j] = a;
    ss = fmaf(a, a, ss);
  }
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / kEmbd + eps);
  using v4h = _Float16 __attribute__((ext_vector_type(4)));
  const auto* n4 = reinterpret_cast<const float4*>(norm);
#pragma unroll
  for (int g = 0; g < kPerThread / 4; ++g) {
    const int i4 = threadIdx.x + g * 256;
    const float4 nw = n4[i4];
    const float o0 = (v[4 * g + 0] * scale) * nw.x;
    const float o1 = (v[4 * g + 1] * scale) * nw.y;
    const float o2 = (v[4 * g + 2] * scale) * nw.z;
    const float o3 = (v[4 * g + 3] * scale) * nw.w;
    if (f16)
      reinterpret_cast<v4h*>(out)[i4] =
          v4h{static_cast<_Float16>(o0), static_cast<_Float16>(o1),
              static_cast<_Float16>(o2), static_cast<_Float16>(o3)};
    else
      reinterpret_cast<float4*>(out)[i4] = float4{o0, o1, o2, o3};
  }
}

/// One block per row: HcWriteKernel's update, then HcReadKernel's reads.
/// kPending: the write (mix0, w0, u0) was not stored yet; it is applied in
/// registers first. kStore: the streams after the write are stored.
template<bool kPending, bool kStore>
__global__ __launch_bounds__(256) void HcWriteReadKernel(
    float* __restrict__ streams, const float* __restrict__ mix0,
    const float* __restrict__ w0, const float* __restrict__ u0,
    const float* __restrict__ mix, const float* __restrict__ w,
    const float* __restrict__ u, const float* __restrict__ r,
    const float* __restrict__ norm, float* __restrict__ out,
    const float* __restrict__ r2, const float* __restrict__ norm2,
    float* __restrict__ out2, float eps, int ldo, int ldu, int out_f16) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  float4* s4 = reinterpret_cast<float4*>(
      streams + static_cast<std::size_t>(t) * kStreams * kEmbd);
  const float4* ur4 =
      reinterpret_cast<const float4*>(u + static_cast<std::size_t>(t) * ldu);
  const float4* u04 =
      kPending ? reinterpret_cast<const float4*>(
                     u0 + static_cast<std::size_t>(t) * ldu)
               : nullptr;
  float n[kStreams][kPerThread];
  auto write = [](const float (&mx)[9], const float (&wm)[3], float s0,
                  float s1, float s2, float uv, float (&o)[kStreams]) {
#pragma unroll
    for (int m = 0; m < kStreams; ++m) {
      float a = mx[m * 3] * s0;
      a = fmaf(mx[m * 3 + 1], s1, a);
      a = fmaf(mx[m * 3 + 2], s2, a);
      o[m] = fmaf(wm[m], uv, a);
    }
  };
  float mx[9], wm[3], mx0[9], wm0[3];
#pragma unroll
  for (int i = 0; i < 9; ++i)
    mx[i] = mix[i];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    wm[i] = w[i];
  if constexpr (kPending) {
#pragma unroll
    for (int i = 0; i < 9; ++i)
      mx0[i] = mix0[i];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      wm0[i] = w0[i];
  }
  constexpr int kE4 = kEmbd / 4;
#pragma unroll
  for (int g = 0; g < kPerThread / 4; ++g) {
    const int i4 = threadIdx.x + g * 256;
    const float4 a0 = s4[i4];
    const float4 a1 = s4[kE4 + i4];
    const float4 a2 = s4[2 * kE4 + i4];
    const float4 uv = ur4[i4];
    float4 uv0 = {};
    if constexpr (kPending)
      uv0 = u04[i4];
    const float v0[4] = {a0.x, a0.y, a0.z, a0.w};
    const float v1[4] = {a1.x, a1.y, a1.z, a1.w};
    const float v2[4] = {a2.x, a2.y, a2.z, a2.w};
    const float uf[4] = {uv.x, uv.y, uv.z, uv.w};
    const float u0f[4] = {uv0.x, uv0.y, uv0.z, uv0.w};
    float o0[4], o1[4], o2[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float vv[kStreams] = {v0[c], v1[c], v2[c]};
      if constexpr (kPending) {
        float p[kStreams];
        write(mx0, wm0, vv[0], vv[1], vv[2], u0f[c], p);
#pragma unroll
        for (int m = 0; m < kStreams; ++m)
          vv[m] = p[m];
      }
      float o[kStreams];
      write(mx, wm, vv[0], vv[1], vv[2], uf[c], o);
#pragma unroll
      for (int m = 0; m < kStreams; ++m)
        n[m][4 * g + c] = o[m];
      o0[c] = o[0];
      o1[c] = o[1];
      o2[c] = o[2];
    }
    if constexpr (kStore) {
      s4[i4] = float4{o0[0], o0[1], o0[2], o0[3]};
      s4[kE4 + i4] = float4{o1[0], o1[1], o1[2], o1[3]};
      s4[2 * kE4 + i4] = float4{o2[0], o2[1], o2[2], o2[3]};
    }
  }
  HcReadRegs(n, r, norm, HcRow(out, out_f16 != 0, t, ldo), eps, red,
             out_f16 != 0);
  if (r2 != nullptr)
    HcReadRegs(n, r2, norm2, out2 + static_cast<std::size_t>(t) * ldo, eps,
               red);
}

__global__ __launch_bounds__(256) void RmsNormKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ w,
    float* __restrict__ out, int ldo, int dim, float eps, int out_f16) {
  __shared__ float red[32];
  const float* xr = x + static_cast<std::size_t>(blockIdx.x) * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    ss = fmaf(xr[i], xr[i], ss);
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / dim + eps);
  float* o = HcRow(out, out_f16 != 0, blockIdx.x, ldo);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    HcStore(o, out_f16 != 0, i, (xr[i] * scale) * w[i]);
}

__global__ __launch_bounds__(256) void LayerNormKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ out, int ldo, int dim,
    float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<std::size_t>(blockIdx.x) * ldx;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    sum += xr[i];
  const float mean = BlockSum(sum, red) / dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float c = xr[i] - mean;
    ss = fmaf(c, c, ss);
  }
  const float var = BlockSum(ss, red) / dim;
  const float scale = 1.0f / sqrtf(var + eps);
  float* o = out + static_cast<std::size_t>(blockIdx.x) * ldo;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    o[i] = fmaf((xr[i] - mean) * scale, w[i], b[i]);
}

// ---- Gated DeltaProduct ----------------------------------------------------

constexpr int kGdpHeads = 24, kGdpKey = 128, kGdpValue = 64, kGdpSteps = 3;
constexpr int kGdpQ = kGdpHeads * kGdpKey;
constexpr int kGdpK = kGdpSteps * kGdpQ;
constexpr int kGdpVOff = kGdpQ + kGdpK;
constexpr int kGdpChannels = kGdpVOff + kGdpSteps * kGdpHeads * kGdpValue;

constexpr int kConvRows = 64;    // rows a wave convolves
constexpr int kConvGroup = 128;  // channels a wave owns: one q/k head row
constexpr int kConvWaves = 4;

/// grid (channel groups / kConvWaves, row chunks): wave (group, chunk)
/// convolves rows [t0, t0 + kConvRows) of 128 channels, lane l holding
/// channels l + 32 j, from the three inputs before t0 (the history for
/// t < 3); the per-row arithmetic does not depend on the chunk. Groups of q
/// and k (channels below kGdpVOff) are then L2-normalized per row as
/// build_gdn_l2_norm does, with the same per-lane order and wave sum the
/// separate normalization had. A single chunk also moves the history on;
/// several leave that to GdpConvHistKernel.
/// 4-row speculative tree mask: row 3 skips rows 1..2 (mode 1) or row 2
/// (mode 2). Zero overhead when tree_mode == 0.
__device__ inline bool TreeMasked(int tree_mode, int t, int pos0, int key) {
  if (tree_mode == 0 || t != 3)
    return false;
  return tree_mode == 1 ? (key == pos0 + 1 || key == pos0 + 2)
                        : (key == pos0 + 2);
}

/// One wave's part of GdpConvKernel: channel group `group`, row chunk
/// `chunk`; `move_hist` when the chunk is the only one.
__device__ __forceinline__ void GdpConvWave(
    int group, int chunk, int lane, bool move_hist, const float* __restrict__ x,
    int ldx, float* __restrict__ hist, const float* __restrict__ w,
    float* __restrict__ out, int channels, int rows, float* __restrict__ snap,
    int tree_mode) {
  if (group * kConvGroup >= channels)
    return;
  const bool norm = (group + 1) * kConvGroup <= kGdpVOff;
  const int t0 = chunk * kConvRows;
  const int t1 = min(rows, t0 + kConvRows);
  int c[4];
  float4 wc[4];
  float h0[4], h1[4], h2[4];
  auto input = [&](int t, int ch) {
    return t >= 0 ? x[static_cast<std::size_t>(t) * ldx + ch]
                  : hist[(3 + t) * channels + ch];
  };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    c[j] = group * kConvGroup + lane + 32 * j;
    wc[j] = *reinterpret_cast<const float4*>(w + 4 * c[j]);
    h0[j] = input(t0 - 3, c[j]);
    h1[j] = input(t0 - 2, c[j]);
    h2[j] = input(t0 - 1, c[j]);
  }
  const float inv = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  for (int t = t0; t < t1; ++t) {
    if (tree_mode != 0 && snap != nullptr && t == 3) {
      const int parent = tree_mode == 1 ? 0 : 1;
      const float* sn = snap + static_cast<std::size_t>(parent) * 3 * channels;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        h0[j] = sn[c[j]];
        h1[j] = sn[channels + c[j]];
        h2[j] = sn[2 * channels + c[j]];
      }
    }
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float xt = x[static_cast<std::size_t>(t) * ldx + c[j]];
      float a = h0[j] * wc[j].x;
      a = a + h1[j] * wc[j].y;
      a = a + h2[j] * wc[j].z;
      a = a + xt * wc[j].w;
      v[j] = Silu(a);
      ss = fmaf(v[j], v[j], ss);
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    float* o = out + static_cast<std::size_t>(t) * channels;
    if (norm) {
      ss = WaveSum(ss);
      // build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n).
      const float scale = 1.0f / sqrtf(ss / kGdpKey + 1e-6f / kGdpKey);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[c[j]] = (v[j] * scale) * inv;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[c[j]] = v[j];
    }
    if (snap != nullptr && t + 1 < rows) {
      float* sn = snap + static_cast<std::size_t>(t) * 3 * channels;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sn[c[j]] = h0[j];
        sn[channels + c[j]] = h1[j];
        sn[2 * channels + c[j]] = h2[j];
      }
    }
  }
  if (move_hist) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      hist[c[j]] = h0[j];
      hist[channels + c[j]] = h1[j];
      hist[2 * channels + c[j]] = h2[j];
    }
  }
}

__global__ __launch_bounds__(kWave* kConvWaves) void GdpConvKernel(
    const float* __restrict__ x, int ldx, float* __restrict__ hist,
    const float* __restrict__ w, float* __restrict__ out, int channels,
    int rows, float* __restrict__ snap, int tree_mode) {
  GdpConvWave(static_cast<int>(blockIdx.x) * kConvWaves +
                  static_cast<int>(threadIdx.x) / kWave,
              static_cast<int>(blockIdx.y),
              static_cast<int>(threadIdx.x) % kWave, gridDim.y == 1, x, ldx,
              hist, w, out, channels, rows, snap, tree_mode);
}

/// The history after `rows` >= 3 inputs: their last three.
__global__ __launch_bounds__(256) void GdpConvHistKernel(
    const float* __restrict__ x, int ldx, float* __restrict__ hist,
    int channels, int rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
#pragma unroll
  for (int i = 0; i < 3; ++i)
    hist[i * channels + c] =
        x[static_cast<std::size_t>(rows - 3 + i) * ldx + c];
}

/// grid (channels / 256, 3, captures): history row i of capture c.
__global__ __launch_bounds__(256) void GdpConvCaptureKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ hist,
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
  dst[i * channels + ch] = r >= 0 ? x[static_cast<std::size_t>(r) * ldx + ch]
                                  : hist[(3 + r) * channels + ch];
}

/// grid (96 + 1, rows): waves 0..95 normalize q (24) and k (72) rows; the
/// last block computes beta and g.
__device__ __forceinline__ void GdpPrepRow(
    int t, int lane, const float* __restrict__ proj, int ld_proj, int alpha_off,
    int beta_off, const float* __restrict__ a,
    const float* __restrict__ dt_bias, float* __restrict__ beta,
    float* __restrict__ g) {
  const float* p = proj + static_cast<std::size_t>(t) * ld_proj;
  for (int i = lane; i < kGdpSteps * kGdpHeads; i += 32)
    beta[t * kGdpSteps * kGdpHeads + i] =
        1.0f / (1.0f + expf(-p[beta_off + i]));
  if (lane < kGdpHeads) {
    const float z = p[alpha_off + lane] + dt_bias[lane];
    const float sp = z > 20.0f ? z : log1pf(expf(z));
    g[t * kGdpHeads + lane] = sp * a[lane];
  }
}

__global__ __launch_bounds__(32) void GdpPrepKernel(
    const float* __restrict__ proj, int ld_proj, int alpha_off, int beta_off,
    const float* __restrict__ a, const float* __restrict__ dt_bias,
    float* __restrict__ beta, float* __restrict__ g) {
  GdpPrepRow(static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), proj,
             ld_proj, alpha_off, beta_off, a, dt_bias, beta, g);
}

constexpr int kRecurLanes = 8;                     // lanes per value row
constexpr int kRecurKeys = kGdpKey / kRecurLanes;  // 16 keys per lane
constexpr int kRecurThreads = 32;  // 4 value rows a block: 384 blocks
constexpr int kRecurAhead = 3;     // rows whose inputs are in flight
constexpr int kRecurRowsPerBlock = kRecurThreads / kRecurLanes;

/// grid (heads, 64 / 32). Each value row j of a head carries S[:, j] across
/// the tokens, eight lanes of 16 keys each.
/// kSnap: the state after every row but the last to `snap` (verification).
/// Block (h, by) of GdpRecurKernel; `red` is its kRecurThreads floats of
/// 16-byte aligned LDS.
template<bool kSnap>
__device__ __forceinline__ void GdpRecurBlock(
    int h, int by, int tid, float* red, float* __restrict__ state,
    const float* __restrict__ conv, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ out, int ldo, int rows,
    float* __restrict__ snap, int tree_mode) {
  const int j = by * kRecurRowsPerBlock + tid / kRecurLanes;
  const int sub = tid % kRecurLanes;
  const unsigned threadIdx_x = static_cast<unsigned>(tid);
  // A row's sum over its eight lanes is one LDS round trip (each lane writes
  // its partial, then reads the row's eight back) instead of three serial
  // shuffles. The adds follow the xor 4, 2, 1 butterfly's order, so every
  // lane gets the same bits. One wave a block: LDS is in order, no barrier.
  static_assert(kRecurThreads == 32 && kRecurLanes == 8, "one-wave row sum");
  using f4 = float __attribute__((ext_vector_type(4)));
  const auto row_sum = [&](float v) __attribute__((always_inline)) {
    red[threadIdx_x] = v;
    const f4* r = reinterpret_cast<const f4*>(red + (threadIdx_x & ~7u));
    const f4 a = r[0], c = r[1];
    return ((a.x + c.x) + (a.z + c.z)) + ((a.y + c.y) + (a.w + c.w));
  };
  float* st = state + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
              sub * kRecurKeys;
  float s[kRecurKeys];
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    s[i] = st[i];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  // The inputs of the next kRecurAhead rows load while row t updates the
  // state: they do not depend on it, and the serial chain is otherwise bound
  // by load latency.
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
        if constexpr (kSnap) {
          if (tree_mode != 0 && t == 3) {
            const int parent = tree_mode == 1 ? 0 : 1;
            const float* sn =
                snap +
                static_cast<std::size_t>(parent) * kGdpHeads * kGdpValue *
                    kGdpKey +
                (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
                sub * kRecurKeys;
#pragma unroll
            for (int i = 0; i < kRecurKeys; ++i)
              s[i] = sn[i];
          }
        }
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
          dot = row_sum(dot);
          const float delta = (cur.v[step] - dot) * cur.b[step];
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            s[i] = fmaf(cur.k[step][i], delta, s[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < kRecurKeys; ++i)
          o = fmaf(s[i], cur.q[i], o);
        o = row_sum(o);
        if (sub == 0)
          out[static_cast<std::size_t>(t) * ldo + h * kGdpValue + j] =
              o * qscale;
        if (kSnap && t + 1 < rows) {
          float* sn =
              snap +
              static_cast<std::size_t>(t) * kGdpHeads * kGdpValue * kGdpKey +
              (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
              sub * kRecurKeys;
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            sn[i] = s[i];
        }
      }
      load(min(t + kRecurAhead, rows - 1), buf[d]);
    }
  }
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    st[i] = s[i];
}

template<bool kSnap>
__global__ __launch_bounds__(kRecurThreads) void GdpRecurKernel(
    float* __restrict__ state, const float* __restrict__ conv,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ out, int ldo, int rows, float* __restrict__ snap,
    int tree_mode) {
  __shared__ __attribute__((aligned(16))) float red[kRecurThreads];
  GdpRecurBlock<kSnap>(static_cast<int>(blockIdx.x),
                       static_cast<int>(blockIdx.y),
                       static_cast<int>(threadIdx.x), red, state, conv, beta, g,
                       out, ldo, rows, snap, tree_mode);
}

/// Head h of row t, one wave: o * silu(gate), per-head rmsnorm, * norm.
__device__ __forceinline__ void GdpGateNormHead(
    int h, int t, int lane, float* __restrict__ o, int ldo,
    const float* __restrict__ gate, int ld_gate, const float* __restrict__ norm,
    float eps, _Float16* __restrict__ out16) {
  float* row = o + static_cast<std::size_t>(t) * ldo + h * kGdpValue;
  const float* gr =
      gate + static_cast<std::size_t>(t) * ld_gate + h * kGdpValue;
  float v[2];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    v[j] = row[lane + 32 * j] * Silu(gr[lane + 32 * j]);
    ss = fmaf(v[j], v[j], ss);
  }
  ss = WaveSum(ss);
  const float scale = 1.0f / sqrtf(ss / kGdpValue + eps);
  _Float16* row16 =
      out16 != nullptr
          ? out16 + static_cast<std::size_t>(t) * ldo + h * kGdpValue
          : nullptr;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float y = (v[j] * scale) * norm[h * kGdpValue + lane + 32 * j];
    if (row16 != nullptr)
      row16[lane + 32 * j] = static_cast<_Float16>(y);
    else
      row[lane + 32 * j] = y;
  }
}

/// grid (heads, rows), one wave: GdpGateNormHead.
__global__ __launch_bounds__(32) void GdpGateNormKernel(
    float* __restrict__ o, int ldo, const float* __restrict__ gate, int ld_gate,
    const float* __restrict__ norm, float eps, _Float16* __restrict__ out16) {
  GdpGateNormHead(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                  static_cast<int>(threadIdx.x), o, ldo, gate, ld_gate, norm,
                  eps, out16);
}

constexpr int kRecurBlocksPerHead = kGdpValue / kRecurRowsPerBlock;  // 16
constexpr int kGdpSyncWords = 2 + kGdpHeads;

/// Decode and verification GDP after the projection in one launch of
/// one-wave blocks (GdpConv, GdpPrep, GdpRecur and GdpGateNorm in order):
/// blocks [0, nconv) are GdpConvKernel's waves, the next `rows` GdpPrep's
/// rows; they count themselves into sync[0]. The recurrence blocks (h, by)
/// wait for all of them, then each head's last block to finish (counted in
/// sync[2 + h]) normalizes the head's rows. Every value is the one the
/// separate kernels compute: the same per-wave code on the same inputs.
/// The last recurrence block resets the counters for the next launch.
template<bool kSnap>
__global__ __launch_bounds__(kWave) void GdpDecodeFusedKernel(
    const float* __restrict__ proj, int ld_proj, float* __restrict__ hist,
    const float* __restrict__ w, float* __restrict__ conv, int channels,
    int rows, float* __restrict__ conv_snap, int tree_mode, int alpha_off,
    int beta_off, const float* __restrict__ a,
    const float* __restrict__ dt_bias, float* __restrict__ beta,
    float* __restrict__ g, float* __restrict__ state, float* __restrict__ out,
    int ldo, float* __restrict__ state_snap, const float* __restrict__ gate,
    int ld_gate, const float* __restrict__ norm, float eps,
    unsigned* __restrict__ sync) {
  __shared__ __attribute__((aligned(16))) float red[kRecurThreads];
  const int nconv = (channels + kConvGroup - 1) / kConvGroup;
  const int b = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const auto signal = [&](unsigned* word) {
    __threadfence();
    unsigned old = 0;
    if (lane == 0)
      old = __hip_atomic_fetch_add(word, 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT);
    return __shfl(old, 0);
  };
  if (b < nconv) {
    GdpConvWave(b, 0, lane, true, proj, ld_proj, hist, w, conv, channels, rows,
                conv_snap, tree_mode);
    (void)signal(sync);
    return;
  }
  if (b < nconv + rows) {
    GdpPrepRow(b - nconv, lane, proj, ld_proj, alpha_off, beta_off, a, dt_bias,
               beta, g);
    (void)signal(sync);
    return;
  }
  const int r = b - nconv - rows;
  const int h = r / kRecurBlocksPerHead, by = r % kRecurBlocksPerHead;
  const unsigned producers = static_cast<unsigned>(nconv + rows);
  if (lane == 0)
    while (__hip_atomic_load(sync, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
           producers)
      __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  GdpRecurBlock<kSnap>(h, by, lane, red, state, conv, beta, g, out, ldo, rows,
                       state_snap, tree_mode);
  if (signal(sync + 2 + h) == kRecurBlocksPerHead - 1) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    for (int t = 0; t < rows; ++t)
      GdpGateNormHead(h, t, lane, out, ldo, gate, ld_gate, norm, eps, nullptr);
    if (lane == 0)
      sync[2 + h] = 0;
  }
  if (signal(sync + 1) ==
          static_cast<unsigned>(kGdpHeads * kRecurBlocksPerHead) - 1 &&
      lane == 0) {
    sync[0] = 0;
    sync[1] = 0;
  }
}

// ---- attention -------------------------------------------------------------

constexpr int kHeads = 16, kHeadDim = 256, kIdxHeads = 4, kIdxDim = 128;
constexpr int kMaxKeys = 2048;

__global__ __launch_bounds__(256) void StoreF16Kernel(
    const float* __restrict__ x, int ldx, __half* __restrict__ cache, int dim,
    int pos0, int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int t = idx / dim, i = idx % dim;
  cache[static_cast<std::size_t>(pos0 + t) * dim + i] =
      __float2half_rn(x[static_cast<std::size_t>(t) * ldx + i]);
}

using v16h = _Float16 __attribute__((ext_vector_type(16)));
constexpr int kIdxTileKeys = 512;   // keys a block scores (8 waves x 4 tiles)
constexpr int kIdxTileTokens = 32;  // tokens a block scores (2 x 16)
constexpr int kIdxQStride = kIdxHeads * kIdxDim + 8;  // halves (bank-free)

/// grid (ceil(rows / 8), ceil(n_kv / 512)), 8 waves: single-tile F16 WMMA
/// decode/verify indexer scoring (16.8 KiB LDS). Each wave scores 4 contiguous
/// 16-key tiles against up to 8 query tokens in one 16x16x16 WMMA per 16-dim
/// step, emitting coalesced 16-float score stores per half-wave. Bit-identical
/// across rows = 1..8 and to prefill IndexerScoreMmaKernel.
__global__ __launch_bounds__(256, 4) void IndexerScoreDecodeMmaKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int n_kv, int pos0, int rows,
    float* __restrict__ score, int ld, int tree_mode) {
  __shared__ __attribute__((aligned(16))) _Float16 qs[8][kIdxQStride];
  __shared__ float ws[8][kIdxHeads];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int t0 = blockIdx.x * 8;
  const int last_key = pos0 + min(t0 + 7, rows - 1);
  if (static_cast<int>(blockIdx.y) * kIdxTileKeys > last_key)
    return;
  for (int i = tid; i < 8 * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(t0 + tt, rows - 1)) * kIdxHeads *
                kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < 8 * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(t0 + tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  __syncthreads();
  const int row_base = t0 + hi;
  const std::size_t step2 = static_cast<std::size_t>(ld) * 2;
  for (int tile = 0; tile < kIdxTileKeys / 16 / 8; ++tile) {
    const int k0 = blockIdx.y * kIdxTileKeys + (wave * 4 + tile) * 16;
    if (k0 >= n_kv || k0 > last_key)
      break;
    const __half* kr =
        keys + static_cast<std::size_t>(min(k0 + ln, n_kv - 1)) * kIdxDim;
    v16h b[kIdxDim / 16];
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st)
      b[st] = *reinterpret_cast<const v16h*>(kr + st * 16);
    float total[4] = {};
#pragma nounroll
    for (int h = 0; h < kIdxHeads; ++h) {
      v8f acc = {};
#pragma unroll
      for (int st = 0; st < kIdxDim / 16; ++st) {
        const v16h a =
            *reinterpret_cast<const v16h*>(&qs[ln & 7][h * kIdxDim + st * 16]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[st], acc);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float w0 = ws[2 * e + hi][h];
        total[e] = fmaf(fmaxf(acc[e], 0.0f), w0, total[e]);
      }
    }
    const int key = k0 + ln;
    if (key >= n_kv)
      continue;
    float* sp = score + static_cast<std::size_t>(row_base) * ld + key;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int t = row_base + 2 * e;
      if (t < rows)
        *sp = (key > pos0 + t || TreeMasked(tree_mode, t, pos0, key))
                  ? -INFINITY
                  : total[e];
      sp += step2;
    }
  }
}

/// grid (ceil(rows / 32), ceil(n_kv / 512)), 8 waves. The block's 32 tokens'
/// F16 q and weights sit in LDS; each wave scores 4 tiles of 16 keys against
/// both 16-token tiles with A = tokens, B = keys so output element e of lane l
/// is token 2e + l / 16, key l % 16 (coalesced 16-float stores per half-wave).
__global__ __launch_bounds__(256, 3) void IndexerScoreMmaKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int n_kv, int pos0, int rows,
    float* __restrict__ score, int ld) {
  __shared__
      __attribute__((aligned(16))) _Float16 qs[kIdxTileTokens][kIdxQStride];
  __shared__ float ws[kIdxTileTokens][kIdxHeads];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int t0 = blockIdx.x * kIdxTileTokens;
  const int last_key = pos0 + min(t0 + kIdxTileTokens - 1, rows - 1);
  if (static_cast<int>(blockIdx.y) * kIdxTileKeys > last_key)
    return;
  for (int i = tid; i < kIdxTileTokens * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(t0 + tt, rows - 1)) * kIdxHeads *
                kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < kIdxTileTokens * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(t0 + tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  __syncthreads();
  const int row_base = t0 + hi;
  const std::size_t step2 = static_cast<std::size_t>(ld) * 2;
  for (int tile = 0; tile < kIdxTileKeys / 16 / 8; ++tile) {
    const int k0 = blockIdx.y * kIdxTileKeys + (wave * 4 + tile) * 16;
    // Keys after the block's last token are never read (TopK reads key
    // < pos0 + t + 1): tiles wholly past it are skipped.
    if (k0 >= n_kv || k0 > last_key)
      break;
    const __half* kr =
        keys + static_cast<std::size_t>(min(k0 + ln, n_kv - 1)) * kIdxDim;
    v16h b[kIdxDim / 16];
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st)
      b[st] = *reinterpret_cast<const v16h*>(kr + st * 16);
    float total0[8] = {}, total1[8] = {};
#pragma nounroll
    for (int h = 0; h < kIdxHeads; ++h) {
      v8f acc0 = {}, acc1 = {};
#pragma unroll
      for (int st = 0; st < kIdxDim / 16; ++st) {
        const v16h a0 =
            *reinterpret_cast<const v16h*>(&qs[ln][h * kIdxDim + st * 16]);
        const v16h a1 =
            *reinterpret_cast<const v16h*>(&qs[16 + ln][h * kIdxDim + st * 16]);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b[st], acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b[st], acc1);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float w0 = ws[2 * e + hi][h];
        const float w1 = ws[16 + 2 * e + hi][h];
        total0[e] = fmaf(fmaxf(acc0[e], 0.0f), w0, total0[e]);
        total1[e] = fmaf(fmaxf(acc1[e], 0.0f), w1, total1[e]);
      }
    }
    const int key = k0 + ln;
    if (key >= n_kv)
      continue;
    float* sp = score + static_cast<std::size_t>(row_base) * ld + key;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int t = row_base + 2 * e;
      if (t < rows)
        *sp = key > pos0 + t ? -INFINITY : total0[e];
      sp += step2;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int t = row_base + 16 + 2 * e;
      if (t < rows)
        *sp = key > pos0 + t ? -INFINITY : total1[e];
      sp += step2;
    }
  }
}

__device__ inline std::uint32_t OrderedKey(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kTopKThreads = 1024;
constexpr int kTopKList = 6144;  // LDS entries: the first pass's bin and above

/// f(key) for the row's keys i = threadIdx.x + 1024 j < n, vectorized float4
/// loads when aligned.
template<class F>
__device__ inline void ForTopKKeys(const float* __restrict__ sr, int n, F f) {
  if ((reinterpret_cast<std::uintptr_t>(sr) & 15u) == 0u) {
    const int n4 = n >> 2;
    const float4* sr4 = reinterpret_cast<const float4*>(sr);
    for (int i4 = threadIdx.x; i4 < n4; i4 += kTopKThreads) {
      const float4 v = sr4[i4];
      f(OrderedKey(v.x));
      f(OrderedKey(v.y));
      f(OrderedKey(v.z));
      f(OrderedKey(v.w));
    }
    const int i = (n4 << 2) + threadIdx.x;
    if (i < n)
      f(OrderedKey(sr[i]));
    return;
  }
  int i = threadIdx.x;
  for (; i + 3 * kTopKThreads < n; i += 4 * kTopKThreads) {
    const float v0 = sr[i], v1 = sr[i + kTopKThreads];
    const float v2 = sr[i + 2 * kTopKThreads], v3 = sr[i + 3 * kTopKThreads];
    f(OrderedKey(v0));
    f(OrderedKey(v1));
    f(OrderedKey(v2));
    f(OrderedKey(v3));
  }
  for (; i < n; i += kTopKThreads)
    f(OrderedKey(sr[i]));
}

/// Ascending bitonic sort of N (power-of-two, multiple of 2 * kTopKThreads)
/// int32 values in LDS.
template<int N>
__device__ inline void BitonicSortI32(std::int32_t* arr) {
  constexpr int kPairs = N / (2 * kTopKThreads);
  for (int size = 2; size <= N; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
      for (int p = 0; p < kPairs; ++p) {
        const int t = threadIdx.x + p * kTopKThreads;
        const bool dir = ((t & (size >> 1)) == 0);
        const int pos = 2 * t - (t & (stride - 1));
        const int ixj = pos ^ stride;
        const std::int32_t a = arr[pos];
        const std::int32_t b = arr[ixj];
        if ((a > b) == dir) {
          arr[pos] = b;
          arr[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
}

/// Wave 0: the highest bin b with hist[b] + (keys in higher bins) >= need
/// (bin 0 if none), as the descending scan picks it; need becomes the count
/// still needed inside b, cnt the bin's size.
__device__ inline void TopKPickBin(const std::uint32_t* hist,
                                   std::uint32_t& need, std::uint32_t& bin,
                                   std::uint32_t& cnt) {
  const int lane = threadIdx.x;
  std::uint32_t v[8], sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = hist[255 - 8 * lane - i];
    sum += v[i];
  }
  std::uint32_t incl = sum;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t t = __shfl_up(incl, off, kWave);
    if (lane >= off)
      incl += t;
  }
  const std::uint32_t excl = incl - sum, want = need;
  // The first lane whose bins reach `want` (the last when none do).
  const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
  if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
    std::uint32_t acc = excl;
    int b = 255 - 8 * lane - 7;
    std::uint32_t c = v[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      if (acc + v[i] >= want) {
        b = 255 - 8 * lane - i;
        c = v[i];
        break;
      }
      acc += v[i];
    }
    need = want - acc;
    bin = static_cast<std::uint32_t>(b);
    cnt = c;
  }
}

/// One block (1024 threads) per row: radix-select the k-th largest key over
/// the causal prefix, then write every key above it and the lowest-index
/// ties in ascending index order. The first pass reads the row; the second
/// lists every key at or above its chosen bin in LDS, in index order (when
/// they fit), where the other three passes and the selection run.
__global__ __launch_bounds__(kTopKThreads) void TopKKernel(
    const float* __restrict__ score, int ld, int pos0, int k,
    std::int32_t* __restrict__ sel, std::int32_t* __restrict__ count) {
  __shared__ std::uint32_t hist[2][256];
  __shared__ std::uint32_t s_prefix, s_mask, s_need, s_bin, s_cnt, s_len, s_gt,
      s_ties, s_win;
  __shared__ std::uint32_t scan[64];
  __shared__ union {
    std::uint32_t hist12[4096];
    struct {
      std::uint32_t lkey[kTopKList];
      std::int32_t lidx[kTopKList];
    } list;
  } u;
  __shared__ std::int32_t s_out[kMaxKeys];
  static_assert(sizeof(hist) + sizeof(scan) + sizeof(u) + sizeof(s_out) + 36 <=
                    65536,
                "TopKKernel LDS");
  std::uint32_t* lkey = u.list.lkey;
  std::int32_t* lidx = u.list.lidx;
  const int t = blockIdx.x;
  const int n = pos0 + t + 1;
  const float* sr = score + static_cast<std::size_t>(t) * ld;
  std::int32_t* out = sel + static_cast<std::size_t>(t) * k;
  if (n <= k) {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
      out[i] = i;
    if (threadIdx.x == 0)
      count[t] = n;
    return;
  }
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const std::uint32_t below = (1u << lane) - 1u;
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_need = static_cast<std::uint32_t>(k);
  }
  const auto pick = [&](int shift, std::uint32_t bmask) {
    __syncthreads();
    if (threadIdx.x < 256)
      hist[0][threadIdx.x] += hist[1][threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kWave)
      TopKPickBin(hist[0], s_need, s_bin, s_cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
      s_prefix |= s_bin << shift;
      s_mask |= bmask << shift;
    }
    __syncthreads();
  };
  const auto clear = [&] {
    if (threadIdx.x < 512)
      hist[threadIdx.x >> 8][threadIdx.x & 255] = 0u;
    __syncthreads();
  };
  // Pass 0: 12-bit histogram (key >> 20, 4096 bins in union with lkey/lidx).
#pragma unroll
  for (int r = 0; r < 4; ++r)
    u.hist12[r * kTopKThreads + threadIdx.x] = 0u;
  __syncthreads();
  ForTopKKeys(sr, n,
              [&](std::uint32_t key) { atomicAdd(&u.hist12[key >> 20], 1u); });
  __syncthreads();
  {
    const int b0 = 4095 - (wave * 128 + lane * 4);
    std::uint32_t v[4], lsum = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = u.hist12[b0 - j];
      lsum += v[j];
    }
    std::uint32_t incl = lsum;
#pragma unroll
    for (int off = 1; off < kWave; off *= 2) {
      const std::uint32_t tmp = __shfl_up(incl, off, kWave);
      if (lane >= off)
        incl += tmp;
    }
    const std::uint32_t excl = incl - lsum;
    if (lane == kWave - 1)
      scan[wave] = incl;
    __syncthreads();
    if (wave == 0) {
      const std::uint32_t ws = scan[lane];
      std::uint32_t wi = ws;
#pragma unroll
      for (int off = 1; off < kWave; off *= 2) {
        const std::uint32_t tmp = __shfl_up(wi, off, kWave);
        if (lane >= off)
          wi += tmp;
      }
      const std::uint32_t want = s_need;
      const auto reach = static_cast<std::uint32_t>(__ballot(wi >= want));
      if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
        s_win = static_cast<std::uint32_t>(lane);
        s_need = want - (wi - ws);
      }
    }
    __syncthreads();
    if (wave == static_cast<int>(s_win)) {
      const std::uint32_t want = s_need;
      const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
      if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
        std::uint32_t acc = excl;
        int b = b0 - 3;
        std::uint32_t c = v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          if (acc + v[j] >= want) {
            b = b0 - j;
            c = v[j];
            break;
          }
          acc += v[j];
        }
        s_need = want - acc;
        s_bin = static_cast<std::uint32_t>(b);
        s_cnt = c;
        s_prefix = static_cast<std::uint32_t>(b) << 20;
        s_mask = 0xFFF00000u;
      }
    }
    __syncthreads();
  }
  std::uint32_t* h_w = hist[wave & 1];
  std::uint32_t* wave_ties = scan;
  std::uint32_t* wave_take = scan + 32;
  // Ascending compaction of one chunk of 1024 entries: take = gt, or eq with
  // a rank among the eq entries (from `tie_base`) below `ties`. Ranks inside
  // a wave come from ballots, across waves from the per-wave counts in LDS;
  // emit(pos) runs for each taken entry.
  const auto chunk = [&](bool gt, bool eq, std::uint32_t ties,
                         std::uint32_t& base, std::uint32_t& tie_base,
                         auto&& emit) {
    const std::uint32_t eq_mask = static_cast<std::uint32_t>(__ballot(eq));
    if (lane == 0)
      wave_ties[wave] = __popc(eq_mask);
    __syncthreads();
    std::uint32_t tie_rank = tie_base + __popc(eq_mask & below);
    std::uint32_t chunk_ties = 0;
    for (int w = 0; w < 32; ++w) {
      const std::uint32_t c = wave_ties[w];
      if (w < wave)
        tie_rank += c;
      chunk_ties += c;
    }
    const bool take = gt || (eq && tie_rank < ties);
    const std::uint32_t take_mask = static_cast<std::uint32_t>(__ballot(take));
    if (lane == 0)
      wave_take[wave] = __popc(take_mask);
    __syncthreads();
    std::uint32_t pos = base + __popc(take_mask & below);
    std::uint32_t chunk_taken = 0;
    for (int w = 0; w < 32; ++w) {
      const std::uint32_t c = wave_take[w];
      if (w < wave)
        pos += c;
      chunk_taken += c;
    }
    if (take)
      emit(pos);
    __syncthreads();
    base += chunk_taken;
    tie_base += chunk_ties;
  };
  // Every row key through chunk(), the next chunk's key loading meanwhile.
  const auto row_chunks = [&](auto&& per_key) {
    std::uint32_t key =
        static_cast<int>(threadIdx.x) < n ? OrderedKey(sr[threadIdx.x]) : 0u;
    for (int c = 0; c * 1024 < n; ++c) {
      const int i = c * 1024 + threadIdx.x;
      const int nx = i + 1024;
      const std::uint32_t next = nx < n ? OrderedKey(sr[nx]) : 0u;
      per_key(i, key);
      key = next;
    }
  };
  // The keys above the bin are all taken (k - s_need of them).
  const bool in_lds =
      k - static_cast<int>(s_need) + static_cast<int>(s_cnt) <= kTopKList;
  if (in_lds && k == kMaxKeys) {
    const std::uint32_t top = s_prefix;  // bin << 20
    if (threadIdx.x == 0)
      s_len = 0u;
    __syncthreads();
    const auto push_key = [&](int idx, std::uint32_t key, bool hit) {
      const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
      if (mask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(mask)));
        b = __shfl(b, 0, kWave);
        if (hit) {
          const std::uint32_t pos = b + __popc(mask & below);
          lkey[pos] = key;
          lidx[pos] = idx;
        }
      }
    };
    if ((reinterpret_cast<std::uintptr_t>(sr) & 15u) == 0u) {
      const int n4 = n >> 2;
      const int n4_end = (n4 + kTopKThreads - 1) & ~(kTopKThreads - 1);
      const float4* sr4 = reinterpret_cast<const float4*>(sr);
      for (int i4 = threadIdx.x; i4 < n4_end; i4 += kTopKThreads) {
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool ok = i4 < n4;
        if (ok)
          v = sr4[i4];
        const std::uint32_t k0 = ok ? OrderedKey(v.x) : 0u;
        const std::uint32_t k1 = ok ? OrderedKey(v.y) : 0u;
        const std::uint32_t k2 = ok ? OrderedKey(v.z) : 0u;
        const std::uint32_t k3 = ok ? OrderedKey(v.w) : 0u;
        const int bidx = i4 << 2;
        push_key(bidx + 0, k0, ok && k0 >= top);
        push_key(bidx + 1, k1, ok && k1 >= top);
        push_key(bidx + 2, k2, ok && k2 >= top);
        push_key(bidx + 3, k3, ok && k3 >= top);
      }
      const int i = (n4 << 2) + threadIdx.x;
      const bool ok = i < n;
      const std::uint32_t kt = ok ? OrderedKey(sr[i]) : 0u;
      push_key(i, kt, ok && kt >= top);
    } else {
      const int n_end = (n + kTopKThreads - 1) & ~(kTopKThreads - 1);
      for (int i = threadIdx.x; i < n_end; i += kTopKThreads) {
        const bool ok = i < n;
        const std::uint32_t kv = ok ? OrderedKey(sr[i]) : 0u;
        push_key(i, kv, ok && kv >= top);
      }
    }
    __syncthreads();
    const int nl = static_cast<int>(s_len);
    constexpr int kShifts[3] = {12, 4, 0};
    constexpr std::uint32_t kMasks[3] = {255u, 255u, 15u};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = kShifts[pass];
      const std::uint32_t bmask = kMasks[pass];
      clear();
      const std::uint32_t prefix = s_prefix, mask = s_mask;
      for (int j = threadIdx.x; j < nl; j += blockDim.x) {
        const std::uint32_t key = lkey[j];
        if ((key & mask) == prefix)
          atomicAdd(&h_w[(key >> shift) & bmask], 1u);
      }
      pick(shift, bmask);
    }
    const std::uint32_t pivot = s_prefix, ties = s_need;
    if (threadIdx.x == 0) {
      s_gt = 0u;
      s_ties = 0u;
    }
    __syncthreads();
    constexpr int kMaxPerThread = kTopKList / kTopKThreads;
    std::int32_t my_idx[kMaxPerThread];
    std::uint8_t my_cls[kMaxPerThread];
    std::uint32_t my_ties = 0u;
#pragma unroll
    for (int r = 0; r < kMaxPerThread; ++r) {
      const int j = r * kTopKThreads + threadIdx.x;
      if (j < nl) {
        const std::uint32_t key = lkey[j];
        my_idx[r] = lidx[j];
        my_cls[r] = key > pivot ? 1u : (key == pivot ? 2u : 0u);
        my_ties += (my_cls[r] == 2u);
      } else {
        my_idx[r] = 0;
        my_cls[r] = 0u;
      }
    }
    const std::uint32_t tie_wave_sum = [&] {
      std::uint32_t s = my_ties;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor(s, o, kWave);
      return s;
    }();
    if (lane == 0 && tie_wave_sum != 0u)
      atomicAdd(&s_ties, tie_wave_sum);
    __syncthreads();
    const std::uint32_t total_ties = s_ties;
    const auto push_out = [&](std::int32_t idx, bool hit) {
      const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
      if (mask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_gt, static_cast<std::uint32_t>(__popc(mask)));
        b = __shfl(b, 0, kWave);
        if (hit)
          s_out[b + __popc(mask & below)] = idx;
      }
    };
    if (total_ties == ties) {
#pragma unroll
      for (int r = 0; r < kMaxPerThread; ++r)
        push_out(my_idx[r], my_cls[r] != 0u);
    } else if (total_ties <= 4096u) {
      if (threadIdx.x == 0)
        s_len = 0u;
      __syncthreads();
      std::int32_t* tie_arr = reinterpret_cast<std::int32_t*>(lkey);
      const auto push_tie = [&](std::int32_t idx, bool hit) {
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
        if (mask != 0u) {
          std::uint32_t b = 0u;
          if (lane == 0)
            b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(mask)));
          b = __shfl(b, 0, kWave);
          if (hit)
            tie_arr[b + __popc(mask & below)] = idx;
        }
      };
#pragma unroll
      for (int r = 0; r < kMaxPerThread; ++r) {
        push_out(my_idx[r], my_cls[r] == 1u);
        push_tie(my_idx[r], my_cls[r] == 2u);
      }
      __syncthreads();
      for (int j = static_cast<int>(total_ties) + threadIdx.x; j < 4096;
           j += kTopKThreads)
        tie_arr[j] = 0x7fffffff;
      __syncthreads();
      BitonicSortI32<4096>(tie_arr);
      const std::uint32_t gt_cnt = s_gt;
      for (int j = threadIdx.x; j < static_cast<int>(ties); j += kTopKThreads)
        s_out[gt_cnt + j] = tie_arr[j];
    } else {
      // Ultra-rare (>4096 exact-value ties in the pivot bin): exact fallback.
      std::uint32_t base = 0, tie_base = 0;
      row_chunks([&](int i, std::uint32_t key) {
        chunk(i < n && key > pivot, i < n && key == pivot, ties, base, tie_base,
              [&](std::uint32_t pos) { out[pos] = i; });
      });
      if (threadIdx.x == 0)
        count[t] = static_cast<std::int32_t>(base);
      return;
    }
    __syncthreads();
    BitonicSortI32<kMaxKeys>(s_out);
    out[threadIdx.x] = s_out[threadIdx.x];
    out[threadIdx.x + 1024] = s_out[threadIdx.x + 1024];
    if (threadIdx.x == 0)
      count[t] = kMaxKeys;
    return;
  }
  if (in_lds) {
    const std::uint32_t top = s_prefix;  // bin << 20
    std::uint32_t len = 0, unused = 0;
    row_chunks([&](int i, std::uint32_t key) {
      chunk(i < n && key >= top, false, 0u, len, unused,
            [&](std::uint32_t pos) {
              lkey[pos] = key;
              lidx[pos] = i;
            });
    });
    const int nl = static_cast<int>(len);
    constexpr int kShifts[3] = {12, 4, 0};
    constexpr std::uint32_t kMasks[3] = {255u, 255u, 15u};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = kShifts[pass];
      const std::uint32_t bmask = kMasks[pass];
      clear();
      const std::uint32_t prefix = s_prefix, mask = s_mask;
      for (int j = threadIdx.x; j < nl; j += blockDim.x) {
        const std::uint32_t key = lkey[j];
        if ((key & mask) == prefix)
          atomicAdd(&h_w[(key >> shift) & bmask], 1u);
      }
      pick(shift, bmask);
    }
    const std::uint32_t pivot = s_prefix, ties = s_need;
    std::uint32_t base = 0, tie_base = 0;
    for (int j0 = 0; j0 < nl; j0 += 1024) {
      const int j = j0 + threadIdx.x;
      const std::uint32_t key = j < nl ? lkey[j] : 0u;
      const std::int32_t idx = j < nl ? lidx[j] : 0;
      chunk(j < nl && key > pivot, j < nl && key == pivot, ties, base, tie_base,
            [&](std::uint32_t pos) { out[pos] = idx; });
    }
    if (threadIdx.x == 0)
      count[t] = static_cast<std::int32_t>(base);
    return;
  }
  constexpr int kShifts[3] = {12, 4, 0};
  constexpr std::uint32_t kMasks[3] = {255u, 255u, 15u};
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = kShifts[pass];
    const std::uint32_t bmask = kMasks[pass];
    clear();
    const std::uint32_t prefix = s_prefix, mask = s_mask;
    ForTopKKeys(sr, n, [&](std::uint32_t key) {
      if ((key & mask) == prefix)
        atomicAdd(&h_w[(key >> shift) & bmask], 1u);
    });
    pick(shift, bmask);
  }
  const std::uint32_t pivot = s_prefix;
  const std::uint32_t ties = s_need;  // ties to take, lowest index first
  std::uint32_t base = 0, tie_base = 0;
  row_chunks([&](int i, std::uint32_t key) {
    chunk(i < n && key > pivot, i < n && key == pivot, ties, base, tie_base,
          [&](std::uint32_t pos) { out[pos] = i; });
  });
  if (threadIdx.x == 0)
    count[t] = static_cast<std::int32_t>(base);
}

constexpr int kTopKSplits = 32;
constexpr int kTopKSplitThreads = 256;

struct alignas(16) TopKSplitScratch {
  std::uint32_t split_hist[kTopKSplits][4096];
  std::uint32_t cand_key[kTopKList];
  std::int32_t cand_idx[kTopKList];
  std::uint32_t top;
  std::uint32_t need;
  std::uint32_t cnt;
  std::uint32_t in_lds;
  std::uint32_t cand_len;
  std::uint32_t pad[3];
};

/// Multi-block decode TopK Pass 0: grid (kTopKSplits, rows), 256 threads.
/// Each block builds a 12-bit histogram over its slice of row t in LDS and
/// writes it to scratch[t].split_hist[s].
__global__ __launch_bounds__(kTopKSplitThreads) void TopKSplitHistKernel(
    const float* __restrict__ score, int ld, int pos0,
    TopKSplitScratch* __restrict__ scratch) {
  __shared__ std::uint32_t hist12[4096];
  const int tid = threadIdx.x;
  const int s = blockIdx.x, t = blockIdx.y;
  const int n = pos0 + t + 1;
  const int per = ((n + kTopKSplits - 1) / kTopKSplits + 3) & ~3;
  const int beg = min(s * per, n);
  const int end = min(beg + per, n);
  const int len = end - beg;
#pragma unroll
  for (int r = 0; r < 16; ++r)
    hist12[r * kTopKSplitThreads + tid] = 0u;
  __syncthreads();
  const float* sr = score + static_cast<std::size_t>(t) * ld + beg;
  if (len > 0) {
    if ((reinterpret_cast<std::uintptr_t>(sr) & 15u) == 0u) {
      const int n4 = len >> 2;
      const float4* sr4 = reinterpret_cast<const float4*>(sr);
      for (int i4 = tid; i4 < n4; i4 += kTopKSplitThreads) {
        const float4 v = sr4[i4];
        atomicAdd(&hist12[OrderedKey(v.x) >> 20], 1u);
        atomicAdd(&hist12[OrderedKey(v.y) >> 20], 1u);
        atomicAdd(&hist12[OrderedKey(v.z) >> 20], 1u);
        atomicAdd(&hist12[OrderedKey(v.w) >> 20], 1u);
      }
      const int i = (n4 << 2) + tid;
      if (i < len)
        atomicAdd(&hist12[OrderedKey(sr[i]) >> 20], 1u);
    } else {
      for (int i = tid; i < len; i += kTopKSplitThreads)
        atomicAdd(&hist12[OrderedKey(sr[i]) >> 20], 1u);
    }
  }
  __syncthreads();
  std::uint32_t* dst = scratch[t].split_hist[s];
#pragma unroll
  for (int r = 0; r < 16; ++r)
    dst[r * kTopKSplitThreads + tid] = hist12[r * kTopKSplitThreads + tid];
}

/// Multi-block decode TopK Pass 0 reduce + pick: grid (rows), 1024 threads.
__global__ __launch_bounds__(kTopKThreads) void TopKSplitPickKernel(
    int k, TopKSplitScratch* __restrict__ scratch) {
  __shared__ std::uint32_t hist12[4096];
  __shared__ std::uint32_t scan[32], s_win, s_need;
  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  TopKSplitScratch* sc = &scratch[blockIdx.x];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int b = r * kTopKThreads + tid;
    std::uint32_t sum = 0u;
    for (int s = 0; s < kTopKSplits; ++s)
      sum += sc->split_hist[s][b];
    hist12[b] = sum;
  }
  __syncthreads();
  const int b0 = 4095 - (wave * 128 + lane * 4);
  std::uint32_t v[4], lsum = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = hist12[b0 - j];
    lsum += v[j];
  }
  std::uint32_t incl = lsum;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t tmp = __shfl_up(incl, off, kWave);
    if (lane >= off)
      incl += tmp;
  }
  const std::uint32_t excl = incl - lsum;
  if (lane == kWave - 1)
    scan[wave] = incl;
  __syncthreads();
  if (wave == 0) {
    const std::uint32_t ws = scan[lane];
    std::uint32_t wi = ws;
#pragma unroll
    for (int off = 1; off < kWave; off *= 2) {
      const std::uint32_t tmp = __shfl_up(wi, off, kWave);
      if (lane >= off)
        wi += tmp;
    }
    const std::uint32_t want = static_cast<std::uint32_t>(k);
    const auto reach = static_cast<std::uint32_t>(__ballot(wi >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      s_win = static_cast<std::uint32_t>(lane);
      s_need = want - (wi - ws);
    }
  }
  __syncthreads();
  if (wave == static_cast<int>(s_win)) {
    const std::uint32_t want = s_need;
    const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      std::uint32_t acc = excl;
      int b = b0 - 3;
      std::uint32_t c = v[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (acc + v[j] >= want) {
          b = b0 - j;
          c = v[j];
          break;
        }
        acc += v[j];
      }
      const std::uint32_t need = want - acc;
      sc->top = static_cast<std::uint32_t>(b) << 20;
      sc->need = need;
      sc->cnt = c;
      sc->in_lds =
          (k - static_cast<int>(need) + static_cast<int>(c) <= kTopKList) ? 1u
                                                                          : 0u;
      sc->cand_len = 0u;
    }
  }
}

/// Multi-block decode TopK candidate collection: grid (kTopKSplits, rows),
/// 256 threads. Collects all keys >= top into scratch[t].cand_{key,idx}.
__global__ __launch_bounds__(kTopKSplitThreads) void TopKSplitCollectKernel(
    const float* __restrict__ score, int ld, int pos0,
    TopKSplitScratch* __restrict__ scratch) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const std::uint32_t below = (1u << lane) - 1u;
  const int s = blockIdx.x, t = blockIdx.y;
  TopKSplitScratch* sc = &scratch[t];
  if (sc->in_lds == 0u)
    return;
  const std::uint32_t top = sc->top;
  const int n = pos0 + t + 1;
  const int per = ((n + kTopKSplits - 1) / kTopKSplits + 3) & ~3;
  const int beg = min(s * per, n);
  const int end = min(beg + per, n);
  const int len = end - beg;
  if (len <= 0)
    return;
  const float* sr = score + static_cast<std::size_t>(t) * ld + beg;
  std::uint32_t* ck = sc->cand_key;
  std::int32_t* ci = sc->cand_idx;
  const auto push_key = [&](int idx, std::uint32_t key, bool hit) {
    const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
    if (mask != 0u) {
      std::uint32_t b = 0u;
      if (lane == 0)
        b = atomicAdd(&sc->cand_len, static_cast<std::uint32_t>(__popc(mask)));
      b = __shfl(b, 0, kWave);
      if (hit) {
        const std::uint32_t pos = b + __popc(mask & below);
        ck[pos] = key;
        ci[pos] = idx;
      }
    }
  };
  if ((reinterpret_cast<std::uintptr_t>(sr) & 15u) == 0u) {
    const int n4 = len >> 2;
    const int n4_end = (n4 + kTopKSplitThreads - 1) & ~(kTopKSplitThreads - 1);
    const float4* sr4 = reinterpret_cast<const float4*>(sr);
    for (int i4 = tid; i4 < n4_end; i4 += kTopKSplitThreads) {
      float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
      const bool ok = i4 < n4;
      if (ok)
        v = sr4[i4];
      const std::uint32_t k0 = ok ? OrderedKey(v.x) : 0u;
      const std::uint32_t k1 = ok ? OrderedKey(v.y) : 0u;
      const std::uint32_t k2 = ok ? OrderedKey(v.z) : 0u;
      const std::uint32_t k3 = ok ? OrderedKey(v.w) : 0u;
      const int bidx = beg + (i4 << 2);
      push_key(bidx + 0, k0, ok && k0 >= top);
      push_key(bidx + 1, k1, ok && k1 >= top);
      push_key(bidx + 2, k2, ok && k2 >= top);
      push_key(bidx + 3, k3, ok && k3 >= top);
    }
    const int i = (n4 << 2) + tid;
    const bool ok = i < len;
    const std::uint32_t kt = ok ? OrderedKey(sr[i]) : 0u;
    push_key(beg + i, kt, ok && kt >= top);
  } else {
    const int n_end = (len + kTopKSplitThreads - 1) & ~(kTopKSplitThreads - 1);
    for (int i = tid; i < n_end; i += kTopKSplitThreads) {
      const bool ok = i < len;
      const std::uint32_t kv = ok ? OrderedKey(sr[i]) : 0u;
      push_key(beg + i, kv, ok && kv >= top);
    }
  }
}

/// Multi-block decode TopK finish: grid (rows), 1024 threads. Runs the exact
/// same 3 radix passes + tie handling + BitonicSortI32<kMaxKeys> as TopKKernel
/// over the <= kTopKList collected candidates (falling back to exact row scan
/// if !in_lds or total_ties > 4096).
__global__ __launch_bounds__(kTopKThreads) void TopKSplitFinishKernel(
    const float* __restrict__ score, int ld, int pos0, int k,
    std::int32_t* __restrict__ sel, std::int32_t* __restrict__ count,
    const TopKSplitScratch* __restrict__ scratch) {
  __shared__ std::uint32_t hist[2][256];
  __shared__ std::uint32_t s_prefix, s_mask, s_need, s_bin, s_cnt, s_len, s_gt,
      s_ties;
  __shared__ std::uint32_t scan[64];
  __shared__ std::uint32_t lkey[kTopKList];
  __shared__ std::int32_t lidx[kTopKList];
  __shared__ std::int32_t s_out[kMaxKeys];
  static_assert(sizeof(hist) + sizeof(scan) + sizeof(lkey) + sizeof(lidx) +
                        sizeof(s_out) + 32 <=
                    65536,
                "TopKSplitFinishKernel LDS");
  const int t = blockIdx.x;
  const int n = pos0 + t + 1;
  const float* sr = score + static_cast<std::size_t>(t) * ld;
  std::int32_t* out = sel + static_cast<std::size_t>(t) * k;
  const TopKSplitScratch* sc = &scratch[t];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const std::uint32_t below = (1u << lane) - 1u;
  std::uint32_t* h_w = hist[wave & 1];
  std::uint32_t* wave_ties = scan;
  std::uint32_t* wave_take = scan + 32;
  if (threadIdx.x == 0) {
    s_prefix = sc->top;
    s_mask = 0xFFF00000u;
    s_need = sc->need;
  }
  __syncthreads();
  const auto pick = [&](int shift, std::uint32_t bmask) {
    __syncthreads();
    if (threadIdx.x < 256)
      hist[0][threadIdx.x] += hist[1][threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kWave)
      TopKPickBin(hist[0], s_need, s_bin, s_cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
      s_prefix |= s_bin << shift;
      s_mask |= bmask << shift;
    }
    __syncthreads();
  };
  const auto clear = [&] {
    if (threadIdx.x < 512)
      hist[threadIdx.x >> 8][threadIdx.x & 255] = 0u;
    __syncthreads();
  };
  const auto chunk = [&](bool gt, bool eq, std::uint32_t ties,
                         std::uint32_t& base, std::uint32_t& tie_base,
                         auto&& emit) {
    const std::uint32_t eq_mask = static_cast<std::uint32_t>(__ballot(eq));
    if (lane == 0)
      wave_ties[wave] = __popc(eq_mask);
    __syncthreads();
    std::uint32_t tie_rank = tie_base + __popc(eq_mask & below);
    std::uint32_t chunk_ties = 0;
    for (int w = 0; w < 32; ++w) {
      const std::uint32_t c = wave_ties[w];
      if (w < wave)
        tie_rank += c;
      chunk_ties += c;
    }
    const bool take = gt || (eq && tie_rank < ties);
    const std::uint32_t take_mask = static_cast<std::uint32_t>(__ballot(take));
    if (lane == 0)
      wave_take[wave] = __popc(take_mask);
    __syncthreads();
    std::uint32_t pos = base + __popc(take_mask & below);
    std::uint32_t chunk_taken = 0;
    for (int w = 0; w < 32; ++w) {
      const std::uint32_t c = wave_take[w];
      if (w < wave)
        pos += c;
      chunk_taken += c;
    }
    if (take)
      emit(pos);
    __syncthreads();
    base += chunk_taken;
    tie_base += chunk_ties;
  };
  const auto row_chunks = [&](auto&& per_key) {
    std::uint32_t key =
        static_cast<int>(threadIdx.x) < n ? OrderedKey(sr[threadIdx.x]) : 0u;
    for (int c = 0; c * 1024 < n; ++c) {
      const int i = c * 1024 + threadIdx.x;
      const int nx = i + 1024;
      const std::uint32_t next = nx < n ? OrderedKey(sr[nx]) : 0u;
      per_key(i, key);
      key = next;
    }
  };
  constexpr int kShifts[3] = {12, 4, 0};
  constexpr std::uint32_t kMasks[3] = {255u, 255u, 15u};
  if (sc->in_lds != 0u) {
    const int nl = static_cast<int>(sc->cand_len);
    for (int j = threadIdx.x; j < nl; j += kTopKThreads) {
      lkey[j] = sc->cand_key[j];
      lidx[j] = sc->cand_idx[j];
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = kShifts[pass];
      const std::uint32_t bmask = kMasks[pass];
      clear();
      const std::uint32_t prefix = s_prefix, mask = s_mask;
      for (int j = threadIdx.x; j < nl; j += blockDim.x) {
        const std::uint32_t key = lkey[j];
        if ((key & mask) == prefix)
          atomicAdd(&h_w[(key >> shift) & bmask], 1u);
      }
      pick(shift, bmask);
    }
    const std::uint32_t pivot = s_prefix, ties = s_need;
    if (threadIdx.x == 0) {
      s_gt = 0u;
      s_ties = 0u;
    }
    __syncthreads();
    constexpr int kMaxPerThread = kTopKList / kTopKThreads;
    std::int32_t my_idx[kMaxPerThread];
    std::uint8_t my_cls[kMaxPerThread];
    std::uint32_t my_ties = 0u;
#pragma unroll
    for (int r = 0; r < kMaxPerThread; ++r) {
      const int j = r * kTopKThreads + threadIdx.x;
      if (j < nl) {
        const std::uint32_t key = lkey[j];
        my_idx[r] = lidx[j];
        my_cls[r] = key > pivot ? 1u : (key == pivot ? 2u : 0u);
        my_ties += (my_cls[r] == 2u);
      } else {
        my_idx[r] = 0;
        my_cls[r] = 0u;
      }
    }
    const std::uint32_t tie_wave_sum = [&] {
      std::uint32_t s = my_ties;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor(s, o, kWave);
      return s;
    }();
    if (lane == 0 && tie_wave_sum != 0u)
      atomicAdd(&s_ties, tie_wave_sum);
    __syncthreads();
    const std::uint32_t total_ties = s_ties;
    const auto push_out = [&](std::int32_t idx, bool hit) {
      const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
      if (mask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_gt, static_cast<std::uint32_t>(__popc(mask)));
        b = __shfl(b, 0, kWave);
        if (hit)
          s_out[b + __popc(mask & below)] = idx;
      }
    };
    if (total_ties == ties) {
#pragma unroll
      for (int r = 0; r < kMaxPerThread; ++r)
        push_out(my_idx[r], my_cls[r] != 0u);
    } else if (total_ties <= 4096u) {
      if (threadIdx.x == 0)
        s_len = 0u;
      __syncthreads();
      std::int32_t* tie_arr = reinterpret_cast<std::int32_t*>(lkey);
      const auto push_tie = [&](std::int32_t idx, bool hit) {
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
        if (mask != 0u) {
          std::uint32_t b = 0u;
          if (lane == 0)
            b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(mask)));
          b = __shfl(b, 0, kWave);
          if (hit)
            tie_arr[b + __popc(mask & below)] = idx;
        }
      };
#pragma unroll
      for (int r = 0; r < kMaxPerThread; ++r) {
        push_out(my_idx[r], my_cls[r] == 1u);
        push_tie(my_idx[r], my_cls[r] == 2u);
      }
      __syncthreads();
      for (int j = static_cast<int>(total_ties) + threadIdx.x; j < 4096;
           j += kTopKThreads)
        tie_arr[j] = 0x7fffffff;
      __syncthreads();
      BitonicSortI32<4096>(tie_arr);
      const std::uint32_t gt_cnt = s_gt;
      for (int j = threadIdx.x; j < static_cast<int>(ties); j += kTopKThreads)
        s_out[gt_cnt + j] = tie_arr[j];
    } else {
      std::uint32_t base = 0, tie_base = 0;
      row_chunks([&](int i, std::uint32_t key) {
        chunk(i < n && key > pivot, i < n && key == pivot, ties, base, tie_base,
              [&](std::uint32_t pos) { out[pos] = i; });
      });
      if (threadIdx.x == 0)
        count[t] = static_cast<std::int32_t>(base);
      return;
    }
    __syncthreads();
    BitonicSortI32<kMaxKeys>(s_out);
    out[threadIdx.x] = s_out[threadIdx.x];
    out[threadIdx.x + 1024] = s_out[threadIdx.x + 1024];
    if (threadIdx.x == 0)
      count[t] = kMaxKeys;
    return;
  }
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = kShifts[pass];
    const std::uint32_t bmask = kMasks[pass];
    clear();
    const std::uint32_t prefix = s_prefix, mask = s_mask;
    ForTopKKeys(sr, n, [&](std::uint32_t key) {
      if ((key & mask) == prefix)
        atomicAdd(&h_w[(key >> shift) & bmask], 1u);
    });
    pick(shift, bmask);
  }
  const std::uint32_t pivot = s_prefix;
  const std::uint32_t ties = s_need;
  std::uint32_t base = 0, tie_base = 0;
  row_chunks([&](int i, std::uint32_t key) {
    chunk(i < n && key > pivot, i < n && key == pivot, ties, base, tie_base,
          [&](std::uint32_t pos) { out[pos] = i; });
  });
  if (threadIdx.x == 0)
    count[t] = static_cast<std::int32_t>(base);
}

/// Stage 1 of filtered long-context prefill indexer: score `n_sample_tiles`
/// distinct 16-key tiles strictly below `pos0` (first 256 sink tiles, last 256
/// local tiles, and uniformly spaced middle tiles) into score[t][0..S).
__global__ __launch_bounds__(256, 3) void IndexerScoreMmaSampleKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int p0_tiles, int n_sample_tiles, int rows,
    float* __restrict__ score, int ld_sample) {
  __shared__
      __attribute__((aligned(16))) _Float16 qs[kIdxTileTokens][kIdxQStride];
  __shared__ float ws[kIdxTileTokens][kIdxHeads];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int t0 = blockIdx.x * kIdxTileTokens;
  for (int i = tid; i < kIdxTileTokens * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(t0 + tt, rows - 1)) * kIdxHeads *
                kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < kIdxTileTokens * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(t0 + tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  __syncthreads();
  const int row_base = t0 + hi;
  const std::size_t step2 = static_cast<std::size_t>(ld_sample) * 2;
  const int mid_src = p0_tiles - 512;
  const int mid_dst = n_sample_tiles - 512;
  for (int tile = 0; tile < kIdxTileKeys / 16 / 8; ++tile) {
    const int g = blockIdx.y * (kIdxTileKeys / 16) + wave * 4 + tile;
    if (g >= n_sample_tiles)
      break;
    int key_tile;
    if (g < 256)
      key_tile = g;
    else if (g >= n_sample_tiles - 256)
      key_tile = p0_tiles - (n_sample_tiles - g);
    else
      key_tile = 256 + static_cast<int>(
                           (static_cast<std::int64_t>(g - 256) * mid_src) /
                           mid_dst);
    const int k0 = key_tile * 16;
    const __half* kr =
        keys + static_cast<std::size_t>(k0 + ln) * kIdxDim;
    v16h b[kIdxDim / 16];
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st)
      b[st] = *reinterpret_cast<const v16h*>(kr + st * 16);
    float total0[8] = {}, total1[8] = {};
#pragma nounroll
    for (int h = 0; h < kIdxHeads; ++h) {
      v8f acc0 = {}, acc1 = {};
#pragma unroll
      for (int st = 0; st < kIdxDim / 16; ++st) {
        const v16h a0 =
            *reinterpret_cast<const v16h*>(&qs[ln][h * kIdxDim + st * 16]);
        const v16h a1 =
            *reinterpret_cast<const v16h*>(&qs[16 + ln][h * kIdxDim + st * 16]);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b[st], acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b[st], acc1);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float w0 = ws[2 * e + hi][h];
        const float w1 = ws[16 + 2 * e + hi][h];
        total0[e] = fmaf(fmaxf(acc0[e], 0.0f), w0, total0[e]);
        total1[e] = fmaf(fmaxf(acc1[e], 0.0f), w1, total1[e]);
      }
    }
    float* sp = score + static_cast<std::size_t>(row_base) * ld_sample +
                g * 16 + ln;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      if (row_base + 2 * e < rows)
        *sp = total0[e];
      sp += step2;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      if (row_base + 16 + 2 * e < rows)
        *sp = total1[e];
      sp += step2;
    }
  }
}

/// Stage 1b: find a rigorous lower bound `lb_out[t]` (12-bit, or 20-bit when
/// the 12-bit cutoff bin has >4096 entries) on the k-th largest OrderedKey
/// among `n_sample` sampled scores; also zeros `cand_count_out[t]` and
/// `overflow_out`.
__global__ __launch_bounds__(kTopKThreads) void TopKThresholdKernel(
    const float* __restrict__ score, int ld_sample, int n_sample, int k,
    std::uint32_t* __restrict__ lb_out,
    std::uint32_t* __restrict__ cand_count_out,
    std::uint32_t* __restrict__ overflow_out) {
  __shared__ std::uint32_t hist12[4096];
  __shared__ std::uint32_t hist8[2][256];
  __shared__ std::uint32_t scan[32];
  __shared__ std::uint32_t s_prefix, s_need, s_bin, s_cnt, s_win;
  const int t = blockIdx.x;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const float* sr = score + static_cast<std::size_t>(t) * ld_sample;
  for (int i = threadIdx.x; i < 4096; i += kTopKThreads)
    hist12[i] = 0u;
  if (threadIdx.x == 0)
    s_need = static_cast<std::uint32_t>(k);
  __syncthreads();
  ForTopKKeys(sr, n_sample,
              [&](std::uint32_t key) { atomicAdd(&hist12[key >> 20], 1u); });
  __syncthreads();
  const int b0 = 4095 - 4 * threadIdx.x;
  std::uint32_t v[4], sum = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = hist12[b0 - j];
    sum += v[j];
  }
  std::uint32_t incl = sum;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t tmp = __shfl_up(incl, off, kWave);
    if (lane >= off)
      incl += tmp;
  }
  const std::uint32_t excl = incl - sum;
  if (lane == kWave - 1)
    scan[wave] = incl;
  __syncthreads();
  if (wave == 0) {
    const std::uint32_t ws = scan[lane];
    std::uint32_t wi = ws;
#pragma unroll
    for (int off = 1; off < kWave; off *= 2) {
      const std::uint32_t tmp = __shfl_up(wi, off, kWave);
      if (lane >= off)
        wi += tmp;
    }
    const std::uint32_t want = s_need;
    const auto reach = static_cast<std::uint32_t>(__ballot(wi >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      s_win = static_cast<std::uint32_t>(lane);
      s_need = want - (wi - ws);
    }
  }
  __syncthreads();
  if (wave == static_cast<int>(s_win)) {
    const std::uint32_t want = s_need;
    const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      std::uint32_t acc = excl;
      int b = b0 - 3;
      std::uint32_t c = v[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (acc + v[j] >= want) {
          b = b0 - j;
          c = v[j];
          break;
        }
        acc += v[j];
      }
      s_need = want - acc;
      s_bin = static_cast<std::uint32_t>(b);
      s_cnt = c;
      s_prefix = static_cast<std::uint32_t>(b) << 20;
    }
  }
  __syncthreads();
  // Always refine to 20 bits so the lower bound is tight (eliminates excess
  // candidates when the 12-bit bucket is wide).
  if (threadIdx.x < 512)
    hist8[threadIdx.x >> 8][threadIdx.x & 255] = 0u;
  __syncthreads();
  const std::uint32_t prefix = s_prefix;
  std::uint32_t* h_w = hist8[wave & 1];
  ForTopKKeys(sr, n_sample, [&](std::uint32_t key) {
    if ((key & 0xFFF00000u) == prefix)
      atomicAdd(&h_w[(key >> 12) & 255u], 1u);
  });
  __syncthreads();
  if (threadIdx.x < 256)
    hist8[0][threadIdx.x] += hist8[1][threadIdx.x];
  __syncthreads();
  if (threadIdx.x < kWave)
    TopKPickBin(hist8[0], s_need, s_bin, s_cnt);
  __syncthreads();
  if (threadIdx.x == 0)
    s_prefix |= s_bin << 12;
  __syncthreads();
  if (threadIdx.x == 0) {
    lb_out[t] = s_prefix;
    cand_count_out[t] = 0u;
    if (t == 0)
      *overflow_out = 0u;
  }
}

constexpr int kFilterSplits = 16;
constexpr int kDecodeFilterSplits = 64;

/// Stage 2: exact WMMA indexer scoring over all [0..n_kv) keys with zero
/// global atomics. Each block (bx, split) owns a strided 1/kFilterSplits slice
/// of key tiles and compacts passing (OrderedKey, key_idx) pairs into its own
/// disjoint cand[(t * kFilterSplits + split) * per_split + ...] lane using
/// per-block LDS counters.
__global__ __launch_bounds__(256, 3) void IndexerScoreMmaFilterKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int n_kv, int pos0, int rows,
    const std::uint32_t* __restrict__ lb, uint2* __restrict__ cand,
    int per_split, std::uint32_t* __restrict__ split_count,
    std::uint32_t* __restrict__ overflow) {
  __shared__
      __attribute__((aligned(16))) _Float16 qs[kIdxTileTokens][kIdxQStride];
  __shared__ float ws[kIdxTileTokens][kIdxHeads];
  __shared__ std::uint32_t lbs[kIdxTileTokens];
  __shared__ float lbf[kIdxTileTokens];
  __shared__ std::uint32_t lds_cnt[kIdxTileTokens];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int t0 = blockIdx.x * kIdxTileTokens;
  const int split = blockIdx.y;
  const int last_key = pos0 + min(t0 + kIdxTileTokens - 1, rows - 1);
  for (int i = tid; i < kIdxTileTokens * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(t0 + tt, rows - 1)) * kIdxHeads *
                kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < kIdxTileTokens * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(t0 + tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  if (tid < kIdxTileTokens) {
    const std::uint32_t lk = lb[min(t0 + tid, rows - 1)];
    lbs[tid] = lk;
    lbf[tid] =
        __uint_as_float((lk & 0x80000000u) ? (lk & 0x7FFFFFFFu) : ~lk);
    lds_cnt[tid] = 0u;
  }
  __syncthreads();
  const std::uint32_t below16 = (1u << ln) - 1u;
  const int n_kblocks =
      (min(n_kv, last_key + 1) + kIdxTileKeys - 1) / kIdxTileKeys;
  const int n_tiles_per_wave = kIdxTileKeys / 16 / 8;  // 4
  const auto load_b2 = [&](int k0a, v16h (&b0)[kIdxDim / 16],
                           v16h (&b1)[kIdxDim / 16]) {
    const __half* kra =
        keys + static_cast<std::size_t>(min(k0a + ln, n_kv - 1)) * kIdxDim;
    const __half* krb =
        keys + static_cast<std::size_t>(min(k0a + 16 + ln, n_kv - 1)) * kIdxDim;
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st) {
      b0[st] = *reinterpret_cast<const v16h*>(kra + st * 16);
      b1[st] = *reinterpret_cast<const v16h*>(krb + st * 16);
    }
  };
  if (split < n_kblocks) {
    v16h b0[kIdxDim / 16], b1[kIdxDim / 16];
    const int first_k0 = split * kIdxTileKeys + wave * 4 * 16;
    if (first_k0 < n_kv && first_k0 <= last_key)
      load_b2(first_k0, b0, b1);
    for (int kb = split; kb < n_kblocks; kb += kFilterSplits) {
      const int k0 = kb * kIdxTileKeys + wave * 4 * 16;
      if (k0 >= n_kv || k0 > last_key)
        break;
      for (int pair = 0; pair < n_tiles_per_wave / 2; ++pair) {
        const int k0a = k0 + pair * 32;
        if (k0a >= n_kv || k0a > last_key)
          break;
        const int k0b = k0a + 16;
        const bool has_b = (k0b < n_kv) && (k0b <= last_key);
        float t0a[8] = {}, t1a[8] = {};
        float t0b[8] = {}, t1b[8] = {};
#pragma nounroll
        for (int h = 0; h < kIdxHeads; ++h) {
          v8f acc0a = {}, acc1a = {}, acc0b = {}, acc1b = {};
#pragma unroll
          for (int st = 0; st < kIdxDim / 16; ++st) {
            const v16h a0 =
                *reinterpret_cast<const v16h*>(&qs[ln][h * kIdxDim + st * 16]);
            const v16h a1 = *reinterpret_cast<const v16h*>(
                &qs[16 + ln][h * kIdxDim + st * 16]);
            __builtin_amdgcn_sched_barrier(0);
            acc0a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0[st],
                                                               acc0a);
            acc0b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1[st],
                                                               acc0b);
            acc1a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0[st],
                                                               acc1a);
            acc1b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1[st],
                                                               acc1b);
            __builtin_amdgcn_sched_barrier(0);
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float w0 = ws[2 * e + hi][h];
            const float w1 = ws[16 + 2 * e + hi][h];
            t0a[e] = fmaf(fmaxf(acc0a[e], 0.0f), w0, t0a[e]);
            t1a[e] = fmaf(fmaxf(acc1a[e], 0.0f), w1, t1a[e]);
            t0b[e] = fmaf(fmaxf(acc0b[e], 0.0f), w0, t0b[e]);
            t1b[e] = fmaf(fmaxf(acc1b[e], 0.0f), w1, t1b[e]);
          }
        }
        const int next_k0a =
            (pair + 1 < n_tiles_per_wave / 2)
                ? (k0a + 32)
                : ((kb + kFilterSplits) * kIdxTileKeys + wave * 4 * 16);
        if (next_k0a < n_kv && next_k0a <= last_key)
          load_b2(next_k0a, b0, b1);
        const auto emit_tile = [&](int key, const float (&total0)[8],
                                   const float (&total1)[8]) {
          bool any0 = false, any1 = false;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            any0 = any0 || (total0[e] >= lbf[2 * e + hi]);
            any1 = any1 || (total1[e] >= lbf[16 + 2 * e + hi]);
          }
          const auto emit = [&](int t_local, float val) {
            const int t = t0 + t_local;
            const bool ok = (key < n_kv) && (t < rows) && (key <= pos0 + t);
            const std::uint32_t k_ord = ok ? OrderedKey(val) : 0u;
            const bool pass = ok && (k_ord >= lbs[t_local]);
            const std::uint32_t mask =
                static_cast<std::uint32_t>(__ballot(pass));
            const std::uint32_t hm = hi ? (mask >> 16) : (mask & 0xFFFFu);
            if (hm != 0u) {
              std::uint32_t base = 0u;
              if (ln == 0)
                base = atomicAdd(&lds_cnt[t_local],
                                 static_cast<std::uint32_t>(__popc(hm)));
              base = __shfl(base, hi * 16, kWave);
              if (pass) {
                const std::uint32_t pos =
                    base + static_cast<std::uint32_t>(__popc(hm & below16));
                if (pos < static_cast<std::uint32_t>(per_split))
                  cand[(static_cast<std::size_t>(t) * kFilterSplits + split) *
                           per_split +
                       pos] =
                      make_uint2(k_ord, static_cast<std::uint32_t>(key));
                else
                  *overflow = 1u;
              }
            }
          };
          if (__ballot(any0) != 0u) {
#pragma nounroll
            for (int e = 0; e < 8; ++e)
              emit(2 * e + hi, total0[e]);
          }
          if (__ballot(any1) != 0u) {
#pragma nounroll
            for (int e = 0; e < 8; ++e)
              emit(16 + 2 * e + hi, total1[e]);
          }
        };
        emit_tile(k0a + ln, t0a, t1a);
        if (has_b)
          emit_tile(k0b + ln, t0b, t1b);
      }
    }
  }
  __syncthreads();
  if (tid < kIdxTileTokens && t0 + tid < rows)
    split_count[(t0 + tid) * kFilterSplits + split] = lds_cnt[tid];
}

/// Decode Stage 1a: score `n_sample_tiles` (each 16 keys) for rows <= 8 using
/// the exact same F16 WMMA arithmetic as IndexerScoreDecodeMmaKernel.
__global__ __launch_bounds__(256, 4) void IndexerScoreDecodeSampleKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int p0_tiles, int n_sample_tiles, int rows,
    float* __restrict__ score, int ld_sample) {
  __shared__ __attribute__((aligned(16))) _Float16 qs[8][kIdxQStride];
  __shared__ float ws[8][kIdxHeads];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  for (int i = tid; i < 8 * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(tt, rows - 1)) * kIdxHeads * kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < 8 * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  __syncthreads();
  const std::size_t step2 = static_cast<std::size_t>(ld_sample) * 2;
  const int mid_src = p0_tiles - 512;
  const int mid_dst = n_sample_tiles - 512;
  for (int tile = 0; tile < kIdxTileKeys / 16 / 8; ++tile) {
    const int g = blockIdx.y * (kIdxTileKeys / 16) + wave * 4 + tile;
    if (g >= n_sample_tiles)
      break;
    int key_tile;
    if (g < 256)
      key_tile = g;
    else if (g >= n_sample_tiles - 256)
      key_tile = p0_tiles - (n_sample_tiles - g);
    else
      key_tile = 256 + static_cast<int>(
                           (static_cast<std::int64_t>(g - 256) * mid_src) /
                           mid_dst);
    const int k0 = key_tile * 16;
    const __half* kr = keys + static_cast<std::size_t>(k0 + ln) * kIdxDim;
    v16h b[kIdxDim / 16];
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st)
      b[st] = *reinterpret_cast<const v16h*>(kr + st * 16);
    float total[4] = {};
#pragma nounroll
    for (int h = 0; h < kIdxHeads; ++h) {
      v8f acc = {};
#pragma unroll
      for (int st = 0; st < kIdxDim / 16; ++st) {
        const v16h a =
            *reinterpret_cast<const v16h*>(&qs[ln & 7][h * kIdxDim + st * 16]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[st], acc);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float w0 = ws[2 * e + hi][h];
        total[e] = fmaf(fmaxf(acc[e], 0.0f), w0, total[e]);
      }
    }
    float* sp = score + static_cast<std::size_t>(hi) * ld_sample + g * 16 + ln;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (hi + 2 * e < rows)
        *sp = total[e];
      sp += step2;
    }
  }
}

/// Decode Stage 2: exact WMMA indexer scoring over all [0..n_kv) keys for
/// rows <= 8 across kDecodeFilterSplits blocks, emitting only keys >= lb[t].
__global__ __launch_bounds__(256, 4) void IndexerScoreDecodeMmaFilterKernel(
    const float* __restrict__ q, const float* __restrict__ w, float w_scale,
    const __half* __restrict__ keys, int n_kv, int pos0, int rows,
    const std::uint32_t* __restrict__ lb, uint2* __restrict__ cand,
    int per_split, std::uint32_t* __restrict__ split_count,
    std::uint32_t* __restrict__ overflow, int tree_mode) {
  __shared__ __attribute__((aligned(16))) _Float16 qs[8][kIdxQStride];
  __shared__ float ws[8][kIdxHeads];
  __shared__ std::uint32_t lbs[8];
  __shared__ float lbf[8];
  __shared__ std::uint32_t lds_cnt[8];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int ln = lane & 15, hi = lane >> 4;
  const int split = blockIdx.y;
  const int last_key = pos0 + rows - 1;
  for (int i = tid; i < 8 * (kIdxHeads * kIdxDim / 4); i += 256) {
    const int tt = i >> 7;
    const int d = (i & 127) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(min(tt, rows - 1)) * kIdxHeads * kIdxDim +
        d);
    qs[tt][d + 0] = static_cast<_Float16>(v.x);
    qs[tt][d + 1] = static_cast<_Float16>(v.y);
    qs[tt][d + 2] = static_cast<_Float16>(v.z);
    qs[tt][d + 3] = static_cast<_Float16>(v.w);
  }
  if (tid < 8 * kIdxHeads) {
    const int tt = tid / kIdxHeads, h = tid % kIdxHeads;
    ws[tt][h] = w[min(tt, rows - 1) * kIdxHeads + h] * w_scale;
  }
  if (tid < 8) {
    const std::uint32_t lk = lb[min(tid, rows - 1)];
    lbs[tid] = lk;
    lbf[tid] =
        __uint_as_float((lk & 0x80000000u) ? (lk & 0x7FFFFFFFu) : ~lk);
    lds_cnt[tid] = 0u;
  }
  __syncthreads();
  const std::uint32_t below16 = (1u << ln) - 1u;
  const int n_kblocks =
      (min(n_kv, last_key + 1) + kIdxTileKeys - 1) / kIdxTileKeys;
  const int n_tiles_per_wave = kIdxTileKeys / 16 / 8;  // 4
  const auto load_b = [&](int k0, v16h (&b)[kIdxDim / 16]) {
    const __half* kr =
        keys + static_cast<std::size_t>(min(k0 + ln, n_kv - 1)) * kIdxDim;
#pragma unroll
    for (int st = 0; st < kIdxDim / 16; ++st)
      b[st] = *reinterpret_cast<const v16h*>(kr + st * 16);
  };
  if (split < n_kblocks) {
    int k0 = split * kIdxTileKeys + wave * 4 * 16;
    v16h b[kIdxDim / 16];
    if (k0 < n_kv && k0 <= last_key)
      load_b(k0, b);
    for (int kb = split; kb < n_kblocks; kb += kDecodeFilterSplits) {
      k0 = kb * kIdxTileKeys + wave * 4 * 16;
      if (k0 >= n_kv || k0 > last_key)
        break;
      for (int tile = 0; tile < n_tiles_per_wave; ++tile) {
        if (k0 >= n_kv || k0 > last_key)
          break;
        float total[4] = {};
#pragma nounroll
        for (int h = 0; h < kIdxHeads; ++h) {
          v8f acc = {};
#pragma unroll
          for (int st = 0; st < kIdxDim / 16; ++st) {
            const v16h a = *reinterpret_cast<const v16h*>(
                &qs[ln & 7][h * kIdxDim + st * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[st], acc);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float w0 = ws[2 * e + hi][h];
            total[e] = fmaf(fmaxf(acc[e], 0.0f), w0, total[e]);
          }
        }
        const int key = k0 + ln;
        const int next_k0 = (tile + 1 < n_tiles_per_wave)
                                ? (k0 + 16)
                                : ((kb + kDecodeFilterSplits) * kIdxTileKeys +
                                   wave * 4 * 16);
        if (next_k0 < n_kv && next_k0 <= last_key)
          load_b(next_k0, b);
        bool any = false;
#pragma unroll
        for (int e = 0; e < 4; ++e)
          any = any || (total[e] >= lbf[2 * e + hi]);
        if (__ballot(any) != 0u) {
#pragma nounroll
          for (int e = 0; e < 4; ++e) {
            const int t_local = 2 * e + hi;
            const bool ok = (key < n_kv) && (t_local < rows) &&
                            (key <= pos0 + t_local) &&
                            !TreeMasked(tree_mode, t_local, pos0, key);
            const std::uint32_t k_ord = ok ? OrderedKey(total[e]) : 0u;
            const bool pass = ok && (k_ord >= lbs[t_local]);
            const std::uint32_t mask =
                static_cast<std::uint32_t>(__ballot(pass));
            const std::uint32_t hm = hi ? (mask >> 16) : (mask & 0xFFFFu);
            if (hm != 0u) {
              std::uint32_t base = 0u;
              if (ln == 0)
                base = atomicAdd(&lds_cnt[t_local],
                                 static_cast<std::uint32_t>(__popc(hm)));
              base = __shfl(base, hi * 16, kWave);
              if (pass) {
                const std::uint32_t pos =
                    base + static_cast<std::uint32_t>(__popc(hm & below16));
                if (pos < static_cast<std::uint32_t>(per_split))
                  cand[(static_cast<std::size_t>(t_local) *
                            kDecodeFilterSplits +
                        split) *
                           per_split +
                       pos] =
                      make_uint2(k_ord, static_cast<std::uint32_t>(key));
                else
                  *overflow = 1u;
              }
            }
          }
        }
        k0 = next_k0;
      }
    }
  }
  __syncthreads();
  if (tid < rows)
    split_count[tid * kDecodeFilterSplits + split] = lds_cnt[tid];
}

/// Stage 3: exact Top-2048 over the kSplits per-token candidate lists
/// `cand[(t * kSplits + sp) * per_split + 0..split_count[...])`.
template<int kSplits>
__global__ __launch_bounds__(kTopKThreads) void TopKCandKernel(
    const uint2* __restrict__ cand, int per_split,
    const std::uint32_t* __restrict__ split_count,
    std::uint32_t* __restrict__ overflow, int k, std::int32_t* __restrict__ sel,
    std::int32_t* __restrict__ count) {
  __shared__ std::uint32_t hist[2][256];
  __shared__ std::uint32_t s_prefix, s_mask, s_need, s_bin, s_cnt, s_len, s_win,
      s_gt;
  __shared__ std::uint32_t scan[32];
  __shared__ int scnt[kSplits];
  __shared__ std::uint32_t lkey[kTopKList];
  __shared__ std::int32_t lidx[kTopKList];
  __shared__ std::int32_t s_out[kMaxKeys];
  static_assert(sizeof(hist) + sizeof(scan) + sizeof(scnt) + sizeof(lkey) +
                        sizeof(lidx) + sizeof(s_out) + 32 <=
                    65536,
                "TopKCandKernel LDS");
  static_assert(kTopKList >= 4096, "hist12 and tie_arr fit in lkey");
  std::uint32_t* hist12 = lkey;
  if (*overflow != 0u)
    return;
  const int t = blockIdx.x;
  if (threadIdx.x < kSplits)
    scnt[threadIdx.x] = static_cast<int>(split_count[t * kSplits + threadIdx.x]);
  __syncthreads();
  int total_n = 0;
  for (int sp = 0; sp < kSplits; ++sp) {
    if (scnt[sp] > per_split) {
      if (threadIdx.x == 0)
        *overflow = 1u;
      return;
    }
    total_n += scnt[sp];
  }
  if (total_n < k || k != kMaxKeys) {
    if (threadIdx.x == 0)
      *overflow = 1u;
    return;
  }
  std::int32_t* out = sel + static_cast<std::size_t>(t) * k;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const std::uint32_t below = (1u << lane) - 1u;
  for (int i = threadIdx.x; i < 4096; i += kTopKThreads)
    hist12[i] = 0u;
  if (threadIdx.x == 0)
    s_need = static_cast<std::uint32_t>(k);
  __syncthreads();
  for (int sp = 0; sp < kSplits; ++sp) {
    const uint2* cr =
        cand + (static_cast<std::size_t>(t) * kSplits + sp) * per_split;
    const int n = scnt[sp];
    for (int i = threadIdx.x; i < n; i += kTopKThreads)
      atomicAdd(&hist12[cr[i].x >> 20], 1u);
  }
  __syncthreads();
  const int b0 = 4095 - 4 * threadIdx.x;
  std::uint32_t v[4], sum = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = hist12[b0 - j];
    sum += v[j];
  }
  std::uint32_t incl = sum;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t tmp = __shfl_up(incl, off, kWave);
    if (lane >= off)
      incl += tmp;
  }
  const std::uint32_t excl = incl - sum;
  if (lane == kWave - 1)
    scan[wave] = incl;
  __syncthreads();
  if (wave == 0) {
    const std::uint32_t ws = scan[lane];
    std::uint32_t wi = ws;
#pragma unroll
    for (int off = 1; off < kWave; off *= 2) {
      const std::uint32_t tmp = __shfl_up(wi, off, kWave);
      if (lane >= off)
        wi += tmp;
    }
    const std::uint32_t want = s_need;
    const auto reach = static_cast<std::uint32_t>(__ballot(wi >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      s_win = static_cast<std::uint32_t>(lane);
      s_need = want - (wi - ws);
    }
  }
  __syncthreads();
  if (wave == static_cast<int>(s_win)) {
    const std::uint32_t want = s_need;
    const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
    if (lane == (reach != 0 ? __ffs(reach) - 1 : kWave - 1)) {
      std::uint32_t acc = excl;
      int b = b0 - 3;
      std::uint32_t c = v[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (acc + v[j] >= want) {
          b = b0 - j;
          c = v[j];
          break;
        }
        acc += v[j];
      }
      s_need = want - acc;
      s_bin = static_cast<std::uint32_t>(b);
      s_cnt = c;
      s_prefix = static_cast<std::uint32_t>(b) << 20;
      s_mask = 0xFFF00000u;
    }
  }
  __syncthreads();
  const bool in_lds =
      k - static_cast<int>(s_need) + static_cast<int>(s_cnt) <= kTopKList;
  std::uint32_t* h_w = hist[wave & 1];
  constexpr int kShifts[3] = {12, 4, 0};
  constexpr std::uint32_t kMasks[3] = {255u, 255u, 15u};
  if (in_lds) {
    const std::uint32_t top = s_prefix;
    if (threadIdx.x == 0)
      s_len = 0u;
    __syncthreads();
    for (int sp = 0; sp < kSplits; ++sp) {
      const uint2* cr =
          cand + (static_cast<std::size_t>(t) * kSplits + sp) * per_split;
      const int n = scnt[sp];
      const int n_end = (n + kTopKThreads - 1) & ~(kTopKThreads - 1);
      for (int i = threadIdx.x; i < n_end; i += kTopKThreads) {
        const bool valid = i < n;
        const uint2 e = valid ? cr[i] : make_uint2(0u, 0u);
        const bool hit = valid && e.x >= top;
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(hit));
        if (mask != 0u) {
          std::uint32_t b = 0u;
          if (lane == 0)
            b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(mask)));
          b = __shfl(b, 0, kWave);
          if (hit) {
            const std::uint32_t pos = b + __popc(mask & below);
            lkey[pos] = e.x;
            lidx[pos] = static_cast<std::int32_t>(e.y);
          }
        }
      }
    }
    __syncthreads();
    const int nl = static_cast<int>(s_len);
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = kShifts[pass];
      const std::uint32_t bmask = kMasks[pass];
      if (threadIdx.x < 512)
        hist[threadIdx.x >> 8][threadIdx.x & 255] = 0u;
      __syncthreads();
      const std::uint32_t prefix = s_prefix, mask = s_mask;
      for (int j = threadIdx.x; j < nl; j += kTopKThreads) {
        const std::uint32_t key = lkey[j];
        if ((key & mask) == prefix)
          atomicAdd(&h_w[(key >> shift) & bmask], 1u);
      }
      __syncthreads();
      if (threadIdx.x < 256)
        hist[0][threadIdx.x] += hist[1][threadIdx.x];
      __syncthreads();
      if (threadIdx.x < kWave)
        TopKPickBin(hist[0], s_need, s_bin, s_cnt);
      __syncthreads();
      if (threadIdx.x == 0) {
        s_prefix |= s_bin << shift;
        s_mask |= bmask << shift;
      }
      __syncthreads();
    }
    const std::uint32_t pivot = s_prefix;
    const std::uint32_t ties = s_need;
    const std::uint32_t total_ties = s_cnt;
    if (total_ties > 4096u) {
      if (threadIdx.x == 0)
        *overflow = 1u;
      return;
    }
    constexpr int kMaxPerThread =
        (kTopKList + kTopKThreads - 1) / kTopKThreads;
    std::uint8_t my_cls[kMaxPerThread];
    std::int32_t my_idx[kMaxPerThread];
#pragma unroll
    for (int r = 0; r < kMaxPerThread; ++r) {
      const int j = threadIdx.x + r * kTopKThreads;
      if (j < nl) {
        const std::uint32_t key = lkey[j];
        my_cls[r] = key > pivot ? 1u : (key == pivot ? 2u : 0u);
        my_idx[r] = lidx[j];
      } else {
        my_cls[r] = 0u;
        my_idx[r] = 0;
      }
    }
    __syncthreads();
    auto* tie_arr = reinterpret_cast<std::int32_t*>(lkey);
    if (threadIdx.x == 0) {
      s_gt = 0u;
      s_len = 0u;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kMaxPerThread; ++r) {
      const bool is_gt = my_cls[r] == 1u;
      const bool is_eq = my_cls[r] == 2u;
      const std::uint32_t gmask = static_cast<std::uint32_t>(__ballot(is_gt));
      if (gmask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_gt, static_cast<std::uint32_t>(__popc(gmask)));
        b = __shfl(b, 0, kWave);
        if (is_gt)
          s_out[b + __popc(gmask & below)] = my_idx[r];
      }
      const std::uint32_t emask = static_cast<std::uint32_t>(__ballot(is_eq));
      if (emask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(emask)));
        b = __shfl(b, 0, kWave);
        if (is_eq)
          tie_arr[b + __popc(emask & below)] = my_idx[r];
      }
    }
    __syncthreads();
    const std::uint32_t gt_cnt = s_gt;
    if (total_ties > ties) {
      for (int j = static_cast<int>(total_ties) + threadIdx.x; j < 4096;
           j += kTopKThreads)
        tie_arr[j] = 0x7fffffff;
      __syncthreads();
      BitonicSortI32<4096>(tie_arr);
    }
    for (int j = threadIdx.x; j < static_cast<int>(ties); j += kTopKThreads)
      s_out[gt_cnt + j] = tie_arr[j];
    __syncthreads();
    BitonicSortI32<kMaxKeys>(s_out);
    out[threadIdx.x] = s_out[threadIdx.x];
    out[threadIdx.x + 1024] = s_out[threadIdx.x + 1024];
    if (threadIdx.x == 0)
      count[t] = kMaxKeys;
    return;
  }
  // !in_lds: refine directly over `cand` (3 radix passes) without overflowing.
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = kShifts[pass];
    const std::uint32_t bmask = kMasks[pass];
    if (threadIdx.x < 512)
      hist[threadIdx.x >> 8][threadIdx.x & 255] = 0u;
    __syncthreads();
    const std::uint32_t prefix = s_prefix, mask = s_mask;
    for (int sp = 0; sp < kSplits; ++sp) {
      const uint2* cr =
          cand + (static_cast<std::size_t>(t) * kSplits + sp) * per_split;
      const int n = scnt[sp];
      for (int i = threadIdx.x; i < n; i += kTopKThreads) {
        const std::uint32_t key = cr[i].x;
        if ((key & mask) == prefix)
          atomicAdd(&h_w[(key >> shift) & bmask], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x < 256)
      hist[0][threadIdx.x] += hist[1][threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kWave)
      TopKPickBin(hist[0], s_need, s_bin, s_cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
      s_prefix |= s_bin << shift;
      s_mask |= bmask << shift;
    }
    __syncthreads();
  }
  const std::uint32_t pivot = s_prefix;
  const std::uint32_t ties = s_need;
  const std::uint32_t total_ties = s_cnt;
  if (total_ties > 4096u) {
    if (threadIdx.x == 0)
      *overflow = 1u;
    return;
  }
  auto* tie_arr = reinterpret_cast<std::int32_t*>(lkey);
  if (threadIdx.x == 0) {
    s_gt = 0u;
    s_len = 0u;
  }
  __syncthreads();
  for (int sp = 0; sp < kSplits; ++sp) {
    const uint2* cr =
        cand + (static_cast<std::size_t>(t) * kSplits + sp) * per_split;
    const int n = scnt[sp];
    const int n_end = (n + kTopKThreads - 1) & ~(kTopKThreads - 1);
    for (int i = threadIdx.x; i < n_end; i += kTopKThreads) {
      const bool valid = i < n;
      const uint2 e = valid ? cr[i] : make_uint2(0u, 0u);
      const bool is_gt = valid && e.x > pivot;
      const bool is_eq = valid && e.x == pivot;
      const std::uint32_t gmask = static_cast<std::uint32_t>(__ballot(is_gt));
      if (gmask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_gt, static_cast<std::uint32_t>(__popc(gmask)));
        b = __shfl(b, 0, kWave);
        if (is_gt)
          s_out[b + __popc(gmask & below)] = static_cast<std::int32_t>(e.y);
      }
      const std::uint32_t emask = static_cast<std::uint32_t>(__ballot(is_eq));
      if (emask != 0u) {
        std::uint32_t b = 0u;
        if (lane == 0)
          b = atomicAdd(&s_len, static_cast<std::uint32_t>(__popc(emask)));
        b = __shfl(b, 0, kWave);
        if (is_eq)
          tie_arr[b + __popc(emask & below)] = static_cast<std::int32_t>(e.y);
      }
    }
  }
  __syncthreads();
  const std::uint32_t gt_cnt = s_gt;
  if (total_ties > ties) {
    for (int j = static_cast<int>(total_ties) + threadIdx.x; j < 4096;
         j += kTopKThreads)
      tie_arr[j] = 0x7fffffff;
    __syncthreads();
    BitonicSortI32<4096>(tie_arr);
  }
  for (int j = threadIdx.x; j < static_cast<int>(ties); j += kTopKThreads)
    s_out[gt_cnt + j] = tie_arr[j];
  __syncthreads();
  BitonicSortI32<kMaxKeys>(s_out);
  out[threadIdx.x] = s_out[threadIdx.x];
  out[threadIdx.x + 1024] = s_out[threadIdx.x + 1024];
  if (threadIdx.x == 0)
    count[t] = kMaxKeys;
}

/// grid (heads, rows), 256 threads: scores of the token's keys in LDS, a
/// softmax, then thread d sums p_j v_j[d] over the keys in order.
__global__ __launch_bounds__(256) void AttentionKernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, float* __restrict__ out,
    int ldo, int tree_mode) {
  __shared__ float p[kMaxKeys];
  __shared__ float red[32];
  const int h = blockIdx.x, t = blockIdx.y;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int n = sel != nullptr ? count[t] : pos0 + t + 1;
  const std::int32_t* ids =
      sel != nullptr ? sel + static_cast<std::size_t>(t) * sel_ld : nullptr;
  const float* qr = q + static_cast<std::size_t>(t) * ldq + h * kHeadDim;
  float qv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    qv[i] = qr[lane * 8 + i];
  // Each key's dot as one in-order chain; kQkKeys keys per wave in flight.
  constexpr int kQkKeys = 4;
  for (int j0 = wave; j0 < n; j0 += 8 * kQkKeys) {
    uint4 kv[kQkKeys];
#pragma unroll
    for (int u = 0; u < kQkKeys; ++u) {
      const int j = min(j0 + 8 * u, n - 1);
      const int key = ids != nullptr ? ids[j] : j;
      kv[u] = *reinterpret_cast<const uint4*>(
          kc + static_cast<std::size_t>(key) * kHeadDim + lane * 8);
    }
#pragma unroll
    for (int u = 0; u < kQkKeys; ++u) {
      const __half* kr = reinterpret_cast<const __half*>(&kv[u]);
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dot = fmaf(qv[i], __half2float(kr[i]), dot);
      dot = WaveSum(dot);
      const int j = j0 + 8 * u;
      if (lane == 0 && j < n) {
        const int key = ids != nullptr ? ids[j] : j;
        p[j] = TreeMasked(tree_mode, t, pos0, key) ? -INFINITY
                                                   : dot * (1.0f / 16.0f);
      }
    }
  }
  __syncthreads();
  float m = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    m = fmaxf(m, p[j]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    m = fmaxf(m, __shfl_xor(m, o, kWave));
  if (lane == 0)
    red[wave] = m;
  __syncthreads();
  m = red[0];
  for (int w = 1; w < 8; ++w)
    m = fmaxf(m, red[w]);
  __syncthreads();
  float sum = 0.0f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float e = expf(p[j] - m);
    p[j] = e;
    sum += e;
  }
  sum = BlockSum(sum, red);
  __syncthreads();
  const float inv = 1.0f / sum;
  const int dd = threadIdx.x;
  // In key order; the value loads run kPvKeys keys ahead of the chain.
  constexpr int kPvKeys = 16;
  float acc = 0.0f;
  int j = 0;
  for (; j + kPvKeys <= n; j += kPvKeys) {
    __half v[kPvKeys];
#pragma unroll
    for (int u = 0; u < kPvKeys; ++u) {
      const int key = ids != nullptr ? ids[j + u] : j + u;
      v[u] = vc[static_cast<std::size_t>(key) * kHeadDim + dd];
    }
#pragma unroll
    for (int u = 0; u < kPvKeys; ++u)
      acc = fmaf(p[j + u], __half2float(v[u]), acc);
  }
  for (; j < n; ++j) {
    const int key = ids != nullptr ? ids[j] : j;
    acc = fmaf(p[j],
               __half2float(vc[static_cast<std::size_t>(key) * kHeadDim + dd]),
               acc);
  }
  out[static_cast<std::size_t>(t) * ldo + h * kHeadDim + dd] = acc * inv;
}

/// Split-KV GQA-16 decode attention: each block covers ALL 16 query heads
/// for a slice of the token's keys, reading each K and V row ONCE (16x less
/// KV traffic than AttentionKernel). Tiles of 16 keys, online softmax.
constexpr int kAttnSplitTile = 16;
constexpr int kAttnSplitStride = kHeadDim + 2;  // m, l, acc[256]

__global__ __launch_bounds__(256) void AttentionSplitKernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, int splits, int rows,
    float* __restrict__ part, int tree_mode) {
  __shared__ __attribute__((aligned(16))) __half ks[kAttnSplitTile]
                                                   [kHeadDim + 8];
  __shared__ float scores[kHeads][kAttnSplitTile + 1];
  __shared__ int key_s[kAttnSplitTile];
  __shared__ float m_s[kHeads];
  __shared__ float l_s[kHeads];
  __shared__ float corr_s[kHeads];

  const int sp = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int n = sel != nullptr ? count[t] : pos0 + t + 1;
  const int chunk = max(64, (n + splits - 1) / splits);
  const int j_begin = sp * chunk;
  const int j_end = min(n, j_begin + chunk);
  float* out_base = part + (static_cast<std::size_t>(sp) * rows + t) * kHeads *
                               kAttnSplitStride;

  if (j_begin >= j_end) {
    if (tid < kHeads) {
      out_base[tid * kAttnSplitStride] = -INFINITY;
      out_base[tid * kAttnSplitStride + 1] = 0.0f;
    }
#pragma unroll
    for (int h = 0; h < kHeads; ++h)
      out_base[h * kAttnSplitStride + 2 + tid] = 0.0f;
    return;
  }

  const std::int32_t* ids =
      sel != nullptr ? sel + static_cast<std::size_t>(t) * sel_ld : nullptr;
  const float* qr = q + static_cast<std::size_t>(t) * ldq;
  // Each wave (0..7) holds 2 query heads for QK; lane l owns dims l*8..l*8+7.
  float qv[2][8];
#pragma unroll
  for (int hi = 0; hi < 2; ++hi) {
    const float* qh = qr + (2 * wave + hi) * kHeadDim + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      qv[hi][i] = qh[i];
  }
  if (tid < kHeads) {
    m_s[tid] = -INFINITY;
    l_s[tid] = 0.0f;
  }
  float acc[kHeads] = {};
  const int row_k = tid / 32;        // 0..7
  const int col_d = (tid % 32) * 8;  // 0, 8, ..., 248

  for (int j0 = j_begin; j0 < j_end; j0 += kAttnSplitTile) {
    const int u_count = min(kAttnSplitTile, j_end - j0);
    if (tid < u_count) {
      const int j = j0 + tid;
      key_s[tid] = ids != nullptr ? ids[j] : j;
    }
    __syncthreads();
    if (row_k < u_count)
      *reinterpret_cast<uint4*>(&ks[row_k][col_d]) =
          *reinterpret_cast<const uint4*>(
              kc + static_cast<std::size_t>(key_s[row_k]) * kHeadDim + col_d);
    if (row_k + 8 < u_count)
      *reinterpret_cast<uint4*>(&ks[row_k + 8][col_d]) =
          *reinterpret_cast<const uint4*>(
              kc + static_cast<std::size_t>(key_s[row_k + 8]) * kHeadDim +
              col_d);
    __syncthreads();

    for (int u = 0; u < u_count; ++u) {
      const uint4 kv = *reinterpret_cast<const uint4*>(&ks[u][lane * 8]);
      const __half* kh = reinterpret_cast<const __half*>(&kv);
      float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float kf = __half2float(kh[i]);
        d0 = fmaf(qv[0][i], kf, d0);
        d1 = fmaf(qv[1][i], kf, d1);
      }
      d0 = WaveSum(d0);
      d1 = WaveSum(d1);
      if (lane == 0) {
        const bool masked = TreeMasked(tree_mode, t, pos0, key_s[u]);
        scores[2 * wave][u] = masked ? -INFINITY : d0 * (1.0f / 16.0f);
        scores[2 * wave + 1][u] = masked ? -INFINITY : d1 * (1.0f / 16.0f);
      }
    }
    __syncthreads();

    if (tid < kHeads) {
      float mt = -INFINITY;
      for (int u = 0; u < u_count; ++u)
        mt = fmaxf(mt, scores[tid][u]);
      const float m_old = m_s[tid];
      const float m_new = fmaxf(m_old, mt);
      const float corr = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
      float ls = 0.0f;
      for (int u = 0; u < u_count; ++u) {
        const float p = expf(scores[tid][u] - m_new);
        scores[tid][u] = p;
        ls += p;
      }
      corr_s[tid] = corr;
      m_s[tid] = m_new;
      l_s[tid] = l_s[tid] * corr + ls;
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < kHeads; ++h)
      acc[h] *= corr_s[h];
    for (int u = 0; u < u_count; ++u) {
      const float vf = __half2float(
          vc[static_cast<std::size_t>(key_s[u]) * kHeadDim + tid]);
#pragma unroll
      for (int h = 0; h < kHeads; ++h)
        acc[h] = fmaf(scores[h][u], vf, acc[h]);
    }
    __syncthreads();
  }

  if (tid < kHeads) {
    out_base[tid * kAttnSplitStride] = m_s[tid];
    out_base[tid * kAttnSplitStride + 1] = l_s[tid];
  }
#pragma unroll
  for (int h = 0; h < kHeads; ++h)
    out_base[h * kAttnSplitStride + 2 + tid] = acc[h];
}

__global__ __launch_bounds__(256) void AttentionCombineKernel(
    const float* __restrict__ part, int splits, int rows,
    float* __restrict__ out, int ldo) {
  __shared__ float ms[32];
  __shared__ float ls[32];
  __shared__ float ws[32];
  const int h = blockIdx.x, t = blockIdx.y, dd = threadIdx.x;
  if (dd < splits) {
    const float* p = part + (static_cast<std::size_t>(dd) * rows + t) * kHeads *
                                kAttnSplitStride +
                     h * kAttnSplitStride;
    ms[dd] = p[0];
    ls[dd] = p[1];
  }
  __syncthreads();
  if (dd == 0) {
    float mm = -INFINITY;
    for (int s = 0; s < splits; ++s)
      mm = fmaxf(mm, ms[s]);
    float tot = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float w = (mm == -INFINITY || ms[s] == -INFINITY)
                          ? 0.0f
                          : expf(ms[s] - mm);
      ws[s] = w;
      tot += ls[s] * w;
    }
    ms[0] = tot > 0.0f ? 1.0f / tot : 0.0f;
  }
  __syncthreads();
  float acc = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float w = ws[s];
    if (w == 0.0f)
      continue;
    const float* p = part + (static_cast<std::size_t>(s) * rows + t) * kHeads *
                                kAttnSplitStride +
                     h * kAttnSplitStride;
    acc = fmaf(p[2 + dd], w, acc);
  }
  out[static_cast<std::size_t>(t) * ldo + h * kHeadDim + dd] = acc * ms[0];
}

// ---- MoE -------------------------------------------------------------------

constexpr int kExperts = 512, kUsed = 10, kLatent = 768, kExpertFf = 4096;

/// RouterSelectKernel's selection for prompt passes, one wave per token:
/// lane l holds experts l + 32 j, and ten rounds of a wave argmax (ties to
/// the lower expert) pick the experts in order.
constexpr int kRouterPerLane = kExperts / kWave;
constexpr int kRouterRankRows = 64;  // RouterSelect's rank-kernel widths
__global__ __launch_bounds__(256) void RouterSelectWaveKernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    float scale, std::int32_t* __restrict__ ids, float* __restrict__ weights,
    int rows) {
  const int lane = threadIdx.x % kWave;
  const int t = blockIdx.x * (256 / kWave) + threadIdx.x / kWave;
  if (t >= rows)
    return;
  float p[kRouterPerLane], key[kRouterPerLane];
#pragma unroll
  for (int j = 0; j < kRouterPerLane; ++j) {
    const int e = lane + kWave * j;
    p[j] = 1.0f /
           (1.0f + expf(-logits[static_cast<std::size_t>(t) * kExperts + e]));
    key[j] = p[j] + bias[e];
  }
  int sel[kUsed];
  float sp[kUsed];
#pragma unroll
  for (int r = 0; r < kUsed; ++r) {
    float v = key[0], pv = p[0];
    int i = lane;
#pragma unroll
    for (int j = 1; j < kRouterPerLane; ++j)
      if (key[j] > v) {
        v = key[j];
        pv = p[j];
        i = lane + kWave * j;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(v, o, kWave);
      const float op = __shfl_xor(pv, o, kWave);
      const int oi = __shfl_xor(i, o, kWave);
      if (ov > v || (ov == v && oi < i)) {
        v = ov;
        pv = op;
        i = oi;
      }
    }
    sel[r] = i;
    sp[r] = pv;
    if (i % kWave == lane) {
#pragma unroll
      for (int j = 0; j < kRouterPerLane; ++j)
        if (j == i / kWave)
          key[j] = -INFINITY;
    }
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (int r = 0; r < kUsed; ++r)
      sum += sp[r];
    sum = fmaxf(sum, 6.103515625e-5f);
    for (int r = 0; r < kUsed; ++r) {
      ids[t * kUsed + r] = sel[r];
      weights[t * kUsed + r] = (sp[r] / sum) * scale;
    }
  }
}

/// Router selection of token t (block t): thread e holds expert e (sigmoid
/// score p, key p + bias); its rank is the count of experts ahead of it
/// (larger key, or the same key and a lower index), and the kUsed first
/// ranks are the selection in order, their weights p / sum(p) * scale with
/// the sum taken in rank order.
__global__ __launch_bounds__(kExperts) void RouterSelectKernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    float scale, std::int32_t* __restrict__ ids, float* __restrict__ weights) {
  __shared__ float4 skey[kExperts / 4];
  __shared__ int sel[kUsed];
  __shared__ float sp[kUsed];
  const int t = blockIdx.x, e = threadIdx.x;
  const float p =
      1.0f / (1.0f + expf(-logits[static_cast<std::size_t>(t) * kExperts + e]));
  const float key = p + bias[e];
  reinterpret_cast<float*>(skey)[e] = key;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int j = 0; j < kExperts / 4; ++j) {
    const float4 k4 = skey[j];
    rank += (k4.x > key || (k4.x == key && 4 * j + 0 < e)) ? 1 : 0;
    rank += (k4.y > key || (k4.y == key && 4 * j + 1 < e)) ? 1 : 0;
    rank += (k4.z > key || (k4.z == key && 4 * j + 2 < e)) ? 1 : 0;
    rank += (k4.w > key || (k4.w == key && 4 * j + 3 < e)) ? 1 : 0;
  }
  if (rank < kUsed) {
    sel[rank] = e;
    sp[rank] = p;
  }
  __syncthreads();
  if (e == 0) {
    float sum = 0.0f;
    for (int r = 0; r < kUsed; ++r)
      sum += sp[r];
    sum = fmaxf(sum, 6.103515625e-5f);
    for (int r = 0; r < kUsed; ++r) {
      ids[t * kUsed + r] = sel[r];
      weights[t * kUsed + r] = (sp[r] / sum) * scale;
    }
  }
}

/// Dot of one 32-value MXFP4 block with x[0..32).
__device__ inline float Mxfp4Dot(uint4 u, std::uint32_t e, const float* x) {
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const std::uint32_t b = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
    s = fmaf(Fp4(b & 15u), x[i], s);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const std::uint32_t b = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
    s = fmaf(Fp4(b >> 4), x[16 + i], s);
  }
  return s * E8m0Half(e);
}

/// Decode MoE over the chunk-major experts (Mxfp4Index): lane l of each of
/// the block's kWaves waves takes row row0 + l, and wave w the chunks w,
/// w + kWaves, ... (a wave's loads of one chunk: 32 rows' 64 contiguous
/// bytes each, 2 KiB); every lane reads the same x. The waves' partial sums
/// are added in wave order. Every decode path (one token, verify rows,
/// batched sessions) runs these. kRaw: streamed experts, read from
/// table[e] in their GGUF layout (qs, ex and e2 unused), with the same
/// arithmetic.
template<int kRows, int kK, int kWaves, bool kE2 = false, bool kRaw = false>
__device__ inline float MoeRowDot(const std::uint8_t* __restrict__ qs,
                                  const std::uint8_t* __restrict__ ex,
                                  const uint2* __restrict__ e2, int e, int row0,
                                  const float* __restrict__ x,
                                  const void* const* __restrict__ table = {}) {
  constexpr int kb = kK / 32, nc = kb / 4;
  static_assert(nc % kWaves == 0, "chunks split evenly across waves");
  static_assert(!(kE2 && kRaw), "streamed experts keep their exponents");
  __shared__ float part[kWaves][kWave];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row = row0 + lane;
  uint2 pk{};
  unsigned base_e = 0;
  if constexpr (kE2) {
    pk = e2[static_cast<std::size_t>(e) * kRows + row];
    base_e = pk.x & 0xFFu;
  }
  const std::uint8_t* raw = nullptr;
  if constexpr (kRaw)
    raw = static_cast<const std::uint8_t*>(table[e]);
  float acc = 0.0f;
#pragma unroll
  for (int c = wave; c < nc; c += kWaves) {
    if constexpr (kRaw) {
      const std::uint8_t* ch = RawMxfp4Chunk(raw, row, c, kb);
      const unsigned eb = RawMxfp4E(ch);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc += Mxfp4Dot(RawMxfp4Q(ch, j), (eb >> (8 * j)) & 0xFFu,
                        x + (4 * c + j) * 32);
      continue;
    }
    const std::size_t i = Mxfp4Index(e, row, 4 * c, kRows, kb);
    const uint4* q = reinterpret_cast<const uint4*>(qs + i * 16);
    if constexpr (kE2) {
      const unsigned cd = (c < 3) ? (pk.x >> (8 + 8 * c))
                                  : (pk.y >> (8 * (c - 3)));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc += Mxfp4Dot(q[j], base_e + ((cd >> (2 * j)) & 3u),
                        x + (4 * c + j) * 32);
    } else {
      const unsigned eb = *reinterpret_cast<const unsigned*>(ex + i);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc += Mxfp4Dot(q[j], (eb >> (8 * j)) & 0xFFu, x + (4 * c + j) * 32);
    }
  }
  part[wave][lane] = acc;
  __syncthreads();
  float v = part[0][lane];
#pragma unroll
  for (int w = 1; w < kWaves; ++w)
    v += part[w][lane];
  return v;
}

constexpr int kMoeUpWaves = 2, kMoeUpGroupWaves = 1, kMoeDownWaves = 16;

/// Most (row, slot) entries of one expert a grouped MoE block runs.
constexpr int kMoeGroup = 8;

/// The entries of ids[0..n) a grouped MoE block runs, to `entry` (LDS):
/// block `y` leads when entry y is occurrence 0, kMoeGroup, 2 kMoeGroup, ...
/// of its expert, and then takes that occurrence and the next ones of the
/// expert (at most kMoeGroup, ascending). Returns their count, 0 when y
/// does not lead (uniform across the block).
template<int M, bool kOneWave = false>
__device__ inline int MoeGroupEntries(const std::int32_t* __restrict__ ids,
                                      int n, int y, int* entry, int* count) {
  if (threadIdx.x == 0) {
    const int e = ids[y];
    int occ = 0;
    for (int j = 0; j < y; ++j)
      occ += ids[j] == e;
    int m = 0;
    if (occ % M == 0)
      for (int j = y; j < n && m < M; ++j)
        if (ids[j] == e)
          entry[m++] = j;
    *count = m;
  }
  if constexpr (kOneWave)
    __syncwarp();
  else
    __syncthreads();
  return *count;
}

/// MoeRowDot of one expert for the `m` (<= M) inputs x[p]: each
/// output has the arithmetic of its own MoeRowDot (Mxfp4Dot's FMA order,
/// the same chunk and wave sums), the weights read and decoded once.
template<int kRows, int kK, int kWaves, int M = kMoeGroup, bool kE2 = false,
         bool kRaw = false>
__device__ inline void MoeRowDotGroup(const std::uint8_t* __restrict__ qs,
                                      const std::uint8_t* __restrict__ ex,
                                      const uint2* __restrict__ e2, int e,
                                      int row0, const float* const* x, int m,
                                      float* v,
                                      const void* const* __restrict__ table = {}) {
  constexpr int kb = kK / 32, nc = kb / 4;
  static_assert(nc % kWaves == 0, "chunks split evenly across waves");
  static_assert(!(kE2 && kRaw), "streamed experts keep their exponents");
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int row = row0 + lane;
  uint2 pk{};
  unsigned base_e = 0;
  if constexpr (kE2) {
    pk = e2[static_cast<std::size_t>(e) * kRows + row];
    base_e = pk.x & 0xFFu;
  }
  // Chunk c of the row: its 4 blocks' bytes and (unless kE2) exponents.
  const std::uint8_t* raw = nullptr;
  if constexpr (kRaw)
    raw = static_cast<const std::uint8_t*>(table[e]);
  const auto load = [&](int c, uint4* qv) -> unsigned {
    if constexpr (kRaw) {
      const std::uint8_t* ch = RawMxfp4Chunk(raw, row, c, kb);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        qv[j] = RawMxfp4Q(ch, j);
      return RawMxfp4E(ch);
    } else {
      const std::size_t i = Mxfp4Index(e, row, 4 * c, kRows, kb);
      const uint4* q = reinterpret_cast<const uint4*>(qs + i * 16);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        qv[j] = q[j];
      return kE2 ? 0u : *reinterpret_cast<const unsigned*>(ex + i);
    }
  };
  if constexpr (kWaves == 1) {
    static_assert(nc % 2 == 0, "even chunks");
    float acc0[M] = {};
    float acc1[M] = {};
    for (int c = 0; c < nc; ++c) {
      uint4 qv[4];
      const unsigned eb = load(c, qv);
      const unsigned cd =
          kE2 ? ((c < 3) ? (pk.x >> (8 + 8 * c)) : (pk.y >> (8 * (c - 3))))
              : 0u;
      float* dst = (c & 1) ? acc1 : acc0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t w4[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
        float wv[32];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          const std::uint32_t byte = (w4[t / 4] >> (8 * (t % 4))) & 0xFFu;
          wv[t] = Fp4(byte & 15u);
          wv[16 + t] = Fp4(byte >> 4);
        }
        const float scale =
            E8m0Half(kE2 ? (base_e + ((cd >> (2 * j)) & 3u))
                         : ((eb >> (8 * j)) & 0xFFu));
#pragma unroll
        for (int p = 0; p < M; ++p) {
          if (p >= m)
            break;
          const float* xp = x[p] + (4 * c + j) * 32;
          float sum = 0.0f;
#pragma unroll
          for (int t = 0; t < 32; ++t)
            sum = fmaf(wv[t], xp[t], sum);
          dst[p] += sum * scale;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < M; ++p)
      v[p] = acc0[p] + acc1[p];
  } else {
    __shared__ float part[kWaves][M][kWave];
    float acc[M] = {};
    for (int c = wave; c < nc; c += kWaves) {
      uint4 qv[4];
      const unsigned eb = load(c, qv);
      const unsigned cd =
          kE2 ? ((c < 3) ? (pk.x >> (8 + 8 * c)) : (pk.y >> (8 * (c - 3))))
              : 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t w4[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
        float wv[32];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          const std::uint32_t byte = (w4[t / 4] >> (8 * (t % 4))) & 0xFFu;
          wv[t] = Fp4(byte & 15u);
          wv[16 + t] = Fp4(byte >> 4);
        }
        const float scale =
            E8m0Half(kE2 ? (base_e + ((cd >> (2 * j)) & 3u))
                         : ((eb >> (8 * j)) & 0xFFu));
#pragma unroll
        for (int p = 0; p < M; ++p) {
          if (p >= m)
            break;
          const float* xp = x[p] + (4 * c + j) * 32;
          float sum = 0.0f;
#pragma unroll
          for (int t = 0; t < 32; ++t)
            sum = fmaf(wv[t], xp[t], sum);
          acc[p] += sum * scale;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < M; ++p)
      part[wave][p][lane] = acc[p];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < M; ++p) {
      float s = part[0][p][lane];
#pragma unroll
      for (int w = 1; w < kWaves; ++w)
        s += part[w][p][lane];
      v[p] = s;
    }
  }
}

/// MoeUpKernel over the entries grouped by expert: grid (4096 / 32,
/// rows * 10), block y the group MoeGroupEntries gives it.
template<int M = kMoeGroup, bool kE2 = false, bool kRaw = false>
__global__ __launch_bounds__(kMoeUpGroupWaves* kWave) void MoeUpGroupKernel(
    const std::uint8_t* __restrict__ qs, const std::uint8_t* __restrict__ ex,
    const uint2* __restrict__ e2, const float* __restrict__ latent,
    const std::int32_t* __restrict__ ids, int n, float* __restrict__ h,
    const void* const* __restrict__ table) {
  __shared__ int entry[M];
  __shared__ int count;
  const int m = MoeGroupEntries<M, kMoeUpGroupWaves == 1>(ids, n, blockIdx.y,
                                                          entry, &count);
  if (m == 0)
    return;
  const float* x[M];
#pragma unroll
  for (int p = 0; p < M; ++p)
    x[p] = latent + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(
                        entry[p < m ? p : 0] / kUsed)) *
                        kLatent;
  const int row0 = blockIdx.x * kWave;
  float v[M];
  MoeRowDotGroup<kExpertFf, kLatent, kMoeUpGroupWaves, M, kE2, kRaw>(
      qs, ex, e2, ids[blockIdx.y], row0, x, m, v, table);
  if (threadIdx.x < kWave)
    for (int p = 0; p < m; ++p)
      h[static_cast<std::size_t>(entry[p]) * kExpertFf + row0 + threadIdx.x] =
          Relu2(v[p]);
}

/// grid (4096 / 32, 10, rows), kMoeUpWaves waves.
template<bool kE2 = false, bool kRaw = false>
__global__ __launch_bounds__(kMoeUpWaves* kWave) void MoeUpKernel(
    const std::uint8_t* __restrict__ qs, const std::uint8_t* __restrict__ ex,
    const uint2* __restrict__ e2, const float* __restrict__ latent,
    const std::int32_t* __restrict__ ids, float* __restrict__ h,
    const void* const* __restrict__ table) {
  const int t = blockIdx.z, slot = blockIdx.y;
  const int e = ids[t * kUsed + slot];
  const int row0 = blockIdx.x * kWave;
  const float v = MoeRowDot<kExpertFf, kLatent, kMoeUpWaves, kE2, kRaw>(
      qs, ex, e2, e, row0, latent + static_cast<std::size_t>(t) * kLatent,
      table);
  if (threadIdx.x < kWave)
    h[(static_cast<std::size_t>(t) * kUsed + slot) * kExpertFf + row0 +
      threadIdx.x] = Relu2(v);
}

/// Rows of a decode down block: 4 per lane, read as one word per pair plane.
constexpr int kMoeDownRows = 4 * kWave;

/// The down GEMV over paired experts (Mxfp4PairIndex) for the `m` (<= M)
/// inputs x[p] of expert e: lane l of each of kMoeDownWaves waves takes
/// rows row0 + 4 l .. + 3, and wave w the chunks w, w + kMoeDownWaves, ...
/// A block's pair planes are read only when some input of the pair is not
/// zero; the planes left out hold zeros, whose products the FMA chain adds
/// exactly (x is zero there), so every output keeps MoeRowDot's arithmetic
/// (Mxfp4Dot's FMA order, the same chunk and wave sums) with a quarter of
/// the weight bytes on ReLU^2 inputs.
template<int M>
__device__ inline void MoeDownPairsDot(const std::uint8_t* __restrict__ qs,
                                       const std::uint8_t* __restrict__ ex,
                                       int e, int row0, const float* const* x,
                                       int m, float (*v)[4]) {
  constexpr int kN = kLatent, kb = kExpertFf / 32, nc = kb / 4;
  constexpr int kW = kMoeDownWaves;
  static_assert(nc % kW == 0, "chunks split evenly across waves");
  __shared__ float part[kW][4][kWave];
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int r = row0 + 4 * lane;
  float acc[M][4] = {};
  for (int c = wave; c < nc; c += kW) {
    // Rows r .. r + 3, the chunk's 4 exponents each.
    const uint4 sc4 = *reinterpret_cast<const uint4*>(
        ex + Mxfp4PairScale(e, r, 4 * c, kN, kb));
    const unsigned scw[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
      const int b = 4 * c + jb;
      unsigned any = 0;
#pragma unroll
      for (int p = 0; p < M; ++p)
        if (p < m)
          any |= __builtin_amdgcn_ballot_w32(x[p][b * 32 + lane] != 0.0f);
      if (any == 0)
        continue;  // every product of the block is an exact zero
      const unsigned pm = (any | any >> 16) & 0xFFFFu;
      const std::uint8_t* base = qs + Mxfp4PairIndex(e, r, b, 0, kN, kb);
      unsigned w[16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        w[j] = (pm >> j) & 1u
                   ? *reinterpret_cast<const unsigned*>(base + j * kN)
                   : 0u;

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float wv[32];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          const std::uint32_t byte = (w[t] >> (8 * i)) & 0xFFu;
          wv[t] = Fp4(byte & 15u);
          wv[16 + t] = Fp4(byte >> 4);
        }
        const float scale = E8m0Half((scw[i] >> (8 * jb)) & 0xFFu);
#pragma unroll
        for (int p = 0; p < M; ++p) {
          if (p >= m)
            break;
          const float* xp = x[p] + b * 32;
          float sum = 0.0f;
#pragma unroll
          for (int t = 0; t < 32; ++t)
            sum = fmaf(wv[t], xp[t], sum);
          acc[p][i] += sum * scale;
        }
      }
    }
  }
#pragma unroll
  for (int p = 0; p < M; ++p) {
    if (p >= m)
      break;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      part[wave][i][lane] = acc[p][i];
    __syncthreads();
    if (threadIdx.x < kWave)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float s = part[0][i][lane];
#pragma unroll
        for (int w = 1; w < kW; ++w)
          s += part[w][i][lane];
        v[p][i] = s;
      }
    __syncthreads();
  }
}

/// grid (768 / 128, 10, rows), kMoeDownWaves waves.
__global__ __launch_bounds__(kMoeDownWaves* kWave) void MoeDownKernel(
    const std::uint8_t* __restrict__ qs, const std::uint8_t* __restrict__ ex,
    const float* __restrict__ h, const std::int32_t* __restrict__ ids,
    float* __restrict__ yslot) {
  const int t = blockIdx.z, slot = blockIdx.y;
  const int e = ids[t * kUsed + slot];
  const int row0 = blockIdx.x * kMoeDownRows;
  const std::size_t entry = static_cast<std::size_t>(t) * kUsed + slot;
  const float* x[1] = {h + entry * kExpertFf};
  float v[1][4];
  MoeDownPairsDot<1>(qs, ex, e, row0, x, 1, v);
  if (threadIdx.x < kWave)
    *reinterpret_cast<float4*>(yslot + entry * kLatent + row0 +
                               4 * threadIdx.x) =
        float4{v[0][0], v[0][1], v[0][2], v[0][3]};
}

/// MoeDownKernel over the entries grouped by expert: grid (768 / 128,
/// rows * 10).
template<int M = kMoeGroup>
__global__ __launch_bounds__(kMoeDownWaves* kWave) void MoeDownGroupKernel(
    const std::uint8_t* __restrict__ qs, const std::uint8_t* __restrict__ ex,
    const float* __restrict__ h, const std::int32_t* __restrict__ ids, int n,
    float* __restrict__ yslot) {
  __shared__ int entry[M];
  __shared__ int count;
  const int m = MoeGroupEntries<M>(ids, n, blockIdx.y, entry, &count);
  if (m == 0)
    return;
  const float* x[M];
#pragma unroll
  for (int p = 0; p < M; ++p)
    x[p] = h + static_cast<std::size_t>(
                   __builtin_amdgcn_readfirstlane(entry[p < m ? p : 0])) *
                   kExpertFf;
  const int row0 = blockIdx.x * kMoeDownRows;
  float v[M][4];
  MoeDownPairsDot<M>(qs, ex, ids[blockIdx.y], row0, x, m, v);
  if (threadIdx.x < kWave)
    for (int p = 0; p < m; ++p)
      *reinterpret_cast<float4*>(yslot +
                                 static_cast<std::size_t>(entry[p]) * kLatent +
                                 row0 + 4 * threadIdx.x) =
          float4{v[p][0], v[p][1], v[p][2], v[p][3]};
}

/// The down GEMV over streamed experts (GGUF layout, table[e]): MoeRowDot
/// with MoeDownPairsDot's chunk and wave split, so each output has the same
/// arithmetic as the paired kernels' (whose skipped pairs add exact zeros).
/// grid (768 / 32, 10, rows), kMoeDownWaves waves.
__global__ __launch_bounds__(kMoeDownWaves* kWave) void MoeDownRawKernel(
    const void* const* __restrict__ table, const float* __restrict__ h,
    const std::int32_t* __restrict__ ids, float* __restrict__ yslot) {
  const int t = blockIdx.z, slot = blockIdx.y;
  const int e = ids[t * kUsed + slot];
  const int row0 = blockIdx.x * kWave;
  const std::size_t entry = static_cast<std::size_t>(t) * kUsed + slot;
  const float v =
      MoeRowDot<kLatent, kExpertFf, kMoeDownWaves, false, true>(
          nullptr, nullptr, nullptr, e, row0, h + entry * kExpertFf, table);
  if (threadIdx.x < kWave)
    yslot[entry * kLatent + row0 + threadIdx.x] = v;
}

/// MoeDownRawKernel over the entries grouped by expert: grid (768 / 32,
/// rows * 10).
template<int M = kMoeGroup>
__global__ __launch_bounds__(kMoeDownWaves* kWave) void MoeDownRawGroupKernel(
    const void* const* __restrict__ table, const float* __restrict__ h,
    const std::int32_t* __restrict__ ids, int n, float* __restrict__ yslot) {
  __shared__ int entry[M];
  __shared__ int count;
  const int m = MoeGroupEntries<M>(ids, n, blockIdx.y, entry, &count);
  if (m == 0)
    return;
  const float* x[M];
#pragma unroll
  for (int p = 0; p < M; ++p)
    x[p] = h + static_cast<std::size_t>(
                   __builtin_amdgcn_readfirstlane(entry[p < m ? p : 0])) *
                   kExpertFf;
  const int row0 = blockIdx.x * kWave;
  float v[M];
  MoeRowDotGroup<kLatent, kExpertFf, kMoeDownWaves, M, false, true>(
      nullptr, nullptr, nullptr, ids[blockIdx.y], row0, x, m, v, table);
  if (threadIdx.x < kWave)
    for (int p = 0; p < m; ++p)
      yslot[static_cast<std::size_t>(entry[p]) * kLatent + row0 +
            threadIdx.x] = v[p];
}

/// grid (rows), 256 threads: row t's combine (explicit FMAs, the order the
/// prefill combine shares: independent of the compiler's contraction
/// choices), then RmsNormKernel's arithmetic on it.
__global__ __launch_bounds__(256) void MoeCombineNormKernel(
    const float* __restrict__ yslot, const float* __restrict__ weights,
    const float* __restrict__ norm_w, float* __restrict__ latn, int ldo,
    float eps) {
  static_assert(kLatent % 256 == 0, "whole values per thread");
  constexpr int kPer = kLatent / 256;
  __shared__ float red[32];
  const int t = blockIdx.x;
  const float* w = weights + t * kUsed;
  float v[kPer];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int m = threadIdx.x + 256 * j;
    const float* y = yslot + static_cast<std::size_t>(t) * kUsed * kLatent + m;
    float c = w[1] * y[kLatent];
    c = __builtin_fmaf(w[0], y[0], c);
    for (int i = 2; i < kUsed; ++i)
      c = __builtin_fmaf(w[i], y[i * kLatent], c);
    v[j] = c;
    ss = fmaf(c, c, ss);
  }
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / kLatent + eps);
  float* o = latn + static_cast<std::size_t>(t) * ldo;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int m = threadIdx.x + 256 * j;
    o[m] = (v[j] * scale) * norm_w[m];
  }
}

// ---- misc ----------------------------------------------------------------

/// Ordered key of a value: larger value, larger key; -0 and +0 share a key
/// (they compare equal).
__device__ __forceinline__ std::uint32_t TopKey(float v) {
  std::uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// The k (<= 64) largest of one row of n values, best first (larger value,
/// then lower index), as std::partial_sort with that comparator orders them;
/// NaN is never picked. Radix select of the k-th largest key (four 8-bit
/// histogram passes), then one pass gathers the keys above it and the ties
/// at it, of which the lowest indices are kept. One block of 1024 threads.
__global__ __launch_bounds__(1024) void TopRowKernel(
    const float* __restrict__ x, int n, int k, std::int32_t* __restrict__ ids,
    float* __restrict__ vals) {
  constexpr int kTieCap = 4096;
  __shared__ unsigned hist[256];
  __shared__ std::uint32_t s_prefix, s_mask;
  __shared__ int s_remaining, s_short;
  __shared__ float a_v[64];
  __shared__ int a_i[64];
  __shared__ int a_n;
  __shared__ int t_i[kTieCap];
  __shared__ int t_n;
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_remaining = k;
    s_short = 0;
    a_n = 0;
    t_n = 0;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x)
      hist[b] = 0;
    __syncthreads();
    const std::uint32_t prefix = s_prefix, mask = s_mask;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const float v = x[i];
      if (v != v)
        continue;
      const std::uint32_t key = TopKey(v);
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int remaining = s_remaining;
      unsigned cum = 0;
      int chosen = -1;
      for (int b = 255; b >= 0; --b) {
        if (cum + hist[b] >= static_cast<unsigned>(remaining)) {
          chosen = b;
          remaining -= static_cast<int>(cum);
          break;
        }
        cum += hist[b];
      }
      if (chosen < 0) {  // fewer than k values: take all of them
        s_short = 1;
        chosen = 0;
        remaining = 0;
        for (int b = 0; b < 256; ++b)
          if (hist[b] != 0) {
            chosen = b;
            break;
          }
      }
      s_prefix = prefix | (static_cast<std::uint32_t>(chosen) << shift);
      s_mask = mask | (255u << shift);
      s_remaining = remaining;
    }
    __syncthreads();
    if (s_short)
      break;
  }
  const std::uint32_t kth = s_prefix;
  const bool all = s_short != 0;
  // Keys above the k-th (fewer than k of them), and the ties at it.
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = x[i];
    if (v != v)
      continue;
    const std::uint32_t key = TopKey(v);
    if (key > kth || (all && key == kth)) {
      const int slot = atomicAdd(&a_n, 1);
      if (slot < 64) {
        a_v[slot] = v;
        a_i[slot] = i;
      }
    } else if (!all && key == kth) {
      const int slot = atomicAdd(&t_n, 1);
      if (slot < kTieCap)
        t_i[slot] = i;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int m = min(a_n, 64);
    int need = all ? 0 : min(s_remaining, k - m);
    if (need > 0) {
      if (t_n <= kTieCap) {
        // The `need` lowest indices among the ties, in increasing order.
        int last = -1;
        for (int j = 0; j < need; ++j) {
          int best = 0x7FFFFFFF;
          for (int t = 0; t < t_n; ++t)
            if (t_i[t] > last && t_i[t] < best)
              best = t_i[t];
          if (best == 0x7FFFFFFF)
            break;
          a_v[m] = x[best];
          a_i[m] = best;
          ++m;
          last = best;
        }
      } else {
        // Very many equal values at the cut: scan the row in index order.
        for (int i = 0; i < n && need > 0; ++i) {
          const float v = x[i];
          if (v == v && TopKey(v) == kth) {
            a_v[m] = v;
            a_i[m] = i;
            ++m;
            --need;
          }
        }
      }
    }
    // Best first: larger value, then lower index (insertion sort, m <= 64).
    for (int p = 1; p < m; ++p) {
      const float v = a_v[p];
      const int id = a_i[p];
      int q = p - 1;
      while (q >= 0 && (a_v[q] < v || (a_v[q] == v && a_i[q] > id))) {
        a_v[q + 1] = a_v[q];
        a_i[q + 1] = a_i[q];
        --q;
      }
      a_v[q + 1] = v;
      a_i[q + 1] = id;
    }
    for (int r = 0; r < k; ++r) {
      ids[r] = r < m ? a_i[r] : 0x7FFFFFFF;
      vals[r] = r < m ? a_v[r] : -INFINITY;
    }
  }
}

/// Argmax (and the softmax probability of the winner) of each row, in
/// kArgParts blocks per row: block b takes the row's b-th stretch and
/// stores its best (value, index, sum of exp(x - value)); the row's last
/// block to finish combines the parts in order. Ties go to the lowest index.
constexpr int kArgParts = 64, kArgMaxRows = 16;
__device__ float g_arg_value[kArgMaxRows][kArgParts];
__device__ int g_arg_index[kArgMaxRows][kArgParts];
__device__ float g_arg_sum[kArgMaxRows][kArgParts];
__device__ unsigned g_arg_done[kArgMaxRows];

__device__ inline void ArgBetter(float& bv, int& bi, float ov, int oi) {
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}

__global__ __launch_bounds__(256) void ArgmaxKernel(
    const float* __restrict__ x, int ld, int n, std::int32_t* __restrict__ out,
    float* __restrict__ prob) {
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ bool last;
  const int row = blockIdx.y, part = blockIdx.x;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int span = (n + kArgParts - 1) / kArgParts;
  const int lo = part * span, hi = min(n, lo + span);
  const float* r = x + static_cast<std::size_t>(row) * ld;
  float bv = -INFINITY;
  int bi = 0x7FFFFFFF;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
    ArgBetter(bv, bi, r[i], i);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ArgBetter(bv, bi, __shfl_xor(bv, o, kWave), __shfl_xor(bi, o, kWave));
  if (lane == 0) {
    sv[wave] = bv;
    si[wave] = bi;
  }
  __syncthreads();
  bv = sv[0];
  bi = si[0];
  for (int w = 1; w < 8; ++w)
    ArgBetter(bv, bi, sv[w], si[w]);
  float sum = 0.0f;
  if (prob != nullptr) {
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
      sum += expf(r[i] - bv);
    sum = WaveSum(sum);
    __syncthreads();
    if (lane == 0)
      sv[wave] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < 8; ++w)
      sum += sv[w];
  }
  if (threadIdx.x == 0) {
    g_arg_value[row][part] = bv;
    g_arg_index[row][part] = bi;
    g_arg_sum[row][part] = sum;
    __threadfence();
    last = atomicAdd(&g_arg_done[row], 1u) == kArgParts - 1;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0)
    return;
  __threadfence();
  const volatile float* pv = g_arg_value[row];
  const volatile int* pi = g_arg_index[row];
  const volatile float* ps = g_arg_sum[row];
  float m = pv[0];
  int mi = pi[0];
  for (int p = 1; p < kArgParts; ++p)
    ArgBetter(m, mi, pv[p], pi[p]);
  out[row] = mi == 0x7FFFFFFF ? 0 : mi;
  if (prob != nullptr) {
    float t = 0.0f;
    for (int p = 0; p < kArgParts; ++p)
      if (pv[p] > -INFINITY)
        t += ps[p] * expf(pv[p] - m);
    prob[row] = 1.0f / t;
  }
  g_arg_done[row] = 0;
}

__global__ void RepackQ8Kernel(const std::uint8_t* __restrict__ raw,
                               std::int8_t* __restrict__ qs,
                               __half* __restrict__ d, std::size_t blocks,
                               int k, int ldq) {
  const std::size_t b =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  const std::size_t kb = static_cast<std::size_t>(k / 32);
  const std::size_t row = b / kb, col = (b % kb) * 32;
  const std::uint8_t* src = raw + b * 34;
  d[b] = __ushort_as_half(static_cast<unsigned short>(src[0] | (src[1] << 8)));
  for (int i = 0; i < 32; ++i)
    qs[row * ldq + col + i] = static_cast<std::int8_t>(src[2 + i]);
}

/// GGUF order (expert, row, block) to Mxfp4Index order.
__global__ void RepackMxfp4Kernel(const std::uint8_t* __restrict__ raw,
                                  std::uint8_t* __restrict__ qs,
                                  std::uint8_t* __restrict__ e,
                                  std::size_t blocks, int n, int kb) {
  const std::size_t b =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  const std::size_t rows = b / kb, blk = b % kb;
  const std::size_t o = Mxfp4Index(rows / n, rows % n, blk, n, kb);
  const std::uint8_t* src = raw + b * 17;
  e[o] = src[0];
  for (int i = 0; i < 16; ++i)
    qs[o * 16 + i] = src[1 + i];
}

/// GGUF order (expert, row, block) to Mxfp4PairIndex order.
__global__ void RepackMxfp4PairsKernel(const std::uint8_t* __restrict__ raw,
                                       std::uint8_t* __restrict__ qs,
                                       std::uint8_t* __restrict__ e,
                                       std::size_t blocks, int n, int kb) {
  const std::size_t b =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  // b along the planes (expert, block, row): coalesced stores.
  const std::size_t row = b % n, blk = b / n % kb, ex = b / n / kb;
  const std::uint8_t* src = raw + ((ex * n + row) * kb + blk) * 17;
  e[Mxfp4PairScale(ex, row, blk, n, kb)] = src[0];
  for (int j = 0; j < 16; ++j)
    qs[Mxfp4PairIndex(ex, row, blk, j, n, kb)] = src[1 + j];
}

__global__ void ToBf16Kernel(const float* __restrict__ x,
                             std::uint16_t* __restrict__ y, std::size_t n,
                             int* __restrict__ inexact) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const std::uint32_t u = __float_as_uint(x[i]);
  const std::uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  const std::uint16_t b = static_cast<std::uint16_t>(r >> 16);
  y[i] = b;
  if ((static_cast<std::uint32_t>(b) << 16) != u)
    atomicOr(inexact, 1);
}

unsigned Blocks(std::size_t n, unsigned per) {
  return static_cast<unsigned>((n + per - 1) / per);
}

}  // namespace

void CopyRegions(hipStream_t s, const CopyList& list) {
  if (list.n > 0)
    CopyRegionsKernel<<<dim3(16, list.n), 256, 0, s>>>(list);
}

void GemvQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep) {
  if (rows <= 0)
    return;
  const auto run = [&]<int kTokens, int kRows, int kWaves, bool kExact>() {
    const dim3 grid(Blocks(w.n, kWaves * kRows), Blocks(rows, kTokens));
    GemvQ8Kernel<kTokens, kRows, kWaves, kExact><<<grid, kWaves * kWave, 0, s>>>(
        w.qs, w.d, w.n, w.k, w.ldq, x, ldx, y, ldy, rows, static_cast<int>(ep));
  };
  const bool one_row =
      (w.n >= 3072 && w.n <= 4736) && (rows == 1 || w.k <= 4096);
  const auto dispatch_small = [&]<int kTokens, bool kExact>() {
    if (one_row)
      run.template operator()<kTokens, 1, 8, kExact>();
    else
      run.template operator()<kTokens, 2, 8, kExact>();
  };
  switch (rows) {
    case 1:
      dispatch_small.template operator()<1, true>();
      break;
    case 2:
      dispatch_small.template operator()<2, true>();
      break;
    case 3:
      if (one_row)
        run.template operator()<3, 1, 8, true>();
      else
        run.template operator()<4, 2, 8, false>();
      break;
    case 4:
      dispatch_small.template operator()<4, true>();
      break;
    case 5:
      run.template operator()<5, 2, 8, true>();
      break;
    case 6:
      run.template operator()<6, 2, 8, true>();
      break;
    case 7:
      run.template operator()<7, 2, 8, true>();
      break;
    default:
      if (rows % 8 == 0)
        run.template operator()<8, 2, 8, true>();
      else
        run.template operator()<8, 2, 8, false>();
      break;
  }
}

void GemmBf16Split(hipStream_t s, const DenseMatrix& w, const float* x, int ldx,
                   float* y, int ldy, int rows) {
  if (rows <= 0)
    return;
  const dim3 grid(Blocks(w.n, kGemvWaves * kSplitCols * 16),
                  Blocks(rows, 16 * kSplitM));
  if (!w.bf16 || w.k % kSplitChunk != 0) {
    GemvDense(s, w, x, ldx, y, ldy, rows);
    return;
  }
  GemmBf16SplitKernel<<<grid, 256, 0, s>>>(
      static_cast<const std::uint16_t*>(w.data), w.n, w.k, x, ldx, y, ldy,
      rows);
}

void GemvDense(hipStream_t s, const DenseMatrix& w, const float* x, int ldx,
               float* y, int ldy, int rows) {
  if (rows <= 0)
    return;
  const auto run = [&]<int kTokens, bool kExact>() {
    const dim3 grid(Blocks(w.n, kGemvWaves), Blocks(rows, kTokens));
    if (w.bf16)
      GemvDenseKernel<true, kTokens, kExact>
          <<<grid, 256, 0, s>>>(w.data, w.n, w.k, x, ldx, y, ldy, rows);
    else
      GemvDenseKernel<false, kTokens, kExact>
          <<<grid, 256, 0, s>>>(w.data, w.n, w.k, x, ldx, y, ldy, rows);
  };
  switch (rows) {
    case 1:
      run.template operator()<1, true>();
      break;
    case 2:
      run.template operator()<2, true>();
      break;
    case 3:
      run.template operator()<3, true>();
      break;
    case 4:
      run.template operator()<4, true>();
      break;
    case 5:
      run.template operator()<5, true>();
      break;
    case 6:
      run.template operator()<6, true>();
      break;
    case 7:
      run.template operator()<7, true>();
      break;
    default:
      if (rows % kGemvTokensWide == 0)
        run.template operator()<kGemvTokensWide, true>();
      else
        run.template operator()<kGemvTokensWide, false>();
      break;
  }
}

void EmbedQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* ids,
             int rows, float* streams, int copies) {
  if (EmbedRows(s, w.qs, w.d, w.k, w.ldq, ids, rows, streams, copies))
    return;
  if (rows > 0)
    EmbedQ8Kernel<<<rows, 256, 0, s>>>(w.qs, w.d, w.k, w.ldq, ids, streams,
                                       copies);
}

void Add(hipStream_t s, const float* a, const float* b, float* out,
         std::size_t n) {
  if (n > 0)
    AddKernel<<<Blocks(n, 256), 256, 0, s>>>(a, b, out, n);
}

void HcRead(hipStream_t s, const float* streams, int rows, const float* r,
            const float* norm, float* out, const float* r2, const float* norm2,
            float* out2, float eps, int ldo, bool out_f16) {
  if (rows > 0)
    HcReadKernel<<<rows, 256, 0, s>>>(streams, r, norm, out, r2, norm2, out2,
                                      eps, ldo, out_f16 ? 1 : 0);
}

void HcWriteRead(hipStream_t s, float* streams, int rows, const float* mix,
                 const float* w, const float* update, const float* r,
                 const float* norm, float* out, const float* r2,
                 const float* norm2, float* out2, float eps, int ldo, int ldu,
                 bool out_f16) {
  if (rows > 0)
    HcWriteReadKernel<false, true><<<rows, 256, 0, s>>>(
        streams, nullptr, nullptr, nullptr, mix, w, update, r, norm, out, r2,
        norm2, out2, eps, ldo, ldu, out_f16 ? 1 : 0);
}

void HcWriteReadDeferred(hipStream_t s, float* streams, int rows,
                         const float* mix, const float* w, const float* update,
                         const float* r, const float* norm, float* out,
                         float eps, int ldo, int ldu, bool out_f16) {
  if (rows > 0)
    HcWriteReadKernel<false, false><<<rows, 256, 0, s>>>(
        streams, nullptr, nullptr, nullptr, mix, w, update, r, norm, out,
        nullptr, nullptr, nullptr, eps, ldo, ldu, out_f16 ? 1 : 0);
}

void HcWrite2Read(hipStream_t s, float* streams, int rows, const float* mix0,
                  const float* w0, const float* update0, const float* mix,
                  const float* w, const float* update, const float* r,
                  const float* norm, float* out, const float* r2,
                  const float* norm2, float* out2, float eps, int ldo, int ldu,
                  bool out_f16) {
  if (rows > 0)
    HcWriteReadKernel<true, true><<<rows, 256, 0, s>>>(
        streams, mix0, w0, update0, mix, w, update, r, norm, out, r2, norm2,
        out2, eps, ldo, ldu, out_f16 ? 1 : 0);
}

void HcWrite(hipStream_t s, float* streams, int rows, const float* mix,
             const float* w, const float* update, int ldu) {
  const int total = rows * kEmbd;
  if (total > 0)
    HcWriteKernel<<<Blocks(total, 256), 256, 0, s>>>(streams, mix, w, update,
                                                     ldu, total);
}

void RmsNorm(hipStream_t s, const float* x, int ldx, const float* w, float* out,
             int ldo, int dim, int rows, float eps, bool out_f16) {
  if (RmsNormRows(s, x, ldx, w, out, ldo, dim, rows, eps, out_f16))
    return;
  if (rows > 0)
    RmsNormKernel<<<rows, 256, 0, s>>>(x, ldx, w, out, ldo, dim, eps,
                                       out_f16 ? 1 : 0);
}

void LayerNorm(hipStream_t s, const float* x, int ldx, const float* w,
               const float* b, float* out, int ldo, int dim, int rows,
               float eps) {
  if (rows > 0)
    LayerNormKernel<<<rows, 256, 0, s>>>(x, ldx, w, b, out, ldo, dim, eps);
}

void GdpConv(hipStream_t s, const float* x, int ldx, float* hist,
             const float* w, float* out, int channels, int rows, float* snap,
             int tree_mode) {
  if (rows <= 0)
    return;
  {
    const unsigned chunks = Blocks(rows, kConvRows);
    GdpConvKernel<<<dim3(Blocks(channels, kConvGroup * kConvWaves), chunks),
                    kWave * kConvWaves, 0, s>>>(
        x, ldx, hist, w, out, channels, rows, snap, tree_mode);
    if (chunks > 1)
      GdpConvHistKernel<<<Blocks(channels, 256), 256, 0, s>>>(x, ldx, hist,
                                                              channels, rows);
  }
}

void GdpPrep(hipStream_t s, const float* proj, int ld_proj, int alpha_off,
             int beta_off, const float* a, const float* dt_bias, float* beta,
             float* g, int rows) {
  if (rows > 0)
    GdpPrepKernel<<<rows, 32, 0, s>>>(proj, ld_proj, alpha_off, beta_off, a,
                                      dt_bias, beta, g);
}

void GdpConvCapture(hipStream_t s, const float* x, int ldx, const float* hist,
                    int channels, const RowCaptures& cap) {
  if (cap.n <= 0)
    return;
  GdpConvCaptureKernel<<<dim3(Blocks(channels, 256), 3, cap.n), 256, 0, s>>>(
      x, ldx, hist, channels, cap);
}

void GdpRecur(hipStream_t s, float* state, const float* conv_out,
              const float* beta, const float* g, float* out, int rows,
              float* snap, int ldo, const RowCaptures* cap, int tree_mode) {
  if (rows <= 0)
    return;
  const dim3 grid(kGdpHeads, kGdpValue / kRecurRowsPerBlock);
  if (snap != nullptr) {
    GdpRecurKernel<true><<<grid, kRecurThreads, 0, s>>>(
        state, conv_out, beta, g, out, ldo, rows, snap, tree_mode);
    return;
  }
  // Captures split the rows into runs; each run carries the state on in
  // memory, which changes no value, and a capture copies it.
  constexpr std::size_t kStateBytes =
      sizeof(float) * kGdpHeads * kGdpValue * kGdpKey;
  const int n = cap != nullptr ? cap->n : 0;
  int r0 = 0;
  for (int c = 0; c <= n; ++c) {
    const int r1 = c < n ? cap->rows[c] + 1 : rows;
    if (r1 > r0) {
      const std::size_t t = static_cast<std::size_t>(r0);
      GdpRecurKernel<false><<<grid, kRecurThreads, 0, s>>>(
          state, conv_out + t * kGdpChannels, beta + t * kGdpSteps * kGdpHeads,
          g + t * kGdpHeads, out + t * ldo, ldo, r1 - r0, nullptr, 0);
      r0 = r1;
    }
    if (c < n)
      (void)hipMemcpyAsync(cap->dst[c], state, kStateBytes,
                           hipMemcpyDeviceToDevice, s);
  }
}

bool GdpDecodeFused(hipStream_t s, const float* proj, int ld_proj, float* hist,
                    const float* w, float* conv, int channels, int rows,
                    float* conv_snap, int tree_mode, int alpha_off,
                    int beta_off, const float* a, const float* dt_bias,
                    float* beta, float* g, float* state, float* out, int ldo,
                    float* state_snap, const float* gate, int ld_gate,
                    const float* norm, float eps, unsigned* sync) {
  if (rows <= 0 || rows > kConvRows || sync == nullptr)
    return false;
  const int nconv = static_cast<int>(Blocks(channels, kConvGroup));
  const unsigned blocks =
      static_cast<unsigned>(nconv + rows + kGdpHeads * kRecurBlocksPerHead);
  if (state_snap != nullptr)
    GdpDecodeFusedKernel<true><<<blocks, kWave, 0, s>>>(
        proj, ld_proj, hist, w, conv, channels, rows, conv_snap, tree_mode,
        alpha_off, beta_off, a, dt_bias, beta, g, state, out, ldo, state_snap,
        gate, ld_gate, norm, eps, sync);
  else
    GdpDecodeFusedKernel<false><<<blocks, kWave, 0, s>>>(
        proj, ld_proj, hist, w, conv, channels, rows, conv_snap, tree_mode,
        alpha_off, beta_off, a, dt_bias, beta, g, state, out, ldo, nullptr,
        gate, ld_gate, norm, eps, sync);
  return true;
}

std::size_t GdpDecodeSyncBytes() {
  return kGdpSyncWords * sizeof(unsigned);
}

void GdpGateNorm(hipStream_t s, float* o, const float* gate, int ld_gate,
                 const float* norm, int rows, float eps, int ldo,
                 _Float16* out16) {
  if (rows > 0)
    GdpGateNormKernel<<<dim3(kGdpHeads, rows), 32, 0, s>>>(
        o, ldo, gate, ld_gate, norm, eps, out16);
}

void StoreF16Rows(hipStream_t s, const float* x, int ldx, __half* cache,
                  int dim, int pos0, int rows) {
  const int total = rows * dim;
  if (total > 0)
    StoreF16Kernel<<<Blocks(total, 256), 256, 0, s>>>(x, ldx, cache, dim, pos0,
                                                      total);
}

void IndexerScores(hipStream_t s, const float* q, const float* w, float w_scale,
                   const __half* keys, int n_kv, int pos0, int rows,
                   float* score, int ld, int tree_mode) {
  if (rows <= 0 || n_kv <= 0)
    return;
  IndexerScoreDecodeMmaKernel<<<
      dim3(Blocks(rows, 8), Blocks(n_kv, kIdxTileKeys)), 256, 0, s>>>(
      q, w, w_scale, keys, n_kv, pos0, rows, score, ld, tree_mode);
}

void IndexerScoresMma(hipStream_t s, const float* q, const float* w,
                      float w_scale, const __half* keys, int n_kv, int pos0,
                      int rows, float* score, int ld) {
  if (rows > 0 && n_kv > 0)
    IndexerScoreMmaKernel<<<
        dim3(Blocks(rows, kIdxTileTokens), Blocks(n_kv, kIdxTileKeys)), 256, 0,
        s>>>(q, w, w_scale, keys, n_kv, pos0, rows, score, ld);
}

void TopK(hipStream_t s, const float* score, int ld, int pos0, int rows, int k,
          std::int32_t* sel, std::int32_t* count, void* scratch) {
  if (rows <= 0)
    return;
  if (scratch != nullptr && rows <= 8 && k == kMaxKeys && pos0 >= 16384) {
    auto* sc = static_cast<TopKSplitScratch*>(scratch);
    TopKSplitHistKernel<<<dim3(kTopKSplits, rows), kTopKSplitThreads, 0, s>>>(
        score, ld, pos0, sc);
    TopKSplitPickKernel<<<rows, kTopKThreads, 0, s>>>(k, sc);
    TopKSplitCollectKernel<<<dim3(kTopKSplits, rows), kTopKSplitThreads, 0,
                             s>>>(score, ld, pos0, sc);
    TopKSplitFinishKernel<<<rows, kTopKThreads, 0, s>>>(score, ld, pos0, k, sel,
                                                        count, sc);
    return;
  }
  if (TopKSmall(s, score, ld, pos0, rows, k, sel, count))
    return;
  TopKKernel<<<rows, 1024, 0, s>>>(score, ld, pos0, k, sel, count);
}

std::size_t TopKScratchBytes(int rows, int) {
  return static_cast<std::size_t>(rows) * sizeof(TopKSplitScratch);
}

bool IndexerTopKFiltered(hipStream_t s, const float* q, const float* w,
                         float w_scale, const __half* keys, int n_kv, int pos0,
                         int rows, int k, float* scratch,
                         std::size_t scratch_floats, std::int32_t* sel,
                         std::int32_t* count) {
  if (rows <= 0 || k != kMaxKeys || pos0 < 32768 || scratch == nullptr)
    return false;
  // Reserve 16384 u32s (64 KiB) at the front of `scratch`:
  // lb[1024], split_count[1024 * kFilterSplits], overflow[1].
  constexpr std::size_t kHdr = 16384;
  if (rows > 1024 ||
      static_cast<std::size_t>(rows) * kFilterSplits > kHdr - 1025 ||
      scratch_floats <= kHdr + static_cast<std::size_t>(rows) * 4096)
    return false;
  const int p0_tiles = (pos0 & ~15) / 16;
  int sample = 16384;
  if (pos0 >= 655360)
    sample = 40960;
  else if (pos0 >= 393216)
    sample = 32768;
  else if (pos0 >= 196608)
    sample = 24576;
  const int n_sample_tiles = sample / 16;
  if (p0_tiles <= n_sample_tiles)
    return false;
  const std::size_t body_floats = scratch_floats - kHdr;
  if (static_cast<std::size_t>(rows) * sample > body_floats)
    return false;
  const int per_split = static_cast<int>(
      (body_floats / 2) /
      (static_cast<std::size_t>(rows) * kFilterSplits));
  if (per_split < 512)
    return false;
  auto* hdr = reinterpret_cast<std::uint32_t*>(scratch);
  auto* lb = hdr;
  auto* split_count = hdr + 1024;
  auto* overflow = hdr + 16383;
  float* sample_scores = scratch + kHdr;
  auto* cand = reinterpret_cast<uint2*>(scratch + kHdr);

  IndexerScoreMmaSampleKernel<<<
      dim3(Blocks(rows, kIdxTileTokens), n_sample_tiles / (kIdxTileKeys / 16)),
      256, 0, s>>>(q, w, w_scale, keys, p0_tiles, n_sample_tiles, rows,
                   sample_scores, sample);
  TopKThresholdKernel<<<rows, kTopKThreads, 0, s>>>(
      sample_scores, sample, sample, k, lb, split_count, overflow);
  IndexerScoreMmaFilterKernel<<<
      dim3(Blocks(rows, kIdxTileTokens), kFilterSplits), 256, 0, s>>>(
      q, w, w_scale, keys, n_kv, pos0, rows, lb, cand, per_split, split_count,
      overflow);
  TopKCandKernel<kFilterSplits><<<rows, kTopKThreads, 0, s>>>(
      cand, per_split, split_count, overflow, k, sel, count);
  std::uint32_t h_ov = 0u;
  if (hipMemcpyAsync(&h_ov, overflow, sizeof(h_ov), hipMemcpyDeviceToHost, s) !=
          hipSuccess ||
      hipStreamSynchronize(s) != hipSuccess)
    return false;
  return h_ov == 0u;
}

bool IndexerTopKDecodeFiltered(hipStream_t s, const float* q, const float* w,
                               float w_scale, const __half* keys, int n_kv,
                               int pos0, int rows, int k, float* scratch,
                               std::size_t scratch_floats, std::int32_t* sel,
                               std::int32_t* count, int tree_mode) {
  if (rows <= 0 || rows > 8 || k != kMaxKeys || pos0 < 32768 ||
      scratch == nullptr)
    return false;
  constexpr std::size_t kHdr = 16384;
  if (scratch_floats <= kHdr + static_cast<std::size_t>(rows) * 4096)
    return false;
  const int p0_tiles = (pos0 & ~15) / 16;
  int sample = 16384;
  if (pos0 >= 524288)
    sample = 32768;
  else if (pos0 >= 196608)
    sample = 24576;
  const int n_sample_tiles = sample / 16;
  if (p0_tiles <= n_sample_tiles)
    return false;
  const std::size_t body_floats = scratch_floats - kHdr;
  if (static_cast<std::size_t>(rows) * sample > body_floats)
    return false;
  const int per_split = static_cast<int>(
      (body_floats / 2) /
      (static_cast<std::size_t>(rows) * kDecodeFilterSplits));
  if (per_split < 512)
    return false;
  auto* hdr = reinterpret_cast<std::uint32_t*>(scratch);
  auto* lb = hdr;
  auto* split_count = hdr + 1024;
  auto* overflow = hdr + 16383;
  float* sample_scores = scratch + kHdr;
  auto* cand = reinterpret_cast<uint2*>(scratch + kHdr);

  IndexerScoreDecodeSampleKernel<<<
      dim3(1, n_sample_tiles / (kIdxTileKeys / 16)), 256, 0, s>>>(
      q, w, w_scale, keys, p0_tiles, n_sample_tiles, rows, sample_scores,
      sample);
  TopKThresholdKernel<<<rows, kTopKThreads, 0, s>>>(
      sample_scores, sample, sample, k, lb, split_count, overflow);
  IndexerScoreDecodeMmaFilterKernel<<<dim3(1, kDecodeFilterSplits), 256, 0,
                                      s>>>(
      q, w, w_scale, keys, n_kv, pos0, rows, lb, cand, per_split, split_count,
      overflow, tree_mode);
  TopKCandKernel<kDecodeFilterSplits><<<rows, kTopKThreads, 0, s>>>(
      cand, per_split, split_count, overflow, k, sel, count);
  // Each split covers at most ceil(ceil(n_kv / kIdxTileKeys) /
  // kDecodeFilterSplits) * kIdxTileKeys keys; when per_split >= that bound,
  // candidate overflow is mathematically impossible and we avoid a host sync.
  const int n_kblocks = (n_kv + kIdxTileKeys - 1) / kIdxTileKeys;
  const int max_per_split =
      ((n_kblocks + kDecodeFilterSplits - 1) / kDecodeFilterSplits) *
      kIdxTileKeys;
  if (per_split >= max_per_split)
    return true;
  std::uint32_t h_ov = 0u;
  if (hipMemcpyAsync(&h_ov, overflow, sizeof(h_ov), hipMemcpyDeviceToHost, s) !=
          hipSuccess ||
      hipStreamSynchronize(s) != hipSuccess)
    return false;
  return h_ov == 0u;
}

void Attention(hipStream_t s, const float* q, int ldq, const __half* k_cache,
               const __half* v_cache, int pos0, int rows,
               const std::int32_t* sel, const std::int32_t* count, int sel_ld,
               float* out, int ldo, float* scratch, int tree_mode) {
  if (rows <= 0)
    return;
  if (scratch != nullptr && pos0 + rows >= 256 && rows <= 16) {
    // Fixed split count independent of `rows` so AR (rows=1), verify
    // (rows=2..4) and batched lanes produce bit-identical logits.
    constexpr int splits = 32;
    if (AttentionSplitCombine(s, q, ldq, k_cache, v_cache, pos0, rows, sel,
                              count, sel_ld, out, ldo, scratch, tree_mode))
      return;
    AttentionSplitKernel<<<dim3(splits, rows), 256, 0, s>>>(
        q, ldq, k_cache, v_cache, pos0, sel, count, sel_ld, splits, rows,
        scratch, tree_mode);
    AttentionCombineKernel<<<dim3(kHeads, rows), 256, 0, s>>>(scratch, splits,
                                                              rows, out, ldo);
    return;
  }
  AttentionKernel<<<dim3(kHeads, rows), 256, 0, s>>>(
      q, ldq, k_cache, v_cache, pos0, sel, count, sel_ld, out, ldo, tree_mode);
}

void RouterSelect(hipStream_t s, const float* logits, const float* bias,
                  float scale, std::int32_t* ids, float* weights, int rows) {
  // Decode widths: one block per token ranks all experts at once (the wave
  // kernel's ten dependent rounds are its latency); prompt passes keep the
  // wave kernel, eight tokens a block. Both select and weigh identically.
  if (rows > 0 && rows <= kRouterRankRows)
    RouterSelectKernel<<<rows, kExperts, 0, s>>>(logits, bias, scale, ids,
                                                weights);
  else if (rows > 0)
    RouterSelectWaveKernel<<<Blocks(rows, 256 / kWave), 256, 0, s>>>(
        logits, bias, scale, ids, weights, rows);
}

void MoeUp(hipStream_t s, const Mxfp4Experts& up, const float* latent,
           const std::int32_t* ids, float* h, int rows) {
  const auto grp = [&]<int M>() {
    if (up.table != nullptr)
      MoeUpGroupKernel<M, false, true><<<dim3(kExpertFf / kWave, kUsed * rows),
                                         kMoeUpGroupWaves * kWave, 0, s>>>(
          nullptr, nullptr, nullptr, latent, ids, kUsed * rows, h, up.table);
    else if (up.e2 != nullptr)
      MoeUpGroupKernel<M, true><<<dim3(kExpertFf / kWave, kUsed * rows),
                                  kMoeUpGroupWaves * kWave, 0, s>>>(
          up.qs, up.e, up.e2, latent, ids, kUsed * rows, h, nullptr);
    else
      MoeUpGroupKernel<M, false><<<dim3(kExpertFf / kWave, kUsed * rows),
                                   kMoeUpGroupWaves * kWave, 0, s>>>(
          up.qs, up.e, nullptr, latent, ids, kUsed * rows, h, nullptr);
  };
  switch (rows) {
    case 0:
      break;
    case 1:
      if (up.table != nullptr)
        MoeUpKernel<false, true><<<dim3(kExpertFf / kWave, kUsed, rows),
                                   kMoeUpWaves * kWave, 0, s>>>(
            nullptr, nullptr, nullptr, latent, ids, h, up.table);
      else if (up.e2 != nullptr)
        MoeUpKernel<true><<<dim3(kExpertFf / kWave, kUsed, rows),
                            kMoeUpWaves * kWave, 0, s>>>(
            up.qs, up.e, up.e2, latent, ids, h, nullptr);
      else
        MoeUpKernel<false><<<dim3(kExpertFf / kWave, kUsed, rows),
                             kMoeUpWaves * kWave, 0, s>>>(
            up.qs, up.e, nullptr, latent, ids, h, nullptr);
      break;
    case 2:
      grp.template operator()<2>();
      break;
    case 3:
      grp.template operator()<3>();
      break;
    case 4:
      grp.template operator()<4>();
      break;
    default:
      grp.template operator()<kMoeGroup>();
      break;
  }
}

void MoeDown(hipStream_t s, const Mxfp4Experts& down, const float* h,
             const std::int32_t* ids, const float* weights, float* yslot,
             const float* norm_w, float* latn, int ldo, float eps, int rows) {
  if (rows <= 0)
    return;
  const bool raw = down.table != nullptr;
  if (!raw && !down.pairs)
    throw std::logic_error("nemochonk: decode down experts must be paired");
  const auto grp = [&]<int M>() {
    if (raw)
      MoeDownRawGroupKernel<M><<<dim3(kLatent / kWave, kUsed * rows),
                                 kMoeDownWaves * kWave, 0, s>>>(
          down.table, h, ids, kUsed * rows, yslot);
    else
      MoeDownGroupKernel<M><<<dim3(kLatent / kMoeDownRows, kUsed * rows),
                              kMoeDownWaves * kWave, 0, s>>>(
          down.qs, down.e, h, ids, kUsed * rows, yslot);
  };
  switch (rows) {
    case 1:
      if (raw)
        MoeDownRawKernel<<<dim3(kLatent / kWave, kUsed, rows),
                           kMoeDownWaves * kWave, 0, s>>>(down.table, h, ids,
                                                          yslot);
      else
        MoeDownKernel<<<dim3(kLatent / kMoeDownRows, kUsed, rows),
                        kMoeDownWaves * kWave, 0, s>>>(down.qs, down.e, h, ids,
                                                       yslot);
      break;
    case 2:
      grp.template operator()<2>();
      break;
    case 3:
      grp.template operator()<3>();
      break;
    case 4:
      grp.template operator()<4>();
      break;
    default:
      grp.template operator()<kMoeGroup>();
      break;
  }
  MoeCombineNormKernel<<<rows, 256, 0, s>>>(yslot, weights, norm_w, latn, ldo,
                                             eps);
}

void ArgmaxRows(hipStream_t s, const float* x, int ld, int n, int rows,
                std::int32_t* out, float* prob) {
  if (rows > kArgMaxRows)
    throw std::logic_error("nemochonk: argmax rows out of range");
  if (rows > 0)
    ArgmaxKernel<<<dim3(kArgParts, rows), 256, 0, s>>>(x, ld, n, out, prob);
}

void TopRow(hipStream_t s, const float* x, int n, int k, std::int32_t* ids,
            float* vals) {
  if (k > 0 && n > 0)
    TopRowKernel<<<1, 1024, 0, s>>>(x, n, k, ids, vals);
}

void RepackQ8(hipStream_t s, const void* raw, std::int8_t* qs, __half* d,
              std::size_t blocks, int k, int ldq) {
  if (blocks > 0)
    RepackQ8Kernel<<<Blocks(blocks, 256), 256, 0, s>>>(
        static_cast<const std::uint8_t*>(raw), qs, d, blocks, k, ldq);
}

void RepackMxfp4(hipStream_t s, const void* raw, std::uint8_t* qs,
                 std::uint8_t* e, std::size_t blocks, int n, int k) {
  if (k % 128 != 0)
    throw std::logic_error("nemochonk: MXFP4 rows are whole 128-value chunks");
  if (blocks > 0)
    RepackMxfp4Kernel<<<Blocks(blocks, 256), 256, 0, s>>>(
        static_cast<const std::uint8_t*>(raw), qs, e, blocks, n, k / 32);
}

void RepackMxfp4Pairs(hipStream_t s, const void* raw, std::uint8_t* qs,
                      std::uint8_t* e, std::size_t blocks, int n, int k) {
  if (k % 128 != 0 || n % 128 != 0)
    throw std::logic_error("nemochonk: paired MXFP4 needs 128-multiple shapes");
  if (blocks > 0)
    RepackMxfp4PairsKernel<<<Blocks(blocks, 256), 256, 0, s>>>(
        static_cast<const std::uint8_t*>(raw), qs, e, blocks, n, k / 32);
}

namespace {

/// Pack 24 E8M0 block exponents per (expert, row) into 1 uint2:
///   x = base (bits 0..7) | deltas[0..11] (bits 8..31, 2 bits each)
///   y = deltas[12..23] (bits 0..23, 2 bits each)
/// Checks that every nonzero block (plus blocks 0..1 so FoldRowBias is
/// unchanged) lies in [base, base + 3]. Clears *ok to 0 if any row exceeds 3.
__global__ __launch_bounds__(256) void PackMxfp4E2Kernel(
    const uint4* __restrict__ qs, const std::uint8_t* __restrict__ ex,
    std::size_t total_rows, int n, uint2* __restrict__ out, int* ok) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_rows)
    return;
  constexpr int kb = 24;
  const std::size_t e = idx / static_cast<std::size_t>(n);
  const std::size_t row = idx % static_cast<std::size_t>(n);
  unsigned eb[kb];
  bool req[kb];
  unsigned lo = 255u, hi = 0u;
#pragma unroll
  for (int c = 0; c < 6; ++c) {
    const std::size_t i = Mxfp4Index(e, row, 4 * c, n, kb);
    const unsigned w = *reinterpret_cast<const unsigned*>(ex + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int b = 4 * c + j;
      const uint4 q = qs[i + j];
      const bool nz = ((q.x | q.y | q.z | q.w) & 0x77777777u) != 0;
      const unsigned v = (w >> (8 * j)) & 0xFFu;
      eb[b] = v;
      req[b] = nz || b < 2;
      if (req[b]) {
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
  }
  if (lo > hi) {
    out[idx] = make_uint2(0u, 0u);
    return;
  }
  if (hi - lo > 3u) {
    atomicExch(ok, 0);
    return;
  }
  unsigned x = lo;
#pragma unroll
  for (int b = 0; b < 12; ++b) {
    const unsigned d = req[b] ? (eb[b] - lo) : 0u;
    x |= (d & 3u) << (8 + 2 * b);
  }
  unsigned y = 0u;
#pragma unroll
  for (int b = 12; b < 24; ++b) {
    const unsigned d = req[b] ? (eb[b] - lo) : 0u;
    y |= (d & 3u) << (2 * (b - 12));
  }
  out[idx] = make_uint2(x, y);
}

}  // namespace

bool TryPackMxfp4E2(hipStream_t s, Mxfp4Experts& w, int experts) {
  if (w.pairs || w.k != 768 || w.e == nullptr || w.qs == nullptr || w.n <= 0 ||
      experts <= 0)
    return false;
  const std::size_t total_rows =
      static_cast<std::size_t>(experts) * static_cast<std::size_t>(w.n);
  const std::size_t bytes = total_rows * sizeof(uint2);
  uint2* tmp = nullptr;
  int* ok_dev = nullptr;
  if (hipMalloc(&tmp, bytes) != hipSuccess)
    return false;
  if (hipMalloc(&ok_dev, sizeof(int)) != hipSuccess) {
    (void)hipFree(tmp);
    return false;
  }
  const int one = 1;
  int ok_host = 0;
  (void)hipMemcpyAsync(ok_dev, &one, sizeof(int), hipMemcpyHostToDevice, s);
  PackMxfp4E2Kernel<<<Blocks(total_rows, 256), 256, 0, s>>>(
      reinterpret_cast<const uint4*>(w.qs), w.e, total_rows, w.n, tmp, ok_dev);
  (void)hipMemcpyAsync(&ok_host, ok_dev, sizeof(int), hipMemcpyDeviceToHost, s);
  (void)hipStreamSynchronize(s);
  if (ok_host == 1) {
    (void)hipMemcpyAsync(const_cast<std::uint8_t*>(w.e), tmp, bytes,
                         hipMemcpyDeviceToDevice, s);
    (void)hipStreamSynchronize(s);
    w.e2 = reinterpret_cast<const uint2*>(w.e);
  }
  (void)hipFree(ok_dev);
  (void)hipFree(tmp);
  return ok_host == 1;
}

void ToBf16(hipStream_t s, const float* x, std::uint16_t* y, std::size_t n,
            int* inexact) {
  if (n > 0)
    ToBf16Kernel<<<Blocks(n, 256), 256, 0, s>>>(x, y, n, inexact);
}

}  // namespace gufo::models::nemochonk::hipk
