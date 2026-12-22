#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;
constexpr int kScreenWaves = 8;
constexpr int kScreenRowsPerWave = 4;
constexpr int kScreenTokens = 8;  // rows of one screen (verification rows)
constexpr int kExactBlocks = 256;
constexpr int kScreenBlockRows = kScreenWaves * kScreenRowsPerWave;  // 16
/// Screen blocks per shard: each shard's best screened row is computed
/// exactly, and the largest of those logits is the row's threshold.
constexpr int kShardBlocks = 32;

/// The rounding margin of both dot products, relative to |w| |x|: their
/// sums are about 30 operations deep (2^-24 each), the screen's on nibbles
/// q in [0, 15] with the offset folded into the half sums (up to ~3x |w4|).
constexpr double kRoundingMargin = 4e-5;
/// The margin of the bound arithmetic itself, relative to the logit.
constexpr float kBoundMargin = 1e-4f;

__device__ inline float WaveSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

__device__ inline double WaveSumD(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

/// Order-preserving unsigned key of a float (larger float, larger key).
__device__ inline std::uint32_t Key(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

__device__ inline float Unkey(std::uint32_t k) {
  return __uint_as_float((k & 0x80000000u) != 0 ? (k & 0x7FFFFFFFu) : ~k);
}

struct Scratch {
  float nx[kScreenTokens];
  std::uint32_t lmax[kScreenTokens];  // key of the threshold
  int count;
  int pad[15];
  float hsum[kScreenTokens][256];  // input sums of each 16-value half
};

/// GemvQ8's logit of `row` for x (one wave; lane 0 holds the result).
__device__ inline float ExactLogit(const std::int8_t* __restrict__ qs,
                                   const __half* __restrict__ d, int k,
                                   int ldq, int row,
                                   const float* __restrict__ x, int lane) {
  const int kb = k / 32;
  float acc = 0.0f;
  for (int off = lane * 16; off < k; off += 512) {
    const int4 q = *reinterpret_cast<const int4*>(
        qs + static_cast<std::size_t>(row) * ldq + off);
    const float scv =
        __half2float(d[static_cast<std::size_t>(row) * kb + off / 32]);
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
    const int w4[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float qv = static_cast<float>(
          static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
      s = fmaf(qv, xv[i], s);
    }
    acc = fmaf(scv, s, acc);
  }
  return WaveSum(acc);
}

/// Squared error of a group of 32 values w quantized to [-8, 7] with the
/// scale `ds` (by its reciprocal: only the search uses it), and the
/// least-squares scale for that rounding (0 when every value rounds to 0).
__device__ inline float GroupFit(const float* w, float ds, float* ls) {
  const float inv = 1.0f / ds;
  float e = 0.0f, sv = 0.0f, vv = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float v = fminf(7.0f, fmaxf(-8.0f, rintf(w[i] * inv)));
    const float r = w[i] - ds * v;
    e = fmaf(r, r, e);
    sv = fmaf(w[i], v, sv);
    vv = fmaf(v, v, vv);
  }
  *ls = vv > 0.0f ? sv / vv : 0.0f;
  return e;
}

/// One wave per row: lane l takes the row's 32-value groups l, l + 32, ...
/// Each group's scale is the half value of least squared error among the
/// abs-max scale and candidates m / t (m the group's largest-magnitude
/// value, t from -8.6 to +7.6, so either sign of the grid's asymmetric end
/// can take it), each refined once by least squares. c[row] bounds the
/// chosen rounding's residual, whatever the scale.
__global__ __launch_bounds__(256) void BuildScreenKernel(
    const std::int8_t* __restrict__ qs8, const __half* __restrict__ d8, int n,
    int k, int ldq, std::uint8_t* __restrict__ qs4, __half* __restrict__ d4,
    float* __restrict__ c) {
  const int lane = threadIdx.x % kWave;
  const int row = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (row >= n)
    return;
  const int groups = k / 32;
  double e2 = 0.0, n8 = 0.0, n4 = 0.0;
  for (int g = lane; g < groups; g += kWave) {
    const std::int8_t* q = qs8 + static_cast<std::size_t>(row) * ldq + g * 32;
    const float dv =
        __half2float(d8[static_cast<std::size_t>(row) * groups + g]);
    int mx = 0, qm = 0;
    float w[32];
    for (int i = 0; i < 32; ++i) {
      const int a = abs(static_cast<int>(q[i]));
      if (a > mx) {
        mx = a;
        qm = q[i];
      }
      w[i] = static_cast<float>(q[i]) * dv;
    }
    __half dh = __float2half(dv * static_cast<float>(mx) / 7.5f);
    float ds = __half2float(dh);
    float ls = 0.0f;
    float best = ds != 0.0f ? GroupFit(w, ds, &ls) : 0.0f;
    const float m = static_cast<float>(qm) * dv;
    for (int ci = 0; ci <= 32 && best > 0.0f; ++ci) {
      const float t = -8.6f + 0.05f * static_cast<float>(ci % 17);
      const float tt = ci < 17 ? t : -t - 1.0f;  // -8.6..-7.8, 7.6..6.8
      float cand = __half2float(__float2half(m / tt));
      for (int it = 0; it < 2 && cand != 0.0f; ++it) {
        const float e = GroupFit(w, cand, &ls);
        if (e < best) {
          best = e;
          dh = __float2half(cand);
          ds = cand;
        }
        cand = __half2float(__float2half(ls));
      }
    }
    std::uint8_t* out = qs4 + static_cast<std::size_t>(row) * (k / 2) + g * 16;
    for (int j = 0; j < 16; ++j) {
      int qq[2];
      for (int h = 0; h < 2; ++h) {
        const float wv = w[2 * j + h];
        int v = ds != 0.0f ? static_cast<int>(rintf(wv / ds)) : 0;
        v = min(7, max(-8, v));
        qq[h] = v;
        const double w8 = static_cast<double>(wv);
        const double w4 = static_cast<double>(ds) * v;
        e2 += (w8 - w4) * (w8 - w4);
        n8 += w8 * w8;
        n4 += w4 * w4;
      }
      out[j] = static_cast<std::uint8_t>((qq[0] + 8) | ((qq[1] + 8) << 4));
    }
    d4[static_cast<std::size_t>(row) * groups + g] = dh;
  }
  e2 = WaveSumD(e2);
  n8 = WaveSumD(n8);
  n4 = WaveSumD(n4);
  if (lane == 0)
    c[row] = static_cast<float>(
        (sqrt(e2) + kRoundingMargin * (sqrt(n8) + sqrt(n4))) * 1.0001);
}

/// |x[t]| (rounded up) and the reset of the maxima and the candidate count.
__global__ __launch_bounds__(256) void ScreenNormKernel(
    const float* __restrict__ x, int ldx, int k, Scratch* __restrict__ sc) {
  __shared__ float red[256 / kWave];
  const int t = blockIdx.x;
  for (int h = threadIdx.x; h < k / 16; h += blockDim.x) {
    float hs = 0.0f;
    for (int i = 0; i < 16; ++i)
      hs += x[static_cast<std::size_t>(t) * ldx + h * 16 + i];
    sc->hsum[t][h] = hs;
  }
  float v = 0.0f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const float xv = x[static_cast<std::size_t>(t) * ldx + i];
    v = fmaf(xv, xv, v);
  }
  v = WaveSum(v);
  if (threadIdx.x % kWave == 0)
    red[threadIdx.x / kWave] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.0f;
    for (int w = 0; w < 256 / kWave; ++w)
      s += red[w];
    sc->nx[t] = sqrtf(s) * 1.0001f;
    sc->lmax[t] = Key(-INFINITY);
    if (t == 0)
      sc->count = 0;
  }
}

/// Screened values of the block's rows for every token, and the block's
/// best row of each token (best[t][b]). Lane l takes the 16-value halves l,
/// l + 32, ... of a row (8 nibble bytes each); a value q - 8 is summed as q
/// with -8 times the half's input sum. kK > 0: k is kK, and the stripe loop
/// unrolls (later stripes' loads in flight before earlier FMAs; same sums).
template<int kT, int kK = 0>
__global__ __launch_bounds__(256) void ScreenKernel(
    const std::uint8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k_arg, const float* __restrict__ x, int ldx, float* __restrict__ y,
    int ldy, int rows, const Scratch* __restrict__ sc,
    int2* __restrict__ best) {
  __shared__ float bv[kScreenWaves][kT];
  __shared__ int bi[kScreenWaves][kT];
  __shared__ float4 sx[kT >= 3 ? kT : 1][4][kWave];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row0 = (blockIdx.x * kScreenWaves + wave) * kScreenRowsPerWave;
  const int k = kK > 0 ? kK : k_arg;
  const int groups = k / 32;
  float acc[kScreenRowsPerWave][kT] = {};
  constexpr int kUnroll = kK > 0 ? kK / 512 : 1;
#pragma unroll kUnroll
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane * 16;
    if constexpr (kT >= 3) {
      if (wave < kT) {
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(wave) * ldx + off);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sx[wave][i][lane] = xp[i];
      }
      __syncthreads();
    }
    uint2 q[kScreenRowsPerWave];
    float ds[kScreenRowsPerWave];
#pragma unroll
    for (int r = 0; r < kScreenRowsPerWave; ++r) {
      const int row = min(row0 + r, n - 1);
      q[r] = *reinterpret_cast<const uint2*>(
          qs + static_cast<std::size_t>(row) * (k / 2) + off / 2);
      ds[r] = __half2float(d[static_cast<std::size_t>(row) * groups + off / 32]);
    }
    if constexpr (kT >= 3) {
      float qw[kScreenRowsPerWave][16];
#pragma unroll
      for (int r = 0; r < kScreenRowsPerWave; ++r) {
        const std::uint32_t w2[2] = {q[r].x, q[r].y};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const std::uint32_t lo = w2[h] & 0x0F0F0F0Fu;
          const std::uint32_t hi = (w2[h] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            qw[r][8 * h + 2 * j] = static_cast<float>((lo >> (8 * j)) & 0xFFu);
            qw[r][8 * h + 2 * j + 1] =
                static_cast<float>((hi >> (8 * j)) & 0xFFu);
          }
        }
      }
#pragma unroll
      for (int tt = 0; tt < kT; ++tt) {
        const float hs = sc->hsum[tt][off / 16];
        float s[kScreenRowsPerWave];
#pragma unroll
        for (int r = 0; r < kScreenRowsPerWave; ++r)
          s[r] = -8.0f * hs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 v = sx[tt][i][lane];
#pragma unroll
          for (int r = 0; r < kScreenRowsPerWave; ++r) {
            s[r] = fmaf(qw[r][4 * i + 0], v.x, s[r]);
            s[r] = fmaf(qw[r][4 * i + 1], v.y, s[r]);
            s[r] = fmaf(qw[r][4 * i + 2], v.z, s[r]);
            s[r] = fmaf(qw[r][4 * i + 3], v.w, s[r]);
          }
        }
#pragma unroll
        for (int r = 0; r < kScreenRowsPerWave; ++r)
          acc[r][tt] = fmaf(ds[r], s[r], acc[r][tt]);
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int tt = 0; tt < kT; ++tt) {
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
        const float hs = sc->hsum[tt][off / 16];
#pragma unroll
        for (int r = 0; r < kScreenRowsPerWave; ++r) {
          const std::uint32_t w2[2] = {q[r].x, q[r].y};
          float s = -8.0f * hs;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const std::uint32_t lo = w2[h] & 0x0F0F0F0Fu;
            const std::uint32_t hi = (w2[h] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              s = fmaf(static_cast<float>((lo >> (8 * j)) & 0xFFu),
                       xv[8 * h + 2 * j], s);
              s = fmaf(static_cast<float>((hi >> (8 * j)) & 0xFFu),
                       xv[8 * h + 2 * j + 1], s);
            }
          }
          acc[r][tt] = fmaf(ds[r], s, acc[r][tt]);
        }
      }
    }
  }
#pragma unroll
  for (int tt = 0; tt < kT; ++tt) {
    float v = -INFINITY;
    int vi = -1;
#pragma unroll
    for (int r = 0; r < kScreenRowsPerWave; ++r) {
      const float a = WaveSum(acc[r][tt]);
      const int row = row0 + r;
      if (row < n && tt < rows) {
        if (lane == 0)
          y[static_cast<std::size_t>(tt) * ldy + row] = a;
        if (a > v || vi < 0) {
          v = a;
          vi = row;
        }
      }
    }
    if (lane == 0) {
      bv[wave][tt] = v;
      bi[wave][tt] = vi;
    }
  }
  __syncthreads();
  if (threadIdx.x < rows && threadIdx.x < kT) {
    const int tt = threadIdx.x;
    float v = -INFINITY;
    int vi = -1;
    for (int w = 0; w < kScreenWaves; ++w)
      if (bi[w][tt] >= 0 && (vi < 0 || bv[w][tt] > v)) {
        v = bv[w][tt];
        vi = bi[w][tt];
      }
    best[static_cast<std::size_t>(tt) * gridDim.x + blockIdx.x] =
        make_int2(__float_as_int(v), vi);
  }
}

/// Each shard's best screened row, computed exactly: the largest of those
/// logits (a logit of the row) is each token's threshold.
__global__ __launch_bounds__(256) void ScreenPeakKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int k,
    int ldq, const float* __restrict__ x, int ldx,
    const int2* __restrict__ best, int blocks, Scratch* __restrict__ sc) {
  const int t = blockIdx.y;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  // One wave per shard.
  const int shard = blockIdx.x * (blockDim.x / kWave) + wave;
  const int b0 = shard * kShardBlocks;
  if (b0 >= blocks)
    return;
  int2 e = make_int2(__float_as_int(-INFINITY), -1);
  if (b0 + lane < blocks && lane < kShardBlocks)
    e = best[static_cast<std::size_t>(t) * blocks + b0 + lane];
  float v = e.y >= 0 ? __int_as_float(e.x) : -INFINITY;
  int vi = e.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, kWave);
    const int oi = __shfl_xor(vi, o, kWave);
    if (oi >= 0 && (vi < 0 || ov > v || (ov == v && oi < vi))) {
      v = ov;
      vi = oi;
    }
  }
  if (vi < 0)
    return;
  const float exact = ExactLogit(qs, d, k, ldq, vi,
                                 x + static_cast<std::size_t>(t) * ldx, lane);
  if (lane == 0 && exact == exact)  // a NaN logit sets no threshold
    atomicMax(&sc->lmax[t], Key(exact));
}

/// Rows whose upper bound reaches their token's largest lower bound become
/// candidates; every other logit is -inf.
__global__ __launch_bounds__(256) void ScreenSelectKernel(
    const float* __restrict__ c, int n, float* __restrict__ y, int ldy,
    Scratch* __restrict__ sc, std::int32_t* __restrict__ list, float margin) {
  // The threshold is an exact logit of the row: the row's maximum is at
  // least that, and a row whose upper bound stays below it cannot win.
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (i >= n)
    return;
  float* p = y + static_cast<std::size_t>(t) * ldy + i;
  const float a = *p;
  const float hi = a + c[i] * sc->nx[t] + kBoundMargin * (1.0f + fabsf(a));
  if (hi >= Unkey(sc->lmax[t]) + margin)
    list[atomicAdd(&sc->count, 1)] = t * n + i;
  else
    *p = -INFINITY;
}

/// The candidates' logits in GemvQ8's arithmetic (one wave per candidate:
/// lane l takes the 16-value halves l, l + 32, ... of the row, the same
/// fused sums, and WaveSum).
__global__ __launch_bounds__(256) void ScreenExactKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, const float* __restrict__ x, int ldx, float* __restrict__ y,
    int ldy, const Scratch* __restrict__ sc,
    const std::int32_t* __restrict__ list) {
  const int lane = threadIdx.x % kWave;
  const int waves = gridDim.x * (blockDim.x / kWave);
  const int m = sc->count;
  for (int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave; j < m;
       j += waves) {
    const int code = list[j];
    const int t = code / n, row = code % n;
    const float v = ExactLogit(qs, d, k, ldq, row,
                               x + static_cast<std::size_t>(t) * ldx, lane);
    if (lane == 0)
      y[static_cast<std::size_t>(t) * ldy + row] = v;
  }
}

int Blocks(int n, int per) { return (n + per - 1) / per; }

}  // namespace

std::size_t ScreenBytes(int n, int k) {
  return static_cast<std::size_t>(n) * (k / 2) +
         static_cast<std::size_t>(n) * (k / 32) * sizeof(__half) +
         static_cast<std::size_t>(n) * sizeof(float);
}

void BuildScreen(hipStream_t s, const Q8Matrix& src, std::uint8_t* qs,
                 __half* d, float* c) {
  if (src.k % 1024 != 0 || src.k > 4096)
    throw std::invalid_argument("nemochonk: screen needs k % 1024 == 0");
  BuildScreenKernel<<<Blocks(src.n, 256 / kWave), 256, 0, s>>>(
      src.qs, src.d, src.n, src.k, src.ldq, qs, d, c);
}

std::size_t ScreenScratchBytes(int n, int rows) {
  const std::size_t blocks = (n + kScreenBlockRows - 1) / kScreenBlockRows;
  return sizeof(Scratch) + static_cast<std::size_t>(n) * rows * sizeof(int) +
         blocks * rows * sizeof(int2);
}

void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin) {
  if (rows < 1 || rows > kScreenTokens || screen.n != w.n || screen.k != w.k)
    throw std::invalid_argument("nemochonk: screened head shape");
  auto* sc = static_cast<Scratch*>(scratch);
  auto* list = reinterpret_cast<std::int32_t*>(sc + 1);
  auto* best = reinterpret_cast<int2*>(list + static_cast<std::size_t>(w.n) *
                                                  kScreenTokens);
  const int blocks = Blocks(w.n, kScreenBlockRows);
  ScreenNormKernel<<<rows, 256, 0, s>>>(x, ldx, w.k, sc);
  switch (rows) {
    case 1:
      // One row: the unrolled stripe loop for the model's k (1.92 -> 1.83 ms
      // at 262,144 rows; with more rows the LDS path is faster as it is).
      if (w.k == 3072)
        ScreenKernel<1, 3072><<<blocks, 256, 0, s>>>(
            screen.qs, screen.d, w.n, w.k, x, ldx, logits, ldy, rows, sc, best);
      else
        ScreenKernel<1><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k,
                                               x, ldx, logits, ldy, rows, sc,
                                               best);
      break;
    case 2:
      ScreenKernel<2><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    case 3:
      ScreenKernel<3><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    case 4:
      ScreenKernel<4><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    case 5:
      ScreenKernel<5><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    case 6:
      ScreenKernel<6><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    case 7:
      ScreenKernel<7><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
    default:
      ScreenKernel<8><<<blocks, 256, 0, s>>>(screen.qs, screen.d, w.n, w.k, x,
                                             ldx, logits, ldy, rows, sc, best);
      break;
  }
  const int shards = Blocks(blocks, kShardBlocks);
  ScreenPeakKernel<<<dim3(Blocks(shards, 256 / kWave), rows), 256, 0, s>>>(
      w.qs, w.d, w.k, w.ldq, x, ldx, best, blocks, sc);
  ScreenSelectKernel<<<dim3(Blocks(w.n, 256), rows), 256, 0, s>>>(
      screen.c, w.n, logits, ldy, sc, list, margin);
  ScreenExactKernel<<<kExactBlocks, 256, 0, s>>>(w.qs, w.d, w.n, w.k, w.ldq, x,
                                                 ldx, logits, ldy, sc, list);
}

}  // namespace gufo::models::nemochonk::hipk
