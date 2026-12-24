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
constexpr int kScreenBlockRows = kScreenWaves * kScreenRowsPerWave;  // 32
/// Screen blocks per shard: each shard's best screened row is computed
/// exactly, and the largest of those logits is the row's threshold.
constexpr int kShardBlocks = 32;

/// Values per scale, and per unit (one lane's codes).
constexpr int kGroup = 32;
constexpr int kUnit = 64;
constexpr int kCols = 3072;
constexpr int kUnits = kCols / kUnit;
constexpr int kGroups = kCols / kGroup;
/// z sqrt(1 / 27) for a miss below 2^-50 a row and input
/// (z = sqrt(100 ln 2)), and the rounding of both dot products: each within
/// 1e-5 sum_b |w_b| |x_b|, |w_b| <= sqrt(32) s_b (|w'_b| 4/3 of that), and
/// sum_b s_b |x_b| <= sqrt(96) sqrt(sum_b s_b^2 |x_b|^2).
constexpr float kSlack = 8.3256f * 0.1924501f + 2e-3f;
/// The margin of the bound arithmetic itself, relative to the logit.
constexpr float kBoundMargin = 2e-5f;
/// A scale's code counts steps of 2^18 float bits (32 per octave).
constexpr int kScaleShift = 18;

/// Lane i receives lane (i ^ kOffset)'s value, as __shfl_xor does: a DPP
/// row_xmask or v_permlanex16 register move instead of an LDS round trip.
template<int kOffset>
__device__ inline float XorLane(float x) {
  const int v = __builtin_bit_cast(int, x);
  if constexpr (kOffset < 16)
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, v, 0x160 | kOffset, 0xF, 0xF, false));
  else
    return __builtin_bit_cast(
        float, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                            false));
}

__device__ inline float WaveSum(float v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  v += XorLane<1>(v);
  return v;
}

/// WaveSum of four rows' values at once; lanes 8 r to 8 r + 7 hold row r's,
/// to which each adds its own `tail` first.
__device__ inline float RowSums(const float (&v)[4], float tail, int lane) {
  const bool a = (lane & 16) != 0, b = (lane & 8) != 0;
  const float p = (a ? v[2] : v[0]) + XorLane<16>(a ? v[0] : v[2]);
  const float q = (a ? v[3] : v[1]) + XorLane<16>(a ? v[1] : v[3]);
  float s = (b ? q : p) + XorLane<8>(b ? p : q) + tail;
  s += XorLane<4>(s);
  s += XorLane<2>(s);
  s += XorLane<1>(s);
  return s;
}

/// a . b + c over four bytes, a's unsigned and b's signed.
__device__ inline int Dot4(std::uint32_t a, std::uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true,
                                 static_cast<int>(b), c, false);
}

/// Order-preserving unsigned key of a float (larger float, larger key).
__device__ inline std::uint32_t Key(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

__device__ inline float Unkey(std::uint32_t k) {
  return __uint_as_float((k & 0x80000000u) != 0 ? (k & 0x7FFFFFFFu) : ~k);
}

/// Column j's 16 bits of a mixed counter (MurmurHash3's finalizer), and u_j.
__device__ inline std::uint32_t DitherBits(int column) {
  auto h = static_cast<std::uint32_t>(column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h >> 16;
}
__device__ inline float Dither(int column) {
  return (static_cast<float>(DitherBits(column)) + 0.5f) * 0x1p-16f;
}

__device__ inline float Scale(std::uint32_t base, unsigned code) {
  return __uint_as_float(base + (code << kScaleShift));
}

/// A unit of an input rounded to 8 bits: its values in the order of the codes
/// (word k of `q[p]` goes with bits 2 p of code word k), and for each of its
/// two groups the scale times 2 / 3, minus sum_j (1 + u_j) q_j, and the
/// squared norm.
struct Unit {
  uint4 q[4];
  float4 dot;
  float2 square;
};

struct Scratch {
  float residual[kScreenTokens];      // |x - its rounding|, rounded up
  std::uint32_t lmax[kScreenTokens];  // key of the threshold
  int count;
  int pad[15];
  Unit units[kScreenTokens][kUnits];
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

/// Group g of a row of the head.
__device__ inline void ReadGroup(const std::int8_t* __restrict__ qs8,
                                 const __half* __restrict__ d8, int ldq,
                                 int row, int g, float (&w)[kGroup]) {
  const float dv =
      __half2float(d8[static_cast<std::size_t>(row) * kGroups + g]);
  const std::int8_t* q =
      qs8 + static_cast<std::size_t>(row) * ldq + g * kGroup;
#pragma unroll
  for (int j = 0; j < kGroup; ++j)
    w[j] = static_cast<float>(q[j]) * dv;
}

/// The float bits of the head's largest magnitude (above every finite value's
/// when one is not finite), and every row's norm, rounded up. One wave a row.
__global__ __launch_bounds__(256) void ScreenRangeKernel(
    const std::int8_t* __restrict__ qs8, const __half* __restrict__ d8, int n,
    int ldq, float* __restrict__ norms, std::uint32_t* __restrict__ peak) {
  const int lane = threadIdx.x % kWave;
  const int row = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (row >= n)
    return;
  std::uint32_t top = 0;
  float square = 0.0f;
  for (int g = lane; g < kGroups; g += kWave) {
    float w[kGroup];
    ReadGroup(qs8, d8, ldq, row, g, w);
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
      top = max(top, __float_as_uint(w[j]) & 0x7FFFFFFFu);
      square = fmaf(w[j], w[j], square);
    }
  }
  square = WaveSum(square);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    top = max(top, __shfl_xor(top, o, kWave));
  if (lane == 0) {
    norms[row] = sqrtf(square) * 1.0001f;
    atomicMax(peak, top);
  }
}

/// Two-bit codes and scale codes of every group (one a thread).
__global__ __launch_bounds__(256) void ScreenEncodeKernel(
    const std::int8_t* __restrict__ qs8, const __half* __restrict__ d8, int n,
    int ldq, std::uint32_t base, std::uint32_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(n) * kGroups)
    return;
  const int g = static_cast<int>(i % kGroups);
  float w[kGroup];
  ReadGroup(qs8, d8, ldq, static_cast<int>(i / kGroups), g, w);
  std::uint32_t top = 0;
#pragma unroll
  for (int j = 0; j < kGroup; ++j)
    top = max(top, __float_as_uint(w[j]) & 0x7FFFFFFFu);
  // The smallest scale that is not below the largest magnitude.
  const std::uint32_t code =
      top <= base ? 0u
                  : (top - base + (1u << kScaleShift) - 1u) >> kScaleShift;
  const float s = Scale(base, code);
  std::uint32_t words[2] = {};
#pragma unroll
  for (int j = 0; j < kGroup; ++j) {
    const float at = 1.5f * (w[j] / s + 1.0f) + Dither(g * kGroup + j);
    const int c = min(max(static_cast<int>(floorf(at)), 0), 3);
    words[j / 16] |= static_cast<std::uint32_t>(c)
                     << (8 * (j % 4) + 2 * (j % 16 / 4));
  }
  codes[2 * i] = words[0];
  codes[2 * i + 1] = words[1];
  scales[i] = static_cast<std::uint8_t>(code);
}

/// The input x[t] rounded to 8 bits a value with a scale per group, and the
/// reset of the maxima and the candidate count. One thread a group.
__global__ __launch_bounds__(kGroups) void ScreenPrepareKernel(
    const float* __restrict__ x, int ldx, Scratch* __restrict__ sc) {
  __shared__ float squares[kGroups];
  const int t = blockIdx.x, g = threadIdx.x;
  const float* in = x + static_cast<std::size_t>(t) * ldx + g * kGroup;
  float v[kGroup], peak = 0.0f;
#pragma unroll
  for (int j = 0; j < kGroup; ++j) {
    v[j] = in[j];
    peak = fmaxf(peak, fabsf(v[j]));
  }
  const float d = peak / 127.0f;
  const float inv = d > 0.0f ? 1.0f / d : 0.0f;
  std::uint32_t words[8] = {};
  float dithered = 0.0f, norm = 0.0f, rest = 0.0f;
#pragma unroll
  for (int j = 0; j < kGroup; ++j) {
    const float q = fminf(127.0f, fmaxf(-127.0f, rintf(v[j] * inv)));
    // A NaN or infinite value leaves a NaN residual: no row is a candidate.
    const float r = v[j] - d * q;
    words[j / 4] |= (static_cast<std::uint32_t>(static_cast<int>(q)) & 0xFFu)
                    << (8 * (j % 4));
    dithered = fmaf(1.0f + Dither(g * kGroup + j), q, dithered);
    norm = fmaf(q, q, norm);
    rest = fmaf(r, r, rest);
  }
  squares[g] = rest;
  Unit& unit = sc->units[t][g / 2];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    auto* q = reinterpret_cast<std::uint32_t*>(&unit.q[p]) + 2 * (g % 2);
    q[0] = words[p];
    q[1] = words[4 + p];
  }
  auto* dot = reinterpret_cast<float*>(&unit.dot) + 2 * (g % 2);
  dot[0] = d / 1.5f;
  dot[1] = -dithered;
  reinterpret_cast<float*>(&unit.square)[g % 2] = d * d * norm;
  __syncthreads();
  if (g == 0) {
    float sum = 0.0f;
    for (const float r : squares)
      sum += r;
    sc->residual[t] = sqrtf(sum) * 1.0001f;
    sc->lmax[t] = Key(-INFINITY);
    if (t == 0)
      sc->count = 0;
  }
}

/// What a lane adds to its row for one unit: the sketch's dot product and the
/// bound's square.
struct Part {
  float dot, square;
};
__device__ inline Part Score(const uint4& codes, std::uint16_t scales,
                             std::uint32_t base, const Unit& x) {
  int dot[2] = {0, 0};
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const auto plane = [&](std::uint32_t word) {
      return (word >> (2 * p)) & 0x03030303u;
    };
    dot[0] = Dot4(plane(codes.x), x.q[p].x, dot[0]);
    dot[0] = Dot4(plane(codes.y), x.q[p].y, dot[0]);
    dot[1] = Dot4(plane(codes.z), x.q[p].z, dot[1]);
    dot[1] = Dot4(plane(codes.w), x.q[p].w, dot[1]);
  }
  const float s0 = Scale(base, scales & 0xFFu);
  const float s1 = Scale(base, scales >> 8);
  return {fmaf(s1 * x.dot.z, static_cast<float>(dot[1]) + x.dot.w,
               s0 * x.dot.x * (static_cast<float>(dot[0]) + x.dot.y)),
          fmaf(s0 * s0, x.square.x, s1 * s1 * x.square.y)};
}

/// Upper bounds y[t] of the block's rows for every token, and the block's
/// best row of each token by its screened value (best[t][b]). Lane l takes
/// unit l of each of its wave's rows, and one of the 16 units past the 32nd
/// for each half of a row's eight lanes (RowSums).
template<int kT>
__global__ __launch_bounds__(256) void ScreenKernel(
    const uint4* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const float* __restrict__ norms, std::uint32_t base, int n,
    float* __restrict__ y, int ldy, const Scratch* __restrict__ sc,
    int2* __restrict__ best) {
  constexpr int kTails = (kUnits - kWave) / (kWave / kScreenRowsPerWave);
  static_assert(kTails == 2);
  __shared__ Unit staged[kT * kUnits];
  __shared__ float bv[kT][kScreenBlockRows];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int block_row = blockIdx.x * kScreenBlockRows;
  const int row0 = block_row + wave * kScreenRowsPerWave;
  // Every load first: 18 bytes a unit. n is a multiple of the block's rows.
  uint4 c[kScreenRowsPerWave], ct[kTails];
  std::uint16_t s[kScreenRowsPerWave], st[kTails];
  const std::size_t first = static_cast<std::size_t>(row0) * kUnits;
#pragma unroll
  for (int r = 0; r < kScreenRowsPerWave; ++r) {
    c[r] = codes[first + r * kUnits + lane];
    s[r] = scales[first + r * kUnits + lane];
  }
  const int own = lane / 8;
#pragma unroll
  for (int i = 0; i < kTails; ++i) {
    const std::size_t at = first + own * kUnits + kWave + 8 * i + lane % 8;
    ct[i] = codes[at];
    st[i] = scales[at];
  }
  const int row = row0 + own;
  const float norm = norms[row];
  for (int i = threadIdx.x; i < kT * kUnits; i += blockDim.x)
    staged[i] = sc->units[i / kUnits][i % kUnits];
  __syncthreads();
#pragma unroll 1
  for (int t = 0; t < kT; ++t) {
    const Unit x = staged[t * kUnits + lane];
    float sums[kScreenRowsPerWave], squares[kScreenRowsPerWave];
#pragma unroll
    for (int r = 0; r < kScreenRowsPerWave; ++r) {
      const Part part = Score(c[r], s[r], base, x);
      sums[r] = part.dot;
      squares[r] = part.square;
    }
    float tail = 0.0f, tail_square = 0.0f;
#pragma unroll
    for (int i = 0; i < kTails; ++i) {
      const Part part = Score(ct[i], st[i], base,
                              staged[t * kUnits + kWave + 8 * i + lane % 8]);
      tail += part.dot;
      tail_square += part.square;
    }
    const float v = RowSums(sums, tail, lane);
    const float e = fmaf(norm, sc->residual[t],
                         kSlack * sqrtf(RowSums(squares, tail_square, lane)));
    if (lane % 8 == 0) {
      y[static_cast<std::size_t>(t) * ldy + row] =
          v + e + kBoundMargin * (fabsf(v) + e);
      bv[t][row - block_row] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < kT) {
    const int t = threadIdx.x;
    float v = bv[t][0];
    int vi = 0;
    for (int r = 1; r < kScreenBlockRows; ++r)
      if (bv[t][r] > v) {
        v = bv[t][r];
        vi = r;
      }
    best[static_cast<std::size_t>(t) * gridDim.x + blockIdx.x] =
        make_int2(__float_as_int(v), block_row + vi);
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
    int n, float* __restrict__ y, int ldy, Scratch* __restrict__ sc,
    std::int32_t* __restrict__ list, float margin) {
  // The threshold is an exact logit of the row: the row's maximum is at
  // least that, and a row whose upper bound stays below it cannot win.
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (i >= n)
    return;
  float* p = y + static_cast<std::size_t>(t) * ldy + i;
  if (*p >= Unkey(sc->lmax[t]) + margin)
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
  return static_cast<std::size_t>(n) * (k / 4 + k / kGroup) +
         static_cast<std::size_t>(n) * sizeof(float);
}

ScreenMatrix BuildScreen(hipStream_t s, const Q8Matrix& src, void* memory) {
  if (src.k != kCols || src.n % kScreenBlockRows != 0)
    throw std::invalid_argument("nemochonk: screen needs k 3072");
  const auto n = static_cast<std::size_t>(src.n);
  auto* codes = static_cast<uint4*>(memory);
  auto* scales = reinterpret_cast<std::uint16_t*>(codes + n * kUnits);
  auto* norms = reinterpret_cast<float*>(scales + n * kUnits);
  // The first row's code word holds the peak until the codes are written.
  auto* peak = reinterpret_cast<std::uint32_t*>(codes);
  std::uint32_t top = 0;
  hipMemsetAsync(peak, 0, sizeof(*peak), s);
  ScreenRangeKernel<<<Blocks(src.n, 256 / kWave), 256, 0, s>>>(
      src.qs, src.d, src.n, src.ldq, norms, peak);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpyAsync(&top, peak, sizeof(top), hipMemcpyDeviceToHost, s) !=
          hipSuccess ||
      hipStreamSynchronize(s) != hipSuccess)
    throw std::runtime_error("nemochonk: head screen range");
  constexpr std::uint32_t kStep = 1u << kScaleShift;
  top = (top + kStep - 1) / kStep * kStep;
  // Scales stay normal, and far enough from the smallest ones to square.
  if (top >= 0x7F800000u || top < 0x30000000u)
    return {};
  const std::uint32_t base = top - (255u << kScaleShift);
  ScreenEncodeKernel<<<static_cast<unsigned>((n * kGroups + 255) / 256), 256, 0,
                       s>>>(src.qs, src.d, src.n, src.ldq, base,
                            reinterpret_cast<std::uint32_t*>(codes),
                            reinterpret_cast<std::uint8_t*>(scales));
  return {codes, scales, norms, base, src.n, src.k};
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
  ScreenPrepareKernel<<<rows, kGroups, 0, s>>>(x, ldx, sc);
  const auto screen_rows = [&](auto kernel) {
    kernel<<<blocks, 256, 0, s>>>(screen.codes, screen.scales, screen.norms,
                                  screen.base, w.n, logits, ldy, sc, best);
  };
  switch (rows) {
    case 1:
      screen_rows(ScreenKernel<1>);
      break;
    case 2:
      screen_rows(ScreenKernel<2>);
      break;
    case 3:
      screen_rows(ScreenKernel<3>);
      break;
    case 4:
      screen_rows(ScreenKernel<4>);
      break;
    case 5:
      screen_rows(ScreenKernel<5>);
      break;
    case 6:
      screen_rows(ScreenKernel<6>);
      break;
    case 7:
      screen_rows(ScreenKernel<7>);
      break;
    default:
      screen_rows(ScreenKernel<8>);
      break;
  }
  const int shards = Blocks(blocks, kShardBlocks);
  ScreenPeakKernel<<<dim3(Blocks(shards, 256 / kWave), rows), 256, 0, s>>>(
      w.qs, w.d, w.k, w.ldq, x, ldx, best, blocks, sc);
  ScreenSelectKernel<<<dim3(Blocks(w.n, 256), rows), 256, 0, s>>>(
      w.n, logits, ldy, sc, list, margin);
  ScreenExactKernel<<<kExactBlocks, 256, 0, s>>>(w.qs, w.d, w.n, w.k, w.ldq, x,
                                                 ldx, logits, ldy, sc, list);
}

}  // namespace gufo::models::nemochonk::hipk
