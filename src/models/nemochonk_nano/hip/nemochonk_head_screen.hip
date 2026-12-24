#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_q6k.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;
constexpr int kThreads = 256;
constexpr int kScreenTokens = kScreenRows;
constexpr int kExactBlocks = 256;
constexpr int kScreenBlockRows = kThreads;  // a lane a row
/// Screen blocks per shard: each shard's best screened row is computed
/// exactly, and the largest of those logits is the row's threshold.
constexpr int kShardBlocks = 4;

constexpr int kCols = 3072;
constexpr int kWords = kCols / 32;  // sign words of a row
constexpr int kSteps = kWords / 4;  // uint4 of a row
/// Of them in the first sketch: half leave 7 to 84 thousand rows of three
/// texts, two thirds 1 to 26 thousand.
constexpr int kPrefixSteps = 16;
constexpr int kPrefixWords = 4 * kPrefixSteps;
constexpr int kSignWords = kWords - kPrefixWords;  // a row's other signs
constexpr int kRestWords = kSignWords + kWords;    // and its second bits
/// What the head's mean direction is scaled by.
constexpr float kMeanScale = 0.3f;
/// Blocks an input that take the rows the first sketch leaves.
constexpr int kRestBlocks = 64;
/// Bits of a rotated input value (two's complement).
constexpr int kPlanes = 5;
constexpr int kInputMax = (1 << (kPlanes - 1)) - 1;
/// The code error's bound in standard deviations: exp(-z^2 / 2) = 2^-50 a
/// row and input (z = sqrt(100 ln 2)).
constexpr float kSigmas = 8.3256f;
/// The rounding of the rotations, the scales and the bound's own arithmetic,
/// relative to |w| |x| (each some 1e-6).
constexpr float kRounding = 2e-5f;
/// Codes 2 c - 3 with |v| in units of this many root mean squares.
constexpr float kStep = 0.996f;

/// Lane i receives lane (i ^ kOffset)'s value, as __shfl_xor does: a DPP
/// row_xmask or v_permlanex16 register move instead of an LDS round trip.
template<int kOffset, class T>
__device__ inline T XorLane(T x) {
  const int v = __builtin_bit_cast(int, x);
  if constexpr (kOffset < 16)
    return __builtin_bit_cast(
        T, __builtin_amdgcn_update_dpp(0, v, 0x160 | kOffset, 0xF, 0xF, false));
  else
    return __builtin_bit_cast(
        T, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                        false));
}

template<class T>
__device__ inline T WaveSum(T v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  v += XorLane<1>(v);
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

/// Random bits of position i of round r (a mixed counter: MurmurHash3's
/// finalizer).
__device__ inline std::uint32_t Random(int r, int i) {
  auto h = static_cast<std::uint32_t>(r * kCols + i + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}
/// The random sign of rotation round r, as a float's sign bit.
__device__ inline std::uint32_t SignBit(int r, int i) {
  return Random(r, i) & 0x80000000u;
}
/// The rotated value v, in units of the input's step, rounded up with a
/// probability of its fraction: an error of mean 0 for every v.
__device__ inline int Dither(float v, int i) {
  const float u = static_cast<float>(Random(2, i) >> 8) * 0x1p-24f;
  return min(static_cast<int>(floorf(v + u)), kInputMax);
}
__device__ inline float Flip(float v, std::uint32_t sign) {
  return __uint_as_float(__float_as_uint(v) ^ sign);
}

/// Rotates a row of kCols values with a block of kThreads: two rounds of
/// random signs and an orthonormal 1,024-point Walsh-Hadamard transform of
/// each third, the thirds shuffled into each other in between. `load(i)`
/// gives value i; the result is in `a` (behind a barrier).
template<class Load>
__device__ __forceinline__ void Rotate(float (&a)[kCols], const Load& load) {
  constexpr int kPoints = 1024, kThirds = kCols / kPoints;
  static_assert(kThreads == kPoints / 4 && kThirds == 3);
  const int tid = threadIdx.x;
  // The thread's i-th value of a radix-4 step over base-4 digit p.
  const auto at = [&](int p, int i) {
    const int low = tid & ((1 << (2 * p)) - 1);
    return ((tid >> (2 * p)) << (2 * p + 2)) | (i << (2 * p)) | low;
  };
  float v[kThirds][4];
#pragma unroll
  for (int round = 0; round < 2; ++round) {
#pragma unroll
    for (int p = 4; p >= 0; --p) {
#pragma unroll
      for (int c = 0; c < kThirds; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = c * kPoints + at(p, i);
          if (p == 4)
            v[c][i] = Flip(round == 0 ? load(j) : a[j % 3 * kPoints + j / 3],
                           SignBit(round, j));
          else
            v[c][i] = a[j];
        }
      if (p == 4 && round > 0)
        __syncthreads();
#pragma unroll
      for (int c = 0; c < kThirds; ++c) {
        const float s0 = v[c][0] + v[c][1], d0 = v[c][0] - v[c][1];
        const float s1 = v[c][2] + v[c][3], d1 = v[c][2] - v[c][3];
        a[c * kPoints + at(p, 0)] = 0.5f * (s0 + s1);
        a[c * kPoints + at(p, 1)] = 0.5f * (d0 + d1);
        a[c * kPoints + at(p, 2)] = 0.5f * (s0 - s1);
        a[c * kPoints + at(p, 3)] = 0.5f * (d0 - d1);
      }
      __syncthreads();
    }
  }
}

/// The sum over a block's waves of v (one value a thread).
__device__ inline float BlockSum(float v, float (&part)[kThreads / kWave][3]) {
  v = WaveSum(v);
  if (threadIdx.x % kWave == 0)
    part[threadIdx.x / kWave][0] = v;
  __syncthreads();
  v = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / kWave; ++w)
    v += part[w][0];
  __syncthreads();
  return v;
}

/// A rotated input in kPlanes-bit integers k (value: k * delta) and what the
/// bounds add to the sums over its values before a row's scale.
struct Query {
  std::uint32_t planes[kSteps][kPlanes][4];  // bit b of the values 128 c + ...
  float delta;
  int prefix_sum;  // of k over the first sketch's values
  int sum;       // of k
  float add[3];  // slack of the prefix, the one-bit and the two-bit estimate
  // The same values for the first bits' sums, k = 2 h + l: of word 4 j + c,
  // [j][0][c] the bits l and [j][1 + g][c] the four-bit h of values g, g + 4,
  // ..., g + 28.
  std::uint32_t halves[kSteps][5][4];
};

struct Scratch {
  Query query[kScreenTokens];
  std::uint32_t lmax[kScreenTokens];  // key of the threshold
  int left[kScreenTokens];            // rows the first sketch leaves
  int count;                          // rows the one-bit sketch leaves
  int pad[15];
};

/// Bit b's weight.
__device__ inline int PlaneWeight(int b) {
  return b == kPlanes - 1 ? -(1 << b) : 1 << b;
}

/// GemvQ8's logit of `row` for x (one wave; lane 0 holds the result).
__device__ inline float ExactLogit(const std::int8_t* __restrict__ qs,
                                   const __half* __restrict__ d, int k, int ldq,
                                   int row, const float* __restrict__ x,
                                   int lane) {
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

/// GemvQ6's logit of `row` for x (one wave; lane 0 holds the result).
/// Matches GemvQ6Rows's exact 512-stripe / 16-element-per-lane order bit for bit.
__device__ inline float ExactLogitQ6(const std::uint8_t* __restrict__ ql,
                                     const std::uint8_t* __restrict__ qh,
                                     const std::int8_t* __restrict__ scales,
                                     const __half* __restrict__ d, int k,
                                     int ld_ql, int row,
                                     const float* __restrict__ x, int lane) {
  const int k_qh = Q6QhStride(k), k_sc = Q6ScStride(k), k_sb = k / 256;
  const int lane_off = lane * 16;
  const int ql_lane = Q6QlOffset16(lane_off);
  const int qh_lane = Q6QhOffset16(lane_off);
  const int ql_shift = Q6QlShift(lane_off);
  const int qh_shift = Q6QhShift(lane_off);
  float acc = 0.0f;
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane_off;
    if (off < k) {
      const uint4 ql4 = *reinterpret_cast<const uint4*>(
          ql + static_cast<std::size_t>(row) * ld_ql + (off0 >> 1) + ql_lane);
      const uint4 qh4 = *reinterpret_cast<const uint4*>(
          qh + static_cast<std::size_t>(row) * k_qh + (off0 >> 2) + qh_lane);
      const int4 q = Q6Unpack16(ql4, qh4, ql_shift, qh_shift);
      const float scv =
          __half2float(
              d[static_cast<std::size_t>(row) * k_sb + (off >> 8)]) *
          static_cast<float>(
              scales[static_cast<std::size_t>(row) * k_sc + (off >> 4)]);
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
  }
  return WaveSum(acc);
}

/// Rotates one row of the head (a block a row) from `scaled(i)` and writes its
/// codes, its scales, and the largest slacks of all rows.
template<class Scaled>
__device__ __forceinline__ void ScreenBuildRow(
    float (&a)[kCols], float (&part)[kThreads / kWave][3], const Scaled& scaled,
    const float* __restrict__ mean, int row,
    std::uint32_t* __restrict__ prefix, std::uint32_t* __restrict__ rest,
    float* __restrict__ prefix_scales, float2* __restrict__ scales,
    std::uint32_t* __restrict__ peaks) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  float along = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads)
    along = fmaf(scaled(i), mean[i], along);
  along = (kMeanScale - 1.0f) * BlockSum(along, part);
  Rotate(a, [&](int i) { return fmaf(along, mean[i], scaled(i)); });
  const auto total = [&](float x, float y, float (&out)[2]) {
    part[wave][0] = 0.0f;
    x = WaveSum(x);
    y = WaveSum(y);
    if (lane == 0) {
      part[wave][0] = x;
      part[wave][1] = y;
    }
    __syncthreads();
    out[0] = out[1] = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / kWave; ++w) {
      out[0] += part[w][0];
      out[1] += part[w][1];
    }
    __syncthreads();
  };
  float square = 0.0f, one = 0.0f, first = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads) {
    square = fmaf(a[i], a[i], square);
    one += fabsf(a[i]);
    if (i < 32 * kPrefixWords)
      first += fabsf(a[i]);
  }
  float s[2], t[2], h[2];
  total(square, one, s);
  total(first, 0.0f, h);
  const float step = kStep * sqrtf(s[0] / kCols);
  // The two-bit code of v is 2 c - 3: +-1 below the step, +-3 above.
  float dot = 0.0f, codes = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads) {
    const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
    dot = fmaf(m, fabsf(a[i]), dot);
    codes += m * m;
  }
  total(dot, codes, t);
  if (tid < kWords) {
    std::uint32_t b1 = 0, b0 = 0;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const float v = a[32 * tid + i];
      const std::uint32_t up = v >= 0.0f ? 1u : 0u;
      const std::uint32_t far = fabsf(v) >= step ? 1u : 0u;
      b1 |= up << i;
      b0 |= (far == up ? 1u : 0u) << i;  // -3 0, -1 1, +1 2, +3 3
    }
    const std::size_t block = row / kThreads;
    std::uint32_t* others = rest + static_cast<std::size_t>(row) * kRestWords;
    if (tid < kPrefixWords)
      prefix[((block * kPrefixSteps + tid / 4) * kThreads + row % kThreads) * 4 +
             tid % 4] = b1;
    else
      others[tid - kPrefixWords] = b1;
    others[kSignWords + tid] = b0;
  }
  if (tid == 0) {
    // f = |v|^2 / (c . v): f c - v is orthogonal to v.
    const bool some = s[0] > 0.0f;
    const float f0 = some ? s[0] / h[0] : 0.0f;
    const float f1 = some ? s[0] / s[1] : 0.0f;
    const float f2 = some ? s[0] / t[0] : 0.0f;
    prefix_scales[row] = f0;
    scales[row] = make_float2(f1, f2);
    if (some) {
      const auto peak = [&](int code, float f, float squares) {
        const float v = s[0] / (f * f);
        atomicMax(&peaks[2 * code],
                  __float_as_uint(sqrtf(fmaxf(squares - v, 0.0f))));
        atomicMax(&peaks[2 * code + 1], __float_as_uint(sqrtf(v)));
      };
      peak(0, f0, static_cast<float>(32 * kPrefixWords));
      peak(1, f1, static_cast<float>(kCols));
      peak(2, f2, t[1]);
    }
    if (!(s[0] < 1e30f) || (some && !(s[0] >= 1e-30f && h[0] > 0.0f)))
      atomicMax(&peaks[0], 0x7F800000u);  // no screen for such a head
  }
}

__global__ __launch_bounds__(kThreads) void ScreenBuildKernel(
    const std::int8_t* __restrict__ qs8, const __half* __restrict__ d8,
    int ldq, const float* __restrict__ columns, const float* __restrict__ mean,
    std::uint32_t* __restrict__ prefix, std::uint32_t* __restrict__ rest,
    float* __restrict__ prefix_scales, float2* __restrict__ scales,
    std::uint32_t* __restrict__ peaks) {
  __shared__ float a[kCols];
  __shared__ float part[kThreads / kWave][3];
  const int row = blockIdx.x;
  const auto scaled = [&](int i) {
    return static_cast<float>(qs8[static_cast<std::size_t>(row) * ldq + i]) *
           __half2float(d8[static_cast<std::size_t>(row) * kWords + i / 32]) *
           columns[i];
  };
  ScreenBuildRow(a, part, scaled, mean, row, prefix, rest, prefix_scales,
                 scales, peaks);
}

__global__ __launch_bounds__(kThreads) void ScreenBuildQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ qscales, const __half* __restrict__ d6,
    int ld_ql, const float* __restrict__ columns,
    const float* __restrict__ mean, std::uint32_t* __restrict__ prefix,
    std::uint32_t* __restrict__ rest, float* __restrict__ prefix_scales,
    float2* __restrict__ scales, std::uint32_t* __restrict__ peaks) {
  __shared__ float a[kCols];
  __shared__ float part[kThreads / kWave][3];
  const int row = blockIdx.x;
  const std::uint8_t* ql_r = ql + static_cast<std::size_t>(row) * ld_ql;
  const std::uint8_t* qh_r =
      qh + static_cast<std::size_t>(row) * Q6QhStride(kCols);
  const std::int8_t* sc_r =
      qscales + static_cast<std::size_t>(row) * Q6ScStride(kCols);
  const __half* d_r = d6 + static_cast<std::size_t>(row) * (kCols / 256);
  const auto scaled = [&](int i) {
    return Q6DequantElement(ql_r, qh_r, sc_r, d_r, i) * columns[i];
  };
  ScreenBuildRow(a, part, scaled, mean, row, prefix, rest, prefix_scales,
                 scales, peaks);
}

/// Rotates the inputs, rounds them, and resets the maxima and the candidate
/// count. A block an input.
__global__ __launch_bounds__(kThreads) void ScreenPrepareKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ columns,
    const float* __restrict__ mean, float2 slack0, float2 slack1, float2 slack2, Scratch* __restrict__ sc) {
  __shared__ float a[kCols];
  __shared__ float part[kThreads / kWave][3];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const float* in = x + static_cast<std::size_t>(t) * ldx;
  float along = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads)
    along = fmaf(in[i] * columns[i], mean[i], along);
  along = (1.0f / kMeanScale - 1.0f) * BlockSum(along, part);
  Rotate(a, [&](int i) { return fmaf(along, mean[i], in[i] * columns[i]); });
  float top = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads)
    top = fmaxf(top, fabsf(a[i]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    top = fmaxf(top, __shfl_xor(top, o, kWave));
  if (lane == 0)
    part[wave][0] = top;
  __syncthreads();
  top = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / kWave; ++w)
    top = fmaxf(top, part[w][0]);
  __syncthreads();
  const float delta = top / static_cast<float>(kInputMax);
  const float inv = delta > 0.0f ? 1.0f / delta : 0.0f;
  int sum = 0, prefix_sum = 0;
  float square = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads) {
    const int k = Dither(a[i] * inv, i);
    sum += k;
    if (i < 32 * kPrefixWords)
      prefix_sum += k;
    square = fmaf(a[i], a[i], square);
  }
  sum = WaveSum(sum);
  prefix_sum = WaveSum(prefix_sum);
  square = WaveSum(square);
  if (lane == 0) {
    part[wave][0] = __int_as_float(sum);
    part[wave][1] = square;
    part[wave][2] = __int_as_float(prefix_sum);
  }
  __syncthreads();
  Query& q = sc->query[t];
  if (tid < kWords) {
    std::uint32_t planes[kPlanes] = {};
    std::uint32_t high[4] = {};
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int k = Dither(a[32 * tid + i] * inv, 32 * tid + i);
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        planes[b] |= (static_cast<std::uint32_t>(k >> b) & 1u) << i;
      high[i % 4] |= (static_cast<std::uint32_t>(k >> 1) & 15u) << (i / 4 * 4);
    }
#pragma unroll
    for (int b = 0; b < kPlanes; ++b)
      q.planes[tid / 4][b][tid % 4] = planes[b];
    q.halves[tid / 4][0][tid % 4] = planes[0];
#pragma unroll
    for (int g = 0; g < 4; ++g)
      q.halves[tid / 4][1 + g][tid % 4] = high[g];
  }
  if (tid == 0) {
    sum = prefix_sum = 0;
    square = 0.0f;
    for (int w = 0; w < kThreads / kWave; ++w) {
      sum += __float_as_int(part[w][0]);
      square += part[w][1];
      prefix_sum += __float_as_int(part[w][2]);
    }
    // A NaN or infinite value leaves a NaN bound: no row is a candidate.
    const float norm = sqrtf(square);
    q.delta = delta;
    q.prefix_sum = prefix_sum;
    q.sum = sum;
    // Two independent errors of mean 0. The code's is orthogonal to the row,
    // in a direction the random rotation makes uniform. The input's rounding
    // is a sum of independent terms, each within an interval of |code| delta
    // (Hoeffding); |code|^2 = |v / f|^2 + |v / f - code|^2.
    const auto add = [&](float2 slack) {
      const float error = slack.x, scaled = slack.y;
      const float code = error * norm / sqrtf(static_cast<float>(kCols - 1));
      const float input = 0.5f * delta * sqrtf(error * error + scaled * scaled);
      return kSigmas * sqrtf(code * code + input * input) +
             kRounding * scaled * norm;
    };
    q.add[0] = add(slack0);
    q.add[1] = add(slack1);
    q.add[2] = add(slack2);
    sc->lmax[t] = Key(-INFINITY);
    sc->left[t] = 0;
    if (t == 0)
      sc->count = 0;
  }
}

/// n += the set bits of x & plane. One unit the compiler cannot take apart:
/// from the expression it schedules every AND before the counts and spills.
__device__ __forceinline__ void CountBits(std::uint32_t x, std::uint32_t plane,
                                          int& n) {
  std::uint32_t both;
  asm("v_and_b32_e32 %1, %2, %3\n\tv_bcnt_u32_b32 %0, %1, %0"
      : "+v"(n), "=&v"(both)
      : "s"(plane), "v"(x));
}

/// n += the products of x's eight four-bit values (unsigned) and y's
/// (signed). One unit, as CountBits.
__device__ __forceinline__ void DotNibbles(std::uint32_t x, std::uint32_t y,
                                           int& n) {
  asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]"
      : "+v"(n)
      : "v"(x), "s"(y));
}

/// Upper bounds y[t] of the block's rows for every input from the first of
/// their sign bits (a lane a row: the input's low bits are counted, its high
/// halves summed by four-bit dot products; both are the same for the whole
/// wave), and the block's best row of each input by its estimate (best[t][b]).
/// kDelta, here and below: `delta` (row stride ldy) is part of every logit.
template<int kT, bool kDelta>
__global__ __launch_bounds__(kThreads) void ScreenKernel(
    const uint4* __restrict__ signs, const float* __restrict__ scales,
    float* __restrict__ y, int ldy, const Scratch* __restrict__ sc,
    int2* __restrict__ best, const float* __restrict__ delta) {
  __shared__ float2 top[kThreads / kWave][kT];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row = blockIdx.x * kThreads + threadIdx.x;
  // The block's waves read neighbouring addresses together.
  const uint4* at = signs +
                    static_cast<std::size_t>(blockIdx.x) * kPrefixSteps * kThreads +
                    threadIdx.x;
  const float f = scales[row];
  // The loop's body stays below the 32 KB instruction cache (44 bytes a word
  // and input).
  constexpr int kChunk = kT <= 4   ? kPrefixSteps
                         : kT <= 8 ? kPrefixSteps / 2
                                   : kPrefixSteps / 4;
  static_assert(kPrefixSteps % kChunk == 0);
  int low[kT] = {}, high[kT] = {};
#pragma nounroll
  for (int from = 0; from < kPrefixSteps; from += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j)
      c[j] = at[(from + j) * kThreads];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const std::uint32_t bits[4] = {c[j].x, c[j].y, c[j].z, c[j].w};
      // Bits g, g + 4, ... of each word as eight four-bit values.
      std::uint32_t ones[4][4];
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
      for (int t = 0; t < kT; ++t) {
        // Constant for the launch: scalar loads.
        const auto* half =
            (const __attribute__((address_space(4))) std::uint32_t*)sc->query[t]
                .halves[from + j];
#pragma unroll
        for (int w = 0; w < 4; ++w)
          CountBits(bits[w], half[w], low[t]);
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            DotNibbles(ones[g][w], half[4 * (1 + g) + w], high[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    const int s = 2 * (2 * high[t] + low[t]) - sc->query[t].prefix_sum;
    const float dot = sc->query[t].delta * static_cast<float>(s);
    y[static_cast<std::size_t>(t) * ldy + row] =
        f * (dot + sc->query[t].add[0]);
    float v = f * dot;
    if constexpr (kDelta)
      v += delta[static_cast<std::size_t>(t) * ldy + row];
    int vi = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(v, o, kWave);
      const int oi = __shfl_xor(vi, o, kWave);
      if (ov > v || (ov == v && oi < vi)) {
        v = ov;
        vi = oi;
      }
    }
    if (lane == 0)
      top[wave][t] = make_float2(v, __int_as_float(row + vi));
  }
  __syncthreads();
  if (threadIdx.x < kT) {
    const int t = threadIdx.x;
    float2 v = top[0][t];
    for (int w = 1; w < kThreads / kWave; ++w)
      if (top[w][t].x > v.x)
        v = top[w][t];
    best[static_cast<std::size_t>(t) * gridDim.x + blockIdx.x] =
        make_int2(__float_as_int(v.x), __float_as_int(v.y));
  }
}

/// Each shard's best screened row, computed exactly: the largest of those
/// logits (a logit of the row) is each token's threshold.
template<bool kDelta>
__global__ __launch_bounds__(256) void ScreenPeakKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int k,
    int ldq, const float* __restrict__ x, int ldx,
    const int2* __restrict__ best, int blocks, Scratch* __restrict__ sc,
    const float* __restrict__ delta, int ldy) {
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
  float exact = ExactLogit(qs, d, k, ldq, vi,
                           x + static_cast<std::size_t>(t) * ldx, lane);
  if constexpr (kDelta)
    exact += delta[static_cast<std::size_t>(t) * ldy + vi];
  if (lane == 0 && exact == exact)  // a NaN logit sets no threshold
    atomicMax(&sc->lmax[t], Key(exact));
}

template<bool kDelta>
__global__ __launch_bounds__(256) void ScreenPeakQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ qscales, const __half* __restrict__ d,
    int k, int ld_ql, const float* __restrict__ x, int ldx,
    const int2* __restrict__ best, int blocks, Scratch* __restrict__ sc,
    const float* __restrict__ delta, int ldy) {
  const int t = blockIdx.y;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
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
  float exact = ExactLogitQ6(ql, qh, qscales, d, k, ld_ql, vi,
                             x + static_cast<std::size_t>(t) * ldx, lane);
  if constexpr (kDelta)
    exact += delta[static_cast<std::size_t>(t) * ldy + vi];
  if (lane == 0 && exact == exact)
    atomicMax(&sc->lmax[t], Key(exact));
}

/// Rows whose first upper bound reaches their input's threshold go to the
/// input's list (list[t]); every other logit is -inf. The threshold is an exact
/// logit: the input's maximum is at least that, and a row whose upper bound
/// stays below it cannot win. The inputs' blocks of the same rows run next to
/// each other. y keeps the bounds without delta, for the next kernels.
template<bool kDelta>
__global__ __launch_bounds__(256) void ScreenSelectKernel(
    int n, float* __restrict__ y, int ldy, Scratch* __restrict__ sc,
    std::int32_t* __restrict__ list, float margin,
    const float* __restrict__ delta) {
  const int lane = threadIdx.x % kWave;
  const int i = blockIdx.y * blockDim.x + threadIdx.x;
  const int t = blockIdx.x;
  float* p = y + static_cast<std::size_t>(t) * ldy + i;
  const auto bound = [&] {
    if constexpr (kDelta)
      return *p + delta[static_cast<std::size_t>(t) * ldy + i];
    else
      return *p;
  };
  const bool keep = i < n && bound() >= Unkey(sc->lmax[t]) + margin;
  if (i < n && !keep)
    *p = -INFINITY;
  // One reservation a wave.
  const std::uint32_t mask = __ballot(keep);
  if (mask == 0)
    return;
  int at = 0;
  if (lane == 0)
    at = atomicAdd(&sc->left[t], __popc(mask));
  at = __builtin_amdgcn_readfirstlane(WaveSum(at));
  if (keep)
    list[static_cast<std::size_t>(t) * n + at +
         __popc(mask & ((1u << lane) - 1u))] = i;
}

/// The rows the first sketch leaves (a lane a row, as ScreenKernel): their
/// other sign bits, the one-bit bound in y, and the rows that
/// still reach the threshold on the list of all inputs, else -inf.
template<bool kDelta>
__global__ __launch_bounds__(kThreads) void ScreenRestKernel(
    int n, const std::uint32_t* __restrict__ rest,
    const float* __restrict__ prefix_scales, const float2* __restrict__ scales,
    float* __restrict__ y, int ldy, Scratch* __restrict__ sc,
    const std::int32_t* __restrict__ left, std::int32_t* __restrict__ list,
    float margin, const float* __restrict__ delta) {
  constexpr int kRest = kSteps - kPrefixSteps;
  const int lane = threadIdx.x % kWave;
  const int t = blockIdx.x;
  const int m = sc->left[t];
  const float threshold = Unkey(sc->lmax[t]) + margin;
  const Query& q = sc->query[t];
  left += static_cast<std::size_t>(t) * n;
  y += static_cast<std::size_t>(t) * ldy;
  if constexpr (kDelta)
    delta += static_cast<std::size_t>(t) * ldy;
  for (int j = blockIdx.y * kThreads + threadIdx.x; j - lane < m;
       j += gridDim.y * kThreads) {
    const bool valid = j < m;
    const int row = left[valid ? j : j - lane];
    const uint4* at = reinterpret_cast<const uint4*>(
        rest + static_cast<std::size_t>(row) * kRestWords);
    uint4 c[kRest];
#pragma unroll
    for (int i = 0; i < kRest; ++i)
      c[i] = at[i];
    int low = 0, high = 0;
#pragma unroll
    for (int i = 0; i < kRest; ++i) {
      const std::uint32_t bits[4] = {c[i].x, c[i].y, c[i].z, c[i].w};
      const auto* half =
          (const __attribute__((address_space(4))) std::uint32_t*)
              q.halves[kPrefixSteps + i];
#pragma unroll
      for (int w = 0; w < 4; ++w)
        CountBits(bits[w], half[w], low);
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          DotNibbles((bits[w] >> g) & 0x11111111u, half[4 * (1 + g) + w],
                     high);
    }
    const int s = 2 * (2 * high + low) - (q.sum - q.prefix_sum);
    const float f0 = prefix_scales[row];
    const float first = f0 > 0.0f ? y[row] / f0 - q.add[0] : 0.0f;
    const float bound =
        scales[row].x * (first + q.delta * static_cast<float>(s) + q.add[1]);
    float logit = bound;
    if constexpr (kDelta)
      logit += delta[row];
    const bool keep = valid && logit >= threshold;
    if (valid)
      y[row] = keep ? bound : -INFINITY;
    const std::uint32_t mask = __ballot(keep);
    if (mask == 0)
      continue;
    int to = 0;
    if (lane == 0)
      to = atomicAdd(&sc->count, __popc(mask));
    to = __builtin_amdgcn_readfirstlane(WaveSum(to));
    if (keep)
      list[to + __popc(mask & ((1u << lane) - 1u))] = t * n + row;
  }
}

/// A wave a listed row: its two-bit bound (the one-bit sum, taken back from
/// y, and the second bits), and when that reaches the threshold as well the
/// logit in GemvQ8's arithmetic (ExactLogit), else -inf.
template<bool kDelta>
__global__ __launch_bounds__(256) void ScreenExactKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, const std::uint32_t* __restrict__ rest,
    const float2* __restrict__ scales, const float* __restrict__ x, int ldx,
    float* __restrict__ y, int ldy, const Scratch* __restrict__ sc,
    const std::int32_t* __restrict__ list, float margin,
    const float* __restrict__ delta) {
  constexpr int kLaneWords = kWords / kWave;
  const int lane = threadIdx.x % kWave;
  const int waves = gridDim.x * (blockDim.x / kWave);
  const int m = sc->count;
  int held = -1;
  std::uint32_t planes[kLaneWords][kPlanes];
  for (int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave; j < m;
       j += waves) {
    const int code = list[j];
    const int t = code / n, row = code % n;
    const Query& q = sc->query[t];
    if (t != held) {
#pragma unroll
      for (int i = 0; i < kLaneWords; ++i) {
        const int w = lane + kWave * i;
#pragma unroll
        for (int b = 0; b < kPlanes; ++b)
          planes[i][b] = q.planes[w / 4][b][w % 4];
      }
      held = t;
    }
    int s = 0;
    const std::uint32_t* bits =
        rest + static_cast<std::size_t>(row) * kRestWords + kSignWords;
#pragma unroll
    for (int i = 0; i < kLaneWords; ++i) {
      const std::uint32_t c = bits[lane + kWave * i];
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        s += PlaneWeight(b) * __builtin_popcount(c & planes[i][b]);
    }
    s = 2 * WaveSum(s) - q.sum;
    float* out = y + static_cast<std::size_t>(t) * ldy + row;
    const float2 f = scales[row];
    const float one = f.x > 0.0f ? *out / f.x - q.add[1] : 0.0f;
    float bound =
        f.y * (2.0f * one + q.delta * static_cast<float>(s) + q.add[2]);
    if constexpr (kDelta)
      bound += delta[static_cast<std::size_t>(t) * ldy + row];
    float v = -INFINITY;
    if (__builtin_amdgcn_readfirstlane(
            bound >= Unkey(sc->lmax[t]) + margin ? 1 : 0) != 0)
      v = ExactLogit(qs, d, k, ldq, row, x + static_cast<std::size_t>(t) * ldx,
                     lane);
    if constexpr (kDelta)
      v += delta[static_cast<std::size_t>(t) * ldy + row];
    if (lane == 0)
      *out = v;
  }
}

template<bool kDelta>
__global__ __launch_bounds__(256) void ScreenExactQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ qscales, const __half* __restrict__ d,
    int n, int k, int ld_ql, const std::uint32_t* __restrict__ rest,
    const float2* __restrict__ scales, const float* __restrict__ x, int ldx,
    float* __restrict__ y, int ldy, const Scratch* __restrict__ sc,
    const std::int32_t* __restrict__ list, float margin,
    const float* __restrict__ delta) {
  constexpr int kLaneWords = kWords / kWave;
  const int lane = threadIdx.x % kWave;
  const int waves = gridDim.x * (blockDim.x / kWave);
  const int m = sc->count;
  int held = -1;
  std::uint32_t planes[kLaneWords][kPlanes];
  for (int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave; j < m;
       j += waves) {
    const int code = list[j];
    const int t = code / n, row = code % n;
    const Query& q = sc->query[t];
    if (t != held) {
#pragma unroll
      for (int i = 0; i < kLaneWords; ++i) {
        const int w = lane + kWave * i;
#pragma unroll
        for (int b = 0; b < kPlanes; ++b)
          planes[i][b] = q.planes[w / 4][b][w % 4];
      }
      held = t;
    }
    int s = 0;
    const std::uint32_t* bits =
        rest + static_cast<std::size_t>(row) * kRestWords + kSignWords;
#pragma unroll
    for (int i = 0; i < kLaneWords; ++i) {
      const std::uint32_t c = bits[lane + kWave * i];
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        s += PlaneWeight(b) * __builtin_popcount(c & planes[i][b]);
    }
    s = 2 * WaveSum(s) - q.sum;
    float* out = y + static_cast<std::size_t>(t) * ldy + row;
    const float2 f = scales[row];
    const float one = f.x > 0.0f ? *out / f.x - q.add[1] : 0.0f;
    float bound =
        f.y * (2.0f * one + q.delta * static_cast<float>(s) + q.add[2]);
    if constexpr (kDelta)
      bound += delta[static_cast<std::size_t>(t) * ldy + row];
    float v = -INFINITY;
    if (__builtin_amdgcn_readfirstlane(
            bound >= Unkey(sc->lmax[t]) + margin ? 1 : 0) != 0)
      v = ExactLogitQ6(ql, qh, qscales, d, k, ld_ql, row,
                       x + static_cast<std::size_t>(t) * ldx, lane);
    if constexpr (kDelta)
      v += delta[static_cast<std::size_t>(t) * ldy + row];
    if (lane == 0)
      *out = v;
  }
}

int Blocks(int n, int per) {
  return (n + per - 1) / per;
}

template<class Launch>
ScreenMatrix BuildScreen(hipStream_t s, int src_n, int src_k,
                         const float* columns, const float* mean, void* memory,
                         Launch&& launch) {
  if (src_k != kCols || src_n % kScreenBlockRows != 0)
    throw std::invalid_argument("nemochonk: screen needs k 3072");
  const auto n = static_cast<std::size_t>(src_n);
  auto* prefix = static_cast<std::uint32_t*>(memory);
  auto* rest = prefix + n * kPrefixWords;
  auto* scales = reinterpret_cast<float2*>(rest + n * kRestWords);
  auto* prefix_scales = reinterpret_cast<float*>(scales + n);
  auto* factors = prefix_scales + n;
  auto* direction = factors + kCols;
  // A unit vector: the inputs' scaling is the exact inverse of the rows'.
  std::vector<float> unit(mean, mean + kCols);
  double square = 0.0;
  for (const float v : unit)
    square += static_cast<double>(v) * v;
  for (float& v : unit)
    v = square > 0.0 ? static_cast<float>(v / std::sqrt(square)) : 0.0f;
  void* peaks = nullptr;
  float2 slack[3] = {};
  if (hipMalloc(&peaks, sizeof(slack)) != hipSuccess)
    throw std::runtime_error("nemochonk: head screen");
  struct PeaksGuard {
    void* p;
    ~PeaksGuard() { (void)hipFree(p); }
  } peaks_guard{peaks};
  if (hipMemsetAsync(peaks, 0, sizeof(slack), s) != hipSuccess ||
      hipMemcpyAsync(factors, columns, kCols * sizeof(float),
                     hipMemcpyHostToDevice, s) != hipSuccess ||
      hipMemcpyAsync(direction, unit.data(), kCols * sizeof(float),
                     hipMemcpyHostToDevice, s) != hipSuccess)
    throw std::runtime_error("nemochonk: head screen");
  launch(factors, direction, prefix, rest, prefix_scales, scales,
         static_cast<std::uint32_t*>(peaks));
  bool ok = hipGetLastError() == hipSuccess &&
            hipMemcpyAsync(slack, peaks, sizeof(slack), hipMemcpyDeviceToHost,
                           s) == hipSuccess &&
            hipStreamSynchronize(s) == hipSuccess;
  // The inputs take the inverse factors.
  std::vector<float> inverse(kCols);
  for (int i = 0; i < kCols; ++i)
    inverse[i] = 1.0f / columns[i];
  ok = ok &&
       hipMemcpyAsync(factors, inverse.data(), kCols * sizeof(float),
                      hipMemcpyHostToDevice, s) == hipSuccess &&
       hipStreamSynchronize(s) == hipSuccess;
  if (!ok)
    throw std::runtime_error("nemochonk: head screen");
  if (!std::isfinite(slack[0].x))
    return {};
  return {reinterpret_cast<const uint4*>(prefix),
          rest,
          prefix_scales,
          scales,
          factors,
          direction,
          {slack[0], slack[1], slack[2]},
          src_n,
          src_k};
}

template<class LaunchPeak, class LaunchExact>
void ScreenHeadImpl(hipStream_t s, int w_n, int w_k, const ScreenMatrix& screen,
                    const float* x, int ldx, float* logits, int ldy, int rows,
                    void* scratch, float margin, const float* delta,
                    LaunchPeak&& launch_peak, LaunchExact&& launch_exact) {
  if (rows < 1 || rows > kScreenTokens || screen.n != w_n || screen.k != w_k)
    throw std::invalid_argument("nemochonk: screened head shape");
  const std::size_t entries = static_cast<std::size_t>(w_n) * kScreenTokens;
  auto* sc = static_cast<Scratch*>(scratch);
  auto* left = reinterpret_cast<std::int32_t*>(sc + 1);
  auto* list = left + entries;
  auto* best = reinterpret_cast<int2*>(list + entries);
  const int blocks = Blocks(w_n, kScreenBlockRows);
  ScreenPrepareKernel<<<rows, kThreads, 0, s>>>(
      x, ldx, screen.columns, screen.mean, screen.slack[0], screen.slack[1],
      screen.slack[2], sc);
  const auto screened = [&]<bool kDelta>() {
    const auto screen_rows = [&]<int kT>() {
      ScreenKernel<kT, kDelta><<<blocks, kThreads, 0, s>>>(
          screen.prefix, screen.prefix_scales, logits, ldy, sc, best, delta);
    };
    [&]<int... kI>(std::integer_sequence<int, kI...>) {
      ((rows == kI + 1 ? screen_rows.template operator()<kI + 1>() : void()),
       ...);
    }(std::make_integer_sequence<int, kScreenTokens>());
    const int shards = Blocks(blocks, kShardBlocks);
    const dim3 peaks(Blocks(shards, 256 / kWave), rows);
    launch_peak.template operator()<kDelta>(peaks, best, blocks, sc);
    ScreenSelectKernel<kDelta><<<dim3(rows, Blocks(w_n, 256)), 256, 0, s>>>(
        w_n, logits, ldy, sc, left, margin, delta);
    ScreenRestKernel<kDelta><<<dim3(rows, kRestBlocks), kThreads, 0, s>>>(
        w_n, screen.rest, screen.prefix_scales, screen.scales, logits, ldy, sc,
        left, list, margin, delta);
    launch_exact.template operator()<kDelta>(sc, list);
  };
  if (delta != nullptr)
    screened.template operator()<true>();
  else
    screened.template operator()<false>();
}

}  // namespace

std::size_t ScreenBytes(int n, int k) {
  return static_cast<std::size_t>(n) *
             (k / 4 + sizeof(float) + sizeof(float2)) +
         2 * static_cast<std::size_t>(k) * sizeof(float);
}

ScreenMatrix BuildScreen(hipStream_t s, const Q8Matrix& src,
                         const float* columns, const float* mean,
                         void* memory) {
  return BuildScreen(
      s, src.n, src.k, columns, mean, memory,
      [&](const float* factors, const float* direction, std::uint32_t* prefix,
          std::uint32_t* rest, float* prefix_scales, float2* scales,
          std::uint32_t* peaks) {
        ScreenBuildKernel<<<src.n, kThreads, 0, s>>>(
            src.qs, src.d, src.ldq, factors, direction, prefix, rest,
            prefix_scales, scales, peaks);
      });
}

ScreenMatrix BuildScreen(hipStream_t s, const Q6Matrix& src,
                         const float* columns, const float* mean,
                         void* memory) {
  return BuildScreen(
      s, src.n, src.k, columns, mean, memory,
      [&](const float* factors, const float* direction, std::uint32_t* prefix,
          std::uint32_t* rest, float* prefix_scales, float2* scales,
          std::uint32_t* peaks) {
        ScreenBuildQ6Kernel<<<src.n, kThreads, 0, s>>>(
            src.ql, src.qh, src.scales, src.d, src.ld_ql, factors, direction,
            prefix, rest, prefix_scales, scales, peaks);
      });
}

std::size_t ScreenScratchBytes(int n, int rows) {
  const std::size_t blocks = (n + kScreenBlockRows - 1) / kScreenBlockRows;
  return sizeof(Scratch) +
         2 * static_cast<std::size_t>(n) * rows * sizeof(std::int32_t) +
         blocks * rows * sizeof(int2);
}

void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin, const float* delta) {
  ScreenHeadImpl(
      s, w.n, w.k, screen, x, ldx, logits, ldy, rows, scratch, margin, delta,
      [&]<bool kDelta>(dim3 peaks, const int2* best, int blocks, Scratch* sc) {
        ScreenPeakKernel<kDelta><<<peaks, 256, 0, s>>>(
            w.qs, w.d, w.k, w.ldq, x, ldx, best, blocks, sc, delta, ldy);
      },
      [&]<bool kDelta>(const Scratch* sc, const std::int32_t* list) {
        ScreenExactKernel<kDelta><<<kExactBlocks, 256, 0, s>>>(
            w.qs, w.d, w.n, w.k, w.ldq, screen.rest, screen.scales, x, ldx,
            logits, ldy, sc, list, margin, delta);
      });
}

void ScreenHead(hipStream_t s, const Q6Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin, const float* delta) {
  ScreenHeadImpl(
      s, w.n, w.k, screen, x, ldx, logits, ldy, rows, scratch, margin, delta,
      [&]<bool kDelta>(dim3 peaks, const int2* best, int blocks, Scratch* sc) {
        ScreenPeakQ6Kernel<kDelta><<<peaks, 256, 0, s>>>(
            w.ql, w.qh, w.scales, w.d, w.k, w.ld_ql, x, ldx, best, blocks, sc,
            delta, ldy);
      },
      [&]<bool kDelta>(const Scratch* sc, const std::int32_t* list) {
        ScreenExactQ6Kernel<kDelta><<<kExactBlocks, 256, 0, s>>>(
            w.ql, w.qh, w.scales, w.d, w.n, w.k, w.ld_ql, screen.rest,
            screen.scales, x, ldx, logits, ldy, sc, list, margin, delta);
      });
}

}  // namespace gufo::models::nemochonk::hipk
