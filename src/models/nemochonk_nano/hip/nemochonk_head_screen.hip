#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_load_once.hpp"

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
constexpr int kDraftLeadSteps = 6;  // 768 rotated dims (24 MiB) for draft lead
constexpr int kPrefixTailSteps = kPrefixSteps - kDraftLeadSteps;
constexpr int kDraftLeadWords = 4 * kDraftLeadSteps;
constexpr int kPrefixTailWords = 4 * kPrefixTailSteps;
constexpr int kPrefixWords = 4 * kPrefixSteps;
constexpr int kSignWords = kWords - kPrefixWords;  // a row's other signs
constexpr int kRestSteps = kSignWords / 4;
constexpr int kRestWords = kSignWords + kWords;  // and its second bits
/// What the head's mean direction is scaled by.
constexpr float kMeanScale = 0.3f;
/// Blocks an input that take the rows the first sketch leaves.
constexpr int kRestBlocks = 64;
/// Blocks that bound every row with both bits.
constexpr int kBoundBlocks = 160;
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
  int sum;         // of k
  float add[3];    // slack of the prefix, the one-bit and the two-bit estimate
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

/// Rotates each row of the head (a block a row) and writes its codes, its
/// scales, and the largest slacks of all rows (peaks: the bits of
/// ScreenMatrix::slack).
__global__ __launch_bounds__(kThreads) void ScreenBuildKernel(
    const std::int8_t* __restrict__ qs8, const __half* __restrict__ d8, int ldq,
    const float* __restrict__ columns, const float* __restrict__ mean,
    std::uint32_t* __restrict__ prefix_lead,
    std::uint32_t* __restrict__ prefix_tail,
    std::uint32_t* __restrict__ rest_signs,
    std::uint32_t* __restrict__ rest_second,
    float* __restrict__ prefix_scales, float2* __restrict__ scales,
    std::uint32_t* __restrict__ peaks) {
  __shared__ float a[kCols];
  __shared__ float part[kThreads / kWave][3];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const auto scaled = [&](int i) {
    return static_cast<float>(qs8[static_cast<std::size_t>(row) * ldq + i]) *
           __half2float(d8[static_cast<std::size_t>(row) * kWords + i / 32]) *
           columns[i];
  };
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
    if (tid < kDraftLeadWords) {
      prefix_lead[((block * kDraftLeadSteps + tid / 4) * kThreads +
                   row % kThreads) *
                      4 +
                  tid % 4] = b1;
    } else if (tid < kPrefixWords) {
      const int tw = tid - kDraftLeadWords;
      prefix_tail[((block * kPrefixTailSteps + tw / 4) * kThreads +
                   row % kThreads) *
                      4 +
                  tw % 4] = b1;
    } else {
      rest_signs[static_cast<std::size_t>(row) * kSignWords +
                 (tid - kPrefixWords)] = b1;
    }
    rest_second[static_cast<std::size_t>(row) * kWords + tid] = b0;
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

/// Rotates the inputs, rounds them, and resets the maxima and the candidate
/// count. A block an input.
__global__ __launch_bounds__(kThreads) void ScreenPrepareKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ columns,
    const float* __restrict__ mean, float2 slack0, float2 slack1, float2 slack2,
    Scratch* __restrict__ sc) {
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
    const uint4* __restrict__ signs_lead, const uint4* __restrict__ signs_tail,
    const float* __restrict__ scales, float* __restrict__ y, int ldy,
    const Scratch* __restrict__ sc, int2* __restrict__ best,
    const float* __restrict__ delta) {
  __shared__ float2 top[kThreads / kWave][kT];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int row = blockIdx.x * kThreads + threadIdx.x;
  // The block's waves read neighbouring addresses together.
  const uint4* at_lead =
      signs_lead +
      static_cast<std::size_t>(blockIdx.x) * kDraftLeadSteps * kThreads +
      threadIdx.x;
  const uint4* at_tail =
      signs_tail +
      static_cast<std::size_t>(blockIdx.x) * kPrefixTailSteps * kThreads +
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
    for (int j = 0; j < kChunk; ++j) {
      const int step = from + j;
      c[j] = LoadOnce(step < kDraftLeadSteps
                          ? at_lead + step * kThreads
                          : at_tail + (step - kDraftLeadSteps) * kThreads);
    }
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
    int n, const std::uint32_t* __restrict__ rest_signs,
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
        rest_signs + static_cast<std::size_t>(row) * kSignWords);
    uint4 c[kRest];
#pragma unroll
    for (int i = 0; i < kRest; ++i)
      c[i] = at[i];
    int low = 0, high = 0;
#pragma unroll
    for (int i = 0; i < kRest; ++i) {
      const std::uint32_t bits[4] = {c[i].x, c[i].y, c[i].z, c[i].w};
      const auto* half = (const __attribute__((
          address_space(4))) std::uint32_t*)q.halves[kPrefixSteps + i];
#pragma unroll
      for (int w = 0; w < 4; ++w)
        CountBits(bits[w], half[w], low);
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          DotNibbles((bits[w] >> g) & 0x11111111u, half[4 * (1 + g) + w], high);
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
    int k, int ldq, const std::uint32_t* __restrict__ rest_second,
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
        rest_second + static_cast<std::size_t>(row) * kWords;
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

/// Every row's two-bit bound (a wave a row: the other sign bits and the second
/// bits, with the first sketch's sum taken back from y), or its logit in
/// GemvQ8's arithmetic where the bound reaches the threshold.
template<int kT, bool kDelta>
__global__ __launch_bounds__(kThreads) void ScreenBoundKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, const std::uint32_t* __restrict__ rest_signs,
    const std::uint32_t* __restrict__ rest_second,
    const float* __restrict__ prefix_scales, const float2* __restrict__ scales,
    const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
    const Scratch* __restrict__ sc, float margin,
    const float* __restrict__ delta) {
  static_assert(kRestWords == 4 * kWave && kSignWords % 4 == 0);
  const int lane = threadIdx.x % kWave;
  const int waves = gridDim.x * (kThreads / kWave);
  // The lane's four words: signs of the values the first sketch leaves out, or
  // second bits, which count half as much.
  const bool sign = lane < kSignWords / 4;
  const int word0 = 4 * lane + (sign ? kPrefixWords : -kSignWords);
  std::uint32_t planes[kT][4][kPlanes];
#pragma unroll
  for (int t = 0; t < kT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        planes[t][i][b] = sc->query[t].planes[word0 / 4][b][i];
  for (int row = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave; row < n;
       row += waves) {
    const uint4 c = LoadOnce(
        sign ? reinterpret_cast<const uint4*>(
                   rest_signs + static_cast<std::size_t>(row) * kSignWords) +
                   lane
             : reinterpret_cast<const uint4*>(
                   rest_second + static_cast<std::size_t>(row) * kWords) +
                   (lane - kSignWords / 4));
    const std::uint32_t bits[4] = {c.x, c.y, c.z, c.w};
    const float f0 = prefix_scales[row], f = scales[row].y;
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      const Query& q = sc->query[t];
      int s = 0;
#pragma unroll
      for (int b = 0; b < kPlanes; ++b) {
        int ones = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ones += __builtin_popcount(bits[i] & planes[t][i][b]);
        s += PlaneWeight(b) * ones;
      }
      s = WaveSum(sign ? 2 * s : s);
      float* out = y + static_cast<std::size_t>(t) * ldy + row;
      const float first = f0 > 0.0f ? *out / f0 - q.add[0] : 0.0f;
      float v =
          f *
          (2.0f * first +
           q.delta * static_cast<float>(2 * s + 2 * q.prefix_sum - 3 * q.sum) +
           q.add[2]);
      float update = 0.0f;
      if constexpr (kDelta)
        update = delta[static_cast<std::size_t>(t) * ldy + row];
      // A NaN bound (an input that is not finite) computes the row.
      if (__builtin_amdgcn_readfirstlane(
              v + update < Unkey(sc->lmax[t]) + margin ? 0 : 1) != 0)
        v = ExactLogit(qs, d, k, ldq, row,
                       x + static_cast<std::size_t>(t) * ldx, lane);
      if constexpr (kDelta)
        v += update;
      if (lane == 0)
        *out = v;
    }
  }
}

int Blocks(int n, int per) {
  return (n + per - 1) / per;
}

// ---- Two-stage fused draft shortlist reusing ScreenMatrix -------------------
// Reuses ScreenMatrix's Hadamard-rotated 1-bit codes (0 extra VRAM):
//   Stage 1a: scores all `n` rows on the contiguous 768-dim lead
//             (`screen.prefix`, 24 MiB at V = 262,144 — stays inside the
//             32 MiB MALL) via 4-bit v_dot8_i32_iu4 and filters each 256-row
//             block at mean + 0.85 * std (~20% survive).
//   Stage 1b: surviving rows accumulate the dense 128 B/row `screen.rest_signs`
//             (1,024 more rotated dims = 1,792 rotated dims total) and emit `m`
//             unique candidate IDs via fused strided-block top-k directly in
//             registers/LDS (no intermediate score buffer, 100%
//             batch-invariant).
constexpr float kDraftClipSigma = 2.9f;
constexpr float kDraftKeepSigma = 0.85f;
constexpr float kDraftMinFiniteScore = -FLT_MAX;

/// Compact 4-bit signed rotated query for the 768-dim lead + 1,024-dim rest
/// (912 B/row; all 16 rows fit inside the 16 KiB scalar L1).
struct DraftQuery {
  std::uint32_t lead[kDraftLeadSteps][4][4];
  std::uint32_t rest[kRestSteps][4][4];
  float step;
  int lead_sum;
  int tot_sum;
  int pad;
};

struct DraftScratch {
  DraftQuery query[kScreenTokens];
};

/// Prepare compact 4-bit signed queries for rows [0, rows) (padding rows
/// zeroed up to gridDim.x so DraftTwoStageKernel uses a single base pointer).
__global__ __launch_bounds__(kThreads) void DraftPrepareKernel(
    const float* __restrict__ x, int ldx, int rows,
    const float* __restrict__ columns, const float* __restrict__ mean,
    DraftScratch* __restrict__ dsc) {
  __shared__ float a[kCols];
  __shared__ float part[kThreads / kWave][3];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  DraftQuery& q = dsc->query[t];

  if (t >= rows) {
    if (tid < kDraftLeadWords) {
#pragma unroll
      for (int g = 0; g < 4; ++g)
        q.lead[tid / 4][g][tid % 4] = 0u;
    }
    if (tid < kSignWords) {
#pragma unroll
      for (int g = 0; g < 4; ++g)
        q.rest[tid / 4][g][tid % 4] = 0u;
    }
    if (tid == 0) {
      q.step = 0.0f;
      q.lead_sum = 0;
      q.tot_sum = 0;
    }
    return;
  }

  const float* in = x + static_cast<std::size_t>(t) * ldx;
  // Exact power-of-2 pre-scaling on raw inputs guards column scaling, Rotate,
  // and RMS squaring against both huge (> 1e12) and tiny/subnormal (< 1e-12)
  // magnitudes.
  float amax = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads) {
    const float v = in[i];
    if (isfinite(v))
      amax = fmaxf(amax, fabsf(v));
  }
  amax = fmaxf(amax, XorLane<16>(amax));
  amax = fmaxf(amax, XorLane<8>(amax));
  amax = fmaxf(amax, XorLane<4>(amax));
  amax = fmaxf(amax, XorLane<2>(amax));
  amax = fmaxf(amax, XorLane<1>(amax));
  if (lane == 0)
    part[wave][0] = amax;
  __syncthreads();
  float max_abs = part[0][0];
#pragma unroll
  for (int w = 1; w < kThreads / kWave; ++w)
    max_abs = fmaxf(max_abs, part[w][0]);
  __syncthreads();
  const float scale_dn =
      max_abs > 1e12f
          ? ldexpf(1.0f, -80)
          : (max_abs > 0.0f && max_abs < 1e-12f ? ldexpf(1.0f, 80) : 1.0f);

  float along = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads) {
    float v = in[i];
    if (!isfinite(v))
      v = 0.0f;
    along = fmaf((v * scale_dn) * columns[i], mean[i], along);
  }
  along = (1.0f / kMeanScale - 1.0f) * BlockSum(along, part);
  Rotate(a, [&](int i) {
    float v = in[i];
    if (!isfinite(v))
      v = 0.0f;
    return fmaf(along, mean[i], (v * scale_dn) * columns[i]);
  });

  float sq = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kThreads)
    sq = fmaf(a[i], a[i], sq);
  sq = BlockSum(sq, part);
  const float rms_s = sqrtf(sq / static_cast<float>(kCols));
  const bool active = rms_s > 0.0f && isfinite(rms_s);
  const float inv_s = active ? ((7.0f / kDraftClipSigma) / rms_s) : 0.0f;
  // Dimensionless unit step keeps scores O(|prefix_scales|) regardless of
  // input scale, preventing overflow on huge inputs while preserving ranking.
  const float step = active ? 1.0f : 0.0f;

  int lead_l = 0, rest_l = 0;
  if (tid < kDraftLeadWords) {
    std::uint32_t high[4] = {};
    if (active) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const float v = a[32 * tid + i] * inv_s;
        const int k =
            isfinite(v) ? max(-7, min(7, static_cast<int>(rintf(v)))) : 0;
        lead_l += k;
        high[i & 3] |= (static_cast<std::uint32_t>(k) & 15u) << ((i >> 2) * 4);
      }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
      q.lead[tid / 4][g][tid % 4] = high[g];
  } else if (tid >= kPrefixWords && tid < kWords) {
    const int rw = tid - kPrefixWords;
    std::uint32_t high[4] = {};
    if (active) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const float v = a[32 * tid + i] * inv_s;
        const int k =
            isfinite(v) ? max(-7, min(7, static_cast<int>(rintf(v)))) : 0;
        rest_l += k;
        high[i & 3] |= (static_cast<std::uint32_t>(k) & 15u) << ((i >> 2) * 4);
      }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
      q.rest[rw / 4][g][rw % 4] = high[g];
  }
  lead_l = WaveSum(lead_l);
  rest_l = WaveSum(rest_l);
  if (lane == 0) {
    part[wave][0] = __int_as_float(lead_l);
    part[wave][1] = __int_as_float(rest_l);
  }
  __syncthreads();
  if (tid == 0) {
    int ls = 0, rs = 0;
#pragma unroll
    for (int w = 0; w < kThreads / kWave; ++w) {
      ls += __float_as_int(part[w][0]);
      rs += __float_as_int(part[w][1]);
    }
    q.lead_sum = ls;
    q.tot_sum = ls + rs;
    q.step = step;
  }
}

/// Fast-path fused two-stage shortlist: each chunk visits `kBlocksPerChunk`
/// strided 256-row blocks, filters on the 24 MiB lead (`prefix`), scores
/// survivors on dense 128 B/row `rest_signs`, and emits `kOut` unique row IDs.
/// Grid: dim3(ceil(rows / kT), n_chunks), Block: 256 threads.
template<int kT, int kBlocksPerChunk, int kOut>
__global__ __launch_bounds__(kThreads) void DraftTwoStageKernel(
    const uint4* __restrict__ prefix_lead,
    const std::uint32_t* __restrict__ rest_signs,
    const float* __restrict__ prefix_scales, const DraftScratch* __restrict__ dsc,
    int n_chunks, int rows, std::int32_t* __restrict__ ids, int ld_ids) {
  constexpr int kMaxWaveCands = kBlocksPerChunk * (kThreads / kWave) * kOut;
  static_assert(kMaxWaveCands <= 128 && kOut <= kWave);
  __shared__ float s_v[kT][kMaxWaveCands];
  __shared__ int s_i[kT][kMaxWaveCands];
  __shared__ float s_sum[kT][kThreads / kWave];
  __shared__ float s_sq[kT][kThreads / kWave];

  const int row0 = blockIdx.x * kT;
  const int rows_here = min(kT, rows - row0);
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;

  const auto* qbase =
      (const __attribute__((address_space(4))) DraftQuery*)(dsc->query + row0);

  for (int s = 0; s < kBlocksPerChunk; ++s) {
    const int blk = chunk + s * n_chunks;
    const int row = blk * kThreads + tid;
    const uint4* at =
        prefix_lead +
        static_cast<std::size_t>(blk) * kDraftLeadSteps * kThreads + tid;
    const float f = prefix_scales[row];

    int acc[kT] = {};
#pragma nounroll
    for (int from = 0; from < kDraftLeadSteps; ++from) {
      const uint4 c = at[from * kThreads];
      const std::uint32_t bits[4] = {c.x, c.y, c.z, c.w};
      std::uint32_t ones[4][4];
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
      for (int t = 0; t < kT; ++t) {
        const auto* q = qbase + t;
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            DotNibbles(ones[g][w], q->lead[from][g][w], acc[t]);
      }
    }

    // Batched Stage-1a threshold: one barrier across all kT rows.
    float v_lead[kT];
    for (int t = 0; t < kT; ++t) {
      if (t >= rows_here) {
        v_lead[t] = 0.0f;
        continue;
      }
      const auto& q = qbase[t];
      const float v = f * q.step * static_cast<float>(2 * acc[t] - q.lead_sum);
      v_lead[t] = v;
      const float vf = isfinite(v) ? v : 0.0f;
      const float ws = WaveSum(vf);
      const float wq = WaveSum(vf * vf);
      if (lane == 0) {
        s_sum[t][wave] = ws;
        s_sq[t][wave] = wq;
      }
    }
    __syncthreads();

    bool keep[kT];
    bool any_keep = false;
    for (int t = 0; t < kT; ++t) {
      if (t >= rows_here) {
        keep[t] = false;
        continue;
      }
      float ts = 0.0f, tq = 0.0f;
#pragma unroll
      for (int w = 0; w < kThreads / kWave; ++w) {
        ts += s_sum[t][w];
        tq += s_sq[t][w];
      }
      const float mean = ts * (1.0f / static_cast<float>(kThreads));
      const float var =
          fmaxf(tq * (1.0f / static_cast<float>(kThreads)) - mean * mean, 0.0f);
      const float thr = mean + kDraftKeepSigma * sqrtf(var);
      keep[t] = isfinite(v_lead[t]) && v_lead[t] >= thr;
      any_keep = any_keep || keep[t];
    }

    if (any_keep) {
      const uint4* rp = reinterpret_cast<const uint4*>(
          rest_signs + static_cast<std::size_t>(row) * kSignWords);
#pragma nounroll
      for (int from = 0; from < kRestSteps; ++from) {
        const uint4 c = rp[from];
        const std::uint32_t bits[4] = {c.x, c.y, c.z, c.w};
        std::uint32_t ones[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
        for (int t = 0; t < kT; ++t) {
          const auto* q = qbase + t;
#pragma unroll
          for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int w = 0; w < 4; ++w)
              DotNibbles(ones[g][w], q->rest[from][g][w], acc[t]);
        }
      }
    }

    const int base_off = (s * (kThreads / kWave) + wave) * kOut;
    for (int t = 0; t < kT; ++t) {
      if (t >= rows_here)
        break;
      const auto& q = qbase[t];
      float score = -INFINITY;
      if (keep[t]) {
        const float full =
            f * q.step * static_cast<float>(2 * acc[t] - q.tot_sum);
        score = isfinite(full) ? full : kDraftMinFiniteScore;
      }
      // Keep valid `id = row` even for unkept rows so degenerate blocks still
      // yield `kOut` strictly unique IDs (all kept rows beat `-INFINITY`).
      int id = row;
      for (int r = 0; r < kOut; ++r) {
        float bv = score;
        int bi = id;
        const auto cmp = [&](float ov, int oi) {
          if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
          }
        };
        cmp(XorLane<16>(bv), XorLane<16>(bi));
        cmp(XorLane<8>(bv), XorLane<8>(bi));
        cmp(XorLane<4>(bv), XorLane<4>(bi));
        cmp(XorLane<2>(bv), XorLane<2>(bi));
        cmp(XorLane<1>(bv), XorLane<1>(bi));
        if (lane == 0) {
          s_v[t][base_off + r] = bv;
          s_i[t][base_off + r] = bi;
        }
        if (id == bi && bi >= 0) {
          score = -INFINITY;
          id = -1;
        }
      }
    }
    if (s + 1 < kBlocksPerChunk)
      __syncthreads();  // protect s_sum/s_sq before next block
  }

  __syncthreads();

  for (int t = wave; t < rows_here; t += kThreads / kWave) {
    float cv[4];
    int ci[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = lane + p * kWave;
      if (idx < kMaxWaveCands) {
        cv[p] = s_v[t][idx];
        ci[p] = s_i[t][idx];
      } else {
        cv[p] = -INFINITY;
        ci[p] = -1;
      }
    }
    std::int32_t* dst =
        ids + static_cast<std::size_t>(row0 + t) * ld_ids + chunk * kOut;
    for (int r = 0; r < kOut; ++r) {
      float bv = -INFINITY;
      int bi = -1;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (ci[p] >= 0 &&
            (bi < 0 || cv[p] > bv || (cv[p] == bv && ci[p] < bi))) {
          bv = cv[p];
          bi = ci[p];
        }
      }
      const auto cmp = [&](float ov, int oi) {
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      };
      cmp(XorLane<16>(bv), XorLane<16>(bi));
      cmp(XorLane<8>(bv), XorLane<8>(bi));
      cmp(XorLane<4>(bv), XorLane<4>(bi));
      cmp(XorLane<2>(bv), XorLane<2>(bi));
      cmp(XorLane<1>(bv), XorLane<1>(bi));
      if (lane == 0)
        dst[r] = bi;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (ci[p] == bi && bi >= 0) {
          cv[p] = -INFINITY;
          ci[p] = -1;
        }
      }
    }
  }
}

/// General fused two-stage shortlist for arbitrary `(blocks, m)` shapes not
/// covered by the fixed-`kOut=4` fast path. Uses `n_chunks = min(blocks,
/// max(1, (m + 3) / 4))`, so either `n_chunks == blocks` (1 block/chunk,
/// `out_c <= 256`) or `n_chunks < blocks` (`out_c <= 4`).
/// Grid: dim3(rows, n_chunks), Block: 256 threads.
__global__ __launch_bounds__(kThreads) void DraftTwoStageGeneralKernel(
    const uint4* __restrict__ prefix_lead,
    const std::uint32_t* __restrict__ rest_signs,
    const float* __restrict__ prefix_scales, const DraftScratch* __restrict__ dsc,
    int blocks, int n_chunks, int m, std::int32_t* __restrict__ ids,
    int ld_ids) {
  __shared__ float s_sum[kThreads / kWave];
  __shared__ float s_sq[kThreads / kWave];
  __shared__ float s_blk_v[kThreads];
  __shared__ int s_blk_i[kThreads];
  __shared__ float s_top_v[4];
  __shared__ int s_top_i[4];

  const int t = blockIdx.x;
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;

  const int base_out = m / n_chunks;
  const int rem = m % n_chunks;
  const int out_c = base_out + (chunk < rem ? 1 : 0);
  const int out_off = chunk * base_out + min(chunk, rem);
  if (out_c <= 0)
    return;

  const auto* q =
      (const __attribute__((address_space(4))) DraftQuery*)(dsc->query + t);

  const auto score_block = [&](int blk) {
    const int row = blk * kThreads + tid;
    const uint4* at =
        prefix_lead +
        static_cast<std::size_t>(blk) * kDraftLeadSteps * kThreads + tid;
    const float f = prefix_scales[row];

    int acc = 0;
#pragma nounroll
    for (int from = 0; from < kDraftLeadSteps; ++from) {
      const uint4 c = at[from * kThreads];
      const std::uint32_t bits[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          DotNibbles((bits[w] >> g) & 0x11111111u, q->lead[from][g][w], acc);
    }
    const float v_lead = f * q->step * static_cast<float>(2 * acc - q->lead_sum);
    const float vf = isfinite(v_lead) ? v_lead : 0.0f;
    const float ws = WaveSum(vf);
    const float wq = WaveSum(vf * vf);
    if (lane == 0) {
      s_sum[wave] = ws;
      s_sq[wave] = wq;
    }
    __syncthreads();

    float ts = 0.0f, tq = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / kWave; ++w) {
      ts += s_sum[w];
      tq += s_sq[w];
    }
    const float mean = ts * (1.0f / static_cast<float>(kThreads));
    const float var =
        fmaxf(tq * (1.0f / static_cast<float>(kThreads)) - mean * mean, 0.0f);
    const float thr = mean + kDraftKeepSigma * sqrtf(var);
    const bool keep = isfinite(v_lead) && v_lead >= thr;

    if (keep) {
      const uint4* rp = reinterpret_cast<const uint4*>(
          rest_signs + static_cast<std::size_t>(row) * kSignWords);
#pragma nounroll
      for (int from = 0; from < kRestSteps; ++from) {
        const uint4 c = rp[from];
        const std::uint32_t bits[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            DotNibbles((bits[w] >> g) & 0x11111111u, q->rest[from][g][w], acc);
      }
    }
    float score = -INFINITY;
    if (keep) {
      const float full = f * q->step * static_cast<float>(2 * acc - q->tot_sum);
      score = isfinite(full) ? full : kDraftMinFiniteScore;
    }
    return score;
  };

  std::int32_t* dst =
      ids + static_cast<std::size_t>(t) * ld_ids + out_off;

  if (n_chunks == blocks) {
    // Exactly one 256-row block per chunk, out_c <= 256.
    const float score = score_block(chunk);
    s_blk_v[tid] = score;
    s_blk_i[tid] = chunk * kThreads + tid;
    __syncthreads();
    if (wave == 0) {
      float cv[8];
      int ci[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        cv[p] = s_blk_v[lane + p * kWave];
        ci[p] = s_blk_i[lane + p * kWave];
      }
      for (int r = 0; r < out_c; ++r) {
        float bv = -INFINITY;
        int bi = -1;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          if (ci[p] >= 0 &&
              (bi < 0 || cv[p] > bv || (cv[p] == bv && ci[p] < bi))) {
            bv = cv[p];
            bi = ci[p];
          }
        }
        const auto cmp = [&](float ov, int oi) {
          if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
          }
        };
        cmp(XorLane<16>(bv), XorLane<16>(bi));
        cmp(XorLane<8>(bv), XorLane<8>(bi));
        cmp(XorLane<4>(bv), XorLane<4>(bi));
        cmp(XorLane<2>(bv), XorLane<2>(bi));
        cmp(XorLane<1>(bv), XorLane<1>(bi));
        if (lane == 0)
          dst[r] = bi;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          if (ci[p] == bi && bi >= 0) {
            cv[p] = -INFINITY;
            ci[p] = -1;
          }
        }
      }
    }
    return;
  }

  // Multi-block chunk: out_c <= 4 is guaranteed by n_chunks = (m + 3) / 4.
  if (tid < 4) {
    s_top_v[tid] = -INFINITY;
    s_top_i[tid] = -1;
  }
  __syncthreads();

  for (int blk = chunk; blk < blocks; blk += n_chunks) {
    float score = score_block(blk);
    int id = blk * kThreads + tid;
    for (int r = 0; r < out_c; ++r) {
      float bv = score;
      int bi = id;
      const auto cmp = [&](float ov, int oi) {
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      };
      cmp(XorLane<16>(bv), XorLane<16>(bi));
      cmp(XorLane<8>(bv), XorLane<8>(bi));
      cmp(XorLane<4>(bv), XorLane<4>(bi));
      cmp(XorLane<2>(bv), XorLane<2>(bi));
      cmp(XorLane<1>(bv), XorLane<1>(bi));
      if (lane == 0) {
        s_blk_v[wave * 4 + r] = bv;
        s_blk_i[wave * 4 + r] = bi;
      }
      if (id == bi && bi >= 0) {
        score = -INFINITY;
        id = -1;
      }
    }
    __syncthreads();
    if (wave == 0) {
      float cv0 = (lane % 4 < out_c) ? s_blk_v[lane] : -INFINITY;
      int ci0 = (lane % 4 < out_c) ? s_blk_i[lane] : -1;
      float cv1 = (lane < out_c) ? s_top_v[lane] : -INFINITY;
      int ci1 = (lane < out_c) ? s_top_i[lane] : -1;
      for (int r = 0; r < out_c; ++r) {
        float bv = cv0;
        int bi = ci0;
        const auto cmp = [&](float ov, int oi) {
          if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
          }
        };
        cmp(cv1, ci1);
        cmp(XorLane<16>(bv), XorLane<16>(bi));
        cmp(XorLane<8>(bv), XorLane<8>(bi));
        cmp(XorLane<4>(bv), XorLane<4>(bi));
        cmp(XorLane<2>(bv), XorLane<2>(bi));
        cmp(XorLane<1>(bv), XorLane<1>(bi));
        if (lane == 0) {
          s_top_v[r] = bv;
          s_top_i[r] = bi;
        }
        if (ci0 == bi && bi >= 0) {
          cv0 = -INFINITY;
          ci0 = -1;
        }
        if (ci1 == bi && bi >= 0) {
          cv1 = -INFINITY;
          ci1 = -1;
        }
      }
    }
    __syncthreads();
  }
  if (tid < out_c)
    dst[tid] = s_top_i[tid];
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
  if (src.k != kCols || src.n % kScreenBlockRows != 0)
    throw std::invalid_argument("nemochonk: screen needs k 3072");
  const auto n = static_cast<std::size_t>(src.n);
  auto* prefix_lead = static_cast<std::uint32_t*>(memory);
  auto* prefix_tail = prefix_lead + n * kDraftLeadWords;
  auto* rest_signs = prefix_tail + n * kPrefixTailWords;
  auto* rest_second = rest_signs + n * kSignWords;
  auto* scales = reinterpret_cast<float2*>(rest_second + n * kWords);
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
  if (hipMalloc(&peaks, sizeof(slack)) != hipSuccess ||
      hipMemsetAsync(peaks, 0, sizeof(slack), s) != hipSuccess ||
      hipMemcpyAsync(factors, columns, kCols * sizeof(float),
                     hipMemcpyHostToDevice, s) != hipSuccess ||
      hipMemcpyAsync(direction, unit.data(), kCols * sizeof(float),
                     hipMemcpyHostToDevice, s) != hipSuccess)
    throw std::runtime_error("nemochonk: head screen");
  ScreenBuildKernel<<<src.n, kThreads, 0, s>>>(
      src.qs, src.d, src.ldq, factors, direction, prefix_lead, prefix_tail,
      rest_signs, rest_second, prefix_scales, scales,
      static_cast<std::uint32_t*>(peaks));
  bool ok = hipGetLastError() == hipSuccess &&
            hipMemcpyAsync(slack, peaks, sizeof(slack), hipMemcpyDeviceToHost,
                           s) == hipSuccess &&
            hipStreamSynchronize(s) == hipSuccess;
  (void)hipFree(peaks);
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
  return {reinterpret_cast<const uint4*>(prefix_lead),
          reinterpret_cast<const uint4*>(prefix_tail),
          rest_signs,
          rest_second,
          prefix_scales,
          scales,
          factors,
          direction,
          {slack[0], slack[1], slack[2]},
          src.n,
          src.k};
}

std::size_t ScreenScratchBytes(int n, int rows) {
  const std::size_t blocks = (n + kScreenBlockRows - 1) / kScreenBlockRows;
  const std::size_t screen_bytes =
      sizeof(Scratch) +
      2 * static_cast<std::size_t>(n) * rows * sizeof(std::int32_t) +
      blocks * rows * sizeof(int2);
  return screen_bytes > sizeof(DraftScratch) ? screen_bytes
                                             : sizeof(DraftScratch);
}

void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin, const float* delta, bool bounds) {
  if (rows < 1 || rows > (bounds ? kBoundRows : kScreenTokens) ||
      screen.n != w.n || screen.k != w.k)
    throw std::invalid_argument("nemochonk: screened head shape");
  const std::size_t entries = static_cast<std::size_t>(w.n) * kScreenTokens;
  auto* sc = static_cast<Scratch*>(scratch);
  auto* left = reinterpret_cast<std::int32_t*>(sc + 1);
  auto* list = left + entries;
  auto* best = reinterpret_cast<int2*>(list + entries);
  const int blocks = Blocks(w.n, kScreenBlockRows);
  ScreenPrepareKernel<<<rows, kThreads, 0, s>>>(
      x, ldx, screen.columns, screen.mean, screen.slack[0], screen.slack[1],
      screen.slack[2], sc);
  const auto screened = [&]<bool kDelta>() {
    const auto screen_rows = [&]<int kT>() {
      ScreenKernel<kT, kDelta><<<blocks, kThreads, 0, s>>>(
          screen.prefix, screen.prefix_tail, screen.prefix_scales, logits, ldy,
          sc, best, delta);
    };
    [&]<int... kI>(std::integer_sequence<int, kI...>) {
      ((rows == kI + 1 ? screen_rows.template operator()<kI + 1>() : void()),
       ...);
    }(std::make_integer_sequence<int, kScreenTokens>());
    const int shards = Blocks(blocks, kShardBlocks);
    const dim3 peaks(Blocks(shards, 256 / kWave), rows);
    ScreenPeakKernel<kDelta><<<peaks, 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, x, ldx, best, blocks, sc, delta, ldy);
    if (bounds) {
      const auto bound_rows = [&]<int kT>() {
        ScreenBoundKernel<kT, kDelta><<<kBoundBlocks, kThreads, 0, s>>>(
            w.qs, w.d, w.n, w.k, w.ldq, screen.rest_signs, screen.rest_second,
            screen.prefix_scales, screen.scales, x, ldx, logits, ldy, sc,
            margin, delta);
      };
      [&]<int... kI>(std::integer_sequence<int, kI...>) {
        ((rows == kI + 1 ? bound_rows.template operator()<kI + 1>() : void()),
         ...);
      }(std::make_integer_sequence<int, kBoundRows>());
      return;
    }
    ScreenSelectKernel<kDelta><<<dim3(rows, Blocks(w.n, 256)), 256, 0, s>>>(
        w.n, logits, ldy, sc, left, margin, delta);
    ScreenRestKernel<kDelta><<<dim3(rows, kRestBlocks), kThreads, 0, s>>>(
        w.n, screen.rest_signs, screen.prefix_scales, screen.scales, logits,
        ldy, sc, left, list, margin, delta);
    ScreenExactKernel<kDelta><<<kExactBlocks, 256, 0, s>>>(
        w.qs, w.d, w.n, w.k, w.ldq, screen.rest_second, screen.scales, x, ldx,
        logits, ldy, sc, list, margin, delta);
  };
  if (delta != nullptr)
    screened.template operator()<true>();
  else
    screened.template operator()<false>();
}

void ScreenDraftShortlist(hipStream_t s, const ScreenMatrix& screen,
                          const float* x, int ldx, int rows, int m,
                          void* scratch, std::int32_t* ids, int ld_ids) {
  if (rows < 1 || rows > kScreenTokens || m < 1 || m > screen.n ||
      ld_ids < m || x == nullptr || scratch == nullptr || ids == nullptr ||
      screen.prefix == nullptr || screen.rest_signs == nullptr ||
      screen.prefix_scales == nullptr || screen.columns == nullptr ||
      screen.mean == nullptr || screen.k != kCols || screen.n <= 0 ||
      screen.n % kScreenBlockRows != 0)
    throw std::invalid_argument("nemochonk: draft shortlist shape");
  const int blocks = screen.n / kScreenBlockRows;
  auto* dsc = static_cast<DraftScratch*>(scratch);

  const bool fast_div = (m % 4 == 0) && ((m / 4) <= blocks) &&
                        (blocks % (m / 4) == 0) && (blocks / (m / 4) <= 4);
  const int kT_sel = !fast_div  ? 1
                     : rows == 1 ? 1
                     : rows <= 2 ? 2
                     : rows <= 4 ? 4
                                 : 8;
  const int padded = ((rows + kT_sel - 1) / kT_sel) * kT_sel;
  DraftPrepareKernel<<<padded, kThreads, 0, s>>>(x, ldx, rows, screen.columns,
                                                 screen.mean, dsc);

  if (fast_div) {
    const int n_chunks = m / 4;
    const int bpc = blocks / n_chunks;
    const auto launch_bpc = [&]<int kBPC>() {
      const auto launch = [&]<int kT>() {
        const int n_tiles = (rows + kT - 1) / kT;
        DraftTwoStageKernel<kT, kBPC, 4>
            <<<dim3(n_tiles, n_chunks), kThreads, 0, s>>>(
                screen.prefix, screen.rest_signs, screen.prefix_scales, dsc,
                n_chunks, rows, ids, ld_ids);
      };
      if (rows == 1)
        launch.template operator()<1>();
      else if (rows <= 2)
        launch.template operator()<2>();
      else if (rows <= 4)
        launch.template operator()<4>();
      else
        launch.template operator()<8>();
    };
    if (bpc == 4)
      launch_bpc.template operator()<4>();
    else if (bpc == 2)
      launch_bpc.template operator()<2>();
    else if (bpc == 1)
      launch_bpc.template operator()<1>();
    else
      launch_bpc.template operator()<3>();
    return;
  }

  const int n_chunks = std::min(blocks, std::max(1, (m + 3) / 4));
  DraftTwoStageGeneralKernel<<<dim3(rows, n_chunks), kThreads, 0, s>>>(
      screen.prefix, screen.rest_signs, screen.prefix_scales, dsc, blocks,
      n_chunks, m, ids, ld_ids);
}

}  // namespace gufo::models::nemochonk::hipk
