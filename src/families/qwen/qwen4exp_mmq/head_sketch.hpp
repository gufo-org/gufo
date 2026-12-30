// A sketch of an output head, which the head screens (head_screen.hpp) scan
// in place of the head: one bit per value for every row, and a second one for
// the rows that the first leaves (after RaBitQ, Gao and Long 2024).
//
// Codes. The rows share a direction (their mean's, u), which holds a good part
// of their norm. A row w is c u + r, and v = R r its remainder under a fixed
// random rotation R (Rotate). The first code has a value's sign, the second
// says which of +-1 and +-3 is nearer to the value in units of the row's root
// mean square. With s a code of the row and f = |v|^2 / (s . v),
//   w . x = c (u . x) + f s . R x + (v - f s) . R x.
//
// Bound. v - f s is orthogonal to v. The rotation makes its direction uniform
// among those, so that the last term is a sum of mean 0 whose tails are at
// most a normal distribution's with the deviation |v - f s| |x| /
// sqrt(K - 1). The rotated input is rounded to kPlanes bits with a fixed
// random offset per column: a second error of mean 0, independent of the
// first, of terms within intervals of |f s_j| times the step (Hoeffding). The
// two together exceed kSigmas deviations with a probability of at most
// 2^-50 for a row and an input. The draws depend on neither weights nor
// inputs. Only a row that reaches the threshold can be lost by an excess, so
// a selection of `top` rows misses one with a probability of at most
// top 2^-50: once in 10^13 tokens at 64. (The same by Cauchy-Schwarz, which
// never fails, takes four bits per value.)
//
// kRounding, relative to |w| |x|, covers the float arithmetic of the full
// head's logit (a few hundred products, within 1e-5), of the rotations and of
// the bound itself (some 1e-6 each).
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// The including file includes head_screen.hpp before it.

namespace qwen4exp_sketch {

using qwen4exp_screen::kPlanes;
using qwen4exp_screen::Query;
using qwen4exp_screen::Selection;

constexpr int kBlock = 32;
/// Rows of a screen block: a row per lane.
constexpr int kBlockRows = 256;
/// Threads of a rotation.
constexpr int kRotateThreads = 64;
constexpr float kSigmas = 8.3256f;  // sqrt(100 ln 2)
constexpr float kRounding = 2e-5f;
constexpr int kInputMax = (1 << (kPlanes - 1)) - 1;
/// Values further than this many root mean squares from 0 take +-3.
constexpr float kFar = 0.996f;

/// A row's coefficients next to a code: f, the length of v / f - s and, for
/// the first code, c (BF16), for the second one |s|. Lengths are rounded up.
struct Coef {
  float f;
  std::uint16_t c;
  std::uint16_t error;
};
static_assert(sizeof(Coef) == 8);

/// A sketch, with R the rows rounded up to whole screen blocks: the direction
/// u, the first codes (word w of row r of a block is word w % 4 of uint4
/// 256 (w / 4) + r of the block's), R coefficients, the second codes row by
/// row, and R coefficients.
struct View {
  const float* direction;
  const uint4* first;
  const Coef* first_coef;
  const std::uint32_t* second;
  const Coef* second_coef;
  __host__ __device__ static std::size_t PaddedRows(int rows) {
    return (static_cast<std::size_t>(rows) + kBlockRows - 1) / kBlockRows *
           kBlockRows;
  }
  __host__ __device__ static std::size_t Bytes(int rows, int cols) {
    return sizeof(float) * cols +
           PaddedRows(rows) * (cols / 8 + sizeof(Coef)) * 2;
  }
  __host__ __device__ View(const void* sketch, int rows, int cols) {
    const std::size_t padded = PaddedRows(rows);
    direction = static_cast<const float*>(sketch);
    first = reinterpret_cast<const uint4*>(direction + cols);
    first_coef = reinterpret_cast<const Coef*>(first + padded * (cols / 128));
    second = reinterpret_cast<const std::uint32_t*>(first_coef + padded);
    second_coef = reinterpret_cast<const Coef*>(second + padded * (cols / 32));
  }
};

/// Random bits of column i in draw r (MurmurHash3's finalizer of a counter).
__device__ __forceinline__ std::uint32_t RandomBits(int r, int i) {
  auto h = static_cast<std::uint32_t>(r * 4096 + i + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

/// The rotated value v of column i, in units of the input's step, rounded up
/// with a probability of its fraction: an error of mean 0 for every v.
__device__ __forceinline__ int RoundInput(float v, int i) {
  const float u = static_cast<float>(RandomBits(3, i) >> 8) * 0x1p-24f;
  return min(static_cast<int>(floorf(v + u)), kInputMax);
}

/// The even k nearest to v.
constexpr float kCoarseClip = 2.75f;
__device__ __forceinline__ int CoarseInput(float v) {
  constexpr int kMost = kInputMax / 2;
  return 2 * max(-kMost, min(static_cast<int>(rintf(0.5f * v)), kMost));
}

/// The 8-point Walsh-Hadamard transform of v (not normalized).
__device__ __forceinline__ void Hadamard8(float (&v)[8]) {
#pragma unroll
  for (int s = 4; s > 0; s >>= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((i & s) != 0)
        continue;
      const float a = v[i], b = v[i + s];
      v[i] = a + b;
      v[i + s] = a - b;
    }
  }
}

/// Rotates the kCols values of `a` (LDS) with a block of kRotateThreads: three
/// rounds of random signs and orthonormal 512-point Walsh-Hadamard
/// transforms, whose parts are shuffled into each other in between. Behind
/// barriers on both sides.
template <int kCols>
__device__ __forceinline__ void Rotate(float (&a)[kCols]) {
  constexpr int kPoints = 512, kParts = kCols / kPoints;
  static_assert(kRotateThreads == kPoints / 8 && kCols % kPoints == 0);
  const int tid = threadIdx.x;
  // The thread's i-th value of a step over base-8 digit p.
  const auto at = [&](int p, int i) {
    const int low = tid & ((1 << (3 * p)) - 1);
    return ((tid >> (3 * p)) << (3 * p + 3)) | (i << (3 * p)) | low;
  };
  // 512^(-3/2), all three transforms' factors.
  constexpr float kNormal = 0x1.6a09e6p-14f;
  __syncthreads();
#pragma unroll
  for (int round = 0; round < 3; ++round) {
#pragma unroll
    for (int p = 2; p >= 0; --p) {
      float v[kParts][8];
#pragma unroll
      for (int c = 0; c < kParts; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int j = c * kPoints + at(p, i);
          if (p == 2) {
            const float x =
                a[round == 0 ? j : j % kParts * kPoints + j / kParts];
            v[c][i] = __uint_as_float(__float_as_uint(x) ^
                                      (RandomBits(round, j) & 0x80000000u));
          } else {
            v[c][i] = a[j];
          }
        }
      }
      // The shuffled values are other threads'.
      if (p == 2 && round > 0)
        __syncthreads();
#pragma unroll
      for (int c = 0; c < kParts; ++c) {
        Hadamard8(v[c]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          a[c * kPoints + at(p, i)] =
              round == 2 && p == 0 ? v[c][i] * kNormal : v[c][i];
      }
      __syncthreads();
    }
  }
}

/// The sums of x and y over a rotation's block (`part` in LDS).
__device__ __forceinline__ float2 BlockSums(float x, float y,
                                            float2 (&part)[2]) {
  x = warp_reduce_sum<32>(x);
  y = warp_reduce_sum<32>(y);
  if (threadIdx.x % 32 == 0)
    part[threadIdx.x / 32] = make_float2(x, y);
  __syncthreads();
  const float2 sum =
      make_float2(part[0].x + part[1].x, part[0].y + part[1].y);
  __syncthreads();
  return sum;
}

/// `sums` [chunk][column]: each column's sum over the chunk's kBlockRows rows
/// (a thread per 32 columns). `Head::Block` reads 32 values of a row.
template <class Head>
static __global__ __launch_bounds__(128) void ChunkSumKernel(
    const void* __restrict__ w, float* __restrict__ sums, int rows,
    int blocks) {
  float sum[kBlock] = {};
  const int b = threadIdx.x;
  const int first = blockIdx.x * kBlockRows;
  for (int row = first; row < min(first + kBlockRows, rows); ++row) {
    float v[kBlock];
    Head::Block(w, row, b, blocks, v);
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
      sum[j] += v[j];
  }
#pragma unroll
  for (int j = 0; j < kBlock; ++j)
    sums[static_cast<std::size_t>(blockIdx.x) * blocks * kBlock + b * kBlock +
         j] = sum[j];
}

/// Each column's sum over the chunks.
static __global__ __launch_bounds__(256) void ColumnSumKernel(
    const float* __restrict__ sums, float* __restrict__ out, int chunks,
    int cols) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0f;
  for (int c = 0; c < chunks; ++c)
    sum += sums[static_cast<std::size_t>(c) * cols + i];
  out[i] = sum;
}

/// The half that is not below v.
__device__ __forceinline__ std::uint16_t HalfAbove(float v) {
  __half h = __float2half(v);
  std::uint16_t bits = __half_as_ushort(h);
  return __half2float(h) < v ? bits + 1 : bits;
}

/// Writes a row's codes and coefficients (a block per row). flags[0]: a row
/// too large or too small to square; flags[1]: a row that is not zero.
template <class Head, int kCols>
static __global__ __launch_bounds__(kRotateThreads) void EncodeKernel(
    const void* __restrict__ w, void* __restrict__ sketch, int rows,
    unsigned* __restrict__ flags) {
  constexpr int kBlocks = kCols / kBlock;
  __shared__ float a[kCols];
  __shared__ float2 part[2];
  const View view(sketch, rows, kCols);
  const int row = blockIdx.x, tid = threadIdx.x;
  float shared = 0.0f, peak = 0.0f;
  for (int b = tid; b < kBlocks; b += kRotateThreads) {
    float v[kBlock];
    Head::Block(w, row, b, kBlocks, v);
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      a[b * kBlock + j] = v[j];
      shared += v[j] * view.direction[b * kBlock + j];
      peak += v[j] * v[j];
    }
  }
  const float2 whole = BlockSums(shared, peak, part);
  // The stored c is what the remainder leaves out.
  const std::uint32_t c = (__float_as_uint(whole.x) + 0x8000u) & 0xFFFF0000u;
#pragma unroll
  for (int i = tid; i < kCols; i += kRotateThreads)
    a[i] -= __uint_as_float(c) * view.direction[i];
  Rotate(a);
  float square = 0.0f, one = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kRotateThreads) {
    square += a[i] * a[i];
    one += fabsf(a[i]);
  }
  const float2 s = BlockSums(square, one, part);
  const float step = kFar * sqrtf(s.x / kCols);
  float dot = 0.0f, codes = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kRotateThreads) {
    const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
    dot += m * fabsf(a[i]);
    codes += m * m;
  }
  const float2 t = BlockSums(dot, codes, part);
  auto* first = reinterpret_cast<std::uint32_t*>(const_cast<uint4*>(view.first));
  auto* second = const_cast<std::uint32_t*>(view.second);
  for (int word = tid; word < kBlocks; word += kRotateThreads) {
    std::uint32_t sign = 0, near = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float v = a[32 * word + i];
      const std::uint32_t up = v >= 0.0f ? 1u : 0u;
      const std::uint32_t far = fabsf(v) >= step ? 1u : 0u;
      sign |= up << i;
      // The code 2 (2 up - 1) + (2 bit - 1): -3, -1, 1, 3.
      near |= (far == up ? 1u : 0u) << i;
    }
    const std::size_t block = row / kBlockRows;
    first[((block * (kCols / 128) + word / 4) * kBlockRows + row % kBlockRows) *
              4 +
          word % 4] = sign;
    second[static_cast<std::size_t>(row) * kBlocks + word] = near;
  }
  if (tid == 0) {
    const bool some = s.x > 0.0f;
    const float f1 = some ? s.x / s.y : 0.0f;
    const float f2 = some ? s.x / t.x : 0.0f;
    // |v / f - s|^2 = |s|^2 - |v / f|^2.
    const float e1 =
        some ? sqrtf(fmaxf(static_cast<float>(kCols) - s.x / (f1 * f1), 0.0f))
             : 0.0f;
    const float e2 =
        some ? sqrtf(fmaxf(t.y - s.x / (f2 * f2), 0.0f)) : 0.0f;
    const_cast<Coef*>(view.first_coef)[row] = {
        f1, static_cast<std::uint16_t>(c >> 16), HalfAbove(e1 * 1.0001f)};
    const_cast<Coef*>(view.second_coef)[row] = {
        f2, HalfAbove(sqrtf(t.y) * 1.0001f), HalfAbove(e2 * 1.0001f)};
    if (!(whole.y < 1e30f) || (whole.y > 0.0f && whole.y < 1e-24f))
      atomicOr(&flags[0], 1u);
    if (whole.y > 0.0f)
      atomicOr(&flags[1], 1u);
  }
}

/// A head has a sketch for rows of 2048 or 2560 values.
inline bool Supported(int, int cols) {
  return cols == 2048 || cols == 2560;
}

/// Writes the sketch of a head whose blocks `Head` reads: 0, 1 for a head
/// without one (a value that is not finite, no nonzero or a tiny one), or a
/// negative status. Synchronizes `stream`.
template <class Head>
int Build(const void* w, int rows, int cols, void* sketch,
          hipStream_t stream) {
  const View view(sketch, rows, cols);
  const int chunks = (rows + kBlockRows - 1) / kBlockRows;
  // The first codes' memory holds the chunks' sums meanwhile.
  auto* sums = reinterpret_cast<float*>(const_cast<uint4*>(view.first));
  auto* direction = const_cast<float*>(view.direction);
  auto* flags = reinterpret_cast<unsigned*>(const_cast<Coef*>(view.first_coef));
  ChunkSumKernel<Head><<<chunks, cols / kBlock, 0, stream>>>(w, sums, rows,
                                                            cols / kBlock);
  ColumnSumKernel<<<cols / 256, 256, 0, stream>>>(sums, direction, chunks,
                                                  cols);
  std::vector<float> mean(cols);
  const std::size_t bytes = sizeof(float) * mean.size();
  if (hipGetLastError() != hipSuccess ||
      hipMemcpyAsync(mean.data(), direction, bytes, hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess)
    return -3;
  double square = 0.0;
  for (const float v : mean)
    square += static_cast<double>(v) * v;
  if (!std::isfinite(square))
    return 1;
  for (float& v : mean)
    v = square > 0.0 ? static_cast<float>(v / std::sqrt(square)) : 0.0f;
  void* words = nullptr;
  if (hipMalloc(&words, 2 * sizeof(unsigned)) != hipSuccess)
    return -2;
  flags = static_cast<unsigned*>(words);
  unsigned host[2] = {};
  bool ok = hipMemsetAsync(flags, 0, sizeof(host), stream) == hipSuccess &&
            hipMemcpyAsync(direction, mean.data(), bytes,
                           hipMemcpyHostToDevice, stream) == hipSuccess;
  if (ok) {
    const auto encode = [&](auto kernel) {
      kernel<<<rows, kRotateThreads, 0, stream>>>(w, sketch, rows, flags);
    };
    if (cols == 2048)
      encode(EncodeKernel<Head, 2048>);
    else
      encode(EncodeKernel<Head, 2560>);
    ok = hipGetLastError() == hipSuccess &&
         hipMemcpyAsync(host, flags, sizeof(host), hipMemcpyDeviceToHost,
                        stream) == hipSuccess;
  }
  ok = hipStreamSynchronize(stream) == hipSuccess && ok;
  (void)hipFree(words);
  if (!ok)
    return -3;
  return host[0] != 0 || host[1] == 0 ? 1 : 0;
}

/// The inputs a sketch is asked with: rows of Q8_1 blocks, of floats or of
/// half floats, read 32 values at a time.
struct Q8Input {
  using Element = block_q8_1;
  __device__ __forceinline__ static void Block(const Element* x, int b,
                                               float (&v)[kBlock]) {
    const float d = __low2float(x[b].ds);
    int words[8];
    __builtin_memcpy(words, x[b].qs, sizeof(words));
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
      v[j] = d * static_cast<float>(
                     static_cast<std::int8_t>(words[j / 4] >> (8 * (j % 4))));
  }
};
struct FloatInput {
  using Element = float;
  __device__ __forceinline__ static void Block(const Element* x, int b,
                                               float (&v)[kBlock]) {
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
      v[j] = x[b * kBlock + j];
  }
};

struct HalfInput {
  using Element = _Float16;
  __device__ __forceinline__ static void Block(const Element* x, int b,
                                               float (&v)[kBlock]) {
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
      v[j] = static_cast<float>(x[b * kBlock + j]);
  }
};

/// Rotates an input (a block each), rounds it and writes its Query. kCoarse
/// is for estimates without a bound: the nearest even k, so that the lowest
/// plane is empty, with the few values beyond kCoarseClip deviations clipped
/// for a finer step.
template <class Input, int kCols, bool kCoarse = false>
static __global__ __launch_bounds__(kRotateThreads) void PrepareKernel(
    const void* __restrict__ sketch,
    const typename Input::Element* __restrict__ input,
    Query* __restrict__ queries, int rows, int input_stride) {
  constexpr int kBlocks = kCols / kBlock;
  __shared__ float a[kCols];
  __shared__ float2 part[2];
  const View view(sketch, rows, kCols);
  const int tid = threadIdx.x;
  const auto* x = input + blockIdx.x * input_stride;
  float shared = 0.0f, square = 0.0f;
  for (int b = tid; b < kBlocks; b += kRotateThreads) {
    float v[kBlock];
    Input::Block(x, b, v);
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
      a[b * kBlock + j] = v[j];
      shared += v[j] * view.direction[b * kBlock + j];
      square += v[j] * v[j];
    }
  }
  const float2 whole = BlockSums(shared, square, part);
  Rotate(a);
  float top = 0.0f;
#pragma unroll
  for (int i = tid; i < kCols; i += kRotateThreads)
    top = fmaxf(top, fabsf(a[i]));
  top = fmaxf(top, xor_lane<16>(top));
  top = fmaxf(top, xor_lane<8>(top));
  top = fmaxf(top, xor_lane<4>(top));
  top = fmaxf(top, xor_lane<2>(top));
  top = fmaxf(top, xor_lane<1>(top));
  if (tid % 32 == 0)
    part[tid / 32].x = top;
  __syncthreads();
  top = fmaxf(part[0].x, part[1].x);
  __syncthreads();
  if constexpr (kCoarse)
    top = fminf(top, kCoarseClip * sqrtf(whole.y / static_cast<float>(kCols)));
  const float step = top / static_cast<float>(kCoarse ? kInputMax - 1 : kInputMax);
  const float inverse = step > 0.0f ? 1.0f / step : 0.0f;
  Query& q = queries[blockIdx.x];
  int sum = 0;
  for (int word = tid; word < kBlocks; word += kRotateThreads) {
    std::uint32_t planes[kPlanes] = {}, high[4] = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int at = 32 * word + i;
      const int k = kCoarse ? CoarseInput(a[at] * inverse)
                            : RoundInput(a[at] * inverse, at);
      sum += k;
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        planes[b] |= (static_cast<std::uint32_t>(k >> b) & 1u) << i;
      high[i % 4] |= (static_cast<std::uint32_t>(k >> 1) & 15u) << (i / 4 * 4);
    }
#pragma unroll
    for (int b = 0; b < kPlanes; ++b)
      q.planes[word / 4][b][word % 4] = planes[b];
#pragma unroll
    for (int g = 0; g < 4; ++g)
      q.high[word / 4][g][word % 4] = high[g];
  }
  const float total = BlockSums(static_cast<float>(sum), 0.0f, part).x;
  if (tid != 0)
    return;
  // NaN or infinite values make every bound NaN or infinite: all rows are
  // candidates.
  q.step = step;
  q.sum = static_cast<int>(total);
  q.shared = whole.x;
  q.norm = sqrtf(whole.y) * 1.0001f;
  q.code = kSigmas * kSigmas * whole.y * 1.0002f / static_cast<float>(kCols - 1);
  q.input = kSigmas * kSigmas * 0.25f * step * step;
}

/// What a row's bound adds to f times its code's estimate, over f: `error`
/// is |v / f - s|, `length` |s|.
__device__ __forceinline__ float Slack(const Query& q, float error,
                                       float length) {
  return sqrtf(error * error * q.code + length * length * q.input) +
         kRounding * length * q.norm;
}

/// The part of a row's logit along the shared direction, and its rounding.
__device__ __forceinline__ float2 Shared(const Query& q, const Coef& coef) {
  const float c =
      __uint_as_float(static_cast<std::uint32_t>(coef.c) << 16);
  return make_float2(c * q.shared, kRounding * fabsf(c) * q.norm);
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

/// The dot products of a lane's row (its first code at `at`) with `tokens`
/// inputs: of their low bits, counted (without kLow, left out), and of their
/// upper four, summed by dot products.
template <int tokens, int kCols, bool kLow = true>
__device__ __forceinline__ void DotFirstCode(const uint4* __restrict__ at,
                                             const Query* __restrict__ queries,
                                             int (&low)[tokens],
                                             int (&high)[tokens]) {
  constexpr int kSteps = kCols / 128;
  // The loop's body stays below the 32 KB instruction cache.
  constexpr int kChunk = tokens <= 3 ? kSteps : kSteps / 4;
  static_assert(kSteps % kChunk == 0);
#pragma nounroll
  for (int from = 0; from < kSteps; from += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j)
      c[j] = at[(from + j) * kBlockRows];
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
      for (int t = 0; t < tokens; ++t) {
        // Constant during the launch: scalar loads.
        const auto* q = (const __attribute__((address_space(4))) Query*)
                            &queries[t];
        if constexpr (kLow)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            CountBits(bits[w], q->planes[from + j][0][w], low[t]);
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            DotNibbles(ones[g][w], q->high[from + j][g][w], high[t]);
      }
    }
  }
}

/// Bounds of `tokens` prepared inputs from the first codes, written to
/// out[t][row] (a lane per row). Each wave nominates its best row by the
/// estimate (ScreenKernel of the head screens).
template <int tokens, int kCols>
static __global__ __launch_bounds__(kBlockRows) void ScreenKernel(
    const void* __restrict__ sketch, float* __restrict__ out,
    qwen4exp_screen::Scratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, std::uint32_t* stage,
    std::uint32_t stage_value, std::uint32_t* started) {
  if (stage != nullptr && threadIdx.x == 0) {
    if (blockIdx.x == 0)
      __hip_atomic_store(stage, stage_value, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_fetch_add(started, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
  constexpr int kSteps = kCols / 128;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int row = blockIdx.x * kBlockRows + threadIdx.x;
  const View view(sketch, rows, kCols);
  const uint4* at = view.first +
                    static_cast<std::size_t>(blockIdx.x) * kSteps * kBlockRows +
                    threadIdx.x;
  const Coef coef = view.first_coef[row];
  int low[tokens] = {}, high[tokens] = {};
  DotFirstCode<tokens, kCols>(at, scratch->query, low, high);
  const float error = __half2float(__ushort_as_half(coef.error));
  const int row0 = blockIdx.x * kBlockRows + 32 * wave;
#pragma unroll
  for (int t = 0; t < tokens; ++t) {
    const Query& q = scratch->query[t];
    const float dot =
        q.step *
        static_cast<float>(2 * (2 * high[t] + low[t]) - q.sum);
    const float2 shared = Shared(q, coef);
    unsigned long long best = 0;
    if (row < rows) {
      out[static_cast<std::size_t>(t) * rows + row] =
          coef.f * (dot + Slack(q, error, sqrtf(static_cast<float>(kCols)))) +
          (shared.x + shared.y);
      const Selection& s = selections[t];
      const std::uint32_t mine = 1u << lane;
      const float v = coef.f * dot + shared.x;
      if (v == v &&
          (qwen4exp_screen::AllowedRows(s, mask_words, rows, row0) & mine) != 0)
        best = qwen4exp_screen::Nomination(
            (qwen4exp_screen::QuietRows(s, mask_words, rows, row0) & mine) != 0
                ? v - s.penalty
                : v,
            row);
    }
    // The wave's largest: the upper words' maximum, then the lower ones' of
    // the lanes that have it.
    const auto larger = [](std::uint32_t v) {
      const auto step = [&](int other) {
        v = max(v, static_cast<std::uint32_t>(other));
      };
      step(xor_lane<16>(static_cast<int>(v)));
      step(xor_lane<8>(static_cast<int>(v)));
      step(xor_lane<4>(static_cast<int>(v)));
      step(xor_lane<2>(static_cast<int>(v)));
      step(xor_lane<1>(static_cast<int>(v)));
      return v;
    };
    const auto mine = static_cast<std::uint32_t>(best >> 32);
    const std::uint32_t upper = larger(mine);
    const std::uint32_t lower =
        larger(mine == upper ? static_cast<std::uint32_t>(best) : 0u);
    if (lane == 0 && upper != 0)
      atomicMax(&scratch->best[t][(row / 32) % qwen4exp_screen::kShards],
                (static_cast<unsigned long long>(upper) << 32) | lower);
  }
}

/// The inputs among `inputs` (bit t for input t, the same in every lane)
/// whose bound of `row` from both codes reaches their threshold too, for a
/// wave. The first code's sum is taken back from the row's first bound.
__device__ __forceinline__ std::uint32_t SecondScreen(
    const View& view, const float* __restrict__ bounds,
    const qwen4exp_screen::Scratch* __restrict__ scratch, int rows, int words,
    int row, std::uint32_t inputs, int lane) {
  constexpr int kLaneWords = 3;
  const std::uint32_t* codes =
      view.second + static_cast<std::size_t>(row) * words;
  std::uint32_t bits[kLaneWords];
#pragma unroll
  for (int i = 0; i < kLaneWords; ++i) {
    const int w = lane + 32 * i;
    bits[i] = w < words ? codes[w] : 0u;
  }
  const Coef one = view.first_coef[row], two = view.second_coef[row];
  std::uint32_t kept = 0;
  for (std::uint32_t left = inputs; left != 0; left &= left - 1) {
    const int t = __builtin_ctz(left);
    const Query& q = scratch->query[t];
    int s = 0;
#pragma unroll
    for (int i = 0; i < kLaneWords; ++i) {
      const int w = min(lane + 32 * i, words - 1);
#pragma unroll
      for (int b = 0; b < kPlanes; ++b)
        s += (b == kPlanes - 1 ? -(1 << b) : 1 << b) *
             __builtin_popcount(bits[i] & q.planes[w / 4][b][w % 4]);
    }
    s = 2 * warp_reduce_sum<32>(s) - q.sum;
    const float2 shared = Shared(q, one);
    const float whole = shared.x + shared.y;
    const float first =
        one.f > 0.0f
            ? (bounds[static_cast<std::size_t>(t) * rows + row] - whole) /
                      one.f -
                  Slack(q, __half2float(__ushort_as_half(one.error)),
                        sqrtf(static_cast<float>(32 * words)))
            : 0.0f;
    const float bound =
        two.f * (2.0f * first + q.step * static_cast<float>(s) +
                 Slack(q, __half2float(__ushort_as_half(two.error)),
                       __half2float(__ushort_as_half(two.c)))) +
        whole;
    if (!(bound < scratch->threshold[t]))
      kept |= 1u << t;
  }
  return __builtin_amdgcn_readfirstlane(kept);
}

template <int tokens, class Input = Q8Input>
void LaunchScreen(const void* sketch, const typename Input::Element* x,
                  float* out,
                  qwen4exp_screen::Scratch* scratch, int rows, int cols,
                  const Selection* selections, const unsigned* masks,
                  int input_stride, hipStream_t stream,
                  qwen4exp_mmq_progress* progress) {
  const int blocks = (rows + kBlockRows - 1) / kBlockRows;
  if (progress != nullptr)
    progress->blocks = blocks;
  const auto launch = [&]<int kCols>() {
    PrepareKernel<Input, kCols>
        <<<tokens, kRotateThreads, 0, stream>>>(sketch, x, scratch->query,
                                                rows, input_stride);
    ScreenKernel<tokens, kCols>
        <<<blocks, kBlockRows, 0, stream>>>(
            sketch, out, scratch, selections, masks, rows,
            progress != nullptr ? progress->stage : nullptr,
            progress != nullptr ? progress->value : 0,
            progress != nullptr ? progress->done : nullptr);
  };
  if (cols == 2048)
    launch.template operator()<2048>();
  else
    launch.template operator()<2560>();
}

}  // namespace qwen4exp_sketch
