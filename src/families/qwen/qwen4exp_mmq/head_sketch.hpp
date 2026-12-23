// A two-bit sketch of an output head, which the head screens
// (head_screen.hpp) scan in place of the head: 2.25 bits per value.
//
// Codes. Values come in blocks of 32 with a scale s >= max |w|. With u_j a
// number in [0, 1) that belongs to column j, a value's code is
//   c = floor(1.5 (w / s + 1) + u_j), 0 to 3,
// and stands for w' = s ((c + 0.5 - u_j) / 1.5 - 1): the quantizer is
// dithered by u_j and the dither subtracted again.
//
// Bound. Over the draw of u_j, w - w' is uniform in +-s / 3 whatever w is, and
// independent between columns. A row's error (w - w').x is then a sum of
// independent terms, each sub-Gaussian with its own variance (s x_j)^2 / 27,
// so it exceeds z sqrt(sum_b s_b^2 |x_b|^2 / 27) with a probability of at most
// exp(-z^2 / 2). kDeviations sets that to 2^-50 for a row and an input. The
// draw is fixed (Dither) and depends on neither weights nor inputs. Only a row
// that reaches the threshold can be lost by an excess, so a selection of
// `top` rows misses one with a probability of at most top 2^-50: once in
// 10^13 tokens at 64. (The same probability by Cauchy-Schwarz, which never
// fails, takes four bits per value.)
//
// kRounding covers the float arithmetic of the full head's logit and of the
// sketch's: each sums at most a few hundred products, within 1e-5 sum_b
// |w_b| |x_b|, |w_b| <= sqrt(32) s_b, |w'_b| at most 4/3 of that, and
// sum_b s_b |x_b| <= sqrt(128) sqrt(sum_b s_b^2 |x_b|^2).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// The including file includes head_screen.hpp before it.

namespace qwen4exp_sketch {

using qwen4exp_screen::Entry;
using qwen4exp_screen::Selection;

/// Values per block (one scale) and per unit (one lane's codes).
constexpr int kBlock = 32;
constexpr int kUnit = 64;
constexpr float kDeviations = 8.3256f;  // sqrt(100 ln 2)
constexpr float kRounding = 2e-3f;
constexpr float kSlack = kDeviations * 0.1924501f + kRounding;
constexpr float kMargin = 2e-5f;
/// A scale's code counts steps of 2^18 float bits (32 per octave).
constexpr int kScaleShift = 18;

/// A sketch: the header, the lower and the upper bytes of 2^16 u_j (less a
/// half) for every column, each row's K / 4 bytes of codes, then each row's
/// K / 32 scale codes. Value j of a unit is at bits
/// 8 (j % 4) + 2 (j % 16 / 4) of word j / 16.
struct Header {
  std::uint32_t base;  // float bits of scale code 0
  std::uint32_t pad[31];
};
inline std::size_t Bytes(int rows, int cols) {
  return sizeof(Header) + std::size_t{2} * cols +
         static_cast<std::size_t>(rows) * (cols / 4 + cols / kBlock);
}
struct View {
  const Header* header;
  const std::uint8_t* dither;
  const uint4* codes;
  const std::uint8_t* scales;
  __host__ __device__ View(const void* sketch, int rows, int cols)
      : header(static_cast<const Header*>(sketch)),
        dither(reinterpret_cast<const std::uint8_t*>(header + 1)),
        codes(reinterpret_cast<const uint4*>(dither + 2 * cols)),
        scales(reinterpret_cast<const std::uint8_t*>(codes) +
               static_cast<std::size_t>(rows) * (cols / 4)) {}
};

/// Column j's 16 bits of a mixed counter (MurmurHash3's finalizer), and u_j.
__device__ __forceinline__ std::uint32_t DitherBits(int column) {
  auto h = static_cast<std::uint32_t>(column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h >> 16;
}
__device__ __forceinline__ float Dither(int column) {
  return (static_cast<float>(DitherBits(column)) + 0.5f) * 0x1p-16f;
}

__device__ __forceinline__ float Scale(std::uint32_t base, unsigned code) {
  return __uint_as_float(base + (code << kScaleShift));
}

/// The float bits of the head's largest magnitude, above every finite
/// value's when one is not finite. `Head::Block` reads 32 values of a row.
template <class Head>
static __global__ __launch_bounds__(256) void RangeKernel(
    const void* __restrict__ w, int rows, int blocks,
    std::uint32_t* __restrict__ peak) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint32_t top = 0;
  if (i < static_cast<std::size_t>(rows) * blocks) {
    float v[kBlock];
    Head::Block(w, static_cast<int>(i / blocks), static_cast<int>(i % blocks),
                blocks, v);
#pragma unroll
    for (int j = 0; j < kBlock; ++j)
      top = max(top, __float_as_uint(v[j]) & 0x7FFFFFFFu);
  }
  const auto larger = [&](int other) {
    top = max(top, static_cast<std::uint32_t>(other));
  };
  larger(xor_lane<16>(static_cast<int>(top)));
  larger(xor_lane<8>(static_cast<int>(top)));
  larger(xor_lane<4>(static_cast<int>(top)));
  larger(xor_lane<2>(static_cast<int>(top)));
  larger(xor_lane<1>(static_cast<int>(top)));
  if (threadIdx.x % 32 == 0)
    atomicMax(peak, top);
}

template <class Head>
static __global__ __launch_bounds__(256) void EncodeKernel(
    const void* __restrict__ w, void* __restrict__ sketch, int rows,
    int blocks) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const View view(sketch, rows, blocks * kBlock);
  const auto cols = static_cast<std::size_t>(blocks) * kBlock;
  if (i < cols) {
    const auto u = DitherBits(static_cast<int>(i));
    const_cast<std::uint8_t*>(view.dither)[i] = static_cast<std::uint8_t>(u);
    const_cast<std::uint8_t*>(view.dither)[cols + i] =
        static_cast<std::uint8_t>(u >> 8);
  }
  if (i >= static_cast<std::size_t>(rows) * blocks)
    return;
  const int b = static_cast<int>(i % blocks);
  float v[kBlock];
  Head::Block(w, static_cast<int>(i / blocks), b, blocks, v);
  std::uint32_t top = 0;
#pragma unroll
  for (int j = 0; j < kBlock; ++j)
    top = max(top, __float_as_uint(v[j]) & 0x7FFFFFFFu);
  // The smallest scale that is not below the largest magnitude.
  const std::uint32_t base = view.header->base;
  const std::uint32_t code =
      top <= base ? 0u
                  : (top - base + (1u << kScaleShift) - 1u) >> kScaleShift;
  const float s = Scale(base, code);
  std::uint32_t words[2] = {};
#pragma unroll
  for (int j = 0; j < kBlock; ++j) {
    const float at = 1.5f * (v[j] / s + 1.0f) + Dither(b * kBlock + j);
    const int c = min(max(static_cast<int>(floorf(at)), 0), 3);
    words[j / 16] |= static_cast<std::uint32_t>(c)
                     << (8 * (j % 4) + 2 * (j % 16 / 4));
  }
  auto* codes = reinterpret_cast<std::uint32_t*>(const_cast<uint4*>(view.codes));
  codes[2 * i] = words[0];
  codes[2 * i + 1] = words[1];
  const_cast<std::uint8_t*>(view.scales)[i] = static_cast<std::uint8_t>(code);
}

/// Writes the sketch of a head whose blocks `Head` reads: 0, 1 for a head
/// without one (a value that is not finite, no nonzero or a tiny one), or a
/// negative status. Synchronizes `stream`.
template <class Head>
int Build(const void* w, int rows, int cols, void* sketch,
          hipStream_t stream) {
  const int blocks = cols / kBlock;
  const std::size_t groups =
      (static_cast<std::size_t>(rows) * blocks + 255) / 256;
  auto* header = static_cast<Header*>(sketch);
  std::uint32_t peak = 0;
  if (hipMemsetAsync(header, 0, sizeof(Header), stream) != hipSuccess)
    return -3;
  RangeKernel<Head><<<groups, 256, 0, stream>>>(w, rows, blocks,
                                                &header->base);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpyAsync(&peak, &header->base, sizeof(peak), hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess)
    return -3;
  constexpr std::uint32_t kStep = 1u << kScaleShift;
  constexpr std::uint32_t kSpan = 255u << kScaleShift;
  const std::uint32_t top = (peak + kStep - 1) / kStep * kStep;
  // Scales stay normal, and far enough from the smallest ones to square.
  if (top >= 0x7F800000u || top < 0x30000000u)
    return 1;
  const std::uint32_t base = top - kSpan;
  if (hipMemcpyAsync(&header->base, &base, sizeof(base), hipMemcpyHostToDevice,
                     stream) != hipSuccess)
    return -3;
  EncodeKernel<Head><<<groups, 256, 0, stream>>>(w, sketch, rows, blocks);
  return hipGetLastError() == hipSuccess &&
                 hipStreamSynchronize(stream) == hipSuccess
             ? 0
             : -3;
}

/// How a screen block of rows of `units` units is divided: a wave's rows take
/// up its lanes evenly.
template <int units>
struct Shape;
template <>
struct Shape<32> {
  static constexpr int kWaves = 4;
  static constexpr int kWaveRows = 8;
};
template <>
struct Shape<40> {
  static constexpr int kWaves = 8;
  static constexpr int kWaveRows = 4;
};

/// A unit of an input: its values in the order of the codes (word k of `q[p]`
/// goes with bits 2 p of code word k), and for each of its two blocks the
/// scale times 2 / 3, minus the dither's dot, and the squared norm.
struct Unit {
  int4 q[4];
  float4 dot;
  float2 square;
};

/// Unit `u` of the input x, `cols` values.
__device__ __forceinline__ Unit PrepareUnit(
    const block_q8_1* __restrict__ x, const std::uint8_t* __restrict__ dither,
    int u, int cols) {
  Unit unit;
  float dot[2], square[2], scale[2];
  int words[16], lower[16], upper[16];
  __builtin_memcpy(lower, dither + kUnit * u, kUnit);
  __builtin_memcpy(upper, dither + cols + kUnit * u, kUnit);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const block_q8_1& block = x[2 * u + h];
    __builtin_memcpy(words + 8 * h, block.qs, kBlock);
    int sum = 0, low = 0, high = 0, norm = 0;
#pragma unroll
    for (int i = 8 * h; i < 8 * h + 8; ++i) {
      const int q = words[i];
      sum = ggml_hip_dp4a(0x01010101, q, sum);
      low = __builtin_amdgcn_sudot4(false, lower[i], true, q, low, false);
      high = __builtin_amdgcn_sudot4(false, upper[i], true, q, high, false);
      norm = ggml_hip_dp4a(q, q, norm);
    }
    // sum_j (1 + u_j) q_j, its 2^16 multiple in 31 bits.
    const float dithered =
        (static_cast<float>(65536 * sum + 256 * high + low) +
         0.5f * static_cast<float>(sum)) *
        0x1p-16f;
    const float d = __low2float(block.ds);
    scale[h] = d / 1.5f;
    dot[h] = -dithered;
    square[h] = d * d * static_cast<float>(norm);
  }
#pragma unroll
  for (int p = 0; p < 4; ++p)
    unit.q[p] = make_int4(words[p], words[4 + p], words[8 + p], words[12 + p]);
  unit.dot = make_float4(scale[0], dot[0], scale[1], dot[1]);
  unit.square = make_float2(square[0], square[1]);
  return unit;
}

/// What a lane adds to its row for one unit: the sketch's dot product and the
/// bound's square, over the unit's bit planes.
struct Part {
  float dot, square;
};
__device__ __forceinline__ Part Score(const uint4& codes, std::uint16_t scales,
                                      std::uint32_t base, const Unit& x) {
  int dot[2] = {0, 0};
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const auto plane = [&](std::uint32_t word) {
      return static_cast<int>((word >> (2 * p)) & 0x03030303u);
    };
    dot[0] = ggml_hip_dp4a(plane(codes.x), x.q[p].x, dot[0]);
    dot[0] = ggml_hip_dp4a(plane(codes.y), x.q[p].y, dot[0]);
    dot[1] = ggml_hip_dp4a(plane(codes.z), x.q[p].z, dot[1]);
    dot[1] = ggml_hip_dp4a(plane(codes.w), x.q[p].w, dot[1]);
  }
  const float s0 = Scale(base, scales & 0xFFu);
  const float s1 = Scale(base, scales >> 8);
  return {fmaf(s1 * x.dot.z, static_cast<float>(dot[1]) + x.dot.w,
               s0 * x.dot.x * (static_cast<float>(dot[0]) + x.dot.y)),
          fmaf(s0 * s0, x.square.x, s1 * s1 * x.square.y)};
}

/// The sums over the wave of each row's v, row r's in the lanes from
/// r * 32 / rows on; `tail` is a lane's further part of that row.
template <int rows>
__device__ __forceinline__ float RowSums(float (&v)[rows], float tail,
                                         int lane) {
  scatter_level<16, rows>(v, lane);
  scatter_level<8, rows / 2>(v, lane);
  if constexpr (rows == 8)
    scatter_level<4, 2>(v, lane);
  float sum = v[0] + tail;
  if constexpr (rows == 4)
    sum += xor_lane<4>(sum);
  sum += xor_lane<2>(sum);
  sum += xor_lane<1>(sum);
  return sum;
}

/// Bounds of `tokens` caller-quantized rows, written to out[t][row]; each
/// block's best nominee per token goes to its shard (ScreenKernel of the head
/// screens).
template <int tokens, int units>
static __global__ __launch_bounds__(32 * Shape<units>::kWaves) void ScreenKernel(
    const void* __restrict__ sketch, const block_q8_1* __restrict__ input,
    float* __restrict__ out, qwen4exp_screen::Scratch* __restrict__ scratch,
    const Selection* __restrict__ selections,
    const unsigned* __restrict__ mask_words, int rows, int input_stride) {
  constexpr int kWaveRows = Shape<units>::kWaveRows;
  constexpr int kBlockRows = Shape<units>::kWaves * kWaveRows;
  constexpr int kRowLanes = 32 / kWaveRows;
  // Lane l takes unit l of every row, and one of the units past the 32nd,
  // which the lanes of a row (RowSums) share.
  constexpr int kTail = units - 32;
  static_assert(kBlockRows == 32 && (kTail == 0 || kTail == kRowLanes));
  __shared__ Unit staged[tokens * units];
  __shared__ unsigned long long block_best[tokens];
  __shared__ std::uint32_t nominating[tokens], quieted[tokens];
  const View view(sketch, rows, units * kUnit);
  // The block's rows lie in one mask word, read before the weights: loads
  // return in order.
  const int block_row = blockIdx.x * kBlockRows;
  if (threadIdx.x < tokens) {
    const Selection& s = selections[threadIdx.x];
    nominating[threadIdx.x] =
        qwen4exp_screen::AllowedRows(s, mask_words, rows, block_row);
    quieted[threadIdx.x] =
        qwen4exp_screen::QuietRows(s, mask_words, rows, block_row);
    block_best[threadIdx.x] = 0;
  }
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row0 = block_row + wave * kWaveRows;
  // Every load first: 18 bytes per unit. Rows past the head's end read the
  // last ones, and are not written.
  const auto* row_scales = reinterpret_cast<const std::uint16_t*>(view.scales);
  const auto start =
      static_cast<std::size_t>(min(row0, rows - kWaveRows)) * units;
  uint4 codes[kWaveRows], tail_codes;
  std::uint16_t scales[kWaveRows], tail_scales;
#pragma unroll
  for (int r = 0; r < kWaveRows; ++r) {
    codes[r] = view.codes[start + r * units + lane];
    scales[r] = row_scales[start + r * units + lane];
  }
  const int tail_unit = 32 + lane % kRowLanes;
  if constexpr (kTail > 0) {
    const std::size_t at = start + lane / kRowLanes * units + tail_unit;
    tail_codes = view.codes[at];
    tail_scales = row_scales[at];
  }
  const std::uint32_t base = view.header->base;
  for (int i = threadIdx.x; i < tokens * units; i += blockDim.x) {
    staged[i] = PrepareUnit(input + (i / units) * input_stride, view.dither,
                            i % units, units * kUnit);
  }
  __syncthreads();
#pragma unroll 1
  for (int t = 0; t < tokens; ++t) {
    float sums[kWaveRows], squares[kWaveRows];
    const Unit x = staged[t * units + lane];
#pragma unroll
    for (int r = 0; r < kWaveRows; ++r) {
      const Part part = Score(codes[r], scales[r], base, x);
      sums[r] = part.dot;
      squares[r] = part.square;
    }
    Part tail{0.0f, 0.0f};
    if constexpr (kTail > 0)
      tail = Score(tail_codes, tail_scales, base,
                   staged[t * units + tail_unit]);
    const float v = RowSums<kWaveRows>(sums, tail.dot, lane);
    const float c =
        kSlack * sqrtf(RowSums<kWaveRows>(squares, tail.square, lane));
    const int row = row0 + lane / kRowLanes;
    if (lane % kRowLanes == 0 && row < rows) {
      out[static_cast<std::size_t>(t) * rows + row] =
          v + c + kMargin * (fabsf(v) + c);
      if (v == v && (nominating[t] >> (row % 32) & 1u) != 0) {
        const bool quiet = (quieted[t] >> (row % 32) & 1u) != 0;
        atomicMax(&block_best[t],
                  qwen4exp_screen::Nomination(
                      quiet ? v - selections[t].penalty : v, row));
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < tokens && block_best[threadIdx.x] != 0)
    atomicMax(&scratch->best[threadIdx.x]
                            [blockIdx.x % qwen4exp_screen::kShards],
              block_best[threadIdx.x]);
}

/// A head has a sketch for rows of 2048 or 2560 values, in whole waves.
inline bool Supported(int rows, int cols) {
  return (cols == 32 * kUnit && rows % Shape<32>::kWaveRows == 0) ||
         (cols == 40 * kUnit && rows % Shape<40>::kWaveRows == 0);
}

template <int tokens>
void LaunchScreen(const void* sketch, const block_q8_1* x, float* out,
                  qwen4exp_screen::Scratch* scratch, int rows, int cols,
                  const Selection* selections, const unsigned* masks,
                  int input_stride, hipStream_t stream) {
  const auto launch = [&](auto kernel, int waves) {
    kernel<<<(rows + 31) / 32, 32 * waves, 0, stream>>>(
        sketch, x, out, scratch, selections, masks, rows, input_stride);
  };
  if (cols == 32 * kUnit)
    launch(ScreenKernel<tokens, 32>, Shape<32>::kWaves);
  else
    launch(ScreenKernel<tokens, 40>, Shape<40>::kWaves);
}

}  // namespace qwen4exp_sketch
