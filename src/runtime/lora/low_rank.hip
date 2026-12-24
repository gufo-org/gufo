#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "src/runtime/lora/low_rank.hpp"

namespace gufo::hip {
namespace {

// A wide block shortens the serial loop and reduction of a single row, which
// is latency bound in decode: 1024 threads measured 4.8 and 5.8 us per graph
// node for 6144 and 17408 inputs, against 10.1 and 13.8 us with 256.
constexpr unsigned kThreads = 1024;
constexpr unsigned kExpandThreads = 256;

// Four consecutive inputs or factor values, widened to float32.
__device__ inline float4 Load4(const float* x, unsigned i) {
  return reinterpret_cast<const float4*>(x)[i];
}
__device__ inline float4 Load4(const __half* x, unsigned i) {
  const auto* pair = reinterpret_cast<const __half2*>(x) + 2 * i;
  const float2 low = __half22float2(pair[0]);
  const float2 high = __half22float2(pair[1]);
  return {low.x, low.y, high.x, high.y};
}
__device__ inline float Widen(float v) {
  return v;
}
__device__ inline float Widen(__half v) {
  return __half2float(v);
}

// Give each chunk of A its own block even when decoding a single token.
// Mirror LowRankAddKernel's reduction here: factoring it out changes the
// generated code of the single-pass and indexed kernels on gfx1151.
template<typename Input, typename FactorA>
__global__ __launch_bounds__(kThreads) void SplitShrink(
    const Input* __restrict__ x, const FactorA* __restrict__ a,
    float* __restrict__ t, unsigned in, unsigned rank) {
  __shared__ float partial[kLowRankChunk][kThreads];
  const std::size_t row = blockIdx.y;
  const Input* xr = x + row * in;
  const unsigned k0 = blockIdx.x * kLowRankChunk;
  const unsigned tid = threadIdx.x;
  const unsigned in4 = in / 4;
  float s[kLowRankChunk] = {};
  for (unsigned i = tid; i < in4; i += kThreads) {
    const float4 v = Load4(xr, i);
#pragma unroll
    for (unsigned j = 0; j < kLowRankChunk; ++j) {
      if (k0 + j < rank) {
        const float4 w = Load4(a + static_cast<std::size_t>(k0 + j) * in, i);
        s[j] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < kLowRankChunk; ++j) {
    partial[j][tid] = s[j];
  }
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (unsigned j = 0; j < kLowRankChunk; ++j) {
        partial[j][tid] += partial[j][tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid < kLowRankChunk && k0 + tid < rank) {
    t[row * rank + k0 + tid] = partial[tid][0];
  }
}

template<typename FactorB>
__global__ __launch_bounds__(kExpandThreads) void SplitExpand(
    const float* __restrict__ t, const FactorB* __restrict__ b,
    float multiplier, float* __restrict__ y, unsigned out, unsigned pitch,
    unsigned rank) {
  __shared__ float tile[kLowRankMaxRank];
  const std::size_t row = blockIdx.y;
  for (unsigned k = threadIdx.x; k < rank; k += kExpandThreads)
    tile[k] = t[row * rank + k];
  __syncthreads();
  const unsigned o = blockIdx.x * kExpandThreads + threadIdx.x;
  if (o >= out)
    return;
  const FactorB* bo = b + std::size_t{o} * rank;
  float acc = 0.0F;
  // Vectorize the loads, keeping the scalar accumulation order. Other strides
  // (including rank 50) need not align every B row for Load4.
  if (rank % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(b) % (4 * sizeof(FactorB)) == 0) {
    for (unsigned k = 0; k < rank; k += 4) {
      const float4 w = Load4(bo, k / 4);
      acc += w.x * tile[k];
      acc += w.y * tile[k + 1];
      acc += w.z * tile[k + 2];
      acc += w.w * tile[k + 3];
    }
  } else {
    for (unsigned k = 0; k < rank; ++k)
      acc += Widen(bo[k]) * tile[k];
  }
  y[row * pitch + o] += multiplier * acc;
}

// One block per row: t = A * x with a fixed shared-memory tree reduction,
// then y += multiplier * (B * t).
template<bool Indexed, typename Input, typename FactorA, typename FactorB,
         typename Output>
__global__ __launch_bounds__(kThreads) void LowRankAddKernel(
    const Input* __restrict__ x, const FactorA* __restrict__ a,
    const FactorB* __restrict__ b, float multiplier, Output* __restrict__ y,
    unsigned in, unsigned out, unsigned pitch, unsigned rank,
    LowRankRoutes routes) {
  __shared__ float partial[kLowRankChunk][kThreads];
  __shared__ float t[kLowRankMaxRank];
  const unsigned tid = threadIdx.x;
  const unsigned in4 = in / 4;
  const Input* xr = x + static_cast<std::size_t>(blockIdx.x) * in;
  unsigned dest = blockIdx.x;
  float weight = 1.0F;
  if constexpr (Indexed) {
    if (routes.compact_to_pair)
      dest = routes.compact_to_pair[dest];
    // An inactive slot (a router row without a finite probability selects
    // expert -1) keeps its row; the whole block leaves before any barrier.
    if (routes.experts[dest] < 0)
      return;
    const auto expert = static_cast<std::size_t>(routes.experts[dest]);
    a += expert * rank * in;
    b += expert * out * rank;
    if (routes.weights)
      weight = routes.weights[dest];
  }
  for (unsigned k0 = 0; k0 < rank; k0 += kLowRankChunk) {
    float s[kLowRankChunk] = {};
    for (unsigned i = tid; i < in4; i += kThreads) {
      const float4 v = Load4(xr, i);
#pragma unroll
      for (unsigned j = 0; j < kLowRankChunk; ++j) {
        if (k0 + j < rank) {
          const float4 w = Load4(a + static_cast<std::size_t>(k0 + j) * in, i);
          s[j] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
      }
    }
#pragma unroll
    for (unsigned j = 0; j < kLowRankChunk; ++j) {
      partial[j][tid] = s[j];
    }
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (unsigned j = 0; j < kLowRankChunk; ++j) {
          partial[j][tid] += partial[j][tid + stride];
        }
      }
      __syncthreads();
    }
    if (tid < kLowRankChunk && k0 + tid < rank) {
      t[k0 + tid] = partial[tid][0];
    }
    __syncthreads();
  }
  Output* yr = y + static_cast<std::size_t>(dest) * pitch;
  for (std::size_t o = tid; o < out; o += kThreads) {
    const FactorB* bo = b + static_cast<std::size_t>(o) * rank;
    float acc = 0.0F;
    for (unsigned k = 0; k < rank; ++k) {
      acc += Widen(bo[k]) * t[k];
    }
    if constexpr (std::is_same_v<Output, __half>)
      yr[o] = __float2half(__half2float(yr[o]) + weight * (multiplier * acc));
    else if constexpr (Indexed)
      yr[o] += weight * (multiplier * acc);
    else
      yr[o] += multiplier * acc;
  }
}

// One block per output row: the rank vectors of its `group` input rows, each
// with its own expert's factors and the reduction above, then one
// read-modify-write of the row with the sum of their updates in group order.
constexpr unsigned kSumSlots = 2 * kLowRankChunk;
template<typename Input, typename FactorA, typename FactorB>
__global__ __launch_bounds__(kThreads) void LowRankSumKernel(
    const Input* __restrict__ x, const FactorA* __restrict__ a,
    const FactorB* __restrict__ b, float multiplier, float* __restrict__ y,
    unsigned in, unsigned out, unsigned rank, unsigned group,
    const int* __restrict__ experts) {
  __shared__ float partial[kSumSlots][kThreads];
  __shared__ float t[kLowRankMaxGroup * kLowRankMaxRank];
  const unsigned tid = threadIdx.x;
  const unsigned in4 = in / 4;
  const std::size_t first = std::size_t{blockIdx.x} * group;
  // The rank vectors in flight, kSumSlots at a time: `base` is the first one's
  // place in t.
  unsigned base = 0, slots = 0;
  const auto reduce = [&] {
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (unsigned j = 0; j < kSumSlots; ++j) {
          partial[j][tid] += partial[j][tid + stride];
        }
      }
      __syncthreads();
    }
    if (tid < slots)
      t[base + tid] = partial[tid][0];
    __syncthreads();
    base += slots;
    slots = 0;
  };
  for (unsigned r = 0; r < group; ++r) {
    const int expert = experts[first + r];
    const Input* xr = x + (first + r) * in;
    const FactorA* ar = a + std::size_t(max(expert, 0)) * rank * in;
    for (unsigned k0 = 0; k0 < rank; k0 += kLowRankChunk) {
      float s[kLowRankChunk] = {};
      if (expert >= 0) {
        for (unsigned i = tid; i < in4; i += kThreads) {
          const float4 v = Load4(xr, i);
#pragma unroll
          for (unsigned j = 0; j < kLowRankChunk; ++j) {
            if (k0 + j < rank) {
              const float4 w =
                  Load4(ar + static_cast<std::size_t>(k0 + j) * in, i);
              s[j] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
            }
          }
        }
      }
      const unsigned used = min(kLowRankChunk, rank - k0);
      if (slots + used > kSumSlots)
        reduce();
#pragma unroll
      for (unsigned j = 0; j < kLowRankChunk; ++j) {
        if (j < used)
          partial[slots + j][tid] = s[j];
      }
      slots += used;
    }
  }
  reduce();
  float* yr = y + static_cast<std::size_t>(blockIdx.x) * out;
  for (std::size_t o = tid; o < out; o += kThreads) {
    float sum = 0.0F;
    for (unsigned r = 0; r < group; ++r) {
      const int expert = experts[first + r];
      if (expert < 0)
        continue;
      const FactorB* bo = b + (std::size_t(expert) * out + o) * rank;
      for (unsigned k = 0; k < rank; ++k)
        sum += Widen(bo[k]) * t[r * rank + k];
    }
    yr[o] += multiplier * sum;
  }
}

// Matrix work above rank 4: per term, one launch with one block per
// tile of 16 rows, F16 WMMA with float32 accumulation, and no scratch. Per
// row and pass p over 64 ranks:
//   t[k] = sum, in class order, of kTileClasses contiguous K classes, each a
//          chain of 16-wide WMMA steps over half(x) and half A;
//   y[o] += multiplier * 2^-s_p * (chain over the pass's ranks of
//                                  b[o][k] * half(2^s_p t[k]))
// with 2^s_p the power of two that brings the pass's largest |t| into
// [2^14, 2^15). Passes add in order to the widened y[o], which is rounded
// once. Up to rank 64 there is one pass. F16 input is used as is. FP32
// input enters each class's chain scaled the same way by the class's largest
// |x| and leaves it unscaled; elements more than 2^28 below their class's
// largest become half subnormals or zero. A row's bits depend only on its own
// data, not on its tile, its position in the tile or the block size. The class
// count and the order are part of the result.
//
// Domain: finite activations with |x| < 2^64. Larger ones already overflow
// RMSNorm's float32 sum of squares, and the base prefill projections convert
// activations to F16. Beyond it a row's results may be nonfinite; NaN and
// infinity reach the row's outputs and no other row.
constexpr unsigned kTileRows = 16;
constexpr unsigned kTileClasses = 8;
// Ranks per pass; higher ranks loop over passes.
constexpr unsigned kTileRanks = 64;
static_assert(kLowRankMaxRank % kTileRanks == 0);
// Shrink steps whose loads are issued together; four spill on gfx1151.
constexpr unsigned kTileAhead = 2;
// Outputs a wave expands at a time, which changes only speed. gfx1150 has
// 1,024 VGPRs per SIMD against gfx1151's 1,536, so it takes half as many to
// stay under 128 registers in a 1,024-thread block without spilling. For the
// same reason it issues one shrink step at a time above rank 64.
#if defined(__gfx1150__)
constexpr unsigned kTileOutputs = 32;
constexpr unsigned kTileAheadPasses = 1;
#else
constexpr unsigned kTileOutputs = 64;
constexpr unsigned kTileAheadPasses = kTileAhead;
#endif

#if defined(__GFX12__)
using HalfFrag = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
#else
using HalfFrag = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
#endif
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ unsigned Peer(unsigned v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210U, 0xfedcba98U, false,
                                      false);
}

__device__ __forceinline__ unsigned WmmaRow(unsigned l, unsigned hi) {
#if defined(__GFX12__)
  return 8 * hi + l;
#else
  return 2 * l + hi;
#endif
}

// A WMMA operand: on gfx11 lanes l and l ^ 16 hold the same 16 halves; on
// gfx12 each half-wave holds its own 8 halves directly.
__device__ __forceinline__ HalfFrag Operand(uint4 own, unsigned hi) {
#if defined(__GFX12__)
  (void)hi;
  HalfFrag h;
  __builtin_memcpy(&h, &own, sizeof(h));
  return h;
#else
  const uint4 peer{Peer(own.x), Peer(own.y), Peer(own.z), Peer(own.w)};
  union {
    HalfFrag h;
    uint4 u[2];
  } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.h;
#endif
}

__device__ __forceinline__ Float8 WmmaF16(HalfFrag a, HalfFrag b, Float8 c) {
#if defined(__GFX12__)
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

__device__ __forceinline__ uint4 Keep(uint4 v, bool valid) {
  const unsigned m = valid ? ~0U : 0U;
  return {v.x & m, v.y & m, v.z & m, v.w & m};
}

// The exponent shift that brings a magnitude, given by its float32 bits, into
// [2^14, 2^15); zero for zero and nonfinite magnitudes, which pass unscaled.
__device__ __forceinline__ int TileShift(unsigned bits) {
  if (bits == 0 || bits >= 0x7F800000U)
    return 0;
  const int exponent = bits < 0x800000U ? 31 - __clz(bits) - 149
                                        : static_cast<int>(bits >> 23) - 127;
  return 14 - exponent;
}

__device__ __forceinline__ unsigned Magnitude(float v) {
  return __float_as_uint(v) & 0x7FFFFFFFU;
}

// Eight consecutive inputs as halves: copied, or scaled by 2^shift and
// rounded to nearest.
__device__ __forceinline__ uint4 Load8(const __half* p, int) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint4 Load8(const float* p, int shift) {
  const float4 lo = reinterpret_cast<const float4*>(p)[0];
  const float4 hi = reinterpret_cast<const float4*>(p)[1];
  union {
    _Float16 h[8];
    uint4 u;
  } c;
  const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (unsigned i = 0; i < 8; ++i)
    c.h[i] = static_cast<_Float16>(ldexpf(v[i], shift));
  return c.u;
}

// Eight consecutive values of a B row from rank `k` on, zero at and beyond
// `rank`, read `Chunk` halves at a time: 8 needs 16-byte aligned rows
// (rank % 8 == 0), 2 needs 4-byte aligned rows (even rank).
template<unsigned Chunk>
__device__ __forceinline__ uint4 LoadB(const __half* row, unsigned k,
                                       unsigned rank, bool valid) {
  static_assert(Chunk == 1 || Chunk == 2 || Chunk == 8);
  union {
    std::uint16_t h[8];
    std::uint32_t w[4];
    uint4 u;
  } c{};
  if (!valid || k >= rank)
    return c.u;
  const auto* bits = reinterpret_cast<const std::uint16_t*>(row);
  if constexpr (Chunk == 8) {
    c.u = *reinterpret_cast<const uint4*>(bits + k);
  } else if constexpr (Chunk == 2) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      if (k + 2 * i < rank)
        c.w[i] = *reinterpret_cast<const std::uint32_t*>(bits + k + 2 * i);
  } else {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      if (k + i < rank)
        c.h[i] = bits[k + i];
  }
  return c.u;
}

// Requires in % 16 == 0, 16-byte aligned x and a, rank <= Passes *
// kTileRanks and a block of 8 to 32 waves; only the first kTileClasses waves
// shrink. Ranks up to 64 take Passes = 1, which keeps the loops and the LDS
// of the higher ranks out of their code.
template<bool Indexed, unsigned Chunk, unsigned Passes, typename Input,
         typename Output>
__global__ __launch_bounds__(kThreads) void TiledLowRankAdd(
    const Input* __restrict__ x, const __half* __restrict__ a,
    const __half* __restrict__ b, float multiplier, Output* __restrict__ y,
    unsigned rows, unsigned in, unsigned out, unsigned pitch, unsigned rank,
    LowRankRoutes routes) {
  __shared__ float part[kTileClasses][kTileRows][kTileRanks];
  __shared__ _Float16 th[Passes][kTileRows][kTileRanks];
  __shared__ int t_shift[Passes][kTileRows];
  __shared__ int x_shift[kTileClasses][kTileRows];
  const unsigned passes =
      Passes == 1 ? 1 : (rank + kTileRanks - 1) / kTileRanks;
  constexpr unsigned ahead = Passes == 1 ? kTileAhead : kTileAheadPasses;
  const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const unsigned sl = lane % 16, hi = lane / 16, waves = blockDim.x / 32;
  __shared__ int dest[kTileRows];
  __shared__ float weight[kTileRows];
  unsigned row0 = blockIdx.x * kTileRows;
  if constexpr (Indexed) {
    // Padded runs start on tile boundaries. For compact runs, reserve one
    // extra block per expert so even an unaligned run has room for its tail.
    // Invert this prefix sum on device, without packing or reading it back.
    const auto runs = routes.runs;
    const auto first_block = [&](unsigned e) {
      return runs.offsets[e] / kTileRows + (runs.slots ? 0 : e);
    };
    unsigned e = 0, end = runs.experts;
    while (e + 1 < end) {
      const unsigned mid = (e + end) / 2;
      if (first_block(mid) <= blockIdx.x)
        e = mid;
      else
        end = mid;
    }
    row0 = runs.offsets[e] + (blockIdx.x - first_block(e)) * kTileRows;
    rows = runs.offsets[e + 1];
    if (row0 >= rows)
      return;
    a += std::size_t{e} * rank * in;
    b += std::size_t{e} * out * rank;
    if (tid < kTileRows && row0 + tid < rows) {
      const int* map = runs.slots ? runs.slots : routes.compact_to_pair;
      const int pair = map ? map[row0 + tid] : static_cast<int>(row0 + tid);
      const bool active = pair >= 0 && routes.experts[pair] >= 0;
      dest[tid] = active ? pair : -1;
      weight[tid] = active && routes.weights ? routes.weights[pair] : 1.0F;
    }
  }
  const unsigned tile_rows = min(kTileRows, rows - row0);
  const unsigned steps = in / 16;
  // Shrink: the x rows are the WMMA a operand (C rows), A's ranks the b
  // operand (C columns). C[i][j] is in lane j + 16 * (i % 2), element i / 2.
  // Rotating the classes across blocks spreads their concurrent reads.
  const unsigned c = (wave + blockIdx.x) % kTileClasses;
  const unsigned first = c * steps / kTileClasses,
                 end = (c + 1) * steps / kTileClasses;
  bool x_valid = sl < tile_rows;
  unsigned src = row0 + min(sl, tile_rows - 1);
  if constexpr (Indexed) {
    if (routes.runs.slots) {
      const int pair = routes.runs.slots[src];
      x_valid = x_valid && pair >= 0;
      src = max(pair, 0);
    }
  }
  const Input* xr = x + std::size_t{src} * in + 8 * hi;
  int shift = 0;
  if constexpr (std::is_same_v<Input, float>) {
    if (wave < kTileClasses) {
      unsigned top = 0;
      for (unsigned s = first; s < end; ++s) {
        const float4 lo = reinterpret_cast<const float4*>(xr + 16 * s)[0];
        const float4 up = reinterpret_cast<const float4*>(xr + 16 * s)[1];
        top = max(top, max(max(Magnitude(lo.x), Magnitude(lo.y)),
                           max(Magnitude(lo.z), Magnitude(lo.w))));
        top = max(top, max(max(Magnitude(up.x), Magnitude(up.y)),
                           max(Magnitude(up.z), Magnitude(up.w))));
      }
      shift = TileShift(max(top, Peer(top)));
      if (!hi)
        x_shift[c][sl] = shift;
    }
  }
  for (unsigned p = 0; p < passes; ++p) {
    const unsigned k0 = p * kTileRanks, nq = min(4U, (rank - k0 + 15) / 16);
    if (wave < kTileClasses) {
      const __half* ar[4];
      bool a_valid[4];
#pragma unroll
      for (unsigned q = 0; q < 4; ++q) {
        const unsigned k = k0 + 16 * q + sl;
        a_valid[q] = k < rank;
        ar[q] = a + std::size_t{min(k, rank - 1)} * in + 8 * hi;
      }
      Float8 acc[4] = {};
      const auto step = [&](uint4 xo, const uint4(&ao)[4]) {
        const HalfFrag xf = Operand(Keep(xo, x_valid), hi);
#pragma unroll
        for (unsigned q = 0; q < 4; ++q)
          if (q < nq)
            acc[q] = WmmaF16(xf, Operand(Keep(ao[q], a_valid[q]), hi), acc[q]);
      };
      unsigned s = first;
      for (; s + ahead <= end; s += ahead) {
        uint4 xo[ahead], ao[ahead][4];
#pragma unroll
        for (unsigned u = 0; u < ahead; ++u) {
          xo[u] = Load8(xr + 16 * (s + u), shift);
#pragma unroll
          for (unsigned q = 0; q < 4; ++q)
            if (q < nq)
              ao[u][q] = Load8(ar[q] + 16 * (s + u), 0);
        }
#pragma unroll
        for (unsigned u = 0; u < ahead; ++u)
          step(xo[u], ao[u]);
      }
      for (; s < end; ++s) {
        uint4 ao[4];
#pragma unroll
        for (unsigned q = 0; q < 4; ++q)
          if (q < nq)
            ao[q] = Load8(ar[q] + 16 * s, 0);
        step(Load8(xr + 16 * s, shift), ao);
      }
#pragma unroll
      for (unsigned q = 0; q < 4; ++q)
#pragma unroll
        for (unsigned l = 0; l < 8; ++l)
          part[c][WmmaRow(l, hi)][16 * q + sl] = acc[q][l];
    }
    __syncthreads();
    // Sum the classes in order, undoing each class's input scale.
    for (unsigned i = tid; i < kTileRows * kTileRanks; i += blockDim.x) {
      const unsigned r = i / kTileRanks, k = i % kTileRanks;
      float t = 0;
#pragma unroll
      for (unsigned c = 0; c < kTileClasses; ++c) {
        if constexpr (std::is_same_v<Input, float>)
          t += ldexpf(part[c][r][k], -x_shift[c][r]);
        else
          t += part[c][r][k];
      }
      part[0][r][k] = t;
    }
    __syncthreads();
    if (tid < kTileRows) {
      unsigned top = 0;
      for (unsigned k = 0; k < min(rank - k0, kTileRanks); ++k)
        top = max(top, Magnitude(part[0][tid][k]));
      t_shift[p][tid] = TileShift(top);
    }
    __syncthreads();
    // Ranks from `rank` to the next multiple of 16 hold zeros: A is masked.
    for (unsigned i = tid; i < kTileRows * kTileRanks; i += blockDim.x) {
      const unsigned r = i / kTileRanks, k = i % kTileRanks;
      th[p][r][k] = static_cast<_Float16>(ldexpf(part[0][r][k], t_shift[p][r]));
    }
    __syncthreads();
  }
  // Expand: the scaled t rows are the a operand, B's outputs the b operand,
  // kTileOutputs per wave at a time.
  constexpr unsigned kQ = kTileOutputs / 16;
  for (unsigned g = wave; g < 1 + (out - 1) / kTileOutputs; g += waves) {
    const unsigned o0 = kTileOutputs * g;
    const __half* br[kQ];
    bool b_valid[kQ];
#pragma unroll
    for (unsigned q = 0; q < kQ; ++q) {
      const unsigned o = o0 + 16 * q + sl;
      b_valid[q] = o < out;
      br[q] = b + std::size_t{min(o, out - 1)} * rank;
    }
    // Each pass's term adds to the widened output in pass order; the output
    // is rounded once.
    float sum[8][kQ];
#pragma unroll
    for (unsigned l = 0; l < 8; ++l) {
      const unsigned r = min(WmmaRow(l, hi), tile_rows - 1);
      const unsigned pair = Indexed ? dest[r] : row0 + r;
#pragma unroll
      for (unsigned q = 0; q < kQ; ++q)
        sum[l][q] = Indexed && dest[r] < 0
                        ? 0.0F
                        : Widen(y[std::size_t{pair} * pitch +
                                  min(o0 + 16 * q + sl, out - 1)]);
    }
    for (unsigned p = 0; p < passes; ++p) {
      const unsigned k0 = p * kTileRanks, nq = min(4U, (rank - k0 + 15) / 16);
      Float8 acc[kQ] = {};
#pragma unroll
      for (unsigned s = 0; s < 4; ++s) {
        if (s < nq) {
          HalfFrag tf;
#if defined(__GFX12__)
          __builtin_memcpy(&tf, &th[p][sl][16 * s + 8 * hi], sizeof(tf));
#else
          __builtin_memcpy(&tf, &th[p][sl][16 * s], sizeof(tf));
#endif
          uint4 bo[kQ];
#pragma unroll
          for (unsigned q = 0; q < kQ; ++q)
            bo[q] = LoadB<Chunk>(br[q], k0 + 16 * s + 8 * hi, rank, b_valid[q]);
#pragma unroll
          for (unsigned q = 0; q < kQ; ++q)
            acc[q] = WmmaF16(tf, Operand(bo[q], hi), acc[q]);
        }
      }
#pragma unroll
      for (unsigned l = 0; l < 8; ++l) {
        const unsigned r = WmmaRow(l, hi);
#pragma unroll
        for (unsigned q = 0; q < kQ; ++q) {
          float delta = ldexpf(multiplier * acc[q][l], -t_shift[p][r]);
          // Rows past a short run's tail hold no weight; their sums are
          // never stored.
          if constexpr (Indexed)
            delta *= weight[min(r, tile_rows - 1)];
          sum[l][q] += delta;
        }
      }
    }
#pragma unroll
    for (unsigned l = 0; l < 8; ++l) {
      const unsigned r = WmmaRow(l, hi);
      if (r < tile_rows && (!Indexed || dest[r] >= 0)) {
        const unsigned pair = Indexed ? dest[r] : row0 + r;
        Output* yr = y + std::size_t{pair} * pitch + o0;
#pragma unroll
        for (unsigned q = 0; q < kQ; ++q)
          if (b_valid[q])
            yr[16 * q + sl] = static_cast<Output>(sum[l][q]);
      }
    }
  }
}

// At rank 16 and 2,048 rows on gfx1151, 256 vs 1,024 threads took 62 vs
// 74 us on Flash-Next shared down (F16 input), 385 vs 322 on its wider mixer.
constexpr std::uint32_t kTileNarrow = 2048;
// Wide FP32 input also needs conversion. At 2,048 rows Flash-Next mixer
// rank 8 took 619 vs 465 us untiled. Most wide sites won from rank 16.
// Qwen4 mixer (4,096 inputs) at rank 16 was 21% slower (444 -> 536 us)
// at 2,048 rows but 26% faster at 128. Routing must be batch-independent.
constexpr std::uint32_t kTileWideFp32Rank = 16;
// Multipliers the tile takes. A multiplier is alpha / rank times the request
// scale, normally near 1; the window also spans the 1e-20 that benchmarks use
// to hold the text fixed. Within it the product with the expand's scaled sum
// (below 2^38) cannot overflow before the final shift.
// Outside it, and for any other shape the tile does not take, the original
// kernel runs: a host-side choice per term, so batch invariance holds.
constexpr float kTileMinMultiplier = 0x1p-80F, kTileMaxMultiplier = 0x1p24F;

// The block size changes only speed.
unsigned TileThreads(std::uint32_t in, std::uint32_t requested) {
  if (requested == 0)
    return in <= kTileNarrow ? 256 : kThreads;
  if (requested != 256 && requested != 512 && requested != kThreads)
    throw std::invalid_argument(
        "a low-rank tile takes 256, 512 or 1024 threads");
  return requested;
}

bool Aligned16(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}

// The kernels' shared rank vectors hold kLowRankMaxRank values, and they
// read `x` and `a` in groups of four.
void CheckShape(std::uint32_t in, std::uint32_t rank) {
  if (rank == 0 || rank > kLowRankMaxRank || in % 4 != 0)
    throw std::invalid_argument(
        "LaunchLowRankAdd requires 1 <= rank <= 512 and inputs a multiple of "
        "4");
}

// Calls `launch` with the typed storage of both factors.
template<typename Launch>
void WithFactors(LowRankFactor a, LowRankFactor b, Launch&& launch) {
  if (!a.half == !a.single || !b.half == !b.single)
    throw std::invalid_argument(
        "a low-rank factor needs exactly one of half and float32 storage");
  if (a.half && b.half)
    launch(a.half, b.half);
  else if (a.half)
    launch(a.half, b.single);
  else if (b.half)
    launch(a.single, b.half);
  else
    launch(a.single, b.single);
}

template<bool Indexed = false, typename Input, typename Output>
void Launch(const Input* x, LowRankFactor a, LowRankFactor b, float multiplier,
            Output* y, std::uint32_t rows, std::uint32_t in, std::uint32_t out,
            std::uint32_t rank, LowRankRegime regime, std::span<float> scratch,
            hipStream_t stream, std::uint32_t tile_threads,
            std::uint32_t y_pitch, LowRankRoutes routes = {}) {
  CheckShape(in, rank);
  if (y_pitch != 0 && y_pitch < out)
    throw std::invalid_argument(
        "a low-rank output pitch must be 0 or at least the output count");
  const unsigned pitch = y_pitch ? y_pitch : out;
  const unsigned threads = TileThreads(in, tile_threads);
  WithFactors(a, b, [&](const auto* fa, const auto* fb) {
    if (!rows || !out)
      return;
    using FactorA = std::remove_cvref_t<decltype(*fa)>;
    using FactorB = std::remove_cvref_t<decltype(*fb)>;
    if constexpr (std::is_same_v<FactorA, __half> &&
                  std::is_same_v<FactorB, __half>) {
      const bool pays = std::is_same_v<Input, __half> || in <= kTileNarrow ||
                        rank >= kTileWideFp32Rank;
      const float scale = std::abs(multiplier);
      if (regime == LowRankRegime::Matrix &&
          (!Indexed || routes.runs.offsets) && TileShape(in, rank) && pays &&
          scale >= kTileMinMultiplier && scale <= kTileMaxMultiplier &&
          Aligned16(x) && Aligned16(fa)) {
        const unsigned tiles =
            1 + (rows - 1) / kTileRows + (Indexed ? routes.runs.experts : 0);
        const auto b_at = reinterpret_cast<std::uintptr_t>(fb);
        const auto tile = [&]<unsigned Passes>() {
          if (rank % 8 == 0 && b_at % 16 == 0)
            TiledLowRankAdd<Indexed, 8, Passes><<<tiles, threads, 0, stream>>>(
                x, fa, fb, multiplier, y, rows, in, out, pitch, rank, routes);
          else if (rank % 2 == 0 && b_at % 4 == 0)
            TiledLowRankAdd<Indexed, 2, Passes><<<tiles, threads, 0, stream>>>(
                x, fa, fb, multiplier, y, rows, in, out, pitch, rank, routes);
          else
            TiledLowRankAdd<Indexed, 1, Passes><<<tiles, threads, 0, stream>>>(
                x, fa, fb, multiplier, y, rows, in, out, pitch, rank, routes);
        };
        if (rank <= kTileRanks)
          tile.template operator()<1>();
        else
          tile.template operator()<kLowRankMaxRank / kTileRanks>();
        return;
      }
    }
    if constexpr (Indexed) {
      LowRankAddKernel<true><<<rows, kThreads, 0, stream>>>(
          x, fa, fb, multiplier, y, in, out, pitch, rank, routes);
    } else if (regime == LowRankRegime::SmallRows && rank > kLowRankChunk) {
      if (scratch.size() < std::size_t{rows} * rank)
        throw std::invalid_argument("insufficient low-rank scratch");
      const dim3 shrink(1 + (rank - 1) / kLowRankChunk, rows);
      const dim3 expand(1 + (out - 1) / kExpandThreads, rows);
      SplitShrink<<<shrink, kThreads, 0, stream>>>(x, fa, scratch.data(), in,
                                                   rank);
      SplitExpand<<<expand, kExpandThreads, 0, stream>>>(
          scratch.data(), fb, multiplier, y, out, pitch, rank);
    } else {
      LowRankAddKernel<false><<<rows, kThreads, 0, stream>>>(
          x, fa, fb, multiplier, y, in, out, pitch, rank, LowRankRoutes{});
    }
  });
}

__global__ void CheckLogits(const float* logits, std::uint32_t* tokens,
                            std::size_t vocab) {
  const std::size_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < vocab && !isfinite(logits[blockIdx.y * vocab + col]))
    atomicExch(tokens + blockIdx.y, UINT32_MAX);
}

template<typename FactorA, typename FactorB>
__global__ void EmbedUpdate(const int* ids, const FactorA* a, const FactorB* b,
                            float multiplier, float* y, unsigned out,
                            unsigned rank) {
  const unsigned o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out)
    return;
  const FactorA* ar = a + static_cast<std::size_t>(ids[blockIdx.y]) * rank;
  const FactorB* br = b + static_cast<std::size_t>(o) * rank;
  float delta = 0;
  for (unsigned k = 0; k < rank; ++k)
    delta += Widen(ar[k]) * Widen(br[k]);
  y[static_cast<std::size_t>(blockIdx.y) * out + o] += multiplier * delta;
}

}  // namespace

void LaunchLowRankAdd(const float* x, LowRankFactor a, LowRankFactor b,
                      float multiplier, float* y, std::uint32_t rows,
                      std::uint32_t in, std::uint32_t out, std::uint32_t rank,
                      LowRankRegime regime, std::span<float> scratch,
                      hipStream_t stream, std::uint32_t tile_threads,
                      std::uint32_t y_pitch) {
  Launch(x, a, b, multiplier, y, rows, in, out, rank, regime, scratch, stream,
         tile_threads, y_pitch);
}

void LaunchLowRankAddFp16(const void* x, LowRankFactor a, LowRankFactor b,
                          float multiplier, float* y, std::uint32_t rows,
                          std::uint32_t in, std::uint32_t out,
                          std::uint32_t rank, LowRankRegime regime,
                          std::span<float> scratch, hipStream_t stream,
                          std::uint32_t tile_threads, std::uint32_t y_pitch) {
  Launch(static_cast<const __half*>(x), a, b, multiplier, y, rows, in, out,
         rank, regime, scratch, stream, tile_threads, y_pitch);
}

void LaunchIndexedLowRankAdd(const float* x, LowRankFactor a, LowRankFactor b,
                             float multiplier, float* y, std::uint32_t rows,
                             std::uint32_t in, std::uint32_t out,
                             std::uint32_t rank, LowRankRoutes routes,
                             hipStream_t stream) {
  Launch<true>(x, a, b, multiplier, y, rows, in, out, rank, routes.regime, {},
               stream, 0, 0, routes);
}
void LaunchIndexedLowRankAddFp16(const void* x, LowRankFactor a,
                                 LowRankFactor b, float multiplier, void* y,
                                 std::uint32_t rows, std::uint32_t in,
                                 std::uint32_t out, std::uint32_t rank,
                                 LowRankRoutes routes, hipStream_t stream) {
  Launch<true>(static_cast<const __half*>(x), a, b, multiplier,
               static_cast<__half*>(y), rows, in, out, rank, routes.regime, {},
               stream, 0, 0, routes);
}

void LaunchLowRankSum(const void* x, bool x_half, LowRankFactor a,
                      LowRankFactor b, float multiplier, float* y,
                      std::uint32_t rows, std::uint32_t group, std::uint32_t in,
                      std::uint32_t out, std::uint32_t rank, const int* experts,
                      hipStream_t stream) {
  CheckShape(in, rank);
  if (group == 0 || group > kLowRankMaxGroup)
    throw std::invalid_argument("a low-rank sum takes 1 to 8 rows per output");
  WithFactors(a, b, [&](const auto* fa, const auto* fb) {
    if (!rows || !out)
      return;
    if (x_half)
      LowRankSumKernel<<<rows, kThreads, 0, stream>>>(
          static_cast<const __half*>(x), fa, fb, multiplier, y, in, out, rank,
          group, experts);
    else
      LowRankSumKernel<<<rows, kThreads, 0, stream>>>(
          static_cast<const float*>(x), fa, fb, multiplier, y, in, out, rank,
          group, experts);
  });
}

void CheckLoraLogits(const float* logits, std::uint32_t* tokens,
                     std::size_t rows, std::size_t vocab, hipStream_t stream) {
  CheckLogits<<<dim3(static_cast<unsigned>((vocab + 255) / 256),
                     static_cast<unsigned>(rows)),
                256, 0, stream>>>(logits, tokens, vocab);
}

void LaunchEmbeddingLowRankAdd(const int* ids, LowRankFactor a, LowRankFactor b,
                               float multiplier, float* y, std::uint32_t rows,
                               std::uint32_t out, std::uint32_t rank,
                               hipStream_t stream) {
  WithFactors(a, b, [&](const auto* fa, const auto* fb) {
    if (rows)
      EmbedUpdate<<<dim3(1 + (out - 1) / 256, rows), 256, 0, stream>>>(
          ids, fa, fb, multiplier, y, out, rank);
  });
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
