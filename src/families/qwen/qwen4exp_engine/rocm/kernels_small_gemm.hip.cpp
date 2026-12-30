#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp decode-width projections (one to eight token rows) over F32, F16
// and BF16 weights. Aligned F16 projections with m >= 512 and k a multiple of
// 2048 use a 256-thread (8-wave) wave-per-token cooperative 4 KB LDS fast path
// for n = 1..8 while preserving SmallGemmRow<kWhole=true>'s exact FMA order
// and keeping the wave-per-row kernels for all other formats, shapes, and
// grouped n > 8 passes. They follow the operator formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;

template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false, unsigned kWideSteps = 0>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  SmallGemmRow<type, tokens, kWhole, kWideSteps>(w, x, out, m, k, row, lane);
}

/// SmallGemmKernel<type, tokens, true, true> with kRowsPerWave weight rows per
/// wave: each loaded input element feeds every row's product, and each
/// output keeps SmallGemmRow<kWhole>'s FMA chain (lane * 4 + step * 128,
/// element order) and wave sum. m is a multiple of kRowsPerWave.
template<WeightType type, unsigned tokens, unsigned kRowsPerWave>
__global__ void SmallGemmRowsKernel(const void* w, const float* x, float* out,
                                    std::uint32_t m, std::uint32_t k) {
  static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
  x += std::size_t{blockIdx.y} * tokens * k;
  out += std::size_t{blockIdx.y} * tokens * m;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row0 =
      (blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize) *
      kRowsPerWave;
  if (row0 >= m)
    return;
  const auto* wrow = static_cast<const std::uint8_t*>(w) +
                     std::size_t{RowBytes(type, k)} * row0;
  const std::size_t row_bytes = RowBytes(type, k);
  float acc[kRowsPerWave][tokens] = {};
  // One step's loads at a time: eight rows already keep enough in flight.
  constexpr unsigned kSteps = 1;
  constexpr std::uint32_t stride = 32 * 4;
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][kRowsPerWave][4];
    float4 xv[kSteps][tokens];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
#pragma unroll
      for (unsigned r = 0; r < kRowsPerWave; ++r) {
        const ushort4 h4 = reinterpret_cast<const ushort4*>(
            static_cast<const void*>(wrow + r * row_bytes))[i0 / 4];
        if constexpr (type == WeightType::kBF16) {
          wv[st][r][0] = Bf16ToF32(h4.x);
          wv[st][r][1] = Bf16ToF32(h4.y);
          wv[st][r][2] = Bf16ToF32(h4.z);
          wv[st][r][3] = Bf16ToF32(h4.w);
        } else {
          wv[st][r][0] = __half2float(__ushort_as_half(h4.x));
          wv[st][r][1] = __half2float(__ushort_as_half(h4.y));
          wv[st][r][2] = __half2float(__ushort_as_half(h4.z));
          wv[st][r][3] = __half2float(__ushort_as_half(h4.w));
        }
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j)
        xv[st][j] = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(j) * k)[i0 / 4];
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float e[4] = {xv[st][j].x, xv[st][j].y, xv[st][j].z, xv[st][j].w};
#pragma unroll
        for (unsigned r = 0; r < kRowsPerWave; ++r) {
          float a = acc[r][j];
#pragma unroll
          for (unsigned q = 0; q < 4; ++q)
            a = __builtin_fmaf(wv[st][r][q], e[q], a);
          acc[r][j] = Materialize(a);
        }
      }
    }
  }
#pragma unroll
  for (unsigned r = 0; r < kRowsPerWave; ++r) {
#pragma unroll
    for (unsigned j = 0; j < tokens; ++j) {
      const float total = WaveSum(acc[r][j]);
      if (lane == 0)
        out[static_cast<std::size_t>(j) * m + row0 + r] = total;
    }
  }
}

/// Two projections of one input in one launch (the shared expert's gate and
/// up rows): waves of the first m_a rows run SmallGemmKernel's row for `a`,
/// the others for `b`, so each output is the same as its own launch.
template<WeightType type, unsigned tokens, bool kWhole>
__global__ void SmallGemmPairKernel(const void* a, const void* b,
                                    const float* x, float* out_a, float* out_b,
                                    std::uint32_t m_a, std::uint32_t m_b,
                                    std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row < m_a) {
    SmallGemmRow<type, tokens, kWhole>(a, x, out_a, m_a, k, row, lane);
  } else if (row - m_a < m_b) {
    SmallGemmRow<type, tokens, kWhole>(b, x, out_b, m_b, k, row - m_a, lane);
  }
}

// Selective cooperative F16 fast path for decode/verify widths n = 1..8 when
// m >= 512 and k % 2048 == 0 (16-byte aligned). Each 256-thread (8-wave) block
// owns one weight row: all 256 threads stream a 2048-half (4 KB) chunk via
// uint4 loads into LDS, then wave `tok` (0..tokens-1) computes token `tok` in
// SmallGemmRow<kWhole=true>'s exact lane*4 + step*128 FMA order with constant
// per-wave register pressure across n = 1..8.
constexpr unsigned kCoopThreads = 256;
constexpr unsigned kCoopChunkK = 2048;

template<unsigned tokens>
__device__ __forceinline__ void SmallGemmCoopF16Row(
    const void* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t m, std::uint32_t k,
    std::uint32_t row, uint4 (&w_lds)[kCoopChunkK / 8]) {
  // CMakeLists.txt enforces RDNA 3.5 (gfx1150/gfx1151, Wave32); trap if ever
  // compiled for a different wavefront width.
#if defined(__HIP_DEVICE_COMPILE__)
  if (warpSize != 32) {
    __builtin_trap();
  }
#endif
  constexpr unsigned kSteps = kCoopChunkK / 128;  // 16 steps of 128 elements
  constexpr unsigned kBurst = 8;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t tok = tid >> 5;
  const bool active = tok < tokens;
  const auto* xj =
      active ? reinterpret_cast<const float4*>(x + std::size_t{tok} * k)
             : nullptr;
  const auto* wbase = static_cast<const __half*>(w) + std::size_t{row} * k;

  float acc = 0.0f;
  for (std::uint32_t k0 = 0; k0 < k; k0 += kCoopChunkK) {
    const auto* wrow = reinterpret_cast<const uint4*>(wbase + k0);
    w_lds[tid] = wrow[tid];
    __syncthreads();
    if (active) {
      const auto* my_w = reinterpret_cast<const uint2*>(w_lds);
      float a = acc;
#pragma unroll
      for (unsigned sb = 0; sb < kSteps; sb += kBurst) {
        float4 xv[kBurst];
#pragma unroll
        for (unsigned b = 0; b < kBurst; ++b) {
          xv[b] = xj[(k0 >> 2) + (sb + b) * 32 + lane];
        }
#pragma unroll
        for (unsigned b = 0; b < kBurst; ++b) {
          const uint2 wr = my_w[(sb + b) * 32 + lane];
          const float2 lo = __half22float2(__builtin_bit_cast(__half2, wr.x));
          const float2 hi = __half22float2(__builtin_bit_cast(__half2, wr.y));
          a = __builtin_fmaf(lo.x, xv[b].x, a);
          a = __builtin_fmaf(lo.y, xv[b].y, a);
          a = __builtin_fmaf(hi.x, xv[b].z, a);
          a = __builtin_fmaf(hi.y, xv[b].w, a);
          a = Materialize(a);
        }
      }
      acc = a;
    }
    if (k0 + kCoopChunkK < k) {
      __syncthreads();
    }
  }
  if (active) {
    const float total = WaveSum(acc);
    if (lane == 0) {
      out[std::size_t{tok} * m + row] = total;
    }
  }
}

template<unsigned tokens>
__launch_bounds__(kCoopThreads) __global__
    void SmallGemmCoopF16Kernel(const void* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ out, std::uint32_t m,
                                std::uint32_t k) {
  const std::uint32_t row = blockIdx.x;
  if (row >= m) {
    return;
  }
  __shared__ uint4 w_lds[kCoopChunkK / 8];
  SmallGemmCoopF16Row<tokens>(w, x, out, m, k, row, w_lds);
}

template<unsigned tokens>
__launch_bounds__(kCoopThreads) __global__
    void SmallGemmCoopF16PairKernel(const void* __restrict__ a,
                                    const void* __restrict__ b,
                                    const float* __restrict__ x,
                                    float* __restrict__ out_a,
                                    float* __restrict__ out_b,
                                    std::uint32_t m_a, std::uint32_t m_b,
                                    std::uint32_t k) {
  __shared__ uint4 w_lds[kCoopChunkK / 8];
  const std::uint32_t row = blockIdx.x;
  if (row < m_a) {
    SmallGemmCoopF16Row<tokens>(a, x, out_a, m_a, k, row, w_lds);
  } else if (row - m_a < m_b) {
    SmallGemmCoopF16Row<tokens>(b, x, out_b, m_b, k, row - m_a, w_lds);
  }
}

// Compressed BF16 projections (DeviceTensor::c12; layout in kernels.hpp).
// A row's 2048-weight chunk is decoded to the F16 values HalfProjection
// uploads (the BF16 value rounded to nearest-even) into a 4 KB LDS row, which
// wave t multiplies with token t in SmallGemmCoopF16Row's FMA order, so each
// output equals the F16 path's.
constexpr unsigned kC12Threads = 256;
constexpr unsigned kC12Rows = 4;

/// Two decoded weights (one word of C12Decode8) as floats, exactly.
template<bool kBf16>
__device__ __forceinline__ float2 C12Widen(std::uint32_t w) {
  if constexpr (kBf16) {
    return make_float2(__builtin_bit_cast(float, w << 16),
                       __builtin_bit_cast(float, w & 0xffff0000u));
  }
  return __half22float2(__builtin_bit_cast(__half2, w));
}

/// Words of a 12.25-bit copy. A pass of more rows than a launch takes reads the
/// copy once per launch: all but the last leave it in the last-level cache.
template<bool kAgain, typename T>
__device__ __forceinline__ T LoadCopy(const T* p) {
  if constexpr (kAgain)
    return *p;
  else
    return LoadOnce(p);
}

/// Rows [0, m_a) of `a` then [0, m_b) of `b` (b may be empty), kC12Rows
/// rows per 256-thread block. Wave t keeps token t's activation chunk in
/// registers across the block's rows; all threads decode one row's chunk at a
/// time (eight weights each), loading the next row's bytes meanwhile. kBf16:
/// BF16 copies, in SmallGemmRow<kWhole>'s BF16 products. kAgain: the next
/// launch reads the same rows (LoadCopy).
template<unsigned tokens, bool kBf16, bool kAgain>
__launch_bounds__(kC12Threads) __global__ void SmallGemmC12Kernel(
    const std::uint8_t* __restrict__ a, const uint4* __restrict__ side_a,
    const std::uint8_t* __restrict__ b, const uint4* __restrict__ side_b,
    const float* __restrict__ x, float* __restrict__ out_a,
    float* __restrict__ out_b, std::uint32_t m_a, std::uint32_t m_b,
    std::uint32_t k, std::uint32_t n_live, StepMark mark) {
  MarkStart(mark);
  // Past eight tokens wave t also takes token t + 8 (n_live of them): every
  // block decodes its rows once for up to sixteen tokens.
  constexpr unsigned kWaves = kC12Threads / 32;
  constexpr unsigned kPerWave = (tokens + kWaves - 1) / kWaves;
  static_assert(kPerWave <= 2);
#if defined(__HIP_DEVICE_COMPILE__)
  if (warpSize != 32) {
    __builtin_trap();
  }
#endif
  __shared__ uint4 w_lds[2][kCoopChunkK / 8];
  constexpr unsigned kSteps = kCoopChunkK / 128;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t tok = tid >> 5;
  const std::uint32_t live = kPerWave == 1 ? tokens : n_live;
  bool active_h[kPerWave];
#pragma unroll
  for (unsigned h = 0; h < kPerWave; ++h)
    active_h[h] = tok + h * kWaves < live;
  const std::uint32_t m = m_a + m_b;
  const std::uint32_t row0 = blockIdx.x * kC12Rows;
  const std::uint32_t rows = min(kC12Rows, m - row0);
  const std::size_t row_bytes = std::size_t{k} / 32 * kC12BlockBytes;
  const auto chunk = [&](std::uint32_t r, std::uint32_t k0) {
    const std::uint32_t row = row0 + r;
    const std::uint8_t* base = row < m_a
                                   ? a + std::size_t{row} * row_bytes
                                   : b + std::size_t{row - m_a} * row_bytes;
    return base + std::size_t{k0} / 32 * kC12BlockBytes;
  };
  float acc[kPerWave][kC12Rows];
#pragma unroll
  for (unsigned h = 0; h < kPerWave; ++h)
#pragma unroll
    for (unsigned r = 0; r < kC12Rows; ++r) {
      acc[h][r] = 0.0f;
    }
  for (std::uint32_t k0 = 0; k0 < k; k0 += kCoopChunkK) {
    float4 xr[kPerWave][kSteps];
#pragma unroll
    for (unsigned h = 0; h < kPerWave; ++h) {
      if (active_h[h]) {
        const auto* xj = reinterpret_cast<const float4*>(
            x + std::size_t{tok + h * kWaves} * k);
#pragma unroll
        for (unsigned s = 0; s < kSteps; ++s) {
          xr[h][s] = xj[(k0 >> 2) + s * 32 + lane];
        }
      }
    }
    // Every row's bytes are requested before the first is decoded: with
    // eight tokens the products of a row outlast one row's load.
    uint2 mv[kC12Rows];
    std::uint32_t nv[kC12Rows];
    std::uint32_t h[kC12Rows];
    std::uint32_t idx[kC12Rows];
#pragma unroll
    for (unsigned r = 0; r < kC12Rows; ++r) {
      if (r < rows) {
        const std::uint8_t* cb = chunk(r, k0);
        mv[r] = LoadCopy<kAgain>(reinterpret_cast<const uint2*>(cb + 8 * tid));
        nv[r] = LoadCopy<kAgain>(
            reinterpret_cast<const std::uint32_t*>(cb + kCoopChunkK + 4 * tid));
        h[r] = cb[kCoopChunkK * 3 / 2 + (tid >> 2)];
        // An escaped block's index, in its first four code bytes.
        idx[r] = *reinterpret_cast<const std::uint32_t*>(cb + 32 * (tid >> 2));
      }
    }
#pragma unroll
    for (unsigned r = 0; r < kC12Rows; ++r) {
      if (r < rows) {
        uint4 d;
        if (h[r] == 0) [[unlikely]] {
          d = (row0 + r < m_a ? side_a : side_b)[idx[r] * 4 + (tid & 3)];
        } else {
          d = C12Decode8<kBf16>(mv[r].x, mv[r].y, nv[r], h[r]);
        }
        w_lds[r & 1][tid] = d;
        __syncthreads();
        if (active_h[0]) {
          // The row's widened weights serve both of the wave's tokens.
          const auto* my_w = reinterpret_cast<const uint2*>(w_lds[r & 1]);
#pragma unroll
          for (unsigned s = 0; s < kSteps; ++s) {
            const uint2 wr = my_w[s * 32 + lane];
            const float2 lo = C12Widen<kBf16>(wr.x);
            const float2 hi = C12Widen<kBf16>(wr.y);
#pragma unroll
            for (unsigned h = 0; h < kPerWave; ++h) {
              if (h == 0 || active_h[h]) {
                float acc_r = acc[h][r];
                acc_r = __builtin_fmaf(lo.x, xr[h][s].x, acc_r);
                acc_r = __builtin_fmaf(lo.y, xr[h][s].y, acc_r);
                acc_r = __builtin_fmaf(hi.x, xr[h][s].z, acc_r);
                acc_r = __builtin_fmaf(hi.y, xr[h][s].w, acc_r);
                acc[h][r] = Materialize(acc_r);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned h = 0; h < kPerWave; ++h) {
    if (!active_h[h])
      continue;
    const std::size_t t = tok + h * kWaves;
#pragma unroll
    for (unsigned r = 0; r < kC12Rows; ++r) {
      if (r < rows) {
        const float total = WaveSum(acc[h][r]);
        const std::uint32_t row = row0 + r;
        if (lane == 0) {
          if (row < m_a) {
            out_a[t * m_a + row] = total;
          } else {
            out_b[t * m_b + (row - m_a)] = total;
          }
        }
      }
    }
  }
}

template<unsigned tokens>
void LaunchSmallGemmC12(const C12Weights& a, const C12Weights& b,
                        const float* x, float* out_a, float* out_b,
                        std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k,
                        hipStream_t stream, StepMark mark, bool again,
                        std::uint32_t n_live = tokens) {
  const dim3 grid((m_a + m_b + kC12Rows - 1) / kC12Rows);
  const auto* rows_a = static_cast<const std::uint8_t*>(a.rows);
  const auto* rows_b = static_cast<const std::uint8_t*>(b.rows);
  const auto* side_a = static_cast<const uint4*>(a.side);
  const auto* side_b = static_cast<const uint4*>(b.side);
  const auto launch = [&]<bool kBf16, bool kAgain>() {
    hipLaunchKernelGGL((SmallGemmC12Kernel<tokens, kBf16, kAgain>), grid,
                       dim3(kC12Threads), 0, stream, rows_a, side_a, rows_b,
                       side_b, x, out_a, out_b, m_a, m_b, k, n_live, mark);
  };
  // Only a full group of rows has another one behind it.
  if constexpr (tokens % kDecodeRows == 0) {
    if (again) {
      if (a.bf16)
        launch.template operator()<true, true>();
      else
        launch.template operator()<false, true>();
      return;
    }
  }
  if (a.bf16)
    launch.template operator()<true, false>();
  else
    launch.template operator()<false, false>();
}

/// A copy of one narrow chunk (kC12NarrowK, kC12MixerK): K / 8 threads decode
/// each of a block's rows at once, then wave t multiplies them all with token t
/// in SmallGemmRow<kWhole>'s order. kSwiglu forms the input from gate and up.
template<unsigned tokens, bool kSwiglu, unsigned kK, bool kBf16,
         bool kAgain = false>
__launch_bounds__(kC12Threads) __global__
    void SmallGemmC12NarrowKernel(const std::uint8_t* __restrict__ w,
                                  const uint4* __restrict__ side,
                                  const float* __restrict__ x,
                                  const float* __restrict__ up,
                                  float* __restrict__ out, std::uint32_t m) {
  static_assert(tokens <= kC12Threads / 32);
  constexpr unsigned kSteps = kK / 128;
  constexpr unsigned kRows = kC12Threads * 8 / kK;
  constexpr std::size_t kRowBytes = kK / 32 * kC12BlockBytes;
  __shared__ uint4 w_lds[kRows][kK / 8];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t tok = tid >> 5;
  const std::uint32_t row0 = blockIdx.x * kRows;
  const std::uint32_t dr = tid / (kK / 8);
  const std::uint32_t u = tid % (kK / 8);
  if (row0 + dr < m) {
    const std::uint8_t* cb = w + std::size_t{row0 + dr} * kRowBytes;
    const uint2 mv =
        LoadCopy<kAgain>(reinterpret_cast<const uint2*>(cb + 8 * u));
    const std::uint32_t nv = LoadCopy<kAgain>(
        reinterpret_cast<const std::uint32_t*>(cb + kK + 4 * u));
    const std::uint32_t h = cb[kK * 3 / 2 + (u >> 2)];
    uint4 d;
    if (h == 0) [[unlikely]] {
      const std::uint32_t idx =
          *reinterpret_cast<const std::uint32_t*>(cb + 32 * (u >> 2));
      d = side[idx * 4 + (u & 3)];
    } else {
      d = C12Decode8<kBf16>(mv.x, mv.y, nv, h);
    }
    w_lds[dr][u] = d;
  }
  const bool active = tok < tokens;
  float4 xr[kSteps];
#pragma unroll
  for (unsigned s = 0; s < kSteps && active; ++s) {
    const std::size_t i = std::size_t{tok} * kK / 4 + s * 32 + lane;
    const float4 g = reinterpret_cast<const float4*>(x)[i];
    if constexpr (kSwiglu) {
      // Swiglu's gate[i] = SiluF(gate[i]) * up[i], each value as stored.
      const float4 v = reinterpret_cast<const float4*>(up)[i];
      xr[s] = make_float4(
          Materialize(SiluF(g.x) * v.x), Materialize(SiluF(g.y) * v.y),
          Materialize(SiluF(g.z) * v.z), Materialize(SiluF(g.w) * v.w));
    } else {
      xr[s] = g;
    }
  }
  __syncthreads();
  if (!active) {
    return;
  }
#pragma unroll
  for (unsigned r = 0; r < kRows; ++r) {
    if (row0 + r >= m) {
      break;
    }
    const auto* my_w = reinterpret_cast<const uint2*>(w_lds[r]);
    float acc = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < kSteps; ++s) {
      const uint2 wr = my_w[s * 32 + lane];
      const auto pair = [](std::uint32_t v) {
        if constexpr (kBf16)
          return make_float2(__builtin_bit_cast(float, v << 16),
                             __builtin_bit_cast(float, v & 0xffff0000u));
        else
          return __half22float2(__builtin_bit_cast(__half2, v));
      };
      const float2 lo = pair(wr.x);
      const float2 hi = pair(wr.y);
      acc = __builtin_fmaf(lo.x, xr[s].x, acc);
      acc = __builtin_fmaf(lo.y, xr[s].y, acc);
      acc = __builtin_fmaf(hi.x, xr[s].z, acc);
      acc = __builtin_fmaf(hi.y, xr[s].w, acc);
      acc = Materialize(acc);
    }
    const float total = WaveSum(acc);
    if (lane == 0) {
      out[std::size_t{tok} * m + row0 + r] = total;
    }
  }
}

template<bool kSwiglu, unsigned kK = kC12NarrowK, bool kBf16 = false>
bool LaunchSmallGemmC12Narrow(const C12Weights& w, const float* x,
                              const float* up, float* out,
                              std::uint32_t n_tokens, std::uint32_t m,
                              hipStream_t stream, bool again = false) {
  if (w.rows == nullptr || w.bf16 != kBf16 ||
      (reinterpret_cast<std::uintptr_t>(x) |
       reinterpret_cast<std::uintptr_t>(up)) %
              16 !=
          0)
    return false;
  constexpr unsigned kRows = kC12Threads * 8 / kK;
  const dim3 grid((m + kRows - 1) / kRows);
  const auto* rows = static_cast<const std::uint8_t*>(w.rows);
  const auto* side = static_cast<const uint4*>(w.side);
  if constexpr (!kSwiglu) {
    if (again && n_tokens == kDecodeRows) {
      hipLaunchKernelGGL(
          (SmallGemmC12NarrowKernel<kDecodeRows, false, kK, kBf16, true>), grid,
          dim3(kC12Threads), 0, stream, rows, side, x, up, out, m);
      return true;
    }
  }
  switch (n_tokens) {
#define GUFO_C12_NARROW(T)                                                    \
  case T:                                                                     \
    hipLaunchKernelGGL((SmallGemmC12NarrowKernel<T, kSwiglu, kK, kBf16>),     \
                       grid, dim3(kC12Threads), 0, stream, rows, side, x, up, \
                       out, m);                                               \
    return true;
    GUFO_C12_NARROW(1)
    GUFO_C12_NARROW(2)
    GUFO_C12_NARROW(3)
    GUFO_C12_NARROW(4)
    GUFO_C12_NARROW(5)
    GUFO_C12_NARROW(6)
    GUFO_C12_NARROW(7)
    GUFO_C12_NARROW(8)
#undef GUFO_C12_NARROW
    default:
      return false;
  }
}

bool SmallGemmC12Launch(const C12Weights& a, const C12Weights& b,
                        const float* x, float* out_a, float* out_b,
                        std::uint32_t n_tokens, std::uint32_t m_a,
                        std::uint32_t m_b, std::uint32_t k, hipStream_t stream,
                        StepMark mark = {}, bool again = false) {
  if (a.rows == nullptr ||
      (m_b != 0 && (b.rows == nullptr || b.bf16 != a.bf16)) ||
      k % kCoopChunkK != 0 || reinterpret_cast<std::uintptr_t>(x) % 16 != 0)
    return false;
  switch (n_tokens) {
    case 1:
      LaunchSmallGemmC12<1>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 2:
      LaunchSmallGemmC12<2>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 3:
      LaunchSmallGemmC12<3>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 4:
      LaunchSmallGemmC12<4>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 5:
      LaunchSmallGemmC12<5>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 6:
      LaunchSmallGemmC12<6>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 7:
      LaunchSmallGemmC12<7>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    case 8:
      LaunchSmallGemmC12<8>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                            again);
      return true;
    default:
      if (n_tokens > 16)
        return false;
      LaunchSmallGemmC12<16>(a, b, x, out_a, out_b, m_a, m_b, k, stream, mark,
                             again, n_tokens);
      return true;
  }
}

inline bool UseCoopF16(const void* w, const float* x, std::uint32_t m,
                       std::uint32_t k) noexcept {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  return aligned && m >= 512 && k >= kCoopChunkK && k % kCoopChunkK == 0;
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  if constexpr (type == WeightType::kF16) {
    if (UseCoopF16(w, x, m, k)) {
      hipLaunchKernelGGL((SmallGemmCoopF16Kernel<tokens>), dim3(m),
                         dim3(kCoopThreads), 0, stream, w, x, out, m, k);
      return;
    }
  }
  if constexpr (type != WeightType::kQ8_0) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
    // The hyper-connection up projection of either geometry is 256 or 320
    // wide: two whole steps still load four elements per lane at a time.
    if (aligned && k % (32 * 4 * 2) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 2>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

/// Token rows per column of a whole-pass launch over eight or more rows.
/// Every group width gives each token the same products in the same order
/// (SmallGemmRow); it only sets how many waves share a weight row's loads.
/// Projections under 512 rows (router 257, GDN alpha/beta 64) fill too few
/// blocks with eight-row groups: two-row groups ran them 6-30 % faster at
/// 16-24 rows, cold; wide ones keep eight (PLE key 8192: 0.43 against 0.61 ms).
unsigned SmallGemmGroupRows(std::uint32_t m) {
  return m < 512 ? 2 : 8;
}

template<WeightType type, unsigned group, bool whole>
void LaunchSmallGemmGroups(const void* w, const float* x, float* out,
                           std::uint32_t m, std::uint32_t k,
                           std::uint32_t groups, hipStream_t stream) {
  hipLaunchKernelGGL((SmallGemmKernel<type, group, true, whole>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

/// Launches whole groups of `group` token rows; returns the rows consumed.
template<WeightType type, bool whole>
std::uint32_t SmallGemmGroups(const void* w, const float* x, float* out,
                              std::uint32_t tokens, std::uint32_t m,
                              std::uint32_t k, unsigned group,
                              hipStream_t stream) {
  if (group != 1 && group != 2 && group != 4)
    group = 8;
  const auto groups = tokens / group;
  if (groups == 0)
    return 0;
  switch (group) {
    case 1:
      LaunchSmallGemmGroups<type, 1, whole>(w, x, out, m, k, groups, stream);
      break;
    case 2:
      LaunchSmallGemmGroups<type, 2, whole>(w, x, out, m, k, groups, stream);
      break;
    case 4:
      LaunchSmallGemmGroups<type, 4, whole>(w, x, out, m, k, groups, stream);
      break;
    default:
      LaunchSmallGemmGroups<type, 8, whole>(w, x, out, m, k, groups, stream);
      break;
  }
  return groups * group;
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream, unsigned group = 0) {
  if (tokens > 8) {
    const auto consumed = SmallGemmGroups<type, false>(
        w, x, out, tokens, m, k, group != 0 ? group : 8, stream);
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

template<WeightType type>
bool SmallGemmWholeRowsForType(const void* w, const float* x, float* out,
                               std::uint32_t tokens, std::uint32_t m,
                               std::uint32_t k, hipStream_t stream,
                               unsigned group = 0) {
  // LaunchSmallGemm's whole-pass route, which a decode row of 1-8 tokens
  // takes alone: the same FMA chain per token at any group width.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (!aligned || k % (32 * 4 * 4) != 0)
    return false;
  // Many groups (a prompt's rows): four weight rows per wave share each
  // input load; every output's arithmetic is the same.
  if constexpr (type != WeightType::kF32) {
    constexpr unsigned kRowsPerWave = 8;
    if (tokens >= 64 && group == 0 &&
        m % (kRowsPerWave * kSmallGemmRows) == 0) {
      const std::uint32_t groups = tokens / 8;
      hipLaunchKernelGGL((SmallGemmRowsKernel<type, 8, kRowsPerWave>),
                         dim3(m / (kRowsPerWave * kSmallGemmRows), groups),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      x += std::size_t{groups} * 8 * k;
      out += std::size_t{groups} * 8 * m;
      tokens -= groups * 8;
    }
  }
  if (tokens >= 8) {
    const auto consumed = SmallGemmGroups<type, true>(
        w, x, out, tokens, m, k, group != 0 ? group : SmallGemmGroupRows(m),
        stream);
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
  }
  if (tokens != 0)
    SmallGemmForType<type>(w, x, out, tokens, m, k, stream);
  return true;
}

}  // namespace

void SmallGemmGrouped(const void* w, WeightType type, const float* x,
                      float* out, std::uint32_t n_tokens, std::uint32_t m,
                      std::uint32_t k, unsigned group, bool whole,
                      hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      if (whole && SmallGemmWholeRowsForType<WeightType::kF32>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream, group);
    case WeightType::kBF16:
      if (whole && SmallGemmWholeRowsForType<WeightType::kBF16>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream, group);
    case WeightType::kF16:
      if (whole && SmallGemmWholeRowsForType<WeightType::kF16>(
                       w, x, out, n_tokens, m, k, stream, group))
        return;
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream, group);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

bool SmallGemmWholeRows(const void* w, WeightType type, const float* x,
                        float* out, std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmWholeRowsForType<WeightType::kF32>(w, x, out, n_tokens, m,
                                                         k, stream);
    case WeightType::kBF16:
      return SmallGemmWholeRowsForType<WeightType::kBF16>(w, x, out, n_tokens,
                                                          m, k, stream);
    case WeightType::kF16:
      return SmallGemmWholeRowsForType<WeightType::kF16>(w, x, out, n_tokens, m,
                                                         k, stream);
    default:
      return false;
  }
}

bool SmallGemmPair(const void* a, const void* b, WeightType type,
                   const float* x, float* out_a, float* out_b,
                   std::uint32_t n_tokens, std::uint32_t m_a, std::uint32_t m_b,
                   std::uint32_t k, hipStream_t stream) {
  // One decode row of F16 projections whose K is whole four-step passes.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a) |
                        reinterpret_cast<std::uintptr_t>(b) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (type != WeightType::kF16 || n_tokens != 1 || !aligned ||
      k % (32 * 4 * 4) != 0)
    return false;
  if (m_a >= 512 && m_b >= 512 && k >= kCoopChunkK && k % kCoopChunkK == 0) {
    hipLaunchKernelGGL((SmallGemmCoopF16PairKernel<1>), dim3(m_a + m_b),
                       dim3(kCoopThreads), 0, stream, a, b, x, out_a, out_b,
                       m_a, m_b, k);
    return true;
  }
  hipLaunchKernelGGL((SmallGemmPairKernel<WeightType::kF16, 1, true>),
                     dim3((m_a + m_b + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, a, b, x, out_a,
                     out_b, m_a, m_b, k);
  return true;
}

bool EncodeC12(const std::uint16_t* bf, const std::uint16_t* values,
               std::size_t rows, std::size_t cols, std::uint8_t* out,
               std::vector<std::uint16_t>* side, std::size_t side_capacity) {
  const std::size_t row_bytes = cols / 32 * kC12BlockBytes;
  const std::size_t chunk_k = std::min<std::size_t>(cols, kC12ChunkK);
  const std::size_t workers =
      std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32);
  const std::size_t chunk = (rows + workers - 1) / workers;
  struct Local {
    std::vector<std::uint16_t> side;
    std::vector<std::size_t> positions;  // escape index bytes in `out`
  };
  std::vector<Local> local((rows + chunk - 1) /
                           std::max<std::size_t>(chunk, 1));
  const auto encode = [&](std::size_t w) {
    Local& l = local[w];
    const std::size_t last = std::min(rows, (w + 1) * chunk);
    for (std::size_t r = w * chunk; r < last; ++r) {
      std::uint8_t* row = out + r * row_bytes;
      std::memset(row, 0, row_bytes);
      for (std::size_t b0 = 0; b0 < cols; b0 += 32) {
        const std::size_t k0 = b0 / chunk_k * chunk_k;
        const std::size_t in = b0 - k0;  // within the chunk
        std::uint8_t* c = row + k0 / 32 * kC12BlockBytes;
        const std::uint16_t* src = bf + r * cols + b0;
        int emax = 0;
        int emin = 255;
        for (int j = 0; j < 32; ++j) {
          const int e = (src[j] >> 7) & 0xff;
          emax = std::max(emax, e);
          emin = std::min(emin, e);
        }
        const int h = emax - 15;
        if (h >= kC12MinBase && h <= kC12MaxBase && emin >= h) {
          for (int j = 0; j < 32; ++j) {
            c[in + j] = static_cast<std::uint8_t>(((src[j] & 0x7f) << 1) |
                                                  (src[j] >> 15));
            const int code = ((src[j] >> 7) & 0xff) - h;
            c[chunk_k + (in + j) / 8 * 4 + (j % 4)] |=
                static_cast<std::uint8_t>(code << (4 * ((j % 8) / 4)));
          }
          c[chunk_k * 3 / 2 + in / 32] = static_cast<std::uint8_t>(h);
        } else {
          const auto index = static_cast<std::uint32_t>(l.side.size() / 32);
          l.side.insert(l.side.end(), values + r * cols + b0,
                        values + r * cols + b0 + 32);
          std::memcpy(c + in, &index, sizeof(index));
          l.positions.push_back(static_cast<std::size_t>(c + in - out));
          c[chunk_k * 3 / 2 + in / 32] = 0;
        }
      }
    }
  };
  std::vector<std::thread> threads;
  for (std::size_t w = 1; w < local.size(); ++w) {
    threads.emplace_back(encode, w);
  }
  if (!local.empty()) {
    encode(0);
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const Local& l : local) {
    const auto base = static_cast<std::uint32_t>(side->size() / 32);
    if (side->size() / 32 + l.side.size() / 32 > side_capacity) {
      return false;
    }
    for (const std::size_t pos : l.positions) {
      std::uint32_t index;
      std::memcpy(&index, out + pos, sizeof(index));
      index += base;
      std::memcpy(out + pos, &index, sizeof(index));
    }
    side->insert(side->end(), l.side.begin(), l.side.end());
  }
  return true;
}

bool SmallGemmC12(const C12Weights& w, const float* x, float* out,
                  std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                  hipStream_t stream, StepMark mark, bool again) {
  if (k == kC12NarrowK)
    return LaunchSmallGemmC12Narrow<false>(w, x, x, out, n_tokens, m, stream,
                                           again);
  if (k == kC12MixerK)
    return LaunchSmallGemmC12Narrow<false, kC12MixerK, true>(
        w, x, x, out, n_tokens, m, stream, again);
  return SmallGemmC12Launch(w, {}, x, out, nullptr, n_tokens, m, 0, k, stream,
                            mark, again);
}

bool SmallGemmC12Swiglu(const C12Weights& w, const float* gate, const float* up,
                        float* out, std::uint32_t n_tokens, std::uint32_t m,
                        hipStream_t stream) {
  return LaunchSmallGemmC12Narrow<true>(w, gate, up, out, n_tokens, m, stream);
}

bool SmallGemmC12Pair(const C12Weights& a, const C12Weights& b, const float* x,
                      float* out_a, float* out_b, std::uint32_t n_tokens,
                      std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k,
                      hipStream_t stream) {
  return SmallGemmC12Launch(a, b, x, out_a, out_b, n_tokens, m_a, m_b, k,
                            stream);
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

}  // namespace gufo::models::qwen4exp::rocm
