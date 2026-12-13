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
