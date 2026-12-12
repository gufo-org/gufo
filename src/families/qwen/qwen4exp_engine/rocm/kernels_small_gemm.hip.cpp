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

// Compressed BF16 projections (DeviceTensor::c12; layout in kernels.hpp).
// 128 threads decode one row's 2048-weight chunk to the F16 values
// HalfProjection uploads (the BF16 value rounded to nearest-even), 16 weights
// each, into a 4 KB LDS row; wave (row, token) then multiplies it in
// SmallGemmCoopF16Row's FMA order, so each output equals the F16 path's.
constexpr unsigned kC12Threads = 128;
constexpr unsigned kC12Rows = 2;

/// Two weights of a block: mantissa bytes p and p + 1 of `mword` (sign and
/// seven mantissa bits each) and nibble byte q of `nword` (their exponent
/// codes); `hh` holds the block's exponent base in both BF16 lanes.
__device__ __forceinline__ std::uint32_t C12Pair(std::uint32_t mword,
                                                 std::uint32_t nword,
                                                 std::uint32_t hh, unsigned p,
                                                 unsigned q) {
  const std::uint32_t sm =
      __builtin_amdgcn_perm(0u, mword,
                            ((p + 1) << 24) | ((p + 1) << 16) | (p << 8) | p) &
      0x807f807fu;
  const std::uint32_t nb =
      __builtin_amdgcn_perm(0u, nword, 0x0c000c00u | (q << 16) | q) &
      0x00f0000fu;
  const std::uint32_t bf =
      sm + (((nb & 0xffffu) << 7) | ((nb >> 16) << 19)) + hh;
  const std::uint32_t lo = __builtin_bit_cast(
      std::uint16_t, __float2half_rn(__builtin_bit_cast(float, bf << 16)));
  const std::uint32_t hi = __builtin_bit_cast(
      std::uint16_t,
      __float2half_rn(__builtin_bit_cast(float, bf & 0xffff0000u)));
  return lo | (hi << 16);
}

__device__ __forceinline__ uint4 C12Decode8(std::uint32_t m0, std::uint32_t m1,
                                            std::uint32_t n, std::uint32_t h) {
  const std::uint32_t hh = (h << 7) | (h << 23);
  return make_uint4(C12Pair(m0, n, hh, 0, 0), C12Pair(m0, n, hh, 2, 1),
                    C12Pair(m1, n, hh, 0, 2), C12Pair(m1, n, hh, 2, 3));
}

/// Rows [0, m_a) of `a` then [0, m_b) of `b` (b may be empty), kC12Rows
/// rows per block.
template<unsigned tokens>
__launch_bounds__(kC12Threads* kC12Rows) __global__
    void SmallGemmC12Kernel(const std::uint8_t* __restrict__ a,
                            const uint4* __restrict__ side_a,
                            const std::uint8_t* __restrict__ b,
                            const uint4* __restrict__ side_b,
                            const float* __restrict__ x,
                            float* __restrict__ out_a,
                            float* __restrict__ out_b, std::uint32_t m_a,
                            std::uint32_t m_b, std::uint32_t k) {
  static_assert(tokens <= kC12Threads / 32);
#if defined(__HIP_DEVICE_COMPILE__)
  if (warpSize != 32) {
    __builtin_trap();
  }
#endif
  __shared__ uint4 w_lds[kC12Rows][kCoopChunkK / 8];
  constexpr unsigned kSteps = kCoopChunkK / 128;
  constexpr unsigned kBurst = 8;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t m = m_a + m_b;
  const std::uint32_t row0 = blockIdx.x * kC12Rows;
  // Decoder: half `dr` of the block, 16 weights per thread.
  const std::uint32_t dr = tid / kC12Threads;
  const std::uint32_t u = tid % kC12Threads;
  const std::uint32_t drow = row0 + dr;
  const std::size_t rowbytes = std::size_t{k} / 32 * kC12BlockBytes;
  const std::uint8_t* drb = nullptr;
  const uint4* dside = nullptr;
  if (drow < m_a) {
    drb = a + std::size_t{drow} * rowbytes;
    dside = side_a;
  } else if (drow < m) {
    drb = b + std::size_t{drow - m_a} * rowbytes;
    dside = side_b;
  }
  // Multiplier: wave (row, token).
  const std::uint32_t myr = wave / tokens;
  const std::uint32_t tok = wave - myr * tokens;
  const std::uint32_t crow = row0 + myr;
  const bool active = myr < kC12Rows && crow < m;
  const auto* xj = reinterpret_cast<const float4*>(x + std::size_t{tok} * k);
  float acc = 0.0f;
  for (std::uint32_t k0 = 0; k0 < k; k0 += kCoopChunkK) {
    if (drb != nullptr) {
      const std::uint8_t* cb = drb + std::size_t{k0} / 32 * kC12BlockBytes;
      const uint4 mv = *reinterpret_cast<const uint4*>(cb + 16 * u);
      const uint2 nv =
          *reinterpret_cast<const uint2*>(cb + kCoopChunkK + 8 * u);
      const std::uint32_t h = cb[kCoopChunkK * 3 / 2 + (u >> 1)];
      uint4 d0;
      uint4 d1;
      if (h == 0) [[unlikely]] {
        // An escaped block: its F16 rows, at the index its codes hold.
        const std::uint32_t idx =
            *reinterpret_cast<const std::uint32_t*>(cb + 32 * (u >> 1));
        d0 = dside[idx * 4 + 2 * (u & 1)];
        d1 = dside[idx * 4 + 2 * (u & 1) + 1];
      } else {
        d0 = C12Decode8(mv.x, mv.y, nv.x, h);
        d1 = C12Decode8(mv.z, mv.w, nv.y, h);
      }
      w_lds[dr][2 * u] = d0;
      w_lds[dr][2 * u + 1] = d1;
    }
    __syncthreads();
    if (active) {
      const auto* my_w = reinterpret_cast<const uint2*>(w_lds[myr]);
      float acc_k = acc;
#pragma unroll
      for (unsigned sb = 0; sb < kSteps; sb += kBurst) {
        float4 xv[kBurst];
#pragma unroll
        for (unsigned bb = 0; bb < kBurst; ++bb) {
          xv[bb] = xj[(k0 >> 2) + (sb + bb) * 32 + lane];
        }
#pragma unroll
        for (unsigned bb = 0; bb < kBurst; ++bb) {
          const uint2 wr = my_w[(sb + bb) * 32 + lane];
          const float2 lo = __half22float2(__builtin_bit_cast(__half2, wr.x));
          const float2 hi = __half22float2(__builtin_bit_cast(__half2, wr.y));
          acc_k = __builtin_fmaf(lo.x, xv[bb].x, acc_k);
          acc_k = __builtin_fmaf(lo.y, xv[bb].y, acc_k);
          acc_k = __builtin_fmaf(hi.x, xv[bb].z, acc_k);
          acc_k = __builtin_fmaf(hi.y, xv[bb].w, acc_k);
          acc_k = Materialize(acc_k);
        }
      }
      acc = acc_k;
    }
    if (k0 + kCoopChunkK < k) {
      __syncthreads();
    }
  }
  if (active) {
    const float total = WaveSum(acc);
    if (lane == 0) {
      float* o = crow < m_a ? out_a + crow : out_b + (crow - m_a);
      o[std::size_t{tok} * (crow < m_a ? m_a : m_b)] = total;
    }
  }
}

template<unsigned tokens>
void LaunchSmallGemmC12(const C12Weights& a, const C12Weights& b,
                        const float* x, float* out_a, float* out_b,
                        std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k,
                        hipStream_t stream) {
  hipLaunchKernelGGL(
      (SmallGemmC12Kernel<tokens>), dim3((m_a + m_b + kC12Rows - 1) / kC12Rows),
      dim3(kC12Threads * kC12Rows), 0, stream,
      static_cast<const std::uint8_t*>(a.rows),
      static_cast<const uint4*>(a.side),
      static_cast<const std::uint8_t*>(b.rows),
      static_cast<const uint4*>(b.side), x, out_a, out_b, m_a, m_b, k);
}

bool SmallGemmC12Launch(const C12Weights& a, const C12Weights& b,
                        const float* x, float* out_a, float* out_b,
                        std::uint32_t n_tokens, std::uint32_t m_a,
                        std::uint32_t m_b, std::uint32_t k,
                        hipStream_t stream) {
  if (a.rows == nullptr || (m_b != 0 && b.rows == nullptr) ||
      k % kCoopChunkK != 0 || reinterpret_cast<std::uintptr_t>(x) % 16 != 0)
    return false;
  switch (n_tokens) {
    case 1:
      LaunchSmallGemmC12<1>(a, b, x, out_a, out_b, m_a, m_b, k, stream);
      return true;
    case 2:
      LaunchSmallGemmC12<2>(a, b, x, out_a, out_b, m_a, m_b, k, stream);
      return true;
    case 3:
      LaunchSmallGemmC12<3>(a, b, x, out_a, out_b, m_a, m_b, k, stream);
      return true;
    case 4:
      LaunchSmallGemmC12<4>(a, b, x, out_a, out_b, m_a, m_b, k, stream);
      return true;
    default:
      return false;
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

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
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

}  // namespace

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

bool SmallGemmC12(const C12Weights& w, const float* x, float* out,
                  std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                  hipStream_t stream) {
  return SmallGemmC12Launch(w, {}, x, out, nullptr, n_tokens, m, 0, k, stream);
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
