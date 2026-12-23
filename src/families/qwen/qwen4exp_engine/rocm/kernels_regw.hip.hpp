#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_HIP_HPP_

// Register and address helpers of the GEMMs that hold their weight fragments
// in registers (kernels_regw_gemm.hip.cpp). Private to the HIP units, like
// kernels_common.hip.hpp.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Least waves a SIMD: three 8-wave blocks a WGP on gfx1151's 1,536 registers
/// (at most 240 a wave), two on gfx1150's 1,024. Without the limit clang takes
/// all 256, and one block fewer fits.
#ifdef __gfx1150__
constexpr unsigned kRegWWaves = 4;
#else
constexpr unsigned kRegWWaves = 6;
#endif

using RegWords2 = std::uint32_t __attribute__((ext_vector_type(2)));
using RegWords4 = std::uint32_t __attribute__((ext_vector_type(4)));
using RegWords8 = std::uint32_t __attribute__((__vector_size__(32)));

/// Clang promotes small plain arrays of fragments to one wide vector and
/// extracts through integers; a struct per fragment keeps them in registers.
struct Fragment {
  v16h v;
};

/// A wave-uniform base in scalar registers, for loads and stores at a lane's
/// 32-bit byte offset: the address the instruction adds itself. Clang
/// otherwise folds the base into 64-bit vector arithmetic, which takes the
/// matrix cores' time. The offset is a variable of the caller, made opaque in
/// place, or clang widens it to 64 bits outside the loop.
class UniformBase {
public:
  __device__ __forceinline__ explicit UniformBase(const void* p)
      : p_((Global*)p) {
    RegWords2 v = __builtin_bit_cast(RegWords2, p_);
    v.x = __builtin_amdgcn_readfirstlane(v.x);
    v.y = __builtin_amdgcn_readfirstlane(v.y);
    p_ = __builtin_bit_cast(Global*, v);
  }
  template<typename T>
  __device__ __forceinline__ void Store(unsigned& offset, T v) const {
    asm("" : "+v"(offset));
    *(__attribute__((address_space(1))) T*)(p_ + offset) = v;
  }
  template<typename T>
  __device__ __forceinline__ T Load(unsigned& offset, int imm = 0) const {
    using Packed __attribute__((aligned(1))) = T;
    asm("" : "+v"(offset));
    return *(const __attribute__((address_space(1)))
             Packed*)(p_ + offset + imm);
  }

private:
  using Global = const __attribute__((address_space(1))) std::uint8_t;
  Global* p_;
};

__device__ __forceinline__ v16h SwapHalves(v16h v) {
  RegWords8 u = __builtin_bit_cast(RegWords8, v);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    u[i] = SwapHalves(u[i]);
  return __builtin_bit_cast(v16h, u);
}

/// One 32-value block of a weight row as stored: Q8_0 codes and scale (kW 0),
/// F16 values (1) or their 12.25-bit copy (2).
template<int kW>
struct RegWBlock;
template<>
struct RegWBlock<0> {
  RegWords4 q[2];
  std::uint32_t d;
};
template<>
struct RegWBlock<1> {
  RegWords4 h[4];
};
template<>
struct RegWBlock<2> {
  RegWords4 q[2];
  RegWords4 n;
  std::uint32_t base;
};

/// The lane's weight row: byte offsets from the matrix, one per plane read.
template<int kW>
class RegWRow {
public:
  __device__ __forceinline__ RegWRow(const void* w, unsigned row, std::size_t m,
                                     int num_kb)
      : w_(static_cast<const std::uint8_t*>(w)),
        num_kb_(num_kb),
        side_(w_ + m * num_kb * kBytes),
        offset_(row * num_kb * kBytes) {}

  /// K block `kb`, clamped to the row (a prefetch past the end is unused).
  __device__ __forceinline__ void Load(int kb, RegWBlock<kW>& b) {
    kb = min(kb, num_kb_ - 1);
    if constexpr (kW == 0) {
      const UniformBase p(w_ + static_cast<std::size_t>(kb) * kBytes);
      b.d = p.Load<std::uint16_t>(offset_);
      b.q[0] = p.Load<RegWords4>(offset_, 2);
      b.q[1] = p.Load<RegWords4>(offset_, 18);
    } else if constexpr (kW == 1) {
      const UniformBase p(w_ + static_cast<std::size_t>(kb) * kBytes);
#pragma unroll
      for (int c = 0; c < 4; ++c)
        b.h[c] = p.Load<RegWords4>(offset_, 16 * c);
    } else {
      // A chunk holds min(k, 2048) weights: sign and mantissa bytes, exponent
      // codes, then one base per block.
      const int blocks = min(num_kb_, static_cast<int>(kC12ChunkK / 32));
      const int j = kb % blocks;
      const std::uint8_t* chunk =
          w_ + static_cast<std::size_t>(kb - j) * kBytes;
      const UniformBase mantissa(chunk + static_cast<std::size_t>(j) * 32);
      const UniformBase codes(chunk + static_cast<std::size_t>(blocks) * 32 +
                              static_cast<std::size_t>(j) * 16);
      const UniformBase bases(chunk + static_cast<std::size_t>(blocks) * 48 +
                              j);
      b.q[0] = mantissa.Load<RegWords4>(offset_);
      b.q[1] = mantissa.Load<RegWords4>(offset_, 16);
      b.n = codes.Load<RegWords4>(offset_);
      b.base = bases.Load<std::uint8_t>(offset_);
    }
  }

  /// Values 16 `half`.. of the block, each rounded to F16 once.
  __device__ __forceinline__ v16h Decode(const RegWBlock<kW>& b,
                                         int half) const {
    RegWords8 r;
    if constexpr (kW == 0) {
      const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
      const __half2 zero = __floats2half2_rn(0.0F, 0.0F);
      const __half2 scale = __half2half2(
          __builtin_bit_cast(__half, static_cast<std::uint16_t>(b.d)));
      RegWords4 q = b.q[half];
      asm volatile("" : "+v"(q));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __half2 lo, hi;
        CodesToHalves(q[i] ^ 0x80808080U, magic, scale, zero, lo, hi);
        r[2 * i] = __builtin_bit_cast(std::uint32_t, lo);
        r[2 * i + 1] = __builtin_bit_cast(std::uint32_t, hi);
      }
    } else if constexpr (kW == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        r[i] = b.h[2 * half + i / 4][i % 4];
    } else {
      if (b.base == 0U) [[unlikely]] {
        // An escaped block: its F16 row's index in the first four code bytes.
        const auto* src = reinterpret_cast<const uint4*>(
            side_ + static_cast<std::size_t>(b.q[0].x) * 64 + 32 * half);
        RegWords4 v[2];
        __builtin_memcpy(&v[0], &src[0], 16);
        __builtin_memcpy(&v[1], &src[1], 16);
        // Wait here: a load still in flight where the paths join makes clang
        // wait for every load there, the prefetched blocks included.
        asm volatile("" : "+v"(v[0]), "+v"(v[1]));
#pragma unroll
        for (int i = 0; i < 8; ++i)
          r[i] = v[i / 4][i % 4];
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 v =
              C12Decode8<false>(b.q[half][2 * i], b.q[half][2 * i + 1],
                                b.n[2 * half + i], b.base);
          r[4 * i] = v.x;
          r[4 * i + 1] = v.y;
          r[4 * i + 2] = v.z;
          r[4 * i + 3] = v.w;
        }
      }
    }
    return __builtin_bit_cast(v16h, r);
  }

private:
  static constexpr std::size_t kBytes =
      kW == 0 ? 34 : (kW == 1 ? 64 : kC12BlockBytes);
  const std::uint8_t* w_;
  int num_kb_;
  const std::uint8_t* side_;
  unsigned offset_;
};

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_HIP_HPP_
