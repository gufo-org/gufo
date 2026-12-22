#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_mmq/ggml-common.h"

// Routed expert projections over the IQ rows of low-bit Qwen4-35B-A3B files
// (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS; IQ3_S and IQ4_XS down projections) on the
// F16 matrix cores, for the 128-token tiles of prefill passes. The
// activations are F16 rows (11-bit mantissa, against the 8-bit block
// quantization of the int8 route's Q8_1 inputs) and each weight decodes to
// F16 with its sub-block scale folded in, so the K loop issues no per-block
// scale arithmetic beside the matrix-core products, which accumulate in F32.
//
// The layout follows DeepSeek 4.1 Flash's routed kernel for the same formats
// (ds41_routed_f16.hip.cpp). A workgroup takes one (expert, 128-token tile)
// entry of the executor's map and 128 rows of a gate/up pair, or 256 rows of
// a down projection. A wave holds 16 rows of each pair projection, or 32
// rows, as the product's first operand (lane = weight row), so one decoded
// weight fragment feeds every live 16-token tile. Codebooks sit in LDS.
//
// The codebooks hold magnitude / 64 and every scale carries the 64: the
// files' block scales are near the bottom of F16's normal range (IQ4_XS:
// below it), and the folded sub-block scale would otherwise be subnormal.

// LLVM 24 generates gfx11 code with real-true16 by default and moves F16
// values through register halves. The attribute covers every function
// defined from here on; helpers defined before it would not inline into
// them, so this file keeps its own.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

namespace gufo::models::qwen4exp::rocm {
namespace {

__device__ __forceinline__ v8f IqWmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

/// Lane i receives lane i ^ 16's value (SwapHalves).
__device__ __forceinline__ std::uint32_t IqSwap(std::uint32_t v) {
  std::uint32_t old;
  asm("" : "=v"(old));
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}

/// A barrier for LDS traffic alone (SyncLds).
__device__ __forceinline__ __attribute__((convergent)) void IqSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

__device__ __forceinline__ float IqSigmoid(float x) {
  return 1.0F / (1.0F + __expf(-x));
}

/// Activation values per LDS stage, stages per 256-weight block and token
/// rows per tile.
constexpr int kIqStageK = 64;
constexpr int kIqStages = 256 / kIqStageK;
constexpr int kIqSlots = 128;
/// What the codebooks divide their magnitudes by and the scales multiply in.
constexpr float kIqUnit = 64.0F;

/// LDS activation rows in halves: padded by 16 bytes, or unpadded with
/// permuted chunks.
template<bool kSwizzle>
constexpr int kIqActPitch = kSwizzle ? kIqStageK : kIqStageK + 8;

/// The LDS place of activation (row, col), col a multiple of 8. Swizzled, a
/// row's 16-byte chunks are permuted by the row's low bits, so the two
/// halves of a wave reading one tile's 16 rows at columns c and c + 8 land on
/// distinct banks; the padded rows serve the formats that read one column
/// per lane (kShareActivations).
template<bool kSwizzle>
__device__ __forceinline__ int IqActAt(int row, int col) {
  static_assert(kIqStageK / 8 == 8, "eight 16-byte chunks per row");
  if constexpr (kSwizzle)
    return row * kIqActPitch<kSwizzle> + (((col >> 3) ^ (row & 7)) << 3);
  else
    return row * kIqActPitch<kSwizzle> + col;
}

using IqHalf2 = __attribute__((ext_vector_type(2))) _Float16;
using IqWords4 = __attribute__((ext_vector_type(4))) std::uint32_t;
using IqWords8 = __attribute__((ext_vector_type(8))) std::uint32_t;
/// Four words at a word boundary (a block starts on two bytes).
using IqWords4At4 __attribute__((aligned(4))) = IqWords4;
/// Eight F16 outputs wherever a row puts them.
using IqWords4At2 __attribute__((aligned(2))) = IqWords4;
static_assert(alignof(IqWords4At4) == 4 && alignof(IqWords4At2) == 2);

/// The words of one block from the aligned word at or below it: kWords
/// words, enough for a 2-byte aligned block, the last of which never crosses
/// a page the block does not reach.
template<int kWords>
struct IqBlock {
  std::uint32_t w[kWords];
};

template<int kWords>
__device__ __forceinline__ IqBlock<kWords> LoadIqBlock(const std::uint8_t* p) {
  const auto* a = reinterpret_cast<const std::uint32_t*>(
      reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{3});
  IqBlock<kWords> b;
#pragma unroll
  for (int i = 0; i < kWords / 4; ++i) {
    const IqWords4 v = reinterpret_cast<const IqWords4At4*>(a)[i];
    b.w[4 * i] = v.x;
    b.w[4 * i + 1] = v.y;
    b.w[4 * i + 2] = v.z;
    b.w[4 * i + 3] = v.w;
  }
#pragma unroll
  for (int i = kWords / 4 * 4; i < kWords; ++i)
    b.w[i] = a[i];
  return b;
}

/// Words starting at the block itself, shift bytes past the aligned word.
template<int kWords>
__device__ __forceinline__ IqBlock<kWords> RealignIqBlock(
    const IqBlock<kWords>& raw, std::uint32_t shift) {
  IqBlock<kWords> b;
#pragma unroll
  for (int i = 0; i + 1 < kWords; ++i)
    b.w[i] = __builtin_amdgcn_alignbyte(raw.w[i + 1], raw.w[i], shift);
  b.w[kWords - 1] = raw.w[kWords - 1] >> (8 * shift);
  return b;
}

__device__ __forceinline__ std::uint32_t IqPackHalf2(float lo, float hi) {
  return __builtin_bit_cast(std::uint32_t, IqHalf2{static_cast<_Float16>(lo),
                                                   static_cast<_Float16>(hi)});
}

__device__ __forceinline__ float IqHalfBits(std::uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(bits & 0xffffU)));
}

/// Byte at of a block's words.
template<int kWords>
__device__ __forceinline__ std::uint32_t IqByte(const IqBlock<kWords>& b,
                                                int at) {
  return (b.w[at / 4] >> (8 * (at % 4))) & 0xffU;
}

/// Four pairs of weights times the half2 scale.
__device__ __forceinline__ void IqScale(const std::uint32_t* pairs,
                                        std::uint32_t scale_bits,
                                        std::uint32_t* out) {
  const IqHalf2 scale = __builtin_bit_cast(IqHalf2, scale_bits);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __builtin_bit_cast(std::uint32_t,
                                __builtin_bit_cast(IqHalf2, pairs[i]) * scale);
}

/// Sign bit masks as eight bytes, 0x80 for a negative weight.
__device__ __forceinline__ uint2 IqSignBytes(std::uint32_t bits) {
  std::uint32_t w[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; ++j)
    w[j / 4] |= ((bits >> j) & 1U) << (8 * (j % 4) + 7);
  return make_uint2(w[0], w[1]);
}

/// Weight formats. Each gives its block size, the words loaded per block
/// (kAligned: blocks start on words), the LDS tables, the fields of one
/// 32-weight sub-block (Sub) and the eight F16 weights of group 2 e2 + h of
/// it (h is the lane's half of its wave).
/// kShareActivations: each half-wave reads its own 16 bytes of an activation
/// fragment and takes the other half's across lanes, trading LDS reads for
/// permutes.
template<WeightType kType>
struct IqFormat;

/// IQ2_XXS (66 bytes): d, qs[32] as u16. Sub-block ib holds four codebook
/// bytes (a group's eight magnitudes each) and a word of four 7-bit sign
/// indices under a 4-bit scale s: weight = d (1/2 + s) / 4 * +-magnitude.
/// Every byte in iq2xxs/xs/s_grid is one of {0x08, 0x19, 0x2b}, so the LDS
/// codebook stores eight {0, 1, 2} selectors per entry and signs as eight
/// 0x00/0x80 bytes.
template<>
struct IqFormat<WeightType::kIQ2_XXS> {
  static constexpr int kBytes = 66, kWords = 17;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[256];
    uint2 signs[128];
  };
  static __device__ void FillGrid(uint2* grid, const std::uint64_t* src, int n,
                                  int tid) {
    for (int i = tid; i < n; i += 256) {
      const std::uint64_t g = src[i];
      std::uint32_t w[2] = {0, 0};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const auto b = static_cast<std::uint32_t>((g >> (8 * j)) & 0xffU);
        const std::uint32_t idx = b == 0x08U ? 0U : (b == 0x19U ? 1U : 2U);
        w[j / 4] |= idx << (8 * (j % 4));
      }
      grid[i] = make_uint2(w[0], w[1]);
    }
  }
  /// The 7-bit sign indices: the eighth sign keeps the count even.
  static __device__ void FillSigns(uint2* signs, int tid) {
    if (tid < 128)
      signs[tid] = IqSignBytes(ksigns_iq2xs[tid]);
  }
  static __device__ void Fill(Tables& t, int tid) {
    FillGrid(t.grid, iq2xxs_grid, 256, tid);
    FillSigns(t.signs, tid);
  }
  /// Eight weights: the {0, 1, 2} selectors expand to the F16 bytes of
  /// {8, 25, 43} / 64 ({0x3000, 0x3640, 0x3960}), the sign bytes XOR onto the
  /// high bytes, and the scale multiplies each pair.
  static __device__ __forceinline__ void Apply(uint2 g, uint2 sg,
                                               std::uint32_t scale_bits,
                                               std::uint32_t* out) {
    constexpr std::uint32_t kHi = 0x00393630U;
    constexpr std::uint32_t kLo = 0x00604000U;
    const std::uint32_t hi0 = __builtin_amdgcn_perm(0U, kHi, g.x) ^ sg.x;
    const std::uint32_t hi1 = __builtin_amdgcn_perm(0U, kHi, g.y) ^ sg.y;
    const std::uint32_t lo0 = __builtin_amdgcn_perm(0U, kLo, g.x);
    const std::uint32_t lo1 = __builtin_amdgcn_perm(0U, kLo, g.y);
    const std::uint32_t pairs[4] = {
        __builtin_amdgcn_perm(hi0, lo0, 0x05010400U),
        __builtin_amdgcn_perm(hi0, lo0, 0x07030602U),
        __builtin_amdgcn_perm(hi1, lo1, 0x05010400U),
        __builtin_amdgcn_perm(hi1, lo1, 0x07030602U)};
    IqScale(pairs, scale_bits, out);
  }
  /// Eight weights from two entries of four F16 magnitudes (IQ3).
  static __device__ __forceinline__ void ApplyF16(uint2 g0, uint2 g1, uint2 sg,
                                                  std::uint32_t scale_bits,
                                                  std::uint32_t* out) {
    const std::uint32_t pairs[4] = {
        g0.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x010c000cU),
        g0.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x030c020cU),
        g1.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x050c040cU),
        g1.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x070c060cU)};
    IqScale(pairs, scale_bits, out);
  }
  struct Sub {
    std::uint32_t idx, aux;
    std::uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2);
    const float scale = IqHalfBits(b.w[0]) *
                        (0.5F + static_cast<float>(aux >> 28)) *
                        (0.25F * kIqUnit);
    return {__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2), aux,
            IqPackHalf2(scale, scale)};
  }
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    const int l = 2 * e2 + h;
    const uint2 g = t.grid[(s.idx >> (8 * l)) & 0xffU];
    Apply(g, t.signs[(s.aux >> (7 * l)) & 127U], s.scale, out);
  }
};

using IqBase = IqFormat<WeightType::kIQ2_XXS>;

/// IQ2_XS (74 bytes): d, qs[32] as u16 and eight scale bytes. Each
/// sub-block has four 9-bit codebook indices under 7-bit sign indices; the
/// low and high scale nibbles apply to two groups each.
template<>
struct IqFormat<WeightType::kIQ2_XS> {
  static constexpr int kBytes = 74, kWords = 19;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[512];
    uint2 signs[128];
  };
  static __device__ void Fill(Tables& t, int tid) {
    IqBase::FillGrid(t.grid, iq2xs_grid, 512, tid);
    IqBase::FillSigns(t.signs, tid);
  }
  struct Sub {
    std::uint32_t qs[2], scale[2];
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t sc = IqByte(b, 66 + ib);
    const float d = IqHalfBits(b.w[0]) * (0.25F * kIqUnit);
    const float lo = d * (0.5F + static_cast<float>(sc & 15U));
    const float hi = d * (0.5F + static_cast<float>(sc >> 4));
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            {IqPackHalf2(lo, lo), IqPackHalf2(hi, hi)}};
  }
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    const std::uint32_t q = (s.qs[e2] >> (16 * h)) & 0xffffU;
    IqBase::Apply(t.grid[q & 511U], t.signs[q >> 9], s.scale[e2], out);
  }
};

/// IQ2_S (82 bytes): d, qs[32], signs[32], qh[8] and eight scale bytes.
/// Group l of sub-block ib takes codebook entry qs[4 ib + l] | ((qh[ib] >>
/// 2 l) & 3) << 8 of 1024 with the sign byte signs[4 ib + l] (a bit mask,
/// not an index); the scale nibbles apply as in IQ2_XS.
template<>
struct IqFormat<WeightType::kIQ2_S> {
  static constexpr int kBytes = 82, kWords = 21;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[1024];
    uint2 signs[256];
  };
  static __device__ void Fill(Tables& t, int tid) {
    IqBase::FillGrid(t.grid, iq2s_grid, 1024, tid);
    t.signs[tid] = IqSignBytes(static_cast<std::uint32_t>(tid));
  }
  struct Sub {
    std::uint32_t qs, signs, qh, scale[2];
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t sc = IqByte(b, 74 + ib);
    const float d = IqHalfBits(b.w[0]) * (0.25F * kIqUnit);
    const float lo = d * (0.5F + static_cast<float>(sc & 15U));
    const float hi = d * (0.5F + static_cast<float>(sc >> 4));
    return {__builtin_amdgcn_alignbyte(b.w[ib + 1], b.w[ib], 2),
            __builtin_amdgcn_alignbyte(b.w[ib + 9], b.w[ib + 8], 2),
            IqByte(b, 66 + ib),
            {IqPackHalf2(lo, lo), IqPackHalf2(hi, hi)}};
  }
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    const int l = 2 * e2 + h;
    const std::uint32_t idx =
        ((s.qs >> (8 * l)) & 0xffU) | (((s.qh >> (2 * l)) & 3U) << 8);
    IqBase::Apply(t.grid[idx], t.signs[(s.signs >> (8 * l)) & 0xffU],
                  s.scale[e2], out);
  }
};

/// Four codebook magnitudes of an IQ3 entry as F16, over kIqUnit.
__device__ __forceinline__ uint2 Iq3Entry(std::uint32_t g) {
  return make_uint2(IqPackHalf2(static_cast<float>(g & 0xffU) / kIqUnit,
                                static_cast<float>((g >> 8) & 0xffU) / kIqUnit),
                    IqPackHalf2(static_cast<float>((g >> 16) & 0xffU) / kIqUnit,
                                static_cast<float>(g >> 24) / kIqUnit));
}

/// IQ3_XXS (98 bytes): d, 64 codebook bytes (eight per sub-block) and per
/// sub-block a word of four 7-bit sign indices under a 4-bit scale: weight =
/// d (1/2 + s) / 2 * +-magnitude. Group l takes entries 2 l and 2 l + 1 of
/// its sub-block, four magnitudes each.
template<>
struct IqFormat<WeightType::kIQ3_XXS> {
  static constexpr int kBytes = 98, kWords = 25;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[256];
    uint2 signs[128];
  };
  static __device__ void Fill(Tables& t, int tid) {
    t.grid[tid] = Iq3Entry(iq3xxs_grid[tid]);
    IqBase::FillSigns(t.signs, tid);
  }
  struct Sub {
    std::uint32_t q[2], aux;
    std::uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[17 + ib], b.w[16 + ib], 2);
    const float scale = IqHalfBits(b.w[0]) *
                        (0.5F + static_cast<float>(aux >> 28)) *
                        (0.5F * kIqUnit);
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            aux,
            IqPackHalf2(scale, scale)};
  }
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    const std::uint32_t q = s.q[e2] >> (16 * h);
    IqBase::ApplyF16(t.grid[q & 0xffU], t.grid[(q >> 8) & 0xffU],
                     t.signs[(s.aux >> (7 * (2 * e2 + h))) & 127U], s.scale,
                     out);
  }
};

/// IQ3_S (110 bytes): d, qs[64], qh[8], signs[32], scales[4]. Sub-block ib
/// has eight codebook bytes, a qh byte whose bits 2 l and 2 l + 1 extend the
/// two entries of group l to nine bits, four sign bytes (a bit mask per
/// group) and the scale nibble ib % 2 of scales[ib / 2]: weight =
/// d (1 + 2 s) * +-magnitude.
template<>
struct IqFormat<WeightType::kIQ3_S> {
  static constexpr int kBytes = 110, kWords = 28;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[512];
    uint2 signs[256];
  };
  static __device__ void Fill(Tables& t, int tid) {
    for (int i = tid; i < 512; i += 256)
      t.grid[i] = Iq3Entry(iq3s_grid[i]);
    t.signs[tid] = IqSignBytes(static_cast<std::uint32_t>(tid));
  }
  struct Sub {
    std::uint32_t q[2], qh, signs;
    std::uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t sc = IqByte(b, 106 + ib / 2) >> (4 * (ib % 2));
    const float scale =
        IqHalfBits(b.w[0]) * static_cast<float>(1U + 2U * (sc & 15U)) * kIqUnit;
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            IqByte(b, 66 + ib),
            __builtin_amdgcn_alignbyte(b.w[19 + ib], b.w[18 + ib], 2),
            IqPackHalf2(scale, scale)};
  }
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    const int l = 2 * e2 + h;
    const std::uint32_t q = s.q[e2] >> (16 * h);
    const std::uint32_t high = s.qh >> (2 * l);
    IqBase::ApplyF16(t.grid[(q & 0xffU) | ((high & 1U) << 8)],
                     t.grid[((q >> 8) & 0xffU) | ((high & 2U) << 7)],
                     t.signs[(s.signs >> (8 * l)) & 0xffU], s.scale, out);
  }
};

/// IQ4_XS (136 bytes, word aligned): d, scales_h, scales_l[4], qs[128].
/// Sub-block ib has a 6-bit scale (nibble ib % 2 of scales_l[ib / 2] under
/// bits 2 ib and 2 ib + 1 of scales_h) and 16 code bytes, whose low nibbles
/// are its first 16 weights and whose high nibbles the rest: weight =
/// d (s - 32) * kvalues_iq4nl[code]. The LDS codebook maps two codes at once
/// to their pair of F16 values.
template<>
struct IqFormat<WeightType::kIQ4_XS> {
  static constexpr int kBytes = 136, kWords = 34;
  static constexpr bool kAligned = true;
  static constexpr bool kShareActivations = false;
  struct Tables {
    std::uint32_t pairs[256];
  };
  static __device__ void Fill(Tables& t, int tid) {
    t.pairs[tid] =
        IqPackHalf2(static_cast<float>(kvalues_iq4nl[tid & 15]) / kIqUnit,
                    static_cast<float>(kvalues_iq4nl[tid >> 4]) / kIqUnit);
  }
  struct Sub {
    std::uint32_t q[4];
    std::uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub At(const IqBlock<kWords>& b, int ib) {
    const std::uint32_t ls = ((b.w[1] >> (8 * (ib / 2) + 4 * (ib % 2))) & 15U) |
                             (((b.w[0] >> (16 + 2 * ib)) & 3U) << 4);
    const float scale =
        IqHalfBits(b.w[0]) * (static_cast<float>(ls) - 32.0F) * kIqUnit;
    return {
        {b.w[2 + 4 * ib], b.w[3 + 4 * ib], b.w[4 + 4 * ib], b.w[5 + 4 * ib]},
        IqPackHalf2(scale, scale)};
  }
  /// Group 2 e2 + h: the low nibbles of code bytes 0-7 (0) and 8-15 (1),
  /// then their high nibbles (2, 3).
  static __device__ __forceinline__ void Decode(const Sub& s, int e2, int h,
                                                const Tables& t,
                                                std::uint32_t* out) {
    // A mask select: a conditional pick of the words would load them from a
    // picked address.
    const std::uint32_t second = 0U - static_cast<std::uint32_t>(h);
    const std::uint32_t a =
        ((s.q[2] & second) | (s.q[0] & ~second)) >> (4 * e2);
    const std::uint32_t b =
        ((s.q[3] & second) | (s.q[1] & ~second)) >> (4 * e2);
    const std::uint32_t na = a & 0x0f0f0f0fU;
    const std::uint32_t nb = b & 0x0f0f0f0fU;
    const std::uint32_t pairs[4] = {t.pairs[(na | (na >> 4)) & 0xffU],
                                    t.pairs[((na >> 16) | (na >> 20)) & 0xffU],
                                    t.pairs[(nb | (nb >> 4)) & 0xffU],
                                    t.pairs[((nb >> 16) | (nb >> 20)) & 0xffU]};
    IqScale(pairs, s.scale, out);
  }
};

/// Both halves' sub-blocks in every lane: half h holds sub[h] and takes the
/// other across lanes.
template<typename Sub>
__device__ __forceinline__ void ShareIqSub(const Sub& mine, int h,
                                           Sub (&sub)[2]) {
  constexpr int kWords = sizeof(Sub) / 4;
  struct Words {
    std::uint32_t w[kWords];
  };
  const Words mw = __builtin_bit_cast(Words, mine);
  Words w0;
  Words w1;
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
    const std::uint32_t o = IqSwap(mw.w[i]);
    w0.w[i] = h ? o : mw.w[i];
    w1.w[i] = h ? mw.w[i] : o;
  }
  sub[0] = __builtin_bit_cast(Sub, w0);
  sub[1] = __builtin_bit_cast(Sub, w1);
}

// grid (ceil(m / 128), tiles) for a gate/up pair and (ceil(m / 256), tiles)
// for one projection: tiles[y] is expert | (128-token tile << 16), over the
// compact rows [pad_bounds[e] + 128 j, +128) of rows_in (the activation row
// of each, -1 for padding) and rows_out (its output row). A pair writes
// silu(gate) * up.
template<WeightType kType, bool kPair>
__launch_bounds__(256) __global__
    void RoutedIqKernel(const std::uint8_t* __restrict__ w0,
                        const std::uint8_t* __restrict__ w1,
                        const std::uint16_t* __restrict__ x,
                        const std::int32_t* __restrict__ tiles,
                        const std::int32_t* __restrict__ pad_bounds,
                        const std::int32_t* __restrict__ rows_in,
                        const std::int32_t* __restrict__ rows_out,
                        _Float16* __restrict__ out, std::uint32_t m,
                        std::uint32_t k, std::uint32_t x_stride,
                        std::uint32_t out_stride) {
  using F = IqFormat<kType>;
  using Block = IqBlock<F::kWords>;
  constexpr int kTiles = kIqSlots / 16;         // 16-token product tiles
  constexpr int kParts = 256 / kIqSlots;        // threads staging one token
  constexpr int kVec = kIqStageK / kParts / 8;  // 16-byte words per thread
  constexpr bool kSwizzle = !F::kShareActivations;
  __shared__ typename F::Tables tables;
  __shared__ __attribute__((
      aligned(16))) _Float16 act[2][kIqSlots * kIqActPitch<kSwizzle>];
  __shared__ std::int32_t row_of[kIqSlots];

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xffff;
  const int begin = pad_bounds[expert] + (tile >> 16) * kIqSlots;
  const int bucket = pad_bounds[expert + 1] - begin;
  const int count = bucket < kIqSlots ? bucket : kIqSlots;
  const int live = (count + 15) / 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / 32;
  const int lane = tid % 32;
  const int h = lane / 16;
  F::Fill(tables, tid);
  if (tid < kIqSlots)
    row_of[tid] = tid < count ? rows_out[begin + tid] : -1;

  // Half-wave h holds the rows of projection h (gate or up), or the second
  // 16 rows of the one projection. Rows past m decode row m - 1 again and
  // are never stored.
  constexpr int kWaveRows = kPair ? 16 : 32;
  const std::uint32_t r_wave = blockIdx.x * 8 * kWaveRows + wave * kWaveRows;
  const std::uint32_t row = r_wave + (kPair ? 0 : 16 * h) + lane % 16;
  const std::uint64_t row_bytes = std::uint64_t{k} / 256 * F::kBytes;
  const std::uint8_t* own =
      (kPair && h ? w1 : w0) +
      (std::uint64_t{static_cast<std::uint32_t>(expert)} * m +
       (row < m ? row : m - 1)) *
          row_bytes;

  v8f acc[2][kTiles];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
      acc[p][t] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  // Activation staging: half of the stage (32 values) of one token per
  // thread, consecutive tokens in consecutive lanes. Stage parity picks the
  // buffer; the next stage is loaded before the current one's products and
  // stored after them, so one barrier per stage separates the writes from
  // both buffers' reads. Padding tokens keep whatever their rows held: their
  // columns are never stored, and product columns do not mix.
  const int st = tid % kIqSlots;
  const int as = kIqStageK / kParts * (tid / kIqSlots);  // first column
  const std::int32_t in_row = st < count ? rows_in[begin + st] : -1;
  const std::uint16_t* xs =
      in_row >= 0 ? x + static_cast<std::uint64_t>(in_row) * x_stride + as
                  : nullptr;
  IqWords4 next[kVec];
  if (xs != nullptr) {
#pragma unroll
    for (int c = 0; c < kVec; ++c)
      *reinterpret_cast<IqWords4*>(act[0] + IqActAt<kSwizzle>(st, as + 8 * c)) =
          reinterpret_cast<const IqWords4*>(xs)[c];
  }
  IqSync();

  // Weights: each lane loads its row's blocks one block ahead, realigns its
  // own block once, and swaps only the compact Sub across halves.
  const std::uint32_t blocks = k / 256;
  Block next_block = LoadIqBlock<F::kWords>(own);
  for (std::uint32_t sb = 0; sb < blocks; ++sb) {
    Block mine = next_block;
    if (sb + 1 < blocks)
      next_block =
          LoadIqBlock<F::kWords>(own + std::uint64_t{sb + 1} * F::kBytes);
    if constexpr (!F::kAligned)
      mine = RealignIqBlock(
          mine,
          static_cast<std::uint32_t>(
              (reinterpret_cast<std::uintptr_t>(own) + sb * F::kBytes) & 3));
#pragma unroll
    for (int stage = 0; stage < kIqStages; ++stage) {
      const std::uint32_t k_next = sb * 256 + (stage + 1) * kIqStageK;
      const bool more = xs != nullptr && k_next < k;
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          next[c] = reinterpret_cast<const IqWords4*>(xs + k_next)[c];
      }
      const _Float16* cur = act[stage % 2];
#pragma unroll
      for (int jj = 0; jj < kIqStageK / 32; ++jj) {
        typename F::Sub sub[2];
        ShareIqSub(F::At(mine, stage * (kIqStageK / 32) + jj), h, sub);
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          // Each half-wave decodes one of the two groups of a K16 step
          // (half h group 2 e2 + h) and takes the other from the opposite
          // half, so half 1 holds the step with its groups swapped; its
          // activation fragment is read swapped to match.
          v16h weights[2];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            std::uint32_t words[4];
            F::Decode(sub[p], e2, h, tables, words);
            weights[p] = __builtin_bit_cast(
                v16h, IqWords8{words[0], words[1], words[2], words[3],
                               IqSwap(words[0]), IqSwap(words[1]),
                               IqSwap(words[2]), IqSwap(words[3])});
          }
          const int kk = jj * 32 + e2 * 16;
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            if (t < live) {
              const int ar = t * 16 + lane % 16;
              const IqWords4 a0 = *reinterpret_cast<const IqWords4*>(
                  cur + IqActAt<kSwizzle>(ar, kk + 8 * h));
              IqWords4 a1;
              if constexpr (F::kShareActivations)
                a1 = IqWords4{IqSwap(a0.x), IqSwap(a0.y), IqSwap(a0.z),
                              IqSwap(a0.w)};
              else
                a1 = *reinterpret_cast<const IqWords4*>(
                    cur + IqActAt<kSwizzle>(ar, kk + 8 - 8 * h));
              const v16h tokens = __builtin_bit_cast(
                  v16h,
                  __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7));
#pragma unroll
              for (int p = 0; p < 2; ++p)
                acc[p][t] = IqWmma(weights[p], tokens, acc[p][t]);
            }
          }
        }
      }
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          *reinterpret_cast<IqWords4*>(
              act[1 - stage % 2] + IqActAt<kSwizzle>(st, as + 8 * c)) = next[c];
      }
      IqSync();
    }
  }

  // The weights are the product's first operand: accumulator element e of a
  // lane is (weight row 2 e + h, token lane % 16).
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live)
      continue;
    // A down projection's half stores the 16 rows of group h whole: its own
    // rows of that parity and the other half's, which arrive here before
    // the lanes of padding tokens leave.
    std::uint32_t even[4];
    std::uint32_t odd[4];
    if constexpr (!kPair) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t own =
            IqPackHalf2(h ? acc[1][t][2 * j] : acc[0][t][2 * j],
                        h ? acc[1][t][2 * j + 1] : acc[0][t][2 * j + 1]);
        const std::uint32_t theirs = IqSwap(
            IqPackHalf2(h ? acc[0][t][2 * j] : acc[1][t][2 * j],
                        h ? acc[0][t][2 * j + 1] : acc[1][t][2 * j + 1]));
        even[j] = h ? theirs : own;
        odd[j] = h ? own : theirs;
      }
    }
    const std::int32_t dst = row_of[t * 16 + lane % 16];
    if (dst < 0)
      continue;
    _Float16* o = out + static_cast<std::uint64_t>(dst) * out_stride;
    if constexpr (kPair) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const std::uint32_t r = r_wave + 2 * e + h;
        if (r < m) {
          const float gate = acc[0][t][e];
          o[r] = static_cast<_Float16>(acc[1][t][e] * gate * IqSigmoid(gate));
        }
      }
    } else {
      const std::uint32_t mine = r_wave + 16 * h;
      if (mine + 16 <= m) {
        auto* rows = reinterpret_cast<IqWords4At2*>(o + mine);
#pragma unroll
        for (int j = 0; j < 2; ++j)
          rows[j] = IqWords4{
              (even[2 * j] & 0xffffU) | (odd[2 * j] << 16),
              (even[2 * j] >> 16) | (odd[2 * j] & 0xffff0000U),
              (even[2 * j + 1] & 0xffffU) | (odd[2 * j + 1] << 16),
              (even[2 * j + 1] >> 16) | (odd[2 * j + 1] & 0xffff0000U)};
      }
      // A ragged last group goes row by row from the lanes that hold it.
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const std::uint32_t first = r_wave + 16 * p;
        if (first + 16 <= m)
          continue;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (first + 2 * e + h < m)
            o[first + 2 * e + h] = static_cast<_Float16>(acc[p][t][e]);
      }
    }
  }
}

template<WeightType kType, bool kPair>
void LaunchRoutedIq(const void* w0, const void* w1, const __half* x,
                    const std::int32_t* tiles, std::uint32_t n_tiles,
                    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
                    const std::int32_t* rows_out, __half* out, std::size_t m,
                    std::size_t k, hipStream_t stream, std::size_t x_stride,
                    std::size_t out_stride) {
  const std::size_t rows = kPair ? 128 : 256;
  const dim3 grid(static_cast<unsigned int>((m + rows - 1) / rows), n_tiles);
  hipLaunchKernelGGL(
      (RoutedIqKernel<kType, kPair>), grid, dim3(kThreads), 0, stream,
      static_cast<const std::uint8_t*>(w0),
      static_cast<const std::uint8_t*>(w1),
      reinterpret_cast<const std::uint16_t*>(x), tiles, pad_bounds, rows_in,
      rows_out, reinterpret_cast<_Float16*>(out), static_cast<std::uint32_t>(m),
      static_cast<std::uint32_t>(k),
      static_cast<std::uint32_t>(x_stride != 0 ? x_stride : k),
      static_cast<std::uint32_t>(out_stride != 0 ? out_stride : m));
}

/// Whole 256-weight blocks at word-aligned rows, read as 16-byte activation
/// chunks.
bool RoutedIqShape(const void* w, const __half* x, const __half* out,
                   std::uint32_t n_tiles, std::size_t m, std::size_t k,
                   std::size_t x_stride, std::size_t out_stride) {
  return w != nullptr && x != nullptr && out != nullptr && n_tiles != 0 &&
         m != 0 && m <= 0xffffffffU && k != 0 && k <= 0xffffffffU &&
         (x_stride == 0 ||
          (x_stride >= k && x_stride <= 0xffffffffU && x_stride % 8 == 0)) &&
         (out_stride == 0 || (out_stride >= m && out_stride <= 0xffffffffU)) &&
         k % 256 == 0 && reinterpret_cast<std::uintptr_t>(w) % 4 == 0 &&
         reinterpret_cast<std::uintptr_t>(x) % 16 == 0;
}

}  // namespace

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

bool RoutedIqGatedGemm(const void* gate, const void* up, WeightType type,
                       const __half* x, const std::int32_t* tiles,
                       std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                       const std::int32_t* rows_in,
                       const std::int32_t* rows_out, __half* out, std::size_t m,
                       std::size_t k, hipStream_t stream,
                       std::size_t x_stride) {
  if (!RoutedIqShape(gate, x, out, n_tiles, m, k, x_stride, 0) ||
      up == nullptr || reinterpret_cast<std::uintptr_t>(up) % 4 != 0)
    return false;
  switch (type) {
    case WeightType::kIQ2_XXS:
      LaunchRoutedIq<WeightType::kIQ2_XXS, true>(
          gate, up, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m, k,
          stream, x_stride, 0);
      return true;
    case WeightType::kIQ2_XS:
      LaunchRoutedIq<WeightType::kIQ2_XS, true>(gate, up, x, tiles, n_tiles,
                                                pad_bounds, rows_in, rows_out,
                                                out, m, k, stream, x_stride, 0);
      return true;
    case WeightType::kIQ2_S:
      LaunchRoutedIq<WeightType::kIQ2_S, true>(gate, up, x, tiles, n_tiles,
                                               pad_bounds, rows_in, rows_out,
                                               out, m, k, stream, x_stride, 0);
      return true;
    case WeightType::kIQ3_XXS:
      LaunchRoutedIq<WeightType::kIQ3_XXS, true>(
          gate, up, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m, k,
          stream, x_stride, 0);
      return true;
    default:
      return false;
  }
}

bool RoutedIqGemm(const void* w, WeightType type, const __half* x,
                  const std::int32_t* tiles, std::uint32_t n_tiles,
                  const std::int32_t* pad_bounds, const std::int32_t* rows_in,
                  const std::int32_t* rows_out, __half* out, std::size_t m,
                  std::size_t k, hipStream_t stream, std::size_t x_stride,
                  std::size_t out_stride) {
  if (!RoutedIqShape(w, x, out, n_tiles, m, k, x_stride, out_stride))
    return false;
  switch (type) {
    case WeightType::kIQ2_XXS:
      LaunchRoutedIq<WeightType::kIQ2_XXS, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    case WeightType::kIQ2_XS:
      LaunchRoutedIq<WeightType::kIQ2_XS, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    case WeightType::kIQ2_S:
      LaunchRoutedIq<WeightType::kIQ2_S, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    case WeightType::kIQ3_XXS:
      LaunchRoutedIq<WeightType::kIQ3_XXS, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    case WeightType::kIQ3_S:
      LaunchRoutedIq<WeightType::kIQ3_S, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    case WeightType::kIQ4_XS:
      LaunchRoutedIq<WeightType::kIQ4_XS, false>(
          w, nullptr, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
          k, stream, x_stride, out_stride);
      return true;
    default:
      return false;
  }
}

}  // namespace gufo::models::qwen4exp::rocm
