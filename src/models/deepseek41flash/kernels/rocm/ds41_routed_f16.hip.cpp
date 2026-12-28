// LLVM 24 (ROCm 10.1) generates gfx11 code with real-true16 by default and
// moves f16 values through register halves: the routed GEMMs take 13% and the
// dense ones 2.5% more time. The attribute covers every function defined from
// here on; the HIP math wrappers are included before this line and would not
// inline into it, so these kernels call the builtins directly.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

/* Batched routed-expert projections for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_XXS and MXFP4 weights (and IQ3_S and Q2_K down projections) on the
 * FP16 matrix cores. The activations are rounded to FP16 (11-bit mantissa,
 * against the 8-bit block quantization of MMQ's Q8_1 inputs) and each weight
 * decodes to FP16 with its sub-block scale folded in, so the K loop issues no
 * per-block scale arithmetic beside the matrix-core products; the products
 * accumulate in FP32.
 *
 * Work is listed by the host: `rows` holds the slots grouped by expert
 * (expert e owns rows[bounds[e] .. bounds[e + 1])), and each tile entry
 * (expert | index << 16) names 64 or 128 of them (the tile width, chosen per
 * call by ds41_v41_routed_tile_slots). A workgroup takes one tile and
 * 128 (gate/up pair) or 256 (single) weight rows; a wave holds 16 rows of
 * each pair projection, or 32 rows, as the B operand (lane = weight row), so
 * one decoded weight fragment feeds every live 16-slot tile and the stores
 * of a token's rows are contiguous. */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_mxfp4_rows.hpp"
#include "ds41_v41.h"
#include "mmq/ggml-common.h"

namespace {

typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kStageK = 64;             // activation values per LDS stage
constexpr int kStages = 256 / kStageK;  // stages per weight block
/* LDS activation rows in halves: padded by 16 bytes, or unpadded with
 * permuted chunks. */
template<bool kSwizzle>
constexpr int kActPitch = kSwizzle ? kStageK : kStageK + 8;
/* The LDS place of activation (row, col), col a multiple of 8. Swizzled, a
 * row's 16-byte chunks are permuted by the row's low bits, so the two halves
 * of a wave reading one tile's 16 rows at columns c and c + 8 land on distinct
 * banks; the padded rows conflict there, but the formats that read only one
 * column per lane (kShareActivations) keep them, as they ran slower swizzled
 * (IQ3_XXS +4%). */
template<bool kSwizzle>
__device__ __forceinline__ int act_at(int row, int col) {
  static_assert(kStageK / 8 == 8, "eight 16-byte chunks per row");
  if constexpr (kSwizzle)
    return row * kActPitch<kSwizzle> + (((col >> 3) ^ (row & 7)) << 3);
  else
    return row * kActPitch<kSwizzle> + col;
}

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

/* One FP16 matrix-core product on operands held as words. Through the
 * builtin's half16 type, every word of a freshly built operand passed
 * through a v_bfi_b32 copy (two per product) without real-true16. */
__device__ __forceinline__ float8 wmma_f16(u32x8 b, u32x8 a, float8 c) {
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(b), "v"(a));
  return c;
}

/* The words of one block from the aligned word at or below it: kWords words,
 * enough for a 2-byte aligned block, the last of which never crosses a page
 * the block does not reach. */
template<int kWords>
struct Raw {
  uint32_t w[kWords];
};

template<int kWords>
__device__ __forceinline__ Raw<kWords> load_raw(const uint8_t* p) {
  const auto* a = reinterpret_cast<const uint32_t*>(
      reinterpret_cast<uintptr_t>(p) & ~uintptr_t{3});
  Raw<kWords> b;
#pragma unroll
  for (int i = 0; i < kWords / 4; ++i) {
    const u32x4 v = reinterpret_cast<const u32x4*>(a)[i];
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

/* Words starting at the block itself, `shift` bytes past the aligned word. */
template<int kWords>
__device__ __forceinline__ Raw<kWords> realign(const Raw<kWords>& raw,
                                               uint32_t shift) {
  Raw<kWords> b;
#pragma unroll
  for (int i = 0; i + 1 < kWords; ++i)
    b.w[i] = __builtin_amdgcn_alignbyte(raw.w[i + 1], raw.w[i], shift);
  b.w[kWords - 1] = raw.w[kWords - 1] >> (8 * shift);
  return b;
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(lo), static_cast<_Float16>(hi)});
}

__device__ __forceinline__ float half_bits(uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xffffu)));
}

/* High bytes of the FP16 values of the IQ1 codebook (0, 1 and 2; the low
 * bytes are zero), one byte per weight in element order: each grid nibble
 * selects its byte from 0x00, 0x3c, 0x40. */
__device__ __forceinline__ uint2 iq1_high_bytes(uint32_t grid) {
  constexpr uint32_t kHigh = 0x00403c00u;
  return make_uint2(
      __builtin_amdgcn_perm(0u, kHigh, grid & 0x0f0f0f0fu),
      __builtin_amdgcn_perm(0u, kHigh, (grid >> 4) & 0x0f0f0f0fu));
}

/* Eight IQ1 weights as four half2: the codebook values n from their high
 * bytes, then scale n + bias. */
__device__ __forceinline__ void iq1_decode8(uint2 bytes, uint32_t affine,
                                            uint32_t* out) {
  const half2_t s = __builtin_bit_cast(half2_t, affine);
  const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
  const uint32_t p[4] = {__builtin_amdgcn_perm(bytes.x, 0u, 0x050c040cu),
                         __builtin_amdgcn_perm(bytes.x, 0u, 0x070c060cu),
                         __builtin_amdgcn_perm(bytes.y, 0u, 0x050c040cu),
                         __builtin_amdgcn_perm(bytes.y, 0u, 0x070c060cu)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __builtin_bit_cast(
        uint32_t, __builtin_bit_cast(half2_t, p[i]) * scale + bias);
}

/* Weight formats. Each gives its block size, the words loaded per block
 * (kAligned: blocks start on words), the LDS tables, the fields of one
 * 32-value sub-block (Sub) and the eight FP16 weights of group l of it.
 * kShareActivations: each half-wave reads its own 16 bytes of an activation
 * fragment and takes the other half's across lanes, trading LDS reads for
 * permutes; it pays for the IQ2 formats, whose 16-byte random codebook reads
 * load LDS, and costs the VALU-bound IQ1 ones. */
template<int kType>
struct Format;

/* IQ1_S (50 bytes): d, qs[32], qh[8] as u16. Group l of sub-block ib takes
 * codebook entry qs[4 ib + l] | ((qh[ib] >> 3 l) & 7) << 8; the sub-block
 * scale d (2 ((qh >> 12) & 7) + 1) and delta -1 +- 1/8 (qh bit 15) apply to
 * all four groups. */
template<>
struct Format<19> {
  static constexpr int kBytes = 50, kWords = 13;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint32_t grid[NGRID_IQ1S];
  };
  static __device__ void fill(Tables& t, int tid) {
    for (int i = tid; i < NGRID_IQ1S; i += 256)
      t.grid[i] = iq1s_grid_gpu[i];
  }
  struct Sub {
    uint32_t qs, qh, affine;
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const int byte = 34 + 2 * ib;
    const uint32_t qh = (b.w[byte / 4] >> (8 * (byte % 4))) & 0xffffu;
    const float scale =
        half_bits(b.w[0]) * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    const float delta =
        (qh & 0x8000u) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
    return {__builtin_amdgcn_alignbyte(b.w[ib + 1], b.w[ib], 2), qh,
            pack_half2(scale, scale * delta)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t idx =
        ((s.qs >> (8 * l)) & 0xffu) | (((s.qh >> (3 * l)) & 7u) << 8);
    iq1_decode8(iq1_high_bytes(t.grid[idx]), s.affine, out);
  }
};

/* IQ1_M (56 bytes): qs[32], qh[16], scales[8]. Group l of sub-block ib takes
 * codebook entry qs[4 ib + l] | (nibble & 7) << 8 with nibble l % 2 of
 * qh[2 ib + l / 2], whose bit 3 picks the delta; each 16 values (groups
 * 2e, 2e + 1) have a 3-bit scale, and the block's f16 d is spread over the
 * top nibbles of the four scale words. */
template<>
struct Format<29> {
  static constexpr int kBytes = 56, kWords = 14;
  static constexpr bool kAligned = true;
  static constexpr bool kShareActivations = false;
  using Tables = Format<19>::Tables;
  static __device__ void fill(Tables& t, int tid) { Format<19>::fill(t, tid); }
  struct Sub {
    uint32_t qs, qh, sc;
    float d;
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t s01 = b.w[12], s23 = b.w[13];
    const uint32_t d = ((s01 >> 12) & 0x000fu) | ((s01 >> 24) & 0x00f0u) |
                       ((s23 >> 4) & 0x0f00u) | ((s23 >> 16) & 0xf000u);
    const uint32_t sc =
        (b.w[12 + ib / 4] >> (16 * ((ib / 2) % 2))) >> (6 * (ib % 2));
    return {b.w[ib], (b.w[8 + ib / 2] >> (16 * (ib % 2))) & 0xffffu, sc,
            half_bits(d)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t nibble = (s.qh >> (4 * l)) & 0xfu;
    const uint32_t idx = ((s.qs >> (8 * l)) & 0xffu) | ((nibble & 7u) << 8);
    const float scale =
        s.d * static_cast<float>(2 * ((s.sc >> (3 * (l / 2))) & 7) + 1);
    const float delta = (nibble & 8u) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
    iq1_decode8(iq1_high_bytes(t.grid[idx]), pack_half2(scale, scale * delta),
                out);
  }
};

/* IQ2_XXS (66 bytes): d, qs[32] as u16. Sub-block ib holds four codebook
 * bytes (group l's eight magnitudes) and a word of four 7-bit sign indices
 * plus a 4-bit scale: weight = d (1/2 + s) / 4 * +-magnitude. Every byte in
 * iq2xxs/xs/s_grid is one of {0x08, 0x19, 0x2b} (exact FP16 {0x4800, 0x4e40,
 * 0x5160}), so the LDS codebook stores compact 8-byte {0, 1, 2} indices
 * (halving random LDS traffic and fitting 4 WGs/WGP on IQ2_S) and signs as
 * eight 0x00/0x80 bytes. */
template<>
struct Format<16> {
  static constexpr int kBytes = 66, kWords = 17;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[256];
    uint2 signs[128];
  };
  /* Codebook entries as eight {0, 1, 2} magnitude-selector bytes. */
  static __device__ void fill_grid(uint2* grid, const uint64_t* src, int n,
                                   int tid) {
    for (int i = tid; i < n; i += 256) {
      const uint64_t g = src[i];
      uint32_t w[2] = {0, 0};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t b = static_cast<uint32_t>((g >> (8 * j)) & 0xffu);
        const uint32_t idx = b == 0x08u ? 0u : (b == 0x19u ? 1u : 2u);
        w[j / 4] |= idx << (8 * (j % 4));
      }
      grid[i] = make_uint2(w[0], w[1]);
    }
  }
  /* Sign indices as eight bytes, 0x80 for a negative weight. */
  static __device__ void fill_signs(uint2* signs, int tid) {
    if (tid < 128) {
      const uint32_t bits = ksigns_iq2xs[tid];
      uint32_t w[2] = {0, 0};
#pragma unroll
      for (int j = 0; j < 8; ++j)
        w[j / 4] |= ((bits >> j) & 1u) << (8 * (j % 4) + 7);
      signs[tid] = make_uint2(w[0], w[1]);
    }
  }
  static __device__ void fill(Tables& t, int tid) {
    fill_grid(t.grid, iq2xxs_grid, 256, tid);
    fill_signs(t.signs, tid);
  }
  /* Eight weights: expand {0, 1, 2} selectors to exact FP16 {8, 25, 43}
   * ({0x4800, 0x4e40, 0x5160}), XOR sign bytes onto the high bytes, and
   * multiply by the half2 scale. */
  static __device__ __forceinline__ void apply(uint2 g, uint2 sg,
                                               uint32_t scale_bits,
                                               uint32_t* out) {
    constexpr uint32_t kHi = 0x00514e48u;
    constexpr uint32_t kLo = 0x00604000u;
    const uint32_t hi0 = __builtin_amdgcn_perm(0u, kHi, g.x) ^ sg.x;
    const uint32_t hi1 = __builtin_amdgcn_perm(0u, kHi, g.y) ^ sg.y;
    const uint32_t lo0 = __builtin_amdgcn_perm(0u, kLo, g.x);
    const uint32_t lo1 = __builtin_amdgcn_perm(0u, kLo, g.y);
    const half2_t scale = __builtin_bit_cast(half2_t, scale_bits);
    const uint32_t gw[4] = {__builtin_amdgcn_perm(hi0, lo0, 0x05010400u),
                            __builtin_amdgcn_perm(hi0, lo0, 0x07030602u),
                            __builtin_amdgcn_perm(hi1, lo1, 0x05010400u),
                            __builtin_amdgcn_perm(hi1, lo1, 0x07030602u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(uint32_t,
                                  __builtin_bit_cast(half2_t, gw[i]) * scale);
  }
  /* Eight weights from pre-expanded FP16 magnitudes (used by IQ3_XXS). */
  static __device__ __forceinline__ void apply_f16(uint4 g, uint2 sg,
                                                   uint32_t scale_bits,
                                                   uint32_t* out) {
    const half2_t scale = __builtin_bit_cast(half2_t, scale_bits);
    const uint32_t gw[4] = {
        g.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x010c000cu),
        g.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x030c020cu),
        g.z ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x050c040cu),
        g.w ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x070c060cu)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(uint32_t,
                                  __builtin_bit_cast(half2_t, gw[i]) * scale);
  }
  struct Sub {
    uint32_t idx, aux;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2);
    const float scale =
        half_bits(b.w[0]) * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    return {__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2), aux,
            pack_half2(scale, scale)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint2 g = t.grid[(s.idx >> (8 * l)) & 0xffu];
    apply(g, t.signs[(s.aux >> (7 * l)) & 127u], s.scale, out);
  }
};

/* IQ2_XS (74 bytes): d, qs[32] as u16 and eight scale bytes. Each
 * 32-value sub-block has four 9-bit codebook indices and four 7-bit sign
 * indices. The low and high scale nibbles apply to two groups each. */
template<>
struct Format<17> {
  static constexpr int kBytes = 74, kWords = 19;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[512];
    uint2 signs[128];
  };
  static __device__ void fill(Tables& t, int tid) {
    Format<16>::fill_grid(t.grid, iq2xs_grid, 512, tid);
    Format<16>::fill_signs(t.signs, tid);
  }
  struct Sub {
    uint32_t qs[2], scale[2];
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t sc = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const float d = half_bits(b.w[0]) * 0.25f;
    const float lo = d * (0.5f + static_cast<float>(sc & 15u));
    const float hi = d * (0.5f + static_cast<float>(sc >> 4));
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            {pack_half2(lo, lo), pack_half2(hi, hi)}};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t q = (s.qs[l / 2] >> (16 * (l % 2))) & 0xffffu;
    const uint2 g = t.grid[q & 511u];
    Format<16>::apply(g, t.signs[q >> 9], s.scale[l / 2], out);
  }
};

/* IQ2_S (82 bytes): d, qs[32], signs[32], qh[8] and eight scale bytes. Group
 * l of sub-block ib takes codebook entry qs[4 ib + l] | ((qh[ib] >> 2 l) & 3)
 * << 8 of 1024 with the sign byte signs[4 ib + l] (a bit mask, not an index);
 * the scale nibbles apply as in IQ2_XS. */
template<>
struct Format<22> {
  static constexpr int kBytes = 82, kWords = 21;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint2 grid[1024];
    uint2 signs[256];
  };
  static __device__ void fill(Tables& t, int tid) {
    Format<16>::fill_grid(t.grid, iq2s_grid, 1024, tid);
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j)
      w[j / 4] |= ((uint32_t)(tid >> j) & 1u) << (8 * (j % 4) + 7);
    t.signs[tid] = make_uint2(w[0], w[1]);
  }
  struct Sub {
    uint32_t qs, signs, qh, scale[2];
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t qh = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const uint32_t sc = (b.w[(74 + ib) / 4] >> (8 * ((74 + ib) % 4))) & 0xffu;
    const float d = half_bits(b.w[0]) * 0.25f;
    const float lo = d * (0.5f + static_cast<float>(sc & 15u));
    const float hi = d * (0.5f + static_cast<float>(sc >> 4));
    return {__builtin_amdgcn_alignbyte(b.w[ib + 1], b.w[ib], 2),
            __builtin_amdgcn_alignbyte(b.w[ib + 9], b.w[ib + 8], 2),
            qh,
            {pack_half2(lo, lo), pack_half2(hi, hi)}};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t idx =
        ((s.qs >> (8 * l)) & 0xffu) | (((s.qh >> (2 * l)) & 3u) << 8);
    Format<16>::apply(t.grid[idx], t.signs[(s.signs >> (8 * l)) & 0xffu],
                      s.scale[l / 2], out);
  }
};

/* IQ3_XXS (98 bytes): d, 64 codebook bytes (eight per sub-block) and per
 * sub-block a word of four 7-bit sign indices plus a 4-bit scale: weight =
 * d (1/2 + s) / 2 * +-magnitude. Group l takes entries 2 l and 2 l + 1 of
 * its sub-block, four magnitudes each; the LDS codebook holds each entry as
 * four FP16 magnitudes. */
template<>
struct Format<18> {
  static constexpr int kBytes = 98, kWords = 25;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[256];
    uint2 signs[128];
  };
  static __device__ void fill(Tables& t, int tid) {
    const uint32_t g = iq3xxs_grid[tid];
    t.grid[tid] = make_uint2(pack_half2(static_cast<float>(g & 0xffu),
                                        static_cast<float>((g >> 8) & 0xffu)),
                             pack_half2(static_cast<float>((g >> 16) & 0xffu),
                                        static_cast<float>(g >> 24)));
    Format<16>::fill_signs(t.signs, tid);
  }
  struct Sub {
    uint32_t q[2], aux;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[17 + ib], b.w[16 + ib], 2);
    const float scale =
        half_bits(b.w[0]) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            aux,
            pack_half2(scale, scale)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t q = s.q[l / 2] >> (16 * (l % 2));
    const uint2 g0 = t.grid[q & 0xffu], g1 = t.grid[(q >> 8) & 0xffu];
    Format<16>::apply_f16(make_uint4(g0.x, g0.y, g1.x, g1.y),
                          t.signs[(s.aux >> (7 * l)) & 127u], s.scale, out);
  }
};

/* IQ3_S (110 bytes): d, qs[64], qh[8], signs[32], scales[4]. Sub-block ib
 * has eight codebook bytes, a qh byte whose bit 2 l and 2 l + 1 extend the
 * two entries of group l to nine bits, four sign bytes (a bit mask per group)
 * and the scale nibble ib % 2 of scales[ib / 2]: weight = d (1 + 2 s) *
 * +-magnitude. */
template<>
struct Format<21> {
  static constexpr int kBytes = 110, kWords = 28;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[512];
    uint2 signs[256];
  };
  static __device__ void fill(Tables& t, int tid) {
    for (int i = tid; i < 512; i += 256) {
      const uint32_t g = iq3s_grid[i];
      t.grid[i] = make_uint2(pack_half2(static_cast<float>(g & 0xffu),
                                        static_cast<float>((g >> 8) & 0xffu)),
                             pack_half2(static_cast<float>((g >> 16) & 0xffu),
                                        static_cast<float>(g >> 24)));
    }
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j)
      w[j / 4] |= ((uint32_t)(tid >> j) & 1u) << (8 * (j % 4) + 7);
    t.signs[tid] = make_uint2(w[0], w[1]);
  }
  struct Sub {
    uint32_t q[2], qh, signs;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t qh = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const uint32_t sc =
        (b.w[(106 + ib / 2) / 4] >> (8 * ((106 + ib / 2) % 4))) >>
        (4 * (ib % 2));
    const float scale =
        half_bits(b.w[0]) * static_cast<float>(1 + 2 * (sc & 15u));
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            qh,
            __builtin_amdgcn_alignbyte(b.w[19 + ib], b.w[18 + ib], 2),
            pack_half2(scale, scale)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t q = s.q[l / 2] >> (16 * (l % 2));
    const uint2 g0 = t.grid[(q & 0xffu) | ((s.qh << (8 - 2 * l)) & 0x100u)];
    const uint2 g1 =
        t.grid[((q >> 8) & 0xffu) | ((s.qh << (7 - 2 * l)) & 0x100u)];
    Format<16>::apply_f16(make_uint4(g0.x, g0.y, g1.x, g1.y),
                          t.signs[(s.signs >> (8 * l)) & 0xffu], s.scale, out);
  }
};

/* Q2_K (84 bytes, word aligned): scales[16], qs[64], d, dmin. Sub-block ib
 * (half ib / 4 of the block, bit pair ib % 4 of its 32 code bytes) has two
 * 16-value scale bytes: weight = d (sc & 15) q - dmin (sc >> 4). Group l
 * reads code bytes 8 l .. 8 l + 7 of its half; each code picks the high
 * byte of its FP16 value (0, 1, 2, 3) by permute, as the IQ1 decode does,
 * then one FMA per pair applies the scale and offset. */
template<>
struct Format<10> {
  static constexpr int kBytes = 84, kWords = 21;
  static constexpr bool kAligned = true;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint32_t unused;
  };
  static __device__ void fill(Tables&, int) {}
  struct Sub {
    uint32_t q[8], affine[2];
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const float d = half_bits(b.w[20]), dmin = half_bits(b.w[20] >> 16);
    const uint32_t shift = 2 * (ib % 4);
    Sub s;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      s.q[i] = (b.w[4 + 8 * (ib / 4) + i] >> shift) & 0x03030303u;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t sc =
          (b.w[(2 * ib + p) / 4] >> (8 * ((2 * ib + p) % 4))) & 0xffu;
      s.affine[p] = pack_half2(d * static_cast<float>(sc & 15u),
                               -dmin * static_cast<float>(sc >> 4));
    }
    return s;
  }
  /* l is a lane-dependent group, so the words are selected, not indexed:
   * an indexed read moved the code words to scratch memory (+50% time). */
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables&, uint32_t* out) {
    constexpr uint32_t kHigh = 0x42403c00u;  // FP16 0, 1, 2, 3: high bytes
    const uint32_t q0 = l == 0   ? s.q[0]
                        : l == 1 ? s.q[2]
                        : l == 2 ? s.q[4]
                                 : s.q[6];
    const uint32_t q1 = l == 0   ? s.q[1]
                        : l == 1 ? s.q[3]
                        : l == 2 ? s.q[5]
                                 : s.q[7];
    const uint2 bytes = make_uint2(__builtin_amdgcn_perm(0u, kHigh, q0),
                                   __builtin_amdgcn_perm(0u, kHigh, q1));
    iq1_decode8(bytes, l < 2 ? s.affine[0] : s.affine[1], out);
  }
};

/* MXFP4 (17-byte blocks of 32: an E8M0 exponent, then 16 qs bytes with value
 * j in the low nibble of byte j and value j + 16 in its high nibble), eight
 * blocks per 136-byte, word-aligned 256-value block. Sub-block ib is MXFP4
 * block ib. Every E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} is an FP16
 * value with a zero low byte, so one byte permute gives four high bytes and
 * the code's top bit is the FP16 sign; the power-of-two scale 2^(e - 127)
 * multiplies them exactly while it stays within FP16 (2^-24 .. 2^13). */
template<>
struct Format<39> {
  static constexpr int kBytes = 136, kWords = 34;
  static constexpr bool kAligned = true;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint32_t unused;
  };
  static __device__ void fill(Tables&, int) {}
  struct Sub {
    uint32_t q0, q1, q2, q3, affine;
  };
  static __device__ __forceinline__ uint32_t word_at(const Raw<kWords>& b,
                                                     int q) {
    return q % 4 == 0
               ? b.w[q / 4]
               : __builtin_amdgcn_alignbyte(b.w[q / 4 + 1], b.w[q / 4], q % 4);
  }
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const int off = 17 * ib;  // ib is unrolled: every shift is a constant
    const uint32_t e = (b.w[off / 4] >> (8 * (off % 4))) & 0xffu;
    const float scale =
        __builtin_bit_cast(float, e ? e << 23 : 0x00400000u);  // 2^(e - 127)
    return {word_at(b, off + 1), word_at(b, off + 5), word_at(b, off + 9),
            word_at(b, off + 13), pack_half2(scale, 0.0f)};
  }
  /* FP16 high bytes of the eight codes in a word's low nibbles: the E2M1
   * magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} with the code's top bit as sign.
   * Each magnitude is exact in FP16 with a zero low byte. */
  static __device__ __forceinline__ uint32_t high_bytes(uint32_t nibbles) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u,
                                 nibbles & 0x07070707u) |
           ((nibbles & 0x08080808u) << 4);
  }
  /* Group l: values 8 l .. 8 l + 7, the low nibbles of qs bytes 0-7 (l 0)
   * and 8-15 (l 1), then their high nibbles (l 2, 3). */
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables&, uint32_t* out) {
    /* A mask select (v_bfi_b32): a conditional pick became a load from a
     * picked address, which moved the shared sub-blocks to scratch. */
    const uint32_t odd = 0u - (uint32_t)(l & 1);
    const uint32_t a = (s.q2 & odd) | (s.q0 & ~odd);
    const uint32_t b = (s.q3 & odd) | (s.q1 & ~odd);
    const uint32_t shift = l >= 2 ? 4u : 0u;
    const uint2 bytes =
        make_uint2(high_bytes(a >> shift), high_bytes(b >> shift));
    iq1_decode8(bytes, s.affine, out);
  }
};

/* MXFP4 with a row's exponents after its codes (ds41_mxfp4_rows.hpp). */
template<>
struct Format<DS41_V41_MXFP4_ROWS> : Format<39> {
  static constexpr int kBytes = 128, kWords = 32;
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib,
                                            uint32_t exponent) {
    return {b.w[4 * ib], b.w[4 * ib + 1], b.w[4 * ib + 2], b.w[4 * ib + 3],
            pack_half2(__builtin_bit_cast(float, exponent << 23), 0.0f)};
  }
};

/* Sub-blocks of a lane's row, and the bytes from one row to the next. Block(sb)
 * is what the sub-blocks need beside block sb's own bytes: Load reads it for
 * the row, and Fill puts it in the workgroup's `Shared`. */
template<int kType>
struct RowReader {
  using F = Format<kType>;
  struct Shared {};
  struct Loaded {};
  static __device__ __forceinline__ uint32_t Bytes(uint32_t blocks) {
    return blocks * F::kBytes;
  }
  static __device__ __forceinline__ Loaded Load(const uint8_t*, uint32_t) {
    return {};
  }
  static __device__ __forceinline__ void Fill(Shared&, const Loaded&,
                                              uint32_t) {}
  static __device__ __forceinline__ uint32_t Block(const Shared&, uint32_t) {
    return 0;
  }
  static __device__ __forceinline__ typename F::Sub Sub(
      const Raw<F::kWords>& block, uint32_t, int ib) {
    return F::sub(block, ib);
  }
};
/* A block's eight exponents in three-bit fields, and above them the lowest one
 * of the row. In LDS, as a tile of 128 slots leaves no registers for the
 * row's. */
template<>
struct RowReader<DS41_V41_MXFP4_ROWS> {
  using F = Format<DS41_V41_MXFP4_ROWS>;
  struct Shared {
    uint32_t exponents[DS41_V41_MXFP4_ROWS_K / 256][256];
  };
  struct Loaded {
    ds41_mxfp4_rows::Exponents tasks[8];
  };
  static __device__ __forceinline__ uint32_t Bytes(uint32_t blocks) {
    return ds41_mxfp4_rows::RowBytes(blocks);
  }
  static __device__ __forceinline__ Loaded Load(const uint8_t* row,
                                                uint32_t blocks) {
    Loaded loaded;
#pragma unroll
    for (int t = 0; t < 8; ++t)
      loaded.tasks[t] = ds41_mxfp4_rows::Load(row, blocks, t);
    return loaded;
  }
  static __device__ __forceinline__ void Fill(Shared& shared,
                                              const Loaded& loaded,
                                              uint32_t blocks) {
    for (uint32_t sb = 0; sb < blocks; ++sb) {
      uint32_t word = loaded.tasks[0].base << 24;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        word |= loaded.tasks[t].Above(sb) << (3 * t);
      shared.exponents[sb][threadIdx.x] = word;
    }
  }
  static __device__ __forceinline__ uint32_t Block(const Shared& shared,
                                                   uint32_t sb) {
    return shared.exponents[sb][threadIdx.x];
  }
  static __device__ __forceinline__ F::Sub Sub(const Raw<F::kWords>& block,
                                               uint32_t exponents, int ib) {
    return F::sub(block, ib,
                  (exponents >> 24) + ((exponents >> (3 * ib)) & 7u));
  }
};

/* Lane L's word from lane L ^ 16, without the destination's old value
 * (fetch-inactive and bound-control set; every lane is active here), so no
 * register is copied for it before each permute. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template<typename Sub>
__device__ __forceinline__ void share_sub(const Sub& mine, int h,
                                          Sub (&sub)[2]) {
  constexpr int kWords = sizeof(Sub) / 4;
  struct Words {
    uint32_t w[kWords];
  };
  const Words mw = __builtin_bit_cast(Words, mine);
  Words w0, w1;
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
    const uint32_t o = other_half(mw.w[i]);
    w0.w[i] = h ? o : mw.w[i];
    w1.w[i] = h ? mw.w[i] : o;
  }
  sub[0] = __builtin_bit_cast(Sub, w0);
  sub[1] = __builtin_bit_cast(Sub, w1);
}

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

/* kRanged builds the ranged, sorted variant (TP2 prefill); the full-range
 * build is the one-host kernel as it was. */
template<int kType, int kSlots, bool kPair, bool kHalfOut, bool kRanged>
__global__ __launch_bounds__(256) void routed_f16_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* const* __restrict__ w0_table,
    const uint8_t* const* __restrict__ w1_table, uint64_t expert_bytes,
    const uint16_t* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k, int32_t lo,
    int32_t hi, int sorted, uint32_t y_stride) {
  using F = Format<kType>;
  using Block = Raw<F::kWords>;
  constexpr int kTiles = kSlots / 16;         // 16-slot product tiles per tile
  constexpr int kParts = 256 / kSlots;        // threads staging one slot
  constexpr int kVec = kStageK / kParts / 8;  // 16-byte words per thread
  __shared__ typename F::Tables tables;
  using Row = RowReader<kType>;
  __shared__ typename Row::Shared row_shared;
  constexpr bool kSwizzle = !F::kShareActivations;
  __shared__ __attribute__((
      aligned(16))) _Float16 act[2][kSlots * kActPitch<kSwizzle>];
  __shared__ int32_t slot_of[kSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;  // unused entries in a bounded device-planned grid
  const int expert = tile & 0xffff;
  const int t0 = (tile >> 16) * kSlots;
  const int begin = bounds[expert] + t0;
  const int count =
      kSlots < bounds[expert + 1] - begin ? kSlots : bounds[expert + 1] - begin;
  /* A ranged call takes the tiles that hold positions [lo, hi) of `rows`
   * and stores only those; a tile across a range end is computed by both
   * calls, with the same products. */
  if (kRanged && (begin + count <= lo || begin >= hi))
    return;
  const int live = (count + 15) / 16;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  F::fill(tables, tid);
  if (tid < kSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;

  constexpr int kWaveRows = kPair ? 16 : 32;
  const uint32_t r_wave = blockIdx.x * 8 * kWaveRows + wave * kWaveRows;
  const uint64_t row_bytes = Row::Bytes(k / 256);
  const uint8_t* wp[2];
  uint32_t row[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    row[p] = r_wave + (kPair ? 0 : 16 * p) + lane % 16;
    const uint8_t* base;
    if (kPair && p)
      base = w1_table ? w1_table[expert] : w1 + (uint64_t)expert * expert_bytes;
    else
      base = w0_table ? w0_table[expert] : w0 + (uint64_t)expert * expert_bytes;
    wp[p] = base + (uint64_t)(row[p] < m ? row[p] : m - 1) * row_bytes;
  }

  float8 acc[2][kTiles];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
      acc[p][t] = float8{};

  /* Activation staging: a quarter of the stage (32 values) of one slot per
   * thread, consecutive slots in consecutive lanes. Stage `half` of each
   * block lives in buffer `half`; the next stage is loaded before the
   * current one's products and stored after them, so one barrier per stage
   * separates the writes from both buffers' reads. */
  const int st = tid % kSlots, sq = tid / kSlots;
  __syncthreads();
  const int32_t s_slot = slot_of[st];
  /* Sorted single projections read activation rows by position in `rows`
   * (the sorted gate/up output) instead of by slot. */
  const int64_t x_row = kRanged && !kPair && sorted
                            ? (int64_t)begin + st
                            : (int64_t)(s_slot / (int)x_div);
  const uint16_t* xs =
      s_slot >= 0 ? x + (uint64_t)x_row * k + kStageK / kParts * sq : nullptr;
  const int as = kStageK / kParts * sq;  // column of the first word
  const int h = lane / 16;
  const uint8_t* own = h ? wp[1] : wp[0];
  const uint32_t blocks = k / 256;
  const typename Row::Loaded loaded = Row::Load(own, blocks);
  u32x4 next[kVec];
  if (xs) {
#pragma unroll
    for (int c = 0; c < kVec; ++c)
      *reinterpret_cast<u32x4*>(act[0] + act_at<kSwizzle>(st, as + 8 * c)) =
          reinterpret_cast<const u32x4*>(xs)[c];
  }
  __syncthreads();

  /* Weights: half-wave h loads the blocks of projection h (gate or up, or
   * the second 16 rows) one block ahead, realigns its own block once, and
   * swaps only the compact 3-5 word Sub across halves. Ordinary loads: the
   * 50-byte blocks share cache lines with the next block, which nontemporal
   * loads fetched again from DRAM. */
  Block next_blk = load_raw<F::kWords>(own);
  Row::Fill(row_shared, loaded, blocks);
  uint32_t next_beside = Row::Block(row_shared, 0);
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    Block mine = next_blk;
    const uint32_t beside = next_beside;
    if (sb + 1 < blocks) {
      next_blk = load_raw<F::kWords>(own + (uint64_t)(sb + 1) * F::kBytes);
      next_beside = Row::Block(row_shared, sb + 1);
    }
    if constexpr (!F::kAligned)
      mine = realign(mine,
                     (reinterpret_cast<uintptr_t>(own) + sb * F::kBytes) & 3);
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
      const uint32_t k_next = sb * 256 + (stage + 1) * kStageK;
      const bool more = xs && k_next < k;
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          next[c] = reinterpret_cast<const u32x4*>(xs + k_next)[c];
      }
      const _Float16* cur = act[stage % 2];
#pragma unroll
      for (int jj = 0; jj < kStageK / 32; ++jj) {
        const int ib = stage * (kStageK / 32) + jj;
        typename F::Sub sub[2];
        share_sub(Row::Sub(mine, beside, ib), h, sub);
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          /* Each half-wave decodes one of the two groups (half h group
           * 2 e2 + h) and takes the other from the opposite half, so
           * half 1 holds the K16 step with its two groups swapped; its
           * activation fragment is read swapped to match. */
          u32x8 b[2];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint32_t words[4];
            F::decode(sub[p], 2 * e2 + h, tables, words);
            b[p] = u32x8{words[0],
                         words[1],
                         words[2],
                         words[3],
                         other_half(words[0]),
                         other_half(words[1]),
                         other_half(words[2]),
                         other_half(words[3])};
          }
          const int kk = jj * 32 + e2 * 16;
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            if (t < live) {
              const int ar = t * 16 + lane % 16;
              const u32x4 a0 = *reinterpret_cast<const u32x4*>(
                  cur + act_at<kSwizzle>(ar, kk + 8 * h));
              u32x4 a1;
              if constexpr (F::kShareActivations)
                a1 = u32x4{other_half(a0.x), other_half(a0.y), other_half(a0.z),
                           other_half(a0.w)};
              else
                a1 = *reinterpret_cast<const u32x4*>(
                    cur + act_at<kSwizzle>(ar, kk + 8 - 8 * h));
              const u32x8 a =
                  __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7);
#pragma unroll
              for (int p = 0; p < 2; ++p)
                acc[p][t] = wmma_f16(b[p], a, acc[p][t]);
            }
          }
        }
      }
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          *reinterpret_cast<u32x4*>(act[1 - stage % 2] +
                                    act_at<kSwizzle>(st, as + 8 * c)) = next[c];
      }
      lds_barrier();
    }
  }

  /* The weights are the product's first operand: accumulator element e of a
   * lane is (weight row 2 e + lane / 16, slot lane % 16). Half 1 holds each
   * K16 step with its groups swapped, so a value's sum order follows the
   * parity of its weight row; with the slots there it followed the route's
   * place in its expert's list, which changes with the batch (E114). */
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live)
      continue;
    const int32_t slot = slot_of[t * 16 + lane % 16];
    const int32_t pos = begin + t * 16 + lane % 16;
    if (slot < 0 || (kRanged && (pos < lo || pos >= hi)))
      continue;
    /* Sorted gate/up pairs store each row at its position in `rows`. */
    const uint64_t y_row =
        kRanged && kPair && sorted ? (uint64_t)pos : (uint64_t)slot;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t r = r_wave + 2 * e + lane / 16;
      if constexpr (kPair) {
        if (r >= m)
          continue;
        float g = finite_or_zero(acc[0][t][e]),
              u = finite_or_zero(acc[1][t][e]);
        if (limit > 1.0e-6f) {
          g = __builtin_fminf(g, limit);
          u = __builtin_fminf(__builtin_fmaxf(u, -limit), limit);
        }
        const float v = g /
                        (1.0f + __builtin_amdgcn_exp2f(0x1.715476p+0f * -g)) *
                        u * route_w[slot];
        if constexpr (kHalfOut)
          static_cast<_Float16*>(y)[y_row * (kRanged ? y_stride : m) + r] =
              static_cast<_Float16>(v);
        else
          static_cast<float*>(y)[y_row * m + r] = v;
      } else {
#pragma unroll
        for (int p = 0; p < 2; ++p)
          if (r + 16 * p < m)
            static_cast<float*>(y)[(uint64_t)slot * m + r + 16 * p] =
                finite_or_zero(acc[p][t][e]);
      }
    }
  }
}

template<int kType, int kSlots>
void launch_routed(const uint8_t* w, const uint8_t* w_up,
                   const uint8_t* const* w_table,
                   const uint8_t* const* w_up_table, uint64_t expert_bytes,
                   const uint16_t* x, uint32_t x_div, const int32_t* rows,
                   const int32_t* bounds, const int32_t* tiles,
                   uint32_t n_tiles, const float* route_w, float limit, void* y,
                   int y_half, uint32_t m, uint32_t k, int32_t lo, int32_t hi,
                   int sorted, uint32_t y_stride) {
  /* IQ3_S serves down projections only: ds41_v41_routed_f16 refuses it a
   * w_up. A full-range, unsorted call runs the one-host build. */
  const bool ranged = lo > 0 || hi < INT32_MAX || sorted;
  if (w_up && y_half && ranged)
    routed_f16_kernel<kType, kSlots, true, true, true>
        <<<dim3((m + 127) / 128, n_tiles), 256>>>(
            w, w_up, w_table, w_up_table, expert_bytes, x, x_div, rows, bounds,
            tiles, route_w, limit, y, m, k, lo, hi, sorted, y_stride);
  else if (w_up && y_half)
    routed_f16_kernel<kType, kSlots, true, true, false>
        <<<dim3((m + 127) / 128, n_tiles), 256>>>(
            w, w_up, w_table, w_up_table, expert_bytes, x, x_div, rows, bounds,
            tiles, route_w, limit, y, m, k, lo, hi, sorted, y_stride);
  else if (w_up)
    routed_f16_kernel<kType, kSlots, true, false, false>
        <<<dim3((m + 127) / 128, n_tiles), 256>>>(
            w, w_up, w_table, w_up_table, expert_bytes, x, x_div, rows, bounds,
            tiles, route_w, limit, y, m, k, lo, hi, sorted, y_stride);
  else if (ranged)
    routed_f16_kernel<kType, kSlots, false, false, true>
        <<<dim3((m + 255) / 256, n_tiles), 256>>>(
            w, nullptr, w_table, w_up_table, expert_bytes, x, x_div, rows,
            bounds, tiles, nullptr, 0.0f, y, m, k, lo, hi, sorted, y_stride);
  else
    routed_f16_kernel<kType, kSlots, false, false, false>
        <<<dim3((m + 255) / 256, n_tiles), 256>>>(
            w, nullptr, w_table, w_up_table, expert_bytes, x, x_div, rows,
            bounds, tiles, nullptr, 0.0f, y, m, k, lo, hi, sorted, y_stride);
}

template<int kType>
void launch_routed(uint32_t tile_slots, const uint8_t* w, const uint8_t* w_up,
                   const uint8_t* const* w_table,
                   const uint8_t* const* w_up_table, uint64_t expert_bytes,
                   const uint16_t* x, uint32_t x_div, const int32_t* rows,
                   const int32_t* bounds, const int32_t* tiles,
                   uint32_t n_tiles, const float* route_w, float limit, void* y,
                   int y_half, uint32_t m, uint32_t k, int32_t lo, int32_t hi,
                   int sorted, uint32_t y_stride) {
  if (tile_slots == 128)
    launch_routed<kType, 128>(w, w_up, w_table, w_up_table, expert_bytes, x,
                              x_div, rows, bounds, tiles, n_tiles, route_w,
                              limit, y, y_half, m, k, lo, hi, sorted, y_stride);
  else
    launch_routed<kType, 64>(w, w_up, w_table, w_up_table, expert_bytes, x,
                             x_div, rows, bounds, tiles, n_tiles, route_w,
                             limit, y, y_half, m, k, lo, hi, sorted, y_stride);
}

}  // namespace

extern "C" int ds41_v41_routed_f16_range(
    int type, const void* w, const void* w_up, uint64_t expert_bytes,
    const uint16_t* x, uint32_t x_div, const int32_t* rows,
    const int32_t* bounds, const int32_t* tiles, uint32_t n_tiles,
    uint32_t tile_slots, const float* route_w, float limit, void* y, int y_half,
    uint32_t m, uint32_t k, const void* const* w_table,
    const void* const* w_up_table, int32_t lo, int32_t hi, int sorted,
    uint32_t y_stride) {
  /* A gate/up pair with FP32 output has no ranged build. */
  const bool ranged = lo > 0 || hi < INT32_MAX || sorted;
  if (y_stride != 0 && (y_stride < m || !ranged || w_up == nullptr))
    return 1;
  if (y_stride == 0)
    y_stride = m;
  if (k % 256 != 0 || n_tiles == 0 || x_div == 0 || lo >= hi ||
      (ranged && w_up != nullptr && !y_half) ||
      (tile_slots != 64 && tile_slots != 128))
    return 1;
  const auto* a = static_cast<const uint8_t*>(w);
  const auto* b = static_cast<const uint8_t*>(w_up);
  const auto* ta = reinterpret_cast<const uint8_t* const*>(w_table);
  const auto* tb = reinterpret_cast<const uint8_t* const*>(w_up_table);
  switch (type) {
    case 19:
      launch_routed<19>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 29:
      launch_routed<29>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 16:
      launch_routed<16>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 17:
      launch_routed<17>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 22:
      launch_routed<22>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 18:
      launch_routed<18>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 21:
      if (b)
        return 1;
      launch_routed<21>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 10:
      launch_routed<10>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case 39:
      launch_routed<39>(tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows,
                        bounds, tiles, n_tiles, route_w, limit, y, y_half, m, k,
                        lo, hi, sorted, y_stride);
      break;
    case DS41_V41_MXFP4_ROWS:
      if (k > DS41_V41_MXFP4_ROWS_K)
        return 1;
      launch_routed<DS41_V41_MXFP4_ROWS>(
          tile_slots, a, b, ta, tb, expert_bytes, x, x_div, rows, bounds, tiles,
          n_tiles, route_w, limit, y, y_half, m, k, lo, hi, sorted, y_stride);
      break;
    default:
      return 1;
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int ds41_v41_routed_f16(int type, const void* w, const void* w_up,
                                   uint64_t expert_bytes, const uint16_t* x,
                                   uint32_t x_div, const int32_t* rows,
                                   const int32_t* bounds, const int32_t* tiles,
                                   uint32_t n_tiles, uint32_t tile_slots,
                                   const float* route_w, float limit, void* y,
                                   int y_half, uint32_t m, uint32_t k,
                                   const void* const* w_table,
                                   const void* const* w_up_table) {
  return ds41_v41_routed_f16_range(type, w, w_up, expert_bytes, x, x_div, rows,
                                   bounds, tiles, n_tiles, tile_slots, route_w,
                                   limit, y, y_half, m, k, w_table, w_up_table,
                                   0, INT32_MAX, 0);
}

namespace {

// Count expert buckets without allocating or downloading route IDs.
__global__ void routed_counts_kernel(const int32_t* ids, uint32_t slots,
                                     int32_t* bounds) {
  const int expert = (int)blockIdx.x;
  const uint32_t tid = threadIdx.x;
  uint32_t count = 0;
  for (uint32_t i = tid; i < slots; i += 256)
    count += ids[i] == expert;
  for (int offset = 16; offset > 0; offset /= 2)
    count += __shfl_down(count, offset, 32);
  __shared__ uint32_t waves[8];
  if ((tid & 31) == 0)
    waves[tid / 32] = count;
  __syncthreads();
  if (tid == 0) {
    count = 0;
    for (int w = 0; w < 8; w++)
      count += waves[w];
    bounds[expert + 1] = (int32_t)count;
  }
}

// One thread per expert; preserve the host plan's expert/tile order.
__global__ void routed_bounds_kernel(int32_t* bounds, int32_t* tiles,
                                     uint32_t experts, uint32_t tile_cap,
                                     uint32_t tile_slots) {
  __shared__ uint32_t counts[512];
  const uint32_t tid = threadIdx.x;
  counts[tid] = tid < experts ? (uint32_t)bounds[tid + 1] : 0;
  for (uint32_t i = tid; i < tile_cap; i += 512)
    tiles[i] = -1;
  __syncthreads();
  if (tid >= experts)
    return;
  uint32_t first = 0, tile = 0;
  for (uint32_t e = 0; e < tid; e++) {
    first += counts[e];
    tile += (counts[e] + tile_slots - 1) / tile_slots;
  }
  bounds[tid] = (int32_t)first;
  if (tid + 1 == experts)
    bounds[experts] = (int32_t)(first + counts[tid]);
  for (uint32_t t = 0; t * tile_slots < counts[tid]; t++)
    tiles[tile + t] = (int32_t)(tid | (t << 16));
}

// Contiguous slot ranges per lane, with a block prefix of their counts,
// retain ascending slot order within every expert (no unordered atomic append).
__global__ void routed_rows_kernel(const int32_t* ids, uint32_t slots,
                                   const int32_t* bounds, int32_t* rows) {
  const int expert = (int)blockIdx.x;
  const uint32_t tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
  const uint32_t per = (slots + 255) / 256;
  const uint32_t begin = tid * per < slots ? tid * per : slots;
  const uint32_t end = begin + per < slots ? begin + per : slots;
  uint32_t count = 0;
  for (uint32_t i = begin; i < end; i++)
    count += ids[i] == expert;
  uint32_t prefix = count;
  for (int offset = 1; offset < 32; offset *= 2) {
    const uint32_t other = __shfl_up(prefix, offset, 32);
    if (lane >= (uint32_t)offset)
      prefix += other;
  }
  __shared__ uint32_t waves[8];
  if (lane == 31)
    waves[wave] = prefix;
  __syncthreads();
  uint32_t cursor = (uint32_t)bounds[expert] + prefix - count;
  for (uint32_t w = 0; w < wave; w++)
    cursor += waves[w];
  for (uint32_t i = begin; i < end; i++)
    if (ids[i] == expert)
      rows[cursor++] = (int32_t)i;
}

__global__ void to_half_kernel(const float* __restrict__ x,
                               _Float16* __restrict__ y, uint64_t n) {
  const uint64_t i = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 4 <= n) {
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
    *reinterpret_cast<half4_t*>(y + i) =
        half4_t{(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
  } else {
    for (uint64_t j = i; j < n; ++j)
      y[j] = (_Float16)x[j];
  }
}

}  // namespace

extern "C" int ds41_v41_to_half(const float* x, uint16_t* y, uint64_t n) {
  if (n == 0)
    return 0;
  to_half_kernel<<<(unsigned)((n + 1023) / 1024), 256>>>(
      x, reinterpret_cast<_Float16*>(y), n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" uint32_t ds41_v41_routed_plan(const int32_t* ids, uint32_t slots,
                                         uint32_t n_experts, int32_t* rows,
                                         int32_t* bounds, int32_t* tiles,
                                         uint32_t tile_slots) {
  for (uint32_t e = 0; e <= n_experts; ++e)
    bounds[e] = 0;
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      ++bounds[ids[s] + 1];
  for (uint32_t e = 0; e < n_experts; ++e)
    bounds[e + 1] += bounds[e];
  uint32_t n_tiles = 0;
  for (uint32_t e = 0; e < n_experts; ++e)
    for (int32_t t = 0; t * (int32_t)tile_slots < bounds[e + 1] - bounds[e];
         ++t)
      tiles[n_tiles++] = (int32_t)(e | (uint32_t)t << 16);
  /* Fill each bucket in slot order, using the next bucket's start as a cursor.
   */
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      rows[bounds[ids[s]]++] = (int32_t)s;
  for (uint32_t e = n_experts; e > 0; --e)
    bounds[e] = bounds[e - 1];
  bounds[0] = 0;
  return n_tiles;
}

extern "C" int ds41_v41_routed_plan_device(const int32_t* ids, uint32_t slots,
                                           uint32_t n_experts, int32_t* rows,
                                           int32_t* bounds, int32_t* tiles,
                                           uint32_t tile_slots) {
  if (slots == 0 || n_experts == 0 || n_experts > 512 || tile_slots == 0)
    return 1;
  routed_counts_kernel<<<n_experts, 256>>>(ids, slots, bounds);
  routed_bounds_kernel<<<1, 512>>>(bounds, tiles, n_experts,
                                   slots / tile_slots + n_experts, tile_slots);
  routed_rows_kernel<<<n_experts, 256>>>(ids, slots, bounds, rows);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
