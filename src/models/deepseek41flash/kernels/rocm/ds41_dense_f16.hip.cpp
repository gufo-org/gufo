// LLVM 24 (ROCm 10.1) generates gfx11 code with real-true16 by default and
// moves f16 values through register halves: the routed GEMMs take 13% and the
// dense ones 2.5% more time. The attribute covers every function defined from
// here on; the HIP math wrappers are included before this line and would not
// inline into it, so these kernels call the builtins directly.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

/* Batched dense Q5_K, Q6_K and Q8_0 projections on the FP16 matrix cores. The
 * activations are rounded to FP16 as they are staged (11-bit mantissa, against
 * the 8-bit block quantization of MMQ's Q8_1 inputs), or arrive as FP16 from a
 * producer that rounded them the same way and each weight decodes to FP16
 * as (d sc) q - dmin m (Q6_K: (d sc) (q - 32), Q8_0: d q), so the K loop has no
 * per-block scale arithmetic beside the matrix-core products; the products
 * accumulate in FP32.
 *
 * A workgroup takes 256 weight rows and 128 tokens (144 for a batch of 129 to
 * 144, dense_launch): each of its 16 waves
 * holds 16 rows as the B operand (lane = weight row) against eight (nine)
 * 16-token tiles, so each staged activation tile feeds 256 rows. A K16
 * step covers two 8-value groups of a 32-value sub-block; each half-wave
 * loads and decodes one of them (half h: group 2 e + h of step e) and takes
 * the other from the opposite half with permlanex16, so half 1 holds every
 * step with its groups swapped and reads its activation fragment swapped to
 * match (each half of the wave computes its output rows from its own operand
 * copy). Each half reads its whole activation fragment from LDS rather than
 * half of it plus four permlanex16s per product, which shared the SIMD with
 * the products (Q8_0 and Q6_K 4-10% faster). */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "ds41_q8_levels.hpp"
#include "ds41_v41.h"

namespace {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr int kRows = 256;  // weight rows per workgroup, 16 per wave
constexpr int kTile = 128;  // tokens per workgroup (kTile + 16 when widened)
constexpr int kThreads = kRows * 2;
constexpr int kStageK = 64;      // activation values per LDS stage
constexpr int kPitch = kStageK;  // halves per token row in LDS
/* The LDS place of activation (row, col), col a multiple of 8: a row's 16-byte
 * chunks are permuted by the row's low bits, so the 16 token rows a half-wave
 * reads at one column land on distinct banks without padding. */
__device__ __forceinline__ int act_at(int row, int col) {
  static_assert(kStageK / 8 == 8, "eight 16-byte chunks per row");
  return row * kPitch + (((col >> 3) ^ (row & 7)) << 3);
}
constexpr uint32_t kHalfMagic = 0x64646464u;

/* The bytes of one Q5_K block a half-wave decodes: the header (d, dmin and
 * the packed 6-bit scales and mins), and for value offsets 8 h .. 8 h + 7
 * and 16 + 8 h .. 16 + 8 h + 7 of each sub-block (groups h and 2 + h) the
 * high-bit bytes and the low-nibble bytes of each sub-block pair. */
struct Q5Lane {
  u32x4 head;
  uint2 qh[2];
  uint2 qs[4][2];
};

__device__ __forceinline__ Q5Lane load_q5(const uint8_t* b, int h) {
  Q5Lane q;
  q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    q.qh[part] = *reinterpret_cast<const uint2*>(b + 16 + 16 * part + 8 * h);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
      q.qs[pair][part] = *reinterpret_cast<const uint2*>(b + 48 + 32 * pair +
                                                         16 * part + 8 * h);
  }
  return q;
}

__device__ __forceinline__ uint32_t scale_byte(const u32x4& head, int i) {
  const uint32_t word = i < 4   ? head.y
                        : i < 8 ? head.z
                                : head.w;  // scales start at byte 4
  return (word >> (8 * (i % 4))) & 0xffu;
}

/* (scale, bias) of sub-block j as a half2: weight = scale q - bias. */
__device__ __forceinline__ uint32_t q5_affine(const u32x4& head, int j) {
  uint32_t sc, mn;
  if (j < 4) {
    sc = scale_byte(head, j) & 63;
    mn = scale_byte(head, j + 4) & 63;
  } else {
    sc =
        (scale_byte(head, j + 4) & 0xf) | ((scale_byte(head, j - 4) >> 6) << 4);
    mn = (scale_byte(head, j + 4) >> 4) | ((scale_byte(head, j) >> 6) << 4);
  }
  const float d = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x & 0xffffu)));
  const float dmin = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x >> 16)));
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(d * static_cast<float>(sc)),
                        static_cast<_Float16>(-dmin * static_cast<float>(mn))});
}

/* Eight weights of sub-block j, part `part` of this half-wave, as four half2.
 */
__device__ __forceinline__ void q5_decode8(const Q5Lane& q, int j, int part,
                                           uint32_t affine, uint32_t* out) {
  const uint2 low = q.qs[j / 2][part];
  const uint2 high = q.qh[part];
  const uint32_t b0 = ((low.x >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                      (((high.x >> j) & 0x01010101u) << 4);
  const uint32_t b1 = ((low.y >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                      (((high.y >> j) & 0x01010101u) << 4);
  const half2_t s = __builtin_bit_cast(half2_t, affine);
  const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
  const half2_t magic = {static_cast<_Float16>(-1024.0f),
                         static_cast<_Float16>(-1024.0f)};
  const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                         __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                         __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                         __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __builtin_bit_cast(
        uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
}

/* The bytes of one Q4_K block a half-wave decodes: the header (d, dmin and
 * the packed 6-bit scales and mins, identical to Q5_K), and for value offsets
 * 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7 of each sub-block pair, the
 * low-nibble bytes. */
struct Q4Lane {
  u32x4 head;
  uint2 qs[4][2];
};

__device__ __forceinline__ Q4Lane load_q4(const uint8_t* b, int h) {
  Q4Lane q;
  q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
  for (int part = 0; part < 2; ++part)
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
      q.qs[pair][part] = *reinterpret_cast<const uint2*>(b + 16 + 32 * pair +
                                                         16 * part + 8 * h);
  return q;
}

__device__ __forceinline__ void q4_decode8(const Q4Lane& q, int j, int part,
                                           uint32_t affine, uint32_t* out) {
  const uint2 low = q.qs[j / 2][part];
  const uint32_t b0 = (low.x >> (4 * (j % 2))) & 0x0f0f0f0fu;
  const uint32_t b1 = (low.y >> (4 * (j % 2))) & 0x0f0f0f0fu;
  const half2_t s = __builtin_bit_cast(half2_t, affine);
  const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
  const half2_t magic = {static_cast<_Float16>(-1024.0f),
                         static_cast<_Float16>(-1024.0f)};
  const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                         __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                         __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                         __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __builtin_bit_cast(
        uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
}

/* The weight formats: a lane's bytes of a super-block, the per-sub-block
 * scale word, and eight weights of part `part` of sub-block j as four half2. */
struct Q4K {
  static constexpr int kBlockBytes = 144;  // d, dmin, scales[12], qs[128]
  static constexpr bool kHalfBlock = false;
  using Lane = Q4Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    return load_q4(b, h);
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return q5_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    q4_decode8(q, j, part, affine, out);
  }
};

struct Q2S64 {
  static constexpr int kBlockBytes = DS41_V41_Q2S64_BLOCK_BYTES;
  static constexpr bool kHalfBlock = false;
  struct Lane {
    uint2 scales;
    uint32_t qs[16];
  };
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h, int) {
    Lane q;
    q.scales = *reinterpret_cast<const uint2*>(b);
    const int sh = 4 * h;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint2 pair = *reinterpret_cast<const uint2*>(b + 8 + 8 * i);
      q.qs[2 * i] = pair.x >> sh;
      q.qs[2 * i + 1] = pair.y >> sh;
    }
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const uint32_t sw = j < 4 ? q.scales.x : q.scales.y;
    const uint16_t hs =
        static_cast<uint16_t>((sw >> (16 * ((j >> 1) & 1))) & 0xffffu);
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, hs));
    return __builtin_bit_cast(uint32_t,
                              half2_t{static_cast<_Float16>(2.0f * d),
                                      static_cast<_Float16>(-3.0f * d)});
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t aff, uint32_t* out) {
    const uint32_t w = q.qs[2 * j + part];
    const uint32_t b0 = w & 0x03030303u;
    const uint32_t b1 = (w >> 2) & 0x03030303u;
    const half2_t s = __builtin_bit_cast(half2_t, aff);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half2_t v = __builtin_bit_cast(half2_t, p[i]) + magic;
      out[i] = __builtin_bit_cast(uint32_t, v* scale + bias);
    }
  }
};

struct Q5K {
  static constexpr int kBlockBytes =
      176;  // d, dmin, scales[12], qh[32], qs[128]
  static constexpr bool kHalfBlock = false;
  using Lane = Q5Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    return load_q5(b, h);
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return q5_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    q5_decode8(q, j, part, affine, out);
  }
};

/* The bytes of one Q6_K block a half-wave decodes: for value offsets
 * 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7 of each 32-value sub-block
 * j = 4 n + g, the ql bytes of both ql vectors of half n (low nibbles for
 * g < 2, high for g >= 2) and the qh bytes of half n (bits 2 g), with the
 * 16 signed scales and d. Blocks are 210 bytes, so these loads are only
 * 2-byte aligned. */
/* One 128-value half (n in {0, 1}) of a Q6_K block: keeps half-block double
 * buffering at 30 VGPRs (vs 58 for full blocks) so Q6K fits below 192 VGPRs
 * (2 WGs/CU = 8 waves/SIMD). */
struct Q6Half {
  uint2 ql[2][2];  // [g & 1][part]
  uint2 qh[2];     // [part]
  uint2 sc;
  uint32_t d;
};

struct Q6K {
  static constexpr int kBlockBytes = 210;  // ql[128], qh[64], scales[16], d
  static constexpr bool kHalfBlock = true;
  using Lane = Q6Half;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h, int n) {
    Lane q;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int a = 0; a < 2; ++a)
        q.ql[a][part] = *reinterpret_cast<const uint2*>(b + 64 * n + 32 * a +
                                                        16 * part + 8 * h);
      q.qh[part] =
          *reinterpret_cast<const uint2*>(b + 128 + 32 * n + 16 * part + 8 * h);
    }
    q.sc = *reinterpret_cast<const uint2*>(b + 192 + 8 * n);
    q.d = *reinterpret_cast<const uint16_t*>(b + 208);
    return q;
  }
  /* The scales of parts 0 and 1 of sub-block g in {0..3} as a half2. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int g) {
    const int i = 2 * g;
    const uint32_t word = (i < 4 ? q.sc.x : q.sc.y) >> (8 * (i & 3));
    const float d = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(q.d)));
    return __builtin_bit_cast(
        uint32_t,
        half2_t{
            static_cast<_Float16>(
                d * static_cast<float>(static_cast<int8_t>(word & 0xffu))),
            static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(
                                          (word >> 8) & 0xffu)))});
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int g, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.ql[g & 1][part];
    const uint2 high = q.qh[part];
    const int shift = 4 * (g >> 1);
    const uint32_t b0 = ((low.x >> shift) & 0x0f0f0f0fu) |
                        (((high.x >> (2 * g)) & 0x03030303u) << 4);
    const uint32_t b1 = ((low.y >> shift) & 0x0f0f0f0fu) |
                        (((high.y >> (2 * g)) & 0x03030303u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const _Float16 sc = part ? s.y : s.x;
    const half2_t scale = {sc, sc};
    /* 1024 + q - 1056 = q - 32, exact in FP16. */
    const half2_t magic = {static_cast<_Float16>(-1056.0f),
                           static_cast<_Float16>(-1056.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

/* Eight Q8_0 blocks (d, qs[32]) as one 256-value block, taken in halves of
 * four (n in {0, 1}): sub-block j = 4 n + i is Q8_0 block j. A half-wave
 * keeps the value bytes 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7 of each,
 * and the four scales two per word. Blocks are 34 bytes, so these loads are
 * only 2-byte aligned. */
struct Q8Lane {
  uint2 qs[4][2];  // [i][part]
  uint32_t d[2];
};

struct Q8 {
  static constexpr int kBlockBytes = 8 * 34;
  static constexpr bool kHalfBlock = true;
  using Lane = Q8Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h, int n) {
    Lane q;
    b += 4 * 34 * n;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  /* d of sub-block i of the half in both halves of a word. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const uint32_t d = (q.d[j / 2] >> (16 * (j % 2))) & 0xffffu;
    return d | d << 16;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    /* Flipping the sign bit maps q to q + 128 in 0 .. 255; 1024 + q + 128 -
     * 1152 = q, exact in FP16. */
    const uint32_t b0 = q.qs[j][part].x ^ 0x80808080u,
                   b1 = q.qs[j][part].y ^ 0x80808080u;
    const half2_t scale = __builtin_bit_cast(half2_t, affine);
    const half2_t magic = {static_cast<_Float16>(-1152.0f),
                           static_cast<_Float16>(-1152.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

/* Eight blocks of FP8 levels (ds41_q8_levels.hpp), in halves of four as Q8.
 * Half h of a wave takes pairs 8 h .. 8 h + 7, which are both its parts: the
 * low bits' words 2 h and 2 h + 1, the signs, and the trits, of which bytes 0
 * and 2 of word 5 + h hold five and the shared bytes the rest. */
struct Q8LevelsLane {
  uint2 low[4];
  uint3 rest[4];
  uint32_t h;
};

struct Q8Levels {
  static constexpr int kBlockBytes = 8 * ds41_q8_levels::kBlockBytes;
  static constexpr bool kHalfBlock = true;
  using Lane = Q8LevelsLane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h, int n) {
    Lane q;
    b += 4 * ds41_q8_levels::kBlockBytes * n;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t* block = b + ds41_q8_levels::kBlockBytes * j;
      q.low[j] = *reinterpret_cast<const uint2*>(block + 8 * h);
      q.rest[j] = *reinterpret_cast<const uint3*>(block + 16);
    }
    q.h = h;
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return ds41_q8_levels::MaxCode(q.rest[j].z);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t code, uint32_t* out) {
#pragma clang fp reassociate(off)
    namespace levels = ds41_q8_levels;
    const levels::Scale s = levels::ScaleOf(code);
    const uint32_t signs = q.rest[j].x >> (8 * q.h);
    uint32_t own = ((q.h ? q.rest[j].z : q.rest[j].y) << 3) & levels::kTritByte;
    /* Half 1 starts three digits into the shared bytes. */
    uint32_t shared = (q.rest[j].y >> 8) & 0x00FF00FFu;
    shared = ((shared * (q.h ? 27u : 1u)) << 3) & levels::kTritByte;
    uint32_t pair[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      uint32_t trit = levels::NextTrit(p < 5 ? &own : &shared);
      if (p == 7 && q.h)
        trit = (q.rest[j].z << 3) & levels::kTritDigit;
      pair[p] = __builtin_bit_cast(
          uint32_t,
          levels::Round(
              levels::LowBits(p < 4 ? q.low[j].x : q.low[j].y, signs, p) | trit,
              s));
    }
    /* Twice the scale times half the value: the product the Q8_0 block has. */
    const half2_t scale = {s.half + s.half, s.half + s.half};
    const half2_t zero = {static_cast<_Float16>(-768.0f),
                          static_cast<_Float16>(-768.0f)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t a = pair[2 * i], b = pair[2 * i + 1];
      const uint32_t values = part ? __builtin_amdgcn_perm(b, a, 0x07060302u)
                                   : __builtin_amdgcn_perm(b, a, 0x05040100u);
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, values) + zero) * scale);
    }
  }
};

/* Bytes from one row of k weights to the next. */
template<typename F>
__host__ __device__ constexpr uint64_t RowBytes(uint32_t k) {
  if constexpr (std::is_same_v<F, Q8Levels>)
    return ds41_q8_levels::RowBytes(k);
  else
    return (uint64_t)(k / 256) * F::kBlockBytes;
}

/* Lane L's word from lane L ^ 16. With fetch-inactive and bound-control set
 * the instruction does not keep its destination's old value (every lane is
 * active here anyway), so the compiler no longer copies or zeroes a
 * register for it before each permute: about a fifth of the kernel's
 * vector instructions were those moves. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

/* A barrier that waits only for LDS traffic: __syncthreads also waits for
 * every outstanding global load, which would wait for the weight and
 * activation prefetches at once. */
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

/* Output type tag of DS41_V41_DENSE_OUT_QROPE. */
struct QRope {};

/* out[t, z m + r] = sum_c W_z[r, c] x[t, z k + c] for group z = blockIdx.z;
 * x rows are groups * k values of X (float or _Float16), out rows groups * m
 * of Y (float, or _Float16 rounded from the float result). Row blocks past
 * the first matrix's m rows take a second [m2][k] matrix w2 of one group
 * on the same rows of x, into out2. */
template<typename F, bool kFull, typename X, typename Y, int kTokens = kTile>
__global__ __launch_bounds__(kThreads) void dense_f16_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups, uint32_t token0,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    uint32_t row_blocks, uint32_t tiles, uint32_t chunk_rows,
    uint32_t chunk_tiles) {
  __shared__ __attribute__((aligned(16))) _Float16 act[2][kTokens * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t row_bytes = RowBytes<F>(k);
  /* Workgroups run in index order: group, then chunks of chunk_tiles token
   * tiles, chunks of chunk_rows row blocks, tiles, row blocks. */
  const uint32_t per_group = row_blocks * tiles;
  const uint32_t z = blockIdx.x / per_group;
  uint32_t index = blockIdx.x - z * per_group;
  const uint32_t tile_chunk = index / (row_blocks * chunk_tiles);
  index -= tile_chunk * row_blocks * chunk_tiles;
  const uint32_t tiles_here =
      min(chunk_tiles, tiles - tile_chunk * chunk_tiles);
  const uint32_t row_chunk = index / (chunk_rows * tiles_here);
  index -= row_chunk * chunk_rows * tiles_here;
  const uint32_t rows_here =
      min(chunk_rows, row_blocks - row_chunk * chunk_rows);
  const uint32_t tile = tile_chunk * chunk_tiles + index / rows_here;
  uint32_t block = row_chunk * chunk_rows + index % rows_here;
  /* A matrix's last block may hold 128 rows: its other waves compute a
   * copy of the last row and store nothing. */
  if (block * kRows >= m) {
    block -= (m + kRows - 1) / kRows;
    w = w2;
    out = out2;
    m = m2;
  }
  const uint32_t row = block * kRows + wave * 16 + lane % 16;
  const bool row_live = block * kRows + wave * 16 < m;  // wave-uniform
  const uint8_t* wr =
      w + ((uint64_t)z * m + (row_live ? row : m - 1)) * row_bytes;
  const uint32_t t0 = token0 + tile * kTokens;
  constexpr int kTiles = kTokens / 16;
  /* Live 16-token tiles; a runtime count even for full tiles, since a
   * constant one makes the compiler hoist every fragment load and spill. */
  const uint32_t rows16 = (n - t0 + 15) / 16;
  const int live = (int)(rows16 < kTiles ? rows16 : kTiles);
  const uint64_t x_stride = (uint64_t)groups * k;

  /* Activation staging: a quarter of a stage row (16 values) of one token
   * per thread, loaded kAhead stages ahead into a ring of registers (FP16
   * rows take half the registers, so they can run further ahead). The ring
   * is of vector types: arrays of uint4 went to scratch memory. */
  constexpr int kPer = kStageK * kTile / kThreads;
  constexpr int kVec = kPer * sizeof(X) / 16;  // 16-byte loads per stage
  constexpr int kAhead = sizeof(X) == 2 && kTokens == kTile ? 4 : 2;
  const uint32_t st = tid % kTile, sh = tid / kTile;
  const X* xs = kFull || t0 + st < n
                    ? x + (t0 + st) * x_stride + (uint64_t)z * k + kPer * sh
                    : nullptr;
  /* The rows past kTile (kTokens > kTile): one 16-byte chunk of a stage row
   * per thread. */
  constexpr int kMore = kTokens - kTile;
  static_assert(kMore == 0 || kMore == 16, "one more 16-token tile at most");
  constexpr int kMoreVec = kMore ? sizeof(X) / 2 : 0;
  const uint32_t more_row = kTile + tid % 16, more_col = 8 * (tid / 16);
  const X* xm =
      kMore && tid < 128 && t0 + more_row < n
          ? x + (t0 + more_row) * x_stride + (uint64_t)z * k + more_col
          : nullptr;
  _Float16* as0 = act[0];
  _Float16* as1 = act[1];
  u32x4 ring[kAhead][kVec + kMoreVec];
  const auto fetch = [&](u32x4(&slot)[kVec + kMoreVec], uint32_t k0) {
    if (kFull || xs) {
#pragma unroll
      for (int c = 0; c < kVec; ++c)
        slot[c] = reinterpret_cast<const u32x4*>(xs + k0)[c];
    }
    if (kMore && xm) {
#pragma unroll
      for (int c = 0; c < kMoreVec; ++c)
        slot[kVec + c] = reinterpret_cast<const u32x4*>(xm + k0)[c];
    }
  };
  /* The 8 values of 16-byte words v (FP32: v[0], v[1]) into row `row`. */
  const auto put = [&](_Float16* as, int row, int col, const u32x4* v) {
    if constexpr (sizeof(X) == 2) {
      *reinterpret_cast<u32x4*>(as + act_at(row, col)) = v[0];
    } else {
      const float4 a = __builtin_bit_cast(float4, v[0]),
                   b = __builtin_bit_cast(float4, v[1]);
      *reinterpret_cast<half8*>(as + act_at(row, col)) =
          half8{(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
    }
  };
  /* Stage g stores into buffer g & 1 while stage g-1 still reads the other
   * one: one barrier per stage instead of two. */
  int g = 0;
  const auto store = [&](const u32x4(&slot)[kVec + kMoreVec]) {
    _Float16* as = (g & 1) ? as1 : as0;
    if (kFull || xs) {
#pragma unroll
      for (int c = 0; c < kPer / 8; ++c)
        put(as, st, kPer * sh + 8 * c, &slot[c * (int)sizeof(X) / 2]);
    }
    if (kMore && xm)
      put(as, more_row, more_col, &slot[kVec]);
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t)
    acc[t] = float8{};

  const uint32_t blocks = k / 256;
  typename F::Lane next = F::load(wr, h, 0);
#pragma unroll
  for (int a = 0; a < kAhead; ++a)
    if (a * kStageK < k)
      fetch(ring[a], a * kStageK);
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename F::Lane q = next;
    if constexpr (!F::kHalfBlock) {
      if (sb + 1 < blocks)
        next = F::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h, 0);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (F::kHalfBlock) {
        if (stage == 0) {
          next = F::load(wr + (uint64_t)sb * F::kBlockBytes, h, 1);
        } else if (stage == 2) {
          q = next;
          if (sb + 1 < blocks)
            next = F::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h, 0);
        }
      }
      const uint32_t k0 = sb * 256 + stage * kStageK;
      store(ring[stage % kAhead]);
      lds_barrier();
      if (k0 + kAhead * kStageK < k)
        fetch(ring[stage % kAhead], k0 + kAhead * kStageK);
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = (F::kHalfBlock ? (stage & 1) : stage) * 2 + jj;
        const uint32_t affine = F::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          F::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          /* Half h reads values 8 h .. 8 h + 7 of its token row, then the
           * other eight. */
          const auto frag = [&](int t) {
            const uint4 own = *reinterpret_cast<const uint4*>(
                act[g & 1] + act_at(t * 16 + lane % 16, kk + 8 * h));
            const uint4 oth = *reinterpret_cast<const uint4*>(
                act[g & 1] + act_at(t * 16 + lane % 16, kk + 8 * (1 - h)));
            const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                   oth.x, oth.y, oth.z, oth.w};
            return __builtin_bit_cast(half16, v);
          };
#pragma unroll
          for (int t = 0; t < kTiles; ++t)
            if (t < live)
              acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                  acc[t]);
        }
      }
      ++g;
    }
  }

  /* The weights are the product's first operand: accumulator element e of a
   * lane is (row 2 e + lane / 16, token lane % 16). Half 1 holds each K16
   * step with its groups swapped, so a value's sum order follows the parity
   * of its weight row; with the tokens there it followed the token's place
   * in the batch (E114). */
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t row0 = row - lane % 16;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live || !row_live)
      continue;
    const uint32_t token = t0 + t * 16 + lane % 16;
    if (!kFull && token >= n)
      continue;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      if constexpr (std::is_same_v<Y, QRope>) {
        /* One group: a 16-row tile lies in one head's FP16 or rope part. */
        constexpr uint32_t kHead = 512, kHalf = 448;
        const uint32_t r = row0 + 2 * e + h, d = r % kHead;
        auto* head = reinterpret_cast<uint8_t*>(out) +
                     (token * (out_stride / kHead) + r / kHead) *
                         (uint64_t)DS41_V41_QROPE_HEAD_BYTES;
        if (d < kHalf)
          reinterpret_cast<_Float16*>(head)[d] =
              (_Float16)finite_or_zero(acc[t][e]);
        else
          reinterpret_cast<float*>(head + kHalf * 2)[d - kHalf] =
              finite_or_zero(acc[t][e]);
      } else {
        out[token * out_stride + (uint64_t)z * m + row0 + 2 * e + h] =
            (Y)finite_or_zero(acc[t][e]);
      }
    }
  }
}

/* One launch for W x (m rows, groups matrices) and, when m2 > 0, W2 x (m2 rows,
 * one group). */
struct DenseArgs {
  const uint8_t* w;
  const void* x;
  void* out;
  uint32_t m, n, k, groups;
  const uint8_t* w2;
  void* out2;
  uint32_t m2;
};

/* The order of a launch's workgroups (dense_f16_kernel): chunks of `tiles`
 * token tiles, and inside each, chunks of `rows` row blocks. */
struct DenseChunks {
  uint32_t rows, tiles;
};

/* gfx1151 reads its 32 MiB last-level cache about four times faster than
 * DRAM. A batch sweeps the weights
 * once per token tile, so a matrix larger than the cache is taken in row
 * chunks that stay cached across the tiles, each with the activations it
 * rereads, a few MiB of token tiles at a time: when a chunk holds eight row
 * blocks (attn_q_b; -20% at 4,096 and 8,192 tokens against one row chunk per
 * tile) or the matrix is several caches (the Engram projection). Matrices
 * that fit, and attn_output_b, whose activations are as large as its weights,
 * were slower in every chunking and keep one row chunk per tile. The order
 * does not change any result. */
DenseChunks dense_chunks(uint64_t block_bytes, uint64_t tile_bytes,
                         uint32_t blocks, uint32_t tiles) {
  constexpr uint64_t kCache = 32ull << 20, kRowChunk = 5ull << 20,
                     kTileChunk = 12ull << 20;
  const uint64_t weights = block_bytes * blocks;
  const auto fit = [](uint64_t budget, uint64_t unit, uint32_t count) {
    return (uint32_t)std::min<uint64_t>(count,
                                        std::max<uint64_t>(1, budget / unit));
  };
  if (weights > kCache &&
      (block_bytes * 8 <= kRowChunk || weights >= 2 * kCache))
    return {fit(kRowChunk, block_bytes, blocks),
            fit(kTileChunk, tile_bytes, tiles)};
  return {blocks, 1};
}

template<typename F, typename X, typename Y>
int dense_launch(const DenseArgs& a, const DenseChunks* order) {
  const auto* xt = static_cast<const X*>(a.x);
  auto* yt = static_cast<Y*>(a.out);
  auto* y2 = static_cast<Y*>(a.out2);
  const uint32_t blocks =
      (a.m + kRows - 1) / kRows + (a.m2 + kRows - 1) / kRows;
  const uint64_t row_bytes = RowBytes<F>(a.k);
  /* Launches `tiles` tiles of kTokens tokens from token `first` on. */
  const auto launch = [&]<bool kFull, int kTokens>(uint32_t first,
                                                   uint32_t tiles) {
    const DenseChunks c =
        order
            ? *order
            : dense_chunks(kRows * row_bytes,
                           (uint64_t)kTokens * a.k * sizeof(X), blocks, tiles);
    dense_f16_kernel<F, kFull, X, Y, kTokens>
        <<<dim3(blocks * tiles * a.groups), kThreads>>>(
            a.w, xt, yt, a.m, a.n, a.k, a.groups, first, a.w2, y2, a.m2, blocks,
            tiles, std::min(c.rows, blocks), std::min(c.tiles, tiles));
  };
  /* One whole tile and up to 16 tokens more, as a prompt's decoder replay takes
   * (140 rows), run as one wider tile: a second tile would decode every weight
   * again for them. Larger batches keep whole tiles and one for the rest:
   * widening their last tiles instead was up to 9% slower under load. */
  const uint32_t full = a.n / kTile, rest = a.n % kTile;
  if (full == 1 && rest && rest <= 16) {
    launch.template operator()<false, kTile + 16>(0, 1);
  } else {
    if (full)
      launch.template operator()<true, kTile>(0, full);
    if (rest)
      launch.template operator()<false, kTile>(full * kTile, 1);
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template<typename F>
int dense_io(const DenseArgs& a, uint32_t io, const DenseChunks* order) {
  switch (io) {
    case 0:
      return dense_launch<F, float, float>(a, order);
    case DS41_V41_DENSE_X_HALF:
      return dense_launch<F, _Float16, float>(a, order);
    case DS41_V41_DENSE_OUT_HALF:
      return dense_launch<F, float, _Float16>(a, order);
    case DS41_V41_DENSE_OUT_QROPE:
      return dense_launch<F, float, QRope>(a, order);
    case DS41_V41_DENSE_X_HALF | DS41_V41_DENSE_OUT_QROPE:
      return dense_launch<F, _Float16, QRope>(a, order);
    default:
      return dense_launch<F, _Float16, _Float16>(a, order);
  }
}

/* `order` replaces dense_chunks' choice (benchmarks). */
int dense_run(int type, const DenseArgs& a, uint32_t io,
              const DenseChunks* order = nullptr) {
  if ((type != 8 && type != DS41_V41_Q8_LEVELS && type != 12 && type != 13 &&
       type != 14) ||
      a.m % (kRows / 2) != 0 || a.m2 % (kRows / 2) != 0 || a.k % 256 != 0 ||
      a.n == 0 || a.groups == 0 || (a.m2 && a.groups != 1) ||
      (io & ~(DS41_V41_DENSE_X_HALF | DS41_V41_DENSE_OUT_HALF |
              DS41_V41_DENSE_OUT_QROPE)) ||
      ((io & DS41_V41_DENSE_OUT_QROPE) &&
       ((io & DS41_V41_DENSE_OUT_HALF) || a.groups != 1 || a.m2 != 0 ||
        a.m % 512 != 0)))
    return 1;
  if (type == DS41_V41_Q8_LEVELS)
    return dense_io<Q8Levels>(a, io, order);
  return type == 8    ? dense_io<Q8>(a, io, order)
         : type == 12 ? dense_io<Q4K>(a, io, order)
         : type == 13 ? dense_io<Q5K>(a, io, order)
                      : dense_io<Q6K>(a, io, order);
}

}  // namespace

extern "C" int ds41_v41_dense_f16_q2s64(const void* w, const float* x,
                                        float* out, uint32_t m, uint32_t n,
                                        uint32_t k) {
  if (!w || !x || !out || m % kRows != 0 || k % 256 != 0 || n == 0)
    return 1;
  return dense_launch<Q2S64, float, float>(
      {static_cast<const uint8_t*>(w), x, out, m, n, k, 1, nullptr, nullptr, 0},
      nullptr);
}

extern "C" int ds41_v41_dense_f16(int type, const void* w, const void* x,
                                  void* out, uint32_t m, uint32_t n, uint32_t k,
                                  uint32_t groups, uint32_t io) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0},
                   io);
}

extern "C" int ds41_v41_dense_f16_pair(int type, const void* w1, void* out1,
                                       uint32_t m1, const void* w2, void* out2,
                                       uint32_t m2, const void* x, uint32_t n,
                                       uint32_t k, uint32_t io) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w1), x, out1, m1, n, k, 1,
                    static_cast<const uint8_t*>(w2), out2, m2},
                   io);
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
