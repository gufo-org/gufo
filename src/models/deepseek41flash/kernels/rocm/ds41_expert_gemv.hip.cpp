/* Single-token routed-expert projections for the V4.1 Flash IQ1_S, IQ1_M,
 * IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4, Q2_K and Q4_K weights with
 * FP32 activations. Each slot multiplies its own expert, ids[slot]; a wave
 * covers 4 rows and a lane takes one 32-value sub-block (task t) of each
 * 256-value block, summed over the 8 tasks at the end.
 *
 * IQ1 weights are (n - 1 + delta) * d * s with a grid nibble n in {0, 1, 2},
 * so a group of eight is d s (sum n_i x_i + (delta - 1) sum x_i): one convert
 * and one FMA per weight instead of decoding each weight to a float first.
 * The 8 KiB IQ1 codebook is copied to LDS, where the per-lane lookups do not
 * queue on the texture path behind the weight and activation loads; the IQ2
 * grids and sign tables are staged the same way, as u32 word pairs.
 *
 * Each task's payload is loaded as whole words (memcpy from the 2-byte
 * aligned block) instead of per-16-bit loads, and the IQ2 decode keeps each
 * grid entry in its u32 halves (byte extract + convert; casting the u64
 * entry emits a quarter-rate ldexp) with signs applied by flipping the
 * float sign bit. The fused gate/up pass loads x once per block into
 * registers and feeds both accumulations, halving activation loads. With
 * these the kernels decode at 194-200 GB/s, the dense GEMV's level. */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ds41_gemv_tasks.hpp"
#include "ds41_launch.hpp"
#include "ds41_mxfp4_rows.hpp"
#include "ds41_v41.h"
#include "ds41_wave.hpp"
#include "mmq/ggml-common.h"

namespace {

using ds41_gemv_tasks::Accumulate;
using ds41_gemv_tasks::HalfBits;

constexpr int kWave = 32;
constexpr int kWaves = 8;
/* A pointer read from a table, marked as global memory: as a generic pointer
 * its loads compile to flat loads, whose completion the LDS codebook waits
 * then wait for too. */
__device__ __forceinline__ const uint8_t* table_row(const uint8_t* const* table,
                                                    int32_t id) {
  typedef const __attribute__((address_space(1))) uint8_t global_byte;
  global_byte* p = reinterpret_cast<global_byte* const*>(table)[id];
  return (const uint8_t*)p;
}

/* An expert id the ungrouped kernel skips: a grouped launch computes the slot.
 */
constexpr int32_t kSkipSlot = INT32_MIN;

/* Byte n of v as a float in one v_cvt_f32_ubyte<n> (exact). Written as a
 * shift and mask, the compiler folds the IQ1 nibble mask into a bit-field
 * extract and converts byte 0: two instructions per weight. */
template<int n>
__device__ __forceinline__ float UByte(uint32_t v) {
  float r;
  if constexpr (n == 0)
    asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v));
  else if constexpr (n == 1)
    asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v));
  else if constexpr (n == 2)
    asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v));
  else
    asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v));
  return r;
}

/* Byte n of v as a float: the direct conversion (kDirect, IQ1_M: about 2%
 * faster) or the compiler's extract (IQ1_S, where the direct form measured
 * 1.5% slower). Both are exact. */
template<bool kDirect, int n>
__device__ __forceinline__ float ByteF(uint32_t v) {
  if constexpr (kDirect)
    return UByte<n>(v);
  if constexpr (n == 3)
    return static_cast<float>(v >> 24);
  return static_cast<float>((v >> (8 * n)) & 0xFF);
}

/* sum_i (n_i + c) x_i over one 8-value IQ1 grid group: the nibbles move to
 * bytes (elements 0-3 low, 4-7 high) so each converts in one instruction. */
template<bool kDirect = false>
__device__ __forceinline__ float Iq1Dot(uint32_t grid, float c,
                                        const float* x) {
  /* Fixed order under -ffast-math: every kernel inlining this computes the
   * same sums, so grouped and per-slot launches agree bit for bit. */
#pragma clang fp reassociate(off)
  const uint32_t lo = grid & 0x0F0F0F0F;
  const uint32_t hi = (grid >> 4) & 0x0F0F0F0F;
  const float4 a = *reinterpret_cast<const float4*>(x);
  const float4 b = *reinterpret_cast<const float4*>(x + 4);
  float dot = ByteF<kDirect, 0>(lo) * a.x;
  dot = __builtin_fmaf(ByteF<kDirect, 1>(lo), a.y, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 2>(lo), a.z, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 3>(lo), a.w, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 0>(hi), b.x, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 1>(hi), b.y, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 2>(hi), b.z, dot);
  dot = __builtin_fmaf(ByteF<kDirect, 3>(hi), b.w, dot);
  const float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
  return __builtin_fmaf(c, sum, dot);
}

/* Iq1Dot over pre-converted grid nibbles n[0..7] (exact same FMA chain). */
__device__ __forceinline__ float Iq1DotF(const float* n, float c,
                                         const float* x) {
#pragma clang fp reassociate(off)
  const float4 a = *reinterpret_cast<const float4*>(x);
  const float4 b = *reinterpret_cast<const float4*>(x + 4);
  float dot = n[0] * a.x;
  dot = __builtin_fmaf(n[1], a.y, dot);
  dot = __builtin_fmaf(n[2], a.z, dot);
  dot = __builtin_fmaf(n[3], a.w, dot);
  dot = __builtin_fmaf(n[4], b.x, dot);
  dot = __builtin_fmaf(n[5], b.y, dot);
  dot = __builtin_fmaf(n[6], b.z, dot);
  dot = __builtin_fmaf(n[7], b.w, dot);
  const float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
  return __builtin_fmaf(c, sum, dot);
}

__device__ __forceinline__ void Iq1Unpack8(uint32_t grid, float* out) {
  const uint32_t lo = grid & 0x0F0F0F0F;
  const uint32_t hi = (grid >> 4) & 0x0F0F0F0F;
  out[0] = UByte<0>(lo);
  out[1] = UByte<1>(lo);
  out[2] = UByte<2>(lo);
  out[3] = UByte<3>(lo);
  out[4] = UByte<0>(hi);
  out[5] = UByte<1>(hi);
  out[6] = UByte<2>(hi);
  out[7] = UByte<3>(hi);
}

/* Iq1Dot over a register-resident slice of x (same FMA chain, scalar reads). */
__device__ __forceinline__ float Iq1DotR(uint32_t grid, float c,
                                         const float (&xr)[32], int base) {
#pragma clang fp reassociate(off)
  const uint32_t lo = grid & 0x0F0F0F0F;
  const uint32_t hi = (grid >> 4) & 0x0F0F0F0F;
  float dot = static_cast<float>(lo & 0xFF) * xr[base];
  dot = __builtin_fmaf(static_cast<float>((lo >> 8) & 0xFF), xr[base + 1], dot);
  dot =
      __builtin_fmaf(static_cast<float>((lo >> 16) & 0xFF), xr[base + 2], dot);
  dot = __builtin_fmaf(static_cast<float>(lo >> 24), xr[base + 3], dot);
  dot = __builtin_fmaf(static_cast<float>(hi & 0xFF), xr[base + 4], dot);
  dot = __builtin_fmaf(static_cast<float>((hi >> 8) & 0xFF), xr[base + 5], dot);
  dot =
      __builtin_fmaf(static_cast<float>((hi >> 16) & 0xFF), xr[base + 6], dot);
  dot = __builtin_fmaf(static_cast<float>(hi >> 24), xr[base + 7], dot);
  const float sum =
      ((xr[base] + xr[base + 1]) + (xr[base + 2] + xr[base + 3])) +
      ((xr[base + 4] + xr[base + 5]) + (xr[base + 6] + xr[base + 7]));
  return __builtin_fmaf(c, sum, dot);
}

/* Accumulate 8 weights over a register-resident x slice or memory slice
 * (identical FMA chain so grouped and ungrouped launches agree bit for bit). */
__device__ __forceinline__ float Accumulate8(float acc, const float* w,
                                             const float* x) {
#pragma clang fp reassociate(off)
  const float4 a = *reinterpret_cast<const float4*>(x);
  const float4 b = *reinterpret_cast<const float4*>(x + 4);
  acc = __builtin_fmaf(w[0], a.x, acc);
  acc = __builtin_fmaf(w[1], a.y, acc);
  acc = __builtin_fmaf(w[2], a.z, acc);
  acc = __builtin_fmaf(w[3], a.w, acc);
  acc = __builtin_fmaf(w[4], b.x, acc);
  acc = __builtin_fmaf(w[5], b.y, acc);
  acc = __builtin_fmaf(w[6], b.z, acc);
  acc = __builtin_fmaf(w[7], b.w, acc);
  return acc;
}

__device__ __forceinline__ float AccumulateR8(float acc, const float* w,
                                              const float (&xr)[32], int base) {
#pragma clang fp reassociate(off)
  acc = __builtin_fmaf(w[0], xr[base], acc);
  acc = __builtin_fmaf(w[1], xr[base + 1], acc);
  acc = __builtin_fmaf(w[2], xr[base + 2], acc);
  acc = __builtin_fmaf(w[3], xr[base + 3], acc);
  acc = __builtin_fmaf(w[4], xr[base + 4], acc);
  acc = __builtin_fmaf(w[5], xr[base + 5], acc);
  acc = __builtin_fmaf(w[6], xr[base + 6], acc);
  acc = __builtin_fmaf(w[7], xr[base + 7], acc);
  return acc;
}

/* Eight signed grid magnitudes (one per byte) with the sign bits of `signs`.
 * The sub-block scale is factored out onto the dot product (1-2 FMAs instead
 * of 32 multiplies). The entry arrives as its u32 halves (never cast the u64
 * entry to float: the conversion lowers to a quarter-rate ldexp); -v is the
 * float with its sign bit flipped, one xor instead of a compare and select. */
__device__ __forceinline__ void Iq2Group(uint32_t glo, uint32_t ghi,
                                         uint32_t signs, float* w) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t b = (((i < 4) ? glo : ghi) >> (8 * (i & 3))) & 0xFFu;
    const float v = static_cast<float>(b);
    w[i] = __uint_as_float(__float_as_uint(v) ^ (((signs >> i) & 1u) << 31));
  }
}

/* The IQ2 grids staged in LDS as lo/hi u32 word pairs, with the signs. */
struct Iq2Tab {
  const uint32_t* words;
  const uint8_t* signs;
};

template<int kType>
struct Format;

/* IQ1_S (50 bytes): d, qs[32], qh[8] as u16; sub-block t uses qs[4 t..],
 * qh[t] (3 high index bits per group, 3-bit scale, delta sign). The task's
 * qs arrives as one word, the 8-byte scale tail as one u64. */
template<>
struct Format<19> {
  static constexpr int kBlockBytes = 50;
  static constexpr bool kIq1Grid = true;
  static constexpr int kIq2Words = 0;
  static constexpr bool kXReg = true;
  struct Raw {
    uint32_t d, qs, qh;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    __builtin_memcpy(&r.qs, b + 2 + 4 * t, 4);
    r.qh = reinterpret_cast<const uint16_t*>(b)[17 + t];
    return r;
  }
  /* acc + scale * dot as one explicit FMA, so no kernel's contraction choice
   * changes the result. */
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int,
                                              const float* x,
                                              const uint32_t* grid,
                                              const Iq2Tab&) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t qs = a.qs;
    const uint32_t qh = a.qh;
    const float scale = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    const float c = (qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot +=
          Iq1Dot(grid[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)],
                 c, x + 8 * l);
    return __builtin_fmaf(scale, dot, acc);
  }
  struct Decoded {
    float scale, c;
    float n[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int,
                                                   const uint32_t* grid,
                                                   const Iq2Tab&) {
    Decoded r;
    const float d = HalfBits(a.d);
    const uint32_t qs = a.qs, qh = a.qh;
    r.scale = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    r.c = (qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      Iq1Unpack8(grid[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)],
                 r.n + 8 * l);
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot += Iq1DotF(r.n + 8 * l, r.c, x + 8 * l);
    return __builtin_fmaf(r.scale, dot, acc);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int,
                                               const float (&xr)[32],
                                               const uint32_t* grid,
                                               const Iq2Tab&) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t qs = a.qs;
    const uint32_t qh = a.qh;
    const float scale = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    const float c = (qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot +=
          Iq1DotR(grid[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)],
                  c, xr, 8 * l);
    return __builtin_fmaf(scale, dot, acc);
  }
};

/* IQ1_M (56 bytes): qs[32], qh[16], four u16 scale words whose top nibbles
 * hold d. Groups 0-1 of sub-block t use its low 3-bit scale, 2-3 the high.
 * The task's qs arrives as one word and the scale tail as one u64. */
template<>
struct Format<29> {
  static constexpr int kBlockBytes = 56;
  static constexpr bool kIq1Grid = true;
  static constexpr int kIq2Words = 0;
  static constexpr bool kXReg = false;
  struct Raw {
    uint32_t qs, qh, s0, s1;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.qs, b + 4 * t, 4);
    r.qh = reinterpret_cast<const uint16_t*>(b)[16 + t];
    uint64_t s;
    __builtin_memcpy(&s, b + 48, 8);
    r.s0 = static_cast<uint32_t>(s);
    r.s1 = static_cast<uint32_t>(s >> 32);
    return r;
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x,
                                              const uint32_t* grid,
                                              const Iq2Tab&) {
    const uint32_t qs = a.qs;
    const uint32_t sc0 = a.s0 & 0xFFFF, sc1 = a.s0 >> 16, sc2 = a.s1 & 0xFFFF,
                   sc3 = a.s1 >> 16;
    const float d = HalfBits((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) |
                             ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
    const uint32_t sw[4] = {sc0, sc1, sc2, sc3};
    const uint32_t word = sw[t >> 1] >> (6 * (t & 1));
    const float s1 = d * static_cast<float>(2 * (word & 7) + 1);
    const float s2 = d * static_cast<float>(2 * ((word >> 3) & 7) + 1);
    const uint32_t qh0 = a.qh & 0xFF, qh1 = a.qh >> 8;
    const uint32_t high[4] = {(qh0 << 8) & 0x700, (qh0 << 4) & 0x700,
                              (qh1 << 8) & 0x700, (qh1 << 4) & 0x700};
    const uint32_t flag[4] = {qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80};
    float dot[4];
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot[l] =
          Iq1Dot<true>(grid[((qs >> (8 * l)) & 0xFF) | high[l]],
                       (flag[l] ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f, x + 8 * l);
    return acc + __builtin_fmaf(s1, dot[0] + dot[1], s2 * (dot[2] + dot[3]));
  }
  struct Decoded {
    float s1, s2;
    float c[4];
    float n[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t* grid,
                                                   const Iq2Tab&) {
    Decoded r;
    const uint32_t qs = a.qs;
    const uint32_t sc0 = a.s0 & 0xFFFF, sc1 = a.s0 >> 16, sc2 = a.s1 & 0xFFFF,
                   sc3 = a.s1 >> 16;
    const float d = HalfBits((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) |
                             ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
    const uint32_t sw[4] = {sc0, sc1, sc2, sc3};
    const uint32_t word = sw[t >> 1] >> (6 * (t & 1));
    r.s1 = d * static_cast<float>(2 * (word & 7) + 1);
    r.s2 = d * static_cast<float>(2 * ((word >> 3) & 7) + 1);
    const uint32_t qh0 = a.qh & 0xFF, qh1 = a.qh >> 8;
    const uint32_t high[4] = {(qh0 << 8) & 0x700, (qh0 << 4) & 0x700,
                              (qh1 << 8) & 0x700, (qh1 << 4) & 0x700};
    const uint32_t flag[4] = {qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      r.c[l] = (flag[l] ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
      Iq1Unpack8(grid[((qs >> (8 * l)) & 0xFF) | high[l]], r.n + 8 * l);
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
    float dot[4];
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot[l] = Iq1DotF(r.n + 8 * l, r.c[l], x + 8 * l);
    return acc +
           __builtin_fmaf(r.s1, dot[0] + dot[1], r.s2 * (dot[2] + dot[3]));
  }
};

/* IQ2_XXS (66 bytes): d, then per sub-block four grid bytes and a u32 with
 * four 7-bit sign indices and a 4-bit scale; the task's eight bytes arrive
 * as one word pair. */
template<>
struct Format<16> {
  static constexpr int kBlockBytes = 66;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 512;
  static constexpr bool kXReg = false;
  struct Raw {
    uint32_t d, qs, aux;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    uint64_t v;
    __builtin_memcpy(&v, b + 2 + 8 * t, 8);
    r.qs = static_cast<uint32_t>(v);
    r.aux = static_cast<uint32_t>(v >> 32);
    return r;
  }
  struct Decoded {
    float scale;
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int,
                                                   const uint32_t*,
                                                   const Iq2Tab& tab) {
    Decoded r;
    const float d = HalfBits(a.d);
    const uint32_t qs = a.qs, aux = a.aux;
    r.scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t idx = (qs >> (8 * l)) & 0xFF;
      Iq2Group(tab.words[2 * idx], tab.words[2 * idx + 1],
               tab.signs[(aux >> (7 * l)) & 127], r.w + 8 * l);
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot = Accumulate8(dot, r.w + 8 * l, x + 8 * l);
    return __builtin_fmaf(r.scale, dot, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a, int,
                                               const float* x,
                                               const float (&xr)[32],
                                               const uint32_t*,
                                               const Iq2Tab& tab) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t qs = a.qs, aux = a.aux;
    const float scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float w[8];
      const uint32_t idx = (qs >> (8 * l)) & 0xFF;
      Iq2Group(tab.words[2 * idx], tab.words[2 * idx + 1],
               tab.signs[(aux >> (7 * l)) & 127], w);
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    return __builtin_fmaf(scale, dot, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    float xr[32] = {};
    return AccT<false>(acc, a, t, x, xr, g, tab);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* g,
                                               const Iq2Tab& tab) {
    return AccT<true>(acc, a, t, nullptr, xr, g, tab);
  }
};

/* IQ2_XS (74 bytes): d, 32 grid/sign words, eight pairs of scales; the
 * task's four q words arrive as one word pair. */
template<>
struct Format<17> {
  static constexpr int kBlockBytes = 74;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 1024;
  static constexpr bool kXReg = true;
  struct Raw {
    uint32_t d, s0, s1, sc;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    __builtin_memcpy(&r.sc, b + 66 + 2 * (t >> 1), 2);
    uint64_t v;
    __builtin_memcpy(&v, b + 2 + 8 * t, 8);
    r.s0 = static_cast<uint32_t>(v);
    r.s1 = static_cast<uint32_t>(v >> 32);
    return r;
  }
  struct Decoded {
    float low, high;
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t*,
                                                   const Iq2Tab& tab) {
    Decoded r;
    const float d = HalfBits(a.d);
    const uint32_t sc = (a.sc >> (8 * (t & 1))) & 0xFF;
    r.low = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
    r.high = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t q = ((l < 2 ? a.s0 : a.s1) >> (16 * (l & 1))) & 0xFFFF;
      Iq2Group(tab.words[2 * (q & 0x1FF)], tab.words[2 * (q & 0x1FF) + 1],
               tab.signs[q >> 9], r.w + 8 * l);
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot0 = Accumulate8(0.0f, r.w, x);
    dot0 = Accumulate8(dot0, r.w + 8, x + 8);
    float dot1 = Accumulate8(0.0f, r.w + 16, x + 16);
    dot1 = Accumulate8(dot1, r.w + 24, x + 24);
    acc = __builtin_fmaf(r.low, dot0, acc);
    return __builtin_fmaf(r.high, dot1, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a, int t,
                                               const float* x,
                                               const float (&xr)[32],
                                               const uint32_t*,
                                               const Iq2Tab& tab) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t sc = (a.sc >> (8 * (t & 1))) & 0xFF;
    const float low = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
    const float high = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float w[8];
      const uint32_t q = ((l < 2 ? a.s0 : a.s1) >> (16 * (l & 1))) & 0xFFFF;
      Iq2Group(tab.words[2 * (q & 0x1FF)], tab.words[2 * (q & 0x1FF) + 1],
               tab.signs[q >> 9], w);
      float& dot = l < 2 ? dot0 : dot1;
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    acc = __builtin_fmaf(low, dot0, acc);
    return __builtin_fmaf(high, dot1, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    float xr[32] = {};
    return AccT<false>(acc, a, t, x, xr, g, tab);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* g,
                                               const Iq2Tab& tab) {
    return AccT<true>(acc, a, t, nullptr, xr, g, tab);
  }
};

/* IQ2_S (82 bytes): d, qs[32], signs[32], qh[8], scales[8]; the task's qs
 * and signs arrive as one word each, qh and the scale pair as u16s. */
template<>
struct Format<22> {
  static constexpr int kBlockBytes = 82;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 2048;
  static constexpr bool kXReg = true;
  struct Raw {
    uint32_t d, qs, signs, qh, sc;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    __builtin_memcpy(&r.qs, b + 2 + 4 * t, 4);
    __builtin_memcpy(&r.signs, b + 34 + 4 * t, 4);
    __builtin_memcpy(&r.qh, b + 66 + 2 * (t >> 1), 2);
    __builtin_memcpy(&r.sc, b + 74 + 2 * (t >> 1), 2);
    return r;
  }
  struct Decoded {
    float low, high;
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t*,
                                                   const Iq2Tab& tab) {
    Decoded r;
    const float d = HalfBits(a.d);
    const uint32_t qh = (a.qh >> (8 * (t & 1))) & 0xFF;
    const uint32_t sc = (a.sc >> (8 * (t & 1))) & 0xFF;
    r.low = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
    r.high = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t idx =
          ((a.qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
      Iq2Group(tab.words[2 * idx], tab.words[2 * idx + 1],
               (a.signs >> (8 * l)) & 0xFF, r.w + 8 * l);
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot0 = Accumulate8(0.0f, r.w, x);
    dot0 = Accumulate8(dot0, r.w + 8, x + 8);
    float dot1 = Accumulate8(0.0f, r.w + 16, x + 16);
    dot1 = Accumulate8(dot1, r.w + 24, x + 24);
    acc = __builtin_fmaf(r.low, dot0, acc);
    return __builtin_fmaf(r.high, dot1, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a, int t,
                                               const float* x,
                                               const float (&xr)[32],
                                               const uint32_t*,
                                               const Iq2Tab& tab) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t qh = (a.qh >> (8 * (t & 1))) & 0xFF;
    const uint32_t sc = (a.sc >> (8 * (t & 1))) & 0xFF;
    const float low = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
    const float high = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float w[8];
      const uint32_t idx =
          ((a.qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
      Iq2Group(tab.words[2 * idx], tab.words[2 * idx + 1],
               (a.signs >> (8 * l)) & 0xFF, w);
      float& dot = l < 2 ? dot0 : dot1;
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    acc = __builtin_fmaf(low, dot0, acc);
    return __builtin_fmaf(high, dot1, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    float xr[32] = {};
    return AccT<false>(acc, a, t, x, xr, g, tab);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* g,
                                               const Iq2Tab& tab) {
    return AccT<true>(acc, a, t, nullptr, xr, g, tab);
  }
};

/* IQ3_XXS (98 bytes): d, 64 grid bytes (eight per sub-block, four
 * magnitudes each), then per sub-block a u32 with four 7-bit sign indices
 * and a 4-bit scale. The task's eight grid bytes arrive as one word pair;
 * the 256 u32 grid entries are staged as words, entry i at words[i]. */
template<>
struct Format<18> {
  static constexpr int kBlockBytes = 98;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 256;
  static constexpr bool kXReg = true;
  struct Raw {
    uint32_t d, q0, q1, aux;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    uint64_t v;
    __builtin_memcpy(&v, b + 2 + 8 * t, 8);
    r.q0 = static_cast<uint32_t>(v);
    r.q1 = static_cast<uint32_t>(v >> 32);
    __builtin_memcpy(&r.aux, b + 66 + 4 * t, 4);
    return r;
  }
  struct Decoded {
    float scale;
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int,
                                                   const uint32_t*,
                                                   const Iq2Tab& tab) {
    Decoded r;
    const float d = HalfBits(a.d);
    const uint32_t aux = a.aux;
    r.scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t q = l < 2 ? a.q0 : a.q1;
      const uint32_t lo = (q >> (16 * (l & 1))) & 0xFF,
                     hi = (q >> (16 * (l & 1) + 8)) & 0xFF;
      Iq2Group(tab.words[lo], tab.words[hi], tab.signs[(aux >> (7 * l)) & 127],
               r.w + 8 * l);
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot = Accumulate8(dot, r.w + 8 * l, x + 8 * l);
    return __builtin_fmaf(r.scale, dot, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a, int,
                                               const float* x,
                                               const float (&xr)[32],
                                               const uint32_t*,
                                               const Iq2Tab& tab) {
#pragma clang fp reassociate(off)
    const float d = HalfBits(a.d);
    const uint32_t aux = a.aux;
    const float scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float w[8];
      const uint32_t q = l < 2 ? a.q0 : a.q1;
      const uint32_t lo = (q >> (16 * (l & 1))) & 0xFF,
                     hi = (q >> (16 * (l & 1) + 8)) & 0xFF;
      Iq2Group(tab.words[lo], tab.words[hi], tab.signs[(aux >> (7 * l)) & 127],
               w);
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    return __builtin_fmaf(scale, dot, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    float xr[32] = {};
    return AccT<false>(acc, a, t, x, xr, g, tab);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* g,
                                               const Iq2Tab& tab) {
    return AccT<true>(acc, a, t, nullptr, xr, g, tab);
  }
};

/* IQ3_S (110 bytes): d, qs[64], qh[8], signs[32], scales[4]. Task t takes
 * qs[8 t ..], qh[t], signs[4 t ..] and the scale nibble t % 2 of scales[t / 2]
 * (weight = d (1 + 2 s) * +-magnitude). Group l reads grid entries
 * qs[2 l] | bit 2 l of qh and qs[2 l + 1] | bit 2 l + 1, four magnitudes each,
 * with its own sign byte. */
template<>
struct Format<21> {
  static constexpr int kBlockBytes = 110;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 512;
  static constexpr bool kXReg = true;
  struct Raw {
    uint32_t d, q0, q1, signs, qh, sc;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.d, b, 2);
    uint64_t v;
    __builtin_memcpy(&v, b + 2 + 8 * t, 8);
    r.q0 = static_cast<uint32_t>(v);
    r.q1 = static_cast<uint32_t>(v >> 32);
    __builtin_memcpy(&r.qh, b + 66 + t, 1);
    __builtin_memcpy(&r.signs, b + 74 + 4 * t, 4);
    __builtin_memcpy(&r.sc, b + 106 + (t >> 1), 1);
    return r;
  }
  struct Decoded {
    float scale;
    float w[32];
  };
  static __device__ __forceinline__ float Scale(const Raw& a, int t) {
    return HalfBits(a.d) *
           static_cast<float>(1 + 2 * ((a.sc >> (4 * (t & 1))) & 0xFu));
  }
  static __device__ __forceinline__ void Group(const Raw& a, int l,
                                               const Iq2Tab& tab, float* w) {
    const uint32_t q = l < 2 ? a.q0 : a.q1;
    const uint32_t lo = (q >> (16 * (l & 1))) & 0xFF,
                   hi = (q >> (16 * (l & 1) + 8)) & 0xFF;
    const uint32_t i0 = lo | ((a.qh << (8 - 2 * l)) & 0x100u),
                   i1 = hi | ((a.qh << (7 - 2 * l)) & 0x100u);
    Iq2Group(tab.words[i0], tab.words[i1], (a.signs >> (8 * l)) & 0xFFu, w);
  }
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t*,
                                                   const Iq2Tab& tab) {
    Decoded r;
    r.scale = Scale(a, t);
#pragma unroll
    for (int l = 0; l < 4; ++l)
      Group(a, l, tab, r.w + 8 * l);
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot = Accumulate8(dot, r.w + 8 * l, x + 8 * l);
    return __builtin_fmaf(r.scale, dot, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a, int t,
                                               const float* x,
                                               const float (&xr)[32],
                                               const uint32_t*,
                                               const Iq2Tab& tab) {
#pragma clang fp reassociate(off)
    const float scale = Scale(a, t);
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float w[8];
      Group(a, l, tab, w);
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    return __builtin_fmaf(scale, dot, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    float xr[32] = {};
    return AccT<false>(acc, a, t, x, xr, g, tab);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* g,
                                               const Iq2Tab& tab) {
    return AccT<true>(acc, a, t, nullptr, xr, g, tab);
  }
};

/* Q4_K (144 bytes, 16-byte aligned blocks): the dense GEMV's task split
 * (DecodeQ45K/DotQ45K), one header and one 16-byte payload load per task.
 * The task's 32 values live in two 16-value slices 32 apart, so the fused
 * gate/up pass keeps the plain two-read accumulation. Serves the DSpark
 * drafter's routed experts (FP32 activations against mmvq's Q8_1). */
template<>
struct Format<12> {
  static constexpr int kBlockBytes = 144;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 0;
  static constexpr bool kXReg = false;
  struct Raw {
    uint4 header, q;
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    const int p = t >> 1, h = t & 1;
    return {*reinterpret_cast<const uint4*>(b),
            *reinterpret_cast<const uint4*>(b + 16 + 32 * p + 16 * h)};
  }
  struct Decoded {
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t*,
                                                   const Iq2Tab&) {
    Decoded r;
    ds41_gemv_tasks::DecodeQ45K<false>({a.header, a.q, {}}, t, r.w);
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int t,
                                                     const float* x) {
    /* The kernel hands the task's 32-float slice; DotQ45K offsets by the
     * task itself, so pass the block base. */
    return acc + ds41_gemv_tasks::DotQ45K(0.0f, r.w, t, x - 32 * t);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    return AccDecoded(acc, Decode(a, t, g, tab), t, x);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* grid,
                                               const Iq2Tab& tab) {
    return Acc(acc, a, t, xr, grid, tab);
  }
};

/* Q2_K (84 bytes): d, dmin, 16 scale/min bytes (one per 16-value sub-block)
 * and 64 qs bytes (two bits per value). Task t holds sub-blocks 2t and 2t+1
 * contiguously: one scale word and one 8-byte payload load. Weight =
 * d sc v - dmin mn with v in {0..3}. */
template<>
struct Format<10> {
  static constexpr int kBlockBytes = 84;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 0;
  static constexpr bool kXReg = false;
  struct Raw {
    uint32_t dm, sc;
    uint32_t qs[8];
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    Raw r{};
    __builtin_memcpy(&r.dm, b + 80, 4);
    __builtin_memcpy(&r.sc, b + 2 * t, 2);
    __builtin_memcpy(r.qs, b + 16 + 32 * (t >> 2), 32);
    return r;
  }
  struct Decoded {
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int t,
                                                   const uint32_t*,
                                                   const Iq2Tab&) {
    Decoded r;
    const float d = HalfBits(a.dm & 0xFFFFu), dmin = HalfBits(a.dm >> 16);
    const uint32_t shift = 2u * (t & 3);
    const uint32_t sb0 = a.sc & 0xFFu, sb1 = (a.sc >> 8) & 0xFFu;
    const float dsc0 = d * static_cast<float>(sb0 & 0xFu),
                off0 = dmin * static_cast<float>(sb0 >> 4);
    const float dsc1 = d * static_cast<float>(sb1 & 0xFu),
                off1 = dmin * static_cast<float>(sb1 >> 4);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t byte = (a.qs[i >> 2] >> (8 * (i & 3))) & 0xFFu;
      r.w[i] = dsc0 * static_cast<float>((byte >> shift) & 3u) - off0;
    }
#pragma unroll
    for (int i = 16; i < 32; ++i) {
      const uint32_t byte = (a.qs[i >> 2] >> (8 * (i & 3))) & 0xFFu;
      r.w[i] = dsc1 * static_cast<float>((byte >> shift) & 3u) - off1;
    }
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
    return acc + Accumulate<32>(0.0f, r.w, x);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int t,
                                              const float* x, const uint32_t* g,
                                              const Iq2Tab& tab) {
    return AccDecoded(acc, Decode(a, t, g, tab), t, x);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int t,
                                               const float (&xr)[32],
                                               const uint32_t* grid,
                                               const Iq2Tab& tab) {
    return Acc(acc, a, t, xr, grid, tab);
  }
};

/* Eight MXFP4 values from two qs words, the low (kHigh false) or high
 * nibbles of their eight bytes, as signed doubled E2M1 magnitudes
 * {0, 1, 2, 3, 4, 6, 8, 12}. Each is an FP16 value with a zero low byte:
 * one byte permute looks up four high bytes, the code's top bit becomes
 * their sign, and two more permutes spread them into FP16 pairs. The
 * conversion to float is exact; a single-token FMA takes the FP16 operand
 * directly (v_fma_mix_f32), so a weight costs about 1.3 decode
 * instructions instead of a byte conversion and three for its sign. */
template<bool kHigh>
__device__ __forceinline__ void Mxfp4Group(uint32_t w0, uint32_t w1,
                                           float* out) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t word = h ? w1 : w0;
    const uint32_t codes = kHigh ? word >> 4 : word;
    const uint32_t signs = kHigh ? word : word << 4;
    /* v_perm_b32 selects bytes 0-3 of the second operand and 4-7 of the
     * first: the FP16 high bytes of 0, 1, 2, 3 and 4, 6, 8, 12. */
    const uint32_t high =
        __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) |
        (signs & 0x80808080u);
    const uint32_t p01 = __builtin_amdgcn_perm(high, 0u, 0x050C040Cu);
    const uint32_t p23 = __builtin_amdgcn_perm(high, 0u, 0x070C060Cu);
    float* o = out + 4 * h;
    o[0] = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(p01)));
    o[1] = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(p01 >> 16)));
    o[2] = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(p23)));
    o[3] = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(p23 >> 16)));
  }
}

/* The same eight values as Mxfp4Group, for decodes that feed several tokens
 * (Decode): float magnitudes from v_cvt_f32_ubyte and an xor for the sign.
 * Grouped kernels keep the floats for every token's FMAs, where this form
 * measured 1% faster at 16 tokens than converting FP16 values. */
template<bool kHigh>
__device__ __forceinline__ void Mxfp4GroupFloat(uint32_t w0, uint32_t w1,
                                                float* out) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t word = h ? w1 : w0;
    const uint32_t nib = (kHigh ? word >> 4 : word) & 0x0F0F0F0Fu;
    /* The table bytes 0, 1, 2, 3 and 4, 6, 8, 12. */
    const uint32_t mag =
        __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, nib & 0x07070707u);
    const uint32_t sign = nib & 0x08080808u;
    float* o = out + 4 * h;
    o[0] = __uint_as_float(__float_as_uint(UByte<0>(mag)) ^
                           ((sign << 28) & 0x80000000u));
    o[1] = __uint_as_float(__float_as_uint(UByte<1>(mag)) ^
                           ((sign << 20) & 0x80000000u));
    o[2] = __uint_as_float(__float_as_uint(UByte<2>(mag)) ^
                           ((sign << 12) & 0x80000000u));
    o[3] = __uint_as_float(__float_as_uint(UByte<3>(mag)) ^
                           ((sign << 4) & 0x80000000u));
  }
}

/* MXFP4 (OCP microscaling, 17-byte blocks of 32 values: an E8M0 exponent
 * and 16 qs bytes, value j in the low nibble of byte j and value j + 16 in
 * its high nibble). Eight blocks form the kernels' 256-value block, 136
 * bytes, and task t takes block t. A block starts at byte 17 t, so the task
 * loads the five aligned words around it and shifts the 16 qs bytes out of
 * them; rows and experts are 8-byte aligned (k / 32 * 17 bytes per row with
 * k a multiple of 256). Weight = 2^(e - 128) * doubled E2M1 value: the
 * scale is a power of two, applied once to the block's dot product. */
template<>
struct Format<39> {
  static constexpr int kBlockBytes = 136;
  static constexpr bool kIq1Grid = false;
  static constexpr int kIq2Words = 0;
  static constexpr bool kXReg = true;
  struct Raw {
    float scale;
    uint32_t q[4];
  };
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    const int off = 17 * t;
    const auto* a = static_cast<const uint32_t*>(
        __builtin_assume_aligned(b + (off & ~3), 4));
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i)
      w[i] = a[i];
    return Unpack(w, off);
  }
  /* The same words of the block at byte `at` of `w`. */
  static __device__ __forceinline__ Raw
  Load(const ds41_gemv_tasks::OnceRead& weights, uint32_t at, int t) {
    const int off = 17 * t;
    at += off & ~3;
    const uint4 a = weights.Words4(at);
    const uint32_t w[5] = {a.x, a.y, a.z, a.w, weights.Word(at + 16)};
    return Unpack(w, off);
  }
  static __device__ __forceinline__ Raw Unpack(const uint32_t (&w)[5],
                                               int off) {
    const uint32_t lead = static_cast<uint32_t>(off & 3);
    Raw r;
    r.scale = Scale((w[0] >> (8 * lead)) & 0xFFu);
    /* qs starts lead + 1 bytes into w: a whole word when lead is 3. */
#pragma unroll
    for (int i = 0; i < 4; ++i)
      r.q[i] = lead == 3 ? w[i + 1]
                         : __builtin_amdgcn_alignbyte(w[i + 1], w[i], lead + 1);
    return r;
  }
  /* 2^(e - 128), the E8M0 scale times the half of the doubled values. */
  static __device__ __forceinline__ float Scale(uint32_t e) {
    return __uint_as_float(e > 1 ? (e - 1) << 23 : 0x00200000u << e);
  }
  struct Decoded {
    float scale;
    float w[32];
  };
  static __device__ __forceinline__ Decoded Decode(const Raw& a, int,
                                                   const uint32_t*,
                                                   const Iq2Tab&) {
    Decoded r;
    r.scale = a.scale;
    Mxfp4GroupFloat<false>(a.q[0], a.q[1], r.w);
    Mxfp4GroupFloat<false>(a.q[2], a.q[3], r.w + 8);
    Mxfp4GroupFloat<true>(a.q[0], a.q[1], r.w + 16);
    Mxfp4GroupFloat<true>(a.q[2], a.q[3], r.w + 24);
    return r;
  }
  static __device__ __forceinline__ float AccDecoded(float acc,
                                                     const Decoded& r, int,
                                                     const float* x) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dot = Accumulate8(dot, r.w + 8 * l, x + 8 * l);
    return __builtin_fmaf(r.scale, dot, acc);
  }
  template<bool kReg>
  static __device__ __forceinline__ float AccT(float acc, const Raw& a,
                                               const float* x,
                                               const float (&xr)[32]) {
#pragma clang fp reassociate(off)
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      /* The fused pairs (kReg) hold two rows' weights: their FMAs take
       * floats, which measured faster there than the FP16 operands. */
      float w[8];
      if constexpr (kReg) {
        if (l < 2)
          Mxfp4GroupFloat<false>(a.q[2 * l], a.q[2 * l + 1], w);
        else
          Mxfp4GroupFloat<true>(a.q[2 * (l - 2)], a.q[2 * (l - 2) + 1], w);
      } else {
        if (l < 2)
          Mxfp4Group<false>(a.q[2 * l], a.q[2 * l + 1], w);
        else
          Mxfp4Group<true>(a.q[2 * (l - 2)], a.q[2 * (l - 2) + 1], w);
      }
      if constexpr (kReg)
        dot = AccumulateR8(dot, w, xr, 8 * l);
      else
        dot = Accumulate8(dot, w, x + 8 * l);
    }
    return __builtin_fmaf(a.scale, dot, acc);
  }
  static __device__ __forceinline__ float Acc(float acc, const Raw& a, int,
                                              const float* x, const uint32_t*,
                                              const Iq2Tab&) {
    float xr[32] = {};
    return AccT<false>(acc, a, x, xr);
  }
  static __device__ __forceinline__ float AccR(float acc, const Raw& a, int,
                                               const float (&xr)[32],
                                               const uint32_t*, const Iq2Tab&) {
    return AccT<true>(acc, a, nullptr, xr);
  }
};

/* MXFP4 with a row's exponents after its codes (ds41_mxfp4_rows.hpp): the same
 * blocks, which RowReader loads. */
template<>
struct Format<DS41_V41_MXFP4_ROWS> : Format<39> {};

/* Task t's blocks of a row, and the bytes from one row to the next. */
template<int kType>
struct RowReader {
  using F = Format<kType>;
  static __host__ __device__ constexpr uint32_t Bytes(uint32_t blocks) {
    return blocks * F::kBlockBytes;
  }
  const uint8_t* row;
  __device__ __forceinline__ RowReader(const uint8_t* at, uint32_t, int)
      : row(at) {}
  __device__ __forceinline__ typename F::Raw Load(uint32_t blk, int t) const {
    return F::Load(row + (uint64_t)blk * F::kBlockBytes, t);
  }
};
template<>
struct RowReader<DS41_V41_MXFP4_ROWS> {
  using F = Format<DS41_V41_MXFP4_ROWS>;
  static __host__ __device__ constexpr uint32_t Bytes(uint32_t blocks) {
    return ds41_mxfp4_rows::RowBytes(blocks);
  }
  const uint8_t* row;
  ds41_mxfp4_rows::Exponents exponents;
  __device__ __forceinline__ RowReader(const uint8_t* at, uint32_t blocks,
                                       int t)
      : row(at) {
    if (at)
      exponents = ds41_mxfp4_rows::Load(at, blocks, t);
  }
  __device__ __forceinline__ F::Raw Load(uint32_t blk, int t) const {
    const uint4 q =
        *reinterpret_cast<const uint4*>(row + (uint64_t)blk * 128 + 16 * t);
    return {F::Scale(exponents.At(blk)), {q.x, q.y, q.z, q.w}};
  }
};

/* The global u64 grid table of one IQ2 format, staged to LDS by the kernels. */
template<int kType>
__device__ __forceinline__ const uint64_t* Iq2GridTable() {
  if constexpr (kType == 16)
    return iq2xxs_grid;
  else if constexpr (kType == 17)
    return iq2xs_grid;
  else
    return iq2s_grid;
}

/* Stages one format's grid words and the sign table in LDS (the caller
 * synchronizes): the IQ2 u64 entries as lo/hi word pairs, the IQ3 u32 entries
 * as they are. */
template<int kType>
__device__ __forceinline__ void StageIq2(uint32_t* words, uint8_t* signs) {
  if constexpr (kType == 18) {
    for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x)
      words[i] = iq3xxs_grid[i];
  } else if constexpr (kType == 21) {
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x)
      words[i] = iq3s_grid[i];
  } else {
    for (uint32_t i = threadIdx.x; i < Format<kType>::kIq2Words / 2;
         i += blockDim.x) {
      const uint64_t g = Iq2GridTable<kType>()[i];
      words[2 * i] = static_cast<uint32_t>(g);
      words[2 * i + 1] = static_cast<uint32_t>(g >> 32);
    }
  }
  for (uint32_t i = threadIdx.x; i < 128; i += blockDim.x)
    signs[i] = ksigns_iq2xs[i];
}

/* Grid (row tiles of 32, slots). The raw words of U blocks are loaded before
 * any of them is decoded. */
/* Row sums of one expert matrix; with kSwiGLU, a wave takes the same rows
 * of the gate (w) and up (w_up) matrices and stores
 * route_w[slot] * silu(min(gate, limit)) * clamp(up, +-limit). */
template<int kType, int U, bool kSwiGLU, bool kTable, bool kPair = false,
         int kTiles = 1>
__global__ void __launch_bounds__(kWave* kWaves)
    expert_gemv_kernel(const uint8_t* __restrict__ w,
                       const uint8_t* __restrict__ w_up,
                       const uint8_t* const* __restrict__ w_table,
                       const uint8_t* const* __restrict__ w_up_table,
                       const float* __restrict__ route_w, float limit,
                       const float* __restrict__ x, float* __restrict__ y,
                       uint32_t m, uint32_t k, const int32_t* __restrict__ ids,
                       uint64_t expert_bytes, uint32_t x_slot,
                       uint32_t slots_per_x, int zero_dropped,
                       const uint32_t* done, uint32_t count,
                       ds41_read_meter meter) {
  using F = Format<kType>;
  /* kPair: a lane group takes rows r and r + 4 of one matrix through the
   * fused pass's second stream, so x loads once for both. */
  constexpr bool kTwo = kSwiGLU || kPair;
  constexpr uint32_t kRows = (kPair ? 8 : 4) * kWaves;
  __shared__ uint32_t grid[F::kIq1Grid ? NGRID_IQ1S : 1];
  __shared__ uint32_t iq2_words[F::kIq2Words ? F::kIq2Words : 1];
  __shared__ uint8_t iq2_signs[F::kIq2Words ? 128 : 1];
  int32_t id;
  if (kSwiGLU && !kTable && done) {
    ds41_ticket_wait(done, count);
    id = __builtin_amdgcn_readfirstlane(__hip_atomic_load(
        ids + blockIdx.y, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
  } else {
    id = ids[blockIdx.y];
  }
  ds41_meter_add(meter);
  y += (uint64_t)blockIdx.y * m;
  if (id < 0) {  // dropped slot, or one a grouped launch computes
    if (zero_dropped && id != kSkipSlot) {
      for (int tile = 0; tile < kTiles; ++tile) {
        const uint32_t base_row = (blockIdx.x * kTiles + tile) * kRows;
        for (uint32_t r = threadIdx.x; r < kRows; r += blockDim.x)
          if (base_row + r < m)
            y[base_row + r] = 0.0f;
      }
    }
    return;
  }
  if constexpr (F::kIq1Grid) {
    const auto* src = reinterpret_cast<const uint4*>(iq1s_grid_gpu);
    auto* dst = reinterpret_cast<uint4*>(grid);
    for (uint32_t i = threadIdx.x; i < NGRID_IQ1S / 4; i += blockDim.x)
      dst[i] = src[i];
    __syncthreads();
  }
  if constexpr (F::kIq2Words) {
    StageIq2<kType>(iq2_words, iq2_signs);
    __syncthreads();
  }
  const Iq2Tab tab{iq2_words, iq2_signs};
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int t = lane % 8;
  const float* xt = x + (uint64_t)(blockIdx.y / slots_per_x) * x_slot + 32 * t;
  const uint32_t blocks_per_row = k / 256;
  const uint64_t row_stride = RowReader<kType>::Bytes(blocks_per_row);
  for (int tile = 0; tile < kTiles; ++tile) {
    const uint32_t row = (blockIdx.x * kTiles + tile) * kRows +
                         wave * (kPair ? 8 : 4) + lane / 8;
    if (row >= m)
      return;
    /* The resident layout keeps its original address arithmetic; a runtime
     * choice here rescheduled the IQ2 loops with dependency delays. */
    const uint64_t row_bytes = (uint64_t)row * row_stride;
    const uint64_t offset = (uint64_t)id * expert_bytes + row_bytes;
    const uint8_t* base =
        kTable ? table_row(w_table, id) + row_bytes : w + offset;
    const uint8_t* base_up =
        kSwiGLU
            ? (kTable ? table_row(w_up_table, id) + row_bytes : w_up + offset)
        : kPair ? base + 4 * row_stride
                : nullptr;
    const ds41_gemv_tasks::OnceRead weights(
        kTable ? table_row(w_table, id) : w + (uint64_t)id * expert_bytes);
    const RowReader<kType> own(base, blocks_per_row, t);
    const RowReader<kType> own_up(base_up, blocks_per_row, t);
    float acc = 0.0f;
    float acc_up = 0.0f;
    uint32_t blk = 0;
    for (; blk + U <= blocks_per_row; blk += U) {
      typename F::Raw raw[U];
      typename F::Raw raw_up[kTwo ? U : 1];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if constexpr (kType == 39 && !kTwo)
          raw[u] = F::Load(weights,
                           (uint32_t)row_bytes + (blk + u) * F::kBlockBytes, t);
        else
          raw[u] = own.Load(blk + u, t);
        if constexpr (kTwo)
          raw_up[u] = own_up.Load(blk + u, t);
      }
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const float* xb = xt + (blk + u) * 256;
        if constexpr (kTwo && F::kXReg) {
          /* x loads once per block, feeding the gate and up accumulations. */
          float xr[32];
#pragma unroll
          for (int i = 0; i < 32; i += 4) {
            const float4 f = *reinterpret_cast<const float4*>(xb + i);
            xr[i] = f.x;
            xr[i + 1] = f.y;
            xr[i + 2] = f.z;
            xr[i + 3] = f.w;
          }
          acc = F::AccR(acc, raw[u], t, xr, grid, tab);
          acc_up = F::AccR(acc_up, raw_up[u], t, xr, grid, tab);
        } else {
          acc = F::Acc(acc, raw[u], t, xb, grid, tab);
          if constexpr (kTwo)
            acc_up = F::Acc(acc_up, raw_up[u], t, xb, grid, tab);
        }
      }
    }
    for (; blk < blocks_per_row; ++blk) {
      const typename F::Raw raw = own.Load(blk, t);
      typename F::Raw raw_up{};
      if constexpr (kTwo)
        raw_up = own_up.Load(blk, t);
      const float* xb = xt + blk * 256;
      if constexpr (kTwo && F::kXReg) {
        float xr[32];
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
          const float4 f = *reinterpret_cast<const float4*>(xb + i);
          xr[i] = f.x;
          xr[i + 1] = f.y;
          xr[i + 2] = f.z;
          xr[i + 3] = f.w;
        }
        acc = F::AccR(acc, raw, t, xr, grid, tab);
        acc_up = F::AccR(acc_up, raw_up, t, xr, grid, tab);
      } else {
        acc = F::Acc(acc, raw, t, xb, grid, tab);
        if constexpr (kTwo)
          acc_up = F::Acc(acc_up, raw_up, t, xb, grid, tab);
      }
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      acc += ds41_xor_lane(acc, offset);
      if constexpr (kTwo)
        acc_up += ds41_xor_lane(acc_up, offset);
    }
    if (t == 0) {
      if constexpr (kPair) {
        y[row] = acc;
        y[row + 4] = acc_up;
      } else if constexpr (kSwiGLU) {
        float g = acc;
        float u = acc_up;
        if (limit > 0.0f) {
          u = fminf(fmaxf(u, -limit), limit);
          g = fminf(g, limit);
        }
        const float h = g / (1.0f + expf(-g)) * u;
        y[row] = route_w
                     ? __hip_atomic_load(route_w + blockIdx.y, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT) *
                           h
                     : h;
      } else {
        y[row] = acc;
      }
    }
  }
}

/* The value of lane ^ 8 or lane ^ 16, a register move. */
template<int kOffset>
__device__ __forceinline__ float XorLane(float value) {
  static_assert(kOffset == 8 || kOffset == 16);
  const uint32_t v = __float_as_uint(value);
  if constexpr (kOffset == 16)
    return __uint_as_float(__builtin_amdgcn_permlanex16(
        v, v, 0x76543210u, 0xFEDCBA98u, false, false));
  else
    return __uint_as_float(__builtin_amdgcn_permlane16(
        v, v, 0xFEDCBA98u, 0x76543210u, false, false));
}

/* One token's MXFP4 experts read DRAM as fast as a plain read of their bytes
 * (240 GB/s), with expert_gemv_kernel's results bit for bit:
 * - A workgroup reads its rows' cache lines whole and once, and hands the
 *   bytes to its lanes through LDS. Lanes that load their own 17 bytes split
 *   lines between loads, which holds DRAM to 200-220 GB/s whatever the lanes
 *   compute.
 * - The activations come from LDS too. A vector load returns behind the loads
 *   queued before it, so one that hits the L0 cache still waits for DRAM. */
constexpr uint32_t kLine = 128;

/* Reads `bytes` from `w` on into `lds`, whole lines, shared by a workgroup of
 * kThreads (the caller synchronizes). Returns the offset of w's first byte. */
template<uint32_t kThreads, uint32_t kBytes>
__device__ __forceinline__ uint32_t ShareLines(const uint8_t* w, uint4* lds) {
  constexpr uint32_t kSteps =
      (kBytes + kLine + kThreads * 16 - 1) / (kThreads * 16);
  const uint32_t lead = (uint32_t)((uintptr_t)w % kLine);
  const uint32_t words = (lead + kBytes + kLine - 1) / kLine * (kLine / 16);
  const ds41_gemv_tasks::OnceRead weights(w - lead);
  uint4 v[kSteps];
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s)
    if (s * kThreads + threadIdx.x < words)
      v[s] = weights.Words4((s * kThreads + threadIdx.x) * 16);
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s)
    if (s * kThreads + threadIdx.x < words)
      lds[s * kThreads + threadIdx.x] = v[s];
  return lead;
}

/* The MXFP4 rows that ShareLines left at byte `at` of `lds`, for lane `lane`
 * of their wave, which takes block 32 s + lane in its step s. */
template<int kType, uint32_t kBlocks>
struct SharedRow {
  static constexpr uint32_t kBytes = RowReader<kType>::Bytes(kBlocks);
  const uint4* lds;
  uint32_t at;
  __device__ __forceinline__ SharedRow(const uint4* words, uint32_t row)
      : lds(words), at(row) {}
  __device__ __forceinline__ void Start(uint32_t) {}
  /* Block 8 b + t. */
  __device__ __forceinline__ Format<39>::Raw Block(uint32_t b,
                                                   uint32_t t) const {
    const uint32_t from = at + b * Format<39>::kBlockBytes + 17 * t;
    const uint32_t* const a = reinterpret_cast<const uint32_t*>(lds) + from / 4;
    const uint32_t words[5] = {a[0], a[1], a[2], a[3], a[4]};
    return Format<39>::Unpack(words, (int)(from % 4));
  }
};
template<uint32_t kBlocks>
struct SharedRow<DS41_V41_MXFP4_ROWS, kBlocks> {
  static constexpr uint32_t kBytes = ds41_mxfp4_rows::RowBytes(kBlocks);
  const uint4* codes;
  ds41_mxfp4_rows::Exponents exponents;
  __device__ __forceinline__ SharedRow(const uint4* words, uint32_t row)
      : codes(words + row / 16) {}
  /* Once the row is there, for the lane's task. */
  __device__ __forceinline__ void Start(uint32_t t) {
    constexpr uint32_t kWords = ds41_mxfp4_rows::TaskWords(kBlocks);
    const auto* const words =
        reinterpret_cast<const uint32_t*>(codes + 8 * kBlocks) + kWords * t;
    exponents = {words[0], words[kWords - 1]};
  }
  __device__ __forceinline__ Format<39>::Raw Block(uint32_t b,
                                                   uint32_t t) const {
    const uint4 q = codes[8 * b + t];
    return {Format<39>::Scale(exponents.At(b)), {q.x, q.y, q.z, q.w}};
  }
};

/* acc plus an MXFP4 block times its 32 activations, kStride apart in fours. */
template<int kStride>
__device__ __forceinline__ float AddSharedBlock(float acc,
                                                const Format<39>::Raw& raw,
                                                const float4* x) {
#pragma clang fp reassociate(off)
  float dot = 0.0f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    float w[8];
    if (l < 2)
      Mxfp4Group<false>(raw.q[2 * l], raw.q[2 * l + 1], w);
    else
      Mxfp4Group<true>(raw.q[2 * (l - 2)], raw.q[2 * (l - 2) + 1], w);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4 v = x[(2 * l + h) * kStride];
      dot = __builtin_fmaf(w[4 * h], v.x, dot);
      dot = __builtin_fmaf(w[4 * h + 1], v.y, dot);
      dot = __builtin_fmaf(w[4 * h + 2], v.z, dot);
      dot = __builtin_fmaf(w[4 * h + 3], v.w, dot);
    }
  }
  return __builtin_fmaf(raw.scale, dot, acc);
}

/* The expert of `slot`, or a negative id; waits for the ticket. */
__device__ __forceinline__ int32_t SlotExpert(const int32_t* ids, uint32_t slot,
                                              const uint32_t* done,
                                              uint32_t count) {
  if (!done)
    return ids[slot];
  ds41_ticket_wait(done, count);
  return __builtin_amdgcn_readfirstlane(__hip_atomic_load(
      ids + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

/* The fused gate and up (k = kPairK): a wave takes one row, four blocks at a
 * time over its 32 lanes, all of the gate row and then all of the up row. A
 * row's sum runs over its blocks in order, per sub-block t. The scale is a
 * power of two, so scale * dot is exact, and lane (0, t) adds the four blocks'
 * products in turn. The experts take turns workgroup by workgroup: DRAM then
 * works on some while the last level cache serves those that
 * ds41_v41_guess_routes had read ahead. */
constexpr uint32_t kPairK = 5120, kPairBlocks = 4;
template<int kType, bool kTable>
__global__ void __launch_bounds__(kWave* kWaves)
    expert_row_pair_kernel(const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ w_up,
                           const uint8_t* const* __restrict__ w_table,
                           const uint8_t* const* __restrict__ w_up_table,
                           const float* __restrict__ route_w, float limit,
                           const float* __restrict__ x, float* __restrict__ y,
                           uint32_t m, const int32_t* __restrict__ ids,
                           uint64_t expert_bytes, uint32_t x_slot,
                           uint32_t slots_per_x, int zero_dropped,
                           const uint32_t* done, uint32_t count,
                           ds41_read_meter meter) {
  using Row = SharedRow<kType, kPairK / 256>;
  constexpr uint32_t kRowBytes = Row::kBytes;
  constexpr uint32_t kBytes = kWaves * kRowBytes;
  constexpr uint32_t kSteps = kPairK / 256 / kPairBlocks;
  static_assert(kBytes % kLine == 0);
  __shared__ uint4 rows[(kBytes + kLine) / 16];
  __shared__ float4 xs[kPairK / 4];
  const uint32_t slot = blockIdx.x, tile = blockIdx.y;
  const int32_t id = SlotExpert(ids, slot, done, count);
  ds41_meter_add(meter);
  const uint32_t lane = threadIdx.x % kWave;
  const uint32_t wave = threadIdx.x / kWave;
  y += (uint64_t)slot * m + tile * kWaves + wave;
  if (id < 0) {  // dropped slot, or one a grouped launch computes
    if (zero_dropped && id != kSkipSlot && lane == 0)
      *y = 0.0f;
    return;
  }
  /* Four i of the 32 activations that a lane takes in a step lie at
   * step * 256 + i * 32 + lane: its wave's lanes then read banks of their own.
   */
  const auto* const from = reinterpret_cast<const float4*>(
      x + (uint64_t)(slot / slots_per_x) * x_slot);
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s)
    xs[s * 256 + wave * kWave + lane] = from[s * 256 + lane * 8 + wave];
  const uint64_t at = (uint64_t)tile * kBytes;
  float sum[2];
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    if (part)
      __syncthreads();
    Row row(rows,
            wave * kRowBytes +
                ShareLines<kWave * kWaves, kBytes>(
                    (kTable ? table_row(part ? w_up_table : w_table, id)
                            : (part ? w_up : w) + (uint64_t)id * expert_bytes) +
                        at,
                    rows));
    __syncthreads();
    row.Start(lane % 8);
    float acc = 0.0f;
    for (uint32_t s = 0; s < kSteps; ++s) {
#pragma clang fp reassociate(off)
      const float p = AddSharedBlock<kWave>(
          0.0f, row.Block(s * kPairBlocks + lane / 8, lane % 8),
          xs + s * 256 + lane);
      const float p1 = XorLane<8>(p);
      acc += p;
      acc += p1;
      acc += XorLane<16>(p);
      acc += XorLane<16>(p1);
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
      acc += ds41_xor_lane(acc, o);
    sum[part] = acc;
  }
  if (lane != 0)
    return;
  float g = sum[0];
  float u = sum[1];
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  const float h = g / (1.0f + expf(-g)) * u;
  *y = route_w ? __hip_atomic_load(route_w + slot, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT) *
                     h
               : h;
}

/* The down projection (k = kDownK), whose slots have activations of their own:
 * a wave takes four rows, eight lanes a row. */
constexpr uint32_t kDownK = 2304, kDownWaves = 2;
constexpr uint32_t kDownRows = 4 * kDownWaves;
template<int kType, bool kTable>
__global__ void __launch_bounds__(kWave* kDownWaves)
    expert_down_kernel(const uint8_t* __restrict__ w,
                       const uint8_t* const* __restrict__ w_table,
                       const float* __restrict__ x, float* __restrict__ y,
                       uint32_t m, const int32_t* __restrict__ ids,
                       uint64_t expert_bytes, uint32_t x_slot,
                       uint32_t slots_per_x, int zero_dropped,
                       const uint32_t* done, uint32_t count,
                       ds41_read_meter meter) {
  constexpr uint32_t kBlocks = kDownK / 256;
  using Row = SharedRow<kType, kBlocks>;
  constexpr uint32_t kRowBytes = Row::kBytes;
  constexpr uint32_t kBytes = kDownRows * kRowBytes;
  __shared__ uint4 rows[(kBytes / kLine + 2) * (kLine / 16)];
  __shared__ float4 xs[kDownK / 4];
  const uint32_t slot = blockIdx.y;
  const int32_t id = SlotExpert(ids, slot, done, count);
  ds41_meter_add(meter);
  const uint32_t t = threadIdx.x % 8;
  y += (uint64_t)slot * m + blockIdx.x * kDownRows + threadIdx.x / 8;
  if (id < 0) {
    if (zero_dropped && id != kSkipSlot && t == 0)
      *y = 0.0f;
    return;
  }
  /* Four i of block b's sub-block t at b * 64 + i * 8 + t. */
  const auto* const from = reinterpret_cast<const float4*>(
      x + (uint64_t)(slot / slots_per_x) * x_slot);
#pragma unroll
  for (uint32_t i = threadIdx.x; i < kDownK / 4; i += kWave * kDownWaves)
    xs[i] = from[i / 64 * 64 + i % 8 * 8 + i / 8 % 8];
  Row row(rows, threadIdx.x / 8 * kRowBytes +
                    ShareLines<kWave * kDownWaves, kBytes>(
                        (kTable ? table_row(w_table, id)
                                : w + (uint64_t)id * expert_bytes) +
                            (uint64_t)blockIdx.x * kBytes,
                        rows));
  __syncthreads();
  row.Start(t);
  float acc = 0.0f;
  for (uint32_t b = 0; b < kBlocks; ++b)
    acc = AddSharedBlock<8>(acc, row.Block(b, t), xs + b * 64 + t);
#pragma unroll
  for (int o = 4; o > 0; o >>= 1)
    acc += ds41_xor_lane(acc, o);
  if (t == 0)
    *y = acc;
}

/* ds41_v41_expert_plan: one block of kPlanSlots threads groups the slots of
 * `ids` by expert. plan[0] is the group count; group g, at plan + 1 + g *
 * kPlanGroup, holds the expert id, the slot count and the slots in ascending
 * order. The `slots` ints after the groups repeat each slot's expert id when no
 * other slot shares it (or it is dropped) and hold kSkipSlot otherwise; the
 * `slots` ints after those are ds41_v41_plan_experts. */
constexpr int kPlanCols = DS41_V41_EXPERT_PLAN_COLS;
constexpr int kPlanGroup = 2 + kPlanCols;
constexpr int kPlanSlots = DS41_V41_EXPERT_PLAN_SLOTS;

__global__ void expert_plan_kernel(const int32_t* __restrict__ ids,
                                   uint32_t slots, int32_t* __restrict__ plan,
                                   uint32_t* done, uint32_t count_before) {
  if (done)
    ds41_ticket_wait(done, count_before);
  __shared__ int32_t sid[kPlanSlots];
  __shared__ int32_t
      first_of[kPlanSlots];  // the first slot holding each slot's expert
  __shared__ int32_t group_of[kPlanSlots];  // the group of each leading slot
  const uint32_t s = threadIdx.x;
  if (s < slots)
    sid[s] =
        __hip_atomic_load(ids + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  int32_t id = 0, col = 0, count = 0, first = (int32_t)s;
  if (s < slots) {
    id = sid[s];
    for (uint32_t o = 0; o < slots; ++o) {
      const bool same = sid[o] == id;
      count += same;
      if (o < s && same) {
        ++col;
        if ((int32_t)o < first)
          first = (int32_t)o;
      }
    }
    first_of[s] = first;
  }
  __syncthreads();
  /* Groups are numbered by their first slot: a leader's group counts the
   * leaders before it. */
  if (s < slots && first == (int32_t)s) {
    int32_t group = 0;
    for (uint32_t o = 0; o < s; ++o)
      group += first_of[o] == (int32_t)o;
    group_of[s] = group;
  }
  __syncthreads();
  if (s >= slots && !done)
    return;
  if (s < slots) {
    int32_t* g = plan + 1 + group_of[first] * kPlanGroup;
    if (first == (int32_t)s) {
      g[0] = id;
      g[1] = count;
    }
    if (col < kPlanCols)
      g[2 + col] = (int32_t)s;
    plan[1 + slots * kPlanGroup + s] = count == 1 || id < 0 ? id : kSkipSlot;
    int32_t* const experts = plan + 1 + slots * (kPlanGroup + 1);
    if (first == (int32_t)s)
      experts[group_of[s]] = id;
    int32_t groups = 0;
    for (uint32_t o = 0; o < slots; ++o)
      groups += first_of[o] == (int32_t)o;
    if ((int32_t)s >= groups)
      experts[s] = -1;
    if (s == slots - 1)
      plan[0] = groups;
  }
  if (done) {
    ds41_ticket_post_group(done);
  }
}

/* The tiles of a plan's groups that a workgroup takes in turn. A launch sized
 * for the plan's slots would be a third empty workgroups at six tokens, which
 * wait for wave slots and LDS as the others do: it has one for each tile of the
 * experts of one token (kLaunchGroups), which every plan has, and they share
 * the rest. */
class GroupTiles {
public:
  __device__ __forceinline__ GroupTiles(const int32_t* plan, uint32_t slots,
                                        uint32_t tiles,
                                        const ds41_read_meter& meter)
      : groups_((uint32_t)plan[0]),
        end_(groups_ * tiles),
        all_(slots * tiles),
        at_(blockIdx.x),
        meter_(meter) {
    Count();
  }
  __device__ __forceinline__ bool more() const { return at_ < end_; }
  __device__ __forceinline__ void next() {
    at_ += gridDim.x;
    Count();
  }
  __device__ __forceinline__ uint32_t at() const { return at_; }
  __device__ __forceinline__ uint32_t groups() const { return groups_; }

private:
  /* The tiles of groups that the plan does not have count at the end. */
  __device__ __forceinline__ void Count() {
    if (threadIdx.x != 0 || !meter_.started)
      return;
    uint32_t tiles = at_ < all_;
    if (at_ >= end_ && tiles)
      tiles = (all_ - at_ + gridDim.x - 1) / gridDim.x;
    if (tiles)
      __hip_atomic_fetch_add(meter_.started,
                             (uint64_t)meter_.group_bytes * tiles,
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }

  uint32_t groups_, end_, all_, at_;
  const ds41_read_meter& meter_;
};
constexpr uint32_t kLaunchGroups = 6;

/* expert_row_pair_kernel for a plan's groups: the workgroup reads its rows once
 * and takes the group's slots in turn, each slot's activations in LDS while the
 * rows stay there. */
template<int kType, bool kTable>
__global__ void __launch_bounds__(kWave* kWaves)
    expert_group_pair_kernel(const uint8_t* __restrict__ w,
                             const uint8_t* __restrict__ w_up,
                             const uint8_t* const* __restrict__ w_table,
                             const uint8_t* const* __restrict__ w_up_table,
                             const float* __restrict__ route_w, float limit,
                             const float* __restrict__ x, float* __restrict__ y,
                             uint32_t m, const int32_t* __restrict__ plan,
                             uint64_t expert_bytes, uint32_t x_slot,
                             uint32_t slots_per_x, int zero_dropped,
                             uint32_t groups, ds41_launch_steps steps,
                             ds41_read_meter meter) {
  ds41_steps_wait(steps);
  plan = ds41_settled(plan);
  using Row = SharedRow<kType, kPairK / 256>;
  constexpr uint32_t kRowBytes = Row::kBytes;
  constexpr uint32_t kBytes = kWaves * kRowBytes;
  constexpr uint32_t kSteps = kPairK / 256 / kPairBlocks;
  constexpr int kCols = 8;
  __shared__ uint4 rows[(kBytes + kLine) / 16];
  __shared__ float4 xs[kPairK / 4];
  const uint32_t lane = threadIdx.x % kWave;
  const uint32_t wave = threadIdx.x / kWave;
  GroupTiles tiles(plan, groups, m / kWaves, meter);
  for (; tiles.more(); tiles.next()) {
    const uint32_t tile = tiles.at() / tiles.groups();
    const int32_t* const g =
        plan + 1 + tiles.at() % tiles.groups() * kPlanGroup;
    float* const out = y + tile * kWaves + wave;
    const int32_t id = g[0];
    const int cols = min(g[1], kCols);
    if (id < 0) {
      if (zero_dropped && lane == 0)
        for (int c = 0; c < cols; ++c)
          out[(uint64_t)g[2 + c] * m] = 0.0f;
      continue;
    }
    const auto stage = [&](int c) {
      const auto* const from = reinterpret_cast<const float4*>(
          x + (uint64_t)((uint32_t)g[2 + c] / slots_per_x) * x_slot);
#pragma unroll
      for (uint32_t s = 0; s < kSteps; ++s)
        xs[s * 256 + wave * kWave + lane] = from[s * 256 + lane * 8 + wave];
    };
    stage(0);
    const uint64_t at = (uint64_t)tile * kBytes;
    float sum[2][kCols];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      if (part)
        __syncthreads();
      Row row(rows, wave * kRowBytes +
                        ShareLines<kWave * kWaves, kBytes>(
                            (kTable ? table_row(part ? w_up_table : w_table, id)
                                    : (part ? w_up : w) +
                                          (uint64_t)id * expert_bytes) +
                                at,
                            rows));
      for (int i = 0; i < cols; ++i) {
        /* The up rows take the slots backwards, from the staged one. */
        const int c = part ? cols - 1 - i : i;
        if (i) {
          __syncthreads();
          stage(c);
        }
        __syncthreads();
        if (!i)
          row.Start(lane % 8);
        float acc = 0.0f;
        for (uint32_t s = 0; s < kSteps; ++s) {
#pragma clang fp reassociate(off)
          const float p = AddSharedBlock<kWave>(
              0.0f, row.Block(s * kPairBlocks + lane / 8, lane % 8),
              xs + s * 256 + lane);
          const float p1 = XorLane<8>(p);
          acc += p;
          acc += p1;
          acc += XorLane<16>(p);
          acc += XorLane<16>(p1);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1)
          acc += ds41_xor_lane(acc, o);
        sum[part][c] = acc;
      }
    }
    __syncthreads();  // the next tile takes the rows' and activations' place
    if (lane != 0)
      continue;
    for (int c = 0; c < cols; ++c) {
      float gv = sum[0][c];
      float uv = sum[1][c];
      if (limit > 0.0f) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
      }
      const float h = gv / (1.0f + expf(-gv)) * uv;
      out[(uint64_t)g[2 + c] * m] = route_w ? route_w[g[2 + c]] * h : h;
    }
  }
}

/* expert_down_kernel for a plan's groups, in workgroups of 16 rows, as
 * expert_group_pair_kernel: the rows stay in LDS while the group's slots take
 * turns. */
constexpr uint32_t kGroupDownWaves = 4, kGroupDownRows = 4 * kGroupDownWaves;
template<int kType, bool kTable>
__global__ void __launch_bounds__(kWave* kGroupDownWaves)
    expert_group_down_kernel(const uint8_t* __restrict__ w,
                             const uint8_t* const* __restrict__ w_table,
                             const float* __restrict__ x, float* __restrict__ y,
                             uint32_t m, const int32_t* __restrict__ plan,
                             uint64_t expert_bytes, uint32_t x_slot,
                             uint32_t slots_per_x, int zero_dropped,
                             uint32_t groups, ds41_launch_steps steps,
                             ds41_read_meter meter) {
  ds41_steps_wait(steps);
  plan = ds41_settled(plan);
  constexpr uint32_t kBlocks = kDownK / 256;
  constexpr uint32_t kThreads = kWave * kGroupDownWaves;
  using Row = SharedRow<kType, kBlocks>;
  constexpr uint32_t kRowBytes = Row::kBytes;
  constexpr uint32_t kBytes = kGroupDownRows * kRowBytes;
  constexpr int kCols = 8;
  __shared__ uint4 rows[(kBytes / kLine + 2) * (kLine / 16)];
  __shared__ float4 xs[kDownK / 4];
  const uint32_t t = threadIdx.x % 8;
  GroupTiles tiles(plan, groups, m / kGroupDownRows, meter);
  for (; tiles.more(); tiles.next()) {
    const uint32_t tile = tiles.at() / tiles.groups();
    const int32_t* const g =
        plan + 1 + tiles.at() % tiles.groups() * kPlanGroup;
    float* const out = y + tile * kGroupDownRows + threadIdx.x / 8;
    const int32_t id = g[0];
    const int cols = min(g[1], kCols);
    if (id < 0) {
      if (zero_dropped && t == 0)
        for (int c = 0; c < cols; ++c)
          out[(uint64_t)g[2 + c] * m] = 0.0f;
      continue;
    }
    /* Four i of block b's sub-block t at b * 64 + i * 8 + t. */
    const auto stage = [&](int c) {
      const auto* const from = reinterpret_cast<const float4*>(
          x + (uint64_t)((uint32_t)g[2 + c] / slots_per_x) * x_slot);
#pragma unroll
      for (uint32_t i = threadIdx.x; i < kDownK / 4; i += kThreads)
        xs[i] = from[i / 64 * 64 + i % 8 * 8 + i / 8 % 8];
    };
    stage(0);
    Row row(rows, threadIdx.x / 8 * kRowBytes +
                      ShareLines<kThreads, kBytes>(
                          (kTable ? table_row(w_table, id)
                                  : w + (uint64_t)id * expert_bytes) +
                              (uint64_t)tile * kBytes,
                          rows));
    for (int c = 0; c < cols; ++c) {
      if (c) {
        __syncthreads();
        stage(c);
      }
      __syncthreads();
      if (!c)
        row.Start(t);
      float acc = 0.0f;
      for (uint32_t b = 0; b < kBlocks; ++b)
        acc = AddSharedBlock<8>(acc, row.Block(b, t), xs + b * 64 + t);
#pragma unroll
      for (int o = 4; o > 0; o >>= 1)
        acc += ds41_xor_lane(acc, o);
      if (t == 0)
        out[(uint64_t)g[2 + c] * m] = acc;
    }
    __syncthreads();  // the next tile takes the rows' and activations' place
  }
}

/* It for an MXFP4 plan of up to 8 tokens; false for other shapes. */
template<int kType>
bool launch_group_pair(const void* w, const void* w_up,
                       const void* const* w_table,
                       const void* const* w_up_table, const float* route_w,
                       float limit, uint64_t expert_bytes, const int32_t* plan,
                       uint32_t groups, uint32_t cols, const float* x,
                       uint32_t x_slot, uint32_t slots_per_x, float* y,
                       uint32_t m, uint32_t k, int zero_dropped, bool unordered,
                       const ds41_v41_ticket* after) {
  if (!w_up || cols > 8 || k != kPairK || m % kWaves != 0)
    return false;
  const auto* table = reinterpret_cast<const uint8_t* const*>(w_table);
  const auto* table_up = reinterpret_cast<const uint8_t* const*>(w_up_table);
  const dim3 blocks(std::min(groups, kLaunchGroups) * (m / kWaves));
  const ds41_read_meter meter =
      ds41_meter_launch((uint64_t)groups * (m / kWaves),
                        2ull * kWaves * RowReader<kType>::Bytes(kPairK / 256));
  const auto start = [&](auto kernel, auto... args) {
    if (unordered || after)
      (void)ds41_launch_unordered(kernel, blocks, dim3(kWave * kWaves),
                                  args...);
    else
      kernel<<<blocks, kWave * kWaves>>>(args...);
  };
  start(table ? expert_group_pair_kernel<kType, true>
              : expert_group_pair_kernel<kType, false>,
        static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
        table, table_up, route_w, limit, x, y, m, plan, expert_bytes, x_slot,
        slots_per_x, zero_dropped, groups,
        ds41_launch_steps{after ? after->done : nullptr,
                          after ? after->count : 0, nullptr},
        meter);
  return true;
}

template<int kType>
bool launch_group_down(const void* w, const void* w_up,
                       const void* const* w_table,
                       const void* const* /*w_up_table*/,
                       const float* /*route_w*/, float /*limit*/,
                       uint64_t expert_bytes, const int32_t* plan,
                       uint32_t groups, uint32_t cols, const float* x,
                       uint32_t x_slot, uint32_t slots_per_x, float* y,
                       uint32_t m, uint32_t k, int zero_dropped,
                       bool /*unordered*/, const ds41_v41_ticket* after) {
  if (w_up || cols > 8 || k != kDownK || m % kGroupDownRows != 0)
    return false;
  const auto* table = reinterpret_cast<const uint8_t* const*>(w_table);
  const uint32_t tiles = m / kGroupDownRows;
  const dim3 blocks(std::min(groups, kLaunchGroups) * tiles);
  const ds41_read_meter meter = ds41_meter_launch(
      (uint64_t)groups * tiles,
      (uint64_t)kGroupDownRows * RowReader<kType>::Bytes(kDownK / 256));
  const auto start = [&](auto kernel, auto... args) {
    if (after)
      (void)ds41_launch_unordered(kernel, blocks, dim3(kWave * kGroupDownWaves),
                                  args...);
    else
      kernel<<<blocks, kWave * kGroupDownWaves>>>(args...);
  };
  start(table ? expert_group_down_kernel<kType, true>
              : expert_group_down_kernel<kType, false>,
        static_cast<const uint8_t*>(w), table, x, y, m, plan, expert_bytes,
        x_slot, slots_per_x, zero_dropped, groups,
        ds41_launch_steps{after ? after->done : nullptr,
                          after ? after->count : 0, nullptr},
        meter);
  return true;
}

/* Accumulate a decoded block across columns [0, cols); unrolled up to 8
 * columns (where full unrolling wins without exceeding LLVM's unroll limit). */
template<typename F, int kCols>
__device__ __forceinline__ void AccCols(float (&acc)[kCols],
                                        const typename F::Decoded& dec, int t,
                                        const float* xb,
                                        const uint32_t (&x_off)[kCols],
                                        int cols) {
  if constexpr (kCols <= 8) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c >= cols)
        break;
      acc[c] = F::AccDecoded(acc[c], dec, t, xb + x_off[c]);
    }
  } else {
    for (int c = 0; c < kCols; ++c) {
      if (c >= cols)
        break;
      acc[c] = F::AccDecoded(acc[c], dec, t, xb + x_off[c]);
    }
  }
}

/* Lane-major grouped expert GEMV over the groups of a plan: block
 * (row tile of 32, group) assigns 4 rows x 8 tasks per wave (coalesced
 * weight loads) and reduces tasks with wave shuffles. With kHoist, each
 * block's weights are decoded once for all columns; without kHoist, F::Acc
 * streams weights directly without holding a 32-float decoded buffer, keeping
 * register pressure low when most active experts only appear in one slot.
 * Every slot matches expert_gemv_kernel bit for bit. */
template<int kType, int U, bool kSwiGLU, int kCols, bool kTable,
         bool kHoist = false>
__global__ void __launch_bounds__(kWave* kWaves)
    expert_group_lane_kernel(const uint8_t* __restrict__ w,
                             const uint8_t* __restrict__ w_up,
                             const uint8_t* const* __restrict__ w_table,
                             const uint8_t* const* __restrict__ w_up_table,
                             const float* __restrict__ route_w, float limit,
                             const float* __restrict__ x, float* __restrict__ y,
                             uint32_t m, uint32_t k,
                             const int32_t* __restrict__ plan,
                             uint64_t expert_bytes, uint32_t x_slot,
                             uint32_t slots_per_x, int zero_dropped,
                             int32_t min_count, ds41_read_meter meter) {
  using F = Format<kType>;
  constexpr uint32_t kRows = 4 * kWaves;
  ds41_meter_add(meter);
  __shared__ uint32_t grid[F::kIq1Grid ? NGRID_IQ1S : 1];
  __shared__ uint32_t iq2_words[F::kIq2Words ? F::kIq2Words : 1];
  __shared__ uint8_t iq2_signs[F::kIq2Words ? 128 : 1];
  if ((int32_t)blockIdx.y >= plan[0])
    return;
  const int32_t* g = plan + 1 + blockIdx.y * kPlanGroup;
  const int32_t id = g[0];
  if (min_count > 0 &&
      (g[1] < min_count || g[1] > kCols || (id < 0 && min_count > 1)))
    return;
  const int cols = g[1] < kCols ? g[1] : kCols;
  if (id < 0) {
    if (zero_dropped) {
      for (int c = 0; c < cols; ++c)
        for (uint32_t r = threadIdx.x; r < kRows; r += blockDim.x)
          if (blockIdx.x * kRows + r < m)
            y[(uint64_t)g[2 + c] * m + blockIdx.x * kRows + r] = 0.0f;
    }
    return;
  }
  __shared__ uint32_t x_off[kCols];
  if (threadIdx.x < (uint32_t)kCols)
    x_off[threadIdx.x] =
        (uint32_t)(((int)threadIdx.x < cols ? g[2 + threadIdx.x] : 0) /
                   slots_per_x) *
        x_slot;
  if constexpr (F::kIq1Grid) {
    const auto* src = reinterpret_cast<const uint4*>(iq1s_grid_gpu);
    auto* dst = reinterpret_cast<uint4*>(grid);
    for (uint32_t i = threadIdx.x; i < NGRID_IQ1S / 4; i += blockDim.x)
      dst[i] = src[i];
  }
  if constexpr (F::kIq2Words) {
    StageIq2<kType>(iq2_words, iq2_signs);
  }
  __syncthreads();
  const Iq2Tab tab{iq2_words, iq2_signs};
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int t = lane % 8;
  const uint32_t row = blockIdx.x * kRows + wave * 4 + lane / 8;
  if (row >= m)
    return;
  const float* x_lane = x + 32 * t;
  const uint32_t blocks_per_row = k / 256;
  const uint64_t row_bytes =
      (uint64_t)row * RowReader<kType>::Bytes(blocks_per_row);
  const uint64_t offset = (uint64_t)id * expert_bytes + row_bytes;
  const uint8_t* base =
      kTable ? table_row(w_table, id) + row_bytes : w + offset;
  const uint8_t* base_up =
      kSwiGLU ? (kTable ? table_row(w_up_table, id) + row_bytes : w_up + offset)
              : nullptr;
  const RowReader<kType> own(base, blocks_per_row, t);
  const RowReader<kType> own_up(base_up, blocks_per_row, t);
  float acc[kCols] = {};
  float acc_up[kCols] = {};
  uint32_t blk = 0;
  for (; blk + U <= blocks_per_row; blk += U) {
    typename F::Raw raw[U];
    typename F::Raw raw_up[kSwiGLU ? U : 1];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      raw[u] = own.Load(blk + u, t);
      if constexpr (kSwiGLU)
        raw_up[u] = own_up.Load(blk + u, t);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float* xb = x_lane + (blk + u) * 256;
      if constexpr (kHoist) {
        AccCols<F, kCols>(acc, F::Decode(raw[u], t, grid, tab), t, xb, x_off,
                          cols);
        if constexpr (kSwiGLU)
          AccCols<F, kCols>(acc_up, F::Decode(raw_up[u], t, grid, tab), t, xb,
                            x_off, cols);
      } else {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (c >= cols)
            break;
          acc[c] = F::Acc(acc[c], raw[u], t, xb + x_off[c], grid, tab);
          if constexpr (kSwiGLU)
            acc_up[c] =
                F::Acc(acc_up[c], raw_up[u], t, xb + x_off[c], grid, tab);
        }
      }
    }
  }
  for (; blk < blocks_per_row; ++blk) {
    const typename F::Raw raw = own.Load(blk, t);
    typename F::Raw raw_up{};
    if constexpr (kSwiGLU)
      raw_up = own_up.Load(blk, t);
    const float* xb = x_lane + blk * 256;
    if constexpr (kHoist) {
      AccCols<F, kCols>(acc, F::Decode(raw, t, grid, tab), t, xb, x_off, cols);
      if constexpr (kSwiGLU)
        AccCols<F, kCols>(acc_up, F::Decode(raw_up, t, grid, tab), t, xb, x_off,
                          cols);
    } else {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (c >= cols)
          break;
        acc[c] = F::Acc(acc[c], raw, t, xb + x_off[c], grid, tab);
        if constexpr (kSwiGLU)
          acc_up[c] = F::Acc(acc_up[c], raw_up, t, xb + x_off[c], grid, tab);
      }
    }
  }
  /* Not ds41_xor_lane: with it the compiler moves every load of the loop above
   * to its start for the Q2_K and Q4_K kernels of four and more columns, which
   * takes 70 to 160 registers more, and some spill. */
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      acc[c] += __shfl_xor(acc[c], offset, kWave);
      if constexpr (kSwiGLU)
        acc_up[c] += __shfl_xor(acc_up[c], offset, kWave);
    }
  }
  if (t != 0)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (c >= cols)
      break;
    const int32_t slot = g[2 + c];
    float* yr = y + (uint64_t)slot * m;
    if constexpr (kSwiGLU) {
      float gv = acc[c];
      float uv = acc_up[c];
      if (limit > 0.0f) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
      }
      const float h = gv / (1.0f + expf(-gv)) * uv;
      yr[row] = route_w ? route_w[slot] * h : h;
    } else {
      yr[row] = acc[c];
    }
  }
}

/* Task-major grouped expert GEMV over the groups of a plan: block
 * (row tile of 32, group) assigns wave t (0..7) to task t of all 32 rows
 * (lane = row), so every lane in a wave reads the same activation slice
 * through scalar loads while the vector unit loads only weights. Each block's
 * weights are decoded once for all columns, and the 8 tasks reduce through
 * LDS in xor-tree order, keeping every slot bit-identical to
 * expert_gemv_kernel. */
template<int kType, int U, bool kSwiGLU, int kCols, bool kTable>
__global__ void __launch_bounds__(kWave* kWaves) expert_group_task_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_up,
    const uint8_t* const* __restrict__ w_table,
    const uint8_t* const* __restrict__ w_up_table,
    const float* __restrict__ route_w, float limit, const float* __restrict__ x,
    float* __restrict__ y, uint32_t m, uint32_t k,
    const int32_t* __restrict__ plan, uint64_t expert_bytes, uint32_t x_slot,
    uint32_t slots_per_x, int zero_dropped, int32_t min_count) {
  using F = Format<kType>;
  constexpr uint32_t kRows = kWave;
  constexpr int kMats = kSwiGLU ? 2 : 1;
  constexpr int kRedCols = kCols < 4 ? kCols : 4;
  __shared__ union {
    struct {
      uint32_t grid[F::kIq1Grid ? NGRID_IQ1S : 1];
      uint32_t iq2_words[F::kIq2Words ? F::kIq2Words : 1];
      uint8_t iq2_signs[F::kIq2Words ? 128 : 1];
    } tab;
    float red[kWaves / 2][kMats][kRedCols][kWave];
  } smem;
  if ((int32_t)blockIdx.y >= plan[0])
    return;
  const int32_t* g = plan + 1 + blockIdx.y * kPlanGroup;
  const int32_t id = g[0];
  /* A split launch: this pass takes the groups of min_count to kCols slots. */
  if (min_count > 0 &&
      (g[1] < min_count || g[1] > kCols || (id < 0 && min_count > 1)))
    return;
  const int cols = g[1] < kCols ? g[1] : kCols;
  /* Slot c of the group is g[2 + c]; reading it from the plan where it is
   * used keeps a 16-entry copy out of scratch memory. */
  if (id < 0) {  // dropped slots
    if (zero_dropped) {
      for (int c = 0; c < cols; ++c)
        for (uint32_t r = threadIdx.x; r < kRows; r += blockDim.x)
          if (blockIdx.x * kRows + r < m)
            y[(uint64_t)g[2 + c] * m + blockIdx.x * kRows + r] = 0.0f;
    }
    return;
  }
  __shared__ uint32_t x_off[kCols];
  if (threadIdx.x < (uint32_t)kCols)
    x_off[threadIdx.x] =
        (uint32_t)(((int)threadIdx.x < cols ? g[2 + threadIdx.x] : 0) /
                   slots_per_x) *
        x_slot;
  if constexpr (F::kIq1Grid) {
    const auto* src = reinterpret_cast<const uint4*>(iq1s_grid_gpu);
    auto* dst = reinterpret_cast<uint4*>(smem.tab.grid);
    for (uint32_t i = threadIdx.x; i < NGRID_IQ1S / 4; i += blockDim.x)
      dst[i] = src[i];
  }
  if constexpr (F::kIq2Words) {
    StageIq2<kType>(smem.tab.iq2_words, smem.tab.iq2_signs);
  }
  __syncthreads();
  const Iq2Tab tab{smem.tab.iq2_words, smem.tab.iq2_signs};
  const int lane = threadIdx.x % kWave;
  const int t = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const uint32_t row0 = blockIdx.x * kRows;
  const uint32_t row = min(row0 + lane, m - 1);
  const float* x_task = x + 32 * t;
  const uint32_t blocks_per_row = k / 256;
  const uint64_t row_bytes =
      (uint64_t)row * RowReader<kType>::Bytes(blocks_per_row);
  const uint64_t offset = (uint64_t)id * expert_bytes + row_bytes;
  const uint8_t* base =
      kTable ? table_row(w_table, id) + row_bytes : w + offset;
  const uint8_t* base_up =
      kSwiGLU ? (kTable ? table_row(w_up_table, id) + row_bytes : w_up + offset)
              : nullptr;
  const RowReader<kType> own(base, blocks_per_row, t);
  const RowReader<kType> own_up(base_up, blocks_per_row, t);
  float acc[kCols] = {};
  float acc_up[kCols] = {};
  uint32_t blk = 0;
  for (; blk + U <= blocks_per_row; blk += U) {
    typename F::Raw raw[U];
    typename F::Raw raw_up[kSwiGLU ? U : 1];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      raw[u] = own.Load(blk + u, t);
      if constexpr (kSwiGLU)
        raw_up[u] = own_up.Load(blk + u, t);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float* xb = x_task + (blk + u) * 256;
      AccCols<F, kCols>(acc, F::Decode(raw[u], t, smem.tab.grid, tab), t, xb,
                        x_off, cols);
      if constexpr (kSwiGLU)
        AccCols<F, kCols>(acc_up, F::Decode(raw_up[u], t, smem.tab.grid, tab),
                          t, xb, x_off, cols);
    }
  }
  for (; blk < blocks_per_row; ++blk) {
    const typename F::Raw raw = own.Load(blk, t);
    typename F::Raw raw_up{};
    if constexpr (kSwiGLU)
      raw_up = own_up.Load(blk, t);
    const float* xb = x_task + blk * 256;
    AccCols<F, kCols>(acc, F::Decode(raw, t, smem.tab.grid, tab), t, xb, x_off,
                      cols);
    if constexpr (kSwiGLU)
      AccCols<F, kCols>(acc_up, F::Decode(raw_up, t, smem.tab.grid, tab), t, xb,
                        x_off, cols);
  }
  /* Done with the LDS codebook; reuse the shared buffer for xor-tree reduction
   * over the 8 task waves (partner offset 4, then 2, then 1). */
  __syncthreads();
  for (int c0 = 0; c0 < cols; c0 += kRedCols) {
    constexpr int kChunk = kRedCols;
#pragma unroll
    for (int offset = kWaves / 2; offset > 0; offset >>= 1) {
      if (t >= offset && t < 2 * offset) {
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          if (c0 + j < kCols) {
            smem.red[t - offset][0][j][lane] = acc[c0 + j];
            if constexpr (kSwiGLU)
              smem.red[t - offset][1][j][lane] = acc_up[c0 + j];
          }
        }
      }
      __syncthreads();
      if (t < offset) {
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          if (c0 + j < kCols) {
            acc[c0 + j] += smem.red[t][0][j][lane];
            if constexpr (kSwiGLU)
              acc_up[c0 + j] += smem.red[t][1][j][lane];
          }
        }
      }
      __syncthreads();
    }
  }
  if (t != 0 || row0 + lane >= m)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (c >= cols)
      break;
    const int32_t slot = g[2 + c];
    float* yr = y + (uint64_t)slot * m;
    if constexpr (kSwiGLU) {
      float gv = acc[c];
      float uv = acc_up[c];
      if (limit > 0.0f) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
      }
      const float h = gv / (1.0f + expf(-gv)) * uv;
      yr[row0 + lane] = route_w ? route_w[slot] * h : h;
    } else {
      yr[row0 + lane] = acc[c];
    }
  }
}

template<int kType, int U, bool kSwiGLU, int kCols, bool kTable, bool kTask,
         bool kHoist>
int launch_group_impl(const void* w, const void* w_up,
                      const void* const* w_table, const void* const* w_up_table,
                      const float* route_w, float limit, uint64_t expert_bytes,
                      const int32_t* plan, uint32_t groups, const float* x,
                      uint32_t x_slot, uint32_t slots_per_x, float* y,
                      uint32_t m, uint32_t k, int zero_dropped,
                      int32_t min_count, bool unordered) {
  constexpr uint32_t kRows = kTask ? kWave : 4 * kWaves;
  const dim3 blocks((m + kRows - 1) / kRows, groups);
  const auto* table = reinterpret_cast<const uint8_t* const*>(w_table);
  const auto* table_up = reinterpret_cast<const uint8_t* const*>(w_up_table);
  if constexpr (kTask) {
    if (unordered)
      return 1;
    if constexpr (kSwiGLU)
      expert_group_task_kernel<kType, U, true, kCols, kTable>
          <<<blocks, kWave * kWaves>>>(
              static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
              table, table_up, route_w, limit, x, y, m, k, plan, expert_bytes,
              x_slot, slots_per_x, zero_dropped, min_count);
    else
      expert_group_task_kernel<kType, U, false, kCols, kTable>
          <<<blocks, kWave * kWaves>>>(static_cast<const uint8_t*>(w), nullptr,
                                       table, table_up, nullptr, 0.0f, x, y, m,
                                       k, plan, expert_bytes, x_slot,
                                       slots_per_x, zero_dropped, min_count);
  } else {
    const ds41_read_meter meter = ds41_meter_launch(
        (uint64_t)blocks.x * blocks.y,
        (uint64_t)kRows * RowReader<kType>::Bytes(k / 256) * (kSwiGLU ? 2 : 1));
    if (unordered)
      (void)ds41_launch_unordered(
          expert_group_lane_kernel<kType, U, kSwiGLU, kCols, kTable, kHoist>,
          blocks, dim3(kWave * kWaves), static_cast<const uint8_t*>(w),
          static_cast<const uint8_t*>(w_up), table, table_up, route_w, limit, x,
          y, m, k, plan, expert_bytes, x_slot, slots_per_x, zero_dropped,
          min_count, meter);
    else if constexpr (kSwiGLU)
      expert_group_lane_kernel<kType, U, true, kCols, kTable, kHoist>
          <<<blocks, kWave * kWaves>>>(
              static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
              table, table_up, route_w, limit, x, y, m, k, plan, expert_bytes,
              x_slot, slots_per_x, zero_dropped, min_count, meter);
    else
      expert_group_lane_kernel<kType, U, false, kCols, kTable, kHoist>
          <<<blocks, kWave * kWaves>>>(
              static_cast<const uint8_t*>(w), nullptr, table, table_up, nullptr,
              0.0f, x, y, m, k, plan, expert_bytes, x_slot, slots_per_x,
              zero_dropped, min_count, meter);
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: grouped expert gemv launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

template<int kType, int U, bool kSwiGLU, int kCols, bool kTask,
         bool kHoist = false>
int launch_group(const void* w, const void* w_up, const void* const* w_table,
                 const void* const* w_up_table, const float* route_w,
                 float limit, uint64_t expert_bytes, const int32_t* plan,
                 uint32_t groups, const float* x, uint32_t x_slot,
                 uint32_t slots_per_x, float* y, uint32_t m, uint32_t k,
                 int zero_dropped, int32_t min_count, bool unordered) {
  if (w_table)
    return launch_group_impl<kType, U, kSwiGLU, kCols, true, kTask, kHoist>(
        w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
        groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, min_count,
        unordered);
  return launch_group_impl<kType, U, kSwiGLU, kCols, false, kTask, kHoist>(
      w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan, groups,
      x, x_slot, slots_per_x, y, m, k, zero_dropped, min_count, unordered);
}

/* Dispatch between lane-major (coalesced weights, one launch up to 8 rows;
 * kHoist only where hoisted weight decode beats streaming F::Acc under
 * realistic sparsity) and task-major (scalar activation loads with hoisted
 * weight decode: all 9..16-row batches, plus IQ1/IQ2_XS/IQ2_S downs). */
template<int kType, int U, bool kSwiGLU, int UTask = U>
int dispatch_group_widths(const void* w, const void* w_up,
                          const void* const* w_table,
                          const void* const* w_up_table, const float* route_w,
                          float limit, uint64_t expert_bytes,
                          const int32_t* plan, uint32_t groups, uint32_t cols,
                          const float* x, uint32_t x_slot, uint32_t slots_per_x,
                          float* y, uint32_t m, uint32_t k, int zero_dropped,
                          int32_t min_cols, bool unordered) {
  const int32_t first = min_cols > 1 ? min_cols : 0;
  if constexpr (!kSwiGLU) {
    constexpr bool kIq1 = kType == 19 || kType == 29;
    if (cols <= 2)
      return launch_group<kType, U, false, 2, false, kIq1>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    if (cols <= 4) {
      constexpr bool kUseTask = kType == 29 || kType == 17 || kType == 22;
      constexpr bool kHoist = kType == 19;
      return launch_group<kType, kUseTask ? UTask : U, false, 4, kUseTask,
                          kHoist>(w, w_up, w_table, w_up_table, route_w, limit,
                                  expert_bytes, plan, groups, x, x_slot,
                                  slots_per_x, y, m, k, zero_dropped, first,
                                  unordered);
    }
    if (cols <= 6) {
      constexpr bool kUseTask = kIq1 || kType == 17 || kType == 22;
      return launch_group<kType, kUseTask ? UTask : U, false, 6, kUseTask>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    }
    if (cols <= 8) {
      constexpr bool kUseTask = kIq1 || kType == 17 || kType == 22;
      return launch_group<kType, kUseTask ? UTask : U, false, 8, kUseTask>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    }
    return launch_group<kType, UTask, false, kPlanCols, true>(
        w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
        groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
        unordered);
  } else {
    constexpr bool kHoistGu = kType == 22;
    if (cols <= 2)
      return launch_group<kType, U, true, 2, false, kHoistGu>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    if (cols <= 4)
      return launch_group<kType, U, true, 4, false, kHoistGu>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    if (cols <= 6)
      return launch_group<kType, U, true, 6, false, kHoistGu>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    if (cols <= 8)
      return launch_group<kType, U, true, 8, false, false>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
          groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
          unordered);
    return launch_group<kType, UTask, true, kPlanCols, true>(
        w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
        groups, x, x_slot, slots_per_x, y, m, k, zero_dropped, first,
        unordered);
  }
}

template<int kType, int U, int UDown = U, int UTask = U>
int dispatch_group(const void* w, const void* w_up, const void* const* w_table,
                   const void* const* w_up_table, const float* route_w,
                   float limit, uint64_t expert_bytes, const int32_t* plan,
                   uint32_t groups, uint32_t cols, const float* x,
                   uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
                   uint32_t k, int zero_dropped, int32_t min_cols,
                   bool unordered) {
  if (w_up)
    return dispatch_group_widths<kType, U, true, UTask>(
        w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan,
        groups, cols, x, x_slot, slots_per_x, y, m, k, zero_dropped, min_cols,
        unordered);
  return dispatch_group_widths<kType, UDown, false, UTask>(
      w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, plan, groups,
      cols, x, x_slot, slots_per_x, y, m, k, zero_dropped, min_cols, unordered);
}

template<int kType, int U, bool kTable, bool kPair = false>
int launch(const void* w, const void* w_up, const void* const* w_table,
           const void* const* w_up_table, const float* route_w, float limit,
           uint64_t expert_bytes, const int32_t* ids, uint32_t slots,
           const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y,
           uint32_t m, uint32_t k, int zero_dropped, const uint32_t* done,
           uint32_t count) {
  if (kPair && (w_up || m % (8 * kWaves) != 0))
    return 1;
  constexpr uint32_t kRows = (kPair ? 8 : 4) * kWaves;
  const auto* table = reinterpret_cast<const uint8_t* const*>(w_table);
  const auto* table_up = reinterpret_cast<const uint8_t* const*>(w_up_table);
  /* A workgroup reads group_rows rows, of the gate and the up matrix when the
   * launch takes both. */
  const auto metered = [&](const dim3& blocks, uint32_t group_rows) {
    return ds41_meter_launch((uint64_t)blocks.x * blocks.y,
                             (uint64_t)group_rows *
                                 RowReader<kType>::Bytes(k / 256) *
                                 (w_up ? 2 : 1));
  };
  const auto start = [&](auto kernel, const dim3& blocks, const dim3& block,
                         auto... args) {
    if (done)
      (void)ds41_launch_unordered(kernel, blocks, block, args...);
    else
      kernel<<<blocks, block>>>(args...);
  };
  bool lines = false;
  if constexpr (kType == 39 || kType == DS41_V41_MXFP4_ROWS) {
    lines = w_up ? k == kPairK && m % kWaves == 0
                 : k == kDownK && m % kDownRows == 0;
    if (lines && w_up) {
      const dim3 blocks(slots, m / kWaves);
      start(expert_row_pair_kernel<kType, kTable>, blocks, dim3(kWave * kWaves),
            static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
            table, table_up, route_w, limit, x, y, m, ids, expert_bytes, x_slot,
            slots_per_x, zero_dropped, done, count, metered(blocks, kWaves));
    } else if (lines) {
      const dim3 blocks(m / kDownRows, slots);
      start(expert_down_kernel<kType, kTable>, blocks, dim3(kWave * kDownWaves),
            static_cast<const uint8_t*>(w), table, x, y, m, ids, expert_bytes,
            x_slot, slots_per_x, zero_dropped, done, count,
            metered(blocks, kDownRows));
    }
  }
  if (lines) {
  } else if (w_up) {
    constexpr int kTiles = kType == 19 ? 2 : 1;
    const dim3 blocks((m + kRows * kTiles - 1) / (kRows * kTiles), slots);
    const ds41_read_meter meter = metered(blocks, kRows * kTiles);
    if (done)
      (void)ds41_launch_unordered(
          expert_gemv_kernel<kType, U, true, kTable, false, kTiles>, blocks,
          dim3(kWave * kWaves), static_cast<const uint8_t*>(w),
          static_cast<const uint8_t*>(w_up), table, table_up, route_w, limit, x,
          y, m, k, ids, expert_bytes, x_slot, slots_per_x, zero_dropped, done,
          count, meter);
    else
      expert_gemv_kernel<kType, U, true, kTable, false, kTiles>
          <<<blocks, kWave * kWaves>>>(
              static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
              table, table_up, route_w, limit, x, y, m, k, ids, expert_bytes,
              x_slot, slots_per_x, zero_dropped, nullptr, 0, meter);
  } else {
    constexpr int kTiles = kPair ? 2 : 1;
    const dim3 blocks((m + kRows * kTiles - 1) / (kRows * kTiles), slots);
    expert_gemv_kernel<kType, U, false, kTable, kPair, kTiles>
        <<<blocks, kWave * kWaves>>>(
            static_cast<const uint8_t*>(w), nullptr, table, table_up, nullptr,
            0.0f, x, y, m, k, ids, expert_bytes, x_slot, slots_per_x,
            zero_dropped, nullptr, 0, metered(blocks, kRows * kTiles));
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: expert gemv launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

template<int kType, int U>
int launch(const void* w, const void* w_up, const void* const* w_table,
           const void* const* w_up_table, const float* route_w, float limit,
           uint64_t expert_bytes, const int32_t* ids, uint32_t slots,
           const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y,
           uint32_t m, uint32_t k, int zero_dropped, const uint32_t* done,
           uint32_t count) {
  /* IQ1 down projections pair rows, loading x once for two (IQ1_S 86 -> 78
   * us, IQ1_M 92 -> 87); the IQ2 formats lose with it. */
  if constexpr (kType == 19 || kType == 29) {
    if (!w_up && m % (8 * kWaves) == 0) {
      if (w_table)
        return launch<kType, U, true, true>(
            w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, ids,
            slots, x, x_slot, slots_per_x, y, m, k, zero_dropped, done, count);
      return launch<kType, U, false, true>(
          w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, ids,
          slots, x, x_slot, slots_per_x, y, m, k, zero_dropped, done, count);
    }
  }
  if (w_table)
    return launch<kType, U, true>(
        w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, ids, slots,
        x, x_slot, slots_per_x, y, m, k, zero_dropped, done, count);
  return launch<kType, U, false>(
      w, w_up, w_table, w_up_table, route_w, limit, expert_bytes, ids, slots, x,
      x_slot, slots_per_x, y, m, k, zero_dropped, done, count);
}

int dispatch(int type, const void* w, const void* w_up,
             const void* const* w_table, const void* const* w_up_table,
             const float* route_w, float limit, uint64_t expert_bytes,
             const int32_t* ids, uint32_t slots, const float* x,
             uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
             uint32_t k, int zero_dropped, const uint32_t* done,
             uint32_t count) {
  if (!ids || slots == 0 || slots_per_x == 0 || m == 0 || k % 256 != 0)
    return 1;
  /* Blocks loaded ahead: 2 measured best for every format but IQ1_M. */
  switch (type) {
    case 10:
      return launch<10, 1>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 12:
      return launch<12, 1>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 19:
      return launch<19, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 29:
      return launch<29, 1>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 16:
      return launch<16, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 17:
      return launch<17, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 22:
      return launch<22, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 18:
      return launch<18, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 21:
      return launch<21, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case 39:
      return launch<39, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                           expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                           m, k, zero_dropped, done, count);
    case DS41_V41_MXFP4_ROWS:
      return k > DS41_V41_MXFP4_ROWS_K
                 ? 1
                 : launch<DS41_V41_MXFP4_ROWS, 2>(
                       w, w_up, w_table, w_up_table, route_w, limit,
                       expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m,
                       k, zero_dropped, done, count);
    default:
      return 1;
  }
}

}  // namespace

extern "C" int ds41_v41_gemv_experts(int type, const void* w,
                                     uint64_t expert_bytes, const int32_t* ids,
                                     uint32_t slots, const float* x,
                                     uint32_t x_slot, uint32_t slots_per_x,
                                     float* y, uint32_t m, uint32_t k,
                                     const void* const* w_table,
                                     int zero_dropped) {
  const int rc = dispatch(type, w, nullptr, w_table, nullptr, nullptr, 0.0f,
                          expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                          m, k, zero_dropped, nullptr, 0);
  if (rc == 0)
    ds41_v41_bridge(slots * expert_bytes);
  return rc;
}

extern "C" int ds41_v41_gemv_experts_swiglu(
    int type, const void* gate, const void* up, uint64_t expert_bytes,
    const int32_t* ids, uint32_t slots, const float* x, uint32_t x_slot,
    uint32_t slots_per_x, const float* route_w, float limit, float* y,
    uint32_t m, uint32_t k, const void* const* w_table,
    const void* const* w_up_table, int zero_dropped,
    const ds41_v41_ticket* ticket) {
  if (!gate || !up || (ticket && w_table))
    return 1;
  const int rc = dispatch(type, gate, up, w_table, w_up_table, route_w, limit,
                          expert_bytes, ids, slots, x, x_slot, slots_per_x, y,
                          m, k, zero_dropped, ticket ? ticket->done : nullptr,
                          ticket ? ticket->count : 0);
  if (rc == 0)
    ds41_v41_bridge(2 * slots * expert_bytes);
  return rc;
}

extern "C" int ds41_v41_expert_plan(const int32_t* ids, uint32_t slots,
                                    int32_t* plan, ds41_v41_ticket* ticket) {
  if (!ids || !plan || slots == 0 || slots > DS41_V41_EXPERT_PLAN_SLOTS)
    return 1;
  if (ticket)
    (void)ds41_launch_ticket(ticket, 1, expert_plan_kernel, dim3(1),
                             dim3(kPlanSlots), ids, slots, plan, ticket->done,
                             ticket->count);
  else
    expert_plan_kernel<<<1, kPlanSlots>>>(ids, slots, plan, nullptr, 0);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: expert plan launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

namespace {
int grouped_impl(int type, const void* w, const void* w_up,
                 const float* route_w, float limit, uint64_t expert_bytes,
                 const int32_t* plan, uint32_t slots, uint32_t cols,
                 const float* x, uint32_t x_slot, uint32_t slots_per_x,
                 float* y, uint32_t m, uint32_t k, const void* const* w_table,
                 const void* const* w_up_table, int zero_dropped,
                 bool unordered, const ds41_v41_ticket* after) {
  if (!plan || slots == 0 || slots > DS41_V41_EXPERT_PLAN_SLOTS || cols == 0 ||
      cols > kPlanCols || slots_per_x == 0 || m == 0 || k % 256 != 0 ||
      (unordered && (cols > 8 || !w_up)))
    return 1;
  /* Wide (> 8 rows) runs peel single-slot experts onto the coalesced ungrouped
   * kernel so only count >= 2 groups run grouped. Narrower widths (<= 8 rows)
   * stay in a single launch. */
  const bool peel_single = cols > 8;
  if (peel_single) {
    if (dispatch(type, w, w_up, w_table, w_up_table, route_w, limit,
                 expert_bytes, plan + 1 + slots * kPlanGroup, slots, x, x_slot,
                 slots_per_x, y, m, k, zero_dropped, nullptr, 0))
      return 1;
    if (cols == 1)
      return 0;
  }
  const auto shared = [&](auto launch_shared) {
    return launch_shared(w, w_up, w_table, w_up_table, route_w, limit,
                         expert_bytes, plan, slots, cols, x, x_slot,
                         slots_per_x, y, m, k, zero_dropped, unordered, after);
  };
  const auto mxfp4 = [&]<int kType>() {
    return shared(launch_group_pair<kType>) || shared(launch_group_down<kType>);
  };
  if (type == 39 ? mxfp4.template operator()<39>()
                 : type == DS41_V41_MXFP4_ROWS &&
                       mxfp4.template operator()<DS41_V41_MXFP4_ROWS>()) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
      fprintf(stderr, "ds41: grouped expert gemv launch failed: %s\n",
              hipGetErrorString(err));
    return err != hipSuccess;
  }
  const int32_t min_cols = peel_single ? 2 : 1;
  switch (type) {
    case 10:
      return dispatch_group<10, 1>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 12:
      return dispatch_group<12, 1>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 19:
      return dispatch_group<19, 2, 9>(w, w_up, w_table, w_up_table, route_w,
                                      limit, expert_bytes, plan, slots, cols, x,
                                      x_slot, slots_per_x, y, m, k,
                                      zero_dropped, min_cols, unordered);
    case 29:
      return dispatch_group<29, 1, 9>(w, w_up, w_table, w_up_table, route_w,
                                      limit, expert_bytes, plan, slots, cols, x,
                                      x_slot, slots_per_x, y, m, k,
                                      zero_dropped, min_cols, unordered);
    case 16:
      return dispatch_group<16, 2, 9, 1>(w, w_up, w_table, w_up_table, route_w,
                                         limit, expert_bytes, plan, slots, cols,
                                         x, x_slot, slots_per_x, y, m, k,
                                         zero_dropped, min_cols, unordered);
    case 17:
      return dispatch_group<17, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 22:
      return dispatch_group<22, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 18:
      return dispatch_group<18, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 21:
      return dispatch_group<21, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case 39:
      return dispatch_group<39, 2>(w, w_up, w_table, w_up_table, route_w, limit,
                                   expert_bytes, plan, slots, cols, x, x_slot,
                                   slots_per_x, y, m, k, zero_dropped, min_cols,
                                   unordered);
    case DS41_V41_MXFP4_ROWS:
      return k > DS41_V41_MXFP4_ROWS_K
                 ? 1
                 : dispatch_group<DS41_V41_MXFP4_ROWS, 2>(
                       w, w_up, w_table, w_up_table, route_w, limit,
                       expert_bytes, plan, slots, cols, x, x_slot, slots_per_x,
                       y, m, k, zero_dropped, min_cols, unordered);
    default:
      return 1;
  }
}
}  // namespace

extern "C" int ds41_v41_gemv_experts_grouped(
    int type, const void* w, const void* w_up, const float* route_w,
    float limit, uint64_t expert_bytes, const int32_t* plan, uint32_t slots,
    uint32_t cols, const float* x, uint32_t x_slot, uint32_t slots_per_x,
    float* y, uint32_t m, uint32_t k, const void* const* w_table,
    const void* const* w_up_table, int zero_dropped, int unordered,
    const ds41_v41_ticket* after) {
  const int rc =
      grouped_impl(type, w, w_up, route_w, limit, expert_bytes, plan, slots,
                   cols, x, x_slot, slots_per_x, y, m, k, w_table, w_up_table,
                   zero_dropped, unordered != 0, after);
  /* At most `slots` distinct experts: the bridge's estimate. */
  if (rc == 0)
    ds41_v41_bridge((w_up ? 2 : 1) * slots * expert_bytes);
  return rc;
}
