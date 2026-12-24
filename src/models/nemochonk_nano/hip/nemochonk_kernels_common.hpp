// Device code shared by the NemoChonk kernel units (nemochonk_kernels.hip
// and the decode megakernels): the per-wave and per-block bodies their
// kernels run. Private to those units: everything is in an anonymous
// namespace, so each unit compiles its own copy, as when they were one file.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_q6k.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;

__device__ inline float WaveSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

template<int kGroup>
__device__ inline float GroupSum(float v) {
#pragma unroll
  for (int o = kGroup / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

/// Block sum of `v` over blockDim.x threads (a multiple of 32, <= 1024), in
/// a fixed order; every thread receives it. `red` holds 32 floats.
__device__ inline float BlockSum(float v, float* red) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int waves = blockDim.x / kWave;
  v = WaveSum(v);
  __syncthreads();
  if (lane == 0)
    red[wave] = v;
  __syncthreads();
  float t = lane < waves ? red[lane] : 0.0f;
  t = WaveSum(t);
  return t;
}

__device__ inline float Relu2(float v) {
  v = 16.0f * tanhf(v * (1.0f / 16.0f));
  v = fmaxf(v, 0.0f);
  return v * v;
}

__device__ inline float Silu(float x) {
  return x / (1.0f + expf(-x));
}

// ---- GEMV --------------------------------------------------------------

constexpr int kGemvWaves = 8;
constexpr int kGemvRowsPerWave = 2;
/// Tokens per block: 4, or 8 when more rows would make a second token
/// block re-read the weights. Each (row, token) result is computed the same
/// way at either width.
constexpr int kGemvTokensWide = 8;

/// A row's tail (Q8Matrix::tail): the lanes 2p and 2p + 1 of a wave need the
/// scales 16 i + p of the six stripes i, whose codes are word pair p: ten
/// bits each, three a word. The words' last two bits are the row's exponent
/// (Q8TailBase).
///
/// Q8_0 scales of BF16 weights are F16(m / 127), m the block's largest
/// magnitude. A code is m's exponent above the row's (three bits) and its
/// mantissa (seven). Exponent 0 of a row is so small that code 0 is the
/// scale 0.
constexpr std::uint32_t kQ8TailExponent = 108;

__device__ __forceinline__ uint2 Q8TailWords(const std::int8_t* row, int lane) {
  return *reinterpret_cast<const uint2*>(row + kQ8TailCols + lane / 2 * 8);
}
/// The row's exponent in place, as float bits.
__device__ __forceinline__ std::uint32_t Q8TailBase(uint2 words) {
  return (kQ8TailExponent + (words.x >> 30) + (words.y >> 30) * 4) << 23;
}
__device__ __forceinline__ float Q8TailValue(std::uint32_t base,
                                             std::uint32_t code) {
  return __half2float(
      __float2half(__uint_as_float((code << 16) + base) * (1.0f / 127.0f)));
}
__device__ __forceinline__ float Q8TailScale(uint2 words, std::uint32_t base,
                                             int stripe) {
  const std::uint32_t w = stripe < 3 ? words.x : words.y;
  return Q8TailValue(base, (w >> (10 * (stripe % 3))) & 1023u);
}

/// Keeps v's two values in neighbouring registers here (no instruction).
__device__ __forceinline__ void Neighbours(float2& v) {
  using v2f = float __attribute__((ext_vector_type(2)));
  v2f t = {v.x, v.y};
  asm("" : "+v"(t));
  v = make_float2(t.x, t.y);
}

/// One wave computes kGemvRowsPerWave rows for up to kGemvTokens tokens.
/// Lane l reads 16 consecutive values of each 512-value stripe; per stripe
/// it forms the 16-term dot in order, scales it by the block scale and adds
/// it to its accumulator; the wave then sums its lanes in a fixed tree.
/// GemvQ8Kernel's block: output rows [row_base, row_base + kWaves * kRows),
/// tokens [t0, t0 + kTokens); `sx` is kTokens (at least 1) x 4 x kWave
/// float4s of LDS. Every wave of the block runs it (barriers at kTokens >= 3).
/// kK > 0: k is kK (its stripe loop unrolls, so the loads of later stripes
/// issue before earlier stripes' FMAs; the same products and sums).
/// kAhead: that many stripes at a time only, which takes fewer registers.
/// kTail: the scales from the rows' tails (Q8Matrix::tail), the same values.
/// kPaired: operands laid out for dual issue, the same values. For blocks
/// bound by their arithmetic (four rows a wave); at two rows a wave the LDS
/// reads bind and it is slower.
template<int kTokens, int kRows, int kWaves, bool kExact, int kK = 0,
         bool kTail = false, int kAhead = kK / 512, bool kPaired = false>
__device__ __forceinline__ void GemvQ8Rows(
    int row_base, int t0, int lane, int wave, float4 (*sx)[4][kWave],
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k_arg, int ldq, const float* __restrict__ x, int ldx,
    float* __restrict__ y, int ldy, int rows, int ep) {
  const int row0 = row_base + wave * kRows;
  // Not kExact: the last block's missing tokens repeat the last row, unstored.
  const auto x_row = [&](int tt) {
    return static_cast<std::size_t>(kExact ? t0 + tt : min(t0 + tt, rows - 1));
  };
  const int k = kK > 0 ? kK : k_arg;
  const int kb = k / 32;
  float acc[kRows][kTokens] = {};
  uint2 tail[kRows];
  if constexpr (kTail) {
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      tail[r] = Q8TailWords(
          qs + static_cast<std::size_t>(min(row0 + r, n - 1)) * ldq, lane);
  }
  // kPaired: rows and tokens in pairs (a, b) and (t, u). RDNA 3.5 issues two
  // FMAs at once only when their operands sit in different register banks,
  // which the compiler does not arrange: LDS holds t's and u's values side by
  // side, and the pairs' weights and sums are kept in neighbouring registers,
  // so that (a, t) goes with (b, u) and (b, t) with (a, u). Every row's
  // products and sums are the plain loop's, in its order.
  static_assert(!kPaired ||
                (kTokens >= 4 && kTokens % 2 == 0 && kRows % 2 == 0));
  constexpr int kUnroll = kAhead > 0 ? kAhead : 1;
#pragma unroll kUnroll
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane * 16;
    if constexpr (kTokens >= 3) {
      if (off < k) {
        // Wave w loads tokens w, w + 8, ... (a block has 8 waves or more).
#pragma unroll
        for (int tt = wave; tt < kTokens; tt += 8) {
          const float4* xp =
              reinterpret_cast<const float4*>(x + x_row(tt) * ldx + off);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if constexpr (kPaired) {
              // Values 4 i .. 4 i + 3 of token tt: t's at 0 and 2 of a
              // float4, u's at 1 and 3.
              const float4 v = xp[i];
              auto* lo = reinterpret_cast<float*>(
                  &sx[tt / 2 * 2 + i / 2][2 * i % 4][lane]);
              auto* hi = reinterpret_cast<float*>(
                  &sx[tt / 2 * 2 + i / 2][2 * i % 4 + 1][lane]);
              lo[tt % 2] = v.x;
              lo[tt % 2 + 2] = v.y;
              hi[tt % 2] = v.z;
              hi[tt % 2 + 2] = v.w;
            } else {
              sx[tt][i][lane] = xp[i];
            }
          }
        }
      }
      __syncthreads();
    }
    if (off < k) {
      int4 q[kRows];
      float sc[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = min(row0 + r, n - 1);
        q[r] = *reinterpret_cast<const int4*>(
            qs + static_cast<std::size_t>(row) * ldq + off);
        if constexpr (kTail)
          sc[r] = Q8TailScale(tail[r], Q8TailBase(tail[r]), off0 / 512);
        else
          sc[r] =
              __half2float(d[static_cast<std::size_t>(row) * kb + off / 32]);
      }
      if constexpr (kPaired) {
        float2 qw[kRows / 2][16], sc2[kRows / 2];
#pragma unroll
        for (int p = 0; p < kRows / 2; ++p) {
          const int4 a = q[2 * p], b = q[2 * p + 1];
          const int wa[4] = {a.x, a.y, a.z, a.w};
          const int wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            qw[p][i] = make_float2(static_cast<float>(static_cast<std::int8_t>(
                                       wa[i / 4] >> (8 * (i % 4)))),
                                   static_cast<float>(static_cast<std::int8_t>(
                                       wb[i / 4] >> (8 * (i % 4)))));
            Neighbours(qw[p][i]);
          }
          sc2[p] = make_float2(sc[2 * p], sc[2 * p + 1]);
          Neighbours(sc2[p]);
        }
#pragma unroll
        for (int tt = 0; tt < kTokens; tt += 2) {
          float2 at_bu[kRows / 2], bt_au[kRows / 2];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const float4 v = sx[tt + g / 4][g % 4][lane];
#pragma unroll
            for (int p = 0; p < kRows / 2; ++p) {
              const float2 w0 = qw[p][2 * g], w1 = qw[p][2 * g + 1];
              float2& s = at_bu[p];
              float2& z = bt_au[p];
              if (g == 0) {
                // A product in place of an FMA onto +0: it can only differ in
                // the sign of a zero sum, which acc (never -0) absorbs.
                s = make_float2(w0.x * v.x, w0.y * v.y);
                z = make_float2(w0.y * v.x, w0.x * v.y);
              } else {
                s.x = fmaf(w0.x, v.x, s.x);
                s.y = fmaf(w0.y, v.y, s.y);
                z.x = fmaf(w0.y, v.x, z.x);
                z.y = fmaf(w0.x, v.y, z.y);
              }
              s.x = fmaf(w1.x, v.z, s.x);
              s.y = fmaf(w1.y, v.w, s.y);
              z.x = fmaf(w1.y, v.z, z.x);
              z.y = fmaf(w1.x, v.w, z.y);
            }
          }
#pragma unroll
          for (int p = 0; p < kRows / 2; ++p) {
            // Only here: tied at every step, the compiler picks an FMA form
            // that has no dual issue.
            Neighbours(at_bu[p]);
            Neighbours(bt_au[p]);
            const int a = 2 * p, b = a + 1;
            acc[a][tt] = fmaf(sc2[p].x, at_bu[p].x, acc[a][tt]);
            acc[b][tt + 1] = fmaf(sc2[p].y, at_bu[p].y, acc[b][tt + 1]);
            acc[b][tt] = fmaf(sc2[p].y, bt_au[p].x, acc[b][tt]);
            acc[a][tt + 1] = fmaf(sc2[p].x, bt_au[p].y, acc[a][tt + 1]);
          }
        }
      } else if constexpr (kTokens >= 3) {
        float qw[kRows][16];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
          for (int i = 0; i < 16; ++i)
            qw[r][i] = static_cast<float>(
                static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
        }
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          float s[kRows] = {};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 v = sx[tt][i][lane];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              s[r] = fmaf(qw[r][4 * i + 0], v.x, s[r]);
              s[r] = fmaf(qw[r][4 * i + 1], v.y, s[r]);
              s[r] = fmaf(qw[r][4 * i + 2], v.z, s[r]);
              s[r] = fmaf(qw[r][4 * i + 3], v.w, s[r]);
            }
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r)
            acc[r][tt] = fmaf(sc[r], s[r], acc[r][tt]);
        }
      } else {
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          const float4* xp =
              reinterpret_cast<const float4*>(x + x_row(tt) * ldx + off);
          float xv[16];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 v = xp[i];
            xv[4 * i] = v.x;
            xv[4 * i + 1] = v.y;
            xv[4 * i + 2] = v.z;
            xv[4 * i + 3] = v.w;
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const float qv = static_cast<float>(
                  static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
              s = fmaf(qv, xv[i], s);
            }
            acc[r][tt] = fmaf(sc[r], s, acc[r][tt]);
          }
        }
      }
    }
    if constexpr (kTokens >= 3)
      __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = row0 + r;
#pragma unroll
    for (int tt = 0; tt < kTokens; ++tt) {
      const float v = WaveSum(acc[r][tt]);
      if (lane == 0 && row < n && (kExact || t0 + tt < rows)) {
        float* out = y + static_cast<std::size_t>(t0 + tt) * ldy + row;
        if (ep == static_cast<int>(Epilogue::kAdd))
          *out = *out + v;
        else if (ep == static_cast<int>(Epilogue::kRelu2))
          *out = Relu2(v);
        else
          *out = v;
      }
    }
  }
}

/// GemvQ6Kernel's block: identical 512-value stripe and 16-value-per-lane
/// reduction structure to GemvQ8Rows, unpacking one 16-value Q6_K sub-block
/// per lane via 2-op SWAR bias subtraction.
template<int kTokens, int kRows, int kWaves, bool kExact, int kK = 0>
__device__ __forceinline__ void GemvQ6Rows(
    int row_base, int t0, int lane, int wave, float4 (*sx)[4][kWave],
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d, int n,
    int k_arg, int ld_ql, const float* __restrict__ x, int ldx,
    float* __restrict__ y, int ldy, int rows, int ep) {
  const int row0 = row_base + wave * kRows;
  const int nt = kExact ? kTokens : min(kTokens, rows - t0);
  const int k = kK > 0 ? kK : k_arg;
  const int k_qh = Q6QhStride(k);
  const int k_sc = Q6ScStride(k);
  const int k_sb = k / 256;
  // Loop-invariant within-512-stripe offsets and shifts for this lane's 16
  // elements (two 256-value superblocks per 512-value stripe).
  const int lane_off = lane * 16;
  const int ql_lane = Q6QlOffset16(lane_off);
  const int qh_lane = Q6QhOffset16(lane_off);
  const int ql_shift = Q6QlShift(lane_off);
  const int qh_shift = Q6QhShift(lane_off);
  float acc[kRows][kTokens] = {};
  constexpr int kUnroll = kK > 0 ? kK / 512 : 1;
#pragma unroll kUnroll
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane_off;
    if constexpr (kTokens >= 3) {
      if (wave < kTokens && (kExact || wave < nt) && off < k) {
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t0 + wave) * ldx + off);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sx[wave][i][lane] = xp[i];
      }
      __syncthreads();
    }
    if (off < k) {
      const int ql_off = (off0 >> 1) + ql_lane;
      const int qh_off = (off0 >> 2) + qh_lane;
      const int sc_off = off >> 4;
      const int sb_off = off >> 8;
      int4 q[kRows];
      float sc[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = min(row0 + r, n - 1);
        const uint4 ql4 = *reinterpret_cast<const uint4*>(
            ql + static_cast<std::size_t>(row) * ld_ql + ql_off);
        const uint4 qh4 = *reinterpret_cast<const uint4*>(
            qh + static_cast<std::size_t>(row) * k_qh + qh_off);
        q[r] = Q6Unpack16(ql4, qh4, ql_shift, qh_shift);
        sc[r] = __half2float(d[static_cast<std::size_t>(row) * k_sb + sb_off]) *
                static_cast<float>(
                    scales[static_cast<std::size_t>(row) * k_sc + sc_off]);
      }
      if constexpr (kTokens >= 3) {
        float qw[kRows][16];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
          for (int i = 0; i < 16; ++i)
            qw[r][i] = static_cast<float>(
                static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
        }
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          if constexpr (!kExact) {
            if (tt >= nt)
              break;
          }
          float s[kRows] = {};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 v = sx[tt][i][lane];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              s[r] = fmaf(qw[r][4 * i + 0], v.x, s[r]);
              s[r] = fmaf(qw[r][4 * i + 1], v.y, s[r]);
              s[r] = fmaf(qw[r][4 * i + 2], v.z, s[r]);
              s[r] = fmaf(qw[r][4 * i + 3], v.w, s[r]);
            }
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r)
            acc[r][tt] = fmaf(sc[r], s[r], acc[r][tt]);
        }
      } else {
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
          if constexpr (!kExact) {
            if (tt >= nt)
              break;
          }
          const float4* xp = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(t0 + tt) * ldx + off);
          float xv[16];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 v = xp[i];
            xv[4 * i] = v.x;
            xv[4 * i + 1] = v.y;
            xv[4 * i + 2] = v.z;
            xv[4 * i + 3] = v.w;
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const int w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const float qv = static_cast<float>(
                  static_cast<std::int8_t>(w4[i / 4] >> (8 * (i % 4))));
              s = fmaf(qv, xv[i], s);
            }
            acc[r][tt] = fmaf(sc[r], s, acc[r][tt]);
          }
        }
      }
    }
    if constexpr (kTokens >= 3)
      __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = row0 + r;
#pragma unroll
    for (int tt = 0; tt < kTokens; ++tt) {
      const float v = WaveSum(acc[r][tt]);
      if (lane == 0 && row < n && (kExact || tt < nt)) {
        float* out = y + static_cast<std::size_t>(t0 + tt) * ldy + row;
        if (ep == static_cast<int>(Epilogue::kAdd))
          *out = *out + v;
        else if (ep == static_cast<int>(Epilogue::kRelu2))
          *out = Relu2(v);
        else
          *out = v;
      }
    }
  }
}

constexpr int kEmbd = 3072;
constexpr int kStreams = 3;

constexpr int kPerThread = kEmbd / 256;  // 12

/// Stores row element i of an HC read: F32, or F16 (rounded once, as the
/// matrix-core GEMMs round their F32 inputs) when `f16`.
__device__ inline void HcStore(float* out, bool f16, int i, float v) {
  if (f16)
    reinterpret_cast<_Float16*>(out)[i] = static_cast<_Float16>(v);
  else
    out[i] = v;
}

/// Row t of an HC read output of row stride ldo (elements of its type).
__device__ inline float* HcRow(float* out, bool f16, int t, int ldo) {
  const std::size_t at = static_cast<std::size_t>(t) * ldo;
  return f16 ? reinterpret_cast<float*>(reinterpret_cast<_Float16*>(out) + at)
             : out + at;
}

/// Reads the streams as HcReadOne reads them, from registers (float4 groups).
__device__ inline void HcReadRegs(const float (&s)[kStreams][kPerThread],
                                  const float* r, const float* norm, float* out,
                                  float eps, float* red, bool f16 = false) {
  float v[kPerThread];
  float ss = 0.0f;
  const float r0 = r[0], r1 = r[1], r2 = r[2];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    float a = r0 * s[0][j];
    a = fmaf(r1, s[1][j], a);
    a = fmaf(r2, s[2][j], a);
    v[j] = a;
    ss = fmaf(a, a, ss);
  }
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / kEmbd + eps);
  using v4h = _Float16 __attribute__((ext_vector_type(4)));
  const auto* n4 = reinterpret_cast<const float4*>(norm);
#pragma unroll
  for (int g = 0; g < kPerThread / 4; ++g) {
    const int i4 = threadIdx.x + g * 256;
    const float4 nw = n4[i4];
    const float o0 = (v[4 * g + 0] * scale) * nw.x;
    const float o1 = (v[4 * g + 1] * scale) * nw.y;
    const float o2 = (v[4 * g + 2] * scale) * nw.z;
    const float o3 = (v[4 * g + 3] * scale) * nw.w;
    if (f16)
      reinterpret_cast<v4h*>(out)[i4] =
          v4h{static_cast<_Float16>(o0), static_cast<_Float16>(o1),
              static_cast<_Float16>(o2), static_cast<_Float16>(o3)};
    else
      reinterpret_cast<float4*>(out)[i4] = float4{o0, o1, o2, o3};
  }
}

/// One block per row: HcWriteKernel's update, then HcReadKernel's reads.
/// kPending: the write (mix0, w0, u0) was not stored yet; it is applied in
/// registers first. kStore: the streams after the write are stored.
/// HcWriteReadKernel's block for row t (256 threads); `red` is 32 floats of
/// LDS.
template<bool kPending, bool kStore>
__device__ __forceinline__ void HcWriteReadRow(
    int t, float* red, float* __restrict__ streams,
    const float* __restrict__ mix0, const float* __restrict__ w0,
    const float* __restrict__ u0, const float* __restrict__ mix,
    const float* __restrict__ w, const float* __restrict__ u,
    const float* __restrict__ r, const float* __restrict__ norm,
    float* __restrict__ out, const float* __restrict__ r2,
    const float* __restrict__ norm2, float* __restrict__ out2, float eps,
    int ldo, int ldu, int out_f16, const float* __restrict__ ua = nullptr) {
  float4* s4 = reinterpret_cast<float4*>(streams + static_cast<std::size_t>(t) *
                                                       kStreams * kEmbd);
  const float4* ur4 =
      reinterpret_cast<const float4*>(u + static_cast<std::size_t>(t) * ldu);
  const float4* u04 = kPending ? reinterpret_cast<const float4*>(
                                     u0 + static_cast<std::size_t>(t) * ldu)
                               : nullptr;
  float n[kStreams][kPerThread];
  auto write = [](const float (&mx)[9], const float (&wm)[3], float s0,
                  float s1, float s2, float uv, float (&o)[kStreams]) {
#pragma unroll
    for (int m = 0; m < kStreams; ++m) {
      float a = mx[m * 3] * s0;
      a = fmaf(mx[m * 3 + 1], s1, a);
      a = fmaf(mx[m * 3 + 2], s2, a);
      o[m] = fmaf(wm[m], uv, a);
    }
  };
  float mx[9], wm[3], mx0[9], wm0[3];
#pragma unroll
  for (int i = 0; i < 9; ++i)
    mx[i] = mix[i];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    wm[i] = w[i];
  if constexpr (kPending) {
#pragma unroll
    for (int i = 0; i < 9; ++i)
      mx0[i] = mix0[i];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      wm0[i] = w0[i];
  }
  constexpr int kE4 = kEmbd / 4;
#pragma unroll
  for (int g = 0; g < kPerThread / 4; ++g) {
    const int i4 = threadIdx.x + g * 256;
    const float4 a0 = s4[i4];
    const float4 a1 = s4[kE4 + i4];
    const float4 a2 = s4[2 * kE4 + i4];
    float4 uv = ur4[i4];
    if (ua != nullptr) {
      const float4 v = reinterpret_cast<const float4*>(
          ua + static_cast<std::size_t>(t) * ldu)[i4];
      uv = float4{uv.x + v.x, uv.y + v.y, uv.z + v.z, uv.w + v.w};
    }
    float4 uv0 = {};
    if constexpr (kPending)
      uv0 = u04[i4];
    const float v0[4] = {a0.x, a0.y, a0.z, a0.w};
    const float v1[4] = {a1.x, a1.y, a1.z, a1.w};
    const float v2[4] = {a2.x, a2.y, a2.z, a2.w};
    const float uf[4] = {uv.x, uv.y, uv.z, uv.w};
    const float u0f[4] = {uv0.x, uv0.y, uv0.z, uv0.w};
    float o0[4], o1[4], o2[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float vv[kStreams] = {v0[c], v1[c], v2[c]};
      if constexpr (kPending) {
        float p[kStreams];
        write(mx0, wm0, vv[0], vv[1], vv[2], u0f[c], p);
#pragma unroll
        for (int m = 0; m < kStreams; ++m)
          vv[m] = p[m];
      }
      float o[kStreams];
      write(mx, wm, vv[0], vv[1], vv[2], uf[c], o);
#pragma unroll
      for (int m = 0; m < kStreams; ++m)
        n[m][4 * g + c] = o[m];
      o0[c] = o[0];
      o1[c] = o[1];
      o2[c] = o[2];
    }
    if constexpr (kStore) {
      s4[i4] = float4{o0[0], o0[1], o0[2], o0[3]};
      s4[kE4 + i4] = float4{o1[0], o1[1], o1[2], o1[3]};
      s4[2 * kE4 + i4] = float4{o2[0], o2[1], o2[2], o2[3]};
    }
  }
  HcReadRegs(n, r, norm, HcRow(out, out_f16 != 0, t, ldo), eps, red,
             out_f16 != 0);
  if (r2 != nullptr)
    HcReadRegs(n, r2, norm2, out2 + static_cast<std::size_t>(t) * ldo, eps,
               red);
}

// ---- Gated DeltaProduct ----------------------------------------------------

constexpr int kGdpHeads = 24, kGdpKey = 128, kGdpValue = 64, kGdpSteps = 3;
constexpr int kGdpQ = kGdpHeads * kGdpKey;
constexpr int kGdpK = kGdpSteps * kGdpQ;
constexpr int kGdpVOff = kGdpQ + kGdpK;
constexpr int kGdpChannels = kGdpVOff + kGdpSteps * kGdpHeads * kGdpValue;

constexpr int kConvRows = 64;    // rows a wave convolves
constexpr int kConvGroup = 128;  // channels a wave owns: one q/k head row
constexpr int kConvWaves = 4;

/// grid (channel groups / kConvWaves, row chunks): wave (group, chunk)
/// convolves rows [t0, t0 + kConvRows) of 128 channels, lane l holding
/// channels l + 32 j, from the three inputs before t0 (the history for
/// t < 3); the per-row arithmetic does not depend on the chunk. Groups of q
/// and k (channels below kGdpVOff) are then L2-normalized per row as
/// build_gdn_l2_norm does, with the same per-lane order and wave sum the
/// separate normalization had. A single chunk also moves the history on;
/// several leave that to GdpConvHistKernel.
/// 4-row speculative tree mask: row 3 skips rows 1..2 (mode 1) or row 2
/// (mode 2). Zero overhead when tree_mode == 0.
__device__ inline bool TreeMasked(int tree_mode, int t, int pos0, int key) {
  if (tree_mode == 0 || t != 3)
    return false;
  return tree_mode == 1 ? (key == pos0 + 1 || key == pos0 + 2)
                        : (key == pos0 + 2);
}

/// Input t = -3..-1 of channel ch before a pass: the last three of the
/// history and then the replayed rows.
__device__ __forceinline__ float GdpReplayedInput(
    const float* __restrict__ hist, const GdpReplay& replay, int channels,
    int t, int ch) {
  const int i = replay.n + t;
  if (i >= 0)
    return replay.log
        .proj[static_cast<std::size_t>(replay.Row(i)) * kGdpLogProj + ch];
  return hist[(3 + i) * channels + ch];
}

/// One wave's part of GdpConvKernel: channel group `group`, row chunk
/// `chunk`; `move_hist` when the chunk is the only one.
/// kLog (one chunk): the replayed rows (GdpReplay) come between the history
/// and row 0; without move_hist (required for a tree) the history moves past
/// those only.
template<bool kLog = false>
__device__ __forceinline__ void GdpConvWave(
    int group, int chunk, int lane, bool move_hist, const float* __restrict__ x,
    int ldx, float* __restrict__ hist, const float* __restrict__ w,
    float* __restrict__ out, int channels, int rows, int tree_mode = 0,
    const GdpReplay& replay = {}) {
  if (group * kConvGroup >= channels)
    return;
  const bool norm = (group + 1) * kConvGroup <= kGdpVOff;
  const int t0 = chunk * kConvRows;
  const int t1 = min(rows, t0 + kConvRows);
  int c[4];
  float4 wc[4];
  float h0[4], h1[4], h2[4];
  auto input = [&](int t, int ch) {
    if (t >= 0)
      return x[static_cast<std::size_t>(t) * ldx + ch];
    if constexpr (kLog)
      return GdpReplayedInput(hist, replay, channels, t, ch);
    else
      return hist[(3 + t) * channels + ch];
  };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    c[j] = group * kConvGroup + lane + 32 * j;
    wc[j] = *reinterpret_cast<const float4*>(w + 4 * c[j]);
    h0[j] = input(t0 - 3, c[j]);
    h1[j] = input(t0 - 2, c[j]);
    h2[j] = input(t0 - 1, c[j]);
  }
  const auto store_hist = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      hist[c[j]] = h0[j];
      hist[channels + c[j]] = h1[j];
      hist[2 * channels + c[j]] = h2[j];
    }
  };
  if (kLog && !move_hist && replay.n > 0)
    store_hist();
  const float inv = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  for (int t = t0; t < t1; ++t) {
    if constexpr (kLog) {
      if (tree_mode != 0 && t == 3)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          // Row 3's parent and the two inputs before it; the stored history
          // is row 0's by now.
          const auto before = [&](int r) {
            return r >= 0 ? x[static_cast<std::size_t>(r) * ldx + c[j]]
                          : hist[(3 + r) * channels + c[j]];
          };
          h0[j] = before(tree_mode - 3);
          h1[j] = before(tree_mode - 2);
          h2[j] = before(tree_mode - 1);
        }
    }
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float xt = x[static_cast<std::size_t>(t) * ldx + c[j]];
      // The FMAs the compiler contracted h0 w.x + h1 w.y + h2 w.z + xt w.w
      // to, written out so that no calling kernel contracts them otherwise.
      float a = fmaf(h0[j], wc[j].x, h1[j] * wc[j].y);
      a = fmaf(h2[j], wc[j].z, a);
      a = fmaf(xt, wc[j].w, a);
      v[j] = Silu(a);
      ss = fmaf(v[j], v[j], ss);
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    float* o = out + static_cast<std::size_t>(t) * channels;
    if (norm) {
      ss = WaveSum(ss);
      // build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n).
      const float scale = 1.0f / sqrtf(ss / kGdpKey + 1e-6f / kGdpKey);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[c[j]] = (v[j] * scale) * inv;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[c[j]] = v[j];
    }
  }
  if (move_hist)
    store_hist();
}

/// grid (96 + 1, rows): waves 0..95 normalize q (24) and k (72) rows; the
/// last block computes beta and g.
__device__ __forceinline__ void GdpPrepRow(
    int t, int lane, const float* __restrict__ proj, int ld_proj, int alpha_off,
    int beta_off, const float* __restrict__ a,
    const float* __restrict__ dt_bias, float* __restrict__ beta,
    float* __restrict__ g) {
  const float* p = proj + static_cast<std::size_t>(t) * ld_proj;
  for (int i = lane; i < kGdpSteps * kGdpHeads; i += 32)
    beta[t * kGdpSteps * kGdpHeads + i] =
        1.0f / (1.0f + expf(-p[beta_off + i]));
  if (lane < kGdpHeads) {
    const float z = p[alpha_off + lane] + dt_bias[lane];
    const float sp = z > 20.0f ? z : log1pf(expf(z));
    g[t * kGdpHeads + lane] = sp * a[lane];
  }
}

constexpr int kRecurLanes = 8;                     // lanes per value row
constexpr int kRecurKeys = kGdpKey / kRecurLanes;  // 16 keys per lane
constexpr int kRecurThreads = 32;  // 4 value rows a block: 384 blocks
constexpr int kRecurAhead = 3;     // rows whose inputs are in flight
constexpr int kRecurRowsPerBlock = kRecurThreads / kRecurLanes;

/// The kept rows of `replay` on a lane's 16 keys `s` of value row j of head
/// h: the state updates GdpRecurBlock made for them, from their logged
/// coefficients.
__device__ __forceinline__ void GdpReplayRows(int h, int j, int sub,
                                              const GdpReplay& replay,
                                              float (&s)[kRecurKeys]) {
  for (int r = 0; r < replay.n; ++r) {
    const auto t = static_cast<std::size_t>(replay.Row(r));
    const float* c = replay.log.conv + t * kGdpLogConv;
    const float* dl = replay.log.delta + t * kGdpLogDelta + h * kGdpValue + j;
    float4 k[kGdpSteps][kRecurKeys / 4];
    float delta[kGdpSteps];
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      const float4* kr = reinterpret_cast<const float4*>(
          c + kGdpQ + (step * kGdpHeads + h) * kGdpKey + sub * kRecurKeys);
#pragma unroll
      for (int i = 0; i < kRecurKeys / 4; ++i)
        k[step][i] = kr[i];
      delta[step] = dl[step * kGdpHeads * kGdpValue];
    }
    const float decay = expf(replay.log.g[t * kGdpLogG + h]);
#pragma unroll
    for (int i = 0; i < kRecurKeys; ++i)
      s[i] *= decay;
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step)
#pragma unroll
      for (int i = 0; i < kRecurKeys / 4; ++i) {
        const float4 v = k[step][i];
        s[4 * i] = fmaf(v.x, delta[step], s[4 * i]);
        s[4 * i + 1] = fmaf(v.y, delta[step], s[4 * i + 1]);
        s[4 * i + 2] = fmaf(v.z, delta[step], s[4 * i + 2]);
        s[4 * i + 3] = fmaf(v.w, delta[step], s[4 * i + 3]);
      }
  }
}

/// GdpRecurBlock's and GdpRecurBlockLds' row log (GdpReplay, GdpRowLog):
/// `ready` runs between the replay and the first read of this launch's
/// rows. With `delta` the rows' coefficients go there and the state keeps
/// the replayed rows only. `parent` holds a tree row's parent state (LDS,
/// kRecurThreads * kRecurKeys floats).
struct GdpNoWait {
  __device__ __forceinline__ void operator()() const {}
};
template<class Ready = GdpNoWait>
struct GdpRecurLog {
  const GdpReplay& replay;
  float* delta;
  float* parent;
  Ready ready;
};

/// grid (heads, 64 / 32). Each value row j of a head carries S[:, j] across
/// the tokens, eight lanes of 16 keys each.
/// Block (h, by) of GdpRecurKernel; `red` is its kRecurThreads floats of
/// 16-byte aligned LDS.
template<int kAhead = kRecurAhead, class Log = std::nullptr_t>
__device__ __forceinline__ void GdpRecurBlock(
    int h, int by, int tid, float* red, float* __restrict__ state,
    const float* __restrict__ conv, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ out, int ldo, int rows,
    int tree_mode = 0, const Log& log = {}) {
  constexpr bool kLog = !std::is_same_v<Log, std::nullptr_t>;
  const int j = by * kRecurRowsPerBlock + tid / kRecurLanes;
  const int sub = tid % kRecurLanes;
  const unsigned threadIdx_x = static_cast<unsigned>(tid);
  // A row's sum over its eight lanes is one LDS round trip (each lane writes
  // its partial, then reads the row's eight back) instead of three serial
  // shuffles. The adds follow the xor 4, 2, 1 butterfly's order, so every
  // lane gets the same bits. One wave a block: LDS is in order, no barrier.
  static_assert(kRecurThreads == 32 && kRecurLanes == 8, "one-wave row sum");
  using f4 = float __attribute__((ext_vector_type(4)));
  const auto row_sum = [&](float v) __attribute__((always_inline)) {
    red[threadIdx_x] = v;
    const f4* r = reinterpret_cast<const f4*>(red + (threadIdx_x & ~7u));
    const f4 a = r[0], c = r[1];
    return ((a.x + c.x) + (a.z + c.z)) + ((a.y + c.y) + (a.w + c.w));
  };
  float* st = state + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
              sub * kRecurKeys;
  float s[kRecurKeys];
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    s[i] = st[i];
  const auto store_state = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < kRecurKeys; ++i)
      st[i] = s[i];
  };
  if constexpr (kLog) {
    GdpReplayRows(h, j, sub, log.replay, s);
    if (log.delta != nullptr && log.replay.n > 0)
      store_state();
    log.ready();
  }
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  // The inputs of the next kAhead rows load while row t updates the
  // state: they do not depend on it, and the serial chain is otherwise bound
  // by load latency.
  struct In {
    float k[kGdpSteps][kRecurKeys];
    float q[kRecurKeys];
    float v[kGdpSteps];
    float b[kGdpSteps];
    float g;
  };
  auto load = [&](int t, In& in) {
    const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      const float4* kr = reinterpret_cast<const float4*>(
          c + kGdpQ + (step * kGdpHeads + h) * kGdpKey + sub * kRecurKeys);
#pragma unroll
      for (int i = 0; i < kRecurKeys / 4; ++i) {
        const float4 v = kr[i];
        in.k[step][4 * i] = v.x;
        in.k[step][4 * i + 1] = v.y;
        in.k[step][4 * i + 2] = v.z;
        in.k[step][4 * i + 3] = v.w;
      }
      in.v[step] = c[kGdpVOff + (step * kGdpHeads + h) * kGdpValue + j];
      in.b[step] = beta[t * kGdpSteps * kGdpHeads + step * kGdpHeads + h];
    }
    const float4* qr =
        reinterpret_cast<const float4*>(c + h * kGdpKey + sub * kRecurKeys);
#pragma unroll
    for (int i = 0; i < kRecurKeys / 4; ++i) {
      const float4 v = qr[i];
      in.q[4 * i] = v.x;
      in.q[4 * i + 1] = v.y;
      in.q[4 * i + 2] = v.z;
      in.q[4 * i + 3] = v.w;
    }
    in.g = g[t * kGdpHeads + h];
  };
  In buf[kAhead];
  if (rows <= 0)
    return;
#pragma unroll
  for (int d = 0; d < kAhead; ++d)
    load(min(d, rows - 1), buf[d]);
  for (int t0 = 0; t0 < rows; t0 += kAhead) {
#pragma unroll
    for (int d = 0; d < kAhead; ++d) {
      const int t = t0 + d;
      if (t < rows) {
        if constexpr (kLog) {
          if (log.parent != nullptr && tree_mode != 0 && t == 3)
#pragma unroll
            for (int i = 0; i < kRecurKeys; ++i)
              s[i] = log.parent[tid * kRecurKeys + i];
        }
        const In& cur = buf[d];
        const float decay = expf(cur.g);
#pragma unroll
        for (int i = 0; i < kRecurKeys; ++i)
          s[i] *= decay;
#pragma unroll
        for (int step = 0; step < kGdpSteps; ++step) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            dot = fmaf(s[i], cur.k[step][i], dot);
          dot = row_sum(dot);
          const float delta = (cur.v[step] - dot) * cur.b[step];
          if constexpr (kLog) {
            if (log.delta != nullptr && sub == 0)
              log.delta[t * kGdpLogDelta + (step * kGdpHeads + h) * kGdpValue +
                        j] = delta;
          }
#pragma unroll
          for (int i = 0; i < kRecurKeys; ++i)
            s[i] = fmaf(cur.k[step][i], delta, s[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < kRecurKeys; ++i)
          o = fmaf(s[i], cur.q[i], o);
        o = row_sum(o);
        if (sub == 0)
          out[static_cast<std::size_t>(t) * ldo + h * kGdpValue + j] =
              o * qscale;
        if constexpr (kLog) {
          if (log.parent != nullptr && t + 1 == tree_mode)  // row 3's parent
#pragma unroll
            for (int i = 0; i < kRecurKeys; ++i)
              log.parent[tid * kRecurKeys + i] = s[i];
        }
      }
      load(min(t + kAhead, rows - 1), buf[d]);
    }
  }
  if constexpr (kLog) {
    if (log.delta != nullptr)
      return;
  }
  store_state();
}

/// LDS floats of a GdpRecurBlockLds wave: the row-sum slots, then a row's
/// keys of the three steps and its query.
constexpr int kRecurLdsFloats = kRecurThreads + (kGdpSteps + 1) * kGdpKey;

/// GdpRecurBlock's values in fewer registers, for any row count: a row's
/// keys and query (the same for the wave's four value rows) are staged in
/// the wave's LDS, each lane loading 16 of the 512 floats, the next row's
/// while this one updates the state. Every product and sum, and their
/// order, are GdpRecurBlock's. `lds` is kRecurLdsFloats of 16-byte aligned
/// LDS, private to the wave. Rows in a chain (no tree).
template<class Log>
__device__ __forceinline__ void GdpRecurBlockLds(
    int h, int by, int tid, float* lds, float* __restrict__ state,
    const float* __restrict__ conv, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ out, int ldo, int rows,
    const Log& log) {
  static_assert(kRecurThreads == 32 && kRecurLanes == 8, "one-wave row sum");
  static_assert(kGdpSteps == 3, "three steps a row");
  const int j = by * kRecurRowsPerBlock + tid / kRecurLanes;
  const int sub = tid % kRecurLanes;
  const unsigned threadIdx_x = static_cast<unsigned>(tid);
  float* red = lds;
  float* kq = lds + kRecurThreads;  // [step][128] keys, then [128] query
  using f4 = float __attribute__((ext_vector_type(4)));
  const auto row_sum = [&](float v) __attribute__((always_inline)) {
    red[threadIdx_x] = v;
    const f4* r = reinterpret_cast<const f4*>(red + (threadIdx_x & ~7u));
    const f4 a = r[0], c = r[1];
    return ((a.x + c.x) + (a.z + c.z)) + ((a.y + c.y) + (a.w + c.w));
  };
  const auto at = [&](auto* base) __attribute__((always_inline)) {
    return base + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
           sub * kRecurKeys;
  };
  float s[kRecurKeys];
#pragma unroll
  for (int i = 0; i < kRecurKeys; ++i)
    s[i] = at(state)[i];
  const auto store_state = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < kRecurKeys; ++i)
      at(state)[i] = s[i];
  };
  GdpReplayRows(h, j, sub, log.replay, s);
  if (log.delta != nullptr && log.replay.n > 0)
    store_state();
  log.ready();
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));
  if (rows <= 0)
    return;
  // Lane l's share of a row: float4 l of each key and of the query (named
  // values: an array of them would live in scratch), its value row's v and
  // the head's beta and g.
  float4 nk0, nk1, nk2, nq;
  float nv[kGdpSteps], nb[kGdpSteps], ng;
  const auto load = [&](int t) __attribute__((always_inline)) {
    const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
    const auto key = [&](int step) __attribute__((always_inline)) {
      return reinterpret_cast<const float4*>(
          c + kGdpQ + (step * kGdpHeads + h) * kGdpKey)[tid];
    };
    nk0 = key(0);
    nk1 = key(1);
    nk2 = key(2);
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      nv[step] = c[kGdpVOff + (step * kGdpHeads + h) * kGdpValue + j];
      nb[step] = beta[t * kGdpSteps * kGdpHeads + step * kGdpHeads + h];
    }
    nq = reinterpret_cast<const float4*>(c + h * kGdpKey)[tid];
    ng = g[t * kGdpHeads + h];
  };
  load(0);
  for (int t = 0; t < rows; ++t) {
    // The previous row's LDS reads precede these writes (one wave, in order).
    reinterpret_cast<float4*>(kq)[tid] = nk0;
    reinterpret_cast<float4*>(kq + kGdpKey)[tid] = nk1;
    reinterpret_cast<float4*>(kq + 2 * kGdpKey)[tid] = nk2;
    reinterpret_cast<float4*>(kq + 3 * kGdpKey)[tid] = nq;
    float v[kGdpSteps], bb[kGdpSteps];
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      v[step] = nv[step];
      bb[step] = nb[step];
    }
    const float gt = ng;
    if (t + 1 < rows)
      load(t + 1);
    const float decay = expf(gt);
#pragma unroll
    for (int i = 0; i < kRecurKeys; ++i)
      s[i] *= decay;
#pragma unroll
    for (int step = 0; step < kGdpSteps; ++step) {
      float k[kRecurKeys];
      const float4* kr = reinterpret_cast<const float4*>(kq + step * kGdpKey +
                                                         sub * kRecurKeys);
#pragma unroll
      for (int i = 0; i < kRecurKeys / 4; ++i) {
        const float4 w = kr[i];
        k[4 * i] = w.x;
        k[4 * i + 1] = w.y;
        k[4 * i + 2] = w.z;
        k[4 * i + 3] = w.w;
      }
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < kRecurKeys; ++i)
        dot = fmaf(s[i], k[i], dot);
      dot = row_sum(dot);
      const float delta = (v[step] - dot) * bb[step];
      if (log.delta != nullptr && sub == 0)
        log.delta[t * kGdpLogDelta + (step * kGdpHeads + h) * kGdpValue + j] =
            delta;
#pragma unroll
      for (int i = 0; i < kRecurKeys; ++i)
        s[i] = fmaf(k[i], delta, s[i]);
    }
    const float4* qr = reinterpret_cast<const float4*>(
        kq + kGdpSteps * kGdpKey + sub * kRecurKeys);
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < kRecurKeys / 4; ++i) {
      const float4 w = qr[i];
      o = fmaf(s[4 * i], w.x, o);
      o = fmaf(s[4 * i + 1], w.y, o);
      o = fmaf(s[4 * i + 2], w.z, o);
      o = fmaf(s[4 * i + 3], w.w, o);
    }
    o = row_sum(o);
    if (sub == 0)
      out[static_cast<std::size_t>(t) * ldo + h * kGdpValue + j] = o * qscale;
  }
  if (log.delta == nullptr)
    store_state();
}

/// Head h of row t, one wave: o * silu(gate), per-head rmsnorm, * norm.
__device__ __forceinline__ void GdpGateNormHead(
    int h, int t, int lane, float* __restrict__ o, int ldo,
    const float* __restrict__ gate, int ld_gate, const float* __restrict__ norm,
    float eps, _Float16* __restrict__ out16) {
  float* row = o + static_cast<std::size_t>(t) * ldo + h * kGdpValue;
  const float* gr =
      gate + static_cast<std::size_t>(t) * ld_gate + h * kGdpValue;
  float v[2];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    v[j] = row[lane + 32 * j] * Silu(gr[lane + 32 * j]);
    ss = fmaf(v[j], v[j], ss);
  }
  ss = WaveSum(ss);
  const float scale = 1.0f / sqrtf(ss / kGdpValue + eps);
  _Float16* row16 =
      out16 != nullptr
          ? out16 + static_cast<std::size_t>(t) * ldo + h * kGdpValue
          : nullptr;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float y = (v[j] * scale) * norm[h * kGdpValue + lane + 32 * j];
    if (row16 != nullptr)
      row16[lane + 32 * j] = static_cast<_Float16>(y);
    else
      row[lane + 32 * j] = y;
  }
}

constexpr int kRecurBlocksPerHead = kGdpValue / kRecurRowsPerBlock;  // 16

}  // namespace

}  // namespace gufo::models::nemochonk::hipk
