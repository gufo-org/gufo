// Device helpers for the V4.1 decode GEMVs (ds41_gemv.hip.cpp): one lane's
// unit of quantized weights dequantized once and contracted with FP32
// activations in a fixed FMA order.
#ifndef DS41_GEMV_TASKS_HPP_
#define DS41_GEMV_TASKS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

namespace ds41_gemv_tasks {

__device__ __forceinline__ float Half(const std::uint8_t* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}

/* Value `at` of an F32, BF16 or F16 table (DS41_V41_ROW_*). */
__device__ __forceinline__ float TableValue(const void* table, int format,
                                            std::uint64_t at) {
  if (format == DS41_V41_ROW_F32)
    return ((const float*)table)[at];
  const std::uint32_t bits = ((const std::uint16_t*)table)[at];
  return format == DS41_V41_ROW_BF16 ? __uint_as_float(bits << 16)
                                     : (float)((const _Float16*)table)[at];
}

__device__ __forceinline__ float HalfBits(std::uint32_t bits) {
  const auto h = static_cast<unsigned short>(bits & 0xFFFFU);
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

/// Weights a token reads once, at 4-byte aligned offsets below 4 GiB from
/// `base`, which is the same for a whole wave. Buffer loads with DLC take what
/// ds41_v41_read_on left in the memory-side cache but allocate nothing there,
/// so a matvec does not evict the weights read ahead for the next ones.
class OnceRead {
public:
  __device__ __forceinline__ explicit OnceRead(const std::uint8_t* base) {
    const auto address = reinterpret_cast<std::uint64_t>(base);
    const std::uint64_t low = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(address)));
    const std::uint64_t high =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<std::uint32_t>(address >> 32U)));
    resource_ = __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(low | (high << 32U)), static_cast<short>(0),
        kAll, kRaw);
  }
  __device__ __forceinline__ uint4 Words4(std::uint32_t at) const {
    return __builtin_bit_cast(
        uint4, __builtin_amdgcn_raw_buffer_load_b128(
                   resource_, static_cast<int>(at), 0, kNoAllocate));
  }
  __device__ __forceinline__ uint3 Words3(std::uint32_t at) const {
    const auto v = __builtin_amdgcn_raw_buffer_load_b96(
        resource_, static_cast<int>(at), 0, kNoAllocate);
    return {v[0], v[1], v[2]};
  }
  __device__ __forceinline__ std::uint32_t Word(std::uint32_t at) const {
    return __builtin_amdgcn_raw_buffer_load_b32(resource_, static_cast<int>(at),
                                                0, kNoAllocate);
  }

private:
  static constexpr int kAll = -1;          // records: every 32-bit offset
  static constexpr int kRaw = 0x31004000;  // a raw buffer of 32-bit words
  static constexpr int kNoAllocate = 4;    // DLC
  __amdgpu_buffer_rsrc_t resource_;
};

/// ggml get_scale_min_k4 over the 12 scale bytes held as three words
/// (s[0..3], s[4..7], s[8..11]): 6-bit scale and min of 32-value sub-block
/// j, extracted with shifts instead of byte indexing.
__device__ __forceinline__ void ScaleMin(std::uint32_t w0, std::uint32_t w1,
                                         std::uint32_t w2, int j, float* sc,
                                         float* m) {
  const std::uint32_t shift = 8U * static_cast<std::uint32_t>(j & 3);
  const std::uint32_t a = (w0 >> shift) & 0xFFU;
  const std::uint32_t b = (w1 >> shift) & 0xFFU;
  const std::uint32_t c = (w2 >> shift) & 0xFFU;
  const bool low = j < 4;
  *sc = static_cast<float>(low ? (a & 63U) : ((c & 0xFU) | ((a >> 6) << 4)));
  *m = static_cast<float>(low ? (b & 63U) : ((c >> 4) | ((b >> 6) << 4)));
}

/// Converts the four bytes of `v` to float and applies scale * byte + offset.
__device__ __forceinline__ void DequantWord(std::uint32_t v, float scale,
                                            float offset, float* out) {
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    out[b] = __builtin_fmaf(scale, static_cast<float>((v >> (8 * b)) & 0xFFU),
                            offset);
  }
}

/// Dequantizes 16 values packed per byte (optional high bits) as
/// scale * v + offset, four bytes per word.
__device__ __forceinline__ void Dequant16(const std::uint8_t* q, int shift,
                                          const std::uint8_t* high, int hshift,
                                          int hmask, float scale, float offset,
                                          float* out) {
  std::uint32_t qw[4];
  __builtin_memcpy(qw, q, 16);
  std::uint32_t hw[4] = {};
  if (high != nullptr) {
    __builtin_memcpy(hw, high, 16);
  }
  const std::uint32_t mask = static_cast<std::uint32_t>(hmask) * 0x01010101U;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t v = (qw[i] >> shift) & 0x0F0F0F0FU;
    if (high != nullptr) {
      v |= ((hw[i] >> hshift) & mask) << 4U;
    }
    DequantWord(v, scale, offset, out + 4 * i);
  }
}

/// acc += sum_i w[i] * x[i] as one FMA chain over n 64-byte-aligned values.
template<int N>
__device__ __forceinline__ float Accumulate(float acc, const float* w,
                                            const float* x) {
#pragma unroll
  for (int i = 0; i < N; i += 4) {
    const float4 f = *reinterpret_cast<const float4*>(x + i);
    acc = __builtin_fmaf(w[i], f.x, acc);
    acc = __builtin_fmaf(w[i + 1], f.y, acc);
    acc = __builtin_fmaf(w[i + 2], f.z, acc);
    acc = __builtin_fmaf(w[i + 3], f.w, acc);
  }
  return acc;
}

// Q4_K: 8 tasks per 256-value super-block. Task t covers qs bytes
// [32 p + 16 h, +16) with p = t / 2, h = t % 2: low nibbles are values
// 64 p + 16 h + i of sub-block 2 p, high nibbles 64 p + 32 + 16 h + i of
// sub-block 2 p + 1. Q5_K adds the fifth bit of value 16 h + i of pair p
// from bit 2 p (low) or 2 p + 1 (high) of qh[16 h + i]. The 16-byte header
// (d, dmin, 12 scale bytes) is one aligned load. w[16 r + i] belongs to
// activation 64 p + 16 h + 32 r + i.
/// The three 16-byte loads of a Q4_K/Q5_K task, so callers can issue them
/// ahead of the decode.
struct RawQ45K {
  uint4 header, q, h;
};

template<bool kFiveBit>
__device__ __forceinline__ RawQ45K LoadQ45K(const std::uint8_t* block, int t) {
  const int p = t >> 1;
  const int h = t & 1;
  const int qs = kFiveBit ? 48 : 16;
  RawQ45K raw{};
  raw.header = *reinterpret_cast<const uint4*>(block);
  raw.q = *reinterpret_cast<const uint4*>(block + qs + 32 * p + 16 * h);
  if constexpr (kFiveBit)
    raw.h = *reinterpret_cast<const uint4*>(block + 16 + 16 * h);
  return raw;
}

template<bool kFiveBit>
__device__ __forceinline__ void DecodeQ45K(const RawQ45K& raw, int t,
                                           float (&w)[32]) {
  const int p = t >> 1;
  const uint4 header = raw.header;
  const float d = HalfBits(header.x);
  const float dmin = HalfBits(header.x >> 16);
  float sc0, m0, sc1, m1;
  ScaleMin(header.y, header.z, header.w, 2 * p, &sc0, &m0);
  ScaleMin(header.y, header.z, header.w, 2 * p + 1, &sc1, &m1);
  const auto* q = reinterpret_cast<const std::uint8_t*>(&raw.q);
  const std::uint8_t* qh =
      kFiveBit ? reinterpret_cast<const std::uint8_t*>(&raw.h) : nullptr;
  Dequant16(q, 0, qh, 2 * p, 1, d * sc0, -(dmin * m0), w);
  Dequant16(q, 4, qh, 2 * p + 1, 1, d * sc1, -(dmin * m1), w + 16);
}

template<bool kFiveBit>
__device__ __forceinline__ void DecodeQ45K(const std::uint8_t* block, int t,
                                           float (&w)[32]) {
  DecodeQ45K<kFiveBit>(LoadQ45K<kFiveBit>(block, t), t, w);
}

/// Q4_K/Q5_K sub-block pair p (64 values, one header load): w[i] belongs to
/// activation 64 p + i -- the low nibbles of qs bytes [32 p, +32) are
/// sub-block 2 p, the high nibbles sub-block 2 p + 1.
template<bool kFiveBit>
__device__ __forceinline__ void DecodeQ45KPair(const std::uint8_t* block, int p,
                                               float (&w)[64]) {
  const uint4 header = *reinterpret_cast<const uint4*>(block);
  const float d = HalfBits(header.x);
  const float dmin = HalfBits(header.x >> 16);
  float sc0, m0, sc1, m1;
  ScaleMin(header.y, header.z, header.w, 2 * p, &sc0, &m0);
  ScaleMin(header.y, header.z, header.w, 2 * p + 1, &sc1, &m1);
  const int qs = kFiveBit ? 48 : 16;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 raw_q =
        *reinterpret_cast<const uint4*>(block + qs + 32 * p + 16 * h);
    const auto* q = reinterpret_cast<const std::uint8_t*>(&raw_q);
    uint4 raw_h{};
    const std::uint8_t* qh = nullptr;
    if constexpr (kFiveBit) {
      raw_h = *reinterpret_cast<const uint4*>(block + 16 + 16 * h);
      qh = reinterpret_cast<const std::uint8_t*>(&raw_h);
    }
    Dequant16(q, 0, qh, 2 * p, 1, d * sc0, -(dmin * m0), w + 16 * h);
    Dequant16(q, 4, qh, 2 * p + 1, 1, d * sc1, -(dmin * m1), w + 32 + 16 * h);
  }
}

/// Activation offset of task t's first 16 values in a Q4_K/Q5_K
/// super-block; the other 16 follow 32 values later.
__device__ __forceinline__ int OffsetQ45K(int t) {
  return 64 * (t >> 1) + 16 * (t & 1);
}

/// acc += task t's 32 decoded Q4_K/Q5_K values w . x (x: the super-block's
/// 256 activations).
__device__ __forceinline__ float DotQ45K(float acc, const float (&w)[32], int t,
                                         const float* x) {
  const float* xv = x + OffsetQ45K(t);
  acc = Accumulate<16>(acc, w, xv);
  return Accumulate<16>(acc, w + 16, xv + 32);
}

template<bool kFiveBit>
__device__ __forceinline__ float TaskQ45K(const std::uint8_t* block, int t,
                                          const float* x, float acc) {
  float w[32];
  DecodeQ45K<kFiveBit>(block, t, w);
  return DotQ45K(acc, w, t, x);
}

// Q6_K: 4 tasks per super-block. Task t = 2 n + h covers ql bytes
// [64 n + 16 h, +16) and [64 n + 32 + 16 h, +16) and qh bytes
// [32 n + 16 h, +16): values 128 n + 16 h + i + {0, 32, 64, 96} with signed
// scales sc[8 n + h + {0, 2, 4, 6}] and an offset of 32. w[16 r + i]
// belongs to activation 128 n + 16 h + 32 r + i.
__device__ __forceinline__ void DecodeQ6K(const std::uint8_t* block, int t,
                                          float (&w)[64]) {
  const int n = t >> 1;
  const int h = t & 1;
  const float d = Half(block + 208);
  const auto* sc =
      reinterpret_cast<const std::int8_t*>(block + 192) + 8 * n + h;
  const uint4 raw_a = *reinterpret_cast<const uint4*>(block + 64 * n + 16 * h);
  const uint4 raw_b =
      *reinterpret_cast<const uint4*>(block + 64 * n + 32 + 16 * h);
  const uint4 raw_h =
      *reinterpret_cast<const uint4*>(block + 128 + 32 * n + 16 * h);
  const auto* ql_a = reinterpret_cast<const std::uint8_t*>(&raw_a);
  const auto* ql_b = reinterpret_cast<const std::uint8_t*>(&raw_b);
  const auto* qh = reinterpret_cast<const std::uint8_t*>(&raw_h);
  const float s0 = d * static_cast<float>(sc[0]);
  const float s1 = d * static_cast<float>(sc[2]);
  const float s2 = d * static_cast<float>(sc[4]);
  const float s3 = d * static_cast<float>(sc[6]);
  // (q - 32) * s = s * q - 32 s.
  Dequant16(ql_a, 0, qh, 0, 3, s0, -32.0F * s0, w);
  Dequant16(ql_b, 0, qh, 2, 3, s1, -32.0F * s1, w + 16);
  Dequant16(ql_a, 4, qh, 4, 3, s2, -32.0F * s2, w + 32);
  Dequant16(ql_b, 4, qh, 6, 3, s3, -32.0F * s3, w + 48);
}

__device__ __forceinline__ int OffsetQ6K(int t) {
  return 128 * (t >> 1) + 16 * (t & 1);
}

__device__ __forceinline__ float TaskQ6K(const std::uint8_t* block, int t,
                                         const float* x, float acc) {
  float w[64];
  DecodeQ6K(block, t, w);
  const float* xv = x + OffsetQ6K(t);
  acc = Accumulate<16>(acc, w, xv);
  acc = Accumulate<16>(acc, w + 16, xv + 32);
  acc = Accumulate<16>(acc, w + 32, xv + 64);
  return Accumulate<16>(acc, w + 48, xv + 96);
}

/// Q6_K split into 8 tasks of 32 values for the decode GEMV: task t = 2 p + r
/// takes half r of DecodeQ6K's task p (n = p / 2, h = p % 2), i.e. its
/// groups 2 r and 2 r + 1: the low (r = 0) or high (r = 1) nibbles of the
/// two ql vectors with qh bits 4 r and 4 r + 2. w[16 g + i] belongs to
/// activation 128 n + 16 h + 64 r + 32 g + i.
/// The loads of a DecodeQ6K32 task, so callers can issue them ahead of the
/// decode: its two ql and one qh vectors, d and its two scales.
struct RawQ6K32 {
  uint4 a, b, h;
  float d;
  std::int8_t s0, s1;
};

__device__ __forceinline__ RawQ6K32 LoadQ6K32(const std::uint8_t* block,
                                              int t) {
  const int p = t >> 1;
  const int r = t & 1;
  const int n = p >> 1;
  const int h = p & 1;
  const auto* sc =
      reinterpret_cast<const std::int8_t*>(block + 192) + 8 * n + h + 4 * r;
  RawQ6K32 raw;
  raw.d = Half(block + 208);
  raw.s0 = sc[0];
  raw.s1 = sc[2];
  raw.a = *reinterpret_cast<const uint4*>(block + 64 * n + 16 * h);
  raw.b = *reinterpret_cast<const uint4*>(block + 64 * n + 32 + 16 * h);
  raw.h = *reinterpret_cast<const uint4*>(block + 128 + 32 * n + 16 * h);
  return raw;
}

__device__ __forceinline__ void DecodeQ6K32(const RawQ6K32& raw, int t,
                                            float (&w)[32]) {
  const int r = t & 1;
  const auto* ql_a = reinterpret_cast<const std::uint8_t*>(&raw.a);
  const auto* ql_b = reinterpret_cast<const std::uint8_t*>(&raw.b);
  const auto* qh = reinterpret_cast<const std::uint8_t*>(&raw.h);
  const float s0 = raw.d * static_cast<float>(raw.s0);
  const float s1 = raw.d * static_cast<float>(raw.s1);
  Dequant16(ql_a, 4 * r, qh, 4 * r, 3, s0, -32.0F * s0, w);
  Dequant16(ql_b, 4 * r, qh, 4 * r + 2, 3, s1, -32.0F * s1, w + 16);
}

__device__ __forceinline__ void DecodeQ6K32(const std::uint8_t* block, int t,
                                            float (&w)[32]) {
  DecodeQ6K32(LoadQ6K32(block, t), t, w);
}

__device__ __forceinline__ int OffsetQ6K32(int t) {
  return 128 * (t >> 2) + 16 * ((t >> 1) & 1) + 64 * (t & 1);
}

/// Q8_0 block (34 bytes, 2-byte aligned inside word-aligned rows): values
/// d * q. `odd` says the block starts two bytes past a word boundary; the
/// nine enclosing words are loaded and the payload selected with byte
/// alignment.
__device__ __forceinline__ void DecodeQ8_0(const std::uint8_t* block, bool odd,
                                           float (&w)[32]) {
  const auto* words =
      reinterpret_cast<const std::uint32_t*>(block - (odd ? 2 : 0));
  std::uint32_t r[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    r[i] = words[i];
  }
  const float d = HalfBits(odd ? r[0] >> 16 : r[0]);
  std::uint32_t qs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qs[i] = odd ? r[i + 1] : __builtin_amdgcn_alignbyte(r[i + 1], r[i], 2);
  }
  const auto* q = reinterpret_cast<const std::int8_t*>(qs);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    w[i] = d * static_cast<float>(q[i]);
  }
}

/// Q5_1 block (24 bytes, word aligned): d, m, 32 fifth bits, 16 nibble
/// bytes; value i is d * q + m, low nibbles first (fifth bits 0-15), high
/// nibbles second (bits 16-31).
__device__ __forceinline__ void DecodeQ5_1(const std::uint8_t* block,
                                           float (&w)[32]) {
  const auto* words = reinterpret_cast<const std::uint32_t*>(block);
  const std::uint32_t dm = words[0];
  const std::uint32_t qh = words[1];
  std::uint32_t qs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qs[i] = words[2 + i];
  }
  const float d = HalfBits(dm);
  const float m = HalfBits(dm >> 16);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // As DecodeQ5_0: four fifth bits to bit 4 of the code bytes at once.
    const std::uint32_t lo_bits =
        (((qh >> (4 * i)) & 15U) * 0x00204081U & 0x01010101U) << 4;
    const std::uint32_t hi_bits =
        (((qh >> (16 + 4 * i)) & 15U) * 0x00204081U & 0x01010101U) << 4;
    const std::uint32_t lo = (qs[i] & 0x0F0F0F0FU) | lo_bits;
    const std::uint32_t hi = ((qs[i] >> 4) & 0x0F0F0F0FU) | hi_bits;
    DequantWord(lo, d, m, w + 4 * i);
    DequantWord(hi, d, m, w + 16 + 4 * i);
  }
}

/// Q8_0 task t of a 256-value group (eight 34-byte blocks; the group is word
/// aligned, odd blocks start mid-word): block t, ggml's d * q, one FMA chain.
__device__ __forceinline__ float TaskQ80(const std::uint8_t* group, int t,
                                         const float* x, float acc) {
  float w[32];
  DecodeQ8_0(group + 34 * t, (t & 1) != 0, w);
  return Accumulate<32>(acc, w, x + 32 * t);
}

/// Q4_0 block (18 bytes, 2-byte aligned inside word-aligned rows): values
/// 0-15 from the low nibbles, 16-31 from the high, as d q - 8 d (exactly
/// ggml's (q - 8) d after the one rounding). `odd` as in DecodeQ8_0: the five
/// enclosing words are loaded and the payload selected with byte alignment.
__device__ __forceinline__ void DecodeQ4_0(const std::uint8_t* block, bool odd,
                                           float (&w)[32]) {
  const auto* words =
      reinterpret_cast<const std::uint32_t*>(block - (odd ? 2 : 0));
  std::uint32_t r[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    r[i] = words[i];
  }
  const float d = HalfBits(odd ? r[0] >> 16 : r[0]);
  std::uint32_t qs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qs[i] = odd ? r[i + 1] : __builtin_amdgcn_alignbyte(r[i + 1], r[i], 2);
  }
  const auto* q = reinterpret_cast<const std::uint8_t*>(qs);
  Dequant16(q, 0, nullptr, 0, 0, d, -8.0F * d, w);
  Dequant16(q, 4, nullptr, 0, 0, d, -8.0F * d, w + 16);
}

/// Q5_0 block (22 bytes: d, 32 fifth bits, 16 nibble bytes; 2-byte aligned
/// inside word-aligned rows): Q5_1's value order, as d q - 16 d (exactly
/// ggml's (q - 16) d after the one rounding). `odd` as in DecodeQ8_0.
__device__ __forceinline__ void DecodeQ5_0(const std::uint8_t* block, bool odd,
                                           float (&w)[32]) {
  const auto* words =
      reinterpret_cast<const std::uint32_t*>(block - (odd ? 2 : 0));
  std::uint32_t r[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    r[i] = words[i];
  }
  const float d = HalfBits(odd ? r[0] >> 16 : r[0]);
  const std::uint32_t qh =
      odd ? r[1] : __builtin_amdgcn_alignbyte(r[1], r[0], 2);
  std::uint32_t qs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qs[i] = odd ? r[i + 2] : __builtin_amdgcn_alignbyte(r[i + 2], r[i + 1], 2);
  }
  const float offset = -16.0F * d;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Fifth bits 4 i .. 4 i + 3 (16 further for the high nibbles) to bit 4
    // of the four code bytes: one multiply spreads four bits to byte LSBs.
    const std::uint32_t lo_bits =
        (((qh >> (4 * i)) & 15U) * 0x00204081U & 0x01010101U) << 4;
    const std::uint32_t hi_bits =
        (((qh >> (16 + 4 * i)) & 15U) * 0x00204081U & 0x01010101U) << 4;
    const std::uint32_t lo = (qs[i] & 0x0F0F0F0FU) | lo_bits;
    const std::uint32_t hi = ((qs[i] >> 4) & 0x0F0F0F0FU) | hi_bits;
    DequantWord(lo, d, offset, w + 4 * i);
    DequantWord(hi, d, offset, w + 16 + 4 * i);
  }
}

// Q4_0: eight 32-value blocks form a 256-value, 144-byte group, and task t
// is block t: values 32 t + i (low nibbles) and 32 t + 16 + i (high) with
// (q - 8) d = d q - 8 d. Blocks are 18 bytes, so only every other block is
// word aligned (DecodeQ4_0).
__device__ __forceinline__ float TaskQ40(const std::uint8_t* group, int t,
                                         const float* x, float acc) {
  float w[32];
  DecodeQ4_0(group + 18 * t, (t & 1) != 0, w);
  const float* xv = x + 32 * t;
  acc = Accumulate<16>(acc, w, xv);
  return Accumulate<16>(acc, w + 16, xv + 16);
}

}  // namespace ds41_gemv_tasks

#endif  // DS41_GEMV_TASKS_HPP_
