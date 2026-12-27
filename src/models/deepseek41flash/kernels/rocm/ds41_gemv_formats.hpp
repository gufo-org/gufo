// The weight formats the decode GEMVs read (ds41_gemv.hip.cpp) and the output
// head's screened rows (ds41_head_screen.hip.cpp), eight tasks of 32 values
// per 256-value super-block.
#ifndef DS41_GEMV_FORMATS_HPP_
#define DS41_GEMV_FORMATS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_gemv_tasks.hpp"

namespace {

using namespace ds41_gemv_tasks;

template<int N>
__device__ __forceinline__ void Accumulate4(float* acc, const float* w,
                                            const float* x0, const float* x1,
                                            const float* x2, const float* x3) {
  float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
#pragma unroll
  for (int i = 0; i < N; i += 4) {
    const float4 f0 = *reinterpret_cast<const float4*>(x0 + i);
    const float4 f1 = *reinterpret_cast<const float4*>(x1 + i);
    const float4 f2 = *reinterpret_cast<const float4*>(x2 + i);
    const float4 f3 = *reinterpret_cast<const float4*>(x3 + i);
    const float w0 = w[i];
    const float w1 = w[i + 1];
    const float w2 = w[i + 2];
    const float w3 = w[i + 3];
    a0 = __builtin_fmaf(w0, f0.x, a0);
    a1 = __builtin_fmaf(w0, f1.x, a1);
    a2 = __builtin_fmaf(w0, f2.x, a2);
    a3 = __builtin_fmaf(w0, f3.x, a3);
    a0 = __builtin_fmaf(w1, f0.y, a0);
    a1 = __builtin_fmaf(w1, f1.y, a1);
    a2 = __builtin_fmaf(w1, f2.y, a2);
    a3 = __builtin_fmaf(w1, f3.y, a3);
    a0 = __builtin_fmaf(w2, f0.z, a0);
    a1 = __builtin_fmaf(w2, f1.z, a1);
    a2 = __builtin_fmaf(w2, f2.z, a2);
    a3 = __builtin_fmaf(w2, f3.z, a3);
    a0 = __builtin_fmaf(w3, f0.w, a0);
    a1 = __builtin_fmaf(w3, f1.w, a1);
    a2 = __builtin_fmaf(w3, f2.w, a2);
    a3 = __builtin_fmaf(w3, f3.w, a3);
  }
  acc[0] = a0;
  acc[1] = a1;
  acc[2] = a2;
  acc[3] = a3;
}

template<int kType>
struct Format;
template<>
struct Format<13> {  // Q5_K
  static constexpr int kBlockBytes = 176;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<true>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    Decode(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
  static __device__ __forceinline__ void Dot4(float* acc, const float (&w)[32],
                                              int t, const float* x0,
                                              uint64_t x_stride) {
    const int off = OffsetQ45K(t);
    const float* p0 = x0 + off;
    const float* p1 = p0 + x_stride;
    const float* p2 = p1 + x_stride;
    const float* p3 = p2 + x_stride;
    Accumulate4<16>(acc, w, p0, p1, p2, p3);
    Accumulate4<16>(acc, w + 16, p0 + 32, p1 + 32, p2 + 32, p3 + 32);
  }
};
template<>
struct Format<12> {  // Q4_K (DSpark drafter projections)
  static constexpr int kBlockBytes = 144;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<false>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    Decode(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
  static __device__ __forceinline__ void Dot4(float* acc, const float (&w)[32],
                                              int t, const float* x0,
                                              uint64_t x_stride) {
    const int off = OffsetQ45K(t);
    const float* p0 = x0 + off;
    const float* p1 = p0 + x_stride;
    const float* p2 = p1 + x_stride;
    const float* p3 = p2 + x_stride;
    Accumulate4<16>(acc, w, p0, p1, p2, p3);
    Accumulate4<16>(acc, w + 16, p0 + 32, p1 + 32, p2 + 32, p3 + 32);
  }
};
template<>
struct Format<14> {  // Q6_K (Unsloth's dense projections)
  static constexpr int kBlockBytes = 210;
  static constexpr int kTasks = 8;
  using SplitRaw = RawQ6K32;
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    return LoadQ6K32(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& r, int t,
                                                     float (&w)[32]) {
    DecodeQ6K32(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ6K32(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    const float* xv = x + OffsetQ6K32(t);
    acc = Accumulate<16>(acc, w, xv);
    return Accumulate<16>(acc, w + 16, xv + 32);
  }
  static __device__ __forceinline__ void Dot4(float* acc, const float (&w)[32],
                                              int t, const float* x0,
                                              uint64_t x_stride) {
    const int off = OffsetQ6K32(t);
    const float* p0 = x0 + off;
    const float* p1 = p0 + x_stride;
    const float* p2 = p1 + x_stride;
    const float* p3 = p2 + x_stride;
    Accumulate4<16>(acc, w, p0, p1, p2, p3);
    Accumulate4<16>(acc, w + 16, p0 + 32, p1 + 32, p2 + 32, p3 + 32);
  }
};
struct RawQ8_0 {
  uint32_t r[9];
};
template<>
struct Format<8> {  // Q8_0, eight 34-byte blocks per 256 values
  static constexpr int kBlockBytes = 272;
  static constexpr int kTasks = 8;
  /* The split kernel's register ring: the nine words around block t, decoded
   * as DecodeQ8_0 does. */
  struct SplitRaw : RawQ8_0 {};
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    const auto* words =
        reinterpret_cast<const uint32_t*>(b + 34 * t - (t & 1 ? 2 : 0));
    return Words(*reinterpret_cast<const uint4*>(words),
                 *reinterpret_cast<const uint4*>(words + 4), words[8]);
  }
  /* The same words of the block at byte `at` of `w`. */
  static __device__ __forceinline__ SplitRaw LoadSplit(const OnceRead& w,
                                                       uint32_t at, int t) {
    at += 34 * t - (t & 1 ? 2 : 0);
    return Words(w.Words4(at), w.Words4(at + 16), w.Word(at + 32));
  }
  static __device__ __forceinline__ SplitRaw Words(uint4 v0, uint4 v1,
                                                   uint32_t last) {
    SplitRaw r;
    r.r[0] = v0.x;
    r.r[1] = v0.y;
    r.r[2] = v0.z;
    r.r[3] = v0.w;
    r.r[4] = v1.x;
    r.r[5] = v1.y;
    r.r[6] = v1.z;
    r.r[7] = v1.w;
    r.r[8] = last;
    return r;
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& raw, int t,
                                                     float (&w)[32]) {
    const bool odd = (t & 1) != 0;
    const float d = HalfBits(odd ? raw.r[0] >> 16 : raw.r[0]);
    uint32_t qs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      qs[i] = odd ? raw.r[i + 1]
                  : __builtin_amdgcn_alignbyte(raw.r[i + 1], raw.r[i], 2);
    const auto* q = reinterpret_cast<const int8_t*>(qs);
#pragma unroll
    for (int i = 0; i < 32; ++i)
      w[i] = d * static_cast<float>(q[i]);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ8_0(b + 34 * t, (t & 1) != 0, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return Accumulate<32>(acc, w, x + 32 * t);
  }
  static __device__ __forceinline__ void Dot4(float* acc, const float (&w)[32],
                                              int t, const float* x0,
                                              uint64_t x_stride) {
    const float* p0 = x0 + 32 * t;
    const float* p1 = p0 + x_stride;
    const float* p2 = p1 + x_stride;
    const float* p3 = p2 + x_stride;
    Accumulate4<32>(acc, w, p0, p1, p2, p3);
  }
};

}  // namespace

#endif  // DS41_GEMV_FORMATS_HPP_
