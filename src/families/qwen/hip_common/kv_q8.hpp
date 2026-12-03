// Device side of the Q8_0 K/V rows laid out by kv_row.hpp: the writers'
// 32-value block quantizer and the readers' dequantization into the fp16
// registers the f16 path loads.
//
// A stored value is (float)q * (float)d with q the round-to-nearest quotient
// by the *stored* fp16 scale d. Every writer therefore stores the bytes every
// other writer would store, and every reader sees the fp16 product: q and d
// are exact in fp16, so the fp16 multiply is the correctly rounded value of
// the product, which is what an fp16 cache row would hold. Readers then run
// the f16 path's contractions, softmax steps and value updates unchanged.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/hip_common/kv_row.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gufo::hip {

// A block's fp16 scale of its amax, and one value's quant of a scale. An
// all-zero (or underflowing) amax stores d == 0 and rounds every value of the
// block to zero; a non-finite amax stores d == 0 too, so the row dequantizes
// to zero instead of turning every value of the block into +-0 * inf = NaN.
__device__ __forceinline__ __half Q8Scale(float amax) {
  if (__builtin_isnan(amax) || __builtin_isinf(amax))
    return __float2half(0.0F);
  // amax/127 overflows fp16 above amax ~8.32e6; the clamp keeps the scale
  // finite. It also keeps the quotient an f32 value: without a consumer the
  // compiler contracts the divide into the half conversion (two roundings),
  // which moves a block's stored scale by up to one ulp.
  return __float2half(fminf(65504.0F, amax / 127.0F));
}
__device__ __forceinline__ int Q8Quant(float x, float d) {
  if (!(d > 0.0F) || __builtin_isinf(d))  // an all-zero or non-finite block
    return 0;
  const float r = x / d;
  if (__builtin_isnan(r) || __builtin_isinf(r))  // a non-finite value
    return 0;
  // Clamp before the cast: the conversion of an out-of-range float is UB, and
  // gfx1151's v_cvt_i32_f32 would map it to the negative end.
  return static_cast<int>(roundf(fminf(127.0F, fmaxf(-127.0F, r))));
}

// Two int8 of `q` as two halves, times their block's stored scale: 1024 +
// (q + 128) is the f16 bit pattern of q + 1152, so a packed subtract and
// multiply are the rounding of (float)q * (float)d.
__device__ __forceinline__ std::uint32_t Q8Pair(std::uint32_t q, __half d) {
  const std::uint32_t u = q ^ 0x80808080U;
  const std::uint32_t w = 0x64006400U + (u & 0xFFU) + ((u & 0xFF00U) << 8);
  const __half2 h = __builtin_bit_cast(__half2, w);
  const __half2 z = __float2half2_rn(1152.0F);
  const __half2 r = __hmul2(__hsub2(h, z), __half2half2(d));
  return __builtin_bit_cast(std::uint32_t, r);
}

// Four int8 as the four fp16 values the f16 path loads as one uint2.
__device__ __forceinline__ uint2 Q8Quad(std::uint32_t q, __half d) {
  return make_uint2(Q8Pair(q, d), Q8Pair(q >> 16, d));
}

// Four fp16 values as the float4 the f16 loaders build.
__device__ __forceinline__ float4 Q8QuadFloat4(uint2 quad) {
  const float2 lower = __half22float2(__builtin_bit_cast(__half2, quad.x));
  const float2 upper = __half22float2(__builtin_bit_cast(__half2, quad.y));
  return make_float4(lower.x, lower.y, upper.x, upper.y);
}

// Byte base of Q8_0 row `row` of a cache plane whose rows are `width` values.
__device__ __forceinline__ std::uint8_t* Q8RowBase(void* base,
                                                   std::size_t row,
                                                   std::size_t width) {
  return static_cast<std::uint8_t*>(base) +
         row * KvRowBytes(QwenKvCacheStorage::kQ8_0, width);
}
__device__ __forceinline__ const std::uint8_t* Q8RowBase(const void* base,
                                                         std::size_t row,
                                                         std::size_t width) {
  return static_cast<const std::uint8_t*>(base) +
         row * KvRowBytes(QwenKvCacheStorage::kQ8_0, width);
}

// One token's slice of one KV head of a Q8_0 row. `element` is a byte offset
// into the quants, which is also the value's offset inside the head, and
// every quad and octet stays inside one 32-value block (and therefore inside
// one scale) by construction.
struct Q8HeadRow {
  const std::uint8_t* quants;
  const __half* scales;

  __device__ __forceinline__ static Q8HeadRow Of(const void* base,
                                                 std::size_t row,
                                                 std::size_t width,
                                                 std::size_t head,
                                                 std::size_t head_dim) {
    const auto* bytes = Q8RowBase(base, row, width);
    return {bytes + KvQ8HeadQuantOffset(width, head, head_dim),
            reinterpret_cast<const __half*>(bytes +
                                            KvQ8ScaleOffset(head, head_dim))};
  }
  // The two fp16 values at `element` (2-aligned), as one half2.
  __device__ __forceinline__ std::uint32_t Load2(std::size_t element) const {
    return Q8Pair(*reinterpret_cast<const std::uint16_t*>(quants + element),
                  scales[element / kKvQ8Block]);
  }
  // The four fp16 values at `element` (4-aligned), as two half2.
  __device__ __forceinline__ uint2 Load4(std::size_t element) const {
    return Q8Quad(*reinterpret_cast<const std::uint32_t*>(quants + element),
                  scales[element / kKvQ8Block]);
  }
  // The eight fp16 values at `element` (8-aligned), as four half2.
  __device__ __forceinline__ uint4 Load8(std::size_t element) const {
    const uint2 q = *reinterpret_cast<const uint2*>(quants + element);
    const __half d = scales[element / kKvQ8Block];
    const uint2 low = Q8Quad(q.x, d), high = Q8Quad(q.y, d);
    return make_uint4(low.x, low.y, high.x, high.y);
  }
  // The value at `element` as a float, rounded through fp16 like Load2/4/8.
  __device__ __forceinline__ float Value(std::size_t element) const {
    const auto quant = static_cast<std::int8_t>(quants[element]);
    return __half2float(
        __hmul(__float2half(static_cast<float>(quant)),
               scales[element / kKvQ8Block]));
  }
};

// The persistent row of one KV head and token as the split-K heads read it:
// fp16 halves, or a Q8_0 row dequantized on access.
template<bool Q8>
struct KvRow;

template<>
struct KvRow<false> {
  const __half* halves;
  __device__ __forceinline__ KvRow(const __half* pointer) : halves(pointer) {}
  // The two half2 the f16 path loads at `element` (4-aligned).
  __device__ __forceinline__ uint2 Quad(std::size_t element) const {
    return *reinterpret_cast<const uint2*>(halves + element);
  }
};

template<>
struct KvRow<true> {
  Q8HeadRow q8;
  __device__ __forceinline__ KvRow(Q8HeadRow row) : q8(row) {}
  __device__ __forceinline__ uint2 Quad(std::size_t element) const {
    return q8.Load4(element);
  }
};

// Writes Q8_0 block `block` of head `head` of `row`: the warp's 32 lanes pass
// the block's values, so its amax is one warp reduction, lane 0 stores the
// scale and every lane rounds against that stored fp16 scale.
__device__ __forceinline__ void Q8StoreBlock(std::uint8_t* row,
                                             std::size_t width,
                                             std::size_t head,
                                             std::size_t head_dim,
                                             std::uint32_t block,
                                             std::uint32_t lane, float x) {
  float amax = fabsf(x);
#pragma unroll
  for (int mask = 16; mask > 0; mask /= 2) {
    amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
  }
  const __half d = Q8Scale(amax);
  if (lane == 0) {
    *reinterpret_cast<__half*>(row + KvQ8ScaleOffset(head, head_dim) +
                               2 * block) = d;
  }
  row[KvQ8HeadQuantOffset(width, head, head_dim) + block * kKvQ8Block + lane] =
      static_cast<std::uint8_t>(
          static_cast<std::int8_t>(Q8Quant(x, __half2float(d))));
}

// Writes every block of head `head` from `values`, the head's `head_dim`
// values in order (shared or global): warp w writes block w.
__device__ __forceinline__ void Q8StoreHead(std::uint8_t* row,
                                            const float* values,
                                            std::size_t width,
                                            std::size_t head,
                                            std::size_t head_dim) {
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t warps = blockDim.x / 32;
  const std::uint32_t blocks = head_dim / kKvQ8Block;
  for (std::uint32_t block = threadIdx.x / 32; block < blocks; block += warps) {
    Q8StoreBlock(row, width, head, head_dim, block, lane,
                 values[block * kKvQ8Block + lane]);
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
