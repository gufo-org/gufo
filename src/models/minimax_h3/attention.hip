#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/wmma.hip.hpp"

namespace gufo::minimax_h3::dit_ops {
namespace {
// Two weights rounded to BF16 (ties away from zero), the first in the low half.
__device__ __forceinline__ unsigned PackWeights(float low, float high) {
  return __builtin_amdgcn_perm(__float_as_uint(high) + 0x8000U,
                               __float_as_uint(low) + 0x8000U, 0x07060302U);
}

// Adds two packed weights to a sum.
__device__ __forceinline__ float AddWeights(float sum, unsigned weights) {
  using Pair = __attribute__((ext_vector_type(2))) __bf16;
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Pair, weights),
                                         __builtin_bit_cast(Pair, 0x3f803f80U),
                                         sum, false);
}

// A work group is eight waves of sixteen queries. A wave streams the fragments
// of the keys, then those of the values, of one tile of kTile rows after
// another through a ring of registers, loading kAhead products ahead. The waves
// share nothing, but start every tile together to read it while it is cached.
//
// A key weighs 2^(score - base), rounded to BF16, and the output is the sum of
// the weighted values over the sum of the same rounded weights. The base stays
// until the weights would add up to 2^64: then it becomes the largest score of
// the tile, and what was summed so far is scaled down.
__global__ __launch_bounds__(256) void Attention(const std::uint16_t* query,
                                                 const std::uint16_t* key,
                                                 const std::uint16_t* value,
                                                 std::uint16_t* output,
                                                 int rows) {
  constexpr int kTile = 32, kAhead = 8, kKeys = kTile / 16, kPart = 8 * kKeys;
  int lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int first =
      blockIdx.x * 128 + __builtin_amdgcn_readfirstlane(threadIdx.x / 32) * 16;
  if (first >= rows)
    return;
  const std::size_t head = blockIdx.y, padded = PaddedRows(rows);
  const int tiles = (rows + kTile - 1) / kTile;
  Bytes queries = (Bytes)(query + (head * padded + first) * 128);
  Bytes keys = (Bytes)(key + head * padded * 128);
  Bytes values = (Bytes)(value + head * padded * 128);
  unsigned offset = slot * 16;
  // Rows 0, 8, 1, 9, ... of a fragment, so that the lanes of a product hold
  // eight contiguous keys or channels.
  unsigned swizzled = (((slot & 1) << 3) | (slot >> 1)) * 16;
  Accumulator result[8]{};
  // The first tile always sets the base.
  float sum = NAN, minus_base = 0;
  Fragment ring[kAhead], q[8];
  Bytes next = keys;
  int left = tiles;
  const auto load = [&](int i) {
    Barrier();
    i %= 2 * kPart;
    if (i == 0) {
      next = keys;
      // The last tile reloads itself.
      if (--left > 0)
        keys += kTile * 256;
    }
    if (i == kPart) {
      next = values;
      values += kTile * 256;
    }
    if (i % 4 == 0)
      OpaqueScalar(next);
    OpaqueVector(swizzled);
    ring[i % kAhead] = LoadFragment(next + i % 4 * kFragmentBytes, swizzled);
    if (i % 4 == 3)
      next += 4 * kFragmentBytes;
    Barrier();
  };
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    Barrier();
    OpaqueVector(offset);
    q[d] = LoadFragment(queries + d * kFragmentBytes, offset);
    Barrier();
  }
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    load(i);
  for (int tile = 0; tile < tiles; ++tile) {
    __builtin_amdgcn_s_barrier();
    // The scores accumulate on top of -base.
    Accumulator scores[kKeys];
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        scores[h][i] = minus_base;
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int i = h * 8 + d;
        scores[h] = Product(ring[i % kAhead], q[d], scores[h]);
        load(i + kAhead);
      }
    if ((tile + 1) * kTile > rows) {
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (tile * kTile + h * 16 + half * 8 + i >= rows)
            scores[h][i] = -INFINITY;
    }
    // Every lane adds up the weights of its own keys.
    Fragment weights[kKeys];
    float next_sum;
    const auto weigh = [&](auto weight) {
      next_sum = sum;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          weights[h][i] = PackWeights(weight(scores[h][2 * i]),
                                      weight(scores[h][2 * i + 1]));
          next_sum = AddWeights(next_sum, weights[h][i]);
        }
    };
    const auto too_large = [](float x) { return !(x < 0x1p64F); };
    weigh([](float score) { return __builtin_amdgcn_exp2f(score); });
    // The other half of the wave holds the other keys of the same queries. All
    // lanes take part in Exchange, whatever their own sum.
    if (__builtin_amdgcn_ballot_w32(too_large(next_sum)) != 0) {
      const bool other = too_large(Exchange(next_sum));
      if (too_large(next_sum) || other) {
        float maximum = -INFINITY;
#pragma unroll
        for (int h = 0; h < kKeys; ++h)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            maximum = fmaxf(maximum, scores[h][i]);
        // Only the first tile, which has nothing to scale, lowers the base.
        const float change = -fmaxf(maximum, Exchange(maximum));
        const float correction = __builtin_amdgcn_exp2f(fminf(change, 0.0F));
        sum = fmaxf(sum * correction, 0.0F);
#pragma unroll
        for (int d = 0; d < 8; ++d)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            result[d][i] *= correction;
#pragma unroll
        for (int d = 0; d < 8; ++d)
          OpaqueVector(result[d]);  // Scaled in place.
        minus_base += change;
        weigh([&](float score) {
          return __builtin_amdgcn_exp2f(score + change);
        });
      }
    }
    sum = next_sum;
    // The halves of the values are ordered like these: own weights first.
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        weights[h][4 + i] = Exchange(weights[h][i]);
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int i = kPart + h * 8 + d;
        result[d] = Product(ring[i % kAhead], weights[h], result[d]);
        load(i + kAhead);
      }
  }
  // Hidden, so that nothing derived from it occupies registers in the loop.
  OpaqueVector(lane);
  const float reciprocal = 1.0F / (sum + Exchange(sum));
  // [head * 8 + d][row / 16] fragments of [row % 16][channel % 16].
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const auto pair = [&](int i) {
      return PackBf16(result[d][i] * reciprocal, result[d][i + 1] * reciprocal);
    };
    const uint4 run{pair(0), pair(2), pair(4), pair(6)};
    if (first + lane % 16 < rows)
      *reinterpret_cast<uint4*>(output +
                                ((head * 8 + d) * padded + first) * 16 +
                                lane / 16 * 128 + lane % 16 * 8) = run;
  }
}
}  // namespace

void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream) {
  Attention<<<dim3((rows + 127) / 128, heads), 256, 0, stream>>>(
      query, key, value, output, rows);
}

}  // namespace gufo::minimax_h3::dit_ops
