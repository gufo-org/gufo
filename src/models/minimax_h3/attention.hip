#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/wmma.hip.hpp"

namespace gufo::minimax_h3::dit_ops {
namespace {
using Half = __attribute__((ext_vector_type(4))) unsigned;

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

// What a wave tells its partner: the weights of its queries, and how far their
// softmax base moved. Equal strides let the lanes address both alike.
struct Mailbox {
  uint4 weights[2][32];
  struct alignas(16) {
    float value;
  } change[32];
};

// A work group is four pairs of waves. Each wave scores sixteen queries, but a
// pair splits the channels of the values of its 32 queries, so that every
// fragment of the values takes part in two products. The waves stream the
// fragments of the keys, then those of the values, of one tile of kTile rows
// after another through a ring of registers, loading kAhead products ahead. The
// exchange of the weights keeps a group reading the same tile while it is
// cached.
//
// A key weighs 2^(score - base), rounded to BF16, and the output is the sum of
// the weighted values over the sum of the same rounded weights. The base stays
// until the weights would add up to 2^64: then it becomes the largest score of
// the tile, and what was summed so far is scaled down.
//
// Causal attention ends with the group's own queries, whose tiles it masks.
// Every kGroup heads of queries share one of keys and values. The keys of the
// DiT include kKeyScale; those of the Qwen towers, which are more sensitive to
// a second rounding, do not, and their kWidth channels a head set the scale of
// the exponent.
template<bool kCausal, int kGroup, int kWidth = 0>
__global__ __launch_bounds__(256) void Attention(const std::uint16_t* query,
                                                 const std::uint16_t* key,
                                                 const std::uint16_t* value,
                                                 std::uint16_t* output,
                                                 int rows) {
  constexpr int kTile = 32, kAhead = 8, kKeys = kTile / 16;
  constexpr int kChannels = 4;  // Fragments of a wave's half of the values.
  const auto power = [](float score) {
    static_assert(kWidth == 0 || kWidth == 72 || kWidth == 128);
    if constexpr (kWidth != 0)
      score *= kWidth == 128 ? kKeyScale : kKeyScale * 4.0F / 3.0F;
    return __builtin_amdgcn_exp2f(score);
  };
  constexpr int kScoreLoads = 2 * kChannels * kKeys;
  constexpr int kLoads = kScoreLoads + kChannels * kKeys;
  constexpr int kHalfBytes = kChannels * kFragmentBytes;
  // Registers of the matrix operands: every product takes its keys or values,
  // its queries or weights, and its sums from three different banks. The
  // weights take the place of the scores.
  constexpr int kRing = 0, kQueries = kRing + kAhead * 8 + 1;
  constexpr int kResults = kQueries + 2 * kChannels * 8 + 1;
  constexpr int kBase = kResults + 2 * kChannels * 8;
  constexpr int kScores = kBase + 8;
  constexpr int kTheirWeights = kScores + 3;
  constexpr int kOwnWeights = kTheirWeights + kKeys * 8;
  // Tiles take turns: a wave writes a mailbox again only after a barrier that
  // its partner reaches when it has read it.
  __shared__ Mailbox mailboxes[2][8];
  int lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int side = wave % 2;
  const int pair = blockIdx.x * 128 + wave / 2 * 32;
  if (pair >= rows)
    return;
  // The wave's own queries come first, those of its partner second.
  const int first[2] = {pair + side * 16, pair + (1 - side) * 16};
  const std::size_t head = blockIdx.y, padded = PaddedRows(rows);
  constexpr int kGroupTiles = 128 / kTile;
  int tiles = (rows + kTile - 1) / kTile;
  if constexpr (kCausal)
    tiles = min(tiles, static_cast<int>(blockIdx.x + 1) * kGroupTiles);
  Bytes queries = (Bytes)(query + (head * padded + first[0]) * 128);
  const std::size_t shared = head / kGroup;
  Bytes keys = (Bytes)(key + shared * padded * 128);
  Bytes values = (Bytes)(value + shared * padded * 128) + side * kHalfBytes;
  unsigned offset = slot * 16;
  // Rows 0, 8, 1, 9, ... of a fragment, so that the lanes of a product hold
  // eight contiguous keys or channels.
  unsigned swizzled = (((slot & 1) << 3) | (slot >> 1)) * 16;
  Accumulator result[2][kChannels]{};
  // The first tile always sets the base.
  float sum = NAN;
  // Eight copies, so that the scores start on top of them without a move.
  Accumulator minus_base{};
  OpaqueVector(minus_base);
  Fragment ring[kAhead], q[2 * kChannels];
  Bytes next = keys;
  int left = tiles;
  const auto load = [&](int i) {
    Barrier();
    i %= kLoads;
    if (i == 0) {
      next = keys;
      // The last tile reloads itself.
      if (--left > 0)
        keys += kTile * 256;
    }
    if (i == kScoreLoads) {
      next = values;
      values += kTile * 256;
    }
    if (i % kChannels == 0)
      OpaqueScalar(next);
    OpaqueVector(swizzled);
    ring[i % kAhead] =
        LoadFragment(next + i % kChannels * kFragmentBytes, swizzled);
    // Skip the partner's half of the values.
    if (i % kChannels == kChannels - 1)
      next += i < kScoreLoads ? kHalfBytes : 2 * kHalfBytes;
    Barrier();
  };
#pragma unroll
  for (int d = 0; d < 2 * kChannels; ++d) {
    Barrier();
    OpaqueVector(offset);
    q[d] = LoadFragment(queries + d * kFragmentBytes, offset);
    Barrier();
  }
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    load(i);
  for (int tile = 0; tile < tiles; ++tile) {
    // The scores accumulate on top of -base.
    Accumulator scores[kKeys];
    Repeat<kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / 8, d = i % 8, r = i % kAhead;
      if constexpr (d == 0)
        PinnedProduct<kRing + r * 8, kQueries, kBase, kScores + h * 8>(
            ring[r], q[0], minus_base, scores[h]);
      else
        PinnedProduct<kRing + r * 8, kQueries + d * 8, kScores + h * 8>(
            ring[r], q[d], scores[h]);
      load(i + kAhead);
    });
    SetPriority<3>();
    if (kCausal ? tile + kGroupTiles >= tiles : (tile + 1) * kTile > rows) {
      const int end = kCausal ? first[0] + slot + 1 : rows;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (tile * kTile + h * 16 + half * 8 + i >= end)
            scores[h][i] = -INFINITY;
    }
    // Every lane adds up the weights of its own keys.
    Fragment weights[2][kKeys];
    float next_sum, change = 0;
    const auto weigh = [&](auto weight) {
      next_sum = sum;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          weights[0][h][i] = PackWeights(weight(scores[h][2 * i]),
                                         weight(scores[h][2 * i + 1]));
          next_sum = AddWeights(next_sum, weights[0][h][i]);
        }
    };
    const auto too_large = [](float x) { return !(x < 0x1p64F); };
    // Only the first tile, which has nothing to scale, lowers the base.
    const auto correction = [&](float moved) {
      return power(fminf(moved, 0.0F));
    };
    const auto rescale = [&](Accumulator* sums, float moved) {
      if (__builtin_amdgcn_ballot_w32(moved != 0) == 0)
        return;
      const float scale = correction(moved);
#pragma unroll
      for (int d = 0; d < kChannels; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sums[d][i] *= scale;
        OpaqueVector(sums[d]);  // Scaled in place.
      }
    };
    weigh(power);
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
        change = -fmaxf(maximum, Exchange(maximum));
        sum = fmaxf(sum * correction(change), 0.0F);
        minus_base += change;
        OpaqueVector(minus_base);
        weigh([&](float score) { return power(score + change); });
      }
    }
    sum = next_sum;
    Mailbox* const mine = &mailboxes[tile % 2][wave];
    const Mailbox* const theirs = &mailboxes[tile % 2][wave ^ 1];
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
      mine->weights[h][lane] = {weights[0][h][0], weights[0][h][1],
                                weights[0][h][2], weights[0][h][3]};
    mine->change[lane].value = change;
    SetPriority<0>();
    LaneBarrier();
    // The halves of the values are ordered like these: own weights first.
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 own = mine->weights[h][lane ^ 16];
      weights[0][h].s4567 = Half{own.x, own.y, own.z, own.w};
    }
    rescale(result[0], change);
    // The products that need nothing from the partner give it time to arrive.
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kOwnWeights + h * 8, kResults + d * 8>(
          ring[i], weights[0][h], result[0][d]);
    });
    SetPriority<3>();
    LocalBarrier();
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 low = theirs->weights[h][lane];
      const uint4 high = theirs->weights[h][lane ^ 16];
      weights[1][h] = {low.x,  low.y,  low.z,  low.w,
                       high.x, high.y, high.z, high.w};
    }
    rescale(result[1], theirs->change[lane].value);
    SetPriority<0>();
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kTheirWeights + h * 8,
                    kResults + (kChannels + d) * 8>(ring[i], weights[1][h],
                                                    result[1][d]);
      load(kScoreLoads + i + kAhead);
    });
  }
  // Hidden, so that nothing derived from it occupies registers in the loop.
  OpaqueVector(lane);
  float reciprocal[2] = {1.0F / (sum + Exchange(sum)), 0};
  LocalBarrier();
  mailboxes[0][wave].change[lane].value = reciprocal[0];
  LocalBarrier();
  reciprocal[1] = mailboxes[0][wave ^ 1].change[lane].value;
  // [head * 8 + channel / 16][row / 16] fragments of [row % 16][channel % 16].
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int d = 0; d < kChannels; ++d) {
      const auto packed = [&](int i) {
        return PackBf16(result[u][d][i] * reciprocal[u],
                        result[u][d][i + 1] * reciprocal[u]);
      };
      const uint4 run{packed(0), packed(2), packed(4), packed(6)};
      if (first[u] + lane % 16 < rows)
        *reinterpret_cast<uint4*>(
            output +
            ((head * 8 + side * kChannels + d) * padded + first[u]) * 16 +
            lane / 16 * 128 + lane % 16 * 8) = run;
    }
}

// Row-major queries or keys, `stride` values a row and kWidth a head, to the
// layout above. Narrow heads end in zeros.
template<int kWidth>
__global__ __launch_bounds__(256) void PackHeads(const std::uint16_t* input,
                                                 std::uint16_t* output,
                                                 int rows, int stride) {
  const int slot = threadIdx.x % 16, run = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + slot, head = blockIdx.y;
  if (row >= rows)
    return;
  uint4 x{};
  if (run * 8 < kWidth)
    x = *reinterpret_cast<const uint4*>(input + std::size_t(row) * stride +
                                        head * kWidth + run * 8);
  *reinterpret_cast<uint4*>(
      output + (std::size_t(head) * PaddedRows(rows) + blockIdx.x * 16) * 128 +
      run * 128 + slot * 8) = x;
}

// The same for values, whose fragments are transposed and have zero tails.
template<int kWidth>
__global__ __launch_bounds__(256) void PackValues(const std::uint16_t* input,
                                                  std::uint16_t* output,
                                                  int rows, int stride) {
  const int channel = threadIdx.x % 128, half = threadIdx.x / 128;
  const int row = blockIdx.x * 16 + half * 8, head = blockIdx.y;
  const auto value = [&](int i) -> unsigned {
    return row + i < rows && channel < kWidth
               ? input[std::size_t(row + i) * stride + head * kWidth + channel]
               : 0U;
  };
  const auto pair = [&](int i) { return value(i) | value(i + 1) << 16U; };
  *reinterpret_cast<uint4*>(
      output + (std::size_t(head) * PaddedRows(rows) + blockIdx.x * 16) * 128 +
      channel / 16 * 256 + (half ^ (channel % 16 / 8)) * 128 +
      channel % 16 * 8) = {pair(0), pair(2), pair(4), pair(6)};
}
// The attention's output to row-major [row][head][kWidth].
template<int kWidth>
__global__ __launch_bounds__(256) void UnpackHeads(const std::uint16_t* input,
                                                   std::uint16_t* output,
                                                   int rows, int heads) {
  const int slot = threadIdx.x % 16, run = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + slot, head = blockIdx.y;
  if (row >= rows || run * 8 >= kWidth)
    return;
  *reinterpret_cast<uint4*>(
      output + (std::size_t(row) * heads + head) * kWidth + run * 8) =
      *reinterpret_cast<const uint4*>(
          input +
          ((head * 8 + run / 2) * std::size_t(PaddedRows(rows)) +
           blockIdx.x * 16) *
              16 +
          run % 2 * 128 + slot * 8);
}

// Every kGroup of the kHeads heads of queries share one of keys and values.
template<bool kCausal, std::uint32_t kHeads, std::uint32_t kGroup>
void LaunchRowMajorAttention(const std::uint16_t* query,
                             const std::uint16_t* key,
                             const std::uint16_t* value, std::uint16_t* output,
                             std::uint16_t* scratch, std::uint32_t rows,
                             hipStream_t stream) {
  constexpr std::uint32_t kShared = kHeads / kGroup;
  const std::size_t head = std::size_t{PaddedRows(rows)} * 128;
  std::uint16_t* const queries = scratch;
  std::uint16_t* const keys = queries + kHeads * head;
  std::uint16_t* const values = keys + kShared * head;
  std::uint16_t* const result = values + kShared * head;
  const std::uint32_t blocks = (PaddedRows(rows) + 15) / 16;
  PackHeads<128><<<dim3(blocks, kHeads), 256, 0, stream>>>(query, queries, rows,
                                                           kHeads * 128);
  PackHeads<128><<<dim3(blocks, kShared), 256, 0, stream>>>(key, keys, rows,
                                                            kShared * 128);
  PackValues<128><<<dim3(blocks, kShared), 256, 0, stream>>>(
      value, values, rows, kShared * 128);
  Attention<kCausal, kGroup, 128>
      <<<dim3((rows + 127) / 128, kHeads), 256, 0, stream>>>(
          queries, keys, values, result, rows);
  LaunchUnpackDense(result, output, rows, kHeads * 128, stream);
}
}  // namespace

void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream) {
  Attention<false, 1><<<dim3((rows + 127) / 128, heads), 256, 0, stream>>>(
      query, key, value, output, rows);
}

void LaunchCausalWmmaAttention(const std::uint16_t* query,
                               const std::uint16_t* key,
                               const std::uint16_t* value,
                               std::uint16_t* output, std::uint16_t* scratch,
                               std::uint32_t rows, hipStream_t stream) {
  LaunchRowMajorAttention<true, 64, 8>(query, key, value, output, scratch, rows,
                                       stream);
}

void LaunchRefinerWmmaAttention(const std::uint16_t* query,
                                const std::uint16_t* key,
                                const std::uint16_t* value,
                                std::uint16_t* output, std::uint16_t* scratch,
                                std::uint32_t rows, hipStream_t stream) {
  LaunchRowMajorAttention<false, 56, 1>(query, key, value, output, scratch,
                                        rows, stream);
}

void LaunchVisionWmmaAttention(const std::uint16_t* qkv, std::uint16_t* output,
                               std::uint16_t* scratch, std::uint32_t rows,
                               hipStream_t stream) {
  constexpr std::uint32_t kHeads = 16, kWidth = 72;
  const std::size_t part = std::size_t{PaddedRows(rows)} * 128 * kHeads;
  std::uint16_t* const queries = scratch;
  std::uint16_t* const keys = queries + part;
  std::uint16_t* const values = keys + part;
  std::uint16_t* const result = values + part;
  const dim3 blocks((PaddedRows(rows) + 15) / 16, kHeads);
  constexpr int kStride = 3 * kHeads * kWidth;
  PackHeads<kWidth><<<blocks, 256, 0, stream>>>(qkv, queries, rows, kStride);
  PackHeads<kWidth>
      <<<blocks, 256, 0, stream>>>(qkv + kHeads * kWidth, keys, rows, kStride);
  PackValues<kWidth><<<blocks, 256, 0, stream>>>(qkv + 2 * kHeads * kWidth,
                                                 values, rows, kStride);
  Attention<false, 1, kWidth>
      <<<dim3((rows + 127) / 128, kHeads), 256, 0, stream>>>(
          queries, keys, values, result, rows);
  UnpackHeads<kWidth><<<blocks, 256, 0, stream>>>(result, output, rows, kHeads);
}

}  // namespace gufo::minimax_h3::dit_ops
