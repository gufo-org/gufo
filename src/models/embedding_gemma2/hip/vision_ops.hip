#include <cmath>
#include <type_traits>

#include "vision_ops.hpp"

#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
__device__ std::uint16_t Round(float value) {
  return static_cast<std::uint16_t>(RoundToBf16(value) >> 16U);
}
__device__ float Sum(float value) {
  for (int offset = 16; offset; offset >>= 1) {
    value += __shfl_xor(value, offset, 32);
  }
  return value;
}
__global__ void Pixels(const float* input, std::uint16_t* output,
                       std::uint32_t patches) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < std::size_t{patches} * 768)
    output[PackedIndex(PaddedRows(patches), i / 768, i % 768)] =
        Round(2.0F * (input[i] - 0.5F));
}
__global__ void Positions(const float* projected, const std::uint16_t* table,
                          float* state, std::size_t patches,
                          std::uint32_t columns) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= patches * 768)
    return;
  const std::size_t patch = i / 768, c = i % 768;
  state[i] = projected[i] + ToFloat(table[(patch % columns) * 768 + c]) +
             ToFloat(table[(10240 + patch / columns) * 768 + c]);
}
// One work group projects a head's queries, keys or values for 64 patches, and
// normalizes them: without a weight for the values, which it writes transposed.
__global__ __launch_bounds__(kTileThreads) void Qkv(
    const std::uint16_t* weight, const std::uint16_t* input,
    const std::uint16_t* query_norm, const std::uint16_t* key_norm,
    const float* rotary, std::uint16_t* query, std::uint16_t* key,
    std::uint16_t* value, std::uint32_t patches, std::uint32_t columns) {
  constexpr float kEpsilon = 1e-6F;
  const Tile tile = WaveTile();
  const std::uint32_t padded = VisionPaddedPatches(patches);
  if (tile.row >= static_cast<int>(patches))
    return;
  const unsigned slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  const std::uint32_t head = blockIdx.y % 12, role = blockIdx.y / 12;
  const std::size_t head_offset = std::size_t{head} * padded * 64;
  const std::uint32_t first = tile.row + tile.part * 16;
  Sums own[kTileFragments];
  Sums squares = 0.0F;
  if (role == 2) {
    Multiply<true>(weight, input, PaddedRows(patches), tile, 2304, 768, own);
#pragma unroll
    for (int i = 0; i < kTileFragments; ++i)
      squares += own[i] * own[i];
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        squares[z] += __shfl_xor(squares[z], offset, 32);
    // A lane has a channel of eight adjacent patches.
    const std::uint32_t row = first + half * 8;
    if (row >= padded)
      return;
#pragma unroll
    for (int z = 0; z < 8; ++z)
      squares[z] = row + z < patches
                       ? rsqrtf(squares[z] / 64.0F + kEpsilon)
                       : 0.0F;
#pragma unroll
    for (int i = 0; i < kTileFragments; ++i) {
      Sums x = own[i] * squares;
      // Nothing is known about the rows behind the last patch.
#pragma unroll
      for (int z = 0; z < 8; ++z)
        x[z] = row + z < patches ? x[z] : 0.0F;
      *reinterpret_cast<HalfFragment*>(
          value + head_offset + PackedValueIndex(64, row, i * 16 + slot)) = Pack(x);
    }
    return;
  }
  Multiply<false>(weight, input, PaddedRows(patches), tile, 2304, 768, own);
  const std::uint32_t patch = first + slot;
  if (first >= patches)
    return;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i)
    squares += own[i] * own[i];
  // The other half of the wave has the other channels of the same patches.
  const float sum = AddUp(squares);
  const float scale = rsqrtf((sum + Exchange(sum)) / 64.0F + kEpsilon);
  const std::uint16_t* norm = role == 0 ? query_norm : key_norm;
  std::uint16_t* const target = role == 0 ? query : key;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i)
    own[i] *= scale * LoadWeights(norm + i * 16 + half * 8);
    // Each 32-channel axis rotates its own two 16-channel halves.
#pragma unroll
  for (int axis = 0; axis < 2; ++axis) {
    const std::uint32_t position =
        patch >= patches ? 0 : axis == 0 ? patch % columns : patch / columns;
    const float* turn = rotary + position * 32 + half * 8;
    const Sums cosine = LoadSums(turn), sine = LoadSums(turn + 16);
    const Sums a = own[axis * 2], b = own[axis * 2 + 1];
    *reinterpret_cast<HalfFragment*>(
        target + head_offset + PackedHeadIndex(64, patch, axis * 32 + half * 8)) =
        Pack(a * cosine - b * sine);
    *reinterpret_cast<HalfFragment*>(
        target + head_offset + PackedHeadIndex(64, patch, axis * 32 + 16 + half * 8)) =
        Pack(b * cosine + a * sine);
  }
}
// One wave computes the attention of 32 queries of a head over all keys. The
// 64 channels of the queries and of the results stay in registers, so every
// fragment of keys serves two products and every one of values six.
//
// The softmax runs in one pass over the keys. A key weighs 2^(score - base),
// and base only moves, with the sums scaled to match, if the weights grow large.
// The products take a weight as three BF16 numbers that add up to its FP32
// value exactly: BF16 has 8 significant bits and FP32 has 24.
__global__ __launch_bounds__(32) void Attention(const std::uint16_t* query,
                                                const std::uint16_t* key,
                                                const std::uint16_t* value,
                                                std::uint16_t* output,
                                                std::uint32_t patches) {
  constexpr int kColumns = 4, kGroups = 2, kParts = 3;
  constexpr float kLog2e = 1.4426950408889634F;
  // Tiles of keys whose products are added up on the matrix cores.
  constexpr std::uint32_t kShortSum = 8;
  __shared__ Values sums[kGroups][kColumns][2][32];
  const std::uint32_t first = blockIdx.x * 32U, head = blockIdx.y;
  const std::uint32_t padded = VisionPaddedPatches(patches);
  const unsigned slot = threadIdx.x % 16, half = threadIdx.x / 16;
  // The lower half of the wave gets the even rows of a product, the upper one
  // the odd rows. With its rows in this order a lane has eight adjacent ones.
  const unsigned swizzled = (slot & 1U) << 3U | slot >> 1U;
  const std::size_t base_offset = std::size_t{head} * padded * 64;
  Fragment q[kGroups][kColumns];
  Sums result[kGroups][kColumns];
  float base[kGroups], total[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    // An odd number of groups leaves the last one without queries.
    const std::uint32_t row = min(first + g * 16U, padded - 16U);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      q[g][c] = LoadFragment(query + base_offset + row * 64 + c * 256, slot);
      result[g][c] = Sums{};
    }
    base[g] = 0.0F;
    total[g] = 0.0F;
  }
  const std::uint16_t* k = key + base_offset;
  const std::uint16_t* v = value + base_offset;
  const unsigned lane = threadIdx.x;
  // The matrix cores drop the last bits of a product that is much smaller than
  // the sum. So they only add up a few tiles, and these sums are then added as
  // float32.
  const auto add_sums = [&](bool begin) {
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        Sums x = result[g][c];
        if (!begin) {
          x.s0123 += sums[g][c][0][lane];
          x.s4567 += sums[g][c][1][lane];
        }
        sums[g][c][0][lane] = x.s0123;
        sums[g][c][1][lane] = x.s4567;
        result[g][c] = Sums{};
      }
  };
  // Only the last fragment of keys may have rows without a patch.
  const auto attend = [&](std::uint32_t tile, auto partial) {
    Sums score[kGroups] = {Sums{}, Sums{}};
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const Fragment keys = LoadFragment(k + c * 256, swizzled);
#pragma unroll
      for (int g = 0; g < kGroups; ++g)
        score[g] = Product(keys, q[g][c], score[g]);
    }
    Fragment weights[kGroups][kParts];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      if constexpr (partial) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (tile + half * 8 + i >= patches)
            score[g][i] = -INFINITY;
      }
      float top = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        top = fmaxf(top, score[g][i]);
      top = fmaxf(top, Exchange(top)) * kLog2e;
      if (tile == 0) {
        base[g] = top;
      } else if (__builtin_expect(top - base[g] > 60.0F, 0)) {
        const float scale = __builtin_amdgcn_exp2f(base[g] - top);
        base[g] = top;
        total[g] *= scale;
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          result[g][c] *= scale;
          sums[g][c][0][lane] *= scale;
          sums[g][c][1][lane] *= scale;
        }
      }
      unsigned mine[kParts][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned bits[kParts][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float weight = __builtin_amdgcn_exp2f(
              fmaf(score[g][i * 2 + j], kLog2e, -base[g]));
          total[g] += weight;
#pragma unroll
          for (int p = 0; p < kParts - 1; ++p) {
            bits[p][j] = (__float_as_uint(weight) + 0x8000U) & 0xffff0000U;
            weight -= __uint_as_float(bits[p][j]);
          }
          // At most eight significant bits are left.
          bits[kParts - 1][j] = __float_as_uint(weight);
        }
#pragma unroll
        for (int p = 0; p < kParts; ++p)
          mine[p][i] = bits[p][0] >> 16 | bits[p][1];
      }
#pragma unroll
      for (int p = 0; p < kParts; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const unsigned other = Exchange(mine[p][i]);
          weights[g][p][i] = half ? other : mine[p][i];
          weights[g][p][i + 4] = half ? mine[p][i] : other;
        }
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const Fragment values = LoadFragment(v + c * 256, swizzled);
#pragma unroll
      for (int g = 0; g < kGroups; ++g)
#pragma unroll
        for (int p = 0; p < kParts; ++p)
          result[g][c] = Product(values, weights[g][p], result[g][c]);
    }
    k += 1024;
    v += 1024;
  };
  std::uint32_t tile = 0;
#pragma nounroll
  for (; tile + 16U <= patches; tile += 16U) {
    attend(tile, std::false_type{});
    if (tile / 16U % kShortSum == kShortSum - 1)
      add_sums(tile / 16U == kShortSum - 1);
  }
  if (tile < patches)
    attend(tile, std::true_type{});
  if (patches >= kShortSum * 16U) {
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        result[g][c].s0123 += sums[g][c][0][lane];
        result[g][c].s4567 += sums[g][c][1][lane];
      }
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const std::uint32_t patch = first + g * 16U + slot;
    const float scale = 1.0F / (total[g] + Exchange(total[g]));
    if (patch >= patches)
      continue;
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
      StorePacked(output, PaddedRows(patches), patch,
                  head * 64 + c * 16 + half * 8, result[g][c] * scale);
  }
}
__global__ void Pool(const float* state, std::uint16_t* output,
                     std::uint32_t tokens, std::uint32_t columns) {
  const std::size_t token = blockIdx.x;
  const std::size_t x = token % (columns / 3) * 3;
  const std::size_t y = token / (columns / 3) * 3;
  float values[24];
  float squares = 0.0F;
  for (unsigned i = 0; i < 24; ++i) {
    const unsigned c = threadIdx.x + i * 32;
    float total = 0.0F;
    for (unsigned dy = 0; dy < 3; ++dy) {
      for (unsigned dx = 0; dx < 3; ++dx) {
        total += state[((y + dy) * columns + x + dx) * 768 + c] / 9.0F;
      }
    }
    values[i] = total * sqrtf(768.0F);
    squares += values[i] * values[i];
  }
  const float scale = rsqrtf(Sum(squares) / 768.0F + 1e-6F);
  for (unsigned i = 0; i < 24; ++i) {
    const unsigned c = threadIdx.x + i * 32;
    output[PackedIndex(PaddedRows(tokens), token, c)] =
        Round(values[i] * scale);
  }
}
__global__ void Insert(const float* features, float* state,
                       std::uint16_t* embeddings, std::uint32_t rows,
                       std::uint32_t first, std::uint32_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < std::size_t{count} * 512) {
    const std::uint16_t x = Round(features[i]);
    embeddings[PackedIndex(PaddedRows(rows), first + i / 512, i % 512)] = x;
    state[std::size_t{first} * 512 + i] = ToFloat(x);
  }
}
}  // namespace

void LaunchVisionPixels(const float* pixels, void* bf16, std::size_t patches,
                        hipStream_t stream) {
  Pixels<<<static_cast<unsigned>(patches * 3), 256, 0, stream>>>(
      pixels, static_cast<std::uint16_t*>(bf16),
      static_cast<std::uint32_t>(patches));
}
void LaunchVisionPositions(const float* projected, const void* table,
                           float* state, std::size_t patches,
                           std::uint32_t columns, hipStream_t stream) {
  Positions<<<static_cast<unsigned>((patches * 768 + 255) / 256), 256, 0,
              stream>>>(projected, static_cast<const std::uint16_t*>(table),
                        state, patches, columns);
}
void FillVisionRotary(float* rotary) {
  for (std::uint32_t position = 0; position < kVisionPositions; ++position) {
    for (std::uint32_t i = 0; i < 16; ++i) {
      const double angle = position * std::pow(100.0, -static_cast<double>(i) / 16.0);
      rotary[position * 32 + i] = static_cast<float>(std::cos(angle));
      rotary[position * 32 + 16 + i] = static_cast<float>(std::sin(angle));
    }
  }
}
void LaunchVisionQkv(const void* weight, const void* input,
                     const void* query_norm, const void* key_norm,
                     const float* rotary, void* query, void* key, void* value,
                     std::size_t patches, std::uint32_t columns,
                     hipStream_t stream) {
  Qkv<<<ProjectionGrid(patches, 2304, 768), kTileThreads, 0, stream>>>(
      static_cast<const std::uint16_t*>(weight),
      static_cast<const std::uint16_t*>(input),
      static_cast<const std::uint16_t*>(query_norm),
      static_cast<const std::uint16_t*>(key_norm), rotary,
      static_cast<std::uint16_t*>(query), static_cast<std::uint16_t*>(key),
      static_cast<std::uint16_t*>(value), static_cast<std::uint32_t>(patches),
      columns);
}
void LaunchVisionAttention(const void* query, const void* key,
                           const void* value, void* context,
                           std::size_t patches, hipStream_t stream) {
  Attention<<<dim3((static_cast<unsigned>(patches) + 31) / 32, 12), 32, 0,
              stream>>>(
      static_cast<const std::uint16_t*>(query),
      static_cast<const std::uint16_t*>(key),
      static_cast<const std::uint16_t*>(value),
      static_cast<std::uint16_t*>(context),
      static_cast<std::uint32_t>(patches));
}
void LaunchVisionPool(const float* state, void* pooled, std::uint32_t rows,
                      std::uint32_t columns, hipStream_t stream) {
  Pool<<<rows * columns / 9, 32, 0, stream>>>(
      state, static_cast<std::uint16_t*>(pooled), rows * columns / 9, columns);
}
void LaunchVisionInsert(const float* features, float* state, void* embeddings,
                        std::size_t rows, std::size_t first, std::size_t count,
                        hipStream_t stream) {
  Insert<<<static_cast<unsigned>(count * 2), 256, 0, stream>>>(
      features, state, static_cast<std::uint16_t*>(embeddings),
      static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(first),
      static_cast<std::uint32_t>(count));
}
}  // namespace gufo::models::embedding_gemma2::hip
