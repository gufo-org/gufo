#include <cmath>

#include "vision_ops.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
__device__ float Load(std::uint16_t value) {
  return __uint_as_float(static_cast<std::uint32_t>(value) << 16);
}
__device__ std::uint16_t Round(float value) {
  const auto bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  }
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >>
                                    16);
}
__device__ float Sum(float value) {
  for (int offset = 16; offset; offset >>= 1) {
    value += __shfl_xor(value, offset, 32);
  }
  return value;
}
// Eight 32-bit registers of a lane: 16 BF16 numbers, or eight sums.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using HalfFragment = __attribute__((ext_vector_type(4))) unsigned;
using Sums = __attribute__((ext_vector_type(8))) float;
// c[row of a][row of b] += a * b over 16 BF16 numbers.
__device__ __forceinline__ Sums Product(Fragment a, Fragment b, Sums c) {
  using Operand = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(Operand, a), __builtin_bit_cast(Operand, b), c);
}
// A fragment is the first eight numbers of its 16 rows, then their last eight,
// so that both loads of a wave read whole cache lines.
__device__ __forceinline__ Fragment LoadFragment(const std::uint16_t* fragment,
                                                 unsigned row) {
  const auto* low =
      reinterpret_cast<const HalfFragment*>(fragment + row * 8);
  const auto* high =
      reinterpret_cast<const HalfFragment*>(fragment + 128 + row * 8);
  return __builtin_shufflevector(*low, *high, 0, 1, 2, 3, 4, 5, 6, 7);
}
// The value of the same lane in the other half of the wave.
__device__ __forceinline__ unsigned Exchange(unsigned x) {
  return __builtin_amdgcn_permlanex16(0U, x, 0x76543210U, 0xfedcba98U, true,
                                      false);
}
__device__ __forceinline__ float Exchange(float x) {
  return __uint_as_float(Exchange(__float_as_uint(x)));
}
// Queries, keys and values are [head][patch / 16][channel / 16] fragments, of
// [patch % 16][channel % 16] for queries and keys and transposed for values.
__device__ __forceinline__ std::size_t RowFragment(std::uint32_t padded,
                                                   std::uint32_t head,
                                                   std::uint32_t patch,
                                                   std::uint32_t channel) {
  return (std::size_t{head} * padded + patch / 16 * 16) * 64 +
         channel / 8 * 128 + patch % 16 * 8 + channel % 8;
}
__device__ __forceinline__ std::size_t ColumnFragment(std::uint32_t padded,
                                                      std::uint32_t head,
                                                      std::uint32_t patch,
                                                      std::uint32_t channel) {
  return (std::size_t{head} * padded + patch / 16 * 16) * 64 +
         channel / 16 * 256 + patch % 16 / 8 * 128 + channel % 16 * 8 +
         patch % 8;
}
__global__ void Pixels(const float* input, std::uint16_t* output,
                       std::size_t count) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(2.0F * (input[i] - 0.5F));
}
__global__ void Positions(const float* projected, const std::uint16_t* table,
                          float* state, std::size_t patches,
                          std::uint32_t columns) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= patches * 768)
    return;
  const std::size_t patch = i / 768, c = i % 768;
  state[i] = projected[i] + Load(table[(patch % columns) * 768 + c]) +
             Load(table[(10240 + patch / columns) * 768 + c]);
}
__global__ void Qkv(const float* qkv, const std::uint16_t* qnorm,
                    const std::uint16_t* knorm, std::uint16_t* query,
                    std::uint16_t* key, std::uint16_t* value,
                    std::uint32_t patches,
                    std::uint32_t columns) {
  const std::uint32_t patch = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t padded = VisionPaddedPatches(patches);
  const unsigned lane = threadIdx.x;
  if (patch >= patches) {
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned c = lane + j * 32;
      query[RowFragment(padded, head, patch, c)] = 0;
      key[RowFragment(padded, head, patch, c)] = 0;
      value[ColumnFragment(padded, head, patch, c)] = 0;
    }
    return;
  }
  const std::size_t offset = std::size_t{patch} * 2304 + head * 64;
  float q[2], k[2], v[2];
  for (unsigned j = 0; j < 2; ++j) {
    q[j] = qkv[offset + lane + j * 32];
    k[j] = qkv[offset + 768 + lane + j * 32];
    v[j] = qkv[offset + 1536 + lane + j * 32];
  }
  const float qs = rsqrtf(Sum(q[0] * q[0] + q[1] * q[1]) / 64.0F + 1e-6F);
  const float ks = rsqrtf(Sum(k[0] * k[0] + k[1] * k[1]) / 64.0F + 1e-6F);
  const float vs = rsqrtf(Sum(v[0] * v[0] + v[1] * v[1]) / 64.0F + 1e-6F);
  for (unsigned j = 0; j < 2; ++j) {
    q[j] *= qs * Load(qnorm[lane + j * 32]);
    k[j] *= ks * Load(knorm[lane + j * 32]);
    const float other_q = __shfl_xor(q[j], 16, 32);
    const float other_k = __shfl_xor(k[j], 16, 32);
    // Each 32-channel axis rotates its own two 16-channel halves.
    const float position =
        static_cast<float>(j == 0 ? patch % columns : patch / columns);
    const float angle =
        position * powf(100.0F, -static_cast<float>(lane % 16) / 16.0F);
    const float co = cosf(angle), si = sinf(angle);
    const float sign = lane < 16 ? -1.0F : 1.0F;
    const unsigned c = lane + j * 32;
    const std::size_t target = RowFragment(padded, head, patch, c);
    query[target] = Round(q[j] * co + sign * other_q * si);
    key[target] = Round(k[j] * co + sign * other_k * si);
    value[ColumnFragment(padded, head, patch, c)] = Round(v[j] * vs);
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
  for (std::uint32_t tile = 0; tile < padded; tile += 16, k += 1024, v += 1024) {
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
      float top = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (tile + half * 8 + i >= patches)
          score[g][i] = -INFINITY;
        top = fmaxf(top, score[g][i]);
      }
      top = fmaxf(top, Exchange(top)) * kLog2e;
      if (tile == 0) {
        base[g] = top;
      } else if (__builtin_expect(top - base[g] > 60.0F, 0)) {
        const float scale = __builtin_amdgcn_exp2f(base[g] - top);
        base[g] = top;
        total[g] *= scale;
#pragma unroll
        for (int c = 0; c < kColumns; ++c)
          result[g][c] *= scale;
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
          for (int p = 0; p < kParts; ++p) {
            bits[p][j] = (__float_as_uint(weight) + 0x8000U) & 0xffff0000U;
            weight -= __uint_as_float(bits[p][j]);
          }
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
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const std::uint32_t patch = first + g * 16U + slot;
    const float scale = 1.0F / (total[g] + Exchange(total[g]));
    if (patch >= patches)
      continue;
    std::uint16_t* out =
        output + (std::size_t{patch} * 12 + head) * 64 + half * 8;
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        out[c * 16 + i] = Round(result[g][c][i] * scale);
  }
}
__global__ void Pool(const float* state, std::uint16_t* output,
                     std::uint32_t columns) {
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
    output[token * 768 + c] = Round(values[i] * scale);
  }
}
__global__ void Insert(const float* features, float* state,
                       std::uint16_t* embeddings, std::size_t count) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    embeddings[i] = Round(features[i]);
    state[i] = Load(embeddings[i]);
  }
}
}  // namespace

void LaunchVisionPixels(const float* pixels, void* bf16, std::size_t count,
                        hipStream_t stream) {
  Pixels<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      pixels, static_cast<std::uint16_t*>(bf16), count);
}
void LaunchVisionPositions(const float* projected, const void* table,
                           float* state, std::size_t patches,
                           std::uint32_t columns, hipStream_t stream) {
  Positions<<<static_cast<unsigned>((patches * 768 + 255) / 256), 256, 0,
              stream>>>(projected, static_cast<const std::uint16_t*>(table),
                        state, patches, columns);
}
void LaunchVisionQkv(const float* qkv, const void* query_norm,
                     const void* key_norm, void* query, void* key, void* value,
                     std::size_t patches, std::uint32_t columns,
                     hipStream_t stream) {
  Qkv<<<dim3(VisionPaddedPatches(patches), 12), 32, 0, stream>>>(
      qkv, static_cast<const std::uint16_t*>(query_norm),
      static_cast<const std::uint16_t*>(key_norm),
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
      state, static_cast<std::uint16_t*>(pooled), columns);
}
void LaunchVisionInsert(const float* features, float* state, void* embeddings,
                        std::size_t tokens, hipStream_t stream) {
  Insert<<<static_cast<unsigned>((tokens * 512 + 255) / 256), 256, 0, stream>>>(
      features, state, static_cast<std::uint16_t*>(embeddings), tokens * 512);
}
}  // namespace gufo::models::embedding_gemma2::hip
