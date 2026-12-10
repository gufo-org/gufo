#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/models/qwen3_asr/hip/text_ops.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace {

// Preserve the descending shared-memory sum tree. Once only the first wave
// remains, register shuffles replace five workgroup barriers and LDS rounds.
__device__ __forceinline__ void FinishNormSum(float* sums) {
  const auto thread = threadIdx.x;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
    if (thread < stride)
      sums[thread] += sums[thread + stride];
    __syncthreads();
  }
  if (thread < 32) {
    float sum = sums[thread];
    for (int offset = 16; offset != 0; offset /= 2)
      sum += __shfl_down(sum, offset, 32);
    if (thread == 0)
      sums[0] = sum;
  }
  __syncthreads();
}

__device__ __forceinline__ void FinishNormMax(float* values) {
  const auto thread = threadIdx.x;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
    if (thread < stride)
      values[thread] = fmaxf(values[thread], values[thread + stride]);
    __syncthreads();
  }
  if (thread < 32) {
    float maximum = values[thread];
    for (int offset = 16; offset != 0; offset /= 2)
      maximum = fmaxf(maximum, __shfl_down(maximum, offset, 32));
    if (thread == 0)
      values[0] = maximum;
  }
  __syncthreads();
}

// Sixteen-byte load granule. A native vector type is used rather than HIP's
// uint4 so the compiler emits a single global_load_dwordx4 and so the same type
// can back the LDS staging buffer.
using Vec16 = __attribute__((__vector_size__(16))) unsigned int;

/// Number of row loads a wave issues before consuming the first. Eight is the
/// measured optimum on gfx1151: four leaves the memory pipeline short of the
/// DRAM read ceiling and sixteen costs enough registers to lose occupancy.
constexpr std::uint32_t kDecodeGemvUnroll = 8;
constexpr std::uint32_t kDecodeGemvWavesPerBlock = 4;
constexpr std::uint32_t kDecodeGemvBlockThreads = kDecodeGemvWavesPerBlock * 32;

struct DecodeGemvTensors {
  const hip_bfloat16* weights[kTextDecodeGemvMaxTensors];
  float* outputs[kTextDecodeGemvMaxTensors];
  std::uint32_t first_row[kTextDecodeGemvMaxTensors];
  std::uint32_t count;
  std::uint32_t total_rows;
};

__device__ __forceinline__ float Bf16BitsToFloat(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

/// Eight BF16 products summed left to right. This is the accumulation order the
/// unfused decode GEMV uses, and the generated token IDs depend on it.
__device__ __forceinline__ float DecodeDot8(Vec16 weights, Vec16 activations) {
  const auto* w = reinterpret_cast<const std::uint16_t*>(&weights);
  const auto* a = reinterpret_cast<const std::uint16_t*>(&activations);
  return (Bf16BitsToFloat(w[0]) * Bf16BitsToFloat(a[0])) +
         (Bf16BitsToFloat(w[1]) * Bf16BitsToFloat(a[1])) +
         (Bf16BitsToFloat(w[2]) * Bf16BitsToFloat(a[2])) +
         (Bf16BitsToFloat(w[3]) * Bf16BitsToFloat(a[3])) +
         (Bf16BitsToFloat(w[4]) * Bf16BitsToFloat(a[4])) +
         (Bf16BitsToFloat(w[5]) * Bf16BitsToFloat(a[5])) +
         (Bf16BitsToFloat(w[6]) * Bf16BitsToFloat(a[6])) +
         (Bf16BitsToFloat(w[7]) * Bf16BitsToFloat(a[7]));
}

__launch_bounds__(kDecodeGemvBlockThreads, 4) __global__
    void TextDecodeGemvKernel(DecodeGemvTensors tensors,
                              const hip_bfloat16* __restrict__ input,
                              std::uint32_t k_vectors) {
  // Staged before the row-range test so every thread in the block reaches the
  // barrier.
  extern __shared__ Vec16 shared_input[];
  const auto* input_vec = reinterpret_cast<const Vec16*>(input);
  for (std::uint32_t index = threadIdx.x; index < k_vectors;
       index += blockDim.x) {
    shared_input[index] = input_vec[index];
  }
  __syncthreads();

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kDecodeGemvWavesPerBlock) + (threadIdx.x >> 5U);
  if (row >= tensors.total_rows) {
    return;
  }
  std::uint32_t tensor = 0U;
#pragma unroll
  for (std::uint32_t candidate = 1U; candidate < kTextDecodeGemvMaxTensors;
       ++candidate) {
    if (candidate < tensors.count && row >= tensors.first_row[candidate]) {
      tensor = candidate;
    }
  }
  const std::uint32_t local_row = row - tensors.first_row[tensor];
  const auto* row_vec = reinterpret_cast<const Vec16*>(
      tensors.weights[tensor] +
      (static_cast<std::size_t>(local_row) * k_vectors * 8U));

  constexpr std::uint32_t kStride = 32U * kDecodeGemvUnroll;
  float dot = 0.0F;
  std::uint32_t index = lane;
  for (; index + (kStride - 32U) < k_vectors; index += kStride) {
    Vec16 weights[kDecodeGemvUnroll];
#pragma unroll
    for (std::uint32_t step = 0U; step < kDecodeGemvUnroll; ++step) {
      weights[step] = row_vec[index + (step * 32U)];
    }
#pragma unroll
    for (std::uint32_t step = 0U; step < kDecodeGemvUnroll; ++step) {
      dot += DecodeDot8(weights[step], shared_input[index + (step * 32U)]);
    }
  }
  for (; index < k_vectors; index += 32U) {
    dot += DecodeDot8(row_vec[index], shared_input[index]);
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  if (lane == 0U) {
    tensors.outputs[tensor][local_row] = dot;
  }
}

struct DecodeGemvBatchedTensors {
  const hip_bfloat16* weights[kTextDecodeGemvMaxTensors];
  float* outputs[kTextDecodeGemvMaxTensors];
  std::uint32_t first_row[kTextDecodeGemvMaxTensors];
  std::uint32_t rows[kTextDecodeGemvMaxTensors];
  std::uint32_t count;
  std::uint32_t total_rows;
};

constexpr std::uint32_t kDecodeGemvBatchedTileVecs = 32U * kDecodeGemvUnroll;

template<std::uint32_t Batch, std::uint32_t TileVecs, std::uint32_t Unroll,
         std::uint32_t MinBlocks>
__launch_bounds__(kDecodeGemvBlockThreads, MinBlocks) __global__
    void TextDecodeGemvBatchedKernel(DecodeGemvBatchedTensors tensors,
                                     const hip_bfloat16* __restrict__ inputs,
                                     std::uint32_t k_vectors) {
  extern __shared__ Vec16 shared_input[];
  const auto* input_vec = reinterpret_cast<const Vec16*>(inputs);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kDecodeGemvWavesPerBlock) + (threadIdx.x >> 5U);
  const bool active = row < tensors.total_rows;
  std::uint32_t tensor = 0U;
  std::uint32_t local_row = 0U;
  const Vec16* row_vec = nullptr;
  if (active) {
#pragma unroll
    for (std::uint32_t candidate = 1U; candidate < kTextDecodeGemvMaxTensors;
         ++candidate) {
      if (candidate < tensors.count && row >= tensors.first_row[candidate]) {
        tensor = candidate;
      }
    }
    local_row = row - tensors.first_row[tensor];
    row_vec = reinterpret_cast<const Vec16*>(
        tensors.weights[tensor] +
        (static_cast<std::size_t>(local_row) * k_vectors * 8U));
  }

  float dots[Batch];
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    dots[b] = 0.0F;
  }

  for (std::uint32_t tile_base = 0U; tile_base < k_vectors;
       tile_base += TileVecs) {
    const std::uint32_t tile_vecs =
        tile_base + TileVecs <= k_vectors ? TileVecs : (k_vectors - tile_base);
#pragma unroll
    for (std::uint32_t b = 0U; b < Batch; ++b) {
      const Vec16* batch_in =
          input_vec + (static_cast<std::size_t>(b) * k_vectors) + tile_base;
      Vec16* batch_lds = shared_input + (b * TileVecs);
      for (std::uint32_t index = threadIdx.x; index < tile_vecs;
           index += blockDim.x) {
        batch_lds[index] = batch_in[index];
      }
    }
    __syncthreads();

    if (active) {
      if (tile_vecs == TileVecs) {
        constexpr std::uint32_t kSubStride = 32U * Unroll;
#pragma nounroll
        for (std::uint32_t sub = 0U; sub < TileVecs; sub += kSubStride) {
          Vec16 weights[Unroll];
#pragma unroll
          for (std::uint32_t step = 0U; step < Unroll; ++step) {
            weights[step] = row_vec[tile_base + sub + lane + (step * 32U)];
          }
#pragma unroll
          for (std::uint32_t step = 0U; step < Unroll; ++step) {
            const std::uint32_t lds_idx = sub + lane + (step * 32U);
            const Vec16 w = weights[step];
#pragma unroll
            for (std::uint32_t b = 0U; b < Batch; ++b) {
              dots[b] += DecodeDot8(w, shared_input[(b * TileVecs) + lds_idx]);
            }
          }
        }
      } else {
        for (std::uint32_t offset = lane; offset < tile_vecs; offset += 32U) {
          const Vec16 w = row_vec[tile_base + offset];
#pragma unroll
          for (std::uint32_t b = 0U; b < Batch; ++b) {
            dots[b] += DecodeDot8(w, shared_input[(b * TileVecs) + offset]);
          }
        }
      }
    }
    if (tile_base + TileVecs < k_vectors) {
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    float dot = dots[b];
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor(dot, offset);
    }
    if (lane == 0U) {
      tensors.outputs[tensor]
                     [(static_cast<std::size_t>(b) * tensors.rows[tensor]) +
                      local_row] = dot;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernels that were previously reached through src/models/qwen. They are
// reproduced here so this model's sources stand alone, restricted to the BF16
// weights and the single route this checkpoint uses, and with the arithmetic of
// the shared originals preserved -- the generated token IDs depend on it.
// ---------------------------------------------------------------------------

__launch_bounds__(256) __global__
    void TextEmbeddingLookupKernel(const hip_bfloat16* __restrict__ table,
                                   const std::uint32_t* __restrict__ token_ids,
                                   float* __restrict__ output,
                                   std::size_t batch_size,
                                   std::size_t hidden_size) {
  const std::size_t batch = blockIdx.y;
  if (batch >= batch_size) {
    return;
  }
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index >= hidden_size) {
    return;
  }
  const std::size_t row =
      static_cast<std::size_t>(token_ids[batch]) * hidden_size;
  output[(batch * hidden_size) + index] =
      static_cast<float>(table[row + index]);
}

/// One wave per output row, lane-strided over eight-element groups, reduced by
/// a butterfly. Matches the shared wave32 single-row GEMV.
template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void TextRowGemvKernel(const hip_bfloat16* __restrict__ weights,
                           const float* __restrict__ input,
                           float* __restrict__ output, std::size_t rows,
                           std::size_t columns) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t row = (blockIdx.x * WavesPerBlock) + (threadIdx.x >> 5U);
  if (row >= rows) {
    return;
  }
  const auto* weight_row = weights + (row * columns);
  const auto* weight_vec = reinterpret_cast<const Vec16*>(weight_row);
  const std::size_t groups = columns / 8U;

  float dot = 0.0F;
  for (std::size_t group = lane; group < groups; group += 32U) {
    const Vec16 packed = weight_vec[group];
    const auto* values = reinterpret_cast<const std::uint16_t*>(&packed);
    const std::size_t base = group * 8U;
    const float4 low = *reinterpret_cast<const float4*>(&input[base]);
    const float4 high = *reinterpret_cast<const float4*>(&input[base + 4U]);
    dot += (Bf16BitsToFloat(values[0]) * low.x) +
           (Bf16BitsToFloat(values[1]) * low.y) +
           (Bf16BitsToFloat(values[2]) * low.z) +
           (Bf16BitsToFloat(values[3]) * low.w) +
           (Bf16BitsToFloat(values[4]) * high.x) +
           (Bf16BitsToFloat(values[5]) * high.y) +
           (Bf16BitsToFloat(values[6]) * high.z) +
           (Bf16BitsToFloat(values[7]) * high.w);
  }
  for (std::size_t column = (groups * 8U) + lane; column < columns;
       column += 32U) {
    dot += static_cast<float>(weight_row[column]) * input[column];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  if (lane == 0U) {
    output[row] = dot;
  }
}

/// Shortest sequence scored with the wave-parallel branch. Below it a whole row
/// is summed in one thread, which is a different accumulation order; both
/// branches are reproduced so behaviour matches the shared kernel at every
/// context length.
constexpr std::size_t kBatchedAttentionWaveMinSequence = 64;

__launch_bounds__(256) __global__ void TextBatchedAttentionKernel(
    const float* __restrict__ query, const float* __restrict__ key_cache,
    const float* __restrict__ value_cache, float* __restrict__ out_context,
    hip_bfloat16* __restrict__ out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t start_position, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t token = blockIdx.y;
  if (head >= num_heads || token >= batch_size) {
    return;
  }
  const std::size_t thread = threadIdx.x;
  const std::uint32_t key_value_head = head / (num_heads / num_key_value_heads);
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));

  __shared__ float reduction[256];
  extern __shared__ float scores[];

  const std::uint32_t position = start_position + token;
  const std::size_t sequence = static_cast<std::size_t>(position) + 1U;
  const float* query_head = query + (token * num_heads * head_dim) +
                            (static_cast<std::size_t>(head) * head_dim);
  const auto* query_vec = reinterpret_cast<const float4*>(query_head);
  const std::size_t vectors = head_dim / 4U;

  const auto key_offset = [&](std::size_t key) {
    return (((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
             key_value_head) *
                max_context +
            key) *
           head_dim;
  };

  if (sequence >= kBatchedAttentionWaveMinSequence) {
    const std::size_t lane = thread & 31U;
    const std::size_t wave = thread >> 5U;
    const std::size_t waves = blockDim.x >> 5U;
    for (std::size_t key = wave; key < sequence; key += waves) {
      const auto* key_vec =
          reinterpret_cast<const float4*>(key_cache + key_offset(key));
      float dot = 0.0F;
      for (std::size_t vector = lane; vector < vectors; vector += 32U) {
        const float4 q = query_vec[vector];
        const float4 k = key_vec[vector];
        dot += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor(dot, offset);
      }
      if (lane == 0U) {
        scores[key] = static_cast<float>(
            hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
      }
    }
  } else {
    for (std::size_t key = thread; key < sequence; key += blockDim.x) {
      const auto* key_vec =
          reinterpret_cast<const float4*>(key_cache + key_offset(key));
      float dot = 0.0F;
      for (std::size_t vector = 0; vector < vectors; ++vector) {
        const float4 q = query_vec[vector];
        const float4 k = key_vec[vector];
        dot += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
      }
      scores[key] = static_cast<float>(
          hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
    }
  }
  __syncthreads();

  float local_maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    local_maximum = fmaxf(local_maximum, scores[key]);
  }
  reduction[thread] = local_maximum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (thread < stride) {
      reduction[thread] = fmaxf(reduction[thread], reduction[thread + stride]);
    }
    __syncthreads();
  }
  const float maximum = reduction[0];
  __syncthreads();

  float local_sum = 0.0F;
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    const float value = expf(scores[key] - maximum);
    scores[key] = value;
    local_sum += value;
  }
  reduction[thread] = local_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (thread < stride) {
      reduction[thread] += reduction[thread + stride];
    }
    __syncthreads();
  }
  const float inverse_sum = 1.0F / reduction[0];
  __syncthreads();
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    scores[key] = static_cast<float>(hip_bfloat16(scores[key] * inverse_sum));
  }
  __syncthreads();

  if (thread < head_dim) {
    float context = 0.0F;
    for (std::size_t key = 0; key < sequence; ++key) {
      context += scores[key] * value_cache[key_offset(key) + thread];
    }
    const std::size_t index = (token * num_heads * head_dim) +
                              (static_cast<std::size_t>(head) * head_dim) +
                              thread;
    out_context[index] = context;
    if (out_context_bfloat16 != nullptr) {
      out_context_bfloat16[index] = hip_bfloat16(context);
    }
  }
}

__device__ void NormalizeAndRotateHead(float* values, const float* weight,
                                       std::uint32_t head_dim, float epsilon,
                                       std::uint32_t position, float rope_theta,
                                       float* shared_sum, float* normalized) {
  const std::uint32_t thread = threadIdx.x;
  float sum_squared = 0.0F;
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(values[index]));
    sum_squared += value * value;
  }
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float inverse_rms =
      rsqrtf((shared_sum[0] / static_cast<float>(head_dim)) + epsilon);
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(values[index]));
    const float normalized_value =
        static_cast<float>(hip_bfloat16(value * inverse_rms));
    normalized[index] =
        static_cast<float>(hip_bfloat16(normalized_value * weight[index]));
  }
  __syncthreads();

  const std::uint32_t half = head_dim / 2U;
  for (std::uint32_t dimension = thread; dimension < half;
       dimension += blockDim.x) {
    const float frequency =
        1.0F / powf(rope_theta, static_cast<float>(2U * dimension) /
                                    static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    const float cosine = static_cast<float>(hip_bfloat16(cosf(angle)));
    const float sine = static_cast<float>(hip_bfloat16(sinf(angle)));
    const float first = normalized[dimension];
    const float second = normalized[dimension + half];
    const float first_cosine = static_cast<float>(hip_bfloat16(first * cosine));
    const float negative_second_sine =
        static_cast<float>(hip_bfloat16(-second * sine));
    const float second_cosine =
        static_cast<float>(hip_bfloat16(second * cosine));
    const float first_sine = static_cast<float>(hip_bfloat16(first * sine));
    values[dimension] =
        static_cast<float>(hip_bfloat16(first_cosine + negative_second_sine));
    values[dimension + half] =
        static_cast<float>(hip_bfloat16(second_cosine + first_sine));
  }
  __syncthreads();
}

template<std::uint32_t Threads>
__launch_bounds__(Threads) __global__ void TextQkNormRoPEKernel(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context) {
  const std::size_t batch = blockIdx.y;
  const std::uint32_t head = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  __shared__ float shared_sum[Threads];
  __shared__ float normalized[Threads];
  const std::uint32_t position =
      start_position + static_cast<std::uint32_t>(batch);

  if (head < num_heads) {
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    NormalizeAndRotateHead(
        query + (batch * stride) + (static_cast<std::size_t>(head) * head_dim),
        query_weight, head_dim, epsilon, position, rope_theta, shared_sum,
        normalized);
  }
  if (head < num_key_value_heads) {
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    const std::size_t offset =
        (batch * stride) + (static_cast<std::size_t>(head) * head_dim);
    NormalizeAndRotateHead(key + offset, key_weight, head_dim, epsilon,
                           position, rope_theta, shared_sum, normalized);
    const std::size_t cache_offset =
        ((((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
           head) *
              max_context +
          position) *
         head_dim);
    for (std::uint32_t index = threadIdx.x; index < head_dim;
         index += blockDim.x) {
      const float rounded =
          static_cast<float>(hip_bfloat16(value[offset + index]));
      value[offset + index] = rounded;
      if (key_cache != nullptr) {
        key_cache[cache_offset + index] = key[offset + index];
        value_cache[cache_offset + index] = rounded;
      }
    }
  }
}

template<std::uint32_t Threads>
__launch_bounds__(Threads) __global__ void TextQkNormRoPEIndirectPosKernel(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    const std::uint32_t* __restrict__ device_position, float rope_theta,
    float epsilon, float* key_cache, float* value_cache,
    std::uint32_t layer_index, std::uint32_t max_context) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t position = *device_position;
  if (position >= max_context) {
    return;
  }
  __shared__ float shared_sum[Threads];
  __shared__ float normalized[Threads];

  if (head < num_heads) {
    NormalizeAndRotateHead(query + (static_cast<std::size_t>(head) * head_dim),
                           query_weight, head_dim, epsilon, position,
                           rope_theta, shared_sum, normalized);
  }
  if (head < num_key_value_heads) {
    const std::size_t offset = static_cast<std::size_t>(head) * head_dim;
    NormalizeAndRotateHead(key + offset, key_weight, head_dim, epsilon,
                           position, rope_theta, shared_sum, normalized);
    const std::size_t cache_offset =
        ((((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
           head) *
              max_context +
          position) *
         head_dim);
    for (std::uint32_t index = threadIdx.x; index < head_dim;
         index += blockDim.x) {
      const float rounded =
          static_cast<float>(hip_bfloat16(value[offset + index]));
      value[offset + index] = rounded;
      if (key_cache != nullptr) {
        key_cache[cache_offset + index] = key[offset + index];
        value_cache[cache_offset + index] = rounded;
      }
    }
  }
}

template<std::uint32_t Threads>
__launch_bounds__(Threads) __global__ void TextQkNormRoPEBatchedKernel(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, TextSlotAttentionArgs slot_args, std::uint32_t layer_index) {
  const std::uint32_t batch = blockIdx.y;
  const std::uint32_t head = blockIdx.x;
  if (batch >= slot_args.slots) {
    return;
  }
  const std::uint32_t position = slot_args.positions[batch];
  const std::uint32_t max_context = slot_args.capacities[batch];
  if (position >= max_context) {
    return;
  }
  __shared__ float shared_sum[Threads];
  __shared__ float normalized[Threads];

  if (head < num_heads) {
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    NormalizeAndRotateHead(query + (static_cast<std::size_t>(batch) * stride) +
                               (static_cast<std::size_t>(head) * head_dim),
                           query_weight, head_dim, epsilon, position,
                           rope_theta, shared_sum, normalized);
  }
  if (head < num_key_value_heads) {
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    const std::size_t offset = (static_cast<std::size_t>(batch) * stride) +
                               (static_cast<std::size_t>(head) * head_dim);
    NormalizeAndRotateHead(key + offset, key_weight, head_dim, epsilon,
                           position, rope_theta, shared_sum, normalized);
    float* key_cache = slot_args.key_caches[batch];
    float* value_cache = slot_args.value_caches[batch];
    const std::size_t cache_offset =
        ((((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
           head) *
              max_context +
          position) *
         head_dim);
    for (std::uint32_t index = threadIdx.x; index < head_dim;
         index += blockDim.x) {
      const float rounded =
          static_cast<float>(hip_bfloat16(value[offset + index]));
      value[offset + index] = rounded;
      if (key_cache != nullptr) {
        key_cache[cache_offset + index] = key[offset + index];
        value_cache[cache_offset + index] = rounded;
      }
    }
  }
}

// Batch-one decode attention.
//
// The shared batched kernel launches one block per head -- sixteen blocks on a
// forty-CU part -- and its score loop issues a single 16-byte key load per wave
// per position, then immediately reduces it. With that little in flight the
// kernel runs at roughly an eighth of the DRAM read rate and is bound by load
// latency, not bandwidth.
//
// This kernel keeps every arithmetic step of the shared one and only raises the
// number of loads in flight: each wave scores `Unroll` positions at a time and
// the value accumulation prefetches `Unroll` rows before consuming the first.
// Per-position score reductions are independent, and the context accumulator
// stays single and in ascending position order, so every result is
// bit-identical and greedy decode still reproduces the official token IDs.
constexpr std::uint32_t kDecodeAttentionThreads = 256;
constexpr std::uint32_t kDecodeAttentionUnroll = 8;

/// Shortest sequence the shared kernel scores with its wave-parallel branch.
/// Below this it sums a whole row in one thread, which is a different
/// accumulation order, so short contexts must keep using the shared kernel.
constexpr std::uint32_t kDecodeAttentionMinSequence = 64;

__launch_bounds__(kDecodeAttentionThreads) __global__
    void TextDecodeAttentionKernel(
        const float* __restrict__ query, const float* __restrict__ key_cache,
        const float* __restrict__ value_cache, float* __restrict__ out_context,
        hip_bfloat16* __restrict__ out_context_bfloat16,
        std::uint32_t layer_index, std::uint32_t position,
        std::uint32_t max_context, std::uint32_t num_heads,
        std::uint32_t num_key_value_heads, std::uint32_t head_dim) {
  const std::uint32_t head = blockIdx.x;
  if (head >= num_heads) {
    return;
  }
  const std::uint32_t thread = threadIdx.x;
  const std::uint32_t lane = thread & 31U;
  const std::uint32_t wave = thread >> 5U;
  constexpr std::uint32_t kWaves = kDecodeAttentionThreads / 32U;
  const std::uint32_t key_value_head = head / (num_heads / num_key_value_heads);
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const std::size_t sequence = static_cast<std::size_t>(position) + 1U;
  const std::size_t cache_head_stride =
      static_cast<std::size_t>(max_context) * head_dim;
  const float* cache_head =
      key_cache +
      (((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
        key_value_head) *
       cache_head_stride);
  const float* value_head =
      value_cache +
      (((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
        key_value_head) *
       cache_head_stride);

  __shared__ float reduction[kDecodeAttentionThreads];
  extern __shared__ float scores[];

  const auto* query_vec = reinterpret_cast<const float4*>(
      query + (static_cast<std::size_t>(head) * head_dim));
  const std::uint32_t vectors = head_dim / 4U;

  // Scores. Each wave takes `Unroll` positions per step so that many key rows
  // are in flight before the first reduction consumes one.
  const std::uint32_t step = kWaves * kDecodeAttentionUnroll;
  std::size_t base = wave;
  for (; base + (step - kWaves) < sequence; base += step) {
    float dot[kDecodeAttentionUnroll];
#pragma unroll
    for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
      const std::size_t key = base + (slot * kWaves);
      dot[slot] = 0.0F;
      for (std::uint32_t vector = lane; vector < vectors; vector += 32U) {
        const float4 q = query_vec[vector];
        const float4 k = reinterpret_cast<const float4*>(
            cache_head + (key * head_dim))[vector];
        dot[slot] += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
      }
    }
#pragma unroll
    for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot[slot] += __shfl_xor(dot[slot], offset);
      }
      if (lane == 0U) {
        scores[base + (slot * kWaves)] = static_cast<float>(
            hip_bfloat16(static_cast<float>(hip_bfloat16(dot[slot])) * scale));
      }
    }
  }
  for (std::size_t key = base; key < sequence; key += kWaves) {
    float dot = 0.0F;
    for (std::uint32_t vector = lane; vector < vectors; vector += 32U) {
      const float4 q = query_vec[vector];
      const float4 k = reinterpret_cast<const float4*>(
          cache_head + (key * head_dim))[vector];
      dot += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor(dot, offset);
    }
    if (lane == 0U) {
      scores[key] = static_cast<float>(
          hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
    }
  }
  __syncthreads();

  // Eager attention retains BF16 QK/scaling and probability boundaries.
  float local_maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    local_maximum = fmaxf(local_maximum, scores[key]);
  }
  reduction[thread] = local_maximum;
  __syncthreads();
  FinishNormMax(reduction);
  const float maximum = reduction[0];

  float local_sum = 0.0F;
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    const float value = expf(scores[key] - maximum);
    scores[key] = value;
    local_sum += value;
  }
  reduction[thread] = local_sum;
  __syncthreads();
  FinishNormSum(reduction);
  const float inverse_sum = 1.0F / reduction[0];
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    scores[key] = static_cast<float>(hip_bfloat16(scores[key] * inverse_sum));
  }
  __syncthreads();

  // Values. One thread per head dimension, prefetching `Unroll` rows while the
  // single accumulator stays in ascending position order.
  if (thread < head_dim) {
    float context = 0.0F;
    std::size_t key = 0U;
    for (; key + kDecodeAttentionUnroll <= sequence;
         key += kDecodeAttentionUnroll) {
      float values[kDecodeAttentionUnroll];
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        values[slot] = value_head[((key + slot) * head_dim) + thread];
      }
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        context += scores[key + slot] * values[slot];
      }
    }
    for (; key < sequence; ++key) {
      context += scores[key] * value_head[(key * head_dim) + thread];
    }
    const std::size_t index =
        (static_cast<std::size_t>(head) * head_dim) + thread;
    out_context[index] = context;
    if (out_context_bfloat16 != nullptr) {
      out_context_bfloat16[index] = hip_bfloat16(context);
    }
  }
}

constexpr std::uint32_t kMaxAttentionSharedTokens = 15360U;

__device__ void TextDecodeAttentionSingleSlot(
    const float* __restrict__ query_head, const float* __restrict__ key_cache,
    const float* __restrict__ value_cache, float* __restrict__ out_context_head,
    hip_bfloat16* __restrict__ out_context_bfloat16_head,
    std::uint32_t layer_index, std::uint32_t position,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t head, float* reduction, float* scores) {
  const std::uint32_t thread = threadIdx.x;
  const std::uint32_t key_value_head = head / (num_heads / num_key_value_heads);
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const std::size_t sequence = static_cast<std::size_t>(position) + 1U;
  const std::size_t cache_head_stride =
      static_cast<std::size_t>(max_context) * head_dim;
  const float* cache_head =
      key_cache +
      (((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
        key_value_head) *
       cache_head_stride);
  const float* value_head =
      value_cache +
      (((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
        key_value_head) *
       cache_head_stride);

  const auto* query_vec = reinterpret_cast<const float4*>(query_head);
  const std::uint32_t vectors = head_dim / 4U;

  if (sequence >= kDecodeAttentionMinSequence) {
    const std::uint32_t lane = thread & 31U;
    const std::uint32_t wave = thread >> 5U;
    constexpr std::uint32_t kWaves = kDecodeAttentionThreads / 32U;
    const std::uint32_t step = kWaves * kDecodeAttentionUnroll;
    std::size_t base = wave;
    for (; base + (step - kWaves) < sequence; base += step) {
      float dot[kDecodeAttentionUnroll];
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        const std::size_t key = base + (slot * kWaves);
        dot[slot] = 0.0F;
        for (std::uint32_t vector = lane; vector < vectors; vector += 32U) {
          const float4 q = query_vec[vector];
          const float4 k = reinterpret_cast<const float4*>(
              cache_head + (key * head_dim))[vector];
          dot[slot] += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
        }
      }
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot[slot] += __shfl_xor(dot[slot], offset);
        }
        if (lane == 0U) {
          scores[base + (slot * kWaves)] = static_cast<float>(hip_bfloat16(
              static_cast<float>(hip_bfloat16(dot[slot])) * scale));
        }
      }
    }
    for (std::size_t key = base; key < sequence; key += kWaves) {
      float dot = 0.0F;
      for (std::uint32_t vector = lane; vector < vectors; vector += 32U) {
        const float4 q = query_vec[vector];
        const float4 k = reinterpret_cast<const float4*>(
            cache_head + (key * head_dim))[vector];
        dot += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor(dot, offset);
      }
      if (lane == 0U) {
        scores[key] = static_cast<float>(
            hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
      }
    }
  } else {
    for (std::size_t key = thread; key < sequence; key += blockDim.x) {
      const auto* key_vec =
          reinterpret_cast<const float4*>(cache_head + (key * head_dim));
      float dot = 0.0F;
      for (std::uint32_t vector = 0U; vector < vectors; ++vector) {
        const float4 q = query_vec[vector];
        const float4 k = key_vec[vector];
        dot += (q.x * k.x) + (q.y * k.y) + (q.z * k.z) + (q.w * k.w);
      }
      scores[key] = static_cast<float>(
          hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
    }
  }
  __syncthreads();

  float local_maximum = -std::numeric_limits<float>::infinity();
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    local_maximum = fmaxf(local_maximum, scores[key]);
  }
  reduction[thread] = local_maximum;
  __syncthreads();
  FinishNormMax(reduction);
  const float maximum = reduction[0];

  float local_sum = 0.0F;
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    const float value = expf(scores[key] - maximum);
    scores[key] = value;
    local_sum += value;
  }
  reduction[thread] = local_sum;
  __syncthreads();
  FinishNormSum(reduction);
  const float inverse_sum = 1.0F / reduction[0];
  for (std::size_t key = thread; key < sequence; key += blockDim.x) {
    scores[key] = static_cast<float>(hip_bfloat16(scores[key] * inverse_sum));
  }
  __syncthreads();

  if (thread < head_dim) {
    float context = 0.0F;
    std::size_t key = 0U;
    for (; key + kDecodeAttentionUnroll <= sequence;
         key += kDecodeAttentionUnroll) {
      float values[kDecodeAttentionUnroll];
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        values[slot] = value_head[((key + slot) * head_dim) + thread];
      }
#pragma unroll
      for (std::uint32_t slot = 0U; slot < kDecodeAttentionUnroll; ++slot) {
        context += scores[key + slot] * values[slot];
      }
    }
    for (; key < sequence; ++key) {
      context += scores[key] * value_head[(key * head_dim) + thread];
    }
    out_context_head[thread] = context;
    if (out_context_bfloat16_head != nullptr) {
      out_context_bfloat16_head[thread] = hip_bfloat16(context);
    }
  }
}

__launch_bounds__(kDecodeAttentionThreads) __global__
    void TextDecodeAttentionIndirectPosKernel(
        const float* __restrict__ query, const float* __restrict__ key_cache,
        const float* __restrict__ value_cache, float* __restrict__ out_context,
        hip_bfloat16* __restrict__ out_context_bfloat16,
        std::uint32_t layer_index,
        const std::uint32_t* __restrict__ device_position,
        std::uint32_t max_context, std::uint32_t shared_capacity,
        std::uint32_t num_heads, std::uint32_t num_key_value_heads,
        std::uint32_t head_dim) {
  const std::uint32_t head = blockIdx.x;
  if (head >= num_heads) {
    return;
  }
  const std::uint32_t position = *device_position;
  if (position >= max_context || position >= shared_capacity) {
    return;
  }
  __shared__ float reduction[kDecodeAttentionThreads];
  extern __shared__ float scores[];
  const std::size_t head_offset = static_cast<std::size_t>(head) * head_dim;
  TextDecodeAttentionSingleSlot(
      query + head_offset, key_cache, value_cache, out_context + head_offset,
      out_context_bfloat16 != nullptr ? out_context_bfloat16 + head_offset
                                      : nullptr,
      layer_index, position, max_context, num_heads, num_key_value_heads,
      head_dim, head, reduction, scores);
}

__launch_bounds__(kDecodeAttentionThreads) __global__
    void TextAttentionBatchedKernel(
        const float* __restrict__ query, float* __restrict__ out_context,
        hip_bfloat16* __restrict__ out_context_bfloat16,
        TextSlotAttentionArgs slot_args, std::uint32_t layer_index,
        std::uint32_t shared_capacity, std::uint32_t num_heads,
        std::uint32_t num_key_value_heads, std::uint32_t head_dim) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t batch = blockIdx.y;
  if (head >= num_heads || batch >= slot_args.slots) {
    return;
  }
  const std::uint32_t position = slot_args.positions[batch];
  const std::uint32_t max_context = slot_args.capacities[batch];
  if (position >= max_context || position >= shared_capacity) {
    return;
  }
  __shared__ float reduction[kDecodeAttentionThreads];
  extern __shared__ float scores[];
  const std::size_t head_offset =
      ((static_cast<std::size_t>(batch) * num_heads) + head) * head_dim;
  TextDecodeAttentionSingleSlot(
      query + head_offset, slot_args.key_caches[batch],
      slot_args.value_caches[batch], out_context + head_offset,
      out_context_bfloat16 != nullptr ? out_context_bfloat16 + head_offset
                                      : nullptr,
      layer_index, position, max_context, num_heads, num_key_value_heads,
      head_dim, head, reduction, scores);
}

__launch_bounds__(256) __global__
    void TextRMSNormKernel(const float* input, const float* weight,
                           hip_bfloat16* output, std::size_t batch_size,
                           std::size_t dimension, float epsilon) {
  const std::size_t batch = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  const std::size_t thread = threadIdx.x;
  const float* row = input + (batch * dimension);
  hip_bfloat16* output_row = output + (batch * dimension);
  float sum_squared = 0.0F;
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(row[index]));
    sum_squared += value * value;
  }
  __shared__ float shared_sum[256];
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float inverse_rms =
      rsqrtf((shared_sum[0] / static_cast<float>(dimension)) + epsilon);
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(row[index]));
    const float normalized =
        static_cast<float>(hip_bfloat16(value * inverse_rms));
    output_row[index] = hip_bfloat16(normalized * weight[index]);
  }
}

__launch_bounds__(256) __global__ void TextResidualAddRMSNormKernel(
    float* __restrict__ hidden, const float* __restrict__ update,
    const float* __restrict__ weight, hip_bfloat16* __restrict__ output,
    std::size_t batch_size, std::size_t dimension, float epsilon) {
  const std::size_t batch = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  const std::size_t thread = threadIdx.x;
  float* row = hidden + (batch * dimension);
  const float* update_row = update + (batch * dimension);
  hip_bfloat16* output_row = output + (batch * dimension);
  float sum_squared = 0.0F;
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float left = static_cast<float>(hip_bfloat16(row[index]));
    const float right = static_cast<float>(hip_bfloat16(update_row[index]));
    const float sum = static_cast<float>(hip_bfloat16(left + right));
    row[index] = sum;
    sum_squared += sum * sum;
  }
  __shared__ float shared_sum[256];
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float inverse_rms =
      rsqrtf((shared_sum[0] / static_cast<float>(dimension)) + epsilon);
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float normalized =
        static_cast<float>(hip_bfloat16(row[index] * inverse_rms));
    output_row[index] = hip_bfloat16(normalized * weight[index]);
  }
}

__global__ void TextSwiGLUKernel(const float* gate, const float* up,
                                 hip_bfloat16* output, std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index >= count) {
    return;
  }
  const float gate_bfloat16 = static_cast<float>(hip_bfloat16(gate[index]));
  const float up_bfloat16 = static_cast<float>(hip_bfloat16(up[index]));
  const float activated = static_cast<float>(
      hip_bfloat16(gate_bfloat16 / (1.0F + expf(-gate_bfloat16))));
  output[index] = hip_bfloat16(activated * up_bfloat16);
}

__global__ void RoundBfloat16Kernel(float* values, std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    values[index] = static_cast<float>(hip_bfloat16(values[index]));
  }
}

__global__ void Bfloat16ToFloatKernel(const hip_bfloat16* input, float* output,
                                      std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] = static_cast<float>(input[index]);
  }
}

constexpr std::uint32_t kArgmaxBlocks = 1024;
constexpr std::uint32_t kArgmaxThreads = 256;
struct ArgmaxValue {
  float value;
  std::uint32_t token;
};
__device__ ArgmaxValue BestArgmax(ArgmaxValue left, ArgmaxValue right) {
  if (isnan(left.value) || isnan(right.value))
    return {__int_as_float(0x7fc00000), UINT32_MAX};
  return right.value > left.value ||
                 (right.value == left.value && right.token < left.token)
             ? right
             : left;
}

template<bool Finish>
__launch_bounds__(kArgmaxThreads) __global__
    void TextArgmaxKernel(const float* logits, ArgmaxValue* partials,
                          std::uint32_t* output, std::size_t count) {
  ArgmaxValue best{-std::numeric_limits<float>::infinity(), UINT32_MAX};
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    ArgmaxValue candidate;
    if constexpr (Finish)
      candidate = partials[i];
    else
      candidate = isfinite(logits[i])
                      ? ArgmaxValue{logits[i], static_cast<std::uint32_t>(i)}
                      : ArgmaxValue{__int_as_float(0x7fc00000), UINT32_MAX};
    best = BestArgmax(best, candidate);
  }
  __shared__ ArgmaxValue shared[kArgmaxThreads];
  shared[threadIdx.x] = best;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] =
          BestArgmax(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if constexpr (Finish)
      *output = shared[0].token;
    else if (gridDim.x == 1)
      *output = shared[0].token;
    else
      partials[blockIdx.x] = shared[0];
  }
}

dim3 Grid(std::size_t count) {
  constexpr unsigned int kBlock = 256;
  return dim3(static_cast<unsigned int>((count + kBlock - 1U) / kBlock));
}

constexpr unsigned int kQuantWavesPerBlock = 4U;
constexpr unsigned int kQuantBlockThreads = kQuantWavesPerBlock * 32U;
constexpr unsigned int kQuantB1WavesPerBlock = 8U;
constexpr unsigned int kQuantB1BlockThreads = kQuantB1WavesPerBlock * 32U;
constexpr std::uint32_t kQuantTileGroups = 32U;
constexpr std::uint32_t kQuantTileVecs =
    kQuantTileGroups * 4U;  // 128 Vec16s = 1024 BF16s

__device__ __forceinline__ float LowBf16Word(std::uint32_t word) {
  return __uint_as_float((word & 0xFFFFU) << 16U);
}

__device__ __forceinline__ float HighBf16Word(std::uint32_t word) {
  return __uint_as_float(word & 0xFFFF0000U);
}

__device__ __forceinline__ float SumVec16Bf16(Vec16 xv) {
  return (LowBf16Word(xv[0]) + HighBf16Word(xv[0])) +
         (LowBf16Word(xv[1]) + HighBf16Word(xv[1])) +
         (LowBf16Word(xv[2]) + HighBf16Word(xv[2])) +
         (LowBf16Word(xv[3]) + HighBf16Word(xv[3]));
}

__device__ __forceinline__ float Q8HalfDot(Vec16 qw, Vec16 xv0, Vec16 xv1) {
  auto s8 = [](std::uint32_t word, unsigned int shift) {
    return static_cast<float>(
        static_cast<std::int8_t>((word >> shift) & 0xFFU));
  };
  float d0 = 0.0F;
  float d1 = 0.0F;
  d0 = fmaf(s8(qw[0], 0U), LowBf16Word(xv0[0]), d0);
  d1 = fmaf(s8(qw[0], 8U), HighBf16Word(xv0[0]), d1);
  d0 = fmaf(s8(qw[0], 16U), LowBf16Word(xv0[1]), d0);
  d1 = fmaf(s8(qw[0], 24U), HighBf16Word(xv0[1]), d1);
  d0 = fmaf(s8(qw[1], 0U), LowBf16Word(xv0[2]), d0);
  d1 = fmaf(s8(qw[1], 8U), HighBf16Word(xv0[2]), d1);
  d0 = fmaf(s8(qw[1], 16U), LowBf16Word(xv0[3]), d0);
  d1 = fmaf(s8(qw[1], 24U), HighBf16Word(xv0[3]), d1);
  d0 = fmaf(s8(qw[2], 0U), LowBf16Word(xv1[0]), d0);
  d1 = fmaf(s8(qw[2], 8U), HighBf16Word(xv1[0]), d1);
  d0 = fmaf(s8(qw[2], 16U), LowBf16Word(xv1[1]), d0);
  d1 = fmaf(s8(qw[2], 24U), HighBf16Word(xv1[1]), d1);
  d0 = fmaf(s8(qw[3], 0U), LowBf16Word(xv1[2]), d0);
  d1 = fmaf(s8(qw[3], 8U), HighBf16Word(xv1[2]), d1);
  d0 = fmaf(s8(qw[3], 16U), LowBf16Word(xv1[3]), d0);
  d1 = fmaf(s8(qw[3], 24U), HighBf16Word(xv1[3]), d1);
  return d0 + d1;
}

__device__ __forceinline__ void Q8HalfDotPair(Vec16 qw0, Vec16 qw1, Vec16 xv0,
                                              Vec16 xv1, float& out0,
                                              float& out1) {
  auto s8 = [](std::uint32_t word, unsigned int shift) {
    return static_cast<float>(
        static_cast<std::int8_t>((word >> shift) & 0xFFU));
  };
  const float x0 = LowBf16Word(xv0[0]);
  const float x1 = HighBf16Word(xv0[0]);
  const float x2 = LowBf16Word(xv0[1]);
  const float x3 = HighBf16Word(xv0[1]);
  const float x4 = LowBf16Word(xv0[2]);
  const float x5 = HighBf16Word(xv0[2]);
  const float x6 = LowBf16Word(xv0[3]);
  const float x7 = HighBf16Word(xv0[3]);
  const float x8 = LowBf16Word(xv1[0]);
  const float x9 = HighBf16Word(xv1[0]);
  const float x10 = LowBf16Word(xv1[1]);
  const float x11 = HighBf16Word(xv1[1]);
  const float x12 = LowBf16Word(xv1[2]);
  const float x13 = HighBf16Word(xv1[2]);
  const float x14 = LowBf16Word(xv1[3]);
  const float x15 = HighBf16Word(xv1[3]);
  float a0 = 0.0F, a1 = 0.0F, b0 = 0.0F, b1 = 0.0F;
  a0 = fmaf(s8(qw0[0], 0U), x0, a0);
  b0 = fmaf(s8(qw1[0], 0U), x0, b0);
  a1 = fmaf(s8(qw0[0], 8U), x1, a1);
  b1 = fmaf(s8(qw1[0], 8U), x1, b1);
  a0 = fmaf(s8(qw0[0], 16U), x2, a0);
  b0 = fmaf(s8(qw1[0], 16U), x2, b0);
  a1 = fmaf(s8(qw0[0], 24U), x3, a1);
  b1 = fmaf(s8(qw1[0], 24U), x3, b1);
  a0 = fmaf(s8(qw0[1], 0U), x4, a0);
  b0 = fmaf(s8(qw1[1], 0U), x4, b0);
  a1 = fmaf(s8(qw0[1], 8U), x5, a1);
  b1 = fmaf(s8(qw1[1], 8U), x5, b1);
  a0 = fmaf(s8(qw0[1], 16U), x6, a0);
  b0 = fmaf(s8(qw1[1], 16U), x6, b0);
  a1 = fmaf(s8(qw0[1], 24U), x7, a1);
  b1 = fmaf(s8(qw1[1], 24U), x7, b1);
  a0 = fmaf(s8(qw0[2], 0U), x8, a0);
  b0 = fmaf(s8(qw1[2], 0U), x8, b0);
  a1 = fmaf(s8(qw0[2], 8U), x9, a1);
  b1 = fmaf(s8(qw1[2], 8U), x9, b1);
  a0 = fmaf(s8(qw0[2], 16U), x10, a0);
  b0 = fmaf(s8(qw1[2], 16U), x10, b0);
  a1 = fmaf(s8(qw0[2], 24U), x11, a1);
  b1 = fmaf(s8(qw1[2], 24U), x11, b1);
  a0 = fmaf(s8(qw0[3], 0U), x12, a0);
  b0 = fmaf(s8(qw1[3], 0U), x12, b0);
  a1 = fmaf(s8(qw0[3], 8U), x13, a1);
  b1 = fmaf(s8(qw1[3], 8U), x13, b1);
  a0 = fmaf(s8(qw0[3], 16U), x14, a0);
  b0 = fmaf(s8(qw1[3], 16U), x14, b0);
  a1 = fmaf(s8(qw0[3], 24U), x15, a1);
  b1 = fmaf(s8(qw1[3], 24U), x15, b1);
  out0 = a0 + a1;
  out1 = b0 + b1;
}

__device__ __forceinline__ float Q4WordDotOnly(std::uint32_t qword, Vec16 xv) {
  float d0 = 0.0F;
  float d1 = 0.0F;
  d0 = fmaf(static_cast<float>(qword & 0xFU), LowBf16Word(xv[0]), d0);
  d1 = fmaf(static_cast<float>((qword >> 4U) & 0xFU), HighBf16Word(xv[0]), d1);
  d0 = fmaf(static_cast<float>((qword >> 8U) & 0xFU), LowBf16Word(xv[1]), d0);
  d1 = fmaf(static_cast<float>((qword >> 12U) & 0xFU), HighBf16Word(xv[1]), d1);
  d0 = fmaf(static_cast<float>((qword >> 16U) & 0xFU), LowBf16Word(xv[2]), d0);
  d1 = fmaf(static_cast<float>((qword >> 20U) & 0xFU), HighBf16Word(xv[2]), d1);
  d0 = fmaf(static_cast<float>((qword >> 24U) & 0xFU), LowBf16Word(xv[3]), d0);
  d1 = fmaf(static_cast<float>((qword >> 28U) & 0xFU), HighBf16Word(xv[3]), d1);
  return d0 + d1;
}

__device__ __forceinline__ void Q4WordDotOnlyPair(std::uint32_t w0,
                                                  std::uint32_t w1, Vec16 xv,
                                                  float& out0, float& out1) {
  const float x0 = LowBf16Word(xv[0]);
  const float x1 = HighBf16Word(xv[0]);
  const float x2 = LowBf16Word(xv[1]);
  const float x3 = HighBf16Word(xv[1]);
  const float x4 = LowBf16Word(xv[2]);
  const float x5 = HighBf16Word(xv[2]);
  const float x6 = LowBf16Word(xv[3]);
  const float x7 = HighBf16Word(xv[3]);
  float a0 = 0.0F, a1 = 0.0F, b0 = 0.0F, b1 = 0.0F;
  a0 = fmaf(static_cast<float>(w0 & 0xFU), x0, a0);
  b0 = fmaf(static_cast<float>(w1 & 0xFU), x0, b0);
  a1 = fmaf(static_cast<float>((w0 >> 4U) & 0xFU), x1, a1);
  b1 = fmaf(static_cast<float>((w1 >> 4U) & 0xFU), x1, b1);
  a0 = fmaf(static_cast<float>((w0 >> 8U) & 0xFU), x2, a0);
  b0 = fmaf(static_cast<float>((w1 >> 8U) & 0xFU), x2, b0);
  a1 = fmaf(static_cast<float>((w0 >> 12U) & 0xFU), x3, a1);
  b1 = fmaf(static_cast<float>((w1 >> 12U) & 0xFU), x3, b1);
  a0 = fmaf(static_cast<float>((w0 >> 16U) & 0xFU), x4, a0);
  b0 = fmaf(static_cast<float>((w1 >> 16U) & 0xFU), x4, b0);
  a1 = fmaf(static_cast<float>((w0 >> 20U) & 0xFU), x5, a1);
  b1 = fmaf(static_cast<float>((w1 >> 20U) & 0xFU), x5, b1);
  a0 = fmaf(static_cast<float>((w0 >> 24U) & 0xFU), x6, a0);
  b0 = fmaf(static_cast<float>((w1 >> 24U) & 0xFU), x6, b0);
  a1 = fmaf(static_cast<float>((w0 >> 28U) & 0xFU), x7, a1);
  b1 = fmaf(static_cast<float>((w1 >> 28U) & 0xFU), x7, b1);
  out0 = a0 + a1;
  out1 = b0 + b1;
}

__device__ __forceinline__ float Q4GroupDotOnly(Vec16 qw, Vec16 x0, Vec16 x1,
                                                Vec16 x2, Vec16 x3) {
  return (Q4WordDotOnly(qw[0], x0) + Q4WordDotOnly(qw[1], x1)) +
         (Q4WordDotOnly(qw[2], x2) + Q4WordDotOnly(qw[3], x3));
}

__device__ __forceinline__ void Q4GroupDotOnlyPair(Vec16 qw0, Vec16 qw1,
                                                   Vec16 x0, Vec16 x1, Vec16 x2,
                                                   Vec16 x3, float& out0,
                                                   float& out1) {
  float p0, q0, p1, q1, p2, q2, p3, q3;
  Q4WordDotOnlyPair(qw0[0], qw1[0], x0, p0, q0);
  Q4WordDotOnlyPair(qw0[1], qw1[1], x1, p1, q1);
  Q4WordDotOnlyPair(qw0[2], qw1[2], x2, p2, q2);
  Q4WordDotOnlyPair(qw0[3], qw1[3], x3, p3, q3);
  out0 = (p0 + p1) + (p2 + p3);
  out1 = (q0 + q1) + (q2 + q3);
}

__device__ __forceinline__ hip_bfloat16 ApplyTextSwiGlu(float gate_val,
                                                        float up_val) {
  const float gate_bf16 = static_cast<float>(hip_bfloat16(gate_val));
  const float up_bf16 = static_cast<float>(hip_bfloat16(up_val));
  const float activated =
      static_cast<float>(hip_bfloat16(gate_bf16 / (1.0F + expf(-gate_bf16))));
  return hip_bfloat16(activated * up_bf16);
}

__launch_bounds__(kQuantBlockThreads) __global__
    void TextQuantizeBf16ToSplitQ8_0Kernel(const hip_bfloat16* __restrict__ src,
                                           std::int8_t* __restrict__ dst_qs,
                                           __half* __restrict__ dst_scales,
                                           std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWavesPerBlock) + wave;
  if (group >= total_groups) {
    return;
  }
  const std::size_t base = group * kTextQuantGroupSize;
  const float w = static_cast<float>(src[base + lane]);
  float amax = fabsf(w);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
  }
  const __half h_scale = __float2half(amax / 127.0F);
  const float scale = __half2float(h_scale);
  const float inv_scale = scale > 0.0F ? (1.0F / scale) : 0.0F;
  const int q = min(127, max(-127, static_cast<int>(rintf(w * inv_scale))));
  dst_qs[base + lane] = static_cast<std::int8_t>(q);
  if (lane == 0U) {
    dst_scales[group] = h_scale;
  }
}

__launch_bounds__(kQuantBlockThreads) __global__
    void TextQuantizeBf16ToSplitQ4_1Kernel(
        const hip_bfloat16* __restrict__ src,
        std::uint32_t* __restrict__ dst_qs_u32,
        __half2* __restrict__ dst_scales_mins, std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWavesPerBlock) + wave;
  if (group >= total_groups) {
    return;
  }
  const std::size_t base = group * kTextQuantGroupSize;
  const float w = static_cast<float>(src[base + lane]);
  float w_min = w;
  float w_max = w;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    w_min = fminf(w_min, __shfl_xor(w_min, offset, 32));
    w_max = fmaxf(w_max, __shfl_xor(w_max, offset, 32));
  }
  const __half h_scale = __float2half((w_max - w_min) / 15.0F);
  const __half h_min = __float2half(w_min);
  const float scale = __half2float(h_scale);
  const float min_val = __half2float(h_min);
  const float inv_scale = scale > 0.0F ? (1.0F / scale) : 0.0F;
  const std::uint32_t q = static_cast<std::uint32_t>(
      min(15, max(0, static_cast<int>(rintf((w - min_val) * inv_scale)))));
  std::uint32_t word = q << ((lane & 7U) * 4U);
  word |= __shfl_xor(word, 1, 32);
  word |= __shfl_xor(word, 2, 32);
  word |= __shfl_xor(word, 4, 32);
  if ((lane & 7U) == 0U) {
    dst_qs_u32[(group * 4U) + (lane >> 3U)] = word;
  }
  if (lane == 0U) {
    dst_scales_mins[group] = __halves2half2(h_scale, h_min);
  }
}

__launch_bounds__(kQuantBlockThreads) __global__
    void TextDequantSplitQ8_0ToBf16Kernel(const std::int8_t* __restrict__ qs,
                                          const __half* __restrict__ scales,
                                          hip_bfloat16* __restrict__ dst,
                                          std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWavesPerBlock) + wave;
  if (group >= total_groups) {
    return;
  }
  const std::size_t base = group * kTextQuantGroupSize;
  const float scale = __half2float(scales[group]);
  dst[base + lane] = hip_bfloat16(static_cast<float>(qs[base + lane]) * scale);
}

__launch_bounds__(kQuantBlockThreads) __global__
    void TextDequantSplitQ4_1ToBf16Kernel(
        const std::uint32_t* __restrict__ qs_u32,
        const __half2* __restrict__ scales_mins, hip_bfloat16* __restrict__ dst,
        std::size_t total_groups) {
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int wave = threadIdx.x >> 5U;
  const std::size_t group =
      (static_cast<std::size_t>(blockIdx.x) * kQuantWavesPerBlock) + wave;
  if (group >= total_groups) {
    return;
  }
  const __half2 sm = scales_mins[group];
  const float scale = __low2float(sm);
  const float min_val = __high2float(sm);
  const std::uint32_t word = qs_u32[(group * 4U) + (lane >> 3U)];
  const std::uint32_t q = (word >> ((lane & 7U) * 4U)) & 0xFU;
  dst[(group * kTextQuantGroupSize) + lane] =
      hip_bfloat16(fmaf(scale, static_cast<float>(q), min_val));
}

struct Q8DecodeGemvTensors {
  const Vec16* qs[kTextDecodeGemvMaxTensors];
  const __half* scales[kTextDecodeGemvMaxTensors];
  float* outputs[kTextDecodeGemvMaxTensors];
  std::uint32_t first_row[kTextDecodeGemvMaxTensors];
  std::uint32_t rows[kTextDecodeGemvMaxTensors];
  std::uint32_t count;
  std::uint32_t total_rows;
};

struct Q4DecodeGemvTensors {
  const Vec16* qs[kTextDecodeGemvMaxTensors];
  const __half2* scales_mins[kTextDecodeGemvMaxTensors];
  float* outputs[kTextDecodeGemvMaxTensors];
  std::uint32_t first_row[kTextDecodeGemvMaxTensors];
  std::uint32_t rows[kTextDecodeGemvMaxTensors];
  std::uint32_t count;
  std::uint32_t total_rows;
};

__launch_bounds__(kQuantB1BlockThreads, 2) __global__
    void TextQ8_0DecodeGemvKernel(Q8DecodeGemvTensors tensors,
                                  const hip_bfloat16* __restrict__ input,
                                  std::uint32_t packed_halves) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = packed_halves * 2U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(input);
  for (std::uint32_t idx = threadIdx.x; idx < k_vectors; idx += blockDim.x) {
    shared_input[idx] = input_vec[idx];
  }
  __syncthreads();

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wave = threadIdx.x >> 5U;
  const std::uint32_t row0 = ((blockIdx.x * kQuantB1WavesPerBlock) + wave) * 2U;
  if (row0 >= tensors.total_rows) {
    return;
  }
  auto find_tensor = [&](std::uint32_t r) {
    std::uint32_t t = 0U;
#pragma unroll
    for (std::uint32_t c = 1U; c < kTextDecodeGemvMaxTensors; ++c) {
      if (c < tensors.count && r >= tensors.first_row[c]) {
        t = c;
      }
    }
    return t;
  };
  const std::uint32_t t0 = find_tensor(row0);
  const std::uint32_t lrow0 = row0 - tensors.first_row[t0];
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  const bool pair_same =
      (row0 + 1U < tensors.total_rows) && (lrow0 + 1U < tensors.rows[t0]);

  if (pair_same) {
    const Vec16* qs0 =
        tensors.qs[t0] + (static_cast<std::size_t>(lrow0) * packed_halves);
    const Vec16* qs1 = qs0 + packed_halves;
    const __half* sc0 =
        tensors.scales[t0] + (static_cast<std::size_t>(lrow0) * groups_per_row);
    const __half* sc1 = sc0 + groups_per_row;
    float dot0 = 0.0F;
    float dot1 = 0.0F;
    constexpr std::uint32_t kUnroll = 4U;
    constexpr std::uint32_t kStride = 32U * kUnroll;
    std::uint32_t p = lane;
    for (; p + (kStride - 32U) < packed_halves; p += kStride) {
      Vec16 w0[kUnroll], w1[kUnroll];
      float s0[kUnroll], s1[kUnroll];
#pragma unroll
      for (std::uint32_t s = 0U; s < kUnroll; ++s) {
        const std::uint32_t idx = p + (s * 32U);
        w0[s] = qs0[idx];
        w1[s] = qs1[idx];
        s0[s] = __half2float(sc0[idx >> 1U]);
        s1[s] = __half2float(sc1[idx >> 1U]);
      }
#pragma unroll
      for (std::uint32_t s = 0U; s < kUnroll; ++s) {
        const std::uint32_t idx = p + (s * 32U);
        float d0, d1;
        Q8HalfDotPair(w0[s], w1[s], shared_input[idx * 2U],
                      shared_input[(idx * 2U) + 1U], d0, d1);
        dot0 = fmaf(s0[s], d0, dot0);
        dot1 = fmaf(s1[s], d1, dot1);
      }
    }
    for (; p < packed_halves; p += 32U) {
      float d0, d1;
      Q8HalfDotPair(qs0[p], qs1[p], shared_input[p * 2U],
                    shared_input[(p * 2U) + 1U], d0, d1);
      dot0 = fmaf(__half2float(sc0[p >> 1U]), d0, dot0);
      dot1 = fmaf(__half2float(sc1[p >> 1U]), d1, dot1);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot0 += __shfl_xor(dot0, offset, 32);
      dot1 += __shfl_xor(dot1, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[t0][lrow0] = dot0;
      tensors.outputs[t0][lrow0 + 1U] = dot1;
    }
    return;
  }

  for (std::uint32_t k = 0U; k < 2U; ++k) {
    const std::uint32_t r = row0 + k;
    if (r >= tensors.total_rows) {
      break;
    }
    const std::uint32_t t = (k == 0U) ? t0 : find_tensor(r);
    const std::uint32_t lr = r - tensors.first_row[t];
    const Vec16* qs_row =
        tensors.qs[t] + (static_cast<std::size_t>(lr) * packed_halves);
    const __half* scale_row =
        tensors.scales[t] + (static_cast<std::size_t>(lr) * groups_per_row);
    float dot = 0.0F;
    for (std::uint32_t p = lane; p < packed_halves; p += 32U) {
      dot = fmaf(__half2float(scale_row[p >> 1U]),
                 Q8HalfDot(qs_row[p], shared_input[p * 2U],
                           shared_input[(p * 2U) + 1U]),
                 dot);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor(dot, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[t][lr] = dot;
    }
  }
}

template<std::uint32_t Batch, std::uint32_t MinBlocks>
__launch_bounds__(kQuantBlockThreads, MinBlocks) __global__
    void TextQ8_0DecodeGemvBatchedKernel(
        Q8DecodeGemvTensors tensors, const hip_bfloat16* __restrict__ inputs,
        std::uint32_t packed_halves) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = packed_halves * 2U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(inputs);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantWavesPerBlock) + (threadIdx.x >> 5U);
  const bool active = row < tensors.total_rows;
  std::uint32_t tensor = 0U;
  std::uint32_t local_row = 0U;
  const Vec16* qs_row = nullptr;
  const __half* scale_row = nullptr;
  if (active) {
#pragma unroll
    for (std::uint32_t c = 1U; c < kTextDecodeGemvMaxTensors; ++c) {
      if (c < tensors.count && row >= tensors.first_row[c]) {
        tensor = c;
      }
    }
    local_row = row - tensors.first_row[tensor];
    const std::uint32_t groups_per_row = packed_halves >> 1U;
    qs_row = tensors.qs[tensor] +
             (static_cast<std::size_t>(local_row) * packed_halves);
    scale_row = tensors.scales[tensor] +
                (static_cast<std::size_t>(local_row) * groups_per_row);
  }

  float dots[Batch];
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    dots[b] = 0.0F;
  }

  constexpr std::uint32_t kTileHalves = kQuantTileGroups * 2U;  // 64
  for (std::uint32_t tile_h = 0U; tile_h < packed_halves;
       tile_h += kTileHalves) {
    const std::uint32_t tile_halves = tile_h + kTileHalves <= packed_halves
                                          ? kTileHalves
                                          : (packed_halves - tile_h);
    const std::uint32_t tile_vecs = tile_halves * 2U;
#pragma unroll
    for (std::uint32_t b = 0U; b < Batch; ++b) {
      const Vec16* src =
          input_vec + (static_cast<std::size_t>(b) * k_vectors) + (tile_h * 2U);
      Vec16* dst = shared_input + (b * kQuantTileVecs);
      for (std::uint32_t i = threadIdx.x; i < tile_vecs; i += blockDim.x) {
        dst[i] = src[i];
      }
    }
    __syncthreads();

    if (active) {
      for (std::uint32_t off = lane; off < tile_halves; off += 32U) {
        const std::uint32_t p = tile_h + off;
        const Vec16 qw = qs_row[p];
        const float sc = __half2float(scale_row[p >> 1U]);
#pragma unroll
        for (std::uint32_t b = 0U; b < Batch; ++b) {
          const Vec16* xv = shared_input + (b * kQuantTileVecs) + (off * 2U);
          dots[b] = fmaf(sc, Q8HalfDot(qw, xv[0], xv[1]), dots[b]);
        }
      }
    }
    if (tile_h + kTileHalves < packed_halves) {
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    float dot = dots[b];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor(dot, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[tensor]
                     [(static_cast<std::size_t>(b) * tensors.rows[tensor]) +
                      local_row] = dot;
    }
  }
}

__launch_bounds__(kQuantB1BlockThreads, 2) __global__
    void TextQ4_1DecodeGemvKernel(Q4DecodeGemvTensors tensors,
                                  const hip_bfloat16* __restrict__ input,
                                  std::uint32_t groups_per_row) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = groups_per_row * 4U;
  float* shared_xsum = reinterpret_cast<float*>(shared_input + k_vectors);
  const auto* input_vec = reinterpret_cast<const Vec16*>(input);
  for (std::uint32_t idx = threadIdx.x; idx < k_vectors; idx += blockDim.x) {
    const Vec16 v = input_vec[idx];
    shared_input[idx] = v;
    float s = SumVec16Bf16(v);
    s += __shfl_xor(s, 1, 32);
    s += __shfl_xor(s, 2, 32);
    if ((idx & 3U) == 0U) {
      shared_xsum[idx >> 2U] = s;
    }
  }
  __syncthreads();

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wave = threadIdx.x >> 5U;
  const std::uint32_t row0 = ((blockIdx.x * kQuantB1WavesPerBlock) + wave) * 2U;
  if (row0 >= tensors.total_rows) {
    return;
  }
  auto find_tensor = [&](std::uint32_t r) {
    std::uint32_t t = 0U;
#pragma unroll
    for (std::uint32_t c = 1U; c < kTextDecodeGemvMaxTensors; ++c) {
      if (c < tensors.count && r >= tensors.first_row[c]) {
        t = c;
      }
    }
    return t;
  };
  const std::uint32_t t0 = find_tensor(row0);
  const std::uint32_t lrow0 = row0 - tensors.first_row[t0];
  const bool pair_same =
      (row0 + 1U < tensors.total_rows) && (lrow0 + 1U < tensors.rows[t0]);

  if (pair_same) {
    const std::size_t off0 = static_cast<std::size_t>(lrow0) * groups_per_row;
    const Vec16* qs0 = tensors.qs[t0] + off0;
    const Vec16* qs1 = qs0 + groups_per_row;
    const __half2* sm0 = tensors.scales_mins[t0] + off0;
    const __half2* sm1 = sm0 + groups_per_row;
    float sum0 = 0.0F;
    float sum1 = 0.0F;
    constexpr std::uint32_t kUnroll = 2U;
    constexpr std::uint32_t kStride = 32U * kUnroll;
    std::uint32_t g = lane;
    for (; g + (kStride - 32U) < groups_per_row; g += kStride) {
      Vec16 w0[kUnroll], w1[kUnroll];
      __half2 m0[kUnroll], m1[kUnroll];
#pragma unroll
      for (std::uint32_t s = 0U; s < kUnroll; ++s) {
        const std::uint32_t idx = g + (s * 32U);
        w0[s] = qs0[idx];
        w1[s] = qs1[idx];
        m0[s] = sm0[idx];
        m1[s] = sm1[idx];
      }
#pragma unroll
      for (std::uint32_t s = 0U; s < kUnroll; ++s) {
        const std::uint32_t idx = g + (s * 32U);
        const Vec16* xv = shared_input + (idx * 4U);
        const float xs = shared_xsum[idx];
        float d0, d1;
        Q4GroupDotOnlyPair(w0[s], w1[s], xv[0], xv[1], xv[2], xv[3], d0, d1);
        sum0 =
            fmaf(__low2float(m0[s]), d0, fmaf(__high2float(m0[s]), xs, sum0));
        sum1 =
            fmaf(__low2float(m1[s]), d1, fmaf(__high2float(m1[s]), xs, sum1));
      }
    }
    for (; g < groups_per_row; g += 32U) {
      const Vec16* xv = shared_input + (g * 4U);
      const float xs = shared_xsum[g];
      const __half2 m0 = sm0[g];
      const __half2 m1 = sm1[g];
      float d0, d1;
      Q4GroupDotOnlyPair(qs0[g], qs1[g], xv[0], xv[1], xv[2], xv[3], d0, d1);
      sum0 = fmaf(__low2float(m0), d0, fmaf(__high2float(m0), xs, sum0));
      sum1 = fmaf(__low2float(m1), d1, fmaf(__high2float(m1), xs, sum1));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum0 += __shfl_xor(sum0, offset, 32);
      sum1 += __shfl_xor(sum1, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[t0][lrow0] = sum0;
      tensors.outputs[t0][lrow0 + 1U] = sum1;
    }
    return;
  }

  for (std::uint32_t k = 0U; k < 2U; ++k) {
    const std::uint32_t r = row0 + k;
    if (r >= tensors.total_rows) {
      break;
    }
    const std::uint32_t t = (k == 0U) ? t0 : find_tensor(r);
    const std::uint32_t lr = r - tensors.first_row[t];
    const std::size_t off = static_cast<std::size_t>(lr) * groups_per_row;
    const Vec16* qs_row = tensors.qs[t] + off;
    const __half2* sm_row = tensors.scales_mins[t] + off;
    float sum = 0.0F;
    for (std::uint32_t g = lane; g < groups_per_row; g += 32U) {
      const Vec16* xv = shared_input + (g * 4U);
      const __half2 sm = sm_row[g];
      const float dot = Q4GroupDotOnly(qs_row[g], xv[0], xv[1], xv[2], xv[3]);
      sum = fmaf(__low2float(sm), dot,
                 fmaf(__high2float(sm), shared_xsum[g], sum));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_xor(sum, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[t][lr] = sum;
    }
  }
}

template<std::uint32_t Batch, std::uint32_t MinBlocks>
__launch_bounds__(kQuantBlockThreads, MinBlocks) __global__
    void TextQ4_1DecodeGemvBatchedKernel(
        Q4DecodeGemvTensors tensors, const hip_bfloat16* __restrict__ inputs,
        std::uint32_t groups_per_row) {
  extern __shared__ Vec16 shared_input[];
  float* shared_xsum =
      reinterpret_cast<float*>(shared_input + (Batch * kQuantTileVecs));
  const std::uint32_t k_vectors = groups_per_row * 4U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(inputs);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantWavesPerBlock) + (threadIdx.x >> 5U);
  const bool active = row < tensors.total_rows;
  std::uint32_t tensor = 0U;
  std::uint32_t local_row = 0U;
  const Vec16* qs_row = nullptr;
  const __half2* sm_row = nullptr;
  if (active) {
#pragma unroll
    for (std::uint32_t c = 1U; c < kTextDecodeGemvMaxTensors; ++c) {
      if (c < tensors.count && row >= tensors.first_row[c]) {
        tensor = c;
      }
    }
    local_row = row - tensors.first_row[tensor];
    const std::size_t row_off =
        static_cast<std::size_t>(local_row) * groups_per_row;
    qs_row = tensors.qs[tensor] + row_off;
    sm_row = tensors.scales_mins[tensor] + row_off;
  }

  float sums[Batch];
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    sums[b] = 0.0F;
  }

  for (std::uint32_t tile_g = 0U; tile_g < groups_per_row;
       tile_g += kQuantTileGroups) {
    const std::uint32_t tile_groups =
        tile_g + kQuantTileGroups <= groups_per_row ? kQuantTileGroups
                                                    : (groups_per_row - tile_g);
    const std::uint32_t tile_vecs = tile_groups * 4U;
#pragma unroll
    for (std::uint32_t b = 0U; b < Batch; ++b) {
      const Vec16* src =
          input_vec + (static_cast<std::size_t>(b) * k_vectors) + (tile_g * 4U);
      Vec16* dst = shared_input + (b * kQuantTileVecs);
      float* dst_sum = shared_xsum + (b * kQuantTileGroups);
      for (std::uint32_t i = threadIdx.x; i < tile_vecs; i += blockDim.x) {
        const Vec16 v = src[i];
        dst[i] = v;
        float s = SumVec16Bf16(v);
        s += __shfl_xor(s, 1, 32);
        s += __shfl_xor(s, 2, 32);
        if ((i & 3U) == 0U) {
          dst_sum[i >> 2U] = s;
        }
      }
    }
    __syncthreads();

    if (active && lane < tile_groups) {
      const std::uint32_t g = tile_g + lane;
      const Vec16 qw = qs_row[g];
      const __half2 sm = sm_row[g];
      const float scale = __low2float(sm);
      const float min_val = __high2float(sm);
#pragma unroll
      for (std::uint32_t b = 0U; b < Batch; ++b) {
        const Vec16* xv = shared_input + (b * kQuantTileVecs) + (lane * 4U);
        const float dot = Q4GroupDotOnly(qw, xv[0], xv[1], xv[2], xv[3]);
        sums[b] = fmaf(
            scale, dot,
            fmaf(min_val, shared_xsum[(b * kQuantTileGroups) + lane], sums[b]));
      }
    }
    if (tile_g + kQuantTileGroups < groups_per_row) {
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    float sum = sums[b];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_xor(sum, offset, 32);
    }
    if (lane == 0U) {
      tensors.outputs[tensor]
                     [(static_cast<std::size_t>(b) * tensors.rows[tensor]) +
                      local_row] = sum;
    }
  }
}

__launch_bounds__(kQuantB1BlockThreads, 2) __global__
    void TextQ8_0DecodeSwiGluKernel(const Vec16* __restrict__ gate_qs,
                                    const __half* __restrict__ gate_scales,
                                    const Vec16* __restrict__ up_qs,
                                    const __half* __restrict__ up_scales,
                                    const hip_bfloat16* __restrict__ input,
                                    hip_bfloat16* __restrict__ output,
                                    std::uint32_t rows,
                                    std::uint32_t packed_halves) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = packed_halves * 2U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(input);
  for (std::uint32_t idx = threadIdx.x; idx < k_vectors; idx += blockDim.x) {
    shared_input[idx] = input_vec[idx];
  }
  __syncthreads();

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantB1WavesPerBlock) + (threadIdx.x >> 5U);
  if (row >= rows) {
    return;
  }
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  const Vec16* gq_row =
      gate_qs + (static_cast<std::size_t>(row) * packed_halves);
  const __half* gs_row =
      gate_scales + (static_cast<std::size_t>(row) * groups_per_row);
  const Vec16* uq_row = up_qs + (static_cast<std::size_t>(row) * packed_halves);
  const __half* us_row =
      up_scales + (static_cast<std::size_t>(row) * groups_per_row);

  float g_sum = 0.0F;
  float u_sum = 0.0F;
  constexpr std::uint32_t kUnroll = 4U;
  constexpr std::uint32_t kStride = 32U * kUnroll;
  std::uint32_t p = lane;
  for (; p + (kStride - 32U) < packed_halves; p += kStride) {
    Vec16 gqw[kUnroll], uqw[kUnroll];
    float gsc[kUnroll], usc[kUnroll];
#pragma unroll
    for (std::uint32_t s = 0U; s < kUnroll; ++s) {
      const std::uint32_t idx = p + (s * 32U);
      gqw[s] = gq_row[idx];
      uqw[s] = uq_row[idx];
      gsc[s] = __half2float(gs_row[idx >> 1U]);
      usc[s] = __half2float(us_row[idx >> 1U]);
    }
#pragma unroll
    for (std::uint32_t s = 0U; s < kUnroll; ++s) {
      const std::uint32_t idx = p + (s * 32U);
      float gd, ud;
      Q8HalfDotPair(gqw[s], uqw[s], shared_input[idx * 2U],
                    shared_input[(idx * 2U) + 1U], gd, ud);
      g_sum = fmaf(gsc[s], gd, g_sum);
      u_sum = fmaf(usc[s], ud, u_sum);
    }
  }
  for (; p < packed_halves; p += 32U) {
    float gd, ud;
    Q8HalfDotPair(gq_row[p], uq_row[p], shared_input[p * 2U],
                  shared_input[(p * 2U) + 1U], gd, ud);
    g_sum = fmaf(__half2float(gs_row[p >> 1U]), gd, g_sum);
    u_sum = fmaf(__half2float(us_row[p >> 1U]), ud, u_sum);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g_sum += __shfl_xor(g_sum, offset, 32);
    u_sum += __shfl_xor(u_sum, offset, 32);
  }
  if (lane == 0U) {
    output[row] = ApplyTextSwiGlu(g_sum, u_sum);
  }
}

template<std::uint32_t Batch, std::uint32_t MinBlocks>
__launch_bounds__(kQuantBlockThreads, MinBlocks) __global__
    void TextQ8_0DecodeSwiGluBatchedKernel(
        const Vec16* __restrict__ gate_qs,
        const __half* __restrict__ gate_scales, const Vec16* __restrict__ up_qs,
        const __half* __restrict__ up_scales,
        const hip_bfloat16* __restrict__ inputs,
        hip_bfloat16* __restrict__ output, std::uint32_t rows,
        std::uint32_t packed_halves) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = packed_halves * 2U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(inputs);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantWavesPerBlock) + (threadIdx.x >> 5U);
  const bool active = row < rows;
  const std::uint32_t groups_per_row = packed_halves >> 1U;
  const Vec16* gq_row =
      active ? gate_qs + (static_cast<std::size_t>(row) * packed_halves)
             : nullptr;
  const __half* gs_row =
      active ? gate_scales + (static_cast<std::size_t>(row) * groups_per_row)
             : nullptr;
  const Vec16* uq_row =
      active ? up_qs + (static_cast<std::size_t>(row) * packed_halves)
             : nullptr;
  const __half* us_row =
      active ? up_scales + (static_cast<std::size_t>(row) * groups_per_row)
             : nullptr;

  float g_sums[Batch];
  float u_sums[Batch];
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    g_sums[b] = 0.0F;
    u_sums[b] = 0.0F;
  }

  constexpr std::uint32_t kTileHalves = kQuantTileGroups * 2U;
  for (std::uint32_t tile_h = 0U; tile_h < packed_halves;
       tile_h += kTileHalves) {
    const std::uint32_t tile_halves = tile_h + kTileHalves <= packed_halves
                                          ? kTileHalves
                                          : (packed_halves - tile_h);
    const std::uint32_t tile_vecs = tile_halves * 2U;
#pragma unroll
    for (std::uint32_t b = 0U; b < Batch; ++b) {
      const Vec16* src =
          input_vec + (static_cast<std::size_t>(b) * k_vectors) + (tile_h * 2U);
      Vec16* dst = shared_input + (b * kQuantTileVecs);
      for (std::uint32_t i = threadIdx.x; i < tile_vecs; i += blockDim.x) {
        dst[i] = src[i];
      }
    }
    __syncthreads();

    if (active) {
      for (std::uint32_t off = lane; off < tile_halves; off += 32U) {
        const std::uint32_t p = tile_h + off;
        const Vec16 gqw = gq_row[p];
        const Vec16 uqw = uq_row[p];
        const float gsc = __half2float(gs_row[p >> 1U]);
        const float usc = __half2float(us_row[p >> 1U]);
#pragma unroll
        for (std::uint32_t b = 0U; b < Batch; ++b) {
          const Vec16* xv = shared_input + (b * kQuantTileVecs) + (off * 2U);
          const Vec16 x0 = xv[0];
          const Vec16 x1 = xv[1];
          g_sums[b] = fmaf(gsc, Q8HalfDot(gqw, x0, x1), g_sums[b]);
          u_sums[b] = fmaf(usc, Q8HalfDot(uqw, x0, x1), u_sums[b]);
        }
      }
    }
    if (tile_h + kTileHalves < packed_halves) {
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    float gs = g_sums[b];
    float us = u_sums[b];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gs += __shfl_xor(gs, offset, 32);
      us += __shfl_xor(us, offset, 32);
    }
    if (lane == 0U) {
      output[(static_cast<std::size_t>(b) * rows) + row] =
          ApplyTextSwiGlu(gs, us);
    }
  }
}

__launch_bounds__(kQuantB1BlockThreads, 2) __global__
    void TextQ4_1DecodeSwiGluKernel(const Vec16* __restrict__ gate_qs,
                                    const __half2* __restrict__ gate_sm,
                                    const Vec16* __restrict__ up_qs,
                                    const __half2* __restrict__ up_sm,
                                    const hip_bfloat16* __restrict__ input,
                                    hip_bfloat16* __restrict__ output,
                                    std::uint32_t rows,
                                    std::uint32_t groups_per_row) {
  extern __shared__ Vec16 shared_input[];
  const std::uint32_t k_vectors = groups_per_row * 4U;
  float* shared_xsum = reinterpret_cast<float*>(shared_input + k_vectors);
  const auto* input_vec = reinterpret_cast<const Vec16*>(input);
  for (std::uint32_t idx = threadIdx.x; idx < k_vectors; idx += blockDim.x) {
    const Vec16 v = input_vec[idx];
    shared_input[idx] = v;
    float s = SumVec16Bf16(v);
    s += __shfl_xor(s, 1, 32);
    s += __shfl_xor(s, 2, 32);
    if ((idx & 3U) == 0U) {
      shared_xsum[idx >> 2U] = s;
    }
  }
  __syncthreads();

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantB1WavesPerBlock) + (threadIdx.x >> 5U);
  if (row >= rows) {
    return;
  }
  const std::size_t row_off = static_cast<std::size_t>(row) * groups_per_row;
  const Vec16* gq_row = gate_qs + row_off;
  const __half2* gsm_row = gate_sm + row_off;
  const Vec16* uq_row = up_qs + row_off;
  const __half2* usm_row = up_sm + row_off;

  float g_sum = 0.0F;
  float u_sum = 0.0F;
  constexpr std::uint32_t kUnroll = 2U;
  constexpr std::uint32_t kStride = 32U * kUnroll;
  std::uint32_t g = lane;
  for (; g + (kStride - 32U) < groups_per_row; g += kStride) {
    Vec16 gqw[kUnroll], uqw[kUnroll];
    __half2 gsm[kUnroll], usm[kUnroll];
#pragma unroll
    for (std::uint32_t s = 0U; s < kUnroll; ++s) {
      const std::uint32_t idx = g + (s * 32U);
      gqw[s] = gq_row[idx];
      uqw[s] = uq_row[idx];
      gsm[s] = gsm_row[idx];
      usm[s] = usm_row[idx];
    }
#pragma unroll
    for (std::uint32_t s = 0U; s < kUnroll; ++s) {
      const std::uint32_t idx = g + (s * 32U);
      const Vec16* xv = shared_input + (idx * 4U);
      const float xs = shared_xsum[idx];
      float gdot, udot;
      Q4GroupDotOnlyPair(gqw[s], uqw[s], xv[0], xv[1], xv[2], xv[3], gdot,
                         udot);
      g_sum = fmaf(__low2float(gsm[s]), gdot,
                   fmaf(__high2float(gsm[s]), xs, g_sum));
      u_sum = fmaf(__low2float(usm[s]), udot,
                   fmaf(__high2float(usm[s]), xs, u_sum));
    }
  }
  for (; g < groups_per_row; g += 32U) {
    const Vec16* xv = shared_input + (g * 4U);
    const float xs = shared_xsum[g];
    const __half2 gsm = gsm_row[g];
    const __half2 usm = usm_row[g];
    float gdot, udot;
    Q4GroupDotOnlyPair(gq_row[g], uq_row[g], xv[0], xv[1], xv[2], xv[3], gdot,
                       udot);
    g_sum = fmaf(__low2float(gsm), gdot, fmaf(__high2float(gsm), xs, g_sum));
    u_sum = fmaf(__low2float(usm), udot, fmaf(__high2float(usm), xs, u_sum));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g_sum += __shfl_xor(g_sum, offset, 32);
    u_sum += __shfl_xor(u_sum, offset, 32);
  }
  if (lane == 0U) {
    output[row] = ApplyTextSwiGlu(g_sum, u_sum);
  }
}

template<std::uint32_t Batch, std::uint32_t MinBlocks>
__launch_bounds__(kQuantBlockThreads, MinBlocks) __global__
    void TextQ4_1DecodeSwiGluBatchedKernel(
        const Vec16* __restrict__ gate_qs, const __half2* __restrict__ gate_sm,
        const Vec16* __restrict__ up_qs, const __half2* __restrict__ up_sm,
        const hip_bfloat16* __restrict__ inputs,
        hip_bfloat16* __restrict__ output, std::uint32_t rows,
        std::uint32_t groups_per_row) {
  extern __shared__ Vec16 shared_input[];
  float* shared_xsum =
      reinterpret_cast<float*>(shared_input + (Batch * kQuantTileVecs));
  const std::uint32_t k_vectors = groups_per_row * 4U;
  const auto* input_vec = reinterpret_cast<const Vec16*>(inputs);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t row =
      (blockIdx.x * kQuantWavesPerBlock) + (threadIdx.x >> 5U);
  const bool active = row < rows;
  const std::size_t row_off = static_cast<std::size_t>(row) * groups_per_row;
  const Vec16* gq_row = active ? gate_qs + row_off : nullptr;
  const __half2* gsm_row = active ? gate_sm + row_off : nullptr;
  const Vec16* uq_row = active ? up_qs + row_off : nullptr;
  const __half2* usm_row = active ? up_sm + row_off : nullptr;

  float g_sums[Batch];
  float u_sums[Batch];
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    g_sums[b] = 0.0F;
    u_sums[b] = 0.0F;
  }

  for (std::uint32_t tile_g = 0U; tile_g < groups_per_row;
       tile_g += kQuantTileGroups) {
    const std::uint32_t tile_groups =
        tile_g + kQuantTileGroups <= groups_per_row ? kQuantTileGroups
                                                    : (groups_per_row - tile_g);
    const std::uint32_t tile_vecs = tile_groups * 4U;
#pragma unroll
    for (std::uint32_t b = 0U; b < Batch; ++b) {
      const Vec16* src =
          input_vec + (static_cast<std::size_t>(b) * k_vectors) + (tile_g * 4U);
      Vec16* dst = shared_input + (b * kQuantTileVecs);
      float* dst_sum = shared_xsum + (b * kQuantTileGroups);
      for (std::uint32_t i = threadIdx.x; i < tile_vecs; i += blockDim.x) {
        const Vec16 v = src[i];
        dst[i] = v;
        float s = SumVec16Bf16(v);
        s += __shfl_xor(s, 1, 32);
        s += __shfl_xor(s, 2, 32);
        if ((i & 3U) == 0U) {
          dst_sum[i >> 2U] = s;
        }
      }
    }
    __syncthreads();

    if (active && lane < tile_groups) {
      const std::uint32_t g = tile_g + lane;
      const Vec16 gqw = gq_row[g];
      const Vec16 uqw = uq_row[g];
      const __half2 gsm = gsm_row[g];
      const __half2 usm = usm_row[g];
      const float g_scale = __low2float(gsm);
      const float g_min = __high2float(gsm);
      const float u_scale = __low2float(usm);
      const float u_min = __high2float(usm);
#pragma unroll
      for (std::uint32_t b = 0U; b < Batch; ++b) {
        const Vec16* xv = shared_input + (b * kQuantTileVecs) + (lane * 4U);
        const Vec16 x0 = xv[0];
        const Vec16 x1 = xv[1];
        const Vec16 x2 = xv[2];
        const Vec16 x3 = xv[3];
        const float xs = shared_xsum[(b * kQuantTileGroups) + lane];
        g_sums[b] = fmaf(g_scale, Q4GroupDotOnly(gqw, x0, x1, x2, x3),
                         fmaf(g_min, xs, g_sums[b]));
        u_sums[b] = fmaf(u_scale, Q4GroupDotOnly(uqw, x0, x1, x2, x3),
                         fmaf(u_min, xs, u_sums[b]));
      }
    }
    if (tile_g + kQuantTileGroups < groups_per_row) {
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
#pragma unroll
  for (std::uint32_t b = 0U; b < Batch; ++b) {
    float gs = g_sums[b];
    float us = u_sums[b];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gs += __shfl_xor(gs, offset, 32);
      us += __shfl_xor(us, offset, 32);
    }
    if (lane == 0U) {
      output[(static_cast<std::size_t>(b) * rows) + row] =
          ApplyTextSwiGlu(gs, us);
    }
  }
}

using WmmaV16Bf16 = __attribute__((ext_vector_type(16))) short;
using WmmaV8F32 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ WmmaV8F32 WmmaBf16(WmmaV16Bf16 a, WmmaV16Bf16 b,
                                              WmmaV8F32 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ short FloatToBf16Short(float v) {
  const std::uint32_t u = __float_as_uint(v);
  const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<short>(rounded >> 16U);
}

__device__ __forceinline__ void StoreSwizzled16Bf16(short* dst, uint4 lo,
                                                    uint4 hi,
                                                    unsigned int row) {
  const unsigned int shift = (row ^ (row >> 2U)) & 1U;
  reinterpret_cast<uint4*>(dst)[shift] = lo;
  reinterpret_cast<uint4*>(dst)[shift ^ 1U] = hi;
}

__device__ __forceinline__ WmmaV16Bf16 LoadSwizzled16Bf16(const short* src) {
  union {
    WmmaV16Bf16 f;
    uint4 q[2];
  } bits;
  const unsigned int row = threadIdx.x & 15U;
  const unsigned int shift = (row ^ (row >> 2U)) & 1U;
  bits.q[0] = reinterpret_cast<const uint4*>(src)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(src)[shift ^ 1U];
  return bits.f;
}

__device__ __forceinline__ uint4 UnpackQ4Word8ToBf16(std::uint32_t word,
                                                     float scale,
                                                     float min_val) {
  union {
    short h[8];
    uint4 u;
  } out;
#pragma unroll
  for (unsigned int j = 0U; j < 8U; ++j) {
    const float q = static_cast<float>((word >> (j * 4U)) & 0xFU);
    out.h[j] = FloatToBf16Short(fmaf(scale, q, min_val));
  }
  return out.u;
}

__device__ __forceinline__ uint4 UnpackQ8TwoWords8ToBf16(std::uint32_t w0,
                                                         std::uint32_t w1,
                                                         float scale) {
  union {
    short h[8];
    uint4 u;
  } out;
#pragma unroll
  for (unsigned int j = 0U; j < 4U; ++j) {
    const int q0 = static_cast<std::int8_t>((w0 >> (j * 8U)) & 0xFFU);
    const int q1 = static_cast<std::int8_t>((w1 >> (j * 8U)) & 0xFFU);
    out.h[j] = FloatToBf16Short(static_cast<float>(q0) * scale);
    out.h[j + 4U] = FloatToBf16Short(static_cast<float>(q1) * scale);
  }
  return out.u;
}

// Fused split-scale Q4_1 / Q8_0 -> RDNA 3.5 BF16-WMMA prefill GEMM.
// Each block computes BM=128 physical weight rows x BN tokens (32 or 64)
// across K64 stages (2 quant groups of 32 = 4 K16 WMMA slices) using 8 waves
// (WM=4 x WN=2 = 256 threads). When PairedSwiGlu is true, BM=128 interleaves
// 64 logical Gate rows and 64 matching Up rows in adjacent 16-row fragments so
// each wave owns both Gate and Up accumulators and writes BF16 SwiGLU directly.
template<int BN, bool IsQ4, bool PairedSwiGlu>
__launch_bounds__(256) __global__ void TextQuantPrefillWmmaKernel(
    const Vec16* __restrict__ qs, const void* __restrict__ scales,
    const Vec16* __restrict__ up_qs, const void* __restrict__ up_scales,
    const short* __restrict__ inputs, void* __restrict__ output,
    std::size_t batch, std::size_t rows, std::size_t columns) {
  constexpr int kBM = 128;
  constexpr int kWM = 4;
  constexpr int kWN = 2;
  constexpr int kRS = kBM / 16;    // 8
  constexpr int kTS = BN / 16;     // 2 or 4
  constexpr int kWRS = kRS / kWM;  // 2
  constexpr int kWTS = kTS / kWN;  // 1 or 2
  static_assert(BN == 32 || BN == 64);

  __shared__ __attribute__((aligned(16))) short s_a[4][kRS][16][16];
  __shared__ __attribute__((aligned(16))) short s_b[4][kTS][16][16];

  const unsigned int tid = threadIdx.x;
  const unsigned int wave = tid >> 5U;
  const unsigned int lane = tid & 31U;
  const unsigned int sl = lane & 15U;
  const unsigned int hi = lane >> 4U;
  const unsigned int wr = wave / kWN;
  const unsigned int wt = wave % kWN;

  // Group 8 adjacent row tiles to keep input activations hot in L2 cache.
  constexpr unsigned int kGroupShift = 3U;
  constexpr unsigned int kGroup = 1U << kGroupShift;
  const unsigned int first_row_tile = (blockIdx.y >> kGroupShift)
                                      << kGroupShift;
  const unsigned int within =
      ((blockIdx.y & (kGroup - 1U)) * gridDim.x) + blockIdx.x;
  const unsigned int group_rows = min(kGroup, gridDim.y - first_row_tile);
  const unsigned int row_tile = first_row_tile + (within % group_rows);
  const unsigned int token_tile = within / group_rows;

  const std::size_t r_block =
      static_cast<std::size_t>(row_tile) * (PairedSwiGlu ? 64U : 128U);
  const std::size_t t_block = static_cast<std::size_t>(token_tile) * BN;
  const std::size_t groups_per_row = columns / kTextQuantGroupSize;

  const unsigned int phys_row = tid >> 1U;
  const unsigned int g_sub = tid & 1U;
  const bool is_up = PairedSwiGlu && ((phys_row & 16U) != 0U);
  const std::size_t logical_row =
      r_block + (PairedSwiGlu ? (((phys_row >> 5U) << 4U) + (phys_row & 15U))
                              : static_cast<std::size_t>(phys_row));
  const std::size_t row_clamped =
      logical_row < rows ? logical_row : (rows - 1U);

  const Vec16* qs_src = is_up ? up_qs : qs;
  const void* sc_src = is_up ? up_scales : scales;
  const Vec16* w_qs_row =
      qs_src + (row_clamped * groups_per_row * (IsQ4 ? 1U : 2U));
  const __half2* w_q4_sm_row = IsQ4 ? (static_cast<const __half2*>(sc_src) +
                                       (row_clamped * groups_per_row))
                                    : nullptr;
  const __half* w_q8_s_row = !IsQ4 ? (static_cast<const __half*>(sc_src) +
                                      (row_clamped * groups_per_row))
                                   : nullptr;

  const unsigned int b_tok = tid >> 2U;
  const unsigned int b_ks = tid & 3U;
  const bool b_active = (BN == 64) || (tid < 128U);
  const std::size_t tok_clamped =
      (t_block + b_tok) < batch ? (t_block + b_tok) : (batch - 1U);
  const short* x_row = inputs + (tok_clamped * columns);

  WmmaV8F32 acc[kWRS][kWTS] = {};

  Vec16 raw_q0{};
  Vec16 raw_q1{};
  __half2 raw_sm{};
  __half raw_s{};
  bool raw_a_valid = false;
  uint4 rb0 = make_uint4(0U, 0U, 0U, 0U);
  uint4 rb1 = make_uint4(0U, 0U, 0U, 0U);

  const auto fetch = [&](std::size_t g0) {
    const std::size_t g = g0 + g_sub;
    raw_a_valid = g < groups_per_row;
    if (raw_a_valid) {
      if constexpr (IsQ4) {
        raw_q0 = w_qs_row[g];
        raw_sm = w_q4_sm_row[g];
      } else {
        raw_q0 = w_qs_row[g * 2U];
        raw_q1 = w_qs_row[(g * 2U) + 1U];
        raw_s = w_q8_s_row[g];
      }
    }
    if (b_active) {
      const std::size_t col =
          (g0 * kTextQuantGroupSize) + (static_cast<std::size_t>(b_ks) * 16U);
      if (col < columns) {
        rb0 = *reinterpret_cast<const uint4*>(x_row + col);
        rb1 = *reinterpret_cast<const uint4*>(x_row + col + 8U);
      } else {
        rb0 = make_uint4(0U, 0U, 0U, 0U);
        rb1 = make_uint4(0U, 0U, 0U, 0U);
      }
    }
  };

  const auto commit = [&]() {
    const unsigned int ks0 = g_sub * 2U;
    const unsigned int ks1 = ks0 + 1U;
    const unsigned int placed0 = phys_row ^ ks0;
    const unsigned int placed1 = phys_row ^ ks1;
    short* dst0 = &s_a[ks0][placed0 >> 4U][placed0 & 15U][0];
    short* dst1 = &s_a[ks1][placed1 >> 4U][placed1 & 15U][0];
    if (raw_a_valid) {
      if constexpr (IsQ4) {
        const float scale = __low2float(raw_sm);
        const float min_val = __high2float(raw_sm);
        StoreSwizzled16Bf16(
            dst0, UnpackQ4Word8ToBf16(raw_q0[0], scale, min_val),
            UnpackQ4Word8ToBf16(raw_q0[1], scale, min_val), phys_row);
        StoreSwizzled16Bf16(
            dst1, UnpackQ4Word8ToBf16(raw_q0[2], scale, min_val),
            UnpackQ4Word8ToBf16(raw_q0[3], scale, min_val), phys_row);
      } else {
        const float scale = __half2float(raw_s);
        StoreSwizzled16Bf16(
            dst0, UnpackQ8TwoWords8ToBf16(raw_q0[0], raw_q0[1], scale),
            UnpackQ8TwoWords8ToBf16(raw_q0[2], raw_q0[3], scale), phys_row);
        StoreSwizzled16Bf16(
            dst1, UnpackQ8TwoWords8ToBf16(raw_q1[0], raw_q1[1], scale),
            UnpackQ8TwoWords8ToBf16(raw_q1[2], raw_q1[3], scale), phys_row);
      }
    } else {
      const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
      StoreSwizzled16Bf16(dst0, zero, zero, phys_row);
      StoreSwizzled16Bf16(dst1, zero, zero, phys_row);
    }
    if (b_active) {
      const unsigned int placed_b = b_tok ^ b_ks;
      StoreSwizzled16Bf16(&s_b[b_ks][placed_b >> 4U][placed_b & 15U][0], rb0,
                          rb1, b_tok);
    }
  };

  fetch(0U);
  for (std::size_t g0 = 0U; g0 < groups_per_row; g0 += 2U) {
    commit();
    __syncthreads();
    if (g0 + 2U < groups_per_row) {
      fetch(g0 + 2U);
    }
#pragma unroll
    for (unsigned int ks = 0U; ks < 4U; ++ks) {
      struct Fragment {
        WmmaV16Bf16 v;
      } a[kWRS];
#pragma unroll
      for (int i = 0; i < kWRS; ++i) {
        a[i].v = LoadSwizzled16Bf16(&s_a[ks][(wr * kWRS) + i][sl ^ ks][0]);
      }
#pragma unroll
      for (int j = 0; j < kWTS; ++j) {
        const WmmaV16Bf16 b =
            LoadSwizzled16Bf16(&s_b[ks][(wt * kWTS) + j][sl ^ ks][0]);
#pragma unroll
        for (int i = 0; i < kWRS; ++i) {
          acc[i][j] = WmmaBf16(b, a[i].v, acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (PairedSwiGlu) {
    auto* out_bf16 = static_cast<hip_bfloat16*>(output);
    const std::size_t row = r_block + (static_cast<std::size_t>(wr) * 16U) + sl;
    if (row < rows) {
#pragma unroll
      for (int j = 0; j < kWTS; ++j) {
        const std::size_t t0 =
            t_block + (static_cast<std::size_t>((wt * kWTS) + j) * 16U);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const std::size_t token =
              t0 + (static_cast<std::size_t>(l) * 2U) + hi;
          if (token < batch) {
            out_bf16[(token * rows) + row] =
                ApplyTextSwiGlu(acc[0][j][l], acc[1][j][l]);
          }
        }
      }
    }
  } else {
    auto* out_f32 = static_cast<float*>(output);
#pragma unroll
    for (int i = 0; i < kWRS; ++i) {
      const std::size_t row =
          r_block + (static_cast<std::size_t>((wr * kWRS) + i) * 16U) + sl;
      if (row < rows) {
#pragma unroll
        for (int j = 0; j < kWTS; ++j) {
          const std::size_t t0 =
              t_block + (static_cast<std::size_t>((wt * kWTS) + j) * 16U);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const std::size_t token =
                t0 + (static_cast<std::size_t>(l) * 2U) + hi;
            if (token < batch) {
              out_f32[(token * rows) + row] = acc[i][j][l];
            }
          }
        }
      }
    }
  }
}

}  // namespace

bool LaunchTextQkNormRoPE(float* query, float* key, float* value,
                          const float* query_weight, const float* key_weight,
                          std::size_t batch_size, std::uint32_t num_heads,
                          std::uint32_t num_key_value_heads,
                          std::uint32_t head_dim, std::uint32_t start_position,
                          float rope_theta, float epsilon, float* key_cache,
                          float* value_cache, std::uint32_t layer_index,
                          std::uint32_t max_context, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 128;
  if (batch_size == 0U || num_heads == 0U || num_key_value_heads == 0U ||
      head_dim == 0U || head_dim > kThreads || head_dim % 2U != 0U ||
      (key_cache != nullptr &&
       (value_cache == nullptr || start_position + batch_size > max_context))) {
    return false;
  }
  const dim3 grid(num_heads, static_cast<unsigned int>(batch_size));
  TextQkNormRoPEKernel<kThreads><<<grid, kThreads, 0, stream>>>(
      query, key, value, query_weight, key_weight, batch_size, num_heads,
      num_key_value_heads, head_dim, start_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context);
  return true;
}

bool LaunchTextQkNormRoPEIndirectPos(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    const std::uint32_t* device_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 128;
  if (device_position == nullptr || num_heads == 0U ||
      num_key_value_heads == 0U || head_dim == 0U || head_dim > kThreads ||
      head_dim % 2U != 0U || (key_cache != nullptr && value_cache == nullptr)) {
    return false;
  }
  TextQkNormRoPEIndirectPosKernel<kThreads><<<num_heads, kThreads, 0, stream>>>(
      query, key, value, query_weight, key_weight, num_heads,
      num_key_value_heads, head_dim, device_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context);
  return true;
}

bool LaunchTextQkNormRoPEBatched(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, const TextSlotAttentionArgs& slot_args,
    std::uint32_t layer_index, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 128;
  if (slot_args.slots == 0U || slot_args.slots > kTextMaxBatchSlots ||
      num_heads == 0U || num_key_value_heads == 0U || head_dim == 0U ||
      head_dim > kThreads || head_dim % 2U != 0U) {
    return false;
  }
  for (std::uint32_t slot = 0U; slot < slot_args.slots; ++slot) {
    if (slot_args.positions[slot] >= slot_args.capacities[slot] ||
        (slot_args.key_caches[slot] != nullptr &&
         slot_args.value_caches[slot] == nullptr)) {
      return false;
    }
  }
  const dim3 grid(num_heads, slot_args.slots);
  TextQkNormRoPEBatchedKernel<kThreads><<<grid, kThreads, 0, stream>>>(
      query, key, value, query_weight, key_weight, num_heads,
      num_key_value_heads, head_dim, rope_theta, epsilon, slot_args,
      layer_index);
  return true;
}

void LaunchTextRMSNorm(const float* input, const float* weight,
                       void* output_bfloat16, std::size_t batch_size,
                       std::size_t dimension, float epsilon,
                       hipStream_t stream) {
  if (batch_size == 0U || dimension == 0U) {
    return;
  }
  TextRMSNormKernel<<<static_cast<unsigned int>(batch_size), 256, 0, stream>>>(
      input, weight, static_cast<hip_bfloat16*>(output_bfloat16), batch_size,
      dimension, epsilon);
}

void LaunchTextResidualAddRMSNorm(float* hidden, const float* update,
                                  const float* weight, void* output_bfloat16,
                                  std::size_t batch_size, std::size_t dimension,
                                  float epsilon, hipStream_t stream) {
  if (batch_size == 0U || dimension == 0U) {
    return;
  }
  TextResidualAddRMSNormKernel<<<static_cast<unsigned int>(batch_size), 256, 0,
                                 stream>>>(
      hidden, update, weight, static_cast<hip_bfloat16*>(output_bfloat16),
      batch_size, dimension, epsilon);
}

void LaunchTextSwiGLU(const float* gate, const float* up, void* output_bfloat16,
                      std::size_t count, hipStream_t stream) {
  if (count == 0U) {
    return;
  }
  TextSwiGLUKernel<<<Grid(count), 256, 0, stream>>>(
      gate, up, static_cast<hip_bfloat16*>(output_bfloat16), count);
}

void LaunchTextRoundBfloat16(float* values, std::size_t count,
                             hipStream_t stream) {
  if (count != 0U) {
    RoundBfloat16Kernel<<<Grid(count), 256, 0, stream>>>(values, count);
  }
}

void LaunchTextBfloat16ToFloat(const void* input_bfloat16, float* output,
                               std::size_t count, hipStream_t stream) {
  if (count != 0U) {
    Bfloat16ToFloatKernel<<<Grid(count), 256, 0, stream>>>(
        static_cast<const hip_bfloat16*>(input_bfloat16), output, count);
  }
}

void LaunchTextEmbeddingLookup(const void* table_bfloat16,
                               const std::uint32_t* token_ids, float* output,
                               std::size_t batch_size, std::size_t hidden_size,
                               hipStream_t stream) {
  if (batch_size == 0U || hidden_size == 0U) {
    return;
  }
  constexpr unsigned int kBlock = 256;
  const dim3 grid(
      static_cast<unsigned int>((hidden_size + kBlock - 1U) / kBlock),
      static_cast<unsigned int>(batch_size));
  TextEmbeddingLookupKernel<<<grid, kBlock, 0, stream>>>(
      static_cast<const hip_bfloat16*>(table_bfloat16), token_ids, output,
      batch_size, hidden_size);
}

void LaunchTextRowGemv(const void* weights_bfloat16, const float* input,
                       float* output, std::size_t rows, std::size_t columns,
                       hipStream_t stream) {
  if (rows == 0U || columns == 0U) {
    return;
  }
  constexpr std::uint32_t kWaves = 4;
  const auto blocks = static_cast<unsigned int>((rows + kWaves - 1U) / kWaves);
  TextRowGemvKernel<kWaves><<<blocks, kWaves * 32, 0, stream>>>(
      static_cast<const hip_bfloat16*>(weights_bfloat16), input, output, rows,
      columns);
}

void LaunchTextBatchedAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t start_position, std::size_t tokens, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, hipStream_t stream) {
  if (tokens == 0U || num_heads == 0U || num_key_value_heads == 0U) {
    return;
  }
  const dim3 grid(num_heads, static_cast<unsigned int>(tokens));
  const std::size_t sequence =
      static_cast<std::size_t>(start_position) + tokens;
  TextBatchedAttentionKernel<<<grid, 256, sequence * sizeof(float), stream>>>(
      query, key_cache, value_cache, out_context,
      static_cast<hip_bfloat16*>(out_context_bfloat16), layer_index,
      start_position, tokens, max_context, num_heads, num_key_value_heads,
      head_dim);
}

bool LaunchTextDecodeAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t position, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    hipStream_t stream) {
  const std::size_t sequence = static_cast<std::size_t>(position) + 1U;
  if (query == nullptr || key_cache == nullptr || value_cache == nullptr ||
      out_context == nullptr || num_heads == 0U || num_key_value_heads == 0U ||
      head_dim == 0U || head_dim % 4U != 0U ||
      head_dim > kDecodeAttentionThreads ||
      num_heads % num_key_value_heads != 0U || sequence > max_context ||
      sequence < kDecodeAttentionMinSequence) {
    return false;
  }
  TextDecodeAttentionKernel<<<num_heads, kDecodeAttentionThreads,
                              sequence * sizeof(float), stream>>>(
      query, key_cache, value_cache, out_context,
      static_cast<hip_bfloat16*>(out_context_bfloat16), layer_index, position,
      max_context, num_heads, num_key_value_heads, head_dim);
  return true;
}

bool LaunchTextDecodeAttentionIndirectPos(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    const std::uint32_t* device_position, std::uint32_t max_context,
    std::uint32_t shared_capacity, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    hipStream_t stream) {
  if (query == nullptr || key_cache == nullptr || value_cache == nullptr ||
      out_context == nullptr || device_position == nullptr || num_heads == 0U ||
      num_key_value_heads == 0U || head_dim == 0U || head_dim % 4U != 0U ||
      head_dim > kDecodeAttentionThreads ||
      num_heads % num_key_value_heads != 0U || shared_capacity == 0U ||
      shared_capacity > kMaxAttentionSharedTokens) {
    return false;
  }
  TextDecodeAttentionIndirectPosKernel<<<
      num_heads, kDecodeAttentionThreads,
      static_cast<std::size_t>(shared_capacity) * sizeof(float), stream>>>(
      query, key_cache, value_cache, out_context,
      static_cast<hip_bfloat16*>(out_context_bfloat16), layer_index,
      device_position, max_context, shared_capacity, num_heads,
      num_key_value_heads, head_dim);
  return true;
}

bool LaunchTextAttentionBatched(
    const float* query, float* out_context, void* out_context_bfloat16,
    const TextSlotAttentionArgs& slot_args, std::uint32_t layer_index,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_sequence, hipStream_t stream) {
  if (query == nullptr || out_context == nullptr || slot_args.slots == 0U ||
      slot_args.slots > kTextMaxBatchSlots || num_heads == 0U ||
      num_key_value_heads == 0U || head_dim == 0U || head_dim % 4U != 0U ||
      head_dim > kDecodeAttentionThreads ||
      num_heads % num_key_value_heads != 0U || max_sequence == 0U ||
      max_sequence > kMaxAttentionSharedTokens) {
    return false;
  }
  for (std::uint32_t slot = 0U; slot < slot_args.slots; ++slot) {
    if (slot_args.key_caches[slot] == nullptr ||
        slot_args.value_caches[slot] == nullptr ||
        slot_args.positions[slot] >= slot_args.capacities[slot] ||
        slot_args.positions[slot] >= max_sequence) {
      return false;
    }
  }
  const dim3 grid(num_heads, slot_args.slots);
  TextAttentionBatchedKernel<<<
      grid, kDecodeAttentionThreads,
      static_cast<std::size_t>(max_sequence) * sizeof(float), stream>>>(
      query, out_context, static_cast<hip_bfloat16*>(out_context_bfloat16),
      slot_args, layer_index, max_sequence, num_heads, num_key_value_heads,
      head_dim);
  return true;
}

bool LaunchTextDecodeGemv(const TextDecodeGemvTensor* tensors,
                          std::uint32_t count, const void* input_bfloat16,
                          std::size_t columns, hipStream_t stream) {
  // The kernel loads sixteen bytes at a time and stages the activation vector
  // in LDS, so it needs an eight-element column multiple, aligned bases, and a
  // vector that fits the 64 KB shared-memory limit for one workgroup.
  constexpr std::size_t kAlignment = 16;
  constexpr std::size_t kMaxSharedBytes = 64U * 1024U;
  if (tensors == nullptr || count == 0U || count > kTextDecodeGemvMaxTensors ||
      input_bfloat16 == nullptr || columns == 0U || columns % 8U != 0U) {
    return false;
  }
  const std::size_t k_vectors = columns / 8U;
  if (k_vectors * kAlignment > kMaxSharedBytes) {
    return false;
  }
  if (reinterpret_cast<std::uintptr_t>(input_bfloat16) % kAlignment != 0U) {
    return false;
  }

  DecodeGemvTensors packed{};
  packed.count = count;
  std::uint64_t total_rows = 0U;
  for (std::uint32_t index = 0U; index < count; ++index) {
    const TextDecodeGemvTensor& tensor = tensors[index];
    if (tensor.weights_bfloat16 == nullptr || tensor.output == nullptr ||
        tensor.rows == 0U ||
        reinterpret_cast<std::uintptr_t>(tensor.weights_bfloat16) %
                kAlignment !=
            0U) {
      return false;
    }
    packed.weights[index] =
        static_cast<const hip_bfloat16*>(tensor.weights_bfloat16);
    packed.outputs[index] = tensor.output;
    packed.first_row[index] = static_cast<std::uint32_t>(total_rows);
    total_rows += tensor.rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  packed.total_rows = static_cast<std::uint32_t>(total_rows);

  const unsigned int blocks = static_cast<unsigned int>(
      (total_rows + kDecodeGemvWavesPerBlock - 1U) / kDecodeGemvWavesPerBlock);
  TextDecodeGemvKernel<<<blocks, kDecodeGemvBlockThreads,
                         k_vectors * kAlignment, stream>>>(
      packed, static_cast<const hip_bfloat16*>(input_bfloat16),
      static_cast<std::uint32_t>(k_vectors));
  return true;
}

bool LaunchTextDecodeGemvBatched(const TextDecodeGemvTensor* tensors,
                                 std::uint32_t count,
                                 const void* inputs_bfloat16, std::size_t batch,
                                 std::size_t columns, hipStream_t stream) {
  if (batch == 1U) {
    return LaunchTextDecodeGemv(tensors, count, inputs_bfloat16, columns,
                                stream);
  }
  constexpr std::size_t kAlignment = 16;
  if (tensors == nullptr || count == 0U || count > kTextDecodeGemvMaxTensors ||
      inputs_bfloat16 == nullptr || batch == 0U || batch > kTextMaxBatchSlots ||
      columns == 0U || columns % 8U != 0U) {
    return false;
  }
  if (reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % kAlignment != 0U) {
    return false;
  }
  const std::size_t k_vectors = columns / 8U;
  if (k_vectors > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }

  DecodeGemvBatchedTensors packed{};
  packed.count = count;
  std::uint64_t total_rows = 0U;
  for (std::uint32_t index = 0U; index < count; ++index) {
    const TextDecodeGemvTensor& tensor = tensors[index];
    if (tensor.weights_bfloat16 == nullptr || tensor.output == nullptr ||
        tensor.rows == 0U ||
        reinterpret_cast<std::uintptr_t>(tensor.weights_bfloat16) %
                kAlignment !=
            0U) {
      return false;
    }
    packed.weights[index] =
        static_cast<const hip_bfloat16*>(tensor.weights_bfloat16);
    packed.outputs[index] = tensor.output;
    packed.first_row[index] = static_cast<std::uint32_t>(total_rows);
    packed.rows[index] = tensor.rows;
    total_rows += tensor.rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  packed.total_rows = static_cast<std::uint32_t>(total_rows);

  const unsigned int blocks = static_cast<unsigned int>(
      (total_rows + kDecodeGemvWavesPerBlock - 1U) / kDecodeGemvWavesPerBlock);
  const auto* inputs = static_cast<const hip_bfloat16*>(inputs_bfloat16);
  const auto k_vecs_u32 = static_cast<std::uint32_t>(k_vectors);
  const std::size_t shared_bytes =
      batch * kDecodeGemvBatchedTileVecs * sizeof(Vec16);
  switch (batch) {
    case 2U:
      TextDecodeGemvBatchedKernel<2U, kDecodeGemvBatchedTileVecs, 8U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 3U:
      TextDecodeGemvBatchedKernel<3U, kDecodeGemvBatchedTileVecs, 8U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 4U:
      TextDecodeGemvBatchedKernel<4U, kDecodeGemvBatchedTileVecs, 8U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 5U:
      TextDecodeGemvBatchedKernel<5U, kDecodeGemvBatchedTileVecs, 4U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 6U:
      TextDecodeGemvBatchedKernel<6U, kDecodeGemvBatchedTileVecs, 4U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 7U:
      TextDecodeGemvBatchedKernel<7U, kDecodeGemvBatchedTileVecs, 2U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    case 8U:
      TextDecodeGemvBatchedKernel<8U, kDecodeGemvBatchedTileVecs, 4U, 4U>
          <<<blocks, kDecodeGemvBlockThreads, shared_bytes, stream>>>(
              packed, inputs, k_vecs_u32);
      return true;
    default:
      return false;
  }
}

void LaunchTextArgmax(const float* logits, std::uint32_t* output_token,
                      std::size_t count, float* scratch, hipStream_t stream) {
  const auto blocks = scratch == nullptr
                          ? 1U
                          : static_cast<std::uint32_t>(std::min<std::size_t>(
                                kArgmaxBlocks, std::max<std::size_t>(
                                                   1, (count + 4095) / 4096)));
  auto* partials = reinterpret_cast<ArgmaxValue*>(scratch);
  TextArgmaxKernel<false><<<blocks, kArgmaxThreads, 0, stream>>>(
      logits, partials, output_token, count);
  if (blocks > 1)
    TextArgmaxKernel<true><<<1, kArgmaxThreads, 0, stream>>>(
        nullptr, partials, output_token, blocks);
}

std::size_t TextArgmaxScratchElements() {
  return 2 * kArgmaxBlocks;
}

bool LaunchTextQuantizeBf16ToSplitQ8_0(const void* src_bfloat16,
                                       std::int8_t* dst_qs,
                                       void* dst_scales_fp16, std::size_t rows,
                                       std::size_t columns,
                                       hipStream_t stream) {
  if (src_bfloat16 == nullptr || dst_qs == nullptr ||
      dst_scales_fp16 == nullptr || rows == 0U || columns == 0U ||
      columns % kTextQuantGroupSize != 0U) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kTextQuantGroupSize);
  const std::size_t blocks =
      (total_groups + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock;
  if (blocks > std::numeric_limits<unsigned int>::max()) {
    return false;
  }
  TextQuantizeBf16ToSplitQ8_0Kernel<<<static_cast<unsigned int>(blocks),
                                      kQuantBlockThreads, 0, stream>>>(
      static_cast<const hip_bfloat16*>(src_bfloat16), dst_qs,
      static_cast<__half*>(dst_scales_fp16), total_groups);
  return true;
}

bool LaunchTextQuantizeBf16ToSplitQ4_1(const void* src_bfloat16,
                                       std::uint8_t* dst_qs,
                                       void* dst_scales_mins_half2,
                                       std::size_t rows, std::size_t columns,
                                       hipStream_t stream) {
  if (src_bfloat16 == nullptr || dst_qs == nullptr ||
      dst_scales_mins_half2 == nullptr || rows == 0U || columns == 0U ||
      columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(dst_qs) % 4U != 0U ||
      reinterpret_cast<std::uintptr_t>(dst_scales_mins_half2) % 4U != 0U) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kTextQuantGroupSize);
  const std::size_t blocks =
      (total_groups + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock;
  if (blocks > std::numeric_limits<unsigned int>::max()) {
    return false;
  }
  TextQuantizeBf16ToSplitQ4_1Kernel<<<static_cast<unsigned int>(blocks),
                                      kQuantBlockThreads, 0, stream>>>(
      static_cast<const hip_bfloat16*>(src_bfloat16),
      reinterpret_cast<std::uint32_t*>(dst_qs),
      static_cast<__half2*>(dst_scales_mins_half2), total_groups);
  return true;
}

bool LaunchTextDequantSplitQ8_0ToBf16(const std::int8_t* qs,
                                      const void* scales_fp16,
                                      void* dst_bfloat16, std::size_t rows,
                                      std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales_fp16 == nullptr || dst_bfloat16 == nullptr ||
      rows == 0U || columns == 0U || columns % kTextQuantGroupSize != 0U) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kTextQuantGroupSize);
  const std::size_t blocks =
      (total_groups + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock;
  if (blocks > std::numeric_limits<unsigned int>::max()) {
    return false;
  }
  TextDequantSplitQ8_0ToBf16Kernel<<<static_cast<unsigned int>(blocks),
                                     kQuantBlockThreads, 0, stream>>>(
      qs, static_cast<const __half*>(scales_fp16),
      static_cast<hip_bfloat16*>(dst_bfloat16), total_groups);
  return true;
}

bool LaunchTextDequantSplitQ4_1ToBf16(const std::uint8_t* qs,
                                      const void* scales_mins_half2,
                                      void* dst_bfloat16, std::size_t rows,
                                      std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales_mins_half2 == nullptr ||
      dst_bfloat16 == nullptr || rows == 0U || columns == 0U ||
      columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(qs) % 4U != 0U ||
      reinterpret_cast<std::uintptr_t>(scales_mins_half2) % 4U != 0U) {
    return false;
  }
  const std::size_t total_groups = rows * (columns / kTextQuantGroupSize);
  const std::size_t blocks =
      (total_groups + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock;
  if (blocks > std::numeric_limits<unsigned int>::max()) {
    return false;
  }
  TextDequantSplitQ4_1ToBf16Kernel<<<static_cast<unsigned int>(blocks),
                                     kQuantBlockThreads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(qs),
      static_cast<const __half2*>(scales_mins_half2),
      static_cast<hip_bfloat16*>(dst_bfloat16), total_groups);
  return true;
}

bool LaunchTextQ8_0DecodeGemvBatched(const TextQ8_0GemvTensor* tensors,
                                     std::uint32_t count,
                                     const void* inputs_bfloat16,
                                     std::size_t batch, std::size_t columns,
                                     hipStream_t stream) {
  constexpr std::size_t kAlignment = 16U;
  constexpr std::size_t kMaxSharedBytes = 64U * 1024U;
  if (tensors == nullptr || count == 0U || count > kTextDecodeGemvMaxTensors ||
      inputs_bfloat16 == nullptr || batch == 0U || batch > kTextMaxBatchSlots ||
      columns == 0U || columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % kAlignment != 0U) {
    return false;
  }
  const std::size_t packed_halves = columns / 16U;
  if (packed_halves > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  Q8DecodeGemvTensors packed{};
  packed.count = count;
  std::uint64_t total_rows = 0U;
  for (std::uint32_t i = 0U; i < count; ++i) {
    const TextQ8_0GemvTensor& t = tensors[i];
    if (t.qs == nullptr || t.scales_fp16 == nullptr || t.output == nullptr ||
        t.rows == 0U ||
        reinterpret_cast<std::uintptr_t>(t.qs) % kAlignment != 0U ||
        reinterpret_cast<std::uintptr_t>(t.scales_fp16) % 2U != 0U) {
      return false;
    }
    packed.qs[i] = reinterpret_cast<const Vec16*>(t.qs);
    packed.scales[i] = static_cast<const __half*>(t.scales_fp16);
    packed.outputs[i] = t.output;
    packed.first_row[i] = static_cast<std::uint32_t>(total_rows);
    packed.rows[i] = t.rows;
    total_rows += t.rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  packed.total_rows = static_cast<std::uint32_t>(total_rows);
  const unsigned int blocks = static_cast<unsigned int>(
      (total_rows + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock);
  const auto* in_bf16 = static_cast<const hip_bfloat16*>(inputs_bfloat16);
  const auto halves_u32 = static_cast<std::uint32_t>(packed_halves);

  if (batch == 1U) {
    const std::size_t shared_bytes = (columns / 8U) * sizeof(Vec16);
    if (shared_bytes <= kMaxSharedBytes) {
      constexpr std::uint64_t kRowsPerBlock = kQuantB1WavesPerBlock * 2U;
      const unsigned int b1_blocks = static_cast<unsigned int>(
          (total_rows + kRowsPerBlock - 1U) / kRowsPerBlock);
      TextQ8_0DecodeGemvKernel<<<b1_blocks, kQuantB1BlockThreads, shared_bytes,
                                 stream>>>(packed, in_bf16, halves_u32);
      return true;
    }
    const std::size_t tiled_bytes = kQuantTileVecs * sizeof(Vec16);
    TextQ8_0DecodeGemvBatchedKernel<1U, 4U>
        <<<blocks, kQuantBlockThreads, tiled_bytes, stream>>>(packed, in_bf16,
                                                              halves_u32);
    return true;
  }
  const std::size_t shared_bytes = batch * kQuantTileVecs * sizeof(Vec16);
  switch (batch) {
    case 2U:
      TextQ8_0DecodeGemvBatchedKernel<2U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 3U:
      TextQ8_0DecodeGemvBatchedKernel<3U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 4U:
      TextQ8_0DecodeGemvBatchedKernel<4U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 5U:
      TextQ8_0DecodeGemvBatchedKernel<5U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 6U:
      TextQ8_0DecodeGemvBatchedKernel<6U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 7U:
      TextQ8_0DecodeGemvBatchedKernel<7U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    case 8U:
      TextQ8_0DecodeGemvBatchedKernel<8U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, halves_u32);
      return true;
    default:
      return false;
  }
}

bool LaunchTextQ4_1DecodeGemvBatched(const TextQ4_1GemvTensor* tensors,
                                     std::uint32_t count,
                                     const void* inputs_bfloat16,
                                     std::size_t batch, std::size_t columns,
                                     hipStream_t stream) {
  constexpr std::size_t kAlignment = 16U;
  constexpr std::size_t kMaxSharedBytes = 64U * 1024U;
  if (tensors == nullptr || count == 0U || count > kTextDecodeGemvMaxTensors ||
      inputs_bfloat16 == nullptr || batch == 0U || batch > kTextMaxBatchSlots ||
      columns == 0U || columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % kAlignment != 0U) {
    return false;
  }
  const std::size_t groups_per_row = columns / kTextQuantGroupSize;
  if (groups_per_row > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  Q4DecodeGemvTensors packed{};
  packed.count = count;
  std::uint64_t total_rows = 0U;
  for (std::uint32_t i = 0U; i < count; ++i) {
    const TextQ4_1GemvTensor& t = tensors[i];
    if (t.qs == nullptr || t.scales_mins_half2 == nullptr ||
        t.output == nullptr || t.rows == 0U ||
        reinterpret_cast<std::uintptr_t>(t.qs) % kAlignment != 0U ||
        reinterpret_cast<std::uintptr_t>(t.scales_mins_half2) % 4U != 0U) {
      return false;
    }
    packed.qs[i] = reinterpret_cast<const Vec16*>(t.qs);
    packed.scales_mins[i] = static_cast<const __half2*>(t.scales_mins_half2);
    packed.outputs[i] = t.output;
    packed.first_row[i] = static_cast<std::uint32_t>(total_rows);
    packed.rows[i] = t.rows;
    total_rows += t.rows;
  }
  if (total_rows > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  packed.total_rows = static_cast<std::uint32_t>(total_rows);
  const unsigned int blocks = static_cast<unsigned int>(
      (total_rows + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock);
  const auto* in_bf16 = static_cast<const hip_bfloat16*>(inputs_bfloat16);
  const auto groups_u32 = static_cast<std::uint32_t>(groups_per_row);

  if (batch == 1U) {
    const std::size_t shared_bytes = ((groups_per_row * 4U) * sizeof(Vec16)) +
                                     (groups_per_row * sizeof(float));
    if (shared_bytes <= kMaxSharedBytes) {
      constexpr std::uint64_t kRowsPerBlock = kQuantB1WavesPerBlock * 2U;
      const unsigned int b1_blocks = static_cast<unsigned int>(
          (total_rows + kRowsPerBlock - 1U) / kRowsPerBlock);
      TextQ4_1DecodeGemvKernel<<<b1_blocks, kQuantB1BlockThreads, shared_bytes,
                                 stream>>>(packed, in_bf16, groups_u32);
      return true;
    }
    const std::size_t tiled_bytes =
        (kQuantTileVecs * sizeof(Vec16)) + (kQuantTileGroups * sizeof(float));
    TextQ4_1DecodeGemvBatchedKernel<1U, 4U>
        <<<blocks, kQuantBlockThreads, tiled_bytes, stream>>>(packed, in_bf16,
                                                              groups_u32);
    return true;
  }
  const std::size_t shared_bytes = (batch * kQuantTileVecs * sizeof(Vec16)) +
                                   (batch * kQuantTileGroups * sizeof(float));
  switch (batch) {
    case 2U:
      TextQ4_1DecodeGemvBatchedKernel<2U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 3U:
      TextQ4_1DecodeGemvBatchedKernel<3U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 4U:
      TextQ4_1DecodeGemvBatchedKernel<4U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 5U:
      TextQ4_1DecodeGemvBatchedKernel<5U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 6U:
      TextQ4_1DecodeGemvBatchedKernel<6U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 7U:
      TextQ4_1DecodeGemvBatchedKernel<7U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    case 8U:
      TextQ4_1DecodeGemvBatchedKernel<8U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              packed, in_bf16, groups_u32);
      return true;
    default:
      return false;
  }
}

bool LaunchTextQ8_0DecodeSwiGluGemv(
    const std::int8_t* gate_qs, const void* gate_scales_fp16,
    const std::int8_t* up_qs, const void* up_scales_fp16,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream) {
  constexpr std::size_t kAlignment = 16U;
  constexpr std::size_t kMaxSharedBytes = 64U * 1024U;
  if (gate_qs == nullptr || gate_scales_fp16 == nullptr || up_qs == nullptr ||
      up_scales_fp16 == nullptr || inputs_bfloat16 == nullptr ||
      output_bfloat16 == nullptr || batch == 0U || batch > kTextMaxBatchSlots ||
      rows == 0U || rows > std::numeric_limits<std::uint32_t>::max() ||
      columns == 0U || columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(gate_qs) % kAlignment != 0U ||
      reinterpret_cast<std::uintptr_t>(up_qs) % kAlignment != 0U ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % kAlignment != 0U) {
    return false;
  }
  const std::size_t packed_halves = columns / 16U;
  const unsigned int blocks = static_cast<unsigned int>(
      (rows + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock);
  const auto* gq = reinterpret_cast<const Vec16*>(gate_qs);
  const auto* gs = static_cast<const __half*>(gate_scales_fp16);
  const auto* uq = reinterpret_cast<const Vec16*>(up_qs);
  const auto* us = static_cast<const __half*>(up_scales_fp16);
  const auto* in_bf16 = static_cast<const hip_bfloat16*>(inputs_bfloat16);
  auto* out_bf16 = static_cast<hip_bfloat16*>(output_bfloat16);
  const auto rows_u32 = static_cast<std::uint32_t>(rows);
  const auto halves_u32 = static_cast<std::uint32_t>(packed_halves);

  if (batch == 1U) {
    const std::size_t shared_bytes = (columns / 8U) * sizeof(Vec16);
    if (shared_bytes <= kMaxSharedBytes) {
      const unsigned int b1_blocks = static_cast<unsigned int>(
          (rows + kQuantB1WavesPerBlock - 1U) / kQuantB1WavesPerBlock);
      TextQ8_0DecodeSwiGluKernel<<<b1_blocks, kQuantB1BlockThreads,
                                   shared_bytes, stream>>>(
          gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    }
    const std::size_t tiled_bytes = kQuantTileVecs * sizeof(Vec16);
    TextQ8_0DecodeSwiGluBatchedKernel<1U, 4U>
        <<<blocks, kQuantBlockThreads, tiled_bytes, stream>>>(
            gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
    return true;
  }
  const std::size_t shared_bytes = batch * kQuantTileVecs * sizeof(Vec16);
  switch (batch) {
    case 2U:
      TextQ8_0DecodeSwiGluBatchedKernel<2U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 3U:
      TextQ8_0DecodeSwiGluBatchedKernel<3U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 4U:
      TextQ8_0DecodeSwiGluBatchedKernel<4U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 5U:
      TextQ8_0DecodeSwiGluBatchedKernel<5U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 6U:
      TextQ8_0DecodeSwiGluBatchedKernel<6U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 7U:
      TextQ8_0DecodeSwiGluBatchedKernel<7U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    case 8U:
      TextQ8_0DecodeSwiGluBatchedKernel<8U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gs, uq, us, in_bf16, out_bf16, rows_u32, halves_u32);
      return true;
    default:
      return false;
  }
}

bool LaunchTextQ4_1DecodeSwiGluGemv(
    const std::uint8_t* gate_qs, const void* gate_scales_mins_half2,
    const std::uint8_t* up_qs, const void* up_scales_mins_half2,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream) {
  constexpr std::size_t kAlignment = 16U;
  constexpr std::size_t kMaxSharedBytes = 64U * 1024U;
  if (gate_qs == nullptr || gate_scales_mins_half2 == nullptr ||
      up_qs == nullptr || up_scales_mins_half2 == nullptr ||
      inputs_bfloat16 == nullptr || output_bfloat16 == nullptr || batch == 0U ||
      batch > kTextMaxBatchSlots || rows == 0U ||
      rows > std::numeric_limits<std::uint32_t>::max() || columns == 0U ||
      columns % kTextQuantGroupSize != 0U ||
      reinterpret_cast<std::uintptr_t>(gate_qs) % kAlignment != 0U ||
      reinterpret_cast<std::uintptr_t>(up_qs) % kAlignment != 0U ||
      reinterpret_cast<std::uintptr_t>(gate_scales_mins_half2) % 4U != 0U ||
      reinterpret_cast<std::uintptr_t>(up_scales_mins_half2) % 4U != 0U ||
      reinterpret_cast<std::uintptr_t>(inputs_bfloat16) % kAlignment != 0U) {
    return false;
  }
  const std::size_t groups_per_row = columns / kTextQuantGroupSize;
  const unsigned int blocks = static_cast<unsigned int>(
      (rows + kQuantWavesPerBlock - 1U) / kQuantWavesPerBlock);
  const auto* gq = reinterpret_cast<const Vec16*>(gate_qs);
  const auto* gsm = static_cast<const __half2*>(gate_scales_mins_half2);
  const auto* uq = reinterpret_cast<const Vec16*>(up_qs);
  const auto* usm = static_cast<const __half2*>(up_scales_mins_half2);
  const auto* in_bf16 = static_cast<const hip_bfloat16*>(inputs_bfloat16);
  auto* out_bf16 = static_cast<hip_bfloat16*>(output_bfloat16);
  const auto rows_u32 = static_cast<std::uint32_t>(rows);
  const auto groups_u32 = static_cast<std::uint32_t>(groups_per_row);

  if (batch == 1U) {
    const std::size_t shared_bytes = ((groups_per_row * 4U) * sizeof(Vec16)) +
                                     (groups_per_row * sizeof(float));
    if (shared_bytes <= kMaxSharedBytes) {
      const unsigned int b1_blocks = static_cast<unsigned int>(
          (rows + kQuantB1WavesPerBlock - 1U) / kQuantB1WavesPerBlock);
      TextQ4_1DecodeSwiGluKernel<<<b1_blocks, kQuantB1BlockThreads,
                                   shared_bytes, stream>>>(
          gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    }
    const std::size_t tiled_bytes =
        (kQuantTileVecs * sizeof(Vec16)) + (kQuantTileGroups * sizeof(float));
    TextQ4_1DecodeSwiGluBatchedKernel<1U, 4U>
        <<<blocks, kQuantBlockThreads, tiled_bytes, stream>>>(
            gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
    return true;
  }
  const std::size_t shared_bytes = (batch * kQuantTileVecs * sizeof(Vec16)) +
                                   (batch * kQuantTileGroups * sizeof(float));
  switch (batch) {
    case 2U:
      TextQ4_1DecodeSwiGluBatchedKernel<2U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 3U:
      TextQ4_1DecodeSwiGluBatchedKernel<3U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 4U:
      TextQ4_1DecodeSwiGluBatchedKernel<4U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 5U:
      TextQ4_1DecodeSwiGluBatchedKernel<5U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 6U:
      TextQ4_1DecodeSwiGluBatchedKernel<6U, 4U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 7U:
      TextQ4_1DecodeSwiGluBatchedKernel<7U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    case 8U:
      TextQ4_1DecodeSwiGluBatchedKernel<8U, 2U>
          <<<blocks, kQuantBlockThreads, shared_bytes, stream>>>(
              gq, gsm, uq, usm, in_bf16, out_bf16, rows_u32, groups_u32);
      return true;
    default:
      return false;
  }
}

bool LaunchTextQ8_0PrefillGemm(const std::int8_t* qs, const void* scales_fp16,
                               const void* inputs_bfloat16, float* output,
                               std::size_t batch, std::size_t rows,
                               std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales_fp16 == nullptr || inputs_bfloat16 == nullptr ||
      output == nullptr || batch < 2U || rows == 0U || columns == 0U ||
      (columns % kTextQuantGroupSize) != 0U) {
    return false;
  }
  const auto* q_vec = reinterpret_cast<const Vec16*>(qs);
  const auto* in_s = static_cast<const short*>(inputs_bfloat16);
  const unsigned int grid_y = static_cast<unsigned int>((rows + 127U) / 128U);
  if (batch <= 48U || rows <= 1024U) {
    const dim3 grid(static_cast<unsigned int>((batch + 31U) / 32U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<32, false, false>
        <<<grid, 256, 0, stream>>>(q_vec, scales_fp16, nullptr, nullptr, in_s,
                                   output, batch, rows, columns);
  } else {
    const dim3 grid(static_cast<unsigned int>((batch + 63U) / 64U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<64, false, false>
        <<<grid, 256, 0, stream>>>(q_vec, scales_fp16, nullptr, nullptr, in_s,
                                   output, batch, rows, columns);
  }
  return true;
}

bool LaunchTextQ4_1PrefillGemm(const std::uint8_t* qs,
                               const void* scales_mins_half2,
                               const void* inputs_bfloat16, float* output,
                               std::size_t batch, std::size_t rows,
                               std::size_t columns, hipStream_t stream) {
  if (qs == nullptr || scales_mins_half2 == nullptr ||
      inputs_bfloat16 == nullptr || output == nullptr || batch < 2U ||
      rows == 0U || columns == 0U || (columns % kTextQuantGroupSize) != 0U) {
    return false;
  }
  const auto* q_vec = reinterpret_cast<const Vec16*>(qs);
  const auto* in_s = static_cast<const short*>(inputs_bfloat16);
  const unsigned int grid_y = static_cast<unsigned int>((rows + 127U) / 128U);
  if (batch <= 48U || rows <= 1024U) {
    const dim3 grid(static_cast<unsigned int>((batch + 31U) / 32U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<32, true, false>
        <<<grid, 256, 0, stream>>>(q_vec, scales_mins_half2, nullptr, nullptr,
                                   in_s, output, batch, rows, columns);
  } else {
    const dim3 grid(static_cast<unsigned int>((batch + 63U) / 64U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<64, true, false>
        <<<grid, 256, 0, stream>>>(q_vec, scales_mins_half2, nullptr, nullptr,
                                   in_s, output, batch, rows, columns);
  }
  return true;
}

bool LaunchTextQ8_0PrefillSwiGluGemm(
    const std::int8_t* gate_qs, const void* gate_scales_fp16,
    const std::int8_t* up_qs, const void* up_scales_fp16,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (gate_qs == nullptr || gate_scales_fp16 == nullptr || up_qs == nullptr ||
      up_scales_fp16 == nullptr || inputs_bfloat16 == nullptr ||
      output_bfloat16 == nullptr || batch < 2U || rows == 0U || columns == 0U ||
      (columns % kTextQuantGroupSize) != 0U) {
    return false;
  }
  const auto* gq = reinterpret_cast<const Vec16*>(gate_qs);
  const auto* uq = reinterpret_cast<const Vec16*>(up_qs);
  const auto* in_s = static_cast<const short*>(inputs_bfloat16);
  const unsigned int grid_y = static_cast<unsigned int>((rows + 63U) / 64U);
  if (batch <= 48U) {
    const dim3 grid(static_cast<unsigned int>((batch + 31U) / 32U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<32, false, true>
        <<<grid, 256, 0, stream>>>(gq, gate_scales_fp16, uq, up_scales_fp16,
                                   in_s, output_bfloat16, batch, rows, columns);
  } else {
    const dim3 grid(static_cast<unsigned int>((batch + 63U) / 64U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<64, false, true>
        <<<grid, 256, 0, stream>>>(gq, gate_scales_fp16, uq, up_scales_fp16,
                                   in_s, output_bfloat16, batch, rows, columns);
  }
  return true;
}

bool LaunchTextQ4_1PrefillSwiGluGemm(
    const std::uint8_t* gate_qs, const void* gate_scales_mins_half2,
    const std::uint8_t* up_qs, const void* up_scales_mins_half2,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (gate_qs == nullptr || gate_scales_mins_half2 == nullptr ||
      up_qs == nullptr || up_scales_mins_half2 == nullptr ||
      inputs_bfloat16 == nullptr || output_bfloat16 == nullptr || batch < 2U ||
      rows == 0U || columns == 0U || (columns % kTextQuantGroupSize) != 0U) {
    return false;
  }
  const auto* gq = reinterpret_cast<const Vec16*>(gate_qs);
  const auto* uq = reinterpret_cast<const Vec16*>(up_qs);
  const auto* in_s = static_cast<const short*>(inputs_bfloat16);
  const unsigned int grid_y = static_cast<unsigned int>((rows + 63U) / 64U);
  if (batch <= 48U) {
    const dim3 grid(static_cast<unsigned int>((batch + 31U) / 32U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<32, true, true><<<grid, 256, 0, stream>>>(
        gq, gate_scales_mins_half2, uq, up_scales_mins_half2, in_s,
        output_bfloat16, batch, rows, columns);
  } else {
    const dim3 grid(static_cast<unsigned int>((batch + 63U) / 64U), grid_y, 1U);
    TextQuantPrefillWmmaKernel<64, true, true><<<grid, 256, 0, stream>>>(
        gq, gate_scales_mins_half2, uq, up_scales_mins_half2, in_s,
        output_bfloat16, batch, rows, columns);
  }
  return true;
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
