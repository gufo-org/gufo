#include "src/models/qwen3_asr/hip/audio_ops.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::qwen3_asr::hip {
namespace {

constexpr std::size_t kThreads = 256;
constexpr std::size_t kMelBins = 128;
constexpr std::size_t kChunkFrames = 100;
constexpr std::size_t kConvChannels = 480;
constexpr std::size_t kConvFrequency = 16;
constexpr std::size_t kConvTime = 13;
constexpr std::size_t kConvFlattened = kConvChannels * kConvFrequency;
constexpr std::size_t kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDim = 64;

std::size_t Blocks(std::size_t elements) {
  return (elements + kThreads - 1U) / kThreads;
}

__global__ void ChunkLogMelKernel(const float* input, hip_bfloat16* output,
                                  std::size_t frames, std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::size_t time = index % kChunkFrames;
  const std::size_t remaining = index / kChunkFrames;
  const std::size_t mel = remaining % kMelBins;
  const std::size_t chunk = remaining / kMelBins;
  const std::size_t source_time = chunk * kChunkFrames + time;
  output[index] = hip_bfloat16(
      source_time < frames ? input[mel * frames + source_time] : 0.0F);
}

__global__ void ConvOutputLayoutKernel(const hip_bfloat16* input,
                                       hip_bfloat16* output,
                                       unsigned elements) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  constexpr unsigned kRow = kConvFlattened;
  constexpr unsigned kTime = kConvTime;
  const unsigned row = index / kRow;
  output[index] =
      input[(row / kTime * kRow + index % kRow) * kTime + row % kTime];
}

__device__ float Position(std::size_t time, std::size_t column) {
  constexpr float kLogIncrement = 9.210340371976184F / 511.0F;
  const std::size_t frequency = column % (kHidden / 2U);
  const float inverse_timescale =
      expf(-kLogIncrement * static_cast<float>(frequency));
  const float phase = static_cast<float>(time) * inverse_timescale;
  return column < kHidden / 2U ? sinf(phase) : cosf(phase);
}

// Only the last chunk can be shorter than `kConvTime` tokens, so its padding is
// all that `elements` leaves out.
__global__ void AddPositionKernel(const float* projected, float* output,
                                  unsigned elements) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  constexpr unsigned kColumns = kHidden;
  constexpr unsigned kTime = kConvTime;
  const float linear = static_cast<float>(hip_bfloat16(projected[index]));
  const float position = static_cast<float>(
      hip_bfloat16(Position(index / kColumns % kTime, index % kColumns)));
  output[index] = static_cast<float>(hip_bfloat16(linear + position));
}

__global__ void LayerNormToBfloat16Kernel(const float* input,
                                          const hip_bfloat16* weight,
                                          const hip_bfloat16* bias,
                                          hip_bfloat16* output,
                                          std::size_t columns, float epsilon) {
  const std::size_t row = blockIdx.x;
  extern __shared__ float scratch[];
  float sum = 0.0F;
  float square_sum = 0.0F;
  for (std::size_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = input[row * columns + column];
    sum += value;
    square_sum = fmaf(value, value, square_sum);
  }
  scratch[threadIdx.x] = sum;
  scratch[blockDim.x + threadIdx.x] = square_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
      scratch[blockDim.x + threadIdx.x] +=
          scratch[blockDim.x + threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = scratch[0] / static_cast<float>(columns);
  const float variance = fmaxf(
      scratch[blockDim.x] / static_cast<float>(columns) - mean * mean, 0.0F);
  const float inverse_std = rsqrtf(variance + epsilon);
  for (std::size_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const std::size_t index = row * columns + column;
    output[index] = hip_bfloat16(((input[index] - mean) * inverse_std) *
                                     static_cast<float>(weight[column]) +
                                 static_cast<float>(bias[column]));
  }
}

__global__ void BiasRoundBfloat16Kernel(float* values, const hip_bfloat16* bias,
                                        unsigned elements, unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    values[index] = static_cast<float>(hip_bfloat16(
        values[index] + static_cast<float>(bias[index % columns])));
  }
}

__global__ void BiasedResidualAddBfloat16Kernel(float* residual,
                                                const float* update,
                                                const hip_bfloat16* bias,
                                                unsigned elements) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    const float biased = static_cast<float>(hip_bfloat16(
        update[index] + static_cast<float>(bias[index % kHidden])));
    residual[index] =
        static_cast<float>(hip_bfloat16(residual[index] + biased));
  }
}

__global__ void BiasGeluToBfloat16Kernel(const float* input,
                                         const hip_bfloat16* bias,
                                         hip_bfloat16* output,
                                         unsigned elements, unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float biased = static_cast<float>(
      hip_bfloat16(input[index] + static_cast<float>(bias[index % columns])));
  constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
  output[index] =
      hip_bfloat16(0.5F * biased * (1.0F + erff(biased * kInverseSqrtTwo)));
}

/// Tokens of a value one thread reads at once.
constexpr int kValueTokens = 8;

using Words = __attribute__((ext_vector_type(4))) unsigned;
/// Uniform loads from this address space always take the scalar cache.
using ScalarWord = __attribute__((address_space(4))) unsigned;

/// The BF16 value at `index` of consecutive ones, as FP32.
__device__ __forceinline__ float Widen(unsigned pair, int index) {
  return __uint_as_float(index % 2 == 0 ? pair << 16U : pair & 0xFFFF0000U);
}

__device__ __forceinline__ std::uint16_t Round(float value) {
  return hip_bfloat16(value).data;
}

/// Keeps the instructions before this ahead of the ones after it.
__device__ __forceinline__ void Fence() {
  __builtin_amdgcn_sched_barrier(0);
}

/// Hides where a uniform value comes from, so it is computed once, in a scalar
/// register, where this stands.
template<typename T>
__device__ __forceinline__ void Pin([[maybe_unused]] T& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(value));
#endif
}

/// Has `value` computed here. Without it the compiler sinks a chain of
/// products to its use and keeps all the inputs in registers until then.
__device__ __forceinline__ void Finish([[maybe_unused]] float& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(value));
#endif
}

__global__ __launch_bounds__(kHeadDim) void SplitAttentionHeadsKernel(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value,
    const hip_bfloat16* __restrict__ query_bias,
    const hip_bfloat16* __restrict__ key_bias,
    const hip_bfloat16* __restrict__ value_bias,
    std::uint16_t* __restrict__ output, int tokens) {
  const int thread = threadIdx.x;
  const int head = blockIdx.x;
  const int column = head * kHeadDim + thread;
  const std::size_t matrix =
      static_cast<std::size_t>(gridDim.y) * kValueTokens * kHidden;
  const float biases[]{static_cast<float>(query_bias[column]),
                       static_cast<float>(key_bias[column]),
                       static_cast<float>(value_bias[column])};
  Words values{};
#pragma unroll
  for (int index = 0; index < kValueTokens; ++index) {
    const int token = blockIdx.y * kValueTokens + index;
    if (token < tokens) {
      const std::size_t source =
          static_cast<std::size_t>(token) * kHidden + column;
      const std::size_t target =
          (static_cast<std::size_t>(head) * tokens + token) * kHeadDim + thread;
      output[target] = Round(query[source] + biases[0]);
      output[matrix + target] = Round(key[source] + biases[1]);
      values[index / 2] |=
          static_cast<unsigned>(Round(value[source] + biases[2]))
          << (index % 2 * 16);
    }
  }
  reinterpret_cast<Words*>(
      output +
      2U * matrix)[(static_cast<std::size_t>(head) * gridDim.y + blockIdx.y) *
                       kHeadDim +
                   thread] = values;
}

// Scores `Queries` consecutive queries of one head against every key. Scalar
// registers hand the queries to all threads and each thread keeps its key for
// all of them, so one read of the keys serves a group of queries. Every sum has
// a single accumulator and runs in ascending order, over the dimensions of a
// score and over the tokens of a context. The exponentials are summed per
// thread, 64 tokens apart, and then pairwise.
template<int Queries>
__global__ __launch_bounds__(kHeadDim) void SelfAttentionKernel(
    const std::uint16_t* __restrict__ heads, std::uint16_t* __restrict__ output,
    int tokens) {
  const int thread = threadIdx.x;
  const int head = blockIdx.y;
  const int first = blockIdx.x * Queries;
  const int length = (tokens + kHeadDim - 1) / kHeadDim * kHeadDim;
  const int value_groups = (tokens + kValueTokens - 1) / kValueTokens;
  const std::size_t matrix =
      static_cast<std::size_t>(value_groups) * kValueTokens * kHidden;
  const std::size_t head_begin = static_cast<std::size_t>(head) * tokens;
  extern __shared__ __align__(16) unsigned char shared[];
  auto* reduction = reinterpret_cast<float*>(shared);
  auto* scores =
      reinterpret_cast<std::uint16_t*>(reduction + Queries * kHeadDim);

  const auto queries =
      reinterpret_cast<std::uintptr_t>(heads + (head_begin + first) * kHeadDim);
  float maximum[Queries];
#pragma unroll
  for (int query = 0; query < Queries; ++query) {
    maximum[query] = -INFINITY;
  }
  for (int base = 0; base < tokens; base += kHeadDim) {
    // There are not enough scalar registers to read the queries once.
    auto near = reinterpret_cast<const ScalarWord*>(queries);
    Pin(near);
    const auto* row = reinterpret_cast<const Words*>(
        heads + matrix +
        (head_begin + min(base + thread, tokens - 1)) * kHeadDim);
    Words key[kHeadDim / 8];
#pragma unroll
    for (int group = 0; group < kHeadDim / 8; ++group) {
      key[group] = row[group];
    }
    float dot[Queries]{};
#pragma unroll
    for (int group = 0; group < kHeadDim / 8; ++group) {
      unsigned words[Queries][4];
      Fence();
#pragma unroll
      for (int query = 0; query < Queries; ++query) {
#pragma unroll
        for (int word = 0; word < 4; ++word) {
          words[query][word] = near[query * (kHeadDim / 2) + group * 4 + word];
        }
      }
      // Odd queries run one dimension behind the even ones: two multiply-adds
      // issue together only when they read different registers.
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        float left[Queries];
        Fence();
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          const int index = step - query % 2;
          if (index >= 0 && index < 8) {
            left[query] = Widen(words[query][index / 2], index);
            Pin(left[query]);
          }
        }
        Fence();
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          const int index = step - query % 2;
          if (index >= 0 && index < 8) {
            dot[query] = __builtin_fmaf(
                left[query], Widen(key[group][index / 2], index), dot[query]);
          }
        }
      }
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      Finish(dot[query]);
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      const hip_bfloat16 score(static_cast<float>(hip_bfloat16(dot[query])) /
                               8.0F);
      scores[query * length + base + thread] = score.data;
      maximum[query] = fmaxf(maximum[query], static_cast<float>(score));
    }
  }

  const auto reduce = [=](float (&values)[Queries],
                          auto combine) __attribute__((always_inline)) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      reduction[query * kHeadDim + thread] = values[query];
    }
    __syncthreads();
    for (int stride = kHeadDim / 2; stride != 0; stride >>= 1) {
      if (thread < stride) {
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          float* slot = reduction + query * kHeadDim + thread;
          *slot = combine(slot[0], slot[stride]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      values[query] = reduction[query * kHeadDim];
    }
    // Every wave reads the results before the next reduction stores its values.
    __syncthreads();
  };
  reduce(maximum, [](float left, float right) __attribute__((always_inline)) {
    return fmaxf(left, right);
  });
  const auto exponential = [=](int query,
                               int token) __attribute__((always_inline)) {
    return expf(Widen(scores[query * length + token], 0) - maximum[query]);
  };
  float sum[Queries]{};
  for (int token = thread; token < tokens; token += kHeadDim) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      sum[query] += exponential(query, token);
    }
  }
  reduce(sum, [](float left, float right)
                  __attribute__((always_inline)) { return left + right; });
  for (int token = thread; token < length; token += kHeadDim) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      scores[query * length + token] =
          token < tokens ? Round(exponential(query, token) / sum[query]) : 0U;
    }
  }
  __syncthreads();

  const auto* value = reinterpret_cast<const Words*>(heads + 2U * matrix) +
                      static_cast<std::size_t>(head) * value_groups * kHeadDim +
                      thread;
  float context[Queries]{};
  for (int group = 0; group < value_groups; ++group) {
    const Words right = value[group * kHeadDim];
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      const Words left = *reinterpret_cast<const Words*>(
          scores + query * length + group * kValueTokens);
#pragma unroll
      for (int index = 0; index < kValueTokens; ++index) {
        context[query] =
            __builtin_fmaf(Widen(left[index / 2], index),
                           Widen(right[index / 2], index), context[query]);
      }
    }
  }
#pragma unroll
  for (int query = 0; query < Queries; ++query) {
    if (first + query < tokens) {
      output[static_cast<std::size_t>(first + query) * kHidden +
             head * kHeadDim + thread] = Round(context[query]);
    }
  }
}

__global__ void AllFiniteKernel(const float* values, std::size_t count,
                                std::uint32_t* finite) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count && !isfinite(values[index])) {
    atomicExch(finite, 0U);
  }
}

}  // namespace

void LaunchChunkLogMel(const float* input, void* output_bfloat16,
                       std::size_t frames, std::size_t chunks,
                       hipStream_t stream) {
  const std::size_t elements = chunks * kMelBins * kChunkFrames;
  hipLaunchKernelGGL(
      ChunkLogMelKernel, dim3(Blocks(elements)), dim3(kThreads), 0, stream,
      input, static_cast<hip_bfloat16*>(output_bfloat16), frames, elements);
}

void LaunchConvOutputLayout(const void* input_bfloat16, void* output_bfloat16,
                            std::size_t chunks, hipStream_t stream) {
  const std::size_t elements = chunks * kConvTime * kConvFlattened;
  hipLaunchKernelGGL(ConvOutputLayoutKernel, dim3(Blocks(elements)),
                     dim3(kThreads), 0, stream,
                     static_cast<const hip_bfloat16*>(input_bfloat16),
                     static_cast<hip_bfloat16*>(output_bfloat16),
                     static_cast<unsigned>(elements));
}

void LaunchAddPosition(const float* projected, float* output,
                       std::size_t tokens, hipStream_t stream) {
  const std::size_t elements = tokens * kHidden;
  hipLaunchKernelGGL(AddPositionKernel, dim3(Blocks(elements)), dim3(kThreads),
                     0, stream, projected, output,
                     static_cast<unsigned>(elements));
}

void LaunchLayerNormToBfloat16(const float* input, const void* weight_bfloat16,
                               const void* bias_bfloat16, void* output_bfloat16,
                               std::size_t rows, std::size_t columns,
                               float epsilon, hipStream_t stream) {
  hipLaunchKernelGGL(LayerNormToBfloat16Kernel, dim3(rows), dim3(kThreads),
                     2U * kThreads * sizeof(float), stream, input,
                     static_cast<const hip_bfloat16*>(weight_bfloat16),
                     static_cast<const hip_bfloat16*>(bias_bfloat16),
                     static_cast<hip_bfloat16*>(output_bfloat16), columns,
                     epsilon);
}

void LaunchBiasRoundBfloat16(float* values, const void* bias_bfloat16,
                             std::size_t rows, std::size_t columns,
                             hipStream_t stream) {
  const std::size_t elements = rows * columns;
  hipLaunchKernelGGL(
      BiasRoundBfloat16Kernel, dim3(Blocks(elements)), dim3(kThreads), 0,
      stream, values, static_cast<const hip_bfloat16*>(bias_bfloat16),
      static_cast<unsigned>(elements), static_cast<unsigned>(columns));
}

void LaunchBiasedResidualAddBfloat16(float* residual, const float* update,
                                     const void* bias_bfloat16,
                                     std::size_t tokens, hipStream_t stream) {
  const std::size_t elements = tokens * kHidden;
  hipLaunchKernelGGL(BiasedResidualAddBfloat16Kernel, dim3(Blocks(elements)),
                     dim3(kThreads), 0, stream, residual, update,
                     static_cast<const hip_bfloat16*>(bias_bfloat16),
                     static_cast<unsigned>(elements));
}

void LaunchBiasGeluToBfloat16(const float* input, const void* bias_bfloat16,
                              void* output_bfloat16, std::size_t rows,
                              std::size_t columns, hipStream_t stream) {
  const std::size_t elements = rows * columns;
  hipLaunchKernelGGL(
      BiasGeluToBfloat16Kernel, dim3(Blocks(elements)), dim3(kThreads), 0,
      stream, input, static_cast<const hip_bfloat16*>(bias_bfloat16),
      static_cast<hip_bfloat16*>(output_bfloat16),
      static_cast<unsigned>(elements), static_cast<unsigned>(columns));
}

void LaunchSplitAttentionHeads(
    const std::array<const float*, 3>& projections,
    const std::array<const void*, 3>& biases_bfloat16, void* heads_bfloat16,
    std::size_t tokens, hipStream_t stream) {
  hipLaunchKernelGGL(
      SplitAttentionHeadsKernel,
      dim3(kHeads, (tokens + kValueTokens - 1U) / kValueTokens), dim3(kHeadDim),
      0, stream, projections[0], projections[1], projections[2],
      static_cast<const hip_bfloat16*>(biases_bfloat16[0]),
      static_cast<const hip_bfloat16*>(biases_bfloat16[1]),
      static_cast<const hip_bfloat16*>(biases_bfloat16[2]),
      static_cast<std::uint16_t*>(heads_bfloat16), static_cast<int>(tokens));
}

void LaunchSelfAttention(const void* heads_bfloat16, void* output_bfloat16,
                         std::size_t tokens, hipStream_t stream) {
  constexpr std::size_t kMaxShared = 64U * 1024U;
  const std::size_t length = (tokens + kHeadDim - 1U) / kHeadDim * kHeadDim;
  const auto launch = [&]<int Queries>() {
    const std::size_t shared =
        Queries * (kHeadDim * sizeof(float) + length * sizeof(std::uint16_t));
    if (shared > kMaxShared) {
      return false;
    }
    hipLaunchKernelGGL(
        SelfAttentionKernel<Queries>,
        dim3((tokens + Queries - 1U) / Queries, kHeads), dim3(kHeadDim), shared,
        stream, static_cast<const std::uint16_t*>(heads_bfloat16),
        static_cast<std::uint16_t*>(output_bfloat16), static_cast<int>(tokens));
    return true;
  };
  // Four queries fit for ten minutes of audio.
  if (!launch.template operator()<4>() && !launch.template operator()<1>()) {
    throw std::invalid_argument("Qwen3-ASR audio window is too long");
  }
}

void LaunchAllFinite(const float* values, std::size_t count,
                     std::uint32_t* finite, hipStream_t stream) {
  if (count == 0U) {
    return;
  }
  hipLaunchKernelGGL(AllFiniteKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, values, count, finite);
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
