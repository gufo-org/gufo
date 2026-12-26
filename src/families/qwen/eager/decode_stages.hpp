#ifndef GUFO_FAMILIES_QWEN_EAGER_DECODE_STAGES_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_DECODE_STAGES_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/families/qwen/eager/packed_row_sums.hpp"
#include "src/families/qwen/eager/program_run.hpp"
#include "src/families/qwen/hip_common/group_wait.hpp"

// What the kernels that run a whole decode pass share: workgroups of four waves
// that take one work item after the other and wait for the stage before it.

// Lambdas in these kernels hold register-resident state: a call would spill it.
#define GUFO_INLINE __attribute__((always_inline))

namespace gufo::qwen::eager::stages {

inline constexpr std::uint32_t kLanes = 32;
inline constexpr std::uint32_t kWaves = 4;
inline constexpr std::uint32_t kThreads = kWaves * kLanes;

/// Reads a value that no kernel writes. A pointer to device memory has to be
/// read as one, not within a structure: only then does the compiler know what
/// it points to and emit global instead of flat accesses.
template<typename Value>
__device__ __forceinline__ Value Constant(const Value& value) {
  static_assert(sizeof(Value) % 4 == 0 && alignof(Value) >= 4);
  if constexpr (std::is_pointer_v<Value>)
    return *(const __attribute__((address_space(4))) Value*)&value;
  using Word = const __attribute__((address_space(4))) std::uint32_t;
  struct Words {
    std::uint32_t words[sizeof(Value) / 4];
  } copy;
  auto* source = (Word*)&value;
#pragma unroll
  for (std::size_t i = 0; i < sizeof(Value) / 4; ++i)
    copy.words[i] = source[i];
  return __builtin_bit_cast(Value, copy);
}

__device__ __forceinline__ PackedMatrix Constant(const PackedMatrix& matrix) {
  return {.units = Constant(matrix.units),
          .rows = Constant(matrix.rows),
          .escapes = Constant(matrix.escapes)};
}

__device__ __forceinline__ std::uint32_t WaveUniform(std::uint32_t value) {
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(value)));
}

__device__ __forceinline__ float WaveUniform(float value) {
  return __uint_as_float(WaveUniform(__float_as_uint(value)));
}

/// The thread's number in the workgroup, opaque to the compiler: what stages
/// derive from it stays inside them instead of in registers for the whole run.
/// In a larger workgroup the waves after the fourth repeat what the first do.
__device__ __forceinline__ std::uint32_t Thread() {
  std::uint32_t thread = threadIdx.x % kThreads;
  asm volatile("" : "+v"(thread));
  __builtin_assume(thread < kThreads);
  return thread;
}

__device__ __forceinline__ float Rounded(float value) {
  return static_cast<float>(hip_bfloat16(value));
}

/// Waits until `items` items of a stage are complete and their results visible
/// to the workgroup.
__device__ __forceinline__ void WaitFor(const std::uint32_t* done,
                                        std::uint32_t items) {
  // An acquire invalidates the caches, so only the poll that ends the wait has
  // one.
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
           items)
      __builtin_amdgcn_s_sleep(1);
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  }
  __syncthreads();
}

/// Holds back the first workgroup at some of its items, for tests.
__device__ __forceinline__ void Delay(const ProgramWait& wait,
                                      std::uint32_t item) {
  if (wait.delay == 0 || blockIdx.x != 0 || item % 4 != 0)
    return;
  for (std::uint32_t i = 0; i < wait.delay; ++i)
    __builtin_amdgcn_s_sleep(127);
}

/// group_wait's access to a program's counters, for one thread.
struct ProgramMemory {
  ProgramCounters* counters;
  std::uint32_t* stopped;

  template<group_wait::Order kOrder>
  __device__ __forceinline__ std::uint64_t Load() const {
    static_assert(kOrder == group_wait::Order::kRelaxed);
    return __hip_atomic_load(&counters->progress, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
  }
  template<group_wait::Order kOrder>
  __device__ __forceinline__ bool Replace(std::uint64_t& seen,
                                          std::uint64_t next) const {
    static_assert(kOrder == group_wait::Order::kRelaxed);
    return __hip_atomic_compare_exchange_strong(
        &counters->progress, &seen, next, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT);
  }
  __device__ __forceinline__ void Acquire() const {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  }
  __device__ __forceinline__ void Rest() const { __builtin_amdgcn_s_sleep(1); }
  __device__ __forceinline__ void TellHost() const {
    __hip_atomic_store(stopped, 1U, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
};

/// Waits until every item before `item`, the first of a stage, is complete and
/// its results visible to the workgroup. Ends the workgroup if the launch stops
/// before that (see `ProgramRun`), so nothing may be written for an item before
/// its wait.
__device__ __forceinline__ void WaitFor(ProgramCounters* counters,
                                        std::uint32_t item,
                                        const ProgramWait& wait) {
  __shared__ std::uint32_t ready;
  if (threadIdx.x == 0) {
    Delay(wait, item);
    ProgramMemory memory{counters, wait.stopped};
    ready = group_wait::LookOrStop(memory, item, wait.polls);
    Delay(wait, item);
  }
  // The next write of `ready` follows the barriers that complete this item.
  __syncthreads();
  if (WaveUniform(ready) == 0)
    __builtin_amdgcn_endpgm();
}

/// Counts an item of the calling workgroup as complete.
__device__ __forceinline__ void Complete(ProgramCounters* counters) {
  __syncthreads();
  if (threadIdx.x == 0)
    (void)__hip_atomic_fetch_add(&counters->progress, std::uint64_t{1},
                                 __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

/// How a workgroup takes the rows of a matrix: the waves of `shape` hold the
/// weights of `rows` rows at once. All workgroups together should hold about a
/// megabyte of them: the memory needs that much on its way.
struct RowPlan {
  std::uint32_t columns;
  PackedShape shape;
  std::uint32_t rows;

  [[nodiscard]] constexpr std::uint32_t slots() const {
    return kWaves / shape.waves;
  }
  /// The rows of a work item.
  [[nodiscard]] constexpr std::uint32_t item_rows() const {
    return slots() * rows;
  }
};

struct RowsLocal {
  /// By row, vector and wave of the summation order.
  float sums[2 * kWaves][8][8];
};

/// Sums the rows `row`, `row + slots`, ... of `matrix` of slot `slot`, the
/// calling thread's, over its waves and leaves their partial sums per vector in
/// local memory. `ready` waits until the inputs are there.
template<std::uint32_t kOrderWaves, RowPlan kPlan, std::uint32_t kVectors,
         typename Ready>
__device__ __forceinline__ void SumRows(const PackedMatrix& matrix,
                                        std::uint32_t row, std::uint32_t step,
                                        std::uint32_t slot,
                                        const hip_bfloat16* input,
                                        Ready&& ready, RowsLocal& local) {
  constexpr PackedShape kShape = kPlan.shape;
  constexpr std::uint32_t kRows = kPlan.rows;
  constexpr std::uint32_t kUnits = kPlan.columns / kPackedUnitWeights;
  const std::uint32_t wave = WaveUniform(threadIdx.x / kLanes);
  const std::uint32_t part = wave % kShape.waves;
  const PackedUnit* units[kRows];
  PackedRow infos[kRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    units[r] = reinterpret_cast<const PackedUnit*>(matrix.units) +
               static_cast<std::size_t>(row + r * step) * kUnits;
    infos[r] = Constant(matrix.rows[row + r * step]);
  }
  SumPackedRows<kOrderWaves, kShape, kVectors, kRows>(
      units, infos, matrix.escapes, reinterpret_cast<const uint4*>(input),
      kUnits, part, ready,
      [&](unsigned r, unsigned v, unsigned i, float total) GUFO_INLINE {
        local.sums[r * kPlan.slots() + slot][v][i * kShape.waves + part] =
            total;
      });
  __syncthreads();
}

template<std::uint32_t kOrderWaves, RowPlan kPlan>
__device__ __forceinline__ float Total(const float (&sums)[8]) {
  constexpr std::uint32_t kSums =
      kPackedSums<kOrderWaves, kPlan.shape> * kPlan.shape.waves;
  float total = sums[0];
#pragma unroll
  for (std::uint32_t i = 1; i < kSums; ++i)
    total += sums[i];
  return total;
}

/// Item `item` of a matrix's rows, or of the gate and up rows of the two
/// matrices and their SwiGLU. `output` is `[vector][rows]`, `activated` too.
/// One code for the stages of a shape: the instruction cache holds 32 KiB.
template<std::uint32_t kOrderWaves, RowPlan kPlan, std::uint32_t kVectors,
         typename Ready>
__device__ __forceinline__ void Rows(const PackedMatrix* matrices, bool swiglu,
                                     std::uint32_t item,
                                     const hip_bfloat16* input, float* output,
                                     hip_bfloat16* activated,
                                     std::uint32_t rows, Ready&& ready,
                                     RowsLocal& local) {
  static_assert(kPlan.slots() % 2 == 0);
  const std::uint32_t shift = swiglu ? 1 : 0;
  const std::uint32_t item_rows = kPlan.item_rows() >> shift;
  const std::uint32_t slot =
      WaveUniform(threadIdx.x / kLanes) / kPlan.shape.waves;
  SumRows<kOrderWaves, kPlan, kVectors>(
      Constant(matrices[slot & shift]), item * item_rows + (slot >> shift),
      kPlan.slots() >> shift, slot, input, ready, local);
  const std::uint32_t thread = Thread();
  if (thread >= item_rows * kVectors)
    return;
  const std::uint32_t at = thread % item_rows;
  const std::uint32_t vector = thread / item_rows;
  const std::size_t offset =
      static_cast<std::size_t>(vector) * rows + item * item_rows + at;
  const float sum = Total<kOrderWaves, kPlan>(local.sums[at << shift][vector]);
  if (swiglu) {
    const float gate = Rounded(sum);
    const float up =
        Rounded(Total<kOrderWaves, kPlan>(local.sums[2 * at + 1][vector]));
    const float scaled = Rounded(gate / (1.0F + expf(-gate)));
    activated[offset] = hip_bfloat16(scaled * up);
  } else {
    output[offset] = sum;
  }
}

/// Item `item` of a matrix's rows; `output` is `[vector][rows]`.
template<std::uint32_t kOrderWaves, RowPlan kPlan, std::uint32_t kVectors,
         typename Ready>
__device__ __forceinline__ void Rows(const PackedMatrix& matrix,
                                     std::uint32_t item,
                                     const hip_bfloat16* input, float* output,
                                     std::uint32_t rows, Ready&& ready,
                                     RowsLocal& local) {
  constexpr std::uint32_t kRows = kPlan.item_rows();
  const std::uint32_t slot =
      WaveUniform(threadIdx.x / kLanes) / kPlan.shape.waves;
  SumRows<kOrderWaves, kPlan, kVectors>(
      matrix, item * kRows + slot, kPlan.slots(), slot, input, ready, local);
  const std::uint32_t thread = Thread();
  if (thread < kRows * kVectors)
    output[(thread / kRows) * rows + item * kRows + thread % kRows] =
        Total<kOrderWaves, kPlan>(local.sums[thread % kRows][thread / kRows]);
}

struct NormLocal {
  float sums[kThreads];
};

/// The RMSNorm of the BF16 values `values`, those of indices `thread + 128 i`,
/// of a row, which also go to `hidden`. Every thread of the workgroup ends with
/// the whole sum after one exchange, in the order
/// LaunchBfloat16ResidualAddRMSNorm adds it up. `output[i]` takes column `i`.
template<std::uint32_t kSize, std::uint32_t kPer, typename Output>
__device__ __forceinline__ void Normalize(const float (&values)[kPer],
                                          const float (&scales)[kPer],
                                          float epsilon, float* hidden,
                                          Output output, NormLocal& local) {
  static_assert(kPer == kSize / kThreads);
  const std::uint32_t thread = Thread();
  const std::uint32_t lane = thread % kLanes;
  float sums[2] = {};
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    sums[i % 2] += values[i] * values[i];
  local.sums[thread] = sums[0] + sums[1];
  __syncthreads();
  float sum = (local.sums[lane] + local.sums[lane + 64]) +
              (local.sums[lane + 32] + local.sums[lane + 96]);
#pragma unroll
  for (int offset = 16; offset != 0; offset /= 2)
    sum += __shfl_down(sum, offset, 32);
  const float mean = WaveUniform(sum) / static_cast<float>(kSize);
  const float inverse_rms = rsqrtf(mean + epsilon);
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i) {
    hidden[thread + i * kThreads] = values[i];
    output[thread + i * kThreads] =
        hip_bfloat16(Rounded(values[i] * inverse_rms) * scales[i]);
  }
}

/// Rounds the row `hidden` and normalizes it.
template<std::uint32_t kSize, typename Output>
__device__ __forceinline__ void NormalizeRow(const float* weight, float epsilon,
                                             float* hidden, Output output,
                                             NormLocal& local) {
  constexpr std::uint32_t kPer = kSize / kThreads;
  const std::uint32_t thread = Thread();
  float scales[kPer];
  float values[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i) {
    scales[i] = weight[thread + i * kThreads];
    values[i] = Rounded(hidden[thread + i * kThreads]);
  }
  Normalize<kSize>(values, scales, epsilon, hidden, output, local);
}

/// Adds the row `update`, there once `ready` returns, to the residual `hidden`
/// and normalizes it.
template<std::uint32_t kSize, typename Update, typename Output, typename Ready>
__device__ __forceinline__ void AddAndNormalize(Update update,
                                                const float* weight,
                                                float epsilon, float* hidden,
                                                Output output, Ready&& ready,
                                                NormLocal& local) {
  constexpr std::uint32_t kPer = kSize / kThreads;
  const std::uint32_t thread = Thread();
  float scales[kPer];
  float values[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i) {
    scales[i] = weight[thread + i * kThreads];
    values[i] = hidden[thread + i * kThreads];
  }
  ready();
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    values[i] =
        Rounded(Rounded(values[i]) + Rounded(update[thread + i * kThreads]));
  Normalize<kSize>(values, scales, epsilon, hidden, output, local);
}

/// The QK norm of the 128 BF16 values of a head, of which a lane has those of
/// indices `lane + 32 i`, and their rotary embedding, as
/// LaunchBfloat16QkNormRoPE computes them.
__device__ __forceinline__ void NormalizeAndRotate(float (&x)[4],
                                                   const float (&scales)[4],
                                                   const float2 (&angles)[2],
                                                   float epsilon) {
  // The products are exact.
  float sum = (x[0] * x[0] + x[2] * x[2]) + (x[1] * x[1] + x[3] * x[3]);
#pragma unroll
  for (int offset = 16; offset != 0; offset /= 2)
    sum += __shfl_down(sum, offset, 32);
  const float mean = WaveUniform(sum) / 128.0F;
  const float inverse_rms = rsqrtf(mean + epsilon);
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i)
    x[i] = Rounded(Rounded(x[i] * inverse_rms) * scales[i]);
#pragma unroll
  for (std::uint32_t i = 0; i < 2; ++i) {
    const float first = x[i];
    const float second = x[i + 2];
    const float first_cos = Rounded(first * angles[i].x);
    const float second_sin = Rounded(second * angles[i].y);
    const float second_cos = Rounded(second * angles[i].x);
    const float first_sin = Rounded(first * angles[i].y);
    x[i] = Rounded(first_cos - second_sin);
    x[i + 2] = Rounded(second_cos + first_sin);
  }
}

}  // namespace gufo::qwen::eager::stages

#endif  // GUFO_FAMILIES_QWEN_EAGER_DECODE_STAGES_HPP_
