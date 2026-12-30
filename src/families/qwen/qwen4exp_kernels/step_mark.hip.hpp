#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "src/families/qwen/qwen4exp_kernels/step_mark.hpp"

namespace gufo::models::qwen4exp::rocm {

/// The first thread of `block`, on entry. No other one waits for the argument.
__device__ __forceinline__ void MarkStart(const StepMark& mark,
                                          unsigned block = 0) {
  if (blockIdx.x == block && threadIdx.x == 0 && mark.at != nullptr) {
    __hip_atomic_store(mark.at, mark.value, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// One thread of the launch's last block.
__device__ __forceinline__ void MarkEnd(const StepMark& mark) {
  if (mark.at != nullptr) {
    __hip_atomic_store(mark.at, mark.value + 1, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Loads weights nothing reads again in this step: nontemporal loads leave
/// the last-level cache to the weights read ahead (StepReader).
template<typename T>
__device__ __forceinline__ T LoadOnce(const T* p) {
  T value;
  if constexpr (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4) {
    using Word = std::conditional_t<
        sizeof(T) == 1, std::uint8_t,
        std::conditional_t<sizeof(T) == 2, std::uint16_t, std::uint32_t>>;
    const Word word =
        __builtin_nontemporal_load(reinterpret_cast<const Word*>(p));
    __builtin_memcpy(&value, &word, sizeof(T));
  } else {
    static_assert(sizeof(T) == 8 || sizeof(T) == 16);
    using Words = std::uint32_t
        __attribute__((ext_vector_type(sizeof(T) / 4), aligned(alignof(T))));
    const Words words =
        __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
    __builtin_memcpy(&value, &words, sizeof(T));
  }
  return value;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_
