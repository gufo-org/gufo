#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_

#include <hip/hip_runtime.h>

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

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HIP_HPP_
