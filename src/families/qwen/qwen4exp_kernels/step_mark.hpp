#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HPP_

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// Where a launch of a decode step says that it has started, for the reader
/// that loads the step's weights ahead of it (StepReader in the engine). A
/// launch that also says when it is over stores `value` + 1. A null `at`
/// says nothing.
struct StepMark {
  std::uint32_t* at{nullptr};
  std::uint32_t value{0};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_STEP_MARK_HPP_
