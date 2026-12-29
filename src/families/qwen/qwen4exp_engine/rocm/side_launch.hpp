#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_SIDE_LAUNCH_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_SIDE_LAUNCH_HPP_

#include <hip/hip_runtime.h>

#include <string>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Work queued on the side stream between Start and Finish. The fork and join
/// must both be in the captured graph. Finish restores the main stream for
/// independent work; JoinSide waits at the first consumer. Early returns and
/// exceptions must not let either stream outlive its scratch.
struct Executor::SideLaunch {
  const Executor& e;
  hipStream_t main{e.stream_};
  bool active{false};
  bool finished{false};

  bool Start(std::string* error_msg);
  hipError_t Finish() noexcept;
  ~SideLaunch();
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_SIDE_LAUNCH_HPP_
