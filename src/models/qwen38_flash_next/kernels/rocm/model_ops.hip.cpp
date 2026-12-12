#include "src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp"

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_default_ops.hip.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

const qwen4exp::rocm::Qwen4expOps& Ops() noexcept {
  // Every entry is the family default today.
  static constexpr qwen4exp::rocm::Qwen4expOps kOps =
      qwen4exp::rocm::DefaultOps<qwen4exp::kFlashNextGeometry>();
  return kOps;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
