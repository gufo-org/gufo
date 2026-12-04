#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

#include <stdexcept>

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_default_ops.hip.hpp"

namespace gufo::models::qwen4exp::rocm::testing {

const Qwen4expOps& OpsForHidden(std::uint32_t hidden) {
  static constexpr Qwen4expOps kFlashNext = DefaultOps<kFlashNextGeometry>();
  static constexpr Qwen4expOps kQwen4 = DefaultOps<kQwen4_35B_A3BGeometry>();
  if (hidden == kFlashNextGeometry.hidden)
    return kFlashNext;
  if (hidden == kQwen4_35B_A3BGeometry.hidden)
    return kQwen4;
  throw std::invalid_argument("no known qwen4exp geometry is this wide");
}

}  // namespace gufo::models::qwen4exp::rocm::testing
