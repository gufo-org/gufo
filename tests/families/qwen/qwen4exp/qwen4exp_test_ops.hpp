#pragma once

// The family's default operator tables at both known geometries, for tests
// that exercise shared kernels without a model extension.

#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace gufo::models::qwen4exp::rocm::testing {

/// DefaultOps<G>() of the known geometry whose stream is `hidden` wide
/// (2560: Flash-Next, 2048: Qwen4-35B-A3B).
[[nodiscard]] const Qwen4expOps& OpsForHidden(std::uint32_t hidden);

}  // namespace gufo::models::qwen4exp::rocm::testing
