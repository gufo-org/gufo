#pragma once

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp"
#include "src/models/qwen38_flash_next/traits.hpp"

namespace qwen38_flash_next_test {

/// `options` for the shared engine, bound to Flash-Next: its ModelTraits and
/// operator table.
inline gufo::models::qwen4exp::ModelOptions FlashNext(
    gufo::models::qwen4exp::ModelOptions options) {
  options.traits = &gufo::models::qwen38_flash_next::Traits();
  options.ops = &gufo::models::qwen38_flash_next::rocm::Ops();
  return options;
}

}  // namespace qwen38_flash_next_test
