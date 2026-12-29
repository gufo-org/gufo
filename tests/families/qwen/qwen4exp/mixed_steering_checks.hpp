#ifndef GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_MIXED_STEERING_CHECKS_HPP_
#define GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_MIXED_STEERING_CHECKS_HPP_

#include <cstdint>
#include <filesystem>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <memory>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp::testing {

struct MixedSteeringAccess {
  rocm::Session& (*state)(Session&);
  rocm::Executor& (*executor)(Model&);
  std::pair<std::uint32_t, std::uint32_t> (*pending)(const rocm::Session&);
  void (*set_logit_check)(rocm::Session&, decltype(&hip::CheckLoraLogits));
  void (*set_plan)(rocm::Session&, const Model&,
                   const std::shared_ptr<const ext::TextLoraSelection>&);
};

// #2458: per-row mixed steering decode across AR and MTP lanes, fused and
// unfused combine widths, image/snapshot/handle gates, and nonfinite /
// cancellation isolation under both full and screened output heads.
void CheckMixedSteering(const std::shared_ptr<Model>& model,
                        const std::filesystem::path& dir,
                        const MixedSteeringAccess& access);

}  // namespace gufo::models::qwen4exp::testing

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_MIXED_STEERING_CHECKS_HPP_
