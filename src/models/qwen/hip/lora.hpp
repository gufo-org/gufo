#pragma once

#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/device_lora.hpp>

#include "src/families/qwen/kernels/ops/qwen_low_rank.hpp"

namespace gufo::hip {
class QwenGpuModel;

// Each layer has one mixer (attention or recurrence) followed by FFN down.
constexpr std::uint32_t MixerSite(std::uint32_t layer) {
  return 2 * layer;
}
constexpr std::uint32_t DownSite(std::uint32_t layer) {
  return 2 * layer + 1;
}

ext::TextLoraRegistration RegisterQwenLora(const QwenGpuModel& model,
                                           const std::string& path);
}  // namespace gufo::hip
