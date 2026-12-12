#pragma once

#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/low_rank.hpp>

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
// Steering sites share the LoRA numbering: both writes of a layer are
// ablated, and addition lands on its FFN down write (the layer's output).
ext::TextLoraRegistration RegisterQwenSteering(const QwenGpuModel& model,
                                               const std::string& path,
                                               ext::TextAdapterKind kind);

// Steers `rows` hidden-width F32 rows in place at a site of the plan.
inline void SteerRows(const DeviceLoraPlan& plan, std::uint32_t site, float* y,
                      std::size_t rows, std::size_t hidden,
                      hipStream_t stream) {
  plan.Steer(site, y, {static_cast<std::uint32_t>(rows), 0, hidden}, stream);
}
}  // namespace gufo::hip
