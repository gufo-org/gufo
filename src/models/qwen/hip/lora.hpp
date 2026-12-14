#pragma once

#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/low_rank.hpp>
#include <initializer_list>
#include <utility>

namespace gufo::hip {
class QwenGpuModel;

// Adapter sites of one layer. Attention layers declare the attention input
// slots, recurrent layers the recurrent ones; both declare the mixer output
// (attention or recurrent) and all three FFN projections.
enum LoraSlot : std::uint32_t {
  kLoraMixerOut,
  kLoraFfnDown,
  kLoraAttnQ,
  kLoraAttnK,
  kLoraAttnV,
  kLoraSsmQkv,
  kLoraSsmGate,
  kLoraSsmAlpha,
  kLoraSsmBeta,
  kLoraFfnGate,
  kLoraFfnUp,
  kLoraSlots
};
constexpr std::uint32_t LoraSite(std::uint32_t layer, LoraSlot slot) {
  return layer * kLoraSlots + slot;
}

inline bool HasFfnInputs(const DeviceLoraPlan& lora, std::uint32_t layer) {
  return !lora.sites[LoraSite(layer, kLoraFfnGate)].empty() ||
         !lora.sites[LoraSite(layer, kLoraFfnUp)].empty();
}

// Decode and verification updates of `layer`'s input projections, each read
// from the normed rows and added onto its projection's output.
inline void AddInputs(
    const DeviceLoraPlan& lora, std::uint32_t layer, const float* normed,
    std::size_t rows,
    std::initializer_list<std::pair<LoraSlot, float*>> projections,
    hipStream_t stream) {
  for (const auto& [slot, projection] : projections)
    lora.Add(LoraSite(layer, slot), normed, projection, rows,
             LowRankRegime::SmallRows, stream);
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
