#pragma once

#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/low_rank.hpp>
#include <initializer_list>
#include <utility>

#include "src/families/qwen/kernels/ops/norm_residual.hpp"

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

// hidden += steer(update) for `rows` hidden-width rows at a steered site of
// the plan, in one fused pass. Returns false, launching nothing, when there
// is no plan or the site is not steered; the caller then adds as usual.
inline bool SteerResidual(const DeviceLoraPlan* plan, std::uint32_t site,
                          float* hidden, float* update, std::size_t rows,
                          std::size_t hidden_size, hipStream_t stream) {
  return plan != nullptr &&
         plan->SteerResidualAdd(
             site, hidden, update, hidden,
             {static_cast<std::uint32_t>(rows),
              static_cast<std::uint32_t>(hidden_size), hidden_size},
             stream);
}

// SteerResidual followed by the RMS norm of the updated row into `normed`,
// in one pass (LaunchSteerResidualRMSNorm): a decode row's residual add and
// the norm that reads it. Returns false, launching nothing, as SteerResidual.
inline bool SteerResidualNorm(const DeviceLoraPlan* plan, std::uint32_t site,
                              float* hidden, float* update, const float* weight,
                              float* normed, std::size_t hidden_size, float eps,
                              hipStream_t stream) {
  if (plan == nullptr || !plan->Steers(site))
    return false;
  const auto width = static_cast<std::uint32_t>(hidden_size);
  const SteeringTerm term =
      plan->FuseSteer(site, update, {1, width, hidden_size}, stream);
  LaunchSteerResidualRMSNorm(hidden, update, term, weight, normed, hidden_size,
                             eps, stream);
  return true;
}
}  // namespace gufo::hip
