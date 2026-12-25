// Draft-count plans: what a decode step or batch would choose, so a TP=2 peer
// can run it with the same width (Session::DecodeStep's `drafts`,
// Session::DecodeBatchPlanned).

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/runtime/hip/arch.hpp"

namespace gufo::models::qwen4exp {

void Model::CalibrateDflash2Policy() {
  if (!weights_ || !device_)
    return;
  const Config& c = weights_->config;
  int dev = 0;
  hipDeviceProp_t prop{};
  const bool rdna4 = hipGetDevice(&dev) == hipSuccess &&
                     hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                     gufo::hip::IsRdna4(prop.gcnArchName);
  if (!rdna4 || c.hidden_size != 2048 || c.num_layers != 40 ||
      c.hc_low_rank != 256)
    return;
  // Calibrate DFlash2 verification costs on discrete RDNA 4 GPUs (R9700 1x/2x),
  // where marginal per-draft verification cost is flatter than Strix Halo's
  // default table.
  const double stock_one1 = d2_policy_.one[1] > 0.0 ? d2_policy_.one[1] : 15.4;
  if (device_->tp_world_size() == 2) {
    d2_policy_.one = {0.0, 5.63, 6.38, 6.93, 7.45, 8.07, 8.49, 8.87, 9.34};
    d2_policy_.base = {0.0,   5.63,  8.50,  10.20, 11.80,
                       13.00, 14.00, 14.80, 15.60};
    d2_policy_.slope = {0.56, 0.50, 0.45};
    d2_policy_.draft = 0.77;
    d2_policy_.draft_per_session = 0.14;
  } else {
    d2_policy_.one = {0.0, 7.21, 8.10, 8.95, 9.80, 10.60, 11.35, 12.10, 12.80};
    d2_policy_.draft = 0.77;
    d2_policy_.draft_per_session = 0.22;
    const double scale = d2_policy_.one[1] / stock_one1;
    for (double& b : d2_policy_.base)
      b *= scale;
    for (double& s : d2_policy_.slope)
      s *= scale;
  }
}

std::optional<std::uint32_t> Session::PlanDecode(
    std::size_t max_tokens, const sampling::SamplerState& sampler,
    std::uint32_t occupancy) const {
  if (!valid_ || (!MtpEnabled() && !D2Enabled()) || tokens_.empty() ||
      max_tokens == 0)
    return std::nullopt;
  // As PrepareDecode chooses for a step without a batch plan.
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap = std::min<std::size_t>(
      {max_tokens, room, model_->executor_->max_speculative()});
  if (cap <= 1)
    return std::nullopt;
  if (D2Enabled()) {
    return std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                   model_->options_.max_draft_tokens);
  }
  const bool sampled = sampler.config().uses_random_sampling();
  const auto drafts = draft_length_.Choose(
      static_cast<std::uint32_t>(cap - 1),
      static_cast<std::uint32_t>(tokens_.size()),
      MtpPolicyConcurrency(sampled, sampler.config().seed >= 0, false,
                           occupancy));
  return drafts == 0
             ? 0U
             : std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                       model_->options_.max_draft_tokens);
}

MtpBatchController& Session::CohortPolicy(
    std::span<const DecodeRequest> requests) {
  auto& first = *requests.front().session;
  auto& mixed = first.model_->mixed_policy_;
  for (const auto& r : requests)
    if (!hip::DeviceLoraPlan::Compatible(first.session_->lora_.get(),
                                         r.session->session_->lora_.get()))
      return mixed;
  return first.BatchPolicy();
}

std::optional<std::uint32_t> Session::PlanBatch(
    std::span<const DecodeRequest> requests) {
  if (requests.size() < 2 || requests.size() > 8 ||
      !std::ranges::all_of(requests,
                           [](const auto& r) {
                             return r.session != nullptr &&
                                    r.sampler != nullptr &&
                                    r.session->MtpEnabled();
                           }) ||
      std::ranges::any_of(requests, [](const auto& r) {
        return r.sampler->config().uses_random_sampling();
      }))
    return std::nullopt;
  const auto& exec = *requests.front().session->model_->executor_;
  std::array<MtpBatchController::Row, 8> rows{};
  std::uint32_t batch_context = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    const auto cap = std::min<std::size_t>(
        r.max_tokens, r.session->ContextSize() - r.session->Position());
    rows[i] = {&r.session->draft_length_,
               static_cast<std::uint32_t>(
                   std::min<std::size_t>(cap, exec.max_speculative())) -
                   (cap != 0)};
    batch_context = std::max(batch_context, r.session->Position());
  }
  return CohortPolicy(requests).Choose(std::span(rows).first(requests.size()),
                                       batch_context);
}

}  // namespace gufo::models::qwen4exp
