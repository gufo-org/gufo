// Draft-count plans: what a decode step or batch would choose, so a TP=2 peer
// can run it with the same width (Session::DecodeStep's `drafts`,
// Session::DecodeBatchPlanned).

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp {

std::optional<std::uint32_t> Session::PlanDecode(
    std::size_t max_tokens, const sampling::SamplerState& sampler,
    std::uint32_t occupancy) const {
  if (!valid_ || !MtpEnabled() || tokens_.empty() || max_tokens == 0)
    return std::nullopt;
  // As PrepareDecode chooses for a step without a batch plan.
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap = std::min<std::size_t>(
      {max_tokens, room, model_->executor_->max_speculative()});
  if (cap <= 1)
    return std::nullopt;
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
  return ChooseBatch(requests).drafts;
}

Session::BatchPlan Session::ChooseBatch(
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
    return {};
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
  auto& policy = CohortPolicy(requests);
  BatchPlan plan;
  plan.mixed_pair =
      requests.size() == 2 &&
      &policy == &requests.front().session->model_->mixed_policy_ &&
      std::ranges::all_of(requests, [](const auto& r) {
        return !r.drafts && !r.sampler->HasConstraint() &&
               r.sampler->config().temperature == 0.0F;
      });
  // With no acceptance history, one proposal supplies the first
  // observation. Let a continuing peer use the rest of the block.
  if (plan.mixed_pair && rows[0].budget && rows[1].budget &&
      (!rows[0].acceptance->ExploredDepth() ||
       !rows[1].acceptance->ExploredDepth())) {
    plan.opening = true;
    plan.drafts = std::min(rows[0].budget, rows[1].budget);
  } else {
    // Observe resets the streak after an origin change. Already account
    // for the pending reset when two experienced lanes join.
    const bool returning =
        plan.mixed_pair && std::ranges::any_of(requests, [](const auto& r) {
          return r.session->catch_up_.origin != CatchUp::kMixed;
        });
    plan.drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context,
                      plan.mixed_pair ? &plan.probe : nullptr, returning);
  }
  return plan;
}

}  // namespace gufo::models::qwen4exp
