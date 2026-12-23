// Token selection from a screened output head: the rows a pass keeps
// (ScreenPlan), and the full row where they do not decide it.
#include <cstdint>
#include <future>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"

namespace gufo::models::qwen4exp {

void Session::ExpectSelection(const sampling::SamplerState& sampler,
                              std::int32_t token) {
  expected_selection_ = PlanSelections(sampler, std::span(&token, 1));
}

std::optional<ScreenPlan> Session::PlanSelections(
    const sampling::SamplerState& sampler,
    std::span<const std::int32_t> chain) {
  auto plan = PlanScreen(sampler, chain);
  masks_built_ = plan && plan->unmasked
                     ? model_->mask_builder_.Build(sampler, chain)
                     : std::shared_future<void>{};
  return plan;
}

template<typename T>
std::optional<T> Session::DecideScreened(
    std::optional<T> (*select)(const sampling::SamplerState&,
                               const ScreenedRow&),
    const sampling::SamplerState& sampler, const ScreenedRow& screened,
    std::uint64_t pass, std::uint32_t row) const {
  if (auto selected = select(sampler, screened))
    return selected;
  if (!sampler.HasConstraint())
    return std::nullopt;
  // A grammar that excludes the largest logits usually allows few tokens, and
  // only their logits are needed. Its mask was built during the pass.
  if (masks_built_.valid())
    masks_built_.wait();
  (void)sampler.NeedsConstraintMask();
  return select(sampler,
                model_->executor_->ReadAllowedRow(
                    *session_, pass, row, sampler.CachedConstraintBitmask()));
}

// FinishDecode verifies sampled blocks by it.
template std::optional<sampling::SamplingDistribution> Session::DecideScreened(
    std::optional<sampling::SamplingDistribution> (*)(
        const sampling::SamplerState&, const ScreenedRow&),
    const sampling::SamplerState&, const ScreenedRow&, std::uint64_t,
    std::uint32_t) const;

void Session::KeepScreenedRow(std::uint64_t pass, std::uint32_t row,
                              std::uint32_t offset) {
  logits_screened_ = pass;
  if (pass == 0)
    return;
  logits_screened_row_ = row;
  screened_row_ = model_->executor_->ReadScreenedRow(offset + row);
  frontier_argmax_.reset();
}

std::optional<std::int32_t> Session::SelectScreened(
    sampling::SamplerState& sampler) const {
  if (logits_screened_ == 0 || sampler.config().logprobs)
    return std::nullopt;
  const auto token = sampler.ForcedToken() || sampler.SaveDrawState().pending
                         ? sampler.Sample(logits_)  // reads no logit
                         : DrawScreened(sampler, screened_row_,
                                        logits_screened_, logits_screened_row_);
  return token ? std::optional(static_cast<std::int32_t>(*token))
               : std::nullopt;
}

std::optional<sampling::TokenId> Session::DrawScreened(
    sampling::SamplerState& sampler, const ScreenedRow& screened,
    std::uint64_t pass, std::uint32_t row) const {
  if (sampler.config().temperature == 0.0F)
    return DecideScreened(ScreenedArgmax, sampler, screened, pass, row);
  if (const auto forced = sampler.ForcedToken())
    return forced;  // without a draw, as SamplerState::Sample
  const auto distribution =
      DecideScreened(ScreenedDistribution, sampler, screened, pass, row);
  if (!distribution)
    return std::nullopt;
  return distribution->Sample(sampler.mutable_rng_state());
}

std::int32_t Session::Select(sampling::SamplerState& sampler) const {
  if (valid_) {
    if (const auto token = SelectScreened(sampler))
      return *token;
  }
  const auto logits = Logits();
  if (logits.empty())
    throw std::runtime_error("token selection has no logits");
  return static_cast<std::int32_t>(sampler.Sample(logits));
}

bool Session::CompleteLogits(std::string* error_msg) const {
  if (logits_screened_ == 0)
    return true;
  if (!model_->executor_->FullHeadRow(*session_, logits_screened_,
                                      logits_screened_row_, logits_, error_msg))
    return false;
  logits_screened_ = 0;
  return true;
}

}  // namespace gufo::models::qwen4exp
