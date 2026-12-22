#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"

#include <algorithm>
#include <cmath>

namespace gufo::models::qwen4exp {
namespace {

using sampling::LogitCandidate;
using sampling::SamplerState;
using sampling::TokenId;

/// The width of a greedy row whose grammar mask is not cached: the model
/// nearly always proposes an allowed token first.
constexpr std::uint32_t kUnmaskedGreedyTop = 8;

/// How many of a row's best allowed tokens a selection reads; 0 for more
/// than a top-k.
std::size_t SelectionWidth(const sampling::SamplingConfig& config) {
  if (config.temperature == 0.0F)
    return 1;
  if (config.top_k <= 0)
    return 0;
  return std::max(static_cast<std::size_t>(config.top_k),
                  std::max<std::size_t>(config.min_keep, 1));
}

bool Admits(const sampling::TokenBitmask& mask, TokenId token) {
  return token / 32 < mask.words.size() &&
         (mask.words[token / 32] >> (token % 32) & 1U) != 0;
}

/// The entries of `row` among which `sampler` selects its `width` best, in
/// the row's order, or nullopt when tokens outside the row could compete. A
/// penalty never raises a logit (PlanScreen), so no token below `width`
/// allowed, unpenalized ones is selected.
std::optional<std::vector<LogitCandidate>> Deciding(const SamplerState& sampler,
                                                    const ScreenedRow& row,
                                                    std::size_t width) {
  if (!row.complete || width == 0)
    return std::nullopt;
  std::shared_ptr<const sampling::TokenBitmask> mask;
  if (sampler.HasConstraint())
    mask = sampler.CachedConstraintBitmask();
  if (row.allowed && row.allowed != mask)
    return std::nullopt;
  const bool query = sampler.HasConstraint() && !mask;
  const bool filter = mask && mask->restricts && !row.allowed;
  const auto penalties = sampler.penalties();
  std::vector<LogitCandidate> entries;
  entries.reserve(row.entries.size());
  std::size_t counted = 0;
  for (const auto& entry : row.entries) {
    if ((filter && !Admits(*mask, entry.token)) ||
        (query && !sampler.AllowsToken(entry.token)))
      continue;
    entries.push_back(entry);
    if (!std::ranges::binary_search(penalties, entry.token, {},
                                    &sampling::TokenPenalty::token) &&
        ++counted == width)
      return entries;
  }
  // Fewer tokens decide only when no threshold cut the row.
  if (entries.empty() ||
      row.threshold != -std::numeric_limits<float>::infinity())
    return std::nullopt;
  return entries;
}

}  // namespace

std::optional<ScreenPlan> PlanScreen(const SamplerState& sampler,
                                     std::span<const std::int32_t> chain) {
  const auto& config = sampler.config();
  const auto width = SelectionWidth(config);
  if (config.logprobs || width == 0 || width > kMaxScreenTop ||
      config.repeat_penalty < 1.0F || config.frequency_penalty < 0.0F ||
      config.presence_penalty < 0.0F)
    return std::nullopt;
  const auto top = static_cast<std::uint32_t>(width);
  ScreenPlan plan;
  plan.rows.resize(chain.size(), {.top = top, .allowed = nullptr});
  if (config.penalties_enabled()) {
    // The later rows' selections also penalize the chain before them.
    plan.quiet.reserve(sampler.penalties().size() + chain.size());
    for (const auto& penalty : sampler.penalties())
      plan.quiet.push_back(static_cast<std::int32_t>(penalty.token));
    plan.quiet.insert(plan.quiet.end(), chain.begin(), chain.end());
  }
  if (!config.constraint)
    return plan;
  const auto wide =
      config.temperature == 0.0F ? kUnmaskedGreedyTop : kMaxScreenTop;
  auto walk = sampler;
  for (std::size_t i = 0; i < chain.size(); ++i) {
    const auto token = static_cast<TokenId>(chain[i]);
    if (!walk.AllowsToken(token)) {
      // The grammar ends the chain here: nothing reads the later rows.
      std::fill(plan.rows.begin() + static_cast<std::ptrdiff_t>(i),
                plan.rows.end(), ScreenPlan::Row{});
      break;
    }
    walk.Accept(token);
    auto& row = plan.rows[i];
    if (auto mask = walk.CachedConstraintBitmask(); mask == nullptr) {
      row.top = wide;
      plan.unmasked = plan.unmasked || !walk.ForcedToken();
    } else if (mask->restricts)
      row.allowed = std::move(mask);
  }
  return plan;
}

std::optional<sampling::SamplingDistribution> ScreenedDistribution(
    const SamplerState& sampler, const ScreenedRow& row) {
  if (const auto forced = sampler.ForcedToken())
    return sampling::SamplingDistribution({{*forced, 1.0}});
  if (sampler.config().temperature == 0.0F)
    return std::nullopt;
  const auto entries = Deciding(sampler, row, SelectionWidth(sampler.config()));
  if (!entries)
    return std::nullopt;
  return sampler.HasConstraint()
             ? sampler.WithoutConstraint().DistributionFromCandidates(*entries)
             : sampler.DistributionFromCandidates(*entries);
}

std::optional<TokenId> ScreenedArgmax(const SamplerState& sampler,
                                      const ScreenedRow& row) {
  if (const auto forced = sampler.ForcedToken())
    return forced;
  if (sampler.config().temperature != 0.0F)
    return std::nullopt;
  auto entries = Deciding(sampler, row, 1);
  if (!entries)
    return std::nullopt;
  if (!sampler.config().penalties_enabled())
    return entries->front().token;
  // Equal penalized logits select the lowest token.
  std::ranges::sort(*entries, {}, &LogitCandidate::token);
  std::vector<float> logits;
  std::vector<TokenId> tokens;
  for (const auto& entry : *entries) {
    logits.push_back(entry.value);
    tokens.push_back(entry.token);
  }
  const auto best =
      sampler.WithoutConstraint().Distribution(logits, tokens).best_token();
  return tokens[best];
}

}  // namespace gufo::models::qwen4exp
