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

/// How far above the threshold the tokens stand that a cut row leaves out
/// (CutDistribution), so that no sum rounds them below the real ones.
constexpr float kCutMargin = 0.01F;

/// ScreenPlan::Row::span of a selection. Top-p normalizes by the mass of the
/// whole top-k: tokens this far down hold less than exp(-kTailMargin) of the
/// mass it leaves out, which rarely moves its cut (1 of 540 rows of real
/// text at top-k 20, top-p 0.95; those read the whole row).
float SelectionSpan(const sampling::SamplingConfig& config, std::size_t width) {
  constexpr float kTailMargin = 4.0F;
  float span = std::numeric_limits<float>::infinity();
  if (config.temperature == 0.0F || config.min_keep > 1)
    return span;
  if (config.top_p < 1.0F)
    span = config.temperature *
           (std::log(static_cast<float>(width) / (1.0F - config.top_p)) +
            kTailMargin);
  if (config.min_p > 0.0F)
    span = std::min(
        span, config.temperature * -std::log(config.min_p) + 2.0F * kCutMargin);
  return span;
}

/// The most `sampler`'s penalties lower a logit once it accepted `length`
/// more tokens, rounded up.
float LargestPenalty(const SamplerState& sampler, std::size_t length) {
  const auto& config = sampler.config();
  if (config.repeat_penalty != 1.0F)  // in proportion to the logit
    return std::numeric_limits<float>::infinity();
  std::uint32_t count = 0;
  for (const auto& penalty : sampler.penalties())
    count = std::max(count, penalty.generated_count);
  const float most =
      config.presence_penalty +
      config.frequency_penalty * static_cast<float>(count + length);
  return most * 1.001F + 1e-3F;
}

/// `entry`'s logit under `sampler`'s penalties.
double Penalized(const SamplerState& sampler, const LogitCandidate& entry) {
  const auto& config = sampler.config();
  const auto penalties = sampler.penalties();
  double logit = entry.value;
  const auto found = std::ranges::lower_bound(penalties, entry.token, {},
                                              &sampling::TokenPenalty::token);
  if (found == penalties.end() || found->token != entry.token)
    return logit;
  if (found->repeated && config.repeat_penalty != 1.0F)
    logit = logit <= 0 ? logit * config.repeat_penalty
                       : logit / config.repeat_penalty;
  logit -= double{config.frequency_penalty} * found->generated_count;
  if (found->generated_count != 0)
    logit -= config.presence_penalty;
  return logit;
}

bool Admits(const sampling::TokenBitmask& mask, TokenId token) {
  return token / 32 < mask.words.size() &&
         (mask.words[token / 32] >> (token % 32) & 1U) != 0;
}

/// Tells a penalized logit from the threshold, whatever its arithmetic
/// rounds; less than LargestPenalty rounds up.
constexpr double kPenaltyRounding = 1e-4;

/// The entries of `row` that `sampler` may select, in the row's order. With
/// `all` they hold its `width` best tokens. Otherwise they are the best ones,
/// and the rest of the `width` lie below the threshold (by kPenaltyRounding
/// at most above it).
struct Candidates {
  std::vector<LogitCandidate> entries;
  bool all{true};
};

/// Nullopt when the row decides nothing. A penalty never raises a logit
/// (PlanScreen), so no token below `width` allowed, unpenalized ones is
/// selected.
std::optional<Candidates> Deciding(const SamplerState& sampler,
                                   const ScreenedRow& row, std::size_t width) {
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
      return Candidates{.entries = std::move(entries)};
  }
  if (entries.empty())
    return std::nullopt;
  // Fewer are all there are when no threshold cut the row, and hold the
  // `width` best when as many stay above it after their penalties.
  if (row.threshold == -std::numeric_limits<float>::infinity())
    return Candidates{.entries = std::move(entries)};
  std::vector<LogitCandidate> above;
  for (const auto& entry : entries)
    if (const double logit = Penalized(sampler, entry);
        logit >= row.threshold + (logit < entry.value ? kPenaltyRounding : 0.0))
      above.push_back(entry);
  if (above.size() >= width)
    return Candidates{.entries = std::move(entries)};
  if (above.empty())
    return std::nullopt;
  return Candidates{.entries = std::move(above), .all = false};
}

/// The distribution of `sampler` (without a constraint) over a row whose
/// `width` best tokens are `entries` and some below `threshold` (Candidates),
/// or nullopt when those could change it. After its cuts the sampler normalizes
/// the kept tokens alone, so the others matter only through the mass that
/// places the top-p cut, which grows with every one of them. The cut is the
/// same without them and with all of them at the threshold: it is the row's.
std::optional<sampling::SamplingDistribution> CutDistribution(
    const SamplerState& sampler, std::vector<LogitCandidate> entries,
    std::size_t width, float threshold) {
  if (sampler.config().min_keep > 1)
    return std::nullopt;
  auto least = sampler.DistributionFromCandidates(entries);
  entries.resize(width,
                 {std::numeric_limits<TokenId>::max(), threshold + kCutMargin});
  const auto most = sampler.DistributionFromCandidates(entries);
  if (!std::ranges::equal(least.entries(), most.entries(),
                          [](const auto& a, const auto& b) {
                            return a.token == b.token && a.value == b.value;
                          }))
    return std::nullopt;
  return least;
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
  plan.rows.resize(
      chain.size(),
      {.top = top, .span = SelectionSpan(config, width), .allowed = nullptr});
  if (config.penalties_enabled()) {
    // The later rows' selections also penalize the chain before them.
    plan.quiet.reserve(sampler.penalties().size() + chain.size());
    for (const auto& penalty : sampler.penalties())
      plan.quiet.push_back(static_cast<std::int32_t>(penalty.token));
    plan.quiet.insert(plan.quiet.end(), chain.begin(), chain.end());
    plan.penalty = LargestPenalty(sampler, chain.size());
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
      // The best tokens listed may not be allowed.
      row.top = wide;
      row.span = std::numeric_limits<float>::infinity();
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
  const auto width = SelectionWidth(sampler.config());
  auto found = Deciding(sampler, row, width);
  if (!found)
    return std::nullopt;
  const auto select = [&](const SamplerState& free) {
    return found->all
               ? std::optional(free.DistributionFromCandidates(found->entries))
               : CutDistribution(free, std::move(found->entries), width,
                                 row.threshold);
  };
  return sampler.HasConstraint() ? select(sampler.WithoutConstraint())
                                 : select(sampler);
}

std::optional<TokenId> ScreenedArgmax(const SamplerState& sampler,
                                      const ScreenedRow& row) {
  if (const auto forced = sampler.ForcedToken())
    return forced;
  if (sampler.config().temperature != 0.0F)
    return std::nullopt;
  auto found = Deciding(sampler, row, 1);
  if (!found || !found->all)
    return std::nullopt;
  auto& entries = found->entries;
  if (!sampler.config().penalties_enabled())
    return entries.front().token;
  // Equal penalized logits select the lowest token.
  std::ranges::sort(entries, {}, &LogitCandidate::token);
  std::vector<float> logits;
  std::vector<TokenId> tokens;
  for (const auto& entry : entries) {
    logits.push_back(entry.value);
    tokens.push_back(entry.token);
  }
  const auto best =
      sampler.WithoutConstraint().Distribution(logits, tokens).best_token();
  return tokens[best];
}

}  // namespace gufo::models::qwen4exp
