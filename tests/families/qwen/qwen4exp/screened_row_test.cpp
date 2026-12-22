// The selections a screened output head serves (screened_row.hpp), against the
// sampler's own on the whole row: seeded logit rows with ties and nonfinite
// values, sampling, greedy, penalties and grammars with and without a cached
// mask. The rows are what the head's kernels return for the plan, with any
// threshold those may choose.
#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/mask_builder.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace {
using gufo::models::qwen4exp::kMaxScreenTop;
using gufo::models::qwen4exp::MaskBuilder;
using gufo::models::qwen4exp::PlanScreen;
using gufo::models::qwen4exp::ScreenedArgmax;
using gufo::models::qwen4exp::ScreenedDistribution;
using gufo::models::qwen4exp::ScreenedRow;
using gufo::models::qwen4exp::ScreenPlan;
using gufo::sampling::ConstraintVocabulary;
using gufo::sampling::JsonConstraint;
using gufo::sampling::LogitCandidate;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::SamplingDistribution;
using gufo::sampling::TokenBitmask;
using gufo::sampling::TokenConstraint;
using gufo::sampling::TokenId;

constexpr float kInf = std::numeric_limits<float>::infinity();

void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

std::uint64_t seed_state = 0x243F6A8885A308D3ULL;
std::size_t Below(std::size_t n) {
  seed_state ^= seed_state << 13;
  seed_state ^= seed_state >> 7;
  seed_state ^= seed_state << 17;
  return static_cast<std::size_t>(seed_state % n);
}
bool Chance(std::size_t one_in) {
  return Below(one_in) == 0;
}

/// Few distinct values, so that selections end inside ties, or a few tokens
/// far above the others, so that selections end at their top-p.
std::vector<float> Logits(std::size_t vocab) {
  const std::size_t values = Chance(2) ? 12 : 4000;
  const bool nonfinite = Chance(3);
  std::vector<float> row(vocab);
  for (auto& logit : row) {
    logit = static_cast<float>(Below(values)) * (24.0F / values) - 8.0F;
    if (nonfinite && Chance(9))
      logit = Chance(2) ? -kInf : std::numeric_limits<float>::quiet_NaN();
  }
  if (Chance(2))
    for (std::size_t raised = 1 + Below(12); raised > 0; --raised)
      row[Below(vocab)] = 18.0F + static_cast<float>(Below(4000)) / 250.0F;
  return row;
}

bool Allows(const TokenBitmask* mask, TokenId token) {
  return mask == nullptr || (mask->words[token / 32] >> (token % 32) & 1U) != 0;
}

void Sort(std::vector<LogitCandidate>& entries) {
  std::ranges::sort(entries, [](const auto& a, const auto& b) {
    return a.value > b.value || (a.value == b.value && a.token < b.token);
  });
}

/// What the kernels keep of `logits` for `plan`: a threshold at or below the
/// top-th largest logit that nominates (no excluded token, quiet ones less
/// the plan's penalty), -inf when there are fewer, or the row's span below
/// the largest if that is more (`cut`).
ScreenedRow Screen(const std::vector<float>& logits, const ScreenPlan& plan,
                   std::size_t index, bool* cut) {
  const auto& selection = plan.rows[index];
  std::vector<float> nominated;
  for (TokenId t = 0; t < logits.size(); ++t)
    if (std::isfinite(logits[t]) && Allows(selection.allowed.get(), t)) {
      const bool quiet =
          std::ranges::find(plan.quiet, static_cast<std::int32_t>(t)) !=
          plan.quiet.end();
      if (!quiet || plan.penalty < kInf)
        nominated.push_back(quiet ? logits[t] - plan.penalty : logits[t]);
    }
  std::ranges::sort(nominated, std::greater{});
  ScreenedRow row;
  const std::size_t rank = selection.top - 1 + (Chance(2) ? Below(8) : 0);
  if (rank < nominated.size())
    row.threshold = nominated[rank];
  if (!nominated.empty()) {
    // The best row of a shard, which need not be the best of all.
    const float best =
        nominated[Chance(4) ? Below(std::min<std::size_t>(3, nominated.size()))
                            : 0];
    *cut = best - selection.span > row.threshold;
    row.threshold = std::max(row.threshold, best - selection.span);
  }
  row.allowed = selection.allowed;
  row.complete = true;
  for (TokenId t = 0; t < logits.size(); ++t)
    if (std::isfinite(logits[t]) && Allows(selection.allowed.get(), t) &&
        logits[t] >= row.threshold)
      row.entries.push_back({t, logits[t]});
  Sort(row.entries);
  return row;
}

/// Every token of `mask` (the executor's ReadAllowedRow).
ScreenedRow AllowedRow(const std::vector<float>& logits,
                       std::shared_ptr<const TokenBitmask> mask) {
  ScreenedRow row;
  for (TokenId t = 0; t < logits.size(); ++t)
    if (std::isfinite(logits[t]) && Allows(mask.get(), t))
      row.entries.push_back({t, logits[t]});
  Sort(row.entries);
  row.allowed = std::move(mask);
  row.complete = true;
  return row;
}

std::string Text(const SamplingDistribution& distribution) {
  std::string text;
  for (const auto& entry : distribution.entries())
    text += std::to_string(entry.token) + ":" +
            std::to_string(std::bit_cast<std::uint64_t>(entry.value)) + " ";
  return text;
}

std::shared_ptr<TokenConstraint> Constraint(std::size_t vocab) {
  static const std::vector<std::string> fragments{
      "{", "}",  "\"x\"", ":",       "1",    "2", "true",  "false",    ",",
      " ", "\"", "a",     "{\"x\":", "null", "[", "prose", "</think>", "]"};
  std::vector<std::string> pieces(vocab);
  for (std::size_t i = 0; i + 1 < vocab; ++i)
    pieces[i] = fragments[Below(fragments.size())];
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar =
      Chance(2) ? JsonConstraint::Object()
                : JsonConstraint::WithReasoning(JsonConstraint::Object());
  constraint->vocabulary =
      std::make_shared<ConstraintVocabulary>(vocab, [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i + 1 == vocab};
      });
  return constraint;
}

SamplingConfig Config(bool greedy) {
  SamplingConfig config;
  config.seed = static_cast<std::int64_t>(Below(1000));
  if (Chance(2)) {
    config.repeat_penalty = Chance(2) ? 1.2F : 1.0F;
    config.frequency_penalty = Chance(2) ? 0.4F : 0.0F;
    config.presence_penalty = Chance(2) ? 1.5F : 0.0F;
  }
  if (greedy)
    return config;
  constexpr std::int32_t kTops[] = {1, 2, 20, 40, 64};
  config.temperature = Chance(2) ? 0.7F : 1.3F;
  config.top_k = kTops[Below(std::size(kTops))];
  constexpr float kTopPs[] = {1.0F, 0.95F, 0.9F, 0.5F, 0.0F, 0.999F};
  config.top_p = kTopPs[Below(std::size(kTopPs))];
  config.min_p = Chance(3) ? 0.05F : 0.0F;
  config.min_keep = Chance(4) ? 3 : 0;
  return config;
}

struct Counts {
  std::size_t rows{0};
  std::size_t screened{0};
  std::size_t allowed{0};
  std::size_t cut{0};  ///< rows that end at the span
  std::size_t cut_decided{0};
};

/// Checks one row's selection; true when the screened row decided it.
bool Same(const SamplerState& sampler, const ScreenedRow& row,
          const std::vector<float>& logits) {
  if (sampler.config().temperature == 0.0F) {
    const auto token = ScreenedArgmax(sampler, row);
    if (!token)
      return false;
    const auto whole = sampler.Distribution(logits).best_token();
    Require(*token == whole, "greedy token " + std::to_string(*token) +
                                 ", whole row " + std::to_string(whole));
    return true;
  }
  const auto distribution = ScreenedDistribution(sampler, row);
  if (!distribution)
    return false;
  Require(Text(*distribution) == Text(sampler.Distribution(logits)),
          "distribution differs from the whole row's");
  return true;
}

Counts Trial(MaskBuilder& masks, bool greedy, bool constrained) {
  const std::size_t vocab = 96 + Below(900);
  auto config = Config(greedy);
  if (constrained)
    config.constraint = Constraint(vocab);
  std::vector<TokenId> prompt(Below(30));
  for (auto& token : prompt)
    token = static_cast<TokenId>(Below(vocab));
  SamplerState sampler(config, prompt);
  Counts counts;
  for (int pass = 0; pass < 3; ++pass) {
    // A chain the target would accept, as a drafter proposes it.
    std::vector<std::int32_t> chain;
    auto draft = sampler;
    for (std::size_t length = 1 + Below(4); chain.size() < length;) {
      std::vector<TokenId> open;
      for (TokenId t = 0; t + 1 < vocab; ++t)
        if (draft.AllowsToken(t))
          open.push_back(t);
      if (open.empty())
        break;
      const auto token = open[Below(open.size())];
      draft.Accept(token);
      chain.push_back(static_cast<std::int32_t>(token));
    }
    if (chain.empty())
      break;
    const auto plan = PlanScreen(sampler, chain);
    Require(plan.has_value() && plan->rows.size() == chain.size(),
            "a servable selection has no plan");
    Require(constrained || !plan->unmasked, "a mask without a grammar");
    const bool built = plan->unmasked && Chance(2);
    if (built)
      masks.Build(sampler, chain).wait();
    for (std::size_t i = 0; i < chain.size(); ++i) {
      sampler.Accept(static_cast<TokenId>(chain[i]));
      Require(!built || sampler.CachedConstraintBitmask() != nullptr,
              "a queued mask was not built");
      const auto logits = Logits(vocab);
      bool cut = false;
      auto row = Screen(logits, *plan, i, &cut);
      ++counts.rows;
      counts.cut += cut;
      if (Same(sampler, row, logits)) {
        ++counts.screened;
        counts.cut_decided += cut;
      } else {
        // Without a grammar a row is undecided only when its cut is.
        Require(constrained || cut, "an unconstrained row was not decided");
        static_cast<void>(sampler.NeedsConstraintMask());
        if (auto mask = sampler.CachedConstraintBitmask())
          counts.allowed += Same(sampler, AllowedRow(logits, mask), logits);
      }
      row.complete = false;
      Require(sampler.ForcedToken() || (!ScreenedArgmax(sampler, row) &&
                                        !ScreenedDistribution(sampler, row)),
              "an incomplete row decided a selection");
    }
  }
  return counts;
}

/// Selections that read more than a screened row holds.
void Refusals() {
  const std::vector<std::int32_t> chain{1};
  const auto refused = [&](auto&& change) {
    SamplingConfig config;
    config.temperature = 0.8F;
    config.top_k = 20;
    change(config);
    return !PlanScreen(SamplerState(config), chain).has_value();
  };
  Require(!refused([](auto&) {}), "top-k 20 was refused");
  Require(refused([](auto& c) { c.top_k = 0; }), "no top-k has a plan");
  Require(refused([](auto& c) { c.top_k = kMaxScreenTop + 1; }),
          "a wide top-k has a plan");
  Require(refused([](auto& c) { c.logprobs = 0; }), "logprobs have a plan");
  Require(refused([](auto& c) { c.repeat_penalty = 0.9F; }),
          "a repeat penalty below 1 has a plan");
  Require(refused([](auto& c) { c.frequency_penalty = -0.1F; }),
          "a negative frequency penalty has a plan");
  Require(refused([](auto& c) { c.presence_penalty = -0.1F; }),
          "a negative presence penalty has a plan");
}

}  // namespace

int main() {
  try {
    Refusals();
    MaskBuilder masks;
    for (const bool constrained : {false, true})
      for (const bool greedy : {false, true}) {
        Counts total;
        for (int trial = 0; trial < (constrained ? 300 : 3000); ++trial) {
          const auto counts = Trial(masks, greedy, constrained);
          total.rows += counts.rows;
          total.screened += counts.screened;
          total.allowed += counts.allowed;
          total.cut += counts.cut;
          total.cut_decided += counts.cut_decided;
        }
        std::printf(
            "%s%s: %zu rows, %zu decided, %zu by allowed tokens; %zu of %zu "
            "cut rows decided\n",
            constrained ? "grammar " : "", greedy ? "greedy" : "top-k",
            total.rows, total.screened, total.allowed, total.cut_decided,
            total.cut);
        Require(
            greedy || (total.cut > 20 && total.cut_decided * 5 > total.cut * 4),
            "too few cut rows were decided");
        Require(total.screened * 4 > total.rows, "too few rows were decided");
        Require(!constrained || total.allowed > 0,
                "no row was decided by its allowed tokens");
      }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  return 0;
}
