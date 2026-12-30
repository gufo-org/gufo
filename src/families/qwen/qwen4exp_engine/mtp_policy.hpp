#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_POLICY_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/qwen4exp_engine/mtp_costs.hpp"

namespace gufo::models::qwen4exp {

inline constexpr std::uint32_t kMaxDecodeSessions = 16;
inline constexpr std::uint32_t kMaxMtpDraftTokens = 7;

// Only the Qwen4 target has wide decode. DFlash2 has its own eight-block
// proposal workspace, independent of the target's verification capacity.
[[nodiscard]] constexpr std::uint32_t DecodeSessionLimit(const Geometry& shape,
                                                         bool dflash) noexcept {
  return !dflash && shape == kQwen4_35B_A3BGeometry ? kMaxDecodeSessions : 8U;
}

/// A chain ends after its first proposal below its gate: the head's
/// probability of a greedy draft, or the proposal probability q of a sampled
/// one.
inline constexpr float kMtpGateProbability = 0.85F;
inline constexpr float kMtpSampledGateProbability = 0.95F;
/// The greedy gate of a request decoding alone (no planned batch, no other
/// request in the pass): its drafts and verification rows are cheap enough
/// that proposals down to this probability still pay for themselves.
inline constexpr float kMtpAloneGateProbability = 0.75F;
/// In a jointly planned greedy batch a final proposal below this
/// probability is not verified: its row costs a C8 cycle more than the
/// expected accepted token returns.
inline constexpr float kMtpBatchDropProbability = 0.6F;

/// `fit`'s survival chance of a proposal the head gives `confidence`.
[[nodiscard]] inline float MtpSurvivalProbability(const MtpSurvival& fit,
                                                  float confidence,
                                                  bool first) noexcept {
  const float p = std::clamp(confidence, 1e-6F, 1.0F - 1e-6F);
  const float z = fit.bias + fit.slope * std::log(p / (1.0F - p)) +
                  (first ? fit.first : 0.0F);
  return 1.0F / (1.0F + std::exp(-z));
}

// After two unverified drafts, a different continuation of their pair
// from every occurrence in the prompt can signal a stray branch. Ignore
// ambiguous pairs and the answer itself: fields in repeated records vary.
[[nodiscard]] inline bool MtpPromptConflict(
    std::span<const std::int32_t> prompt,
    std::span<const std::int32_t> chain) noexcept {
  if (chain.size() < 4)  // anchor, two drafts and their continuation
    return false;
  prompt = prompt.last(std::min<std::size_t>(prompt.size(), 512));
  const auto tail = chain.last<3>();
  std::int32_t expected = -1;
  for (std::size_t i = 2; i < prompt.size(); ++i) {
    if (prompt[i - 2] != tail[0] || prompt[i - 1] != tail[1])
      continue;
    if (expected >= 0 && expected != prompt[i])
      return false;
    expected = prompt[i];
  }
  return expected >= 0 && expected != tail[2];
}

/// The occupancy an unplanned draft cycle is priced at, or 0 for the
/// configured session count. Greedy output does not depend on the width, and
/// an unseeded sampled request has nothing to replay, so both price at the
/// requests decoding now. A seeded sampled request keeps the configured count
/// so it replays the same widths, and a planned batch keeps its plan's row.
[[nodiscard]] constexpr std::uint32_t MtpPolicyConcurrency(
    bool sampled, bool seeded, bool planned_batch,
    std::uint32_t occupancy) noexcept {
  return (sampled && seeded) || planned_batch ? 0 : occupancy;
}

struct MtpLengthState {
  std::array<float, kMaxMtpDraftTokens> successes;
  std::array<float, kMaxMtpDraftTokens> failures;
  std::uint32_t retry_tokens{0};
  std::uint32_t probe_depth{0};
  std::uint32_t explored_depth{0};
  std::uint32_t probe_delay{0};
  std::uint32_t failed_depths{0};
};

/// When persistent misses return a session to AR decoding. kPatient has
/// kSoloGreedy's threshold for any request priced at one session.
enum class MtpBackoff { kDefault, kSoloGreedy, kPlannedGreedy, kPatient };

// Length depends on committed acceptance history, never request timings.
// Only the first rejected draft is an observed failure; its unverified tail
// and a fully accepted, budget-limited chain are censored observations.
class MtpLengthController {
public:
  MtpLengthController(const MtpCostTable& costs, std::uint32_t limit,
                      std::uint32_t concurrency = 1)
      : costs_(&costs),
        limit_(std::clamp(limit, 1U, kMaxMtpDraftTokens)),
        concurrency_(std::clamp(concurrency, 1U, kMaxDecodeSessions)) {
    Reset();
  }

  // `concurrency` prices this cycle at another occupancy than the configured
  // one; 0 keeps the configured value (MtpPolicyConcurrency).
  [[nodiscard]] std::uint32_t Choose(
      std::uint32_t budget, std::uint32_t context = 0,
      std::uint32_t concurrency = 0,
      bool sampled_subset = false) const noexcept {
    const auto cap = std::min(budget, limit_);
    if (cap == 0 || state_.retry_tokens != 0) {
      return 0;
    }
    // Keep the first cycle's conservative width until acceptance is observed.
    // The smaller head's steady-state curve otherwise widens short replies
    // from the prior alone, paying for a new verifier shape before it can help.
    sampled_subset = sampled_subset && state_.explored_depth != 0;
    // After a bounded AR interval, try one proposal to detect recovery.
    return std::min(
        cap,
        std::max({1U, BestLength(cap, context, concurrency, sampled_subset),
                  state_.probe_depth}));
  }

  [[nodiscard]] float ExpectedTokens(std::uint32_t drafts) const noexcept {
    float expected = 1.0F, survival = 1.0F;
    for (unsigned depth = 0; depth < std::min(drafts, limit_); ++depth) {
      survival *= Probability(depth);
      expected += survival;
    }
    return expected;
  }

  void Observe(std::size_t accepted, std::size_t drafted,
               std::uint32_t context = 0, std::uint32_t concurrency = 0,
               bool sampled_subset = false,
               MtpBackoff backoff = MtpBackoff::kDefault) noexcept {
    if (drafted == 0)
      return;
    drafted = std::min<std::size_t>(drafted, limit_);
    accepted = std::min(accepted, drafted);
    const auto observed = accepted + (accepted < drafted ? 1 : 0);
    for (std::size_t depth = 0; depth < observed; ++depth) {
      state_.successes[depth] =
          0.75F * state_.successes[depth] + (depth < accepted ? 1.0F : 0.0F);
      state_.failures[depth] =
          0.75F * state_.failures[depth] + (depth == accepted ? 1.0F : 0.0F);
    }
    // A fully accepted chain supplies no observations for its tail. Probe
    // farther rather than permanently treating those depths as the prior.
    state_.probe_depth = 0;
    if (accepted == drafted && drafted < limit_) {
      if (drafted >= state_.explored_depth || state_.probe_delay == 0) {
        state_.probe_depth = std::min<std::uint32_t>(2 * drafted, limit_);
        state_.probe_delay = 16;
      } else {
        --state_.probe_delay;
      }
    }
    state_.explored_depth =
        std::max<std::uint32_t>(state_.explored_depth, observed);
    if (accepted < drafted)
      state_.failed_depths |= 1U << accepted;
    if (BestLength(limit_, context, concurrency, sampled_subset) == 0) {
      // The first-position estimate has only four observations' worth of
      // history. A brief dip can otherwise suppress an entire easy span.
      // Alone, keep probing down to half the break-even acceptance rate
      // for one draft; persistent misses still trigger the full AR interval.
      if (backoff == MtpBackoff::kSoloGreedy ||
          backoff == MtpBackoff::kPatient) {
        const auto costs = MtpCycleCosts(*costs_, context, 1);
        const float extra = (costs[1] - costs[0]) / costs[0];
        if (Probability(0) > 0.5F * extra)
          return;
      }
      state_.retry_tokens = 16;
    } else if (backoff == MtpBackoff::kPlannedGreedy) {
      // A jointly planned greedy batch can keep observing neural proposals
      // while the session's older AR backoff is active. Profitable new
      // evidence supersedes that decision before the session decodes alone.
      state_.retry_tokens = 0;
    }
  }

  void ObserveArToken() noexcept {
    if (state_.retry_tokens != 0)
      --state_.retry_tokens;
  }

  void Reset() noexcept {
    state_.successes.fill(1.5F);
    state_.failures.fill(0.5F);
    state_.retry_tokens = 0;
    state_.probe_depth = 0;
    state_.explored_depth = 0;
    state_.probe_delay = 0;
    state_.failed_depths = 0;
  }

  [[nodiscard]] MtpLengthState State() const noexcept { return state_; }

  [[nodiscard]] bool Restore(const MtpLengthState& state) noexcept {
    if (state.retry_tokens > 16 || state.probe_depth > limit_ ||
        state.explored_depth > limit_ || state.probe_delay > 16 ||
        state.failed_depths >= (1U << limit_))
      return false;
    for (std::size_t depth = 0; depth < kMaxMtpDraftTokens; ++depth) {
      const float success = state.successes[depth];
      const float failure = state.failures[depth];
      if (!std::isfinite(success) || !std::isfinite(failure) ||
          success < 0.0F || failure < 0.0F ||
          !std::isfinite(success + failure) || success + failure <= 0.0F)
        return false;
    }
    state_ = state;
    return true;
  }

private:
  [[nodiscard]] float Probability(unsigned depth) const noexcept {
    return depth < state_.explored_depth &&
                   (state_.failed_depths & (1U << depth)) == 0
               ? 1.0F
               : state_.successes[depth] /
                     (state_.successes[depth] + state_.failures[depth]);
  }
  [[nodiscard]] std::uint32_t BestLength(std::uint32_t cap,
                                         std::uint32_t context,
                                         std::uint32_t concurrency,
                                         bool sampled_subset) const noexcept {
    const auto costs = MtpCycleCosts(
        *costs_, context, concurrency == 0 ? concurrency_ : concurrency,
        sampled_subset);
    float survival = 1.0F;
    float expected_tokens = 1.0F;  // The sampled target anchor.
    float best_score = 1.0F;       // Ordinary target decoding.
    std::uint32_t best = 0;
    for (std::uint32_t length = 1; length <= cap; ++length) {
      const auto depth = length - 1;
      // An explored depth with no actual rejection remains optimistic.
      // Otherwise the prior alone shortens perfect chains and prevents
      // their less frequently sampled tails from collecting evidence.
      const float probability = Probability(depth);
      survival *= probability;
      expected_tokens += survival;
      const float cost = costs[length] / costs[0];
      const float score = expected_tokens / cost;
      if (score > best_score) {
        best_score = score;
        best = length;
      }
    }
    return best;
  }

  const MtpCostTable* costs_;
  std::uint32_t limit_;
  std::uint32_t concurrency_;
  MtpLengthState state_{};
};

// Runtime costs belong to a physical batch, not an individual sequence.
// Separate occupancy/context bins avoid applying shallow C1 timings to C8.
// Greedy output is independent of the chosen width; sampled requests keep
// the deterministic per-session policy to preserve seeded replay.
class MtpBatchController {
public:
  explicit MtpBatchController(const MtpCostTable& costs) noexcept
      : costs_(&costs) {}

  struct Row {
    const MtpLengthController* acceptance;
    std::uint32_t budget;
  };

  [[nodiscard]] std::uint32_t Choose(std::span<const Row> rows,
                                     std::uint32_t context) const noexcept {
    if (rows.empty() || rows.size() > kMaxDecodeSessions)
      return 0;
    const auto& cell = CellFor(rows.size(), context);
    std::uint32_t cap = kMaxMtpDraftTokens;
    for (const auto& row : rows)
      cap = std::min(cap, row.budget);
    if (cap == 0)
      return 0;
    // Periodic headless cycles measure the actual AR alternative, including
    // predictor catch-up. The next cycle can then resume speculation.
    const bool stable = last_concurrency_ == rows.size() &&
                        last_context_bin_ == ContextBin(context) &&
                        stable_cycles_ >= 2;
    if (stable && (cell.samples[0] == 0 || cell.cycles % 32 < 2))
      return 0;
    // Copies may leave all neural costs unmeasured. Qualify the cheapest
    // width before widening: transitions include the previous catch-up,
    // and the first usable sample can still contain lazy allocation work.
    if (stable && cell.samples[0] != 0 && cell.samples[1] < 2)
      return 1;
    auto costs = MtpCycleCosts(*costs_, context, rows.size());
    const float scale = cell.samples[0] ? cell.ms[0] / costs[0] : 1.0F;
    for (unsigned width = 0; width <= cap; ++width)
      costs[width] =
          cell.samples[width] >= 2 ? cell.ms[width] : costs[width] * scale;
    float best_score = rows.size() / costs[0];
    unsigned best = 0;
    for (unsigned width = 1; width <= cap; ++width) {
      float expected = 0;
      for (const auto& row : rows)
        expected += row.acceptance->ExpectedTokens(width);
      const float score = expected / costs[width];
      if (score > best_score * 1.01F) {
        best_score = score;
        best = width;
      }
    }
    // Bounded exploration learns wider costs and conditional acceptance;
    // it also lets an AR-only batch detect a change in the workload.
    if (cell.cycles % 16 == 2)
      return std::min(cap, std::max(1U, best + 1));
    // The transition's catch-up is excluded by Observe. Hold a new probe
    // for two usable samples so its measured cost can inform the next choice.
    const auto probe_phase = cell.cycles % 16;
    if (stable && (probe_phase == 3 || probe_phase == 4) &&
        cell.last_drafts != 0 && cell.samples[cell.last_drafts] < 2)
      return std::min(cap, cell.last_drafts);
    return best;
  }

  /// Lookup can widen verification and shorten neural drafting. Neither
  /// that cycle nor its following catch-up measures a neural width's cost.
  void SkipCycle() noexcept {
    last_concurrency_ = 0;
    stable_cycles_ = 0;
  }

  /// `surplus` of the cycle's `rows` are copied ones beyond the planned width.
  /// A cycle's time grows evenly with its rows, so they are taken off at the
  /// rate the measured plain cycle gives; without one, nothing is learned.
  void Observe(std::size_t concurrency, std::uint32_t context,
               std::uint32_t drafts, float ms, bool same_drafts = true,
               std::size_t rows = 0, std::size_t surplus = 0) noexcept {
    if (concurrency == 0 || concurrency > kMaxDecodeSessions ||
        drafts > kMaxMtpDraftTokens || !std::isfinite(ms) || ms <= 0)
      return;
    const auto bin = ContextBin(context);
    const bool same_cohort =
        last_concurrency_ == concurrency && last_context_bin_ == bin;
    stable_cycles_ = same_cohort ? std::min(stable_cycles_ + 1, 1000000U) : 1;
    last_concurrency_ = concurrency;
    last_context_bin_ = bin;
    auto& cell = CellFor(concurrency, context);
    // Catch-up belongs to the preceding chain. A transition from seven
    // proposals to three still replays the longer chain, so it cannot
    // measure the steady cost of three proposals (or of plain decoding).
    // An intervening batch may already have primed this cell at the new
    // width. Check the returning lanes too, preserving occupancy stability.
    if (!same_cohort || drafts != cell.last_drafts || !same_drafts) {
      cell.last_drafts = drafts;
      ++cell.cycles;
      return;
    }
    cell.last_drafts = drafts;
    if (surplus != 0) {
      if (cell.samples[0] == 0 || rows <= concurrency) {
        ++cell.cycles;
        return;
      }
      const float extra = std::max(ms - cell.ms[0], 0.0F);
      ms -= extra * static_cast<float>(surplus) /
            static_cast<float>(rows - concurrency);
    }
    auto& count = cell.samples[drafts];
    auto& estimate = cell.ms[drafts];
    // Drop first-use graph/allocation cost once a warmed sample arrives.
    if (count < 2)
      estimate = ms;
    else
      estimate += 0.25F * (ms - estimate);
    count = std::min(count + 1, 1000000U);
    ++cell.cycles;
  }

private:
  friend struct LoraTestAccess;
  struct Cell {
    std::array<float, 8> ms{};
    std::array<unsigned, 8> samples{};
    std::uint64_t cycles{0};
    std::uint32_t last_drafts{0};
  };
  static unsigned ContextBin(std::uint32_t context) noexcept {
    unsigned bin = 0;
    for (unsigned bound = 4096; context >= bound && bin < 7; bound *= 2)
      ++bin;
    return bin;
  }
  Cell& CellFor(std::size_t concurrency, std::uint32_t context) noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  const Cell& CellFor(std::size_t concurrency,
                      std::uint32_t context) const noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  const MtpCostTable* costs_;
  std::array<std::array<Cell, 8>, kMaxDecodeSessions> cells_{};
  std::size_t last_concurrency_{0};
  unsigned last_context_bin_{0};
  unsigned stable_cycles_{0};
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_POLICY_HPP_
