#ifndef GUFO_SCHED_PREFILL_RATE_HPP_
#define GUFO_SCHED_PREFILL_RATE_HPP_

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>

namespace gufo::sched {

// One estimator per scheduler/model pool. Only the scheduler worker uses it.
// Scheduling needs the cost of prefill work now, not a lifetime average
// dominated by an old warmup or by tiny cached continuations.
class PrefillRate {
public:
  using Milliseconds = std::chrono::duration<double, std::milli>;

  void Observe(std::size_t tokens, double milliseconds) {
    if (tokens < 256 || !std::isfinite(milliseconds) || milliseconds < 1)
      return;
    samples_[next_] = {static_cast<double>(tokens), milliseconds};
    next_ = (next_ + 1) % samples_.size();
  }

  /// Time to prefill `tokens` at the recent rate; empty until calibrated.
  [[nodiscard]] std::optional<Milliseconds> Estimate(std::size_t tokens) const {
    double observed_tokens = 0, milliseconds = 0;
    for (const auto& sample : samples_) {
      observed_tokens += sample.tokens;
      milliseconds += sample.milliseconds;
    }
    if (observed_tokens == 0)
      return std::nullopt;
    return Milliseconds(static_cast<double>(tokens) *
                        (milliseconds / observed_tokens));
  }

  /// Records a pass of a few tokens that started `depth` tokens into its
  /// context. Its tokens cost little; it reads the context's attention rows
  /// for them, so its time follows the depth, which the per-token rate above
  /// does not see: seven tokens at 76K took a dense model 351 ms. Longer
  /// passes are not samples: their tokens' cost grows with the depth too.
  void ObserveContext(std::size_t tokens, std::size_t depth,
                      double milliseconds) {
    if (tokens == 0 || tokens > kContextTokens ||
        !std::isfinite(milliseconds) || milliseconds <= 0)
      return;
    // Width agreement matters only among the first four observations.
    if (context_count_ < kStartupContextSamples) {
      if (context_count_ == 0)
        startup_width_ = tokens;
      else if (startup_width_ != tokens)
        startup_width_ = 0;
    }
    context_[context_next_] = {static_cast<double>(depth), milliseconds};
    context_next_ = (context_next_ + 1) % context_.size();
    context_count_ = std::min(context_count_ + 1, context_.size());
  }

  /// Time any pass spends on a context `depth` tokens deep before its own
  /// tokens count: a fixed part plus a part per token of depth. Empty until
  /// a few-token pass was measured. Fit the median pair slope (Theil-Sen).
  /// With four well-separated samples of the requested width and a stall
  /// followed by an ordinary timing, a padded repeated median can lower
  /// the estimate between ordinary samples. Passes at one depth give no slope:
  /// their median then holds at that depth and deeper and shrinks with the
  /// depth below it, so no estimate exceeds what was measured without a slope.
  [[nodiscard]] std::optional<Milliseconds> EstimateContext(
      std::size_t depth, std::size_t tokens) const {
    if (context_count_ == 0)
      return std::nullopt;
    // Fill only the prefixes used by the fits below.
    std::array<double, kContextSamples> rest;
    std::array<double, kContextSamples*(kContextSamples - 1) / 2> slopes;
    std::size_t pairs = 0;
    double deepest = 0;
    for (std::size_t i = 0; i < context_count_; ++i) {
      rest[i] = context_[i].milliseconds;
      deepest = std::max(deepest, context_[i].depth);
      for (std::size_t j = i + 1; j < context_count_; ++j)
        if (const double apart = context_[i].depth - context_[j].depth;
            std::abs(apart) >= kSlopeDepth)
          slopes[pairs++] =
              (context_[i].milliseconds - context_[j].milliseconds) / apart;
    }
    const auto median = [](auto first, auto last) {
      const auto middle = first + (last - first) / 2;
      std::nth_element(first, middle, last);
      return *middle;
    };
    const double at = static_cast<double>(depth);
    if (pairs == 0) {
      const double measured =
          median(rest.begin(), rest.begin() + context_count_);
      return Milliseconds(at < deepest ? measured * at / deepest : measured);
    }
    const auto estimate = [&] {
      const double slope =
          std::max(0.0, median(slopes.begin(), slopes.begin() + pairs));
      for (std::size_t i = 0; i < context_count_; ++i)
        rest[i] = std::max(0.0, rest[i] - slope * context_[i].depth);
      return median(rest.begin(), rest.begin() + context_count_) + slope * at;
    };
    if (context_count_ == kStartupContextSamples && pairs == 6 &&
        startup_width_ != 0 && tokens == startup_width_) {
      // In pair order 01, 02, 03, 12, 13, 23, each sample has three
      // slopes. One bad partner cannot move an inlier's median outside
      // the range of its two good slopes.
      const auto of_three = [&](std::size_t a, std::size_t b, std::size_t c) {
        const auto [low, high] = std::minmax(slopes[a], slopes[b]);
        return std::clamp(slopes[c], low, high);
      };
      // Discard the overall minimum and maximum by comparing the two
      // pair minima and the two pair maxima.
      const auto middle_two =
          [](const std::array<double, kStartupContextSamples>& values) {
            const auto [low_a, high_a] = std::minmax(values[0], values[1]);
            const auto [low_b, high_b] = std::minmax(values[2], values[3]);
            return std::array{std::max(low_a, low_b), std::min(high_a, high_b)};
          };
      const auto [vote_a, vote_b] =
          middle_two({of_three(0, 1, 2), of_three(0, 3, 4), of_three(1, 3, 5),
                      of_three(2, 4, 5)});
      const double robust = std::max(0.0, std::midpoint(vote_a, vote_b));
      std::array<double, kStartupContextSamples> fixed_parts;
      for (std::size_t i = 0; i < fixed_parts.size(); ++i)
        fixed_parts[i] = std::max(0.0, rest[i] - robust * context_[i].depth);
      const auto [fixed_a, fixed_b] = middle_two(fixed_parts);
      const double fixed = std::max(fixed_a, fixed_b);
      // A stall takes at least twice its predicted time and the other three
      // timings must be within a quarter of their prediction. The newest
      // timing must be one of those three: a slowdown may still be in effect.
      constexpr double kOrdinaryTolerance = 0.25;
      std::size_t inliers = 0, stalls = 0;
      double lower_depth = -1;
      double upper_depth = std::numeric_limits<double>::infinity();
      double stalled_depth = 0;
      for (std::size_t i = 0; i < fixed_parts.size(); ++i) {
        const double sample_depth = context_[i].depth;
        const double expected = fixed + robust * sample_depth;
        if (std::abs(rest[i] - expected) <= expected * kOrdinaryTolerance) {
          ++inliers;
          if (sample_depth <= at)
            lower_depth = std::max(lower_depth, sample_depth);
          if (sample_depth >= at)
            upper_depth = std::min(upper_depth, sample_depth);
        } else if (i < fixed_parts.size() - 1 && expected > 0 &&
                   rest[i] / expected >= 2) {
          ++stalls;
          stalled_depth = sample_depth;
        }
      }
      // Keep the usual fit outside the observed ordinary range and across
      // the slow sample. A normal pass at another depth may be unrelated.
      if (inliers == 3 && stalls == 1 && lower_depth >= 0 &&
          upper_depth <= deepest &&
          (stalled_depth < lower_depth || stalled_depth > upper_depth)) {
        // Leave room for the same timing variation accepted at either end
        // of the interval before this fit can remove a layer group.
        const double recovered_limit =
            (fixed + robust * at) * (1 + kOrdinaryTolerance);
        return Milliseconds(std::min(estimate(), recovered_limit));
      }
    }
    return Milliseconds(estimate());
  }

private:
  struct Sample {
    double tokens{}, milliseconds{};
  };
  struct ContextSample {
    double depth{}, milliseconds{};
  };
  static constexpr std::size_t kContextSamples = 16;
  static constexpr std::size_t kStartupContextSamples = 4;
  /// The most tokens of a pass that samples its context.
  static constexpr std::size_t kContextTokens = 16;
  /// Two passes this far apart in depth give a slope.
  static constexpr double kSlopeDepth = 4096;
  std::array<Sample, 8> samples_{};
  std::size_t next_{};
  std::array<ContextSample, kContextSamples> context_{};
  std::size_t context_next_{}, context_count_{};
  // Zero until the first accepted pass, and again if their widths differ.
  std::size_t startup_width_{};
};

}  // namespace gufo::sched

#endif  // GUFO_SCHED_PREFILL_RATE_HPP_
