#ifndef GUFO_SERVER_REASONING_LOOP_GUARD_HPP_
#define GUFO_SERVER_REASONING_LOOP_GUARD_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/text.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::server {

/// Server policy for handling runaway passage repetition inside reasoning.
enum class ReasoningLoopRecovery : std::uint8_t {
  kOff,
  kWrap,
};

[[nodiscard]] std::optional<ReasoningLoopRecovery> ParseReasoningLoopRecovery(
    std::string_view value) noexcept;
[[nodiscard]] const char* ReasoningLoopRecoveryName(
    ReasoningLoopRecovery mode) noexcept;

inline constexpr std::size_t kReasoningLoopCheckEveryTokens = 512;
inline constexpr double kReasoningLoopCoverageThreshold = 0.25;
inline constexpr std::size_t kReasoningLoopNgramWidth = 12;
inline constexpr std::size_t kReasoningLoopRecentWindowWords = 2000;
inline constexpr std::size_t kReasoningLoopHistoryWords = 30000;
inline constexpr std::size_t kReasoningLoopMinRepeats = 3;
inline constexpr std::size_t kReasoningLoopTailChars = 2048;
inline constexpr std::size_t kReasoningLoopMaxTailPeriod = 64;

inline constexpr std::string_view kReasoningLoopWrapCue =
    "\n\nI have thought about this long enough; time to give my answer.";

/// Fraction of the recent reasoning window covered by 12-word passages seen
/// at least three times in the bounded history, or 1.0 when the trailing
/// 2,048 characters repeat with period 1..64.
[[nodiscard]] double ReasoningRepeatCoverage(std::string_view text);

/// Per-request monitor that observes emitted reasoning tokens and forces
/// reasoning closed once when passage repetition crosses the threshold.
class ReasoningLoopGuard {
public:
  ReasoningLoopGuard() = default;

  /// Arms the guard when `mode == kWrap` and `initial` may produce reasoning
  /// (`kReasoning` or `kAuto`). Returns an inactive guard otherwise.
  [[nodiscard]] static ReasoningLoopGuard Create(
      ReasoningLoopRecovery mode, const ext::TextModelRunner& runner,
      std::optional<ext::InitialOutputState> initial,
      std::size_t check_every_tokens = kReasoningLoopCheckEveryTokens,
      double coverage_threshold = kReasoningLoopCoverageThreshold);

  [[nodiscard]] bool active() const noexcept { return phase_ != Phase::kOff; }
  [[nodiscard]] bool triggered() const noexcept { return triggered_; }
  [[nodiscard]] std::size_t trigger_tokens() const noexcept {
    return trigger_tokens_;
  }
  [[nodiscard]] double trigger_coverage() const noexcept {
    return trigger_coverage_;
  }

  /// Observes one committed token and its decoded piece.
  void Observe(ext::TextRunnerToken token, std::string_view piece);

  /// Evaluates the detector whenever a check boundary has been crossed and
  /// arms `sampler.ForceReasoningEnd(...)` at most once per request.
  bool MaybeTrigger(sampling::SamplerState& sampler);

private:
  enum class Phase : std::uint8_t {
    kOff,
    kWaitingOpen,
    kActive,
  };

  void Disarm() noexcept;
  void TrimBuffer();

  Phase phase_{Phase::kOff};
  std::optional<sampling::TokenId> opener_;
  std::shared_ptr<const std::vector<bool>> blank_;
  std::vector<sampling::TokenId> ends_;
  std::string close_tag_;
  std::shared_ptr<const sampling::ReasoningBudget> wrap_budget_;
  std::size_t check_every_tokens_{kReasoningLoopCheckEveryTokens};
  std::size_t next_check_tokens_{kReasoningLoopCheckEveryTokens};
  double coverage_threshold_{kReasoningLoopCoverageThreshold};
  std::size_t reasoning_tokens_seen_{0};
  std::string buffer_;
  bool triggered_{false};
  std::size_t trigger_tokens_{0};
  double trigger_coverage_{0.0};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_REASONING_LOOP_GUARD_HPP_
