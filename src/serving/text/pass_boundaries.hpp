#pragma once

#include <algorithm>
#include <cstddef>

#include "src/runtime/sched/policy.hpp"

namespace gufo::server::detail {

/// The layer boundaries of one prompt pass that other prompts may join
/// (sched::PrefillWork::arrival_groups). Decoders get a round after every
/// `layer_groups`-th part of it, arrivals may run at each boundary.
class PassBoundaries {
public:
  // Each nested unit adds a decode round. Together they stay well within the
  // tokens decoders claimed ahead of the pass (SharedStateQueue::kLeadTokens).
  static constexpr std::size_t kMaxUnits = 32;

  /// A pass of about `pass_tokens` of the prompt's `remaining_tokens`.
  PassBoundaries(const sched::PrefillWork& work, std::size_t remaining_tokens,
                 std::size_t pass_tokens)
      : rounds_(work.layer_groups),
        groups_(std::max(work.layer_groups, work.arrival_groups)),
        remaining_tokens_(remaining_tokens),
        pass_tokens_(std::min(remaining_tokens,
                              work.max_tokens.value_or(pass_tokens))) {}

  /// The pass reached its next boundary.
  void Advance() {
    ++boundary_;
    const std::size_t round = boundary_ * rounds_ / groups_;
    round_due_ |= round > round_;
    round_ = round;
  }
  [[nodiscard]] bool round_due() const { return round_due_; }
  void RoundRan() {
    round_due_ = false;
    round_boundary_ = boundary_;
  }
  /// Whether decoders step before a prompt runs here: after half a part they
  /// would wait for that and the prompt in one go.
  [[nodiscard]] bool RoundGoesFirst() const {
    return round_due_ || 2 * (boundary_ - round_boundary_) * rounds_ >= groups_;
  }
  /// Whether a prompt of `tokens` goes before the rest of this one, as the
  /// shorter does between passes (sched::Policy::NextPrefill).
  [[nodiscard]] bool GoesFirst(std::size_t tokens) const {
    const std::size_t done =
        pass_tokens_ * std::min(boundary_, groups_) / groups_;
    return units_ < kMaxUnits && tokens <= remaining_tokens_ - done;
  }
  void UnitRan() { ++units_; }

private:
  std::size_t rounds_;
  std::size_t groups_;
  std::size_t remaining_tokens_;
  std::size_t pass_tokens_;
  std::size_t boundary_{0};
  std::size_t round_{0};
  std::size_t round_boundary_{0};
  std::size_t units_{0};
  bool round_due_{false};
};

}  // namespace gufo::server::detail
