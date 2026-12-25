#pragma once

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_tts {

/// How long a live utterance may keep its batch slot while it waits for text.
/// Only waiting counts, not speaking, so the limits do not depend on how fast
/// the runner generates. The caller passes the time.
class TextWait {
public:
  using Clock = std::chrono::steady_clock;

  /// One wait without text (other than whitespace) fails after this long, so a
  /// stalled client frees its slot.
  static constexpr auto kStallTimeout = std::chrono::seconds(10);
  static constexpr std::string_view kStalledError =
      "Qwen3-TTS text input stalled for 10 seconds";
  /// All waits of one utterance together, so a client that keeps sending a
  /// word before the stall timeout frees its slot too. Speech takes at least
  /// 2.4 codec frames per text token (ten texts in nine languages), so the
  /// default context of 4096 positions ends an utterance after some 1700
  /// tokens. A language model that writes five tokens per second needs under
  /// 6 minutes for those, which leaves the rest for its pauses.
  static constexpr auto kTotalLimit = std::chrono::minutes(10);

  /// The slot starts to wait.
  void Begin(Clock::time_point now) { since_ = now; }

  /// The slot has text again.
  void End(Clock::time_point now) { total_ += now - since_; }

  /// Why a slot that still waits must fail, or empty while it may go on.
  /// `text_seen` is when text other than whitespace last arrived.
  [[nodiscard]] std::string Error(Clock::time_point now,
                                  Clock::time_point text_seen) const {
    if (now - std::max(since_, text_seen) >= kStallTimeout) {
      return std::string(kStalledError);
    }
    if (total_ + (now - since_) >= kTotalLimit) {
      return "Qwen3-TTS waited " + std::to_string(kTotalLimit.count()) +
             " minutes in total for text input";
    }
    return {};
  }

private:
  Clock::time_point since_;
  Clock::duration total_{};
};

}  // namespace gufo::models::qwen3_tts
