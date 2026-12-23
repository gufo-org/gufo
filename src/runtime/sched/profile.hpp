#ifndef GUFO_SCHED_PROFILE_HPP_
#define GUFO_SCHED_PROFILE_HPP_

#include <cstddef>
#include <functional>

namespace gufo::sched {

/// How a text runner wants its prompts scheduled while other sessions
/// decode. Every text runner declares one; the host rejects a runner whose
/// fields are not all at least one.
struct TextSchedulingProfile {
  /// Prompt tokens one pass covers beside decoders: the model's efficient
  /// width, normally its full prefill pass.
  std::size_t pass_tokens{0};
  /// Layer groups one such pass may be split into, with a decode round for
  /// the other sessions between groups. One runs the pass unsplit.
  std::size_t max_layer_groups{1};
  /// Sessions one decode step between layer groups may batch. Each round
  /// steps every decoder once, in as many steps as this width needs.
  std::size_t max_yield_decode_width{1};
  /// Prompt tokens one pass covers while other sessions decode, for a runner
  /// that cannot split a pass into layer groups: they wait for a whole pass,
  /// so a shorter one stalls them less and gives the prompt its first token
  /// later. Zero, or more than `pass_tokens`, keeps `pass_tokens`.
  std::size_t shared_pass_tokens{0};

  bool operator==(const TextSchedulingProfile&) const = default;
};

/// Runs the host's decode round between two layer groups of a prefill pass.
/// It decodes only other sessions, never touches the prefilling state and
/// does not throw. The prefilling request's cancellation is reported through
/// the state's cancellation check, as for any pass.
using PrefillYield = std::function<void()>;

}  // namespace gufo::sched

#endif  // GUFO_SCHED_PROFILE_HPP_
