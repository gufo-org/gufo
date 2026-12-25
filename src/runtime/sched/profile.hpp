#ifndef GUFO_SCHED_PROFILE_HPP_
#define GUFO_SCHED_PROFILE_HPP_

#include <cstddef>
#include <functional>

namespace gufo::sched {

/// How a text runner wants its prompts scheduled while other sessions
/// decode. Every text runner declares one; the host rejects a runner whose
/// `pass_tokens`, `max_layer_groups` or `max_yield_decode_width` is zero.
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
  /// Prompt tokens one pass covers while other sessions decode. They wait for
  /// one layer group, or for the whole pass where a runner cannot split it, so
  /// a shorter one stalls them less and gives the prompt its first token
  /// later. Zero, or more than `pass_tokens`, keeps `pass_tokens`.
  std::size_t shared_pass_tokens{0};
  /// Layer groups between which other sessions may also prefill, not only
  /// decode: a short text prompt that arrives during a pass then runs there,
  /// unsplit, instead of waiting for the pass to end. The host may ask for up
  /// to this many groups, normally one per layer: between two of them it
  /// first asks TextRunnerState::WantsPrefillYield(), so a boundary where
  /// nobody waits costs nothing. Zero where a pass inside another one would
  /// overwrite its scratch.
  std::size_t nested_prefill_groups{0};

  bool operator==(const TextSchedulingProfile&) const = default;
};

/// Runs the host's work between two layer groups of a prefill pass: a decode
/// round and, where the profile sets `nested_prefill_groups`, admissions and
/// short prompts. It runs only other sessions, never touches the prefilling
/// state and does not throw. The prefilling request's cancellation is reported
/// through the state's cancellation check, as for any pass.
using PrefillYield = std::function<void()>;

/// False while a PrefillYield would have nothing to run. The pass may still be
/// queued on the device: it only looks at the host's queues.
using PrefillYieldWanted = std::function<bool()>;

}  // namespace gufo::sched

#endif  // GUFO_SCHED_PROFILE_HPP_
