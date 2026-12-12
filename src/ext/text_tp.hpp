#pragma once

// Experimental TP2 hooks of a text runner: what a runner implements beside
// `TextModelRunner` so a TP2 pair (rank 0's calls replayed on a peer) runs
// its calls with the same shapes on both ranks. Reach it through
// `gufo/ext/experimental/text_tp.hpp`; it may change without an extension API
// record until it is promoted.

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/ext/text.hpp"

namespace gufo::ext::experimental {

/// A runner implements this beside `TextModelRunner`, which the TP2 wrapper
/// finds with `TpHooks`. A runner without it plans nothing and has no
/// collectives, and its prompt contexts do not transfer.
///
/// A runner wrapped for TP2 must also meet these, since the peer sees only the
/// calls that change model state:
/// - Its pass shapes and consumed counts depend only on the call's inputs
///   (prompt, offset, count, prefill prompt end and lookahead, prefill and
///   draft plans), never on local free memory, timing or other per-host
///   state. A shape that does depend on them comes from a plan (PlanPrefill,
///   PlanDecodeStep, PlanDecodeBatch), which only rank 0 makes.
/// - A multi-token step's draft count comes from PlanDecodeStep or
///   PlanDecodeBatch; a step without a plan runs one token at a time.
/// - PrepareBatchExecution and Idle, which the peer does not mirror, do not
///   change what any later call computes.
class TpTextRunner {
public:
  virtual ~TpTextRunner() = default;

  /// Serializes a context `PreparePrompt` made, for another process running
  /// the same model to rebuild with `DecodePromptContext`: a TP2 peer, which
  /// must configure its states exactly as this rank does.
  [[nodiscard]] virtual std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext&) const {
    throw std::invalid_argument("model cannot transfer this prompt context");
  }
  [[nodiscard]] virtual std::shared_ptr<const TextPromptContext>
  DecodePromptContext(std::span<const std::uint8_t>) const {
    throw std::invalid_argument("model cannot transfer this prompt context");
  }

  /// The plan of one prefill pass, given `TextModelRunner::Prefill`'s
  /// arguments on a state whose prefill prompt end and lookahead are set: a
  /// runner-defined value for whatever of the pass's shape the runner would
  /// derive from local state (a pass width from free memory, a wide-pass
  /// reservation), else none. The peer runs the pass with the same plan, so
  /// both ranks consume the same tokens in passes of the same shape.
  [[nodiscard]] virtual std::optional<std::uint32_t> PlanPrefill(
      TextRunnerState&, std::span<const TextRunnerToken> /*prompt*/,
      std::size_t /*offset*/, std::size_t /*max_input_tokens*/) const {
    return std::nullopt;
  }
  /// Prefill with a plan from PlanPrefill, possibly made by a peer.
  [[nodiscard]] virtual TextPrefillStep PrefillPlanned(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::uint32_t /*plan*/) const {
    throw std::logic_error("runner has no prefill plan");
  }

  /// The plan of one multi-token decode step: the draft count the step would
  /// use, when the runner chooses one (it may depend on acceptance history),
  /// else none. `occupancy` is the requests decoding with it: one alone, or
  /// the members of a batch without a shared plan. A TP2 peer runs the step
  /// with the same plan, so both ranks agree on its cycle width.
  [[nodiscard]] virtual std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState&, std::size_t, const sampling::SamplerState&,
      std::size_t /*occupancy*/ = 1) const {
    return std::nullopt;
  }
  /// DecodeStep with a plan from PlanDecodeStep, possibly made by a peer.
  [[nodiscard]] virtual TextDecodeStep DecodeStepPlanned(
      TextRunnerState&, std::size_t, sampling::SamplerState&,
      std::uint32_t) const {
    throw std::logic_error("runner has no decode plan");
  }
  /// The plan of a batched multi-token step: the draft count the whole batch
  /// would use, when the runner chooses one (it may depend on timing), else
  /// none. A TP2 peer runs the same batch with the same plan.
  [[nodiscard]] virtual std::optional<std::uint32_t> PlanDecodeBatch(
      std::span<const TextRunnerDecode>) const {
    return std::nullopt;
  }
  /// DecodeBatch with a plan: the batch's shared one from PlanDecodeBatch,
  /// or else one per member (`member_plans`, from PlanDecodeStep), possibly
  /// made by a peer. Exactly one of the two is given.
  [[nodiscard]] virtual std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const TextRunnerDecode>, std::optional<std::uint32_t>,
      std::span<const std::uint32_t> /*member_plans*/) const {
    throw std::logic_error("runner has no decode batch plan");
  }

  /// Bind and release the collective scope of one TP2 model call, named by
  /// its channel-wide instruction index, so its exchanges pair only with the
  /// same call on the peer. Runners without collectives need nothing.
  ///
  /// A forward that fails inside a collective on one rank leaves the peer
  /// waiting in its next exchange: nothing aborts it yet (see TpCallScope),
  /// so the peer hangs until its process is stopped.
  [[nodiscard]] virtual bool BeginTpOperation(std::uint64_t,
                                              std::string*) const {
    return true;
  }
  [[nodiscard]] virtual bool EndTpOperation(std::uint64_t, std::string*) const {
    return true;
  }
};

/// `runner`'s TP2 hooks, or null when it has none.
[[nodiscard]] inline const TpTextRunner* TpHooks(
    const TextModelRunner& runner) {
  return dynamic_cast<const TpTextRunner*>(&runner);
}

}  // namespace gufo::ext::experimental
