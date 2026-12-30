#pragma once

// Experimental TP2 hooks of a text runner: what a runner implements beside
// `TextModelRunner` so a TP2 pair (rank 0's calls replayed on a peer) runs
// its calls with the same shapes on both ranks. Reach it through
// `gufo/ext/experimental/text_tp.hpp`; it may change without an extension API
// record until it is promoted. It also holds what serving gives a runner that
// joins a TP2 pair: its rank and the connection its transport pairs over.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

  /// Whether a pair may capture checkpoints inside a prefill pass
  /// (TextModelRunner::PrefillThrough). Such a runner has no prefill plan.
  [[nodiscard]] virtual bool TpInPassCheckpoints() const { return false; }
  /// The peer's PrefillThrough: keeps the checkpoints at `boundaries` for
  /// ReadPrefillCapture instead of handing them to a consumer. They last
  /// until the state's next prefill.
  [[nodiscard]] virtual TextPrefillStep PrefillKeeping(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::span<const std::size_t> /*boundaries*/) const {
    throw std::logic_error("runner keeps no in-pass checkpoints");
  }
  /// Runs `read` while the state's cache slot shows kept checkpoint `index`;
  /// throws when it is not kept.
  virtual void ReadPrefillCapture(TextRunnerState&, std::size_t /*index*/,
                                  const std::function<void()>& /*read*/) const {
    throw std::logic_error("runner keeps no in-pass checkpoints");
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

  /// What identifies the model files this rank loaded (weights, MTP or draft
  /// model, vision encoder), for a TP2 pair to refuse ranks that loaded
  /// different ones. Empty when the runner cannot tell; such a runner cannot
  /// join a pair.
  [[nodiscard]] virtual std::string TpModelIdentity() const { return {}; }

  /// The widest decode step (rows of one request) this rank's free memory
  /// fits, or zero when it does not depend on memory. Serving gives both
  /// ranks the narrower one through LimitTpDecodeRows, before any state
  /// exists, so every step has the same shape on both.
  [[nodiscard]] virtual std::uint32_t TpDecodeRows() const { return 0; }
  virtual void LimitTpDecodeRows(std::uint32_t /*rows*/) const {}

  /// Bind and release the collective scope of one TP2 model call, named by
  /// its channel-wide instruction index, so its exchanges pair only with the
  /// same call on the peer. Runners without collectives need nothing.
  ///
  /// A call that fails on one rank calls AbortTpOperation instead of
  /// EndTpOperation, so the peer, which may wait in an exchange this rank
  /// never makes, fails at once instead of at its exchange timeout.
  [[nodiscard]] virtual bool BeginTpOperation(std::uint64_t,
                                              std::string*) const {
    return true;
  }
  [[nodiscard]] virtual bool EndTpOperation(std::uint64_t, std::string*) const {
    return true;
  }
  /// Fails this rank's collectives with `reason` and tells the peer, whose
  /// current or next exchange then fails. The pair cannot run collectives
  /// afterwards. Any thread may call it.
  virtual void AbortTpOperation(std::string_view /*reason*/) const noexcept {}
};

/// `runner`'s TP2 hooks, or null when it has none.
[[nodiscard]] inline const TpTextRunner* TpHooks(
    const TextModelRunner& runner) {
  return dynamic_cast<const TpTextRunner*>(&runner);
}

/// The connection a TP2 runner sets up its tensor transport over: serving
/// pairs it, authenticated by the pair's token, before the runner loads.
class TpBootstrap {
public:
  virtual ~TpBootstrap() = default;
  /// Sends `local` and returns the peer's message of the same round. Fails
  /// within a bounded time when the peer sends nothing.
  [[nodiscard]] virtual bool Exchange(std::span<const std::uint8_t> local,
                                      std::vector<std::uint8_t>* remote,
                                      std::string* error) = 0;
  /// The native handle of a connection the peer holds open while it lives
  /// (a file descriptor on Linux), or -1 for none. It stays open while the
  /// bootstrap lives, so a runner keeps the bootstrap as long as its
  /// transport.
  [[nodiscard]] virtual std::intptr_t watch_handle() const noexcept = 0;
};

/// This rank of a TP2 pair, as serving gives it to the runner factory.
struct TpPair {
  std::uint32_t rank{0};
  std::uint32_t world_size{2};
  /// The transport's settings: `--tp-rdma-device`, `--tp-rdma-port` and
  /// `--tp-gid-index` (unset: the transport's default GID).
  std::string rdma_device;
  std::uint8_t rdma_port{1};
  std::optional<std::uint32_t> gid_index;
  /// Never null.
  std::shared_ptr<TpBootstrap> bootstrap;
};

/// Creates the runner of one TP2 rank: `TextProvider::create` with the
/// pair's transport. The runner implements `TpTextRunner`.
///
/// Rank 1 rebuilds a request's constraint from what rank 0 sends of it: the
/// response format, tools, tool choice, parallel calls, the initial output
/// state and whether the history holds tool calls; not the messages, the
/// reasoning options or the template arguments. A TP runner's
/// `ToolGrammarSyntax` and `ReasoningGrammarMarkers` must therefore depend
/// on no other field of the request (the defaults depend on none), or the
/// ranks' grammars, and so their tokens, would differ.
using TpTextRunnerFactory = std::shared_ptr<TextModelRunner> (*)(
    const TextRunnerOptions& options, const TpPair& pair, std::string* error);

/// Lets `gufo serve llm --tp-world-size 2` serve the provider `provider_id`.
void RegisterTpTextRunnerFactory(std::string provider_id,
                                 TpTextRunnerFactory factory);
/// The factory registered for `provider_id`, or null: the provider cannot run
/// as a TP2 rank.
[[nodiscard]] TpTextRunnerFactory FindTpTextRunnerFactory(
    std::string_view provider_id);

}  // namespace gufo::ext::experimental
