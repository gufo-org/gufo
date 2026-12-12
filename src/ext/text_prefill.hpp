#ifndef GUFO_EXT_TEXT_PREFILL_HPP_
#define GUFO_EXT_TEXT_PREFILL_HPP_

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "gufo/ext/text.hpp"

namespace gufo::ext::experimental {

/// One request's share of a shared prefill pass.
struct TextRunnerPrefill {
  std::reference_wrapper<TextRunnerState> state;
  /// The request's whole prompt.
  std::span<const TextRunnerToken> prompt;
  /// The state's frontier: the prompt tokens the state already holds.
  std::size_t offset{0};
  /// Tokens this pass may feed from the frontier, at most the prompt's rest.
  std::size_t limit{0};
};

/// Prefills independent requests in one pass. A runner offers this beside its
/// TextRunner contract; a caller that does not find it prefills one request
/// per pass.
class TextPrefillBatch {
public:
  virtual ~TextPrefillBatch() = default;

  /// Rows one shared prefill pass may take in total, 0 when this runner's
  /// configuration cannot share a pass.
  [[nodiscard]] virtual std::size_t BatchPrefillRows() const = 0;
  /// Narrowest share, in tokens, that a shared pass may take. Below it the
  /// pass's fused routes can differ from the ones a serial pass of that width
  /// takes, so the caller keeps such a request out of the pass. Zero takes
  /// any width.
  [[nodiscard]] virtual std::size_t BatchPrefillMinRows() const = 0;
  /// Prefills several requests in one shared pass, one step per request in
  /// order. Every request's state must be at its own frontier. A step feeds
  /// 1..`limit` tokens, is never interrupted, and is decode-ready exactly when
  /// it reaches the end of its prompt. A call that fed nothing throws
  /// std::invalid_argument, and the caller may retry the requests one at a
  /// time; any other exception may have changed their states, which the
  /// caller then fails. The caller clears each request's cancellation check
  /// for the call, so a cancellation cannot fail the peers; it completes a
  /// cancelled request after the pass. A runner that does not batch prefill
  /// rejects the call.
  [[nodiscard]] virtual std::vector<TextPrefillStep> PrefillBatch(
      std::span<const TextRunnerPrefill> prefills) const = 0;
};

}  // namespace gufo::ext::experimental

#endif  // GUFO_EXT_TEXT_PREFILL_HPP_
