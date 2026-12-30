#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/ext/options.hpp"
#include "src/formats/json/cpp/json.hpp"

namespace gufo::ext {

/// Model artifacts and capacity for a decision runner. projector_path is an
/// optional media sidecar (for example an mmproj GGUF).
struct DecisionRunnerOptions {
  std::string model_root;
  std::string projector_path;
  /// Longest complete decision prompt. The host passes the command line's
  /// --context, or else the provider's default_context_tokens.
  std::size_t maximum_context_tokens{8192};
  /// The explicit command-line values of the options the provider declares
  /// for this command (see TextRunnerOptions::provider_options).
  ParsedOptions provider_options{};
};

/// The media a decision runner accepts besides text.
struct DecisionMedia {
  bool images{false};
  bool audio{false};
};

/// Thrown by a DecisionRunner when the rendered prompt exceeds max_context.
class DecisionInputTooLongError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Thrown by a DecisionRunner when an in-flight request is cancelled.
class DecisionCancelledError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Abstract capability runner for decision models: a request of typed
/// questions about text and media, answered with calibrated typed values.
/// The JSON shapes are the model's own (for d1, the /v1/systemone body).
class DecisionRunner {
public:
  virtual ~DecisionRunner() = default;
  /// Throws std::invalid_argument for a request the model rejects,
  /// DecisionInputTooLongError when it exceeds max_context, and
  /// DecisionCancelledError on cancellation; other exceptions are failures.
  /// Calls are serialized by the host.
  [[nodiscard]] virtual json::Value Decide(const json::Value& request) = 0;
  /// Cooperative-cancellation entry point called by the host when
  /// MaxBatch() == 1. `is_cancelled` may be an empty std::function (for
  /// example under `gufo decide` CLI); callers must check
  /// `if (is_cancelled && is_cancelled())`. When non-empty, `is_cancelled`
  /// retains its cancellation context safely across the call and may be polled
  /// from any thread. Defaults to ignoring `is_cancelled` and calling Decide().
  [[nodiscard]] virtual json::Value DecideCancellable(
      const json::Value& request, const std::function<bool()>& is_cancelled) {
    (void)is_cancelled;
    return Decide(request);
  }
  /// The most requests DecideBatch answers faster together. The host then
  /// passes it the requests that wait when the runner is free; no request
  /// waits for company. With 1 every request goes through DecideCancellable.
  /// Read once, when the server starts.
  [[nodiscard]] virtual std::size_t MaxBatch() const { return 1; }
  /// Receives the answer of request `index`, or why it has none, as Decide
  /// would throw it. Called once per request, on the thread of DecideBatch and
  /// before it returns.
  using BatchAnswer = std::function<void(std::size_t index, json::Value answer,
                                         std::exception_ptr failure)>;
  /// Answers the oldest of at most MaxBatch() requests, each as soon as it is
  /// done and oldest first where it can, and returns how many it took: at
  /// least one. It answers those and no others. The host offers the others
  /// again, so a runner leaves what does not fit. The host may free a request
  /// once it has its answer. Every request gets the answer that Decide gives
  /// it, whatever happens to the others: a request's own failure goes to its
  /// BatchAnswer, and an exception from DecideBatch fails every request without
  /// an answer. Serialized with Decide. Cancellation for batched runners is
  /// checked at queue admission only; cooperative in-flight cancellation is
  /// supported through DecideCancellable(request, is_cancelled) when
  /// MaxBatch() == 1.
  virtual std::size_t DecideBatch(std::span<const json::Value* const> requests,
                                  const BatchAnswer& answer) {
    json::Value value;
    std::exception_ptr failure;
    try {
      value = Decide(*requests.front());
    } catch (...) {
      failure = std::current_exception();
    }
    answer(0, std::move(value), failure);
    return 1;
  }
  /// Accepts media besides text; Media() tells which.
  [[nodiscard]] virtual bool Multimodal() const { return false; }
  /// The media it accepts, which `/v1/models` lists. A runner that does not
  /// override it and is Multimodal() counts as one for images and audio.
  [[nodiscard]] virtual DecisionMedia Media() const {
    return {.images = Multimodal(), .audio = Multimodal()};
  }
  /// Public model ID when the service names none.
  [[nodiscard]] virtual std::string ModelId() const { return {}; }
};

using DecisionProbe = bool (*)(std::string_view model_root);
using DecisionArtifactResolver = bool (*)(std::string_view model_root,
                                          std::string* error);
using DecisionRunnerFactory = std::unique_ptr<DecisionRunner> (*)(
    const DecisionRunnerOptions& options, std::string* error);

struct DecisionProvider {
  std::string id;
  DecisionProbe probe = nullptr;
  DecisionArtifactResolver resolve = nullptr;
  DecisionRunnerFactory create = nullptr;
  /// maximum_context_tokens when the command line sets no --context.
  std::size_t default_context_tokens{8192};
};

void RegisterDecisionProvider(DecisionProvider provider);
const DecisionProvider* FindDecisionProvider(std::string_view id);
const DecisionProvider* ProbeDecisionProvider(std::string_view model_root);

}  // namespace gufo::ext
