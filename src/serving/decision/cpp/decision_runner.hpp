#ifndef GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_
#define GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_

// The model behind the decision service, which is Rust (gufo-decision).
#include <cstddef>
#include <memory>
#include <string>

#include "gufo/ext/registry.hpp"

namespace gufo::server {

/// Resolves the decision provider for options.model_root and loads its
/// runner. `text` receives the runner's name, or the reason when no provider
/// claims the model or loading fails. A maximum_context_tokens of 0 stands for
/// a command line without --context: the runner gets the provider's
/// default_context_tokens. `context_tokens` receives the limit the runner was
/// loaded with.
std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    ext::DecisionRunnerOptions options, std::string* text,
    std::size_t* context_tokens = nullptr);

}  // namespace gufo::server

#endif  // GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_
