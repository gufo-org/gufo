#ifndef GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_
#define GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_

// The model behind the decision service, which is Rust (gufo-decision).
#include <memory>
#include <string>

#include "gufo/ext/registry.hpp"

namespace gufo::server {

/// Resolves the decision provider for options.model_root and loads its
/// runner. `text` receives the runner's name, or the reason when no provider
/// claims the model or loading fails.
std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* text);

}  // namespace gufo::server

#endif  // GUFO_SERVING_DECISION_DECISION_RUNNER_HPP_
