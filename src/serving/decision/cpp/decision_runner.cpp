#include "src/serving/decision/cpp/decision_runner.hpp"

namespace gufo::server {

std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* text) {
  const auto* provider = ext::ProbeDecisionProvider(options.model_root);
  if (provider == nullptr) {
    *text = "no decision provider claims " + options.model_root;
    return nullptr;
  }
  if (provider->resolve && !provider->resolve(options.model_root, text))
    return nullptr;
  if (provider->create == nullptr) {
    *text =
        "decision provider " + provider->id + " is not available in this build";
    return nullptr;
  }
  auto runner = provider->create(options, text);
  if (runner) {
    *text = runner->ModelId();
    if (text->empty())
      *text = provider->id;
  }
  return runner;
}

}  // namespace gufo::server
