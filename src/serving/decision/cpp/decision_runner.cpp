#include "src/serving/decision/cpp/decision_runner.hpp"

namespace gufo::server {

std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    ext::DecisionRunnerOptions options, std::string* text,
    std::size_t* context_tokens) {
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
  if (options.maximum_context_tokens == 0)
    options.maximum_context_tokens = provider->default_context_tokens;
  if (context_tokens != nullptr)
    *context_tokens = options.maximum_context_tokens;
  auto runner = provider->create(options, text);
  if (runner) {
    *text = runner->ModelId();
    if (text->empty())
      *text = provider->id;
  }
  return runner;
}

}  // namespace gufo::server
