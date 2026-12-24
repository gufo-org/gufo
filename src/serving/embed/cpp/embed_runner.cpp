#include "src/serving/embed/cpp/embed_runner.hpp"

#include <gufo/embed.h>

namespace gufo::server {

static_assert(GUFO_EMBED_MAX_INPUT_TOKENS == ext::kMaxInputTokens);

std::unique_ptr<ext::EmbeddingRunner> OpenEmbeddingRunner(
    [[maybe_unused]] ext::EmbeddingRunnerOptions options,
    [[maybe_unused]] const std::string& model_id, std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  const std::string& root = options.model_root;
  const auto* provider =
      root.empty() ? nullptr : ext::ProbeEmbeddingProvider(root);
  if (!provider)
    provider = ext::FindEmbeddingProvider(model_id.empty() ? "embeddinggemma-2"
                                                           : model_id);
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "embedding provider not available for model: " + root;
    return nullptr;
  }
  if (provider->probe && !provider->probe(root)) {
    *error = "embedding service requires a valid model directory";
    return nullptr;
  }
  std::string reason;
  auto runner = provider->create_with_options
                    ? provider->create_with_options(options, &reason)
                    : provider->create(root, &reason);
  if (!runner)
    *error = "embedding encoder failed to load: " + reason;
  return runner;
#else
  *error = "embedding service requires the HIP backend";
  return nullptr;
#endif
}

std::unique_ptr<ext::RerankRunner> OpenRerankRunner(
    const ext::RerankRunnerOptions& options, std::string* error) {
  const std::string& root = options.model_root;
  const auto* provider =
      root.empty() ? nullptr : ext::ProbeRerankProvider(root);
  if (!provider || !provider->create_with_options) {
    *error = "rerank provider not available for model: " + root;
    return nullptr;
  }
  std::string reason;
  if (provider->resolve && !provider->resolve(root, &reason)) {
    *error = "rerank model artifacts are incomplete: " + reason;
    return nullptr;
  }
  reason.clear();
  auto runner = provider->create_with_options(options, &reason);
  if (!runner)
    *error = "rerank model failed to load: " + reason;
  return runner;
}

}  // namespace gufo::server
