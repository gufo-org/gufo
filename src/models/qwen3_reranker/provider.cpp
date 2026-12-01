// GPU provider registration: the factory that loads the weights and builds the
// runner.
#include <gufo/ext/generated/qwen3_reranker_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/rerank.hpp>

#include "src/models/qwen3_reranker/probe.hpp"
#include "src/models/qwen3_reranker/runner.hpp"

namespace {

std::unique_ptr<gufo::ext::RerankRunner> Create(
    const gufo::ext::RerankRunnerOptions& options, std::string* error) {
  return gufo::models::qwen3_reranker::CreateRunner(options, error);
}

}  // namespace

void qwen3_reranker_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_reranker::kProvider_qwen3_reranker);
  registry.AddRerankProvider({
      .id = "qwen3-reranker",
      .probe =
          [](std::string_view root) {
            return gufo::models::qwen3_reranker::ProbeQwen3Reranker(root);
          },
      .resolve =
          [](std::string_view root, std::string* error) {
            return gufo::models::qwen3_reranker::ResolveQwen3Reranker(root,
                                                                      error);
          },
      .create_with_options = &Create,
  });
}
