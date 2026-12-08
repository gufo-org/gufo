// GPU provider registration: the factory that loads the weights and builds the
// runner.
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/generated/qwen3_embedding_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/qwen3_embedding/probe.hpp"
#include "src/models/qwen3_embedding/runner.hpp"

namespace {

std::unique_ptr<gufo::ext::EmbeddingRunner> Create(
    const gufo::ext::EmbeddingRunnerOptions& options, std::string* error) {
  return gufo::models::qwen3_embedding::CreateRunner(options, error);
}

}  // namespace

void qwen3_embedding_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_embedding::
                           kProvider_qwen3_embedding);
  registry.AddEmbeddingProvider({
      .id = "qwen3-embedding",
      .probe =
          [](std::string_view root) {
            return gufo::models::qwen3_embedding::ProbeQwen3Embedding(root);
          },
      .resolve =
          [](std::string_view root, std::map<std::string, std::string>* prompts,
             std::string* error) {
            return gufo::models::qwen3_embedding::ResolveQwen3Embedding(
                root, prompts, error);
          },
      .create = nullptr,
      .create_with_options = &Create,
  });
}
