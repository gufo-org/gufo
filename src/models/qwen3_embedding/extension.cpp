// Host-side registration (no GPU code): a provider without a factory, so
// diagnostics and probes work on machines without a GPU. The GPU provider
// (provider.cpp) registers the factory.
#include <gufo/ext/embeddings.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/qwen3_embedding/probe.hpp"

void qwen3_embedding_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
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
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}
