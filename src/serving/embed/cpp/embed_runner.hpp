#ifndef GUFO_SERVING_EMBED_EMBED_RUNNER_HPP_
#define GUFO_SERVING_EMBED_EMBED_RUNNER_HPP_

// The models behind the embedding and rerank services. The services are
// Rust (gufo-embed); they admit, check and count what the runners answer.
#include <memory>
#include <string>

#include "gufo/ext/registry.hpp"

namespace gufo::server {

using ext::EmbeddingBatch;
using ext::EmbeddingInput;
using ext::EmbeddingPart;
using ext::EmbeddingRequestOptions;
using ext::EmbeddingStatus;
using ext::RerankInput;
using ext::RerankRequestOptions;
using ext::RerankScores;
using ext::RerankStatus;

/// Loads the HIP runner of the provider that knows the model's directory, or
/// else `model_id`. Null with `error` when there is none.
[[nodiscard]] std::unique_ptr<ext::EmbeddingRunner> OpenEmbeddingRunner(
    ext::EmbeddingRunnerOptions options, const std::string& model_id,
    std::string* error);

/// As OpenEmbeddingRunner, for a reranker; its provider knows the directory.
[[nodiscard]] std::unique_ptr<ext::RerankRunner> OpenRerankRunner(
    const ext::RerankRunnerOptions& options, std::string* error);

}  // namespace gufo::server

#endif  // GUFO_SERVING_EMBED_EMBED_RUNNER_HPP_
