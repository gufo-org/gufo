#pragma once

#include <gufo/ext/embeddings.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen3_embedding {

// Creates the runner (loads weights and tokenizer onto the GPU). Returns null
// with *error on failure. The HIP forward reuses the Qwen3-Reranker backbone
// with last-token pooling followed by L2 normalisation.
std::unique_ptr<gufo::ext::EmbeddingRunner> CreateRunner(
    const gufo::ext::EmbeddingRunnerOptions& options, std::string* error);

}  // namespace gufo::models::qwen3_embedding
