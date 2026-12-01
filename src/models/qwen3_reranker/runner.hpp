#pragma once

#include <gufo/ext/rerank.hpp>

#include <memory>
#include <string>

namespace qrr {

// Creates the runner (loads weights and tokenizer onto the GPU). Returns null with *error on failure.
std::unique_ptr<gufo::ext::RerankRunner> CreateRunner(const gufo::ext::RerankRunnerOptions& options,
                                                      std::string* error);

}  // namespace qrr
