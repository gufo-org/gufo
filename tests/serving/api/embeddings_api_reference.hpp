// A frozen copy of the C++ embeddings handler
// (src/serving/api/embeddings_api.cpp before the Rust decoder), which
// embedding_request_test compares against. Remove it once expected-result tests
// replace the comparison.
#ifndef GUFO_TESTS_CLI_EMBEDDINGS_API_REFERENCE_HPP_
#define GUFO_TESTS_CLI_EMBEDDINGS_API_REFERENCE_HPP_

#include "src/serving/api/embeddings_api.hpp"

namespace gufo::server::embeddings_api_reference {

[[nodiscard]] HttpResponse HandleEmbeddingsApiRequest(
    const HttpRequest& request, EmbeddingService& service);

}  // namespace gufo::server::embeddings_api_reference

#endif  // GUFO_TESTS_CLI_EMBEDDINGS_API_REFERENCE_HPP_
