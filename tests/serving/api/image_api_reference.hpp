// A frozen copy of the C++ OpenAI image handler (src/serving/api/image_api.cpp
// before the Rust decoder), which image_request_test compares against.
// Remove it once expected-result tests replace the comparison.
#ifndef GUFO_TESTS_CLI_IMAGE_API_REFERENCE_HPP_
#define GUFO_TESTS_CLI_IMAGE_API_REFERENCE_HPP_

#include "src/serving/api/image_api.hpp"

namespace gufo::server::image_api_reference {

[[nodiscard]] HttpResponse HandleImageApiRequest(const HttpRequest& request,
                                                 ImageService& service);

}  // namespace gufo::server::image_api_reference

#endif  // GUFO_TESTS_CLI_IMAGE_API_REFERENCE_HPP_
