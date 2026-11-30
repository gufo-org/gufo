// A frozen copy of the C++ sdapi handler (src/cli/serve/sdapi.cpp before the
// Rust decoder), which image_request_test compares against. Remove it once
// expected-result tests replace the comparison.
#ifndef GUFO_TESTS_CLI_SDAPI_REFERENCE_HPP_
#define GUFO_TESTS_CLI_SDAPI_REFERENCE_HPP_

#include "src/cli/serve/sdapi.hpp"

namespace gufo::server::sdapi_reference {

[[nodiscard]] HttpResponse HandleSdapiRequest(const HttpRequest& request,
                                              ImageService& service);
[[nodiscard]] HttpResponse HandleImageLorasRequest(const HttpRequest& request,
                                                   const ImageService& service);

}  // namespace gufo::server::sdapi_reference

#endif  // GUFO_TESTS_CLI_SDAPI_REFERENCE_HPP_
