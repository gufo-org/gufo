#ifndef GUFO_SERVING_API_GENERATION_HOST_HPP_
#define GUFO_SERVING_API_GENERATION_HOST_HPP_

#include <gufo/api.h>

namespace gufo::server {

/// Adds the calls that start and run a generation for the Rust routes; their
/// context is a TextHostContext.
void AddGenerationCalls(GufoApiTextRunner& runner);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_GENERATION_HOST_HPP_
