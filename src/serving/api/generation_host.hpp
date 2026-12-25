#ifndef GUFO_SERVING_API_GENERATION_HOST_HPP_
#define GUFO_SERVING_API_GENERATION_HOST_HPP_

#include <gufo/api.h>

#include <cstdint>

#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {

/// Admits a decoded chat request of `api` (GUFO_API_BODY_*). The caller
/// releases the generation of the result.
GufoApiStarted StartGeneration(TextGenerationBackend& backend,
                               const GufoApiCaller& caller, std::uint32_t api,
                               DecodedChatRequest request,
                               GufoApiCancel cancel);

/// Adds the calls that start and run a generation for the Rust routes; their
/// context is a TextHostContext.
void AddGenerationCalls(GufoApiTextRunner& runner);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_GENERATION_HOST_HPP_
