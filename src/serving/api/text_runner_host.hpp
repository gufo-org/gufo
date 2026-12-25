#ifndef GUFO_SERVING_API_TEXT_RUNNER_HOST_HPP_
#define GUFO_SERVING_API_TEXT_RUNNER_HOST_HPP_

#include <gufo/api.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {

/// Encoded bytes all images of one request may read under a request body
/// limit of `max_body_bytes`: what the body can carry as base64, and at least
/// core::kMaxEncodedImageBytes, which also bounds each image.
[[nodiscard]] constexpr std::size_t RequestImageBudgetBytes(
    std::size_t max_body_bytes) noexcept {
  return std::max(core::kMaxEncodedImageBytes, max_body_bytes / 4 * 3);
}

/// The text model for the Rust routes. The backend must outlive it.
/// `image_budget_bytes`: what all images of one chat body may read.
struct TextHostContext {
  TextGenerationBackend* backend{nullptr};
  std::size_t image_budget_bytes{0};
};
GufoApiTextRunner TextHost(const TextHostContext& context);

/// Decodes a chat body with the backend's names, defaults and image reader.
std::optional<RefusedRequest> DecodeServerChat(ChatApi api,
                                               std::string_view body,
                                               std::size_t image_budget_bytes,
                                               TextGenerationBackend& backend,
                                               DecodedChatRequest* decoded);

/// A completion's options as the backend takes them.
struct CompletionOptions {
  std::size_t max_tokens{0};
  sampling::SamplingConfig sampling;
  std::vector<std::string> stops;
  std::vector<ext::TextLoraScale> lora;
};
/// Throws when the sampling options do not fit the server's defaults.
CompletionOptions ReadCompletion(TextGenerationBackend& backend,
                                 const GufoApiCompletion& request);

/// Token counts and speeds of a completion, as `usage` reports them.
json::Value UsageJson(const TextGenerationBackend::Result& result);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_TEXT_RUNNER_HOST_HPP_
