#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/text_runner_host.hpp"
#include "src/serving/text/generation_metrics.hpp"

namespace gufo::server {

json::Value UsageJson(const TextGenerationBackend::Result& result) {
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = result.prompt_tokens;
  usage["completion_tokens"] = result.completion_tokens;
  usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
  json::Value prompt_details = json::Value::object();
  prompt_details["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_details"] = std::move(prompt_details);

  const double prompt_per_second = PrefillTokensPerSecond(result);
  const double predicted_per_second =
      (result.decode_ms > 0.0 && result.completion_tokens > 0)
          ? (static_cast<double>(result.completion_tokens) /
             (result.decode_ms / 1000.0))
          : 0.0;

  usage["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_per_second"] = prompt_per_second;
  usage["completion_tokens_per_second"] = predicted_per_second;
  usage["draft_tokens"] = result.draft_tokens;
  usage["draft_tokens_accepted"] = result.draft_accepted_tokens;
  return usage;
}

// Chat bodies decode in Rust (src/protocol/chat_request) from the server's
// defaults.
std::optional<RefusedRequest> DecodeServerChat(ChatApi api,
                                               std::string_view body,
                                               std::size_t image_budget_bytes,
                                               TextGenerationBackend& b,
                                               DecodedChatRequest* decoded) {
  auto environment = ChatEnvironment(b);
  environment.image_budget_bytes = image_budget_bytes;
  return DecodeChatRequest(api, body, environment, decoded);
}

}  // namespace gufo::server
