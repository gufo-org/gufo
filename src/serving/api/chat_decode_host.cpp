#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/text_runner_host.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/sampling_request.hpp"

namespace gufo::server {
namespace {

RefusedRequest InvalidCompatibilityRequest(std::string_view message) {
  return ChatRejection(400, std::string(message).c_str(), "invalid_request");
}

// Per-endpoint allowances for the shared compatibility validator. Every field
// left false rejects its request field on that endpoint.
struct CompatibilityAllowances {
  /// Request field carrying stop sequences, empty when the endpoint has none.
  std::string_view stop_field;
  bool stream{false};
  bool response_controls{false};
  bool thinking{false};
  bool output_config{false};
  /// Messages tools and tool_choice; Responses uses response_controls.
  bool tools{false};
};

// Validate the text subset before dispatch so a client never gets an answer
// to a different request. Responses also supports streamed output.
std::optional<RefusedRequest> ReadCompatibilityOptions(
    const json::Value& body, TextGenerationBackend& backend,
    std::string_view token_field, std::size_t* max_tokens,
    sampling::SamplingConfig* sampling_config, std::optional<bool> thinking,
    const CompatibilityAllowances& allowances = {}) {
  if (!body.is_object())
    return InvalidCompatibilityRequest("request body must be an object");
  if (const auto* model = body.find("model"); model != nullptr) {
    if (!model->is_string())
      return InvalidCompatibilityRequest("'model' must be a string");
    // An empty name selects the primary model, as a missing one does.
    if (!model->str().empty() && !backend.serves_model(model->str()))
      return ChatRejection(404, "requested model is not loaded",
                           "model_not_found");
  }
  for (const std::string field : {"stream", "echo", "store", "background"}) {
    const auto* value = body.find(field);
    if (value == nullptr)
      continue;
    // As on Chat Completions, an explicit null leaves the flag unset, which
    // these endpoints serve as false.
    if (value->is_null())
      continue;
    if (field == "stream" && allowances.stream) {
      if (!value->is_bool())
        return InvalidCompatibilityRequest("'stream' must be a boolean");
      continue;
    }
    if (!value->is_bool() || value->as_bool())
      return InvalidCompatibilityRequest("'" + field + "' must be false");
  }
  for (const std::string field : {"n", "best_of"}) {
    if (const auto* value = body.find(field);
        value != nullptr &&
        (!value->is_number() || value->as_double() != 1.0)) {
      return InvalidCompatibilityRequest("only '" + field + "=1' is supported");
    }
  }
  for (const std::string field : {"stream_options",
                                  "ignore_eos",
                                  "stop",
                                  "stop_sequences",
                                  "logprobs",
                                  "top_logprobs",
                                  "suffix",
                                  "tools",
                                  "tool_choice",
                                  "parallel_tool_calls",
                                  "response_format",
                                  "output_config",
                                  "text",
                                  "reasoning",
                                  "reasoning_effort",
                                  "thinking",
                                  "chat_template_kwargs",
                                  "previous_response_id",
                                  "conversation",
                                  "include",
                                  "truncation",
                                  "modalities",
                                  "audio"}) {
    if (field != allowances.stop_field &&
        !(field == "thinking" && allowances.thinking) &&
        !(field == "output_config" && allowances.output_config) &&
        !((field == "tools" || field == "tool_choice") && allowances.tools) &&
        body.contains(field) &&
        !(allowances.response_controls &&
          (field == "text" || field == "reasoning" || field == "tools" ||
           field == "tool_choice" || field == "parallel_tool_calls" ||
           field == "include" || field == "top_logprobs"))) {
      return InvalidCompatibilityRequest("request field '" + field +
                                         "' is not supported on this endpoint");
    }
  }
  for (const std::string field : {"max_tokens", "max_completion_tokens",
                                  "max_output_tokens", "n_predict"}) {
    if (field != token_field && body.contains(field)) {
      return InvalidCompatibilityRequest("use '" + std::string(token_field) +
                                         "' on this endpoint");
    }
  }
  const auto defaults = backend.sampling_defaults();
  *max_tokens = defaults.max_tokens;
  if (const auto error = detail::ReadSamplingInteger(
          body, token_field, std::size_t{1},
          std::size_t{std::numeric_limits<std::uint32_t>::max()}, max_tokens)) {
    return InvalidCompatibilityRequest(error->message);
  }
  if (const auto error = ParseSamplingConfig(body, defaults.Resolve(thinking),
                                             sampling_config)) {
    return ChatRejection(400, error->message.c_str(), error->code.c_str());
  }
  return std::nullopt;
}

}  // namespace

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

// Responses and Messages bodies decode in Rust (src/protocol/chat_request) from
// the server's reasoning defaults, with this file's compatibility validator
// at the point each API checks it.
std::optional<RefusedRequest> DecodeServerChat(ChatApi api,
                                               std::string_view body,
                                               std::size_t image_budget_bytes,
                                               TextGenerationBackend& b,
                                               DecodedChatRequest* decoded) {
  auto environment = ChatEnvironment(b);
  environment.image_budget_bytes = image_budget_bytes;
  environment.compatibility =
      [&b](ChatApi api, const json::Value& body, std::optional<bool> thinking,
           std::size_t* max_tokens, sampling::SamplingConfig* sampling) {
        if (api == ChatApi::kResponses)
          return ReadCompatibilityOptions(
              body, b, "max_output_tokens", max_tokens, sampling, thinking,
              {.stream = true, .response_controls = true});
        return ReadCompatibilityOptions(body, b, "max_tokens", max_tokens,
                                        sampling, thinking,
                                        {.stop_field = "stop_sequences",
                                         .stream = true,
                                         .thinking = true,
                                         .output_config = true,
                                         .tools = true});
      };
  if (auto error = DecodeChatRequest(api, body, environment, decoded))
    return error;
  return std::nullopt;
}

}  // namespace gufo::server
