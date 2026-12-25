#ifndef GUFO_SERVER_CHAT_REQUEST_HPP_
#define GUFO_SERVER_CHAT_REQUEST_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {

/// Why a request cannot run: the status and the JSON body of its error.
struct RefusedRequest {
  int status{400};
  std::string body{};
};

/// The request bodies the Rust decoder (src/protocol/chat_request) reads.
enum class ChatApi : std::uint8_t { kChat, kResponses, kMessages };

/// What decoding needs from the server. ChatEnvironment fills it from a
/// backend; tests replace the hooks.
struct ChatDecodeEnvironment {
  /// Chat: the name a request without "model" selects when one is optional.
  std::string model_id;
  bool accepts_images{false};
  /// A trailing assistant message with "prefix": true may be continued.
  bool accepts_prefix{false};
  /// Encoded bytes all images of the request may read.
  std::size_t image_budget_bytes{core::kMaxEncodedImageBytes};
  std::size_t lora_count{};
  /// Chat merges these after parsing; Responses and Messages start from them.
  ReasoningOptions reasoning_defaults;
  TextGenerationBackend::SamplingDefaults sampling_defaults;
  std::function<bool(std::string_view)> serves_model;
  /// Throws std::exception with the message a client gets.
  std::function<std::vector<std::uint8_t>(std::string_view,
                                          core::ImageReadBudget&)>
      read_image;
  /// Compiles a strict tool's parameters; throws std::exception.
  std::function<void(const json::Value&)> compile_schema;
  /// Responses and Messages: ReadCompatibilityOptions (chat_decode_host.cpp) on
  /// the body, with the thinking mode that resolves sampling defaults.
  std::function<std::optional<RefusedRequest>(
      ChatApi, const json::Value& body, std::optional<bool> thinking,
      std::size_t* max_tokens, sampling::SamplingConfig* sampling)>
      compatibility;
};

/// The backend's names, defaults, image reader and schema compiler, without
/// a compatibility validator.
ChatDecodeEnvironment ChatEnvironment(const TextGenerationBackend& backend);

/// A decoded body: the request and the fields the endpoint handlers read.
struct DecodedChatRequest {
  ChatRequest chat;
  /// Chat: the selected name; Responses and Messages: "model" when it is a
  /// string.
  std::optional<std::string> model;
  /// Chat: the requested limit; Responses and Messages: the validated limit.
  std::optional<std::size_t> max_tokens;
  sampling::SamplingConfig sampling;
  bool stream{false};
  bool include_usage{false};
};

/// Decodes `body` as `api` reads it (ParseRequest, ReadOpenAiResponseChat or
/// ReadAnthropicChat). Returns the rejection, or fills `output`. Running out
/// of memory is a 400 rejection whose message is std::bad_alloc's, as the C++
/// decoders answered; a hook's exception that the API does not report is
/// rethrown.
std::optional<RefusedRequest> DecodeChatRequest(
    ChatApi api, std::string_view body,
    const ChatDecodeEnvironment& environment, DecodedChatRequest* output);

/// The body of a rejected request.
RefusedRequest ChatRejection(int status, std::string message,
                             std::string_view code);

}  // namespace gufo::server

#endif  // GUFO_SERVER_CHAT_REQUEST_HPP_
