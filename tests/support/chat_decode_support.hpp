#ifndef GUFO_TESTS_SUPPORT_CHAT_DECODE_SUPPORT_HPP_
#define GUFO_TESTS_SUPPORT_CHAT_DECODE_SUPPORT_HPP_

// Parts of a Responses or Messages body, decoded in an otherwise minimal
// request by the decoder that serves the endpoints.
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/serving/text/chat_request.hpp"

namespace gufo::test {

inline server::ChatDecodeEnvironment PartEnvironment(
    const core::ImageReadBudget& budget) {
  server::ChatDecodeEnvironment environment;
  environment.accepts_images = budget.accepts_images;
  environment.image_budget_bytes = budget.remaining_bytes;
  environment.serves_model = [](std::string_view) { return true; };
  environment.read_image = [](std::string_view url,
                              core::ImageReadBudget& images) {
    return core::ReadImageUrl(url, images);
  };
  environment.compile_schema = [](const json::Value& schema) {
    (void)sampling::JsonConstraint::Compile(schema, true);
  };
  return environment;
}

/// Decodes `body` with the reasoning of `chat`. An accepted request replaces
/// `chat` but for its messages.
inline std::optional<server::RefusedRequest> DecodePart(
    server::ChatApi api, const json::Value& body, server::ChatRequest* chat) {
  auto environment = PartEnvironment({});
  environment.reasoning_defaults = chat->reasoning;
  server::DecodedChatRequest decoded;
  if (auto rejection = server::DecodeChatRequest(
          api, body.dump(json::Value::Numbers::kAsParsed), environment,
          &decoded))
    return rejection;
  decoded.chat.messages = std::move(chat->messages);
  *chat = std::move(decoded.chat);
  return std::nullopt;
}

/// The tools, reasoning and output format of a Responses request. `controls`
/// may be a Chat Completions body, whose other members do not count.
inline std::optional<server::RefusedRequest> DecodeResponseControls(
    const json::Value& controls, server::ChatRequest* chat) {
  auto body = json::Value::object();
  body["input"] = "hi";
  for (const std::string name :
       {"input", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
        "text", "return_progress"}) {
    if (const auto* value = controls.find(name))
      body[name] = *value;
  }
  return DecodePart(server::ChatApi::kResponses, body, chat);
}

/// The tools of a Messages request.
inline std::optional<server::RefusedRequest> DecodeAnthropicToolControls(
    json::Value body, server::ChatRequest* chat) {
  if (!body.contains("messages"))
    body["messages"] = json::parse(R"([{"role":"user","content":"hi"}])");
  return DecodePart(server::ChatApi::kMessages, body, chat);
}

/// One item of a Responses input, whose images count against `budget`.
inline bool DecodeResponseItem(const json::Value& item,
                               tokenization::ChatMessage* message,
                               core::ImageReadBudget& budget,
                               std::string* error) {
  auto body = json::Value::object();
  body["input"] = json::Value::array();
  body["input"].push_back(item);
  server::DecodedChatRequest decoded;
  if (const auto rejection =
          server::DecodeChatRequest(server::ChatApi::kResponses,
                                    body.dump(json::Value::Numbers::kAsParsed),
                                    PartEnvironment(budget), &decoded)) {
    *error = json::parse(rejection->body).find("error")->member_str("message");
    return false;
  }
  if (decoded.chat.messages.size() != 1) {
    *error = "not one message";
    return false;
  }
  *message = std::move(decoded.chat.messages.front());
  for (const auto& image : message->images)
    budget.remaining_bytes -= image.bytes->size();
  return true;
}

}  // namespace gufo::test

#endif  // GUFO_TESTS_SUPPORT_CHAT_DECODE_SUPPORT_HPP_
