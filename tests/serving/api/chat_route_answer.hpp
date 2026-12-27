#ifndef GUFO_TESTS_SERVING_API_CHAT_ROUTE_ANSWER_HPP_
#define GUFO_TESTS_SERVING_API_CHAT_ROUTE_ANSWER_HPP_

#include <gufo/api.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "tests/serving/api/route_answer.hpp"
#include "tests/support/text/scripted_text.hpp"

namespace gufo::test {

/// A chat route without a server. A streamed answer comes from two calls of
/// the route, for its headers and for its body; both use one generation.
class ChatRoute : public std::enable_shared_from_this<ChatRoute> {
public:
  ChatRoute(server::TextGenerationBackend& backend, server::HttpRequest request,
            std::optional<server::DecodedChatRequest> decoded)
      : request_(std::move(request)),
        // The caller keeps the backend.
        text_({std::shared_ptr<void>(), &backend},
              {.decoded = std::move(decoded), .keep_unread = true}) {
    CompleteHost(host_);
    host_.text = text_.get();
    host_.image_budget_bytes = request_.image_budget_bytes;
  }
  ChatRoute(const ChatRoute&) = delete;
  ChatRoute& operator=(const ChatRoute&) = delete;

  server::HttpResponse Answer() {
    auto response = AskRoute(host_, request_, nullptr);
    if (!response)
      throw std::logic_error("no Rust route for " + request_.path);
    if (response->stream_log)
      response->streaming_body =
          [self = shared_from_this(), log = response->stream_log](
              const server::HttpResponse::BodyWriter& write) {
            *log = *AskRoute(self->host_, self->request_, &write)->stream_log;
          };
    return std::move(*response);
  }

private:
  server::HttpRequest request_;
  server::ScriptedText text_;
  GufoApiHost host_{};
};

/// Answers a Chat Completions request.
inline server::HttpResponse HandleOpenAiChat(
    server::HttpRequest request, server::TextGenerationBackend& backend) {
  request.path = "/v1/chat/completions";
  return std::make_shared<ChatRoute>(backend, std::move(request), std::nullopt)
      ->Answer();
}

inline server::HttpResponse AnswerDecoded(
    server::HttpRequest request, server::TextGenerationBackend& backend,
    const server::ChatRequest& chat, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool stream) {
  server::DecodedChatRequest decoded;
  decoded.chat = chat;
  decoded.max_tokens = max_tokens;
  decoded.sampling = sampling;
  decoded.stream = stream;
  return std::make_shared<ChatRoute>(backend, std::move(request),
                                     std::move(decoded))
      ->Answer();
}

/// Answers a decoded Responses request.
inline server::HttpResponse CreateOpenAiResponse(
    server::HttpRequest request, server::TextGenerationBackend& backend,
    const server::ChatRequest& chat, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool stream) {
  request.path = "/v1/responses";
  return AnswerDecoded(std::move(request), backend, chat, max_tokens, sampling,
                       stream);
}

/// Answers a decoded Messages request.
inline server::HttpResponse CreateAnthropicMessage(
    server::HttpRequest request, server::TextGenerationBackend& backend,
    const server::ChatRequest& chat, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool stream) {
  request.path = "/v1/messages";
  return AnswerDecoded(std::move(request), backend, chat, max_tokens, sampling,
                       stream);
}

}  // namespace gufo::test

#endif  // GUFO_TESTS_SERVING_API_CHAT_ROUTE_ANSWER_HPP_
