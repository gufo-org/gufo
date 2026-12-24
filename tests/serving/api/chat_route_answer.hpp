#ifndef GUFO_TESTS_SERVING_API_CHAT_ROUTE_ANSWER_HPP_
#define GUFO_TESTS_SERVING_API_CHAT_ROUTE_ANSWER_HPP_

#include <gufo/api.h>

#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "src/serving/api/generation_host.hpp"
#include "src/serving/api/text_runner_host.hpp"
#include "tests/serving/api/route_answer.hpp"

namespace gufo::test {

/// A chat route without a server. A streamed answer comes from two calls of
/// the route, for its headers and for its body; both use one generation.
class ChatRoute : public std::enable_shared_from_this<ChatRoute> {
public:
  ChatRoute(server::TextGenerationBackend& backend, server::HttpRequest request,
            std::optional<server::DecodedChatRequest> decoded)
      : request_(std::move(request)),
        decoded_(std::move(decoded)),
        context_{.backend = &backend,
                 .image_budget_bytes = request_.image_budget_bytes},
        inner_(server::TextHost(context_)) {
    CompleteHost(host_);
    host_.text = inner_;
    host_.text.context = this;
    host_.text.start_chat = &ChatRoute::Start;
    host_.text.release = &ChatRoute::Release;
  }
  ~ChatRoute() {
    // A stream that nobody read still has its generation.
    if (started_.generation != nullptr && !streamed_) {
      Forget(started_.generation);
      inner_.release(started_.generation);
    }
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
  static void Start(void* context, const GufoApiCaller* caller,
                    std::uint32_t api, GufoHttpSliceView body,
                    GufoApiCancel cancel, GufoApiStarted* started,
                    GufoApiTextEndedFn ended, void* out) {
    auto& self = *static_cast<ChatRoute*>(context);
    if (self.started_.generation != nullptr) {
      *started = self.started_;
      self.streamed_ = true;
      const GufoApiTextEnded ok{};
      return ended(out, &ok);
    }
    if (self.decoded_) {
      *started = server::StartGeneration(*self.context_.backend, *caller, api,
                                         *self.decoded_, cancel);
      const GufoApiTextEnded ok{};
      ended(out, &ok);
    } else {
      self.inner_.start_chat(&self.context_, caller, api, body, cancel, started,
                             ended, out);
    }
    if (started->generation == nullptr || !started->stream)
      return;
    self.started_ = *started;
    const std::scoped_lock lock(Mutex());
    Kept().insert(started->generation);
  }
  /// The first call leaves its generation to the second one.
  static void Release(GufoApiGeneration* generation) {
    if (Forget(generation))
      return;
    GufoApiTextRunner runner{};
    server::AddGenerationCalls(runner);
    runner.release(generation);
  }
  static bool Forget(GufoApiGeneration* generation) {
    const std::scoped_lock lock(Mutex());
    return Kept().erase(generation) != 0;
  }
  static std::mutex& Mutex() {
    static std::mutex mutex;
    return mutex;
  }
  static std::set<GufoApiGeneration*>& Kept() {
    static std::set<GufoApiGeneration*> kept;
    return kept;
  }

  server::HttpRequest request_;
  std::optional<server::DecodedChatRequest> decoded_;
  server::TextHostContext context_;
  GufoApiTextRunner inner_;
  GufoApiHost host_{};
  GufoApiStarted started_{};
  /// The second call has the generation, and its route releases it.
  bool streamed_{false};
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
