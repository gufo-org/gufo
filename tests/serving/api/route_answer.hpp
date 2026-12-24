#ifndef GUFO_TESTS_SERVING_API_ROUTE_ANSWER_HPP_
#define GUFO_TESTS_SERVING_API_ROUTE_ANSWER_HPP_

#include <gufo/api.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/speech_runner.hpp"
#include "src/serving/audio/cpp/transcription_runner.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/media/media_service/cpp/media_jobs.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"

namespace gufo::test {

inline std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image) {
  return core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                             static_cast<std::uint32_t>(image.height),
                             image.rgba);
}

/// The reason phrases that the recorded transcripts hold; the server sends its
/// own.
inline std::string Reason(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 499:
      return "Client Closed Request";
    case 503:
      return "Service Unavailable";
    default:
      return "Internal Server Error";
  }
}

/// One call of a route on a complete `host`. A stream runs when it has a
/// `write`.
inline std::optional<server::HttpResponse> AskRoute(
    const GufoApiHost& host, const server::HttpRequest& request,
    const server::HttpResponse::BodyWriter* write) {
  struct Out {
    const server::HttpResponse::BodyWriter* write;
    server::HttpResponse response;
    std::string error;
  } out{.write = write, .response = {}, .error = {}};
  const GufoApiCancel cancel{
      [](const void* context) noexcept -> int {
        const auto& cancelled =
            static_cast<const server::HttpRequest*>(context)->is_cancelled;
        return cancelled && cancelled() ? 1 : 0;
      },
      &request, nullptr, nullptr};
  std::vector<GufoHttpSliceView> headers;
  for (const auto& [name, value] : request.headers) {
    headers.push_back(server::Slice(name));
    headers.push_back(server::Slice(value));
  }
  const int answered = gufo_api_answer(
      &host, server::Slice(request.request_id), server::Slice(request.method),
      server::Slice(request.path), headers.data(), headers.size(),
      server::Slice(request.body), server::Slice(request.client_id), cancel,
      [](void* context, const GufoApiAnswer* answer) {
        auto& response = static_cast<Out*>(context)->response;
        response.status = answer->status;
        response.reason = Reason(answer->status);
        response.body = server::Text(answer->body);
        response.log_details = server::Text(answer->log_details);
        for (std::size_t i = 0; i + 1 < answer->headers_len; i += 2)
          response.headers.emplace_back(server::Text(answer->headers[i]),
                                        server::Text(answer->headers[i + 1]));
        if (!answer->streams)
          return;
        response.stream_log =
            std::make_shared<server::HttpResponse::StreamLog>();
        response.stream_log->details = std::move(response.log_details);
        response.stream_log->error_code = server::Text(answer->stream_error);
        response.stream_log->error_event_sent = answer->stream_error_sent;
      },
      write == nullptr
          ? nullptr
          : +[](void* context, GufoHttpSliceView piece) {
              return (*static_cast<Out*>(context)->write)(server::Text(piece));
            },
      [](void* context, const std::uint8_t* data, std::size_t len) {
        static_cast<Out*>(context)->error.assign(
            reinterpret_cast<const char*>(data), len);
      },
      &out);
  if (answered == 0)
    return std::nullopt;
  if (answered < 0)
    throw std::runtime_error(out.error);
  return std::move(out.response);
}

/// Gives `host` what a server adds to its services.
inline void CompleteHost(GufoApiHost& host) {
  host.handle = [](void*, const GufoHttpRequestView*, GufoHttpResponder*) {};
  host.device_lost = [](void*) { return 0; };
  host.jobs = [](void*, GufoApiJobs*) {};
  host.ready = [](void*, GufoHttpBytesSink, GufoHttpBytesSink, void*) {
    return 0;
  };
  host.models = [](void*, GufoApiModelFn, GufoHttpBytesSink, void*) {
    return 0;
  };
  host.log_enabled = [](void*, std::uint32_t) { return 0; };
  host.log = [](void*, std::uint32_t level, GufoHttpSliceView component,
                GufoHttpSliceView message) {
    server::Logger::Log(static_cast<server::LogLevel>(level),
                        server::Text(component), server::Text(message));
  };
  host.log_request = [](void*, const GufoApiRequestLog*) {};
  host.device_lost_message = server::Slice("");
  host.embedding_defaults = server::EmbeddingDefaults();
}

/// Answers `request` with a Rust route on `host`'s services, without a server;
/// nothing when no Rust route takes the path. Throws what a service threw,
/// with its message.
inline std::optional<server::HttpResponse> FindRouteAnswer(
    GufoApiHost host, const server::HttpRequest& request) {
  CompleteHost(host);
  auto response = AskRoute(host, request, nullptr);
  if (response && response->stream_log)
    response->streaming_body =
        [host, request, log = response->stream_log](
            const server::HttpResponse::BodyWriter& write) {
          *log = *AskRoute(host, request, &write)->stream_log;
        };
  return response;
}

inline server::HttpResponse RouteAnswer(const GufoApiHost& host,
                                        const server::HttpRequest& request) {
  auto response = FindRouteAnswer(host, request);
  if (!response)
    throw std::logic_error("no Rust route for " + request.path);
  return std::move(*response);
}

/// Whether a server with the model `member` routes `path` in Rust. The model
/// has no runner, so requests end before they need one.
inline bool HasRoute(GufoApiModelRunner GufoApiHost::* member,
                     std::string_view path) {
  const server::EmbeddingService unready({.model_root = "no-model"});
  GufoApiHost host{};
  (host.*member).service = unready.service();
  server::HttpRequest request;
  request.method = "POST";
  request.path = path;
  return FindRouteAnswer(host, request).has_value();
}

inline bool IsEmbeddingsApiPath(std::string_view path) {
  return HasRoute(&GufoApiHost::embeddings, path);
}

inline bool IsRerankApiPath(std::string_view path) {
  return HasRoute(&GufoApiHost::rerank, path);
}

inline server::HttpResponse HandleEmbeddingsApiRequest(
    const server::HttpRequest& request, server::EmbeddingService& service) {
  GufoApiHost host{};
  host.embeddings = server::EmbeddingHost(service);
  return RouteAnswer(host, request);
}

inline server::HttpResponse HandleRerankApiRequest(
    const server::HttpRequest& request, server::RerankService& service) {
  GufoApiHost host{};
  host.rerank = server::RerankHost(service);
  return RouteAnswer(host, request);
}

/// Speech and its voices.
inline server::HttpResponse HandleAudioAsrApiRequest(
    const server::HttpRequest& request, server::AsrService& service) {
  GufoApiHost host{};
  host.transcription = {.service = service.rust_service(),
                        .runner = server::TranscriptionRunner(service)};
  return RouteAnswer(host, request);
}

inline server::HttpResponse HandleAudioTtsApiRequest(
    const server::HttpRequest& request, server::TtsService& service) {
  GufoApiHost host{};
  host.speech = {.service = service.rust_service(),
                 .runner = server::SpeechRunner(service)};
  return RouteAnswer(host, request);
}

/// Every image route: OpenAI's and A1111's.
inline server::HttpResponse HandleImageRoute(const server::HttpRequest& request,
                                             server::ImageService& service) {
  GufoApiHost host{};
  host.images = server::ImageHost(service);
  return RouteAnswer(host, request);
}

/// `method` on the job `id` of `store`, whose kind must be "object", as the
/// clients of a model for 3D objects send it.
inline server::HttpResponse HandleJobRoute(const server::MediaJobStore& store,
                                           std::string_view method,
                                           std::string_view id) {
  GufoApiHost host{};
  // The routes of an existing job use the store alone.
  host.media.context = &host;
  host.media.jobs = store.jobs();
  host.media.capability = GUFO_API_OBJECT_GENERATION;
  server::HttpRequest request;
  request.method = method;
  request.path = "/v1/3d/generations/" + std::string(id);
  return RouteAnswer(host, request);
}

/// Whether an image server has a Rust route for `path`.
inline bool IsImagePath(std::string_view path, server::ImageService& service) {
  GufoApiHost host{};
  host.images = server::ImageHost(service);
  server::HttpRequest request;
  request.method = "HEAD";
  request.path = path;
  return FindRouteAnswer(host, request).has_value();
}

}  // namespace gufo::test

#endif  // GUFO_TESTS_SERVING_API_ROUTE_ANSWER_HPP_
