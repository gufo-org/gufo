#pragma once

// A server of every kind of model for the tests, and the values their
// requests and replies are kept in.
#include <gufo/api.h>

#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/serving/api/api_host.hpp"
#include "tests/support/api_server.hpp"
#include "tests/support/image_service.hpp"
#include "tests/support/media_service.hpp"
#include "tests/support/model_services.hpp"
#include "tests/support/text/scripted_text.hpp"
#include "tests/support/text/text_generation_backend.hpp"
#include "tests/support/video_jobs.hpp"

namespace gufo::server {

struct HttpRequest {
  std::string method;  // "GET" / "POST" / ...
  std::string path;    // "/v1/chat/completions" (no query)
  std::string query;   // raw query string (no leading '?')
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  TextGenerationBackend::CancellationCheck is_cancelled;
  std::string request_id{};
  /// Client address: the socket peer, or for a loopback peer the client a
  /// local proxy named in X-Forwarded-For (src/protocol/http_server).
  std::string client_id{"anonymous"};
  /// Encoded bytes all of this request's images may read; the server sets
  /// RequestImageBudgetBytes of its body limit.
  std::size_t image_budget_bytes{core::kMaxEncodedImageBytes};

  /// Case-insensitive request-header lookup, or "" if absent.
  std::string header(std::string_view name) const {
    const auto equal_case_insensitive = [](std::string_view lhs,
                                           std::string_view rhs) {
      if (lhs.size() != rhs.size()) {
        return false;
      }
      for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(lhs[index])) !=
            std::tolower(static_cast<unsigned char>(rhs[index]))) {
          return false;
        }
      }
      return true;
    };
    for (const auto& [header_name, value] : headers) {
      if (equal_case_insensitive(header_name, name)) {
        return value;
      }
    }
    return "";
  }
};

struct HttpResponse {
  using BodyWriter = std::function<bool(std::string_view)>;
  using StreamingBody = std::function<void(const BodyWriter&)>;

  int status = 200;
  std::string reason = "OK";
  std::string body{};
  std::vector<std::pair<std::string, std::string>> headers{};
  StreamingBody streaming_body{};
  std::string log_details{};
  struct StreamLog {
    std::string details;
    std::string error_code;
    /// A terminal error was successfully written in the stream's protocol.
    bool error_event_sent{false};
  };
  std::shared_ptr<StreamLog> stream_log{};
  /// Text streams commit headers when generation starts or has queued for a
  /// bounded time, so failures before that return a real 5xx while
  /// keepalives still cover prefill and queue waits.
  bool defer_stream_headers{false};
};

struct HttpServerOptions {
  std::size_t max_request_body_bytes{static_cast<std::size_t>(128) * 1024 *
                                     1024};
  std::size_t max_connections{16};
  std::chrono::milliseconds sse_heartbeat_interval{std::chrono::seconds(15)};
  /// Reuse HTTP/1.1 connections for sequential requests. The CLI enables it;
  /// embedders that assume one request per socket keep the old behavior.
  bool keep_alive{false};
  /// A reused connection waiting for its next request holds a worker slot for
  /// at most this long.
  std::chrono::milliseconds keep_alive_idle_timeout{std::chrono::seconds(5)};
  /// Bound the requests one connection may serve, so a pooled client rotates
  /// sockets and idle clients cannot pin a worker indefinitely.
  std::size_t max_requests_per_connection{100};
  /// How long a client may leave a response unread, once the socket buffers
  /// are full, before its connection closes; any progress restarts it. Zero
  /// keeps the transport's 120 s. Tests shorten it.
  std::chrono::milliseconds write_stall_timeout{0};
  /// Called once, on the listener or a request thread, when the text backend or
  /// the embedding service reports a lost device. Health, readiness and
  /// generation answer 503 `device_lost` from then on; the hook decides how the
  /// process exits.
  std::function<void()> on_device_lost{};
};

class HttpServer {
public:
  HttpServer(std::string host, int port,
             std::shared_ptr<TextGenerationBackend> backend,
             std::shared_ptr<VideoJobService> video = nullptr,
             std::shared_ptr<AudioService> tts = nullptr,
             std::shared_ptr<AudioService> asr = nullptr,
             HttpServerOptions options = {},
             std::shared_ptr<ImageService> images = nullptr,
             std::shared_ptr<EmbeddingService> embeddings = nullptr,
             std::shared_ptr<DecisionService> decisions = nullptr,
             std::shared_ptr<RerankService> rerank = nullptr,
             std::shared_ptr<MediaService> media = nullptr)
      : text_(std::move(backend)),
        embeddings_(std::move(embeddings)),
        decisions_(std::move(decisions)),
        rerank_(std::move(rerank)),
        media_(std::move(media)),
        images_(std::move(images)),
        video_(std::move(video)),
        routes_({.text = text_.get(),
                 .tts = std::move(tts),
                 .asr = std::move(asr),
                 .embeddings = HostOf<GufoApiModelRunner>(embeddings_),
                 .rerank = HostOf<GufoApiModelRunner>(rerank_),
                 .decisions = HostOf<GufoApiDecisionRunner>(decisions_),
                 .media = media_ ? media_->get() : nullptr,
                 .images = images_ ? images_->get() : nullptr,
                 .video = video_ ? video_->get() : nullptr},
                {.max_request_body_bytes = options.max_request_body_bytes,
                 .max_connections = options.max_connections},
                options.on_device_lost),
        server_(std::move(host), Config(port, options)) {}

  bool start(std::string* error) {
    return server_.start(routes_.Table(), error);
  }
  void run(bool handle_signals = false) { server_.run(handle_signals); }
  void stop() { server_.stop(); }
  [[nodiscard]] int port() const noexcept { return server_.port(); }

private:
  static GufoHttpServerConfig Config(int port,
                                     const HttpServerOptions& options) {
    const auto ms = [](std::chrono::milliseconds time) {
      return static_cast<std::uint64_t>(time.count());
    };
    GufoHttpServerConfig config{};
    config.port = port;
    config.max_request_body_bytes = options.max_request_body_bytes;
    config.max_connections = options.max_connections;
    config.sse_heartbeat_interval_ms = ms(options.sse_heartbeat_interval);
    config.keep_alive = options.keep_alive ? 1 : 0;
    config.keep_alive_idle_timeout_ms = ms(options.keep_alive_idle_timeout);
    config.max_requests_per_connection = options.max_requests_per_connection;
    config.write_stall_timeout_ms = ms(options.write_stall_timeout);
    return config;
  }

  template<class Host, class Service>
  static Host HostOf(const std::shared_ptr<Service>& service) {
    return service ? service->host() : Host{};
  }

  // The server stops before what its routes use goes.
  ScriptedText text_;
  std::shared_ptr<EmbeddingService> embeddings_;
  std::shared_ptr<DecisionService> decisions_;
  std::shared_ptr<RerankService> rerank_;
  std::shared_ptr<MediaService> media_;
  std::shared_ptr<ImageService> images_;
  std::shared_ptr<VideoJobService> video_;
  ApiHost routes_;
  ApiServer server_;
};

}  // namespace gufo::server
