#ifndef GUFO_SERVER_HTTP_SERVER_HPP_
#define GUFO_SERVER_HTTP_SERVER_HPP_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/text_generation_backend.hpp"

struct GufoApiHost;
struct GufoHttpServer;
struct GufoHttpRequestView;
struct GufoHttpResponder;
struct GufoLoadingResponder;

namespace gufo::server {

class VideoJobService;
class TtsService;
class AsrService;
class ImageService;
class EmbeddingService;
class DecisionService;
class RerankService;
class MediaService;
class WebSocket;

/// Whether a comma-separated header value lists the lowercase token.
bool HasToken(std::string_view value, std::string_view token);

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

  /// URL-decoded value of a query param, or "" if absent.
  std::string query_param(const std::string& key) const;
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
  std::function<void(WebSocket&)> websocket{};
  /// Text streams commit headers when generation starts or has queued for a
  /// bounded time, so failures before that return a real 5xx while
  /// keepalives still cover prefill and queue waits.
  bool defer_stream_headers{false};
};

using Handler =
    std::function<HttpResponse(const HttpRequest&, TextGenerationBackend&)>;

/// Encoded bytes all images of one request may read under a request body
/// limit of `max_body_bytes`: what the body can carry as base64, and at least
/// core::kMaxEncodedImageBytes, which also bounds each image.
[[nodiscard]] constexpr std::size_t RequestImageBudgetBytes(
    std::size_t max_body_bytes) noexcept {
  return std::max(core::kMaxEncodedImageBytes, max_body_bytes / 4 * 3);
}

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

/// True for a numeric IPv4 or IPv6 literal `HttpServer` can bind. Host names
/// are not resolved; IPv6 link-local literals may carry a `%<interface>` scope.
bool IsListenAddress(const std::string& host);

/// True once SIGINT or SIGTERM asked a running `HttpServer` (with
/// `handle_signals`) to stop: its graceful shutdown has started.
[[nodiscard]] bool ShutdownRequested() noexcept;

class CacheEvents;
struct TextHostContext;

/// Minimal bounded HTTP/1.1 server for trusted-LAN model serving.
class HttpServer {
public:
  HttpServer(std::string host, int port,
             std::shared_ptr<TextGenerationBackend> backend,
             std::shared_ptr<VideoJobService> video_jobs = nullptr,
             std::shared_ptr<TtsService> tts = nullptr,
             std::shared_ptr<AsrService> asr = nullptr,
             HttpServerOptions options = {},
             std::shared_ptr<ImageService> images = nullptr,
             std::shared_ptr<EmbeddingService> embeddings = nullptr,
             std::shared_ptr<DecisionService> decisions = nullptr,
             std::shared_ptr<RerankService> rerank = nullptr,
             std::shared_ptr<MediaService> media = nullptr);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  HttpServer(HttpServer&&) = delete;
  HttpServer& operator=(HttpServer&&) = delete;

  void add(const std::string& method, const std::string& path, Handler handler);

  /// Bind + listen. Returns false and sets *error on failure.
  bool start(std::string* error);

  /// Blocking accept loop. The CLI handles SIGINT/SIGTERM; embedded callers
  /// retain their own process signal handlers and call stop() explicitly.
  void run(bool handle_signals = false);

  void stop();

  [[nodiscard]] int port() const noexcept { return port_; }

private:
  HttpResponse handle_request(const HttpRequest& req);
  /// The callbacks of the Rust routes (router/include/gufo/api.h); `handle`
  /// answers every other request.
  GufoApiHost ApiHost(void (*handle)(void* context,
                                     const GufoHttpRequestView* request,
                                     GufoHttpResponder* responder)) const;
  /// The ID of a model that can serve now, if any.
  std::optional<std::string> ready_model() const;
  bool device_lost();
  void dispatch_request(const GufoHttpRequestView& view,
                        GufoHttpResponder* responder);

  std::string host_;
  int port_;
  std::shared_ptr<TextGenerationBackend> backend_;
  std::shared_ptr<VideoJobService> video_jobs_;
  std::shared_ptr<TtsService> tts_;
  std::shared_ptr<AsrService> asr_;
  std::shared_ptr<ImageService> images_;
  std::shared_ptr<EmbeddingService> embeddings_;
  std::shared_ptr<DecisionService> decisions_;
  std::shared_ptr<RerankService> rerank_;
  std::shared_ptr<MediaService> media_;
  HttpServerOptions options_;
  /// What the Rust text routes call; set with a text model.
  std::unique_ptr<TextHostContext> text_host_;
  /// Set with --cache-events.
  std::unique_ptr<CacheEvents> cache_events_;
  std::function<std::string()> metrics_;
  GufoHttpServer* server_ = nullptr;
  std::atomic<bool> stopped_{false};
  std::atomic<bool> device_lost_reported_{false};
  std::vector<std::pair<std::pair<std::string, std::string>, Handler>> routes_;
};

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  // Older backends may only report prompt/cache totals. Infer their completed
  // uncached prompt, but never infer work for a partially cancelled request.
  const auto prompt_tokens =
      result.prefill_tokens > 0 || result.cancelled
          ? result.prefill_tokens
          : result.prompt_tokens -
                std::min(result.prompt_tokens, result.cached_prompt_tokens);
  Metrics().prompt_tokens.Add(prompt_tokens);
  Metrics().gen_tokens.Add(result.completion_tokens);
  RecordDraftMetrics(result.draft_rounds, result.draft_tokens,
                     result.draft_accepted_tokens, result.lookup_tokens,
                     result.lookup_accepted_tokens);
  RecordRequestMetrics(result);
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_HTTP_SERVER_HPP_
