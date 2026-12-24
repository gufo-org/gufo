#include "src/serving/api/api_routes.hpp"

#include <gufo/api.h>
#include <gufo/http.h>
#include <gufo/http_server.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/serving/api/cache_events_host.hpp"
#include "src/serving/api/media_model.hpp"
#include "src/serving/api/model_facts_host.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/api/text_runner_host.hpp"
#include "src/serving/api/video_api.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/speech_runner.hpp"
#include "src/serving/audio/cpp/transcription_runner.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {
namespace {

std::atomic<int> shutdown_signal{0};
static_assert(std::atomic<int>::is_always_lock_free);

void RequestShutdown(int signal) noexcept {
  // A signal may arrive on any model/HTTP worker. Only a lock-free atomic
  // operation belongs here; socket shutdown and joins run in the accept loop.
  shutdown_signal.store(signal, std::memory_order_relaxed);
}

}  // namespace

bool ShutdownRequested() noexcept {
  return shutdown_signal.load(std::memory_order_relaxed) != 0;
}

namespace {

class ShutdownSignals {
public:
  ShutdownSignals() {
    // Reset before installation: a signal landing between the previous
    // guard's uninstall and this store must not be erased afterwards.
    shutdown_signal.store(0, std::memory_order_relaxed);
    guard_ = platform::ShutdownSignalGuard(&RequestShutdown);
  }

private:
  platform::ShutdownSignalGuard guard_;
};

// ---------------------------------------------------------------------------
// Request / response helpers
// ---------------------------------------------------------------------------

std::string ToLower(std::string_view s) {
  std::string out(s);
  for (auto& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool HasHeader(const HttpResponse& response, std::string_view name) {
  const std::string lowered = ToLower(name);
  return std::ranges::any_of(response.headers, [&](const auto& header) {
    return ToLower(header.first) == lowered;
  });
}

void TraceRequest(std::string_view request_id, std::string_view method,
                  std::string_view path, std::string_view body) {
  auto record = Trace::Record("request", request_id);
  record["method"] = std::string(method);
  record["path"] = std::string(path);
  record["body"] = Trace::Text(body);
  Trace::Write(record);
}

void TraceResponse(std::string_view request_id, int status,
                   std::string_view outcome, bool stream,
                   std::string_view body) {
  auto record = Trace::Record("response", request_id);
  record["status"] = status;
  record["outcome"] = std::string(outcome);
  record["stream"] = stream;
  record["body"] = Trace::Text(body);
  Trace::Write(record);
}

bool IsEventStream(const HttpResponse& response) {
  return std::ranges::any_of(response.headers, [](const auto& header) {
    return ToLower(header.first) == "content-type" &&
           ToLower(header.second).starts_with("text/event-stream");
  });
}

// As a preflight answers when it names no headers (router/src/wire.rs).
constexpr std::string_view kDefaultCorsAllowHeaders =
    "Content-Type, Authorization, Range";

std::vector<std::pair<std::string, std::string>> BuildResponseHeaders(
    const HttpResponse& resp) {
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(resp.headers.size() + 4);
  if (resp.status != 101 && !HasHeader(resp, "content-type")) {
    out.emplace_back("Content-Type", "application/json");
  }
  out.emplace_back("Access-Control-Allow-Origin", "*");
  out.emplace_back("Access-Control-Allow-Methods",
                   "GET, POST, DELETE, OPTIONS");
  if (!HasHeader(resp, "access-control-allow-headers")) {
    out.emplace_back("Access-Control-Allow-Headers",
                     std::string(kDefaultCorsAllowHeaders));
  }
  for (const auto& header : resp.headers) {
    out.push_back(header);
  }
  return out;
}

std::vector<GufoHttpHeaderView> ToHeaderViews(
    const std::vector<std::pair<std::string, std::string>>& headers) {
  std::vector<GufoHttpHeaderView> views;
  views.reserve(headers.size());
  for (const auto& [name, value] : headers) {
    views.push_back(GufoHttpHeaderView{
        .name = {reinterpret_cast<const std::uint8_t*>(name.data()),
                 name.size()},
        .value = {reinterpret_cast<const std::uint8_t*>(value.data()),
                  value.size()},
    });
  }
  return views;
}

// ---------------------------------------------------------------------------
// Response constructors
// ---------------------------------------------------------------------------

HttpResponse Err(int status, const char* reason, const char* message,
                 const char* type, const char* code) {
  json::Value e = json::Value::object();
  json::Value obj = json::Value::object();
  obj["message"] = message;
  obj["type"] = type;
  obj["code"] = code;
  e["error"] = std::move(obj);
  return {.status = status, .reason = reason, .body = e.dump()};
}

// Health, readiness and generation share one body once the device is lost:
// `status` matches the health/readiness shape and `error` the API error shape.
HttpResponse DeviceLost() {
  json::Value error = json::Value::object();
  error["message"] = kDeviceLostMessage;
  error["type"] = "server_error";
  error["code"] = "device_lost";
  json::Value body = json::Value::object();
  body["status"] = "device_lost";
  body["error"] = std::move(error);
  return {.status = 503, .reason = "Service Unavailable", .body = body.dump()};
}

// ---------------------------------------------------------------------------
// Endpoint handlers
// ---------------------------------------------------------------------------

}  // namespace

bool HasToken(std::string_view value, std::string_view token) {
  const int found = gufo_http_has_token(
      reinterpret_cast<const std::uint8_t*>(value.data()), value.size(),
      reinterpret_cast<const std::uint8_t*>(token.data()), token.size());
  if (found < 0)
    throw std::logic_error("Rust HTTP token check failed internally");
  return found != 0;
}

bool IsListenAddress(const std::string& host) {
  return gufo_http_is_listen_address(
             reinterpret_cast<const std::uint8_t*>(host.data()), host.size()) !=
         0;
}

// ---------------------------------------------------------------------------
// HttpRequest
// ---------------------------------------------------------------------------

std::string HttpRequest::query_param(const std::string& key) const {
  struct Found {
    std::string value;
    core::ffi::CallbackFailure failure;
  } found;
  const GufoHttpBytesFn keep = [](void* opaque, const std::uint8_t* data,
                                  std::size_t len) noexcept {
    auto& out = *static_cast<Found*>(opaque);
    out.failure.Guard(
        [&] { out.value.assign(reinterpret_cast<const char*>(data), len); });
  };
  const int status = gufo_http_query_param(
      reinterpret_cast<const std::uint8_t*>(query.data()), query.size(),
      reinterpret_cast<const std::uint8_t*>(key.data()), key.size(), keep,
      &found);
  found.failure.Rethrow();
  if (status < 0)
    throw std::logic_error("Rust query parser failed internally");
  return found.value;
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

HttpServer::HttpServer(
    std::string host, int port, std::shared_ptr<TextGenerationBackend> backend,
    std::shared_ptr<VideoJobService> video_jobs,
    std::shared_ptr<TtsService> tts, std::shared_ptr<AsrService> asr,
    HttpServerOptions options, std::shared_ptr<ImageService> images,
    std::shared_ptr<EmbeddingService> embeddings,
    std::shared_ptr<DecisionService> decisions,
    std::shared_ptr<RerankService> rerank, std::shared_ptr<MediaService> media)
    : host_(std::move(host)),
      port_(port),
      backend_(std::move(backend)),
      video_jobs_(std::move(video_jobs)),
      tts_(std::move(tts)),
      asr_(std::move(asr)),
      images_(std::move(images)),
      embeddings_(std::move(embeddings)),
      decisions_(std::move(decisions)),
      rerank_(std::move(rerank)),
      media_(std::move(media)),
      options_(std::move(options)),
      metrics_(MetricsEndpoint(backend_, embeddings_, asr_, rerank_)) {
  if (options_.max_request_body_bytes == 0 || options_.max_connections == 0) {
    throw std::invalid_argument("HTTP server limits must be positive");
  }
  if (backend_ != nullptr)
    text_host_ = std::make_unique<TextHostContext>(
        backend_.get(),
        RequestImageBudgetBytes(options_.max_request_body_bytes));
  // Experimental (--cache-events).
  if (auto log = cache::CheckpointEventLog::Active(); backend_ && log)
    cache_events_ =
        std::make_unique<CacheEvents>(std::move(log), options_.max_connections);
}

HttpServer::~HttpServer() {
  stop();
  gufo_http_server_free(server_);
  server_ = nullptr;
}

void HttpServer::add(const std::string& method, const std::string& path,
                     Handler handler) {
  routes_.emplace_back(std::make_pair(method, path), std::move(handler));
}

bool HttpServer::start(std::string* error) {
  if (server_ != nullptr || stopped_.load(std::memory_order_acquire)) {
    if (error != nullptr) {
      *error = "HTTP server has already been started or stopped";
    }
    return false;
  }
  const auto on_request = [](void* context, const GufoHttpRequestView* view,
                             GufoHttpResponder* responder) noexcept {
    auto* self = static_cast<HttpServer*>(context);
    if (self != nullptr && view != nullptr && responder != nullptr) {
      try {
        self->dispatch_request(*view, responder);
      } catch (const std::exception& e) {
        Logger::Error(
            "http", std::string("event=dispatch_exception reason=") + e.what());
      } catch (...) {
        Logger::Error("http", "event=dispatch_exception reason=unknown");
      }
    }
  };
  const auto on_error = [](void* context, const std::uint8_t* data,
                           std::size_t len) noexcept {
    if (context == nullptr)
      return;
    auto* out = static_cast<std::string*>(context);
    out->assign(reinterpret_cast<const char*>(data), len);
  };

  GufoHttpServerConfig config{};
  config.host = reinterpret_cast<const std::uint8_t*>(host_.data());
  config.host_len = host_.size();
  config.port = port_;
  config.max_request_body_bytes = options_.max_request_body_bytes;
  config.max_connections = options_.max_connections;
  config.sse_heartbeat_interval_ms =
      options_.sse_heartbeat_interval.count() > 0
          ? static_cast<std::uint64_t>(options_.sse_heartbeat_interval.count())
          : 0;
  config.keep_alive = options_.keep_alive ? 1 : 0;
  config.keep_alive_idle_timeout_ms =
      options_.keep_alive_idle_timeout.count() > 0
          ? static_cast<std::uint64_t>(options_.keep_alive_idle_timeout.count())
          : 0;
  config.max_requests_per_connection = options_.max_requests_per_connection;
  config.write_stall_timeout_ms =
      options_.write_stall_timeout.count() > 0
          ? static_cast<std::uint64_t>(options_.write_stall_timeout.count())
          : 0;

  std::string err_msg;
  const GufoApiHost host = ApiHost(on_request);
  server_ = gufo_api_server_start(&config, &host, on_error, &err_msg);
  if (server_ == nullptr) {
    if (error != nullptr) {
      *error = err_msg.empty() ? "failed to start HTTP server" : err_msg;
    }
    return false;
  }
  port_ = gufo_http_server_port(server_);
  return true;
}

void HttpServer::run(bool handle_signals) {
  std::optional<ShutdownSignals> signals;
  std::jthread signal_watcher;
  if (handle_signals) {
    signals.emplace();
    signal_watcher = std::jthread([this](std::stop_token stop_token) {
      while (!stop_token.stop_requested() &&
             !stopped_.load(std::memory_order_acquire)) {
        const int signal = shutdown_signal.load(std::memory_order_relaxed);
        if (signal != 0) {
          Logger::Info("server", "event=shutdown_requested signal=" +
                                     std::to_string(signal));
          stop();
          platform::NotifyShutdownHandled();
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  Logger::Info(
      "server",
      "event=listening monotonic_us=" +
          std::to_string(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now().time_since_epoch())
                  .count()) +
          " address=http://" +
          (host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]") +
          ":" + std::to_string(port_) +
          " max_connections=" + std::to_string(options_.max_connections) +
          " max_body_bytes=" + std::to_string(options_.max_request_body_bytes));
  if (server_ != nullptr) {
    (void)gufo_http_server_run(server_);
  }
  if (signal_watcher.joinable()) {
    signal_watcher.request_stop();
    signal_watcher.join();
  }
}

void HttpServer::stop() {
  const bool was_stopped = stopped_.exchange(true, std::memory_order_acq_rel);
  if (!was_stopped && server_ != nullptr) {
    gufo_http_server_stop(server_);
  }
}

HttpResponse HttpServer::handle_request(const HttpRequest& req) {
  if (IsVideoApiPath(req.path)) {
    if (video_jobs_ == nullptr || !video_jobs_->ready()) {
      return Err(503, "Service Unavailable",
                 "MiniMax H3 video service is not configured", "server_error",
                 "video_service_unavailable");
    }
    return HandleVideoApiRequest(req, *video_jobs_);
  }
  for (const auto& entry : routes_) {
    if (entry.first.first == req.method && entry.first.second == req.path) {
      if (req.method == "POST" && device_lost())
        return DeviceLost();
      return entry.second(req, *backend_);
    }
  }
  return Err(404, "Not Found", "no route for this path",
             "invalid_request_error", "not_found");
}

// The callbacks of the Rust routes. `context` is the server.
GufoApiHost HttpServer::ApiHost(GufoHttpHandlerFn handle) const {
  GufoApiHost host{};
  host.context = const_cast<HttpServer*>(this);
  host.device_lost_message = Slice(kDeviceLostMessage);
  host.handle = handle;
  host.device_lost = [](void* context) noexcept -> int {
    try {
      return static_cast<HttpServer*>(context)->device_lost() ? 1 : 0;
    } catch (...) {
      return 0;
    }
  };
  host.jobs = [](void* context, GufoApiJobs* jobs) noexcept {
    const auto& self = *static_cast<HttpServer*>(context);
    const auto add = [&](const auto& counts) {
      jobs->counted = true;
      jobs->queued += counts.queued;
      jobs->running += counts.running;
    };
    if (self.video_jobs_ != nullptr)
      add(self.video_jobs_->counts());
    if (self.media_ != nullptr)
      add(self.media_->job_counts());
  };
  host.ready = [](void* context, GufoHttpBytesSink model,
                  GufoHttpBytesSink error, void* out) noexcept -> int {
    const auto& self = *static_cast<const HttpServer*>(context);
    return Ask(error, out, [&] {
      const auto id = self.ready_model();
      if (id)
        Pass(model, out, *id);
      return id.has_value();
    });
  };
  host.models = [](void* context, GufoApiModelFn add, GufoHttpBytesSink error,
                   void* out) noexcept -> int {
    const auto& self = *static_cast<const HttpServer*>(context);
    return Ask(error, out, [&] {
      VisitModels(self.backend_.get(), self.video_jobs_.get(), self.tts_.get(),
                  self.asr_.get(), self.images_.get(), self.embeddings_.get(),
                  self.decisions_.get(), self.rerank_.get(), self.media_.get(),
                  [&](const GufoApiModel& model) { add(out, &model); });
      return true;
    });
  };
  if (backend_ != nullptr) {
    host.props = [](void* context, GufoApiPropsFn visit,
                    GufoHttpBytesSink error, void* out) noexcept -> int {
      const auto& self = *static_cast<const HttpServer*>(context);
      return Ask(error, out, [&] {
        VisitProps(*self.backend_,
                   [&](const GufoApiProps& props) { visit(out, &props); });
        return true;
      });
    };
    host.slots = [](void* context, GufoApiSlotFn visit, GufoHttpBytesSink error,
                    void* out) noexcept -> int {
      const auto& self = *static_cast<const HttpServer*>(context);
      return Ask(error, out, [&] {
        VisitSlots(*self.backend_,
                   [&](const GufoApiSlot& slot) { visit(out, &slot); });
        return true;
      });
    };
  }
  if (metrics_) {
    host.metrics = [](void* context, GufoHttpBytesSink text,
                      GufoHttpBytesSink error, void* out) noexcept -> int {
      const auto& self = *static_cast<const HttpServer*>(context);
      return Ask(error, out, [&] {
        Pass(text, out, self.metrics_());
        return true;
      });
    };
  }
  host.embedding_defaults = EmbeddingDefaults();
  if (embeddings_ != nullptr)
    host.embeddings = EmbeddingHost(*embeddings_);
  if (rerank_ != nullptr)
    host.rerank = RerankHost(*rerank_);
  if (decisions_ != nullptr)
    host.decisions = DecisionHost(*decisions_);
  if (text_host_)
    host.text = TextHost(*text_host_);
  if (images_)
    host.images = ImageHost(*images_);
  if (media_ != nullptr)
    host.media = MediaHost(*media_);
  if (asr_ != nullptr && asr_->ready()) {
    host.transcription = {.service = asr_->rust_service(),
                          .runner = TranscriptionRunner(*asr_)};
    host.sockets = SocketModelsHost(*asr_);
  }
  if (tts_ != nullptr && tts_->ready())
    host.speech = {.service = tts_->rust_service(),
                   .runner = SpeechRunner(*tts_)};
  host.log_enabled = [](void*, std::uint32_t level) noexcept -> int {
    return Logger::Enabled(static_cast<LogLevel>(level)) ? 1 : 0;
  };
  host.trace_enabled = [](void*) noexcept { return Trace::Enabled() ? 1 : 0; };
  // A record or a line that cannot be written is dropped; the request goes on.
  host.trace_request = [](void*, GufoHttpSliceView id, GufoHttpSliceView method,
                          GufoHttpSliceView path,
                          GufoHttpSliceView body) noexcept {
    try {
      TraceRequest(Text(id), Text(method), Text(path), Text(body));
    } catch (...) {
    }
  };
  host.trace_response = [](void*, GufoHttpSliceView id, int status,
                           GufoHttpSliceView outcome, bool stream,
                           GufoHttpSliceView body) noexcept {
    try {
      TraceResponse(Text(id), status, Text(outcome), stream, Text(body));
    } catch (...) {
    }
  };
  host.log = [](void*, std::uint32_t level, GufoHttpSliceView component,
                GufoHttpSliceView message) noexcept {
    try {
      Logger::Log(static_cast<LogLevel>(level), Text(component), Text(message));
    } catch (...) {
    }
  };
  host.log_request = [](void*, const GufoApiRequestLog* log) noexcept {
    try {
      Logger::LogRequest(Text(log->id), Text(log->method), Text(log->path),
                         log->status, log->duration_ms, Text(log->details),
                         Text(log->outcome), static_cast<LogLevel>(log->level));
    } catch (...) {
    }
  };
  if (cache_events_)
    host.cache_events = cache_events_->Table();
  host.voice_page = asr_ != nullptr && asr_->supports_voice();
  return host;
}

std::optional<std::string> HttpServer::ready_model() const {
  if (backend_ != nullptr && backend_->ready())
    return backend_->model_id();
  if (asr_ != nullptr && asr_->ready())
    return asr_->model_id();
  if (tts_ != nullptr && tts_->ready())
    return tts_->model_id();
  if (embeddings_ != nullptr && embeddings_->ready())
    return embeddings_->model_id();
  if (rerank_ != nullptr && rerank_->ready())
    return rerank_->model_id();
  if (media_ != nullptr && media_->ready())
    return media_->model_id();
  if (decisions_ != nullptr)
    return decisions_->model_id();
  if (images_ != nullptr)
    return images_->model_id();
  if (video_jobs_ != nullptr && video_jobs_->ready())
    return "minimax-h3";
  return std::nullopt;
}

bool HttpServer::device_lost() {
  const bool lost = (backend_ != nullptr && backend_->device_lost()) ||
                    (embeddings_ != nullptr && embeddings_->device_lost()) ||
                    (rerank_ != nullptr && rerank_->device_lost()) ||
                    (media_ != nullptr && media_->device_lost()) ||
                    (images_ != nullptr && images_->device_lost());
  if (!lost)
    return false;
  if (options_.on_device_lost &&
      !device_lost_reported_.exchange(true, std::memory_order_acq_rel)) {
    try {
      options_.on_device_lost();
    } catch (const std::exception& error) {
      Logger::Error("server", "event=device_lost_hook_failed reason=" +
                                  std::string(error.what()));
    }
  }
  return true;
}

void HttpServer::dispatch_request(const GufoHttpRequestView& view,
                                  GufoHttpResponder* responder) {
  const auto start_time = std::chrono::steady_clock::now();

  const auto view_str = [](GufoHttpSliceView slice) {
    return slice.data != nullptr && slice.len > 0
               ? std::string(reinterpret_cast<const char*>(slice.data),
                             slice.len)
               : std::string{};
  };

  HttpRequest req;
  req.method = view_str(view.method);
  req.path = view_str(view.path);
  req.query = view_str(view.query);
  req.body = view_str(view.body);
  req.headers.reserve(view.headers_len);
  for (std::size_t i = 0; i < view.headers_len; ++i) {
    req.headers.emplace_back(view_str(view.headers[i].name),
                             view_str(view.headers[i].value));
  }
  if (auto client = view_str(view.client_addr); !client.empty()) {
    req.client_id = std::move(client);
  }
  req.request_id = "r" + std::to_string(view.id);
  req.image_budget_bytes =
      RequestImageBudgetBytes(options_.max_request_body_bytes);
  bool response_started = false;
  int response_status = 0;

  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start_time)
        .count();
  };

  const auto send_buffered = [&](const HttpResponse& resp) {
    const auto headers = BuildResponseHeaders(resp);
    const auto header_views = ToHeaderViews(headers);
    return gufo_http_respond_buffered(
               responder, resp.status,
               header_views.empty() ? nullptr : header_views.data(),
               header_views.size(),
               reinterpret_cast<const std::uint8_t*>(resp.body.data()),
               resp.body.size()) != 0;
  };

  const Trace::RequestScope trace_scope(req.request_id);
  try {
    if (view.cancel != nullptr) {
      // Generation may retain a copy of the check after the handler returns.
      std::shared_ptr<const GufoHttpCancel> cancel(
          gufo_http_cancel_retain(view.cancel), gufo_http_cancel_release);
      if (!cancel)
        throw std::bad_alloc();
      req.is_cancelled = [cancel = std::move(cancel)] {
        return gufo_http_cancel_is_cancelled(cancel.get()) != 0;
      };
    }

    const bool log_request =
        req.method == "POST" || req.method == "DELETE" ||
        req.path == "/v1/models" || req.path.ends_with("/content") ||
        req.path == "/v1/realtime" || req.path == "/v1/audio/speech/stream";
    const LogLevel request_level =
        log_request ? LogLevel::kInfo : LogLevel::kDebug;
    if (Logger::Enabled(request_level)) {
      Logger::Log(request_level, "http",
                  "request=" + req.request_id + " event=received method=" +
                      req.method + " path=" + req.path +
                      " body_bytes=" + std::to_string(req.body.size()));
    }

    HttpResponse resp = handle_request(req);

    resp.headers.emplace_back("X-Request-ID", req.request_id);
    response_status = resp.status;
    bool connected = true;

    if (resp.websocket) {
      response_started = true;
      const auto headers = BuildResponseHeaders(resp);
      const auto header_views = ToHeaderViews(headers);
      // The session runs on this thread inside the call, within this
      // request's trace scope; the request is logged once it ends.
      struct WebSocketRun {
        std::function<void(WebSocket&)>* handler;
        std::exception_ptr failure;
      } run{&resp.websocket, nullptr};
      const auto ws_trampoline = [](void* ctx,
                                    GufoWsSession* session) noexcept {
        auto& run = *static_cast<WebSocketRun*>(ctx);
        try {
          WebSocket socket(session);
          (*run.handler)(socket);
        } catch (...) {
          run.failure = std::current_exception();
        }
      };
      connected = gufo_http_respond_websocket(
                      responder, resp.status,
                      header_views.empty() ? nullptr : header_views.data(),
                      header_views.size(), ws_trampoline, &run) != 0;
      if (run.failure)
        std::rethrow_exception(run.failure);
    } else if (resp.streaming_body) {
      const auto headers = BuildResponseHeaders(resp);
      const auto header_views = ToHeaderViews(headers);
      const bool is_sse = IsEventStream(resp);
      GufoHttpStream* stream = gufo_http_respond_stream_begin(
          responder, resp.status,
          header_views.empty() ? nullptr : header_views.data(),
          header_views.size(), is_sse ? 1 : 0,
          resp.defer_stream_headers ? 1 : 0, nullptr, nullptr);
      if (stream == nullptr) {
        connected = false;
      } else {
        if (!resp.defer_stream_headers) {
          response_started = true;
        }
        try {
          const auto send_body = [&](std::string_view chunk) {
            if (!connected)
              return false;
            response_started = true;
            connected =
                gufo_http_stream_write(
                    stream, reinterpret_cast<const std::uint8_t*>(chunk.data()),
                    chunk.size()) != 0;
            return connected;
          };
          resp.streaming_body(send_body);
        } catch (...) {
          if (!response_started) {
            gufo_http_stream_abort_deferred(stream, responder);
          } else {
            (void)gufo_http_stream_end(stream, 0);
          }
          throw;
        }
        (void)device_lost();
        const bool complete = !resp.stream_log ||
                              resp.stream_log->error_code.empty() ||
                              resp.stream_log->error_event_sent;
        connected =
            gufo_http_stream_end(stream, complete ? 1 : 0) != 0 && connected;
      }
    } else {
      (void)device_lost();
      response_started = true;
      connected = send_buffered(resp);
    }

    std::string outcome = connected ? "completed" : "disconnected";
    if (resp.stream_log) {
      resp.log_details = resp.stream_log->details;
      if (!resp.stream_log->error_code.empty()) {
        outcome = "stream_error";
        resp.log_details += " error_code=" + resp.stream_log->error_code;
      }
    }
    if (resp.status >= 400) {
      try {
        const auto body = json::parse(resp.body);
        if (const auto* error = body.find("error"))
          resp.log_details += " error_code=" + error->member_str("code");
      } catch (const std::exception&) {
      }
    }
    if (Logger::Enabled(request_level) || resp.status >= 400 || !connected) {
      Logger::LogRequest(req.request_id, req.method, req.path, resp.status,
                         elapsed_ms(), resp.log_details, outcome,
                         request_level);
    }
  } catch (const std::exception& e) {
    const auto duration_ms = elapsed_ms();
    const char* message = *e.what() ? e.what() : "generation failed";
    Logger::Error("http", "request=" + req.request_id +
                              " event=server_exception reason=" + message);
    HttpResponse resp = Err(500, "Internal Server Error", message,
                            "internal_error", "server_exception");
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    if (!response_started)
      (void)send_buffered(resp);
  } catch (...) {
    const auto duration_ms = elapsed_ms();
    HttpResponse resp =
        Err(500, "Internal Server Error", "unknown server error",
            "internal_error", "server_exception");
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    if (!response_started)
      (void)send_buffered(resp);
  }
  (void)device_lost();
}

}  // namespace gufo::server
