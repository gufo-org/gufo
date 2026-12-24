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

// As a preflight answers when it names no headers (router/src/wire.rs).
constexpr std::string_view kDefaultCorsAllowHeaders =
    "Content-Type, Authorization, Range";

// ---------------------------------------------------------------------------
// Response constructors
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Endpoint handlers
// ---------------------------------------------------------------------------

}  // namespace

bool IsListenAddress(const std::string& host) {
  return gufo_http_is_listen_address(
             reinterpret_cast<const std::uint8_t*>(host.data()), host.size()) !=
         0;
}

// ---------------------------------------------------------------------------
// HttpRequest
// ---------------------------------------------------------------------------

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

bool HttpServer::start(std::string* error) {
  if (server_ != nullptr || stopped_.load(std::memory_order_acquire)) {
    if (error != nullptr) {
      *error = "HTTP server has already been started or stopped";
    }
    return false;
  }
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
  const GufoApiHost host = ApiHost();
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

namespace {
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

}  // namespace

// The callbacks of the Rust routes. `context` is the server.
GufoApiHost HttpServer::ApiHost() const {
  GufoApiHost host{};
  host.context = const_cast<HttpServer*>(this);
  host.device_lost_message = Slice(kDeviceLostMessage);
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
  if (video_jobs_ != nullptr && video_jobs_->ready())
    host.video = VideoHost(*video_jobs_);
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

}  // namespace gufo::server
