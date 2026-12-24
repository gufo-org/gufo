#include "src/serving/api/api_host.hpp"

#include <gufo/api.h>

#include <cstdint>
#include <exception>
#include <string_view>
#include <utility>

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
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {

ApiHost::ApiHost(ServedModels models, const ApiLimits& limits,
                 std::function<void()> on_device_lost)
    : models_(std::move(models)),
      on_device_lost_(std::move(on_device_lost)),
      metrics_(MetricsEndpoint(models_.backend, models_.embeddings, models_.asr,
                               models_.rerank)) {
  if (models_.backend != nullptr)
    text_host_ = std::make_unique<TextHostContext>(
        models_.backend.get(),
        RequestImageBudgetBytes(limits.max_request_body_bytes));
  // Experimental (--cache-events).
  if (auto log = cache::CheckpointEventLog::Active(); models_.backend && log)
    cache_events_ =
        std::make_unique<CacheEvents>(std::move(log), limits.max_connections);
}

ApiHost::~ApiHost() = default;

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

// The callbacks of the Rust routes. `context` is the host.
GufoApiHost ApiHost::Table() const {
  GufoApiHost host{};
  host.context = const_cast<ApiHost*>(this);
  host.device_lost_message = Slice(kDeviceLostMessage);
  host.device_lost = [](void* context) noexcept -> int {
    try {
      return static_cast<ApiHost*>(context)->device_lost() ? 1 : 0;
    } catch (...) {
      return 0;
    }
  };
  host.jobs = [](void* context, GufoApiJobs* jobs) noexcept {
    const auto& self = *static_cast<ApiHost*>(context);
    const auto add = [&](const auto& counts) {
      jobs->counted = true;
      jobs->queued += counts.queued;
      jobs->running += counts.running;
    };
    if (self.models_.video_jobs != nullptr)
      add(self.models_.video_jobs->counts());
    if (self.models_.media != nullptr)
      add(self.models_.media->job_counts());
  };
  host.ready = [](void* context, GufoHttpBytesSink model,
                  GufoHttpBytesSink error, void* out) noexcept -> int {
    const auto& self = *static_cast<const ApiHost*>(context);
    return Ask(error, out, [&] {
      const auto id = self.ready_model();
      if (id)
        Pass(model, out, *id);
      return id.has_value();
    });
  };
  host.models = [](void* context, GufoApiModelFn add, GufoHttpBytesSink error,
                   void* out) noexcept -> int {
    const auto& self = *static_cast<const ApiHost*>(context);
    return Ask(error, out, [&] {
      VisitModels(self.models_.backend.get(), self.models_.video_jobs.get(),
                  self.models_.tts.get(), self.models_.asr.get(),
                  self.models_.images.get(), self.models_.embeddings.get(),
                  self.models_.decisions.get(), self.models_.rerank.get(),
                  self.models_.media.get(),
                  [&](const GufoApiModel& model) { add(out, &model); });
      return true;
    });
  };
  if (models_.backend != nullptr) {
    host.props = [](void* context, GufoApiPropsFn visit,
                    GufoHttpBytesSink error, void* out) noexcept -> int {
      const auto& self = *static_cast<const ApiHost*>(context);
      return Ask(error, out, [&] {
        VisitProps(*self.models_.backend,
                   [&](const GufoApiProps& props) { visit(out, &props); });
        return true;
      });
    };
    host.slots = [](void* context, GufoApiSlotFn visit, GufoHttpBytesSink error,
                    void* out) noexcept -> int {
      const auto& self = *static_cast<const ApiHost*>(context);
      return Ask(error, out, [&] {
        VisitSlots(*self.models_.backend,
                   [&](const GufoApiSlot& slot) { visit(out, &slot); });
        return true;
      });
    };
  }
  if (metrics_) {
    host.metrics = [](void* context, GufoHttpBytesSink text,
                      GufoHttpBytesSink error, void* out) noexcept -> int {
      const auto& self = *static_cast<const ApiHost*>(context);
      return Ask(error, out, [&] {
        Pass(text, out, self.metrics_());
        return true;
      });
    };
  }
  host.embedding_defaults = EmbeddingDefaults();
  if (models_.embeddings != nullptr)
    host.embeddings = EmbeddingHost(*models_.embeddings);
  if (models_.rerank != nullptr)
    host.rerank = RerankHost(*models_.rerank);
  if (models_.decisions != nullptr)
    host.decisions = DecisionHost(*models_.decisions);
  if (text_host_)
    host.text = TextHost(*text_host_);
  if (models_.images)
    host.images = ImageHost(*models_.images);
  if (models_.media != nullptr)
    host.media = MediaHost(*models_.media);
  if (models_.video_jobs != nullptr && models_.video_jobs->ready())
    host.video = VideoHost(*models_.video_jobs);
  if (models_.asr != nullptr && models_.asr->ready()) {
    host.transcription = {.service = models_.asr->rust_service(),
                          .runner = TranscriptionRunner(*models_.asr)};
    host.sockets = SocketModelsHost(*models_.asr);
  }
  if (models_.tts != nullptr && models_.tts->ready())
    host.speech = {.service = models_.tts->rust_service(),
                   .runner = SpeechRunner(*models_.tts)};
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
  host.voice_page = models_.asr != nullptr && models_.asr->supports_voice();
  return host;
}

std::optional<std::string> ApiHost::ready_model() const {
  if (models_.backend != nullptr && models_.backend->ready())
    return models_.backend->model_id();
  if (models_.asr != nullptr && models_.asr->ready())
    return models_.asr->model_id();
  if (models_.tts != nullptr && models_.tts->ready())
    return models_.tts->model_id();
  if (models_.embeddings != nullptr && models_.embeddings->ready())
    return models_.embeddings->model_id();
  if (models_.rerank != nullptr && models_.rerank->ready())
    return models_.rerank->model_id();
  if (models_.media != nullptr && models_.media->ready())
    return models_.media->model_id();
  if (models_.decisions != nullptr)
    return models_.decisions->model_id();
  if (models_.images != nullptr)
    return models_.images->model_id();
  if (models_.video_jobs != nullptr && models_.video_jobs->ready())
    return "minimax-h3";
  return std::nullopt;
}

bool ApiHost::device_lost() {
  const bool lost =
      (models_.backend != nullptr && models_.backend->device_lost()) ||
      (models_.embeddings != nullptr && models_.embeddings->device_lost()) ||
      (models_.rerank != nullptr && models_.rerank->device_lost()) ||
      (models_.media != nullptr && models_.media->device_lost()) ||
      (models_.images != nullptr && models_.images->device_lost());
  if (!lost)
    return false;
  if (on_device_lost_ &&
      !device_lost_reported_.exchange(true, std::memory_order_acq_rel)) {
    try {
      on_device_lost_();
    } catch (const std::exception& error) {
      Logger::Error("server", "event=device_lost_hook_failed reason=" +
                                  std::string(error.what()));
    }
  }
  return true;
}

}  // namespace gufo::server
