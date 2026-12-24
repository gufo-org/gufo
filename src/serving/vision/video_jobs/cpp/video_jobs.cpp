// The C++ side of the video job service (include/gufo/video_jobs.h): the
// MiniMax H3 provider and runner, and each job's prompt and parameters,
// which the Rust service holds as an opaque payload.
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

#include <gufo/video_jobs.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <random>
#include <span>
#include <utility>

#include "src/ext/video.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"

namespace gufo::server {
namespace {

std::optional<int> ResolveDurationFrames(std::string_view seconds) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_duration_frames) {
    return provider->resolve_duration_frames(seconds, nullptr);
  }
  return std::nullopt;
}

bool ValidateGenerationParameters(const ext::VideoParameters& parameters) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, nullptr);
  }
  return false;
}

std::string GenerationParametersJson(const ext::VideoParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->parameters_json) {
    return provider->parameters_json(parameters, seed, prompt_sha256);
  }
  return "{}";
}

std::string GenerationTelemetryJson(const ext::VideoTelemetry& telemetry) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->telemetry_json) {
    return provider->telemetry_json(telemetry);
  }
  return "{}";
}

void WipeString(std::string* value) noexcept {
  if (value == nullptr) {
    return;
  }
  volatile char* const data = value->data();
  for (std::size_t index = 0; index < value->size(); ++index) {
    data[index] = '\0';
  }
  value->clear();
}

std::string RandomVideoId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "video_";
  id.reserve(6 + bytes.size() * 2U);
  for (const unsigned char byte : bytes) {
    id.push_back(kHex[byte >> 4U]);
    id.push_back(kHex[byte & 0xFU]);
  }
  return id;
}

std::int64_t UnixNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

/// A job's prompt and parameters; the service releases it through Release().
struct Payload {
  VideoJobRequest request;
};

GufoVideoJobsBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

GufoVideoJobsBytes Bytes(std::span<const std::uint8_t> bytes) {
  return {bytes.data(), bytes.size()};
}

std::string_view Text(GufoVideoJobsBytes bytes) {
  return bytes.len == 0
             ? std::string_view()
             : std::string_view(reinterpret_cast<const char*>(bytes.data),
                                bytes.len);
}

// Paths cross as their encoded bytes: native on POSIX, UTF-8 on Windows.
std::filesystem::path PathOf(GufoVideoJobsBytes bytes) {
  const std::string_view text = Text(bytes);
  return std::filesystem::path(std::u8string(
      reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

std::string PathBytes(const std::filesystem::path& path) {
  const auto text = path.u8string();
  return {reinterpret_cast<const char*>(text.data()), text.size()};
}

void Write(GufoVideoJobsBytesFn write, void* context, std::string_view text) {
  write(context, reinterpret_cast<const std::uint8_t*>(text.data()),
        text.size());
}

// The exceptions of callbacks the service makes during a call into it; the
// call rethrows the first one once the service returned. Callbacks on the
// service's worker have none and swallow theirs.
thread_local core::ffi::CallbackFailure* call_failure = nullptr;

class CallScope {
public:
  CallScope() : previous_(call_failure) { call_failure = &failure_; }
  ~CallScope() { call_failure = previous_; }
  CallScope(const CallScope&) = delete;
  CallScope& operator=(const CallScope&) = delete;
  void Rethrow() const { failure_.Rethrow(); }

private:
  core::ffi::CallbackFailure failure_;
  core::ffi::CallbackFailure* previous_;
};

template<class T, class F>
T Guarded(T fallback, F&& call) noexcept {
  if (call_failure != nullptr) {
    return call_failure->Guard(fallback, std::forward<F>(call));
  }
  try {
    return std::forward<F>(call)();
  } catch (...) {
    return fallback;
  }
}

template<class F>
void Guarded(F&& call) noexcept {
  Guarded(false, [&] {
    std::forward<F>(call)();
    return true;
  });
}

void CopyText(void* context, const std::uint8_t* data,
              std::size_t len) noexcept {
  Guarded([&] {
    static_cast<std::string*>(context)->assign(
        reinterpret_cast<const char*>(data), len);
  });
}

VideoJobStatus StatusOf(GufoVideoJobStatus status) {
  switch (status) {
    case GUFO_VIDEO_JOB_QUEUED:
      return VideoJobStatus::kQueued;
    case GUFO_VIDEO_JOB_IN_PROGRESS:
      return VideoJobStatus::kInProgress;
    case GUFO_VIDEO_JOB_COMPLETED:
      return VideoJobStatus::kCompleted;
    case GUFO_VIDEO_JOB_FAILED:
      return VideoJobStatus::kFailed;
    case GUFO_VIDEO_JOB_CANCELLED:
      return VideoJobStatus::kCancelled;
  }
  return VideoJobStatus::kFailed;
}

void CopyJob(void* context, const GufoVideoJobSnapshot* job) noexcept {
  Guarded([&] {
    *static_cast<std::optional<VideoJobSnapshot>*>(context) = VideoJobSnapshot{
        .id = std::string(Text(job->id)),
        .status = StatusOf(job->status),
        .progress = job->progress,
        .created_at = job->created_at,
        .completed_at = job->completed_at,
        .expires_at = job->expires_at,
        .model = std::string(Text(job->model)),
        .size = std::string(Text(job->size)),
        .seconds = std::string(Text(job->seconds)),
        .output_format = std::string(Text(job->output_format)),
        .error_code = std::string(Text(job->error_code)),
        .error_message = std::string(Text(job->error_message)),
        .first_frame_sha256 = std::string(Text(job->first_frame_sha256)),
        .last_frame_sha256 = std::string(Text(job->last_frame_sha256)),
    };
  });
}

void CopyContent(void* context, GufoVideoJobsBytes path,
                 GufoVideoJobsBytes media_type, std::uint64_t bytes) noexcept {
  Guarded([&] {
    *static_cast<std::optional<VideoJobContent>*>(context) = VideoJobContent{
        .path = PathOf(path),
        .media_type = std::string(Text(media_type)),
        .bytes = bytes,
    };
  });
}

VideoJobResult ResultOf(GufoVideoJobResult result) {
  switch (result) {
    case GUFO_VIDEO_JOB_OK:
      return VideoJobResult::kOk;
    case GUFO_VIDEO_JOB_INVALID:
      return VideoJobResult::kInvalid;
    case GUFO_VIDEO_JOB_QUEUE_FULL:
      return VideoJobResult::kQueueFull;
    case GUFO_VIDEO_JOB_NOT_FOUND:
      return VideoJobResult::kNotFound;
    case GUFO_VIDEO_JOB_NOT_READY:
      return VideoJobResult::kNotReady;
    case GUFO_VIDEO_JOB_IO_ERROR:
    case GUFO_VIDEO_JOB_INTERNAL:
      break;
  }
  return VideoJobResult::kIoError;
}

std::string ErrorOf(GufoVideoJobResult result, std::string error) {
  if (result == GUFO_VIDEO_JOB_INTERNAL && error.empty()) {
    return "video job service failed";
  }
  return error;
}

}  // namespace

std::string_view ToString(VideoJobStatus status) noexcept {
  switch (status) {
    case VideoJobStatus::kQueued:
      return "queued";
    case VideoJobStatus::kInProgress:
      return "in_progress";
    case VideoJobStatus::kCompleted:
      return "completed";
    case VideoJobStatus::kFailed:
      return "failed";
    case VideoJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct VideoJobService::Impl {
  explicit Impl(VideoJobServiceOptions supplied);
  ~Impl() { gufo_video_jobs_free(jobs); }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  static Impl& Of(void* context) { return *static_cast<Impl*>(context); }

  static bool Now(void* context, std::int64_t* now) noexcept {
    return Guarded(false, [&] {
      *now = Of(context).options.now();
      return true;
    });
  }

  static bool NewId(void* context, GufoVideoJobsBytesFn write,
                    void* write_ctx) noexcept {
    return Guarded(false, [&] {
      Write(write, write_ctx, Of(context).options.id_factory());
      return true;
    });
  }

  static GufoVideoJobDuration DurationFrames(void* /*context*/,
                                             const std::uint8_t* seconds,
                                             std::size_t seconds_len,
                                             std::int32_t* frames) noexcept {
    return Guarded(GUFO_VIDEO_JOB_DURATION_FAILED, [&] {
      const auto resolved =
          ResolveDurationFrames(Text({.data = seconds, .len = seconds_len}));
      if (!resolved) {
        return GUFO_VIDEO_JOB_DURATION_UNKNOWN;
      }
      *frames = *resolved;
      return GUFO_VIDEO_JOB_DURATION_KNOWN;
    });
  }

  static bool ParametersJson(void* /*context*/, void* opaque,
                             GufoVideoJobsBytesFn write,
                             void* write_ctx) noexcept {
    return Guarded(false, [&] {
      const VideoJobRequest& request = static_cast<Payload*>(opaque)->request;
      const std::string prompt_hash =
          crypto::Sha256Hex(std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(request.prompt.data()),
              request.prompt.size()));
      Write(write, write_ctx,
            GenerationParametersJson(request.parameters, request.seed,
                                     prompt_hash));
      return true;
    });
  }

  static void Progress(std::string_view phase, int completed, int total,
                       void* opaque) {
    const auto* generation = static_cast<const GufoVideoJobGeneration*>(opaque);
    generation->progress(generation->job,
                         reinterpret_cast<const std::uint8_t*>(phase.data()),
                         phase.size(), completed, total);
  }

  static bool Generate(void* context, void* opaque,
                       const GufoVideoJobGeneration* generation,
                       GufoVideoJobsBytesFn telemetry_write,
                       void* telemetry_ctx, GufoVideoJobsBytesFn set_error,
                       void* error_ctx) noexcept {
    return Guarded(false, [&] {
      Impl& impl = Of(context);
      VideoJobRequest& job = static_cast<Payload*>(opaque)->request;
      ext::VideoRequest request{
          .model_root = impl.options.model_root,
          .source_manifest = impl.options.source_manifest,
          .output_path = PathOf(generation->output_path),
          .frames_directory = PathOf(generation->frames_directory),
          .latents_directory = {},
          .prompt = std::move(job.prompt),
          .seed = job.seed,
          .parameters = job.parameters,
          .first_frame_path = PathOf(generation->first_frame_path),
          .last_frame_path = PathOf(generation->last_frame_path),
      };
      WipeString(&job.prompt);
      ext::VideoTelemetry telemetry;
      std::string error;
      bool success = false;
      try {
        // The runner may keep a copy of the check.
        const LentCheck lent(
            [generation] { return generation->cancelled(generation->job); });
        success =
            impl.options.runner(request, lent.get(), Progress,
                                const_cast<GufoVideoJobGeneration*>(generation),
                                &telemetry, &error);
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "video generation backend failed unexpectedly";
      }
      WipeString(&request.prompt);
      if (success) {
        // Telemetry that cannot be made is not written: the service then
        // fails the job as if it could not store it, and the log says why.
        try {
          Write(telemetry_write, telemetry_ctx,
                GenerationTelemetryJson(telemetry));
        } catch (const std::exception& exception) {
          Logger::Error("video", std::string("event=telemetry_failed detail=") +
                                     exception.what());
        } catch (...) {
          Logger::Error("video", "event=telemetry_failed");
        }
      } else {
        Write(set_error, error_ctx, error);
      }
      return success;
    });
  }

  static void Release(void* /*context*/, void* opaque) noexcept {
    auto* payload = static_cast<Payload*>(opaque);
    if (payload != nullptr) {
      WipeString(&payload->request.prompt);
      delete payload;
    }
  }

  static void Log(void* /*context*/, GufoVideoJobLogLevel level,
                  const std::uint8_t* text, std::size_t len,
                  bool memory) noexcept {
    Guarded([&] {
      const LogLevel logger_level = level == GUFO_VIDEO_JOB_LOG_ERROR
                                        ? LogLevel::kError
                                        : LogLevel::kInfo;
      if (!Logger::Enabled(logger_level)) {
        return;
      }
      std::string message(reinterpret_cast<const char*>(text), len);
      if (memory) {
        message += " " + Logger::MemoryStatus();
      }
      Logger::Log(logger_level, "video", message);
    });
  }

  VideoJobServiceOptions options;
  std::string initialization_error;
  GufoVideoJobs* jobs{nullptr};
};

VideoJobService::Impl::Impl(VideoJobServiceOptions supplied)
    : options(std::move(supplied)) {
  if (!options.id_factory) {
    options.id_factory = RandomVideoId;
  }
  if (!options.now) {
    options.now = UnixNow;
  }
  if (!options.runner) {
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    if (provider && provider->create) {
      std::string create_err;
      auto video_runner =
          provider->create(options.model_root.string(), &create_err);
      if (video_runner) {
        std::shared_ptr<ext::VideoRunner> shared_runner =
            std::move(video_runner);
        options.runner = [shared_runner](
                             const ext::VideoRequest& req,
                             const ext::CancellationCheck& check,
                             ext::VideoProgress progress, void* progress_opaque,
                             ext::VideoTelemetry* telem, std::string* err) {
          return shared_runner->Generate(req, check, progress, progress_opaque,
                                         telem, err);
        };
      }
    }
  }
  if (options.model_root.empty() || options.source_manifest.empty() ||
      options.storage_root.empty() || options.queue_capacity == 0 ||
      options.artifact_ttl <= std::chrono::seconds::zero()) {
    initialization_error = "invalid MiniMax H3 video job configuration";
    return;
  }
#if !defined(ENGINE_ENABLE_HIP)
  if (options.validate_model_inventory) {
    initialization_error =
        "MiniMax H3 video serving requires a ROCm HIP-enabled build; no CPU "
        "inference fallback is provided";
    return;
  }
#endif
  if (options.validate_model_inventory) {
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    std::string resolve_error;
    if (provider == nullptr ||
        (provider->resolve &&
         !provider->resolve(options.model_root.string(),
                            options.source_manifest.string(),
                            &resolve_error))) {
      initialization_error = resolve_error.empty()
                                 ? "MiniMax H3 model not resolved"
                                 : std::move(resolve_error);
      return;
    }
  }
  const GufoVideoJobsHost host{
      .context = this,
      .now = Now,
      .new_id = NewId,
      .duration_frames = DurationFrames,
      .parameters_json = ParametersJson,
      .generate = Generate,
      .release = Release,
      .log = Log,
  };
  const std::string storage_root = PathBytes(options.storage_root);
  const GufoVideoJobsOptions service_options{
      .storage_root = Bytes(storage_root),
      .queue_capacity = options.queue_capacity,
      .artifact_ttl_seconds =
          static_cast<std::int64_t>(options.artifact_ttl.count()),
  };
  std::string error;
  const CallScope scope;
  jobs = gufo_video_jobs_new(&service_options, &host, CopyText, &error);
  try {
    scope.Rethrow();
  } catch (...) {
    gufo_video_jobs_free(jobs);
    jobs = nullptr;
    throw;
  }
  if (jobs == nullptr) {
    initialization_error =
        error.empty() ? "video job service failed to start" : std::move(error);
  }
}

VideoJobService::VideoJobService(VideoJobServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

VideoJobService::~VideoJobService() = default;

bool VideoJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->jobs != nullptr;
}

VideoJobCounts VideoJobService::counts() const noexcept {
  VideoJobCounts counts;
  if (ready())
    (void)gufo_video_jobs_counts(impl_->jobs, &counts.queued, &counts.running);
  return counts;
}

std::string VideoJobService::initialization_error() const {
  return impl_ == nullptr ? "video job service is unavailable"
                          : impl_->initialization_error;
}

bool VideoJobService::serves_model(std::string_view name) const {
  return gufo_video_jobs_known_model(
             reinterpret_cast<const std::uint8_t*>(name.data()), name.size()) ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   std::string(name)) != impl_->options.model_aliases.end();
}

std::string VideoJobService::normalize_model(std::string_view name) const {
  if (gufo_video_jobs_known_model(
          reinterpret_cast<const std::uint8_t*>(name.data()), name.size()))
    return std::string(name);
  return serves_model(name) ? "minimax-h3" : std::string(name);
}

const std::vector<std::string>& VideoJobService::model_aliases() const {
  return impl_->options.model_aliases;
}

VideoJobCreateResult VideoJobService::Create(const VideoJobRequest& request) {
  if (!ready()) {
    return {.result = VideoJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  const CallScope scope;
  const bool accepted = !request.prompt.empty() &&
                        request.prompt.find('\0') == std::string::npos &&
                        ValidateGenerationParameters(request.parameters);
  // The service owns it from the call on, and releases it. The keyframe
  // bytes are staged during the call and not kept.
  auto* payload = new Payload{VideoJobRequest{
      .model = request.model,
      .prompt = request.prompt,
      .size = request.size,
      .seconds = request.seconds,
      .output_format = request.output_format,
      .parameters = request.parameters,
      .seed = request.seed,
      .first_frame_bytes = {},
      .last_frame_bytes = {},
  }};
  const VideoJobRequest& owned = payload->request;
  const ext::VideoParameters& parameters = owned.parameters;
  const GufoVideoJobRequest c_request{
      .model = Bytes(owned.model),
      .size = Bytes(owned.size),
      .seconds = Bytes(owned.seconds),
      .output_format = Bytes(owned.output_format),
      .parameters =
          {
              .preset = Bytes(parameters.preset),
              .frames = parameters.frames,
              .evaluations = parameters.evaluations,
              .internal_width = parameters.internal_width,
              .internal_height = parameters.internal_height,
              .output_width = parameters.output_width,
              .output_height = parameters.output_height,
              .mux = parameters.mux,
              .decode_audio = parameters.decode_audio,
              .selected_frames = parameters.selected_frames.size(),
              .first_selected_frame = parameters.selected_frames.empty()
                                          ? 0
                                          : parameters.selected_frames.front(),
          },
      .seed = owned.seed,
      .first_frame = Bytes(request.first_frame_bytes),
      .last_frame = Bytes(request.last_frame_bytes),
      .accepted = accepted,
      .payload = payload,
  };
  std::optional<VideoJobSnapshot> job;
  std::string error;
  const GufoVideoJobResult result = gufo_video_jobs_create(
      impl_->jobs, &c_request, CopyJob, &job, CopyText, &error);
  scope.Rethrow();
  if (result != GUFO_VIDEO_JOB_OK) {
    job.reset();
  }
  return {.result = ResultOf(result),
          .job = std::move(job),
          .error = ErrorOf(result, std::move(error))};
}

VideoJobLookupResult VideoJobService::Get(std::string_view id) {
  if (!ready()) {
    // A service that did not start has no jobs.
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  std::optional<VideoJobSnapshot> job;
  std::string error;
  const CallScope scope;
  const GufoVideoJobResult result = gufo_video_jobs_get(
      impl_->jobs, reinterpret_cast<const std::uint8_t*>(id.data()), id.size(),
      CopyJob, &job, CopyText, &error);
  scope.Rethrow();
  if (result != GUFO_VIDEO_JOB_OK) {
    job.reset();
  }
  return {.result = ResultOf(result),
          .job = std::move(job),
          .error = ErrorOf(result, std::move(error))};
}

VideoJobContentResult VideoJobService::Content(std::string_view id) {
  if (!ready()) {
    // A service that did not start has no jobs.
    return {.result = VideoJobResult::kNotFound,
            .content = std::nullopt,
            .error = "video job not found"};
  }
  std::optional<VideoJobContent> content;
  std::string error;
  const CallScope scope;
  const GufoVideoJobResult result = gufo_video_jobs_content(
      impl_->jobs, reinterpret_cast<const std::uint8_t*>(id.data()), id.size(),
      CopyContent, &content, CopyText, &error);
  scope.Rethrow();
  if (result != GUFO_VIDEO_JOB_OK) {
    content.reset();
  }
  return {.result = ResultOf(result),
          .content = std::move(content),
          .error = ErrorOf(result, std::move(error))};
}

VideoJobLookupResult VideoJobService::Delete(std::string_view id) {
  if (!ready()) {
    // A service that did not start has no jobs.
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  std::optional<VideoJobSnapshot> job;
  std::string error;
  const CallScope scope;
  const GufoVideoJobResult result = gufo_video_jobs_delete(
      impl_->jobs, reinterpret_cast<const std::uint8_t*>(id.data()), id.size(),
      CopyJob, &job, CopyText, &error);
  scope.Rethrow();
  if (result != GUFO_VIDEO_JOB_OK) {
    job.reset();
  }
  return {.result = ResultOf(result),
          .job = std::move(job),
          .error = ErrorOf(result, std::move(error))};
}

}  // namespace gufo::server
