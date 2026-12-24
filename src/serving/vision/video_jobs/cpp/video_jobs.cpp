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
#include "src/ext/video_parameters/cpp/video_parameters.hpp"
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
  std::string prompt;
  ext::VideoParameters parameters;
  std::uint64_t seed{0};
};

GufoVideoJobsBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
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

// The exceptions of callbacks while a service starts; the constructor
// rethrows the first one. Callbacks from the routes and the service's worker
// have no such place and swallow theirs.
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

}  // namespace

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
      const auto& request = *static_cast<Payload*>(opaque);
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
      auto& job = *static_cast<Payload*>(opaque);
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
      WipeString(&payload->prompt);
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

bool VideoJobService::serves_model(std::string_view name) const noexcept {
  return gufo_video_jobs_known_model(
             reinterpret_cast<const std::uint8_t*>(name.data()), name.size()) ||
         std::ranges::find(impl_->options.model_aliases, name) !=
             impl_->options.model_aliases.end();
}

const std::vector<std::string>& VideoJobService::model_aliases() const {
  return impl_->options.model_aliases;
}

const GufoVideoJobs* VideoJobService::rust_service() const noexcept {
  return impl_ == nullptr ? nullptr : impl_->jobs;
}

void* VideoJobService::MakePayload(std::string_view prompt,
                                   ext::VideoParameters parameters,
                                   std::uint64_t seed) {
  return new Payload{
      .prompt = std::string(prompt),
      .parameters = std::move(parameters),
      .seed = seed,
  };
}

}  // namespace gufo::server
