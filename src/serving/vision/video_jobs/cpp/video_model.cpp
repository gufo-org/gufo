#include "src/serving/vision/video_jobs/cpp/video_model.hpp"

#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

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

std::vector<std::filesystem::path> PathsOf(const GufoVideoJobsBytes* paths,
                                           std::size_t count) {
  std::vector<std::filesystem::path> list;
  list.reserve(count);
  for (std::size_t index = 0; index < count; ++index)
    list.push_back(PathOf(paths[index]));
  return list;
}

void Write(GufoVideoJobsBytesFn write, void* context, std::string_view text) {
  write(context, reinterpret_cast<const std::uint8_t*>(text.data()),
        text.size());
}

/// The length of a job that names none: that of its references' sound.
bool FollowSound(const ext::VideoProvider& provider,
                 const std::vector<std::filesystem::path>& references,
                 std::string* seconds, int* frames, std::string* error) {
  std::optional<std::string> length = std::string();
  if (provider.reference_seconds && provider.resolve_duration_frames)
    length = provider.reference_seconds(references, error);
  if (!length)
    return false;
  if (length->empty()) {
    *error = "'seconds' is required unless exactly one reference has sound";
    return false;
  }
  const auto resolved = provider.resolve_duration_frames(*length, error);
  if (!resolved)
    return false;
  *seconds = std::move(*length);
  *frames = *resolved;
  return true;
}

bool ParametersJson(void* /*context*/, void* opaque, GufoVideoJobsBytesFn write,
                    void* write_ctx) noexcept {
  try {
    const auto& request = *static_cast<VideoPayload*>(opaque);
    const std::string prompt_hash =
        crypto::Sha256Hex(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(request.prompt.data()),
            request.prompt.size()));
    Write(write, write_ctx,
          GenerationParametersJson(request.parameters, request.seed,
                                   prompt_hash));
    return true;
  } catch (...) {
    return false;
  }
}

void Progress(std::string_view phase, int completed, int total, void* opaque) {
  const auto* generation = static_cast<const GufoVideoJobGeneration*>(opaque);
  generation->progress(generation->job,
                       reinterpret_cast<const std::uint8_t*>(phase.data()),
                       phase.size(), completed, total);
}

void Release(void* /*context*/, void* opaque) noexcept {
  auto* payload = static_cast<VideoPayload*>(opaque);
  if (payload != nullptr) {
    WipeString(&payload->prompt);
    delete payload;
  }
}

void Log(void* /*context*/, GufoVideoJobLogLevel level,
         const std::uint8_t* text, std::size_t len, bool memory) noexcept {
  try {
    const LogLevel logger_level =
        level == GUFO_VIDEO_JOB_LOG_ERROR ? LogLevel::kError : LogLevel::kInfo;
    if (!Logger::Enabled(logger_level)) {
      return;
    }
    std::string message(reinterpret_cast<const char*>(text), len);
    if (memory) {
      message += " " + Logger::MemoryStatus();
    }
    Logger::Log(logger_level, "video", message);
  } catch (...) {
  }
}

/// The provider's runner; none, with which every job fails, without.
std::shared_ptr<ext::VideoRunner> CreateRunner(
    const std::filesystem::path& model_root) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider == nullptr || !provider->create)
    return nullptr;
  std::string error;
  return provider->create(model_root.string(), &error);
}

VideoModel::Runner RunnerCall(std::shared_ptr<ext::VideoRunner> runner) {
  if (!runner)
    return {};
  return
      [runner = std::move(runner)](
          const ext::VideoRequest& request, const ext::CancellationCheck& check,
          ext::VideoProgress progress, void* progress_opaque,
          ext::VideoTelemetry* telemetry, std::string* message) {
        return runner->Generate(request, check, progress, progress_opaque,
                                telemetry, message);
      };
}

/// Why this build cannot run the model; empty when it can.
std::string Refusal([[maybe_unused]] const std::filesystem::path& model_root,
                    const std::filesystem::path& source_manifest,
                    [[maybe_unused]] const std::vector<ext::VideoLora>& loras) {
  if (source_manifest.empty())
    return "invalid MiniMax H3 video job configuration";
#if !defined(ENGINE_ENABLE_HIP)
  return "MiniMax H3 video serving requires a ROCm HIP-enabled build; no CPU "
         "inference fallback is provided";
#else
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  std::string error;
  if (provider == nullptr ||
      (provider->resolve &&
       !provider->resolve(model_root.string(), source_manifest.string(),
                          &error)))
    return error.empty() ? "MiniMax H3 model not resolved" : error;
  if (loras.empty())
    return {};
  if (!provider->check_loras)
    return "the video model does not support LoRAs";
  if (!provider->check_loras(loras, &error))
    return error.empty() ? "the LoRAs cannot be applied" : error;
  return {};
#endif
}

}  // namespace

VideoModel::VideoModel(std::filesystem::path model_root,
                       std::filesystem::path source_manifest, Runner runner,
                       std::function<bool()> lost,
                       std::vector<ext::VideoLora> loras)
    : model_root_(std::move(model_root)),
      source_manifest_(std::move(source_manifest)),
      runner_(std::move(runner)),
      lost_(std::move(lost)),
      loras_(std::move(loras)) {}

GufoVideoJobsHost VideoModel::calls() {
  return {
      .context = this,
      .provider = VideoProviderCalls(),
      .now = nullptr,
      .new_id = nullptr,
      .parameters_json = ParametersJson,
      .check_references = CheckReferences,
      .generate = Generate,
      .device_lost = [](void* context) noexcept -> bool {
        try {
          const auto& lost = static_cast<const VideoModel*>(context)->lost_;
          return lost && lost();
        } catch (...) {
          return false;
        }
      },
      .release = Release,
      .log = Log,
  };
}

int VideoModel::CheckReferences(void* context, void* payload,
                                const GufoVideoJobsBytes* paths,
                                std::size_t count, GufoVideoJobsBytesFn seconds,
                                void* seconds_ctx, GufoVideoJobsBytesFn message,
                                void* message_ctx) noexcept {
  try {
    const auto& self = *static_cast<const VideoModel*>(context);
    auto& job = *static_cast<VideoPayload*>(payload);
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    std::string error = "the video model does not support references";
    if (provider != nullptr && provider->check_references != nullptr) {
      ext::VideoRequest request;
      request.model_root = self.model_root_;
      request.source_manifest = self.source_manifest_;
      request.reference_paths = PathsOf(paths, count);
      error.clear();
      std::string length;
      if (seconds == nullptr ||
          FollowSound(*provider, request.reference_paths, &length,
                      &job.parameters.frames, &error)) {
        request.parameters = job.parameters;
        if (provider->check_references(request, &error)) {
          if (seconds != nullptr)
            Write(seconds, seconds_ctx, length);
          return 1;
        }
      }
    }
    Write(message, message_ctx, error);
    return 0;
  } catch (...) {
    return -1;
  }
}

bool VideoModel::Generate(void* context, void* opaque,
                          const GufoVideoJobGeneration* generation,
                          GufoVideoJobsBytesFn telemetry_write,
                          void* telemetry_ctx, GufoVideoJobsBytesFn set_error,
                          void* error_ctx) noexcept {
  try {
    auto& self = *static_cast<VideoModel*>(context);
    auto& job = *static_cast<VideoPayload*>(opaque);
    ext::VideoRequest request{
        .model_root = self.model_root_,
        .source_manifest = self.source_manifest_,
        .output_path = PathOf(generation->output_path),
        .frames_directory = PathOf(generation->frames_directory),
        .latents_directory = {},
        .prompt = std::move(job.prompt),
        .seed = job.seed,
        .parameters = job.parameters,
        .first_frame_path = PathOf(generation->first_frame_path),
        .last_frame_path = PathOf(generation->last_frame_path),
        .reference_paths =
            PathsOf(generation->reference_paths, generation->reference_count),
        .loras = self.loras_,
    };
    WipeString(&job.prompt);
    ext::VideoTelemetry telemetry;
    std::string error;
    bool success = false;
    try {
      // The runner may keep a copy of the check.
      const LentCheck lent(
          [generation] { return generation->cancelled(generation->job); });
      success = self.runner_(request, lent.get(), Progress,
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
      if (self.lost_ && self.lost_() && !self.loss_logged_.exchange(true))
        Logger::Error("video",
                      "event=device_lost remedy=restart reason=" + error);
      Write(set_error, error_ctx, error);
    }
    return success;
  } catch (...) {
    return false;
  }
}

GufoVideoHost VideoLaunch::host() {
  return {
      .context = this,
      .open_model =
          [](void* context, GufoVideoJobsHost* calls, GufoServeWriteFn write,
             void* write_ctx) noexcept {
            const auto say = [&](std::string_view text) {
              const auto bytes = ServeBytes(text);
              write(write_ctx, bytes.data, bytes.len);
            };
            try {
              auto& self = *static_cast<VideoLaunch*>(context);
              const auto runner = CreateRunner(self.model_root_);
              auto model = std::make_shared<VideoModel>(
                  self.model_root_, self.source_manifest_, RunnerCall(runner),
                  [runner] { return runner && runner->DeviceLost(); },
                  self.loras_);
              const auto refusal =
                  Refusal(self.model_root_, self.source_manifest_, self.loras_);
              *calls = model->calls();
              *self.model_ = std::move(model);
              if (refusal.empty())
                return true;
              say(refusal);
            } catch (const std::exception& error) {
              say(error.what());
            } catch (...) {
              say("unknown failure");
            }
            return false;
          },
  };
}

}  // namespace gufo::server
