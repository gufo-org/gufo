// The C++ side of the MiniMax H3 video job service: the provider, the runner
// and each job's prompt. The queue, the job directories, recovery and the
// launch run in Rust (include/gufo/video_jobs.h).
#ifndef GUFO_SERVING_VISION_VIDEO_MODEL_HPP_
#define GUFO_SERVING_VISION_VIDEO_MODEL_HPP_

#include <gufo/video_jobs.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/video.hpp"

namespace gufo::server {

/// What the service runs its jobs with.
class VideoModel {
public:
  using Runner = std::function<bool(
      const ext::VideoRequest&, const ext::CancellationCheck&,
      ext::VideoProgress, void*, ext::VideoTelemetry*, std::string*)>;
  /// `lost`: whether the runner lost its device; empty when it never does.
  VideoModel(std::filesystem::path model_root,
             std::filesystem::path source_manifest, Runner runner,
             std::function<bool()> lost = {},
             std::vector<ext::VideoLora> loras = {});

  /// Valid while this object lives. The service has its own clock and IDs.
  [[nodiscard]] GufoVideoJobsHost calls();

private:
  static int CheckReferences(void* context, void* payload,
                             const GufoVideoJobsBytes* paths, std::size_t count,
                             GufoVideoJobsBytesFn seconds, void* seconds_ctx,
                             GufoVideoJobsBytesFn message,
                             void* message_ctx) noexcept;
  static bool Generate(void* context, void* payload,
                       const GufoVideoJobGeneration* generation,
                       GufoVideoJobsBytesFn telemetry, void* telemetry_ctx,
                       GufoVideoJobsBytesFn set_error,
                       void* error_ctx) noexcept;

  std::filesystem::path model_root_;
  std::filesystem::path source_manifest_;
  Runner runner_;
  std::function<bool()> lost_;
  std::vector<ext::VideoLora> loras_;
  std::atomic<bool> loss_logged_{false};
};

/// The C++ side of a launch, which opens the model.
class VideoLaunch {
public:
  /// The arguments outlive the launch; `model` receives what it opens.
  VideoLaunch(const std::filesystem::path& model_root,
              const std::filesystem::path& source_manifest,
              const std::vector<ext::VideoLora>& loras,
              std::shared_ptr<void>* model)
      : model_root_(model_root),
        source_manifest_(source_manifest),
        loras_(loras),
        model_(model) {}
  VideoLaunch(const VideoLaunch&) = delete;
  VideoLaunch& operator=(const VideoLaunch&) = delete;

  /// Valid while this object lives.
  [[nodiscard]] GufoVideoHost host();

private:
  const std::filesystem::path& model_root_;
  const std::filesystem::path& source_manifest_;
  const std::vector<ext::VideoLora>& loras_;
  std::shared_ptr<void>* model_;
};

/// A job's prompt and parameters, which the service holds and releases.
struct VideoPayload {
  std::string prompt;
  ext::VideoParameters parameters;
  std::uint64_t seed{0};
};

/// The provider's answers about a request (video_provider.cpp).
GufoVideoProvider VideoProviderCalls();

}  // namespace gufo::server

#endif  // GUFO_SERVING_VISION_VIDEO_MODEL_HPP_
