#ifndef GUFO_SERVING_MEDIA_MEDIA_SERVICE_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_SERVICE_HPP_

// The service behind the experimental media routes: one loaded runner of
// `audio_generation`, `frame_postprocess` or `object_generation`, its job
// store and the core steps around the runner (decoding, the frame schedule,
// encoding, WAV and MP4 output). The gufo-media-service crate owns the job
// store and those steps (include/gufo/media_service.h); these classes own the
// runner and its inputs and results. HTTP parsing lives in
// src/serving/api/router/src/media.rs.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/audio_generation.hpp"
#include "src/ext/frame_postprocess.hpp"
#include "src/ext/object_generation.hpp"
#include "src/serving/media/media_service/cpp/media_jobs.hpp"
#include "src/serving/media/media_service/cpp/media_video.hpp"

namespace gufo::server {

enum class MediaCapability : std::uint8_t {
  kAudioGeneration,
  kFramePostprocess,
  kObjectGeneration,
};

/// The metadata spelling, for example "audio_generation".
[[nodiscard]] std::string_view CapabilityName(MediaCapability capability);

struct MediaServiceOptions {
  std::filesystem::path storage_root{"media-jobs"};
  std::chrono::seconds ttl{std::chrono::hours(1)};
  std::size_t queue_capacity{4};
  /// Public model ID; empty uses the runner's, then `default_model_id`.
  std::string model_id;
  std::string default_model_id;
  std::vector<std::string> model_aliases;
  /// Null uses FFmpeg.
  std::shared_ptr<MediaVideoIo> video_io;
  MediaVideoLimits video_limits;
};

class MediaService {
public:
  MediaService(std::unique_ptr<ext::experimental::AudioGenerationRunner> runner,
               MediaServiceOptions options);
  MediaService(
      std::unique_ptr<ext::experimental::FramePostprocessRunner> runner,
      MediaServiceOptions options);
  MediaService(
      std::unique_ptr<ext::experimental::ObjectGenerationRunner> runner,
      MediaServiceOptions options);

  [[nodiscard]] MediaCapability capability() const { return capability_; }
  [[nodiscard]] bool ready() const { return store_->ready(); }
  /// The job store's queued and running counts, cheap enough for health
  /// polls.
  [[nodiscard]] MediaJobCounts job_counts() const noexcept {
    return store_->counts();
  }
  [[nodiscard]] std::string initialization_error() const {
    return store_->initialization_error();
  }
  [[nodiscard]] const std::string& model_id() const { return model_id_; }
  [[nodiscard]] const std::vector<std::string>& model_aliases() const {
    return aliases_;
  }
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] bool device_lost() const;

  /// Null unless the service runs that capability.
  [[nodiscard]] ext::experimental::AudioGenerationRunner* audio() const {
    return audio_.get();
  }
  [[nodiscard]] ext::experimental::FramePostprocessRunner* frames() const {
    return frames_.get();
  }
  [[nodiscard]] ext::experimental::ObjectGenerationRunner* objects() const {
    return objects_.get();
  }
  /// Capabilities as the runner declared them at load.
  [[nodiscard]] const ext::experimental::AudioGenerationCapabilities&
  audio_capabilities() const {
    return audio_capabilities_;
  }
  [[nodiscard]] const ext::experimental::FramePostprocessCapabilities&
  frame_capabilities() const {
    return frame_capabilities_;
  }
  [[nodiscard]] const ext::experimental::ObjectGenerationCapabilities&
  object_capabilities() const {
    return object_capabilities_;
  }
  [[nodiscard]] std::uint32_t sample_rate() const { return sample_rate_; }
  [[nodiscard]] std::uint32_t channels() const { return channels_; }

  [[nodiscard]] MediaJobStore& store() { return *store_; }
  [[nodiscard]] MediaVideoIo& video_io() { return *video_io_; }
  [[nodiscard]] const MediaVideoLimits& video_limits() const {
    return video_limits_;
  }
  /// Serializes runner calls: the job worker and synchronous image requests.
  [[nodiscard]] std::timed_mutex& runner_mutex() { return runner_mutex_; }

private:
  MediaService(MediaCapability capability, std::string runner_model_id,
               MediaServiceOptions options);

  MediaCapability capability_;
  std::shared_ptr<ext::experimental::AudioGenerationRunner> audio_;
  std::shared_ptr<ext::experimental::FramePostprocessRunner> frames_;
  std::shared_ptr<ext::experimental::ObjectGenerationRunner> objects_;
  ext::experimental::AudioGenerationCapabilities audio_capabilities_;
  ext::experimental::FramePostprocessCapabilities frame_capabilities_;
  ext::experimental::ObjectGenerationCapabilities object_capabilities_;
  std::uint32_t sample_rate_{0};
  std::uint32_t channels_{0};
  std::string model_id_;
  std::vector<std::string> aliases_;
  std::shared_ptr<MediaVideoIo> video_io_;
  MediaVideoLimits video_limits_;
  std::timed_mutex runner_mutex_;
  std::unique_ptr<MediaJobStore> store_;
};

// The file names a job writes in its directory. `kContentFile` is what
// `GET /{id}/content` returns.
inline constexpr std::string_view kContentFile = "content";
inline constexpr std::string_view kScoreFile = "score";
inline constexpr std::string_view kInputVideoFile = "input-video";

/// An audio job: `video_input` says whether `kInputVideoFile` was staged;
/// `mp4` mixes the audio into that video instead of returning WAV;
/// `float32` returns IEEE float WAV instead of PCM16.
struct AudioJob {
  ext::experimental::AudioGenerationRequest request;
  bool video_input{false};
  bool mp4{false};
  bool float32{false};
};
[[nodiscard]] bool RunAudioJob(MediaService& service, AudioJob job,
                               MediaJobContext& context, std::string* error);

/// One upscaled image; throws std::runtime_error when the runner fails.
[[nodiscard]] ext::ImageBuffer UpscaleImage(
    MediaService& service, const ext::ImageBuffer& input, int factor,
    const ext::ParsedOptions& options,
    const ext::CancellationCheck& is_cancelled);

struct VideoUpscaleJob {
  int factor{2};
  ext::ParsedOptions options;
};
[[nodiscard]] bool RunVideoUpscaleJob(MediaService& service,
                                      const VideoUpscaleJob& job,
                                      MediaJobContext& context,
                                      std::string* error);

/// Exactly one of `fps` and `multiplier` is set.
struct VideoInterpolateJob {
  double fps{0.0};
  double multiplier{0.0};
  ext::ParsedOptions options;
};
[[nodiscard]] bool RunVideoInterpolateJob(MediaService& service,
                                          const VideoInterpolateJob& job,
                                          MediaJobContext& context,
                                          std::string* error);

[[nodiscard]] bool RunObjectJob(
    MediaService& service,
    const ext::experimental::ObjectGenerationRequest& job,
    MediaJobContext& context, std::string* error);

/// RIFF WAVE of frame-interleaved samples clamped to [-1, 1], as PCM16 or,
/// with `float32`, IEEE float. Empty for a non-finite sample, a channel count
/// outside [1, 8] or data larger than a 32-bit RIFF size.
[[nodiscard]] std::string EncodeMediaWav(
    const ext::experimental::MediaAudio& audio, bool float32 = false);

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_SERVICE_HPP_
