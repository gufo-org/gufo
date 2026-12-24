// The C++ side of the MiniMax H3 video job service: the provider, the runner
// and each job's prompt. The queue, the job directories and recovery run in
// Rust (include/gufo/video_jobs.h), which the video routes ask directly.
#ifndef GUFO_SERVER_VIDEO_JOBS_HPP_
#define GUFO_SERVER_VIDEO_JOBS_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/video_jobs.h"
#include "src/ext/video.hpp"

namespace gufo::server {

struct VideoJobServiceOptions {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path storage_root;
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{std::chrono::hours(1)};
  /// Additional IDs accepted from requests. They behave as the root
  /// `minimax-h3` name; the preset-selecting variants stay fixed (#957).
  std::vector<std::string> model_aliases;
  bool validate_model_inventory{true};
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  std::function<bool(const ext::VideoRequest&, const ext::CancellationCheck&,
                     ext::VideoProgress, void*, ext::VideoTelemetry*,
                     std::string*)>
      runner;
};

/// Jobs waiting in the queue and the one running, if any.
struct VideoJobCounts {
  std::uint64_t queued{0};
  std::uint64_t running{0};
};

class VideoJobService {
public:
  explicit VideoJobService(VideoJobServiceOptions options);
  ~VideoJobService();

  VideoJobService(const VideoJobService&) = delete;
  VideoJobService& operator=(const VideoJobService&) = delete;
  VideoJobService(VideoJobService&&) = delete;
  VideoJobService& operator=(VideoJobService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  /// Read without the queue's lock, so health polls never wait on it
  /// (#2291). A deleted job counts as running until its work returns.
  [[nodiscard]] VideoJobCounts counts() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  /// True for a canonical `minimax-h3` name or a configured alias (#957).
  [[nodiscard]] bool serves_model(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<std::string>& model_aliases() const;
  /// The Rust service, or null when it did not start.
  [[nodiscard]] const GufoVideoJobs* rust_service() const noexcept;
  /// What the runner needs of a job. The Rust service takes it with the job,
  /// and releases it.
  [[nodiscard]] static void* MakePayload(std::string_view prompt,
                                         ext::VideoParameters parameters,
                                         std::uint64_t seed);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_VIDEO_JOBS_HPP_
