#ifndef GUFO_TESTS_SUPPORT_VIDEO_JOBS_HPP_
#define GUFO_TESTS_SUPPORT_VIDEO_JOBS_HPP_

// The video job service with a runner, a clock and IDs made up by a test: what
// the serve command and its C++ side own together in a server.
#include <gufo/video_jobs.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/vision/video_jobs/cpp/video_model.hpp"

namespace gufo::server {

struct VideoJobServiceOptions {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path storage_root;
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{std::chrono::hours(1)};
  std::vector<std::string> model_aliases;
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  VideoModel::Runner runner;
  std::function<bool()> device_lost;
  std::vector<ext::VideoLora> loras;
};

/// Jobs waiting in the queue and the one running, if any.
struct VideoJobCounts {
  std::uint64_t queued{0};
  std::uint64_t running{0};
};

class VideoJobService {
public:
  explicit VideoJobService(VideoJobServiceOptions options)
      : options_(std::move(options)),
        model_(options_.model_root, options_.source_manifest, options_.runner,
               options_.device_lost, options_.loras) {
    // The model's own context, but for the clock and the IDs.
    model_calls_ = model_.calls();
    GufoVideoJobsHost host = model_calls_;
    host.context = this;
    if (options_.now)
      host.now = [](void* context, std::int64_t* now) noexcept {
        return Try([&] { *now = Of(context).options_.now(); });
      };
    if (options_.id_factory)
      host.new_id = [](void* context, GufoVideoJobsBytesFn write,
                       void* write_ctx) noexcept {
        return Try([&] {
          const std::string id = Of(context).options_.id_factory();
          write(write_ctx, reinterpret_cast<const std::uint8_t*>(id.data()),
                id.size());
        });
      };
    host.check_references = [](void* context, void* payload,
                               const GufoVideoJobsBytes* paths,
                               std::size_t count, GufoVideoJobsBytesFn seconds,
                               void* seconds_ctx, GufoVideoJobsBytesFn message,
                               void* message_ctx) noexcept {
      const auto& calls = Of(context).model_calls_;
      return calls.check_references(calls.context, payload, paths, count,
                                    seconds, seconds_ctx, message, message_ctx);
    };
    host.generate = [](void* context, void* payload,
                       const GufoVideoJobGeneration* generation,
                       GufoVideoJobsBytesFn telemetry, void* telemetry_ctx,
                       GufoVideoJobsBytesFn error, void* error_ctx) noexcept {
      const auto& calls = Of(context).model_calls_;
      return calls.generate(calls.context, payload, generation, telemetry,
                            telemetry_ctx, error, error_ctx);
    };
    host.device_lost = [](void* context) noexcept {
      const auto& calls = Of(context).model_calls_;
      return calls.device_lost(calls.context);
    };
    const std::string root = ServePathBytes(options_.storage_root);
    std::vector<GufoServeBytes> aliases;
    for (const auto& alias : options_.model_aliases)
      aliases.push_back(ServeBytes(alias));
    const GufoVideoJobsOptions service{
        .storage_root = {reinterpret_cast<const std::uint8_t*>(root.data()),
                         root.size()},
        .queue_capacity = options_.queue_capacity,
        .artifact_ttl_seconds =
            static_cast<std::int64_t>(options_.artifact_ttl.count()),
        .aliases = aliases.data(),
        .aliases_len = aliases.size(),
        .loras = !options_.loras.empty(),
    };
    jobs_.reset(gufo_video_jobs_new(
        &service, &host,
        [](void* context, const std::uint8_t* text, std::size_t len) noexcept {
          (void)Try([&] {
            static_cast<std::string*>(context)->assign(
                reinterpret_cast<const char*>(text), len);
          });
        },
        &error_));
    served_ = jobs_.get();
  }
  /// The jobs of a service that a launch started, which outlives this object.
  explicit VideoJobService(const GufoVideoJobs* jobs) : served_(jobs) {}
  VideoJobService(const VideoJobService&) = delete;
  VideoJobService& operator=(const VideoJobService&) = delete;

  [[nodiscard]] bool ready() const { return served_ != nullptr; }
  [[nodiscard]] std::string initialization_error() const { return error_; }
  [[nodiscard]] VideoJobCounts counts() const {
    VideoJobCounts counts;
    (void)gufo_video_jobs_counts(served_, &counts.queued, &counts.running);
    return counts;
  }
  /// What the routes use; valid while this object lives, null when it did not
  /// start.
  [[nodiscard]] const GufoVideoJobs* get() const { return served_; }

private:
  struct Free {
    void operator()(GufoVideoJobs* jobs) const noexcept {
      gufo_video_jobs_free(jobs);
    }
  };
  static VideoJobService& Of(void* context) {
    return *static_cast<VideoJobService*>(context);
  }
  template<class F>
  static bool Try(const F& call) noexcept {
    try {
      call();
      return true;
    } catch (...) {
      return false;
    }
  }

  VideoJobServiceOptions options_;
  VideoModel model_{{}, {}, {}, {}};
  GufoVideoJobsHost model_calls_{};
  std::string error_;
  std::unique_ptr<GufoVideoJobs, Free> jobs_;
  const GufoVideoJobs* served_{nullptr};
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_VIDEO_JOBS_HPP_
