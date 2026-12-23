#ifndef GUFO_SERVING_MEDIA_MEDIA_JOBS_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_JOBS_HPP_

// A job store that is not tied to one capability: create, status, files,
// delete, TTL expiry and waiting, one directory per job and one worker.
// Capabilities supply the work and the response shape (media_api.cpp).
// Jobs live in memory: a restart forgets them and removes their directories.
// The gufo-media-service crate keeps the jobs and runs the worker; this class
// keeps each job's work and metadata.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/formats/json/cpp/json.hpp"

struct GufoMediaJobs;

namespace gufo::server {

enum class MediaJobStatus : std::uint8_t {
  kQueued,
  kInProgress,
  kCompleted,
  kFailed,
  kCancelled,
};

[[nodiscard]] std::string_view ToString(MediaJobStatus status) noexcept;

/// Whether a store could take `root` now: it can be created and no live
/// store holds it. Launchers call this before loading a model; the store
/// itself still takes the lock.
[[nodiscard]] bool CheckMediaJobRoot(const std::filesystem::path& root,
                                     std::string* error);
[[nodiscard]] bool IsTerminal(MediaJobStatus status) noexcept;

/// A job as clients see it.
struct MediaJobSnapshot {
  std::string id;
  /// The route family, for example "music"; a job is only visible there.
  std::string kind;
  MediaJobStatus status{MediaJobStatus::kQueued};
  std::string model;
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string phase;
  std::uint64_t completed{0};
  /// 0 means unknown.
  std::uint64_t total{0};
  std::string error_code;
  std::string error_message;
  /// The kind's own public fields.
  json::Value metadata = json::Value::object();
  /// Published file name to media type.
  std::map<std::string, std::string, std::less<>> files;
};

/// What running work sees: its directory, cancellation and progress.
class MediaJobContext {
public:
  virtual ~MediaJobContext() = default;
  [[nodiscard]] virtual const std::filesystem::path& directory() const = 0;
  [[nodiscard]] virtual bool cancelled() const = 0;
  /// Returns false once the job is cancelled.
  virtual bool Progress(std::string_view phase, std::uint64_t completed,
                        std::uint64_t total) = 0;
  /// Merges members into the job's metadata.
  virtual void SetMetadata(const json::Value& members) = 0;
  /// Publishes `name`, a file the work wrote in the job directory, when the
  /// job completes.
  virtual void Publish(std::string name, std::string media_type) = 0;
  /// Records why a failing job fails; the default is `generation_failed`.
  /// `invalid_input` marks an input the client can fix.
  virtual void SetErrorCode(std::string code) = 0;
};

/// Copies a job's inputs into its new directory, synchronously, before the
/// job is queued. Returns false with `error` set to refuse the request.
using MediaStage = std::function<bool(const std::filesystem::path& directory,
                                      std::string* error)>;

/// Runs the job on the worker. Returns false with `error` set on failure; a
/// cancelled job may return either and is recorded as cancelled.
using MediaWork =
    std::function<bool(MediaJobContext& context, std::string* error)>;

struct MediaJobStoreOptions {
  std::filesystem::path root;
  /// Queued jobs, not counting the running one.
  std::size_t queue_capacity{4};
  std::chrono::seconds ttl{std::chrono::hours(1)};
  /// Test seams: job IDs after the prefix and the clock in Unix seconds.
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
};

enum class MediaJobResult : std::uint8_t {
  kOk,
  kQueueFull,
  kNotFound,
  kNotReady,
  kExists,
  kStageFailed,
  kIoError,
};

/// Jobs waiting in the queue and the one running, if any.
struct MediaJobCounts {
  std::uint64_t queued{0};
  std::uint64_t running{0};
};

struct MediaJobFile {
  std::filesystem::path path;
  std::string media_type;
  std::uint64_t bytes{0};
};

class MediaJobStore {
public:
  explicit MediaJobStore(MediaJobStoreOptions options);
  ~MediaJobStore();
  MediaJobStore(const MediaJobStore&) = delete;
  MediaJobStore& operator=(const MediaJobStore&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  /// The store in Rust, which the HTTP routes use; null unless ready.
  [[nodiscard]] const GufoMediaJobs* jobs() const noexcept;
  [[nodiscard]] const std::string& initialization_error() const noexcept;
  /// Read without the store's lock, so health polls never wait on an expiry
  /// sweep (#2291). A deleted running job counts until its files are gone.
  [[nodiscard]] MediaJobCounts counts() const noexcept;

  struct Created {
    MediaJobResult result{MediaJobResult::kIoError};
    std::optional<MediaJobSnapshot> job;
    std::string error;
  };
  /// IDs are `<prefix>_<24 hex digits>`; `suffix` chooses the digits, random
  /// when empty. kExists when the store still holds that ID.
  [[nodiscard]] Created Create(std::string_view prefix, std::string kind,
                               std::string model, json::Value metadata,
                               const MediaStage& stage, MediaWork work,
                               std::string suffix = {});
  [[nodiscard]] std::optional<MediaJobSnapshot> Get(std::string_view id);
  /// A completed job's published file.
  [[nodiscard]] MediaJobResult File(std::string_view id, std::string_view name,
                                    MediaJobFile* file);
  /// Forgets the job and cancels it. A queued job's files go at once; a
  /// running job's go when its work returns, which can be after this returns.
  [[nodiscard]] std::optional<MediaJobSnapshot> Delete(std::string_view id);
  /// Waits until the job is terminal, `deadline` passes or `stop` returns
  /// true; returns the job as it is then, or nullopt once it is gone.
  [[nodiscard]] std::optional<MediaJobSnapshot> Wait(
      std::string_view id, std::chrono::steady_clock::time_point deadline,
      const std::function<bool()>& stop);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_JOBS_HPP_
