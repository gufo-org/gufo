#include "src/serving/media/media_service/cpp/media_jobs.hpp"

#include <gufo/media_service.h>

#include <algorithm>
#include <exception>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "src/platform/os/publish.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/media/media_service/cpp/media_abi.hpp"

namespace gufo::server {
namespace {

std::int64_t SystemNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string RandomSuffix() {
  static std::mutex mutex;
  static std::mt19937_64 generator{[] {
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32) ^ device();
  }()};
  constexpr char kHex[] = "0123456789abcdef";
  std::string suffix(24, '0');
  const std::lock_guard lock(mutex);
  for (std::size_t i = 0; i < suffix.size(); i += 16) {
    std::uint64_t value = generator();
    for (std::size_t j = i; j < std::min(suffix.size(), i + 16); ++j) {
      suffix[j] = kHex[value & 15U];
      value >>= 4;
    }
  }
  return suffix;
}

// Creates `root` and takes its single-server lock.
bool LockRoot(const std::filesystem::path& root, platform::FileLock* lock,
              std::string* error) {
  std::error_code created;
  std::filesystem::create_directories(root, created);
  if (created) {
    *error = "cannot create media job root " + root.string() + ": " +
             created.message();
    return false;
  }
  bool contended = false;
  std::string holder;
  *lock = platform::FileLock::TryAcquireProcessLock(root / ".lock", &contended,
                                                    &holder);
  if (lock->valid())
    return true;
  *error = contended
               ? "media job root " + root.string() + " is in use by process " +
                     holder + "; give each server its own --root"
               : "cannot lock media job root " + root.string();
  return false;
}

MediaJobResult ResultOf(GufoMediaJobResult result) {
  switch (result) {
    case GUFO_MEDIA_JOB_OK:
      return MediaJobResult::kOk;
    case GUFO_MEDIA_JOB_QUEUE_FULL:
      return MediaJobResult::kQueueFull;
    case GUFO_MEDIA_JOB_NOT_FOUND:
      return MediaJobResult::kNotFound;
    case GUFO_MEDIA_JOB_NOT_READY:
      return MediaJobResult::kNotReady;
    case GUFO_MEDIA_JOB_EXISTS:
      return MediaJobResult::kExists;
    case GUFO_MEDIA_JOB_STAGE_FAILED:
      return MediaJobResult::kStageFailed;
    case GUFO_MEDIA_JOB_IO_ERROR:
      return MediaJobResult::kIoError;
    case GUFO_MEDIA_JOB_INTERNAL:
      break;
  }
  throw std::logic_error("Rust media job store failed internally");
}

/// What the store keeps for a job and never looks into.
struct Payload {
  MediaWork work;
  std::mutex mutex;
  json::Value metadata;
};

class RunContext final : public MediaJobContext {
public:
  RunContext(const GufoMediaJobRun& run, Payload& payload)
      : run_(run), payload_(payload), directory_(ServePathOf(run.directory)) {}
  const std::filesystem::path& directory() const override { return directory_; }
  bool cancelled() const override { return run_.cancelled(run_.job); }
  bool Progress(std::string_view phase, std::uint64_t completed,
                std::uint64_t total) override {
    return run_.progress(run_.job, ServeBytes(phase), completed, total);
  }
  void SetMetadata(const json::Value& members) override {
    const std::lock_guard lock(payload_.mutex);
    for (const auto& [name, value] : members.members())
      payload_.metadata[name] = value;
  }
  void Publish(std::string name, std::string media_type) override {
    run_.publish(run_.job, ServeBytes(name), ServeBytes(media_type));
  }
  void SetErrorCode(std::string code) override {
    run_.set_error_code(run_.job, ServeBytes(code));
  }

private:
  const GufoMediaJobRun& run_;
  Payload& payload_;
  std::filesystem::path directory_;
};

/// Receives a job.
struct Received {
  std::optional<MediaJob> job;
  core::ffi::CallbackFailure failure;

  static void Job(void* context, const GufoMediaJob* job) noexcept {
    core::ffi::Call<Received>(context, [&](Received& self) {
      auto& payload = *static_cast<Payload*>(job->payload);
      MediaJob made{.id = std::string(ServeText(job->id)),
                    .created_at = job->created_at,
                    .metadata = {}};
      {
        const std::lock_guard lock(payload.mutex);
        made.metadata = payload.metadata;
      }
      self.job = std::move(made);
    });
  }

  std::optional<MediaJob> Take(GufoMediaJobResult result) {
    failure.Rethrow();
    // Throws for a result that is no answer.
    return ResultOf(result) == MediaJobResult::kOk ? std::move(job)
                                                   : std::nullopt;
  }
};

/// A caller's function, called during one call into the store.
template<typename Function>
struct Borrowed {
  const Function& function;
  core::ffi::CallbackFailure failure;
};

bool RunWork(void*, void* payload_ptr, const GufoMediaJobRun* run,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
  auto& payload = *static_cast<Payload*>(payload_ptr);
  std::string error;
  bool ok = false;
  // Nothing may escape the worker thread: it would terminate the server.
  try {
    // Freed when the work returned: it can hold large inputs.
    const MediaWork work = std::exchange(payload.work, {});
    RunContext context(*run, payload);
    ok = work(context, &error);
  } catch (const std::exception& exception) {
    WriteText(set_error, error_ctx, exception.what());
    return false;
  } catch (...) {
    WriteText(set_error, error_ctx, "unknown failure");
    return false;
  }
  if (!ok)
    WriteText(set_error, error_ctx, error);
  return ok;
}

bool RunStage(void* context, GufoServeBytes directory,
              GufoServeWriteFn set_error, void* error_ctx) noexcept {
  using Stage = Borrowed<MediaStage>;
  return core::ffi::Call<Stage>(context, false, [&](Stage& stage) {
    std::string error;
    bool staged = false;
    try {
      staged = stage.function(ServePathOf(directory), &error);
    } catch (const std::exception& exception) {
      error = exception.what();
    }
    if (!staged)
      WriteText(set_error, error_ctx, error);
    return staged;
  });
}

bool WriteMetadata(void*, void* payload_ptr, GufoServeWriteFn write,
                   void* write_ctx) noexcept {
  try {
    auto& payload = *static_cast<Payload*>(payload_ptr);
    std::string text;
    {
      const std::lock_guard lock(payload.mutex);
      text = payload.metadata.dump();
    }
    WriteText(write, write_ctx, text);
    return true;
  } catch (const std::exception& exception) {
    WriteText(write, write_ctx, exception.what());
    return false;
  }
}

}  // namespace

bool CheckMediaJobRoot(const std::filesystem::path& root, std::string* error) {
  platform::FileLock lock;
  return LockRoot(root, &lock, error);
}

struct MediaJobStore::Impl {
  MediaJobStoreOptions options;
  std::string initialization_error;
  /// Held for the store's life: startup removes every marked job directory
  /// under the root, so two live stores must not share one.
  platform::FileLock root_lock;
  /// Last: freeing it runs callbacks that read the options.
  std::unique_ptr<GufoMediaJobs, decltype(&gufo_media_jobs_free)> jobs{
      nullptr, gufo_media_jobs_free};

  std::int64_t Now() const { return options.now ? options.now() : SystemNow(); }
};

MediaJobStore::MediaJobStore(MediaJobStoreOptions options)
    : impl_(std::make_unique<Impl>()) {
  impl_->options = std::move(options);
  if (!LockRoot(impl_->options.root, &impl_->root_lock,
                &impl_->initialization_error))
    return;
  const std::string root = ServePathBytes(impl_->options.root);
  const GufoMediaJobsOptions store_options{
      .root = ServeBytes(root),
      .queue_capacity = impl_->options.queue_capacity,
      .ttl_seconds = impl_->options.ttl.count(),
  };
  const GufoMediaJobsHost host{
      .context = impl_.get(),
      .now = [](void* context) noexcept -> std::int64_t {
        return static_cast<const Impl*>(context)->Now();
      },
      .run = RunWork,
      .release =
          [](void*, void* payload) noexcept {
            delete static_cast<Payload*>(payload);
          },
      .log =
          [](void*, bool warning, GufoServeBytes text) noexcept {
            // A line that cannot be logged is lost.
            try {
              Logger::Log(warning ? LogLevel::kWarn : LogLevel::kInfo, "media",
                          ServeText(text));
            } catch (...) {
            }
          },
      .metadata = WriteMetadata,
  };
  impl_->jobs.reset(gufo_media_jobs_new(&store_options, &host));
  if (!impl_->jobs)
    throw std::runtime_error("cannot start the media job store");
}

MediaJobStore::~MediaJobStore() = default;

bool MediaJobStore::ready() const noexcept {
  return impl_->initialization_error.empty();
}

const GufoMediaJobs* MediaJobStore::jobs() const noexcept {
  return impl_->jobs.get();
}

const std::string& MediaJobStore::initialization_error() const noexcept {
  return impl_->initialization_error;
}

MediaJobCounts MediaJobStore::counts() const noexcept {
  MediaJobCounts counts;
  if (impl_->jobs)
    static_cast<void>(gufo_media_jobs_counts(impl_->jobs.get(), &counts.queued,
                                             &counts.running));
  return counts;
}

MediaJobStore::Created MediaJobStore::Create(
    std::string_view prefix, std::string kind, std::string model,
    json::Value metadata, const MediaStage& stage, MediaWork work,
    std::string suffix) {
  if (!ready())
    return {.result = MediaJobResult::kIoError,
            .job = std::nullopt,
            .error = impl_->initialization_error};
  if (suffix.empty())
    suffix = impl_->options.id_factory ? impl_->options.id_factory()
                                       : RandomSuffix();
  const std::string id = std::string(prefix) + "_" + suffix;
  auto payload = std::make_unique<Payload>();
  payload->work = std::move(work);
  payload->metadata =
      metadata.is_object() ? std::move(metadata) : json::Value::object();
  Borrowed<MediaStage> staging{stage, {}};
  const GufoMediaJobRequest request{
      .id = ServeBytes(id),
      .kind = ServeBytes(kind),
      .model = ServeBytes(model),
      .payload = payload.release(),
      .stage_context = &staging,
      .stage = stage ? RunStage : nullptr,
  };
  Received received;
  ServeSink error;
  const auto result =
      gufo_media_jobs_create(impl_->jobs.get(), &request, Received::Job,
                             &received, ServeSink::Write, &error);
  staging.failure.Rethrow();
  error.failure.Rethrow();
  auto job = received.Take(result);
  return {.result = ResultOf(result),
          .job = std::move(job),
          .error = SinkText(error)};
}

MediaJobResult MediaJobStore::File(std::string_view id, std::string_view name,
                                   MediaJobFile* file) {
  if (!impl_->jobs)
    return MediaJobResult::kNotFound;
  struct Found {
    MediaJobFile* file;
    core::ffi::CallbackFailure failure;
  } found{file, {}};
  const auto result = gufo_media_jobs_file(
      impl_->jobs.get(), ServeBytes(id), ServeBytes(name),
      [](void* context, GufoServeBytes path, GufoServeBytes media_type,
         std::uint64_t bytes) noexcept {
        core::ffi::Call<Found>(context, [&](Found& self) {
          *self.file = {.path = ServePathOf(path),
                        .media_type = std::string(ServeText(media_type)),
                        .bytes = bytes};
        });
      },
      &found);
  found.failure.Rethrow();
  return ResultOf(result);
}

}  // namespace gufo::server
