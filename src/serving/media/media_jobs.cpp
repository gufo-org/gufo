#include "src/serving/media/media_jobs.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/publish.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

// Marks a directory this store created, so startup removes only those.
constexpr std::string_view kMarker = ".gufo-media-job";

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

void RemoveDirectory(const std::filesystem::path& directory) {
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  if (error)
    Logger::Warn("media", "event=remove_failed path=" + directory.string() +
                              " error=" + error.message());
}

// Removes everything in a finished job's directory but the marker and the
// files in `keep`. Raw frames, staged inputs and partial outputs can each be
// gigabytes and would otherwise stay until the job expires.
void RemoveScratch(
    const std::filesystem::path& directory,
    const std::map<std::string, std::string, std::less<>>& keep) {
  std::vector<std::filesystem::path> scratch;
  std::error_code error;
  for (std::filesystem::directory_iterator it(directory, error), end;
       !error && it != end; it.increment(error)) {
    const std::string name = it->path().filename().string();
    if (name != kMarker && !keep.contains(name))
      scratch.push_back(it->path());
  }
  for (const auto& path : scratch) {
    std::error_code removed;
    std::filesystem::remove_all(path, removed);
    if (removed)
      Logger::Warn("media", "event=remove_failed path=" + path.string() +
                                " error=" + removed.message());
  }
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

}  // namespace

bool CheckMediaJobRoot(const std::filesystem::path& root, std::string* error) {
  platform::FileLock lock;
  return LockRoot(root, &lock, error);
}

std::string_view ToString(MediaJobStatus status) noexcept {
  switch (status) {
    case MediaJobStatus::kQueued:
      return "queued";
    case MediaJobStatus::kInProgress:
      return "in_progress";
    case MediaJobStatus::kCompleted:
      return "completed";
    case MediaJobStatus::kFailed:
      return "failed";
    case MediaJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

bool IsTerminal(MediaJobStatus status) noexcept {
  return status == MediaJobStatus::kCompleted ||
         status == MediaJobStatus::kFailed ||
         status == MediaJobStatus::kCancelled;
}

struct MediaJobStore::Impl {
  struct Job {
    MediaJobSnapshot snapshot;
    std::filesystem::path directory;
    MediaWork work;
    std::atomic<bool> cancel{false};
    /// Deleted while running: the worker removes the directory afterwards.
    bool deleted{false};
  };

  class Context final : public MediaJobContext {
  public:
    Context(Impl& store, std::shared_ptr<Job> job)
        : store_(store), job_(std::move(job)) {}
    const std::filesystem::path& directory() const override {
      return job_->directory;
    }
    bool cancelled() const override { return job_->cancel.load(); }
    bool Progress(std::string_view phase, std::uint64_t completed,
                  std::uint64_t total) override {
      {
        const std::lock_guard lock(store_.mutex);
        job_->snapshot.phase = std::string(phase);
        job_->snapshot.completed = completed;
        job_->snapshot.total = total;
      }
      store_.changed.notify_all();
      return !job_->cancel.load();
    }
    void SetMetadata(const json::Value& members) override {
      const std::lock_guard lock(store_.mutex);
      for (const auto& [name, value] : members.members())
        job_->snapshot.metadata[name] = value;
    }
    void Publish(std::string name, std::string media_type) override {
      published_[std::move(name)] = std::move(media_type);
    }
    void SetErrorCode(std::string code) override { code_ = std::move(code); }
    const std::string& error_code() const { return code_; }
    std::map<std::string, std::string, std::less<>>& published() {
      return published_;
    }

  private:
    Impl& store_;
    std::shared_ptr<Job> job_;
    std::map<std::string, std::string, std::less<>> published_;
    std::string code_{"generation_failed"};
  };

  MediaJobStoreOptions options;
  std::string initialization_error;
  /// Held for the store's life: startup removes every marked job directory
  /// under the root, so two live stores must not share one.
  platform::FileLock root_lock;
  std::mutex mutex;
  std::condition_variable changed;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  std::deque<std::shared_ptr<Job>> queue;
  bool stopping{false};
  std::thread worker;
  /// `queue.size()` and the running job count as of the last change; written
  /// under `mutex`, read without it.
  std::atomic<std::uint64_t> queued_count{0};
  std::atomic<std::uint64_t> running_count{0};

  // Caller holds `mutex`.
  void PublishQueue() {
    queued_count.store(queue.size(), std::memory_order_release);
  }

  std::int64_t Now() const { return options.now ? options.now() : SystemNow(); }

  // Drops terminal jobs past their expiry. Caller holds `mutex`.
  void Expire() {
    const std::int64_t now = Now();
    for (auto it = jobs.begin(); it != jobs.end();) {
      const auto& snapshot = it->second->snapshot;
      if (IsTerminal(snapshot.status) && snapshot.expires_at > 0 &&
          snapshot.expires_at <= now) {
        RemoveDirectory(it->second->directory);
        it = jobs.erase(it);
      } else {
        ++it;
      }
    }
  }

  void Finish(Job& job, MediaJobStatus status, std::string code,
              std::string message) {
    job.snapshot.status = status;
    job.snapshot.error_code = std::move(code);
    job.snapshot.error_message = std::move(message);
    job.snapshot.completed_at = Now();
    job.snapshot.expires_at = job.snapshot.completed_at +
                              static_cast<std::int64_t>(options.ttl.count());
  }

  void Run() {
    std::unique_lock lock(mutex);
    while (true) {
      changed.wait_for(lock, std::chrono::seconds(5),
                       [this] { return stopping || !queue.empty(); });
      Expire();
      if (stopping) {
        // Queued jobs never run; end them so waiters return.
        for (auto& queued : queue)
          Finish(*queued, MediaJobStatus::kCancelled, "cancelled",
                 "the server is stopping");
        queue.clear();
        PublishQueue();
        changed.notify_all();
        return;
      }
      if (queue.empty())
        continue;
      auto job = queue.front();
      queue.pop_front();
      PublishQueue();
      if (job->cancel.load())
        continue;
      job->snapshot.status = MediaJobStatus::kInProgress;
      running_count.store(1, std::memory_order_release);
      changed.notify_all();
      MediaWork work = std::move(job->work);
      lock.unlock();
      Context context(*this, job);
      std::string error;
      bool ok = false;
      try {
        ok = work(context, &error);
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "unknown failure";
      }
      work = {};
      // Nothing may escape the worker thread: it would terminate the server.
      try {
        static const std::map<std::string, std::string, std::less<>> kNone;
        RemoveScratch(job->directory,
                      ok && !job->cancel.load() ? context.published() : kNone);
      } catch (...) {
        // Logging allocates too; a failed cleanup leaves files to expiry.
      }
      lock.lock();
      running_count.store(0, std::memory_order_release);
      if (job->deleted) {
        RemoveDirectory(job->directory);
      } else if (job->cancel.load()) {
        Finish(*job, MediaJobStatus::kCancelled, "cancelled",
               "the job was cancelled");
      } else if (ok) {
        job->snapshot.files = std::move(context.published());
        job->snapshot.phase = "completed";
        Finish(*job, MediaJobStatus::kCompleted, {}, {});
      } else {
        Finish(*job, MediaJobStatus::kFailed, context.error_code(),
               error.empty() ? "the job failed" : error);
      }
      Logger::Info("media", "job=" + job->snapshot.id +
                                " event=finished state=" +
                                std::string(ToString(job->snapshot.status)));
      changed.notify_all();
    }
  }
};

MediaJobStore::MediaJobStore(MediaJobStoreOptions options)
    : impl_(std::make_unique<Impl>()) {
  impl_->options = std::move(options);
  if (!LockRoot(impl_->options.root, &impl_->root_lock,
                &impl_->initialization_error))
    return;
  std::error_code error;
  // Jobs are not recovered across restarts: remove what an earlier process
  // left, and only directories this store marked.
  // One unreadable entry must not fail startup: use the error_code forms.
  std::vector<std::filesystem::path> stale;
  for (std::filesystem::directory_iterator it(impl_->options.root, error), end;
       !error && it != end; it.increment(error)) {
    std::error_code probe;
    if (it->is_directory(probe) &&
        std::filesystem::exists(it->path() / kMarker, probe))
      stale.push_back(it->path());
  }
  if (error)
    Logger::Warn("media", "event=startup_sweep_incomplete root=" +
                              impl_->options.root.string() +
                              " error=" + error.message());
  for (const auto& path : stale)
    RemoveDirectory(path);
  impl_->worker = std::thread([impl = impl_.get()] { impl->Run(); });
}

MediaJobStore::~MediaJobStore() {
  {
    const std::lock_guard lock(impl_->mutex);
    impl_->stopping = true;
    for (auto& [id, job] : impl_->jobs)
      job->cancel.store(true);
  }
  impl_->changed.notify_all();
  if (impl_->worker.joinable())
    impl_->worker.join();
}

bool MediaJobStore::ready() const noexcept {
  return impl_->initialization_error.empty();
}

const std::string& MediaJobStore::initialization_error() const noexcept {
  return impl_->initialization_error;
}

MediaJobCounts MediaJobStore::counts() const noexcept {
  return {.queued = impl_->queued_count.load(std::memory_order_acquire),
          .running = impl_->running_count.load(std::memory_order_acquire)};
}

MediaJobStore::Created MediaJobStore::Create(
    std::string_view prefix, std::string kind, std::string model,
    json::Value metadata, const MediaStage& stage, MediaWork work,
    std::string suffix) {
  if (!ready())
    return {.result = MediaJobResult::kIoError,
            .job = std::nullopt,
            .error = impl_->initialization_error};
  {
    const std::lock_guard lock(impl_->mutex);
    impl_->Expire();
    if (impl_->queue.size() >= impl_->options.queue_capacity)
      return {.result = MediaJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "the media job queue is full"};
  }
  if (suffix.empty())
    suffix = impl_->options.id_factory ? impl_->options.id_factory()
                                       : RandomSuffix();
  auto job = std::make_shared<Impl::Job>();
  job->snapshot.id = std::string(prefix) + "_" + suffix;
  job->snapshot.kind = std::move(kind);
  job->snapshot.model = std::move(model);
  job->snapshot.created_at = impl_->Now();
  job->snapshot.phase = "queued";
  job->snapshot.metadata =
      metadata.is_object() ? std::move(metadata) : json::Value::object();
  job->directory = impl_->options.root / job->snapshot.id;
  job->work = std::move(work);
  std::error_code error;
  // The directory claims the ID: it lives from here until the job is gone.
  const bool claimed = std::filesystem::create_directory(job->directory, error);
  if (!claimed && !error)
    return {.result = MediaJobResult::kExists,
            .job = std::nullopt,
            .error = "job " + job->snapshot.id + " already exists"};
  if (claimed && !std::ofstream(job->directory / kMarker)) {
    error = std::make_error_code(std::errc::io_error);
    RemoveDirectory(job->directory);
  }
  if (error)
    return {.result = MediaJobResult::kIoError,
            .job = std::nullopt,
            .error = "cannot create the job directory: " + error.message()};
  // Staging runs outside the lock: it may copy a large input.
  if (stage) {
    std::string stage_error;
    bool staged = false;
    try {
      staged = stage(job->directory, &stage_error);
    } catch (const std::exception& exception) {
      stage_error = exception.what();
    }
    if (!staged) {
      RemoveDirectory(job->directory);
      return {.result = MediaJobResult::kStageFailed,
              .job = std::nullopt,
              .error = stage_error};
    }
  }
  const std::lock_guard lock(impl_->mutex);
  if (impl_->stopping || impl_->queue.size() >= impl_->options.queue_capacity) {
    RemoveDirectory(job->directory);
    return {.result = MediaJobResult::kQueueFull,
            .job = std::nullopt,
            .error = "the media job queue is full"};
  }
  impl_->jobs.emplace(job->snapshot.id, job);
  impl_->queue.push_back(job);
  impl_->PublishQueue();
  impl_->changed.notify_all();
  Logger::Info("media", "job=" + job->snapshot.id +
                            " event=queued kind=" + job->snapshot.kind +
                            " model=" + job->snapshot.model);
  return {.result = MediaJobResult::kOk, .job = job->snapshot, .error = {}};
}

std::optional<MediaJobSnapshot> MediaJobStore::Get(std::string_view id) {
  const std::lock_guard lock(impl_->mutex);
  impl_->Expire();
  const auto found = impl_->jobs.find(id);
  if (found == impl_->jobs.end())
    return std::nullopt;
  return found->second->snapshot;
}

MediaJobResult MediaJobStore::File(std::string_view id, std::string_view name,
                                   MediaJobFile* file) {
  const std::lock_guard lock(impl_->mutex);
  impl_->Expire();
  const auto found = impl_->jobs.find(id);
  if (found == impl_->jobs.end())
    return MediaJobResult::kNotFound;
  const auto& job = *found->second;
  if (job.snapshot.status != MediaJobStatus::kCompleted)
    return MediaJobResult::kNotReady;
  const auto published = job.snapshot.files.find(name);
  if (published == job.snapshot.files.end())
    return MediaJobResult::kNotFound;
  std::error_code error;
  const auto path = job.directory / published->first;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error)
    return MediaJobResult::kIoError;
  *file = {.path = path, .media_type = published->second, .bytes = bytes};
  return MediaJobResult::kOk;
}

std::optional<MediaJobSnapshot> MediaJobStore::Delete(std::string_view id) {
  const std::lock_guard lock(impl_->mutex);
  const auto found = impl_->jobs.find(id);
  if (found == impl_->jobs.end())
    return std::nullopt;
  auto job = found->second;
  impl_->jobs.erase(found);
  job->cancel.store(true);
  const auto queued = std::ranges::find(impl_->queue, job);
  if (queued != impl_->queue.end())
    impl_->queue.erase(queued);
  impl_->PublishQueue();
  if (job->snapshot.status == MediaJobStatus::kInProgress)
    job->deleted = true;
  else
    RemoveDirectory(job->directory);
  impl_->changed.notify_all();
  return job->snapshot;
}

std::optional<MediaJobSnapshot> MediaJobStore::Wait(
    std::string_view id, std::chrono::steady_clock::time_point deadline,
    const std::function<bool()>& stop) {
  std::unique_lock lock(impl_->mutex);
  while (true) {
    const auto found = impl_->jobs.find(id);
    if (found == impl_->jobs.end())
      return std::nullopt;
    const auto& snapshot = found->second->snapshot;
    if (IsTerminal(snapshot.status) || impl_->stopping ||
        std::chrono::steady_clock::now() >= deadline || (stop && stop()))
      return snapshot;
    // Poll so a disconnected client stops waiting.
    impl_->changed.wait_until(
        lock, std::min(deadline, std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(100)));
  }
}

}  // namespace gufo::server
