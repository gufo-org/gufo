// Runs fixed scenarios through the media job store, the media jobs, their HTTP
// routes, the FFmpeg calls and the media launches of `gufo serve`, with
// injected runners, providers and FFmpeg programs, and compares the
// transcript with media_scenarios.golden. The golden was recorded from the
// C++ service and launch that the gufo-media-service crate replaced. `--record`
// prints a new one.
//
// Started by itself as FFmpeg or FFprobe (`GUFO_MEDIA_SCENARIO_FAKE` names a
// directory), this program records its arguments and answers from that
// directory instead.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/media/media_service/cpp/media_serve_launch.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/serve_scenario.hpp"

namespace {

namespace ext = gufo::ext;
namespace media = gufo::ext::experimental;
namespace fs = std::filesystem;
namespace json = gufo::json;
namespace server = gufo::server;
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;
using gufo::test::Write;
using server::MediaJobContext;
using server::MediaJobStore;
using server::MediaService;
using Cancel = ext::CancellationCheck;
using namespace std::chrono_literals;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

/// Takes stderr and the log while it lives.
class Capture {
public:
  Capture()
      : cerr_(std::cerr.rdbuf(text_.rdbuf())),
        clog_(std::clog.rdbuf(text_.rdbuf())) {}
  ~Capture() {
    std::cerr.rdbuf(cerr_);
    std::clog.rdbuf(clog_);
  }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  std::string str() const { return text_.str(); }

private:
  std::ostringstream text_;
  std::streambuf* cerr_;
  std::streambuf* clog_;
};

std::string Outcome(const std::function<std::string()>& call) {
  try {
    return call();
  } catch (const std::invalid_argument& error) {
    return std::string("invalid_argument: ") + error.what();
  } catch (const std::runtime_error& error) {
    return std::string("runtime_error: ") + error.what();
  } catch (const std::exception& error) {
    return std::string("exception: ") + error.what();
  } catch (...) {
    return "something else";
  }
}

void Record(std::string_view name, const std::function<std::string()>& call) {
  transcript << name << ": " << Outcome(call) << '\n';
}

/// `text` without the scratch directory.
std::string Clean(std::string text, const fs::path& base) {
  for (const std::string& root : {base.string(), base.generic_string()})
    for (auto at = text.find(root); at != std::string::npos;
         at = text.find(root))
      text.replace(at, root.size(), "<base>");
  std::ranges::replace(text, '\\', '/');
  return text;
}

std::string Read(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

std::string Hash(std::string_view bytes) {
  return gufo::crypto::Sha256Hex(
             std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                       bytes.size()))
      .substr(0, 16);
}

/// The names in `directory`, sorted.
std::string List(const fs::path& directory) {
  std::vector<std::string> names;
  std::error_code error;
  for (fs::directory_iterator it(directory, error), end; !error && it != end;
       it.increment(error))
    names.push_back(it->path().filename().string());
  std::ranges::sort(names);
  std::string out = fs::exists(directory) ? "" : " (gone)";
  for (const auto& name : names)
    out += ' ' + name;
  return out;
}

/// A job as its route shows it. The route gives no media types: the files' own
/// routes do.
struct JobView {
  std::string id;
  std::string status;
  std::string model;
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string phase;
  std::int64_t completed{0};
  std::int64_t total{0};
  std::string error_code;
  std::string error_message;
  json::Value metadata = json::Value::object();
  std::vector<std::string> files;

  bool terminal() const {
    return status != "queued" && status != "in_progress";
  }
};

/// `real_clock` hides the times and keeps the TTL.
std::string Show(const JobView& job, bool real_clock = false) {
  std::ostringstream out;
  out << job.id << " model=" << job.model << ' ' << job.status << " phase='"
      << job.phase << "' " << job.completed << '/' << job.total;
  if (real_clock)
    out << " created=" << (job.created_at > 0)
        << " completed=" << (job.completed_at >= job.created_at)
        << " ttl=" << job.expires_at - job.completed_at;
  else
    out << " created=" << job.created_at << " completed=" << job.completed_at
        << " expires=" << job.expires_at;
  if (!job.error_code.empty() || !job.error_message.empty())
    out << " error=" << job.error_code << " '" << job.error_message << '\'';
  out << " metadata=" << job.metadata.dump() << " files=[";
  for (const auto& name : job.files)
    out << ' ' << name;
  out << " ]";
  return out.str();
}

/// Nothing when the route finds no job.
std::optional<JobView> Find(const MediaJobStore& store, std::string_view id) {
  if (!store.ready())
    return std::nullopt;
  const auto response = gufo::test::HandleJobRoute(store, "GET", id);
  if (response.status == 404)
    return std::nullopt;
  if (response.status != 200)
    throw std::runtime_error(response.body);
  const auto body = json::parse(response.body);
  const auto count = [](const json::Value& value) {
    return static_cast<std::int64_t>(value.as_double());
  };
  const auto field = [&](const char* name) { return *body.find(name); };
  JobView job;
  job.id = field("id").str();
  job.status = field("status").str();
  job.model = field("model").str();
  job.created_at = count(field("created_at"));
  job.completed_at = count(field("completed_at"));
  job.expires_at = count(field("expires_at"));
  if (const auto error = field("error"); !error.is_null()) {
    job.error_code = error.member_str("code");
    job.error_message = error.member_str("message");
  }
  const auto own = field("gufo");
  for (const auto& [name, value] : own.members()) {
    if (name == "phase")
      job.phase = value.str();
    else if (name == "completed")
      job.completed = count(value);
    else if (name == "total")
      job.total = count(value);
    else if (name == "files")
      for (const auto& file : value.items())
        job.files.push_back(file.str());
    else
      job.metadata[name] = value;
  }
  return job;
}

/// Whether the route deleted the job.
bool Delete(const MediaJobStore& store, std::string_view id) {
  return gufo::test::HandleJobRoute(store, "DELETE", id).status == 200;
}

void DeleteFound(const MediaJobStore& store, std::string_view id) {
  if (!Delete(store, id))
    throw std::runtime_error("no such job");
}

/// The job once it ended. Its log line is written by then: the last look takes
/// the store's lock, which the worker holds until it logged.
JobView Ended(const MediaJobStore& store, std::string_view id) {
  for (int i = 0; i < 20'000; ++i) {
    const auto job = Find(store, id);
    if (!job)
      throw std::runtime_error("no such job");
    if (job->terminal())
      return Find(store, id).value();
    std::this_thread::sleep_for(1ms);
  }
  throw std::runtime_error("the job did not end within 20 s");
}

std::string_view Name(server::MediaJobResult result) {
  using enum server::MediaJobResult;
  switch (result) {
    case kOk:
      return "ok";
    case kQueueFull:
      return "queue_full";
    case kNotFound:
      return "not_found";
    case kNotReady:
      return "not_ready";
    case kExists:
      return "exists";
    case kStageFailed:
      return "stage_failed";
    case kIoError:
      return "io_error";
  }
  return "?";
}

/// Holds work until it is opened.
class Gate {
public:
  void Enter() {
    std::unique_lock lock(mutex_);
    ++entered_;
    changed_.notify_all();
    changed_.wait(lock, [this] { return open_; });
  }
  void WaitEntered(int count = 1) {
    std::unique_lock lock(mutex_);
    if (!changed_.wait_for(lock, 20s, [&] { return entered_ >= count; }))
      throw std::runtime_error("the work never started");
  }
  void Open() {
    const std::lock_guard lock(mutex_);
    open_ = true;
    changed_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  int entered_{0};
  bool open_{false};
};

template<typename Condition>
void Until(Condition condition) {
  for (int i = 0; i < 20'000 && !condition(); ++i)
    std::this_thread::sleep_for(1ms);
  if (!condition())
    throw std::runtime_error("nothing happened within 20 s");
}

// ---- The job store ----

struct Store {
  explicit Store(fs::path directory, std::size_t capacity = 4)
      : root(std::move(directory)),
        store({.root = root,
               .queue_capacity = capacity,
               .ttl = 10s,
               .id_factory = [this] { return "made" + std::to_string(++ids); },
               .now = [this] { return now.load(); }}) {}

  server::MediaJobStore::Created Create(server::MediaWork work,
                                        std::string suffix = {},
                                        server::MediaStage stage = {},
                                        json::Value metadata = {}) {
    return store.Create("job", "object", "model", std::move(metadata), stage,
                        std::move(work), std::move(suffix));
  }
  std::string Counts() const {
    const auto counts = store.counts();
    return "queued=" + std::to_string(counts.queued) +
           " running=" + std::to_string(counts.running);
  }
  std::string Get(std::string_view id) {
    const auto job = Find(store, id);
    return job ? Show(*job) : "none";
  }
  /// Waits for the end of a job; its log line is written by then.
  std::string End(std::string_view id) { return Show(Ended(store, id)); }
  std::string File(std::string_view id, std::string_view name) {
    server::MediaJobFile file;
    const auto result = store.File(id, name, &file);
    std::string out(Name(result));
    if (result == server::MediaJobResult::kOk)
      out += ' ' + fs::relative(file.path, root).generic_string() + ' ' +
             file.media_type + ' ' + std::to_string(file.bytes);
    return out;
  }

  fs::path root;
  int ids{0};
  std::atomic<std::int64_t> now{1000};
  MediaJobStore store;
};

std::string Show(const server::MediaJobStore::Created& created) {
  return std::string(Name(created.result)) + " '" + created.error + "' " +
         (created.job ? created.job->id + " created=" +
                            std::to_string(created.job->created_at) +
                            " metadata=" + created.job->metadata.dump()
                      : "no job");
}

bool Nothing(MediaJobContext&, std::string*) {
  return true;
}

void Jobs(const fs::path& base) {
  Section("jobs");
  std::string log;
  {
    const Capture capture;
    Store jobs(base / "store");
    transcript << "ready=" << jobs.store.ready() << " error='"
               << jobs.store.initialization_error() << "' " << jobs.Counts()
               << " root:" << List(jobs.root) << '\n';

    auto metadata = json::Value::object();
    metadata["seed"] = 1.0;
    metadata["name"] = "a";
    // What the worker saw; printed once the job ended.
    std::ostringstream notes;
    transcript
        << "create: "
        << Show(jobs.Create(
               [&](MediaJobContext& context, std::string* error) {
                 const auto& directory = context.directory();
                 notes << "work: in "
                       << fs::relative(directory, jobs.root).generic_string()
                       << " cancelled=" << context.cancelled()
                       << " files:" << List(directory) << " error='" << *error
                       << "'\n";
                 jobs.now = 1005;
                 notes << "progress=" << context.Progress("step", 1, 4) << '\n';
                 Write(directory / "content", "the content");
                 Write(directory / "unpublished", "x");
                 Write(directory / "scratch" / "deep" / "file", "x");
                 auto members = json::Value::object();
                 members["seed"] = 2.0;
                 members["added"] = json::Value::array();
                 context.SetMetadata(members);
                 context.SetMetadata(json::Value("not an object"));
                 context.Publish("content", "text/first");
                 context.Publish("content", "text/plain");
                 context.Publish("absent", "text/none");
                 context.SetErrorCode("unused");
                 *error = "unused";
                 return true;
               },
               "one",
               [&](const fs::path& directory, std::string*) {
                 Write(directory / "input", "staged");
                 transcript << "stage: files:" << List(directory) << ' '
                            << jobs.Counts() << '\n';
                 return true;
               },
               metadata))
        << '\n';
    const auto ended = jobs.End("job_one");
    transcript << notes.str() << "end: " << ended << '\n'
               << "kept:" << List(jobs.root / "job_one") << '\n';
    for (const char* name : {"content", "absent", "unpublished", ""})
      transcript << "file '" << name << "': " << jobs.File("job_one", name)
                 << '\n';
    transcript << "file of no job: " << jobs.File("job_two", "content") << '\n'
               << "the same ID: " << Show(jobs.Create(Nothing, "one")) << '\n';

    // The work goes once it returned: it can hold a decoded upload.
    auto held = std::make_shared<int>(1);
    const std::weak_ptr<int> input = held;
    static_cast<void>(jobs.Create(
        [held = std::move(held)](MediaJobContext&, std::string*) {
          return held != nullptr;
        },
        "held"));
    static_cast<void>(jobs.End("job_held"));
    transcript << "its input is freed: " << input.expired() << '\n';
    DeleteFound(jobs.store, "job_held");

    // Failures.
    transcript << "metadata that is no object: "
               << Show(jobs.Create(
                      [](MediaJobContext& context, std::string* error) {
                        context.Publish("content", "text/plain");
                        Write(context.directory() / "content", "partial");
                        *error = "the reason";
                        return false;
                      },
                      {}, {}, json::Value("text")))
               << '\n'
               << "failed: " << jobs.End("job_made1") << '\n'
               << "kept:" << List(jobs.root / "job_made1") << '\n'
               << "file: " << jobs.File("job_made1", "content") << '\n';
    const auto fails = [&](std::string_view name, server::MediaWork work) {
      const auto created = jobs.Create(std::move(work));
      transcript << name << ": " << jobs.End(created.job->id) << '\n';
    };
    fails("no reason", [](MediaJobContext&, std::string*) { return false; });
    fails("a code", [](MediaJobContext& context, std::string* error) {
      context.SetErrorCode("first");
      context.SetErrorCode("invalid_input");
      *error = "bad video";
      return false;
    });
    fails("an empty code", [](MediaJobContext& context, std::string*) {
      context.SetErrorCode("");
      return false;
    });
    fails("throws", [](MediaJobContext&, std::string* error) -> bool {
      *error = "replaced";
      throw std::runtime_error("thrown");
    });
    fails("throws nothing known",
          [](MediaJobContext&, std::string*) -> bool { throw 5; });
    fails("throws an empty message",
          [](MediaJobContext&, std::string*) -> bool {
            throw std::runtime_error("");
          });
    transcript << "refused stage: "
               << Show(jobs.Create(
                      Nothing, "stage",
                      [](const fs::path& directory, std::string* error) {
                        Write(directory / "input", "x");
                        *error = "no space";
                        return false;
                      }))
               << '\n'
               << "its directory:" << List(jobs.root / "job_stage") << '\n'
               << "stage that throws: "
               << Show(jobs.Create(Nothing, "stage",
                                   [](const fs::path&, std::string*) -> bool {
                                     throw std::runtime_error("stage threw");
                                   }))
               << '\n'
               << "after both: " << jobs.Counts() << '\n';
    fs::create_directories(jobs.root / "job_foreign");
    transcript << "a directory of the same name: "
               << Show(jobs.Create(Nothing, "foreign")) << '\n';
    transcript << "an ID below no directory: "
               << (jobs.Create(Nothing, "missing/below").result ==
                   server::MediaJobResult::kIoError)
               << '\n';
    log = capture.str();
  }
  RecordLog(std::move(log), base);
  transcript << "after the store:" << List(base / "store") << '\n';
}

void Queue(const fs::path& base) {
  Section("queue and cancellation");
  std::string log;
  {
    const Capture capture;
    Store jobs(base / "queue", 2);
    auto gate = std::make_shared<Gate>();
    std::atomic<bool> saw_cancel{false};
    std::ostringstream notes;
    (void)jobs.Create(
        [&, gate](MediaJobContext& context, std::string*) {
          context.Progress("half", 1, 2);
          Write(context.directory() / "content", "x");
          context.Publish("content", "text/plain");
          gate->Enter();
          saw_cancel = context.cancelled();
          notes << "running job: cancelled=" << context.cancelled()
                << " progress=" << context.Progress("late", 2, 2)
                << " directory:" << List(context.directory()) << '\n';
          return true;
        },
        "a");
    gate->WaitEntered();
    transcript << "running: " << jobs.Get("job_a") << '\n'
               << jobs.Counts() << '\n'
               << "file of a running job: " << jobs.File("job_a", "content")
               << '\n';
    transcript << "b: " << Show(jobs.Create(Nothing, "b")) << '\n';
    transcript << "c: " << Show(jobs.Create(Nothing, "c")) << '\n';
    transcript << "file of a queued job: " << jobs.File("job_b", "content")
               << '\n';
    int staged = 0;
    transcript << "d: "
               << Show(jobs.Create(Nothing, "d",
                                   [&](const fs::path&, std::string*) {
                                     ++staged;
                                     return true;
                                   }))
               << " staged=" << staged
               << " directory:" << List(jobs.root / "job_d") << '\n';
    // An ID the store holds is reported only when the queue has room.
    transcript << "b again: " << Show(jobs.Create(Nothing, "b")) << '\n';

    transcript << "delete b: " << Delete(jobs.store, "job_b") << ' '
               << jobs.Counts() << " directory:" << List(jobs.root / "job_b")
               << '\n';
    transcript << "delete b again: " << Delete(jobs.store, "job_b") << '\n';
    // The queue filled while the input was staged.
    transcript << "filled while staging: "
               << Show(jobs.Create(Nothing, "e",
                                   [&](const fs::path&, std::string*) {
                                     transcript
                                         << "b with room: "
                                         << Show(jobs.Create(Nothing, "b"))
                                         << '\n';
                                     return true;
                                   }))
               << " directory:" << List(jobs.root / "job_e") << '\n';

    // The running job goes from the list now and from the disk later.
    transcript << "delete a: " << Delete(jobs.store, "job_a") << ' '
               << jobs.Counts() << " directory:" << List(jobs.root / "job_a")
               << '\n'
               << "get a: " << jobs.Get("job_a") << '\n'
               << "a while its files remain: "
               << Name(jobs.Create(Nothing, "a").result) << '\n';
    gate->Open();
    const auto ended = jobs.End("job_c");
    transcript << notes.str() << "c: " << ended << '\n';
    transcript << "b: " << jobs.End("job_b") << '\n';
    transcript << "saw the cancellation=" << saw_cancel
               << " a:" << List(jobs.root / "job_a") << ' ' << jobs.Counts()
               << '\n';
    // A deleted job's ID is free once its files are gone.
    transcript << "a: " << Show(jobs.Create(Nothing, "a")) << '\n';
    transcript << "a: " << jobs.End("job_a") << '\n';
    log = capture.str();
  }
  RecordLog(std::move(log), base);
}

void Expiry(const fs::path& base) {
  Section("expiry");
  const Capture quiet;
  Store jobs(base / "expiry");
  for (const char* id : {"a", "b", "c", "d", "e"}) {
    (void)jobs.Create(
        [](MediaJobContext& context, std::string*) {
          Write(context.directory() / "content", "x");
          context.Publish("content", "text/plain");
          return true;
        },
        id);
    (void)jobs.End("job_" + std::string(id));
    ++jobs.now;
  }
  // Their times are 1000 to 1004, the TTL 10 s. Every request sweeps.
  jobs.now = 1009;
  transcript << "before: " << jobs.Get("job_a") << '\n';
  jobs.now = 1010;
  transcript << "get at the expiry: " << jobs.Get("job_a")
             << List(jobs.root / "job_a") << '\n';
  jobs.now = 1011;
  transcript << "file at the expiry: " << jobs.File("job_b", "content")
             << List(jobs.root / "job_b") << '\n';
  jobs.now = 1012;
  transcript << "create on an expired ID: " << Show(jobs.Create(Nothing, "c"))
             << '\n';
  transcript << "the new c: " << jobs.End("job_c") << '\n';
  jobs.now = 1014;
  transcript << "delete at the expiry: " << Delete(jobs.store, "job_e")
             << List(jobs.root / "job_e") << '\n';
}

void Shutdown(const fs::path& base) {
  Section("shutdown");
  std::string log;
  std::future<std::string> waiting;
  {
    const Capture capture;
    auto jobs = std::make_unique<Store>(base / "shutdown");
    auto gate = std::make_shared<Gate>();
    (void)jobs->Create(
        [gate](MediaJobContext& context, std::string* error) {
          gate->Enter();
          while (context.Progress("poll", 0, 0))
            std::this_thread::sleep_for(1ms);
          Write(context.directory() / "partial", "x");
          *error = "stopped by the server";
          return false;
        },
        "running");
    gate->WaitEntered();
    bool released = false;
    auto held =
        std::shared_ptr<bool>(&released, [](bool* flag) { *flag = true; });
    (void)jobs->Create(
        [held](MediaJobContext&, std::string*) {
          transcript << "a queued job ran\n";
          return true;
        },
        "queued");
    held.reset();
    transcript << "before: " << jobs->Counts() << " released=" << released
               << '\n';
    gate->Open();
    // Wait() returns once the store stops; the server joins its connections
    // before it drops the store, so nothing waits here.
    jobs.reset();
    transcript << "released=" << released << " root:" << List(base / "shutdown")
               << "\nrunning:" << List(base / "shutdown" / "job_running")
               << "\nqueued:" << List(base / "shutdown" / "job_queued") << '\n';
    log = capture.str();
  }
  RecordLog(std::move(log), base);

  // The next store removes what a store marked, and nothing else.
  Write(base / "shutdown" / "job_foreign" / "file", "x");
  Write(base / "shutdown" / "file", "x");
  Write(base / "shutdown" / "job_marker_directory" / ".gufo-media-job" / "x",
        "x");
  {
    const Capture capture;
    Store jobs(base / "shutdown");
    transcript << "the next store:" << List(jobs.root) << '\n';
    // The store holds its root.
    std::string error;
    const bool free = server::CheckMediaJobRoot(jobs.root, &error);
    transcript << "check: " << free << ' '
               << std::regex_replace(Clean(error, base),
                                     std::regex("process \\d+"), "process N")
               << '\n';
    Store second(jobs.root);
    const auto created = second.Create(Nothing, "x");
    transcript << "a second store: ready=" << second.store.ready() << ' '
               << std::regex_replace(Clean(Show(created), base),
                                     std::regex("process \\d+"), "process N")
               << ' ' << second.Counts() << ' ' << second.Get("job_x") << '\n';
    log = capture.str();
  }
  RecordLog(std::move(log), base);
  std::string error;
  transcript << "check a free root: "
             << server::CheckMediaJobRoot(base / "shutdown", &error) << error
             << '\n';
  transcript << "check creates the root: "
             << server::CheckMediaJobRoot(base / "new" / "root", &error)
             << error << List(base / "new" / "root") << '\n';
  Write(base / "plain-file", "x");
  const bool usable =
      server::CheckMediaJobRoot(base / "plain-file" / "r", &error);
  transcript << "a root below a file: " << usable << ' '
             << Clean(error, base).substr(0, 48) << '\n';
}

void RandomIds(const fs::path& base) {
  Section("random IDs");
  const Capture quiet;
  MediaJobStore store({.root = base / "random", .id_factory = {}, .now = {}});
  std::vector<std::string> ids;
  for (int i = 0; i < 3; ++i) {
    const auto job = store.Create("audio", "object", "m", {}, {}, Nothing).job;
    transcript << std::regex_match(job->id, std::regex("audio_[0-9a-f]{24}"));
    ids.push_back(job->id);
    (void)Ended(store, job->id);
  }
  std::ranges::sort(ids);
  transcript << " distinct=" << (std::ranges::adjacent_find(ids) == ids.end())
             << ' ' << Show(Find(store, ids.front()).value(), true).substr(30)
             << '\n';
}

// ---- WAV and media types ----

void Wav() {
  Section("WAV");
  const auto wav = [](std::string_view name, media::MediaAudio audio) {
    transcript << name << ':';
    for (const bool float32 : {false, true}) {
      const auto bytes = server::EncodeMediaWav(audio, float32);
      transcript << ' ' << bytes.size() << ' ';
      for (const unsigned char byte : bytes.substr(0, 80)) {
        constexpr std::string_view kHex = "0123456789abcdef";
        transcript << kHex[byte >> 4U] << kHex[byte & 15U];
      }
    }
    transcript << '\n';
  };
  const std::vector<float> samples = {
      0.0F,  -0.0F, 1.0F,  -1.0F,           1.5F,
      -7.0F, 0.5F,  -0.5F, 1.0F / 65534.0F, -1.0F / 65534.0F,
      0.1F,  1e-40F};
  wav("mono", {48000, 1, samples});
  wav("stereo", {44100, 2, samples});
  wav("eight channels", {192000, 8, std::vector<float>(8, 0.25F)});
  wav("empty", {48000, 2, {}});
  wav("no channels", {48000, 0, samples});
  wav("nine channels", {48000, 9, std::vector<float>(9, 0.0F)});
  wav("no rate", {0, 1, samples});
  wav("half a frame", {48000, 2, std::vector<float>(3, 0.0F)});
  wav("not a number", {48000, 1, {0.0F, kNan}});
  wav("infinite", {48000, 1, {kInf}});
  // Rounding over the whole range, away from zero at halves.
  media::MediaAudio ramp{16000, 1, {}};
  for (int i = -70000; i <= 70000; ++i)
    ramp.samples.push_back(static_cast<float>(i) / 65534.0F);
  for (const bool float32 : {false, true})
    transcript << "ramp: " << Hash(server::EncodeMediaWav(ramp, float32))
               << '\n';
  for (const auto capability : {server::MediaCapability::kAudioGeneration,
                                server::MediaCapability::kFramePostprocess,
                                server::MediaCapability::kObjectGeneration})
    transcript << CapabilityName(capability) << ' '
               << MediaSubcommand(capability) << ' '
               << (server::MediaProviderCapability(capability) ==
                           ext::Capability::kAudioGeneration
                       ? "audio"
                       : "other")
               << '\n';
}

// ---- Fake runners ----

std::string ShowOptions(const ext::ParsedOptions& options) {
  std::string out;
  for (const auto& [name, value] : options) {
    out += ' ' + name + '=';
    if (const auto* number = std::get_if<std::int64_t>(&value))
      out += std::to_string(*number);
    else if (const auto* flag = std::get_if<bool>(&value))
      out += *flag ? "true" : "false";
    else if (const auto* text = std::get_if<std::string>(&value))
      out += fs::path(*text).filename().string();
    else
      out += "?";
  }
  return out;
}

struct AudioRunner final : media::AudioGenerationRunner {
  media::AudioGenerationCapabilities capabilities;
  std::function<bool(const media::AudioGenerationRequest&, const Cancel&,
                     const media::MediaProgress&, media::AudioGenerationResult*,
                     std::string*)>
      answer;
  std::function<bool(const media::AudioGenerationRequest&, std::string*,
                     std::string*)>
      validate;
  std::uint32_t rate{1000};
  std::uint32_t channels{2};
  std::string id{"fake-audio"};
  bool lost{false};

  bool Generate(const media::AudioGenerationRequest& request,
                const Cancel& cancelled, const media::MediaProgress& progress,
                media::AudioGenerationResult* result,
                std::string* error) override {
    transcript << "  generate kind=" << static_cast<int>(request.kind)
               << " prompt='" << request.prompt
               << "' duration=" << request.duration_seconds.value_or(-1)
               << " plan=" << request.plan_only;
    if (request.video) {
      transcript << " video=" << request.video->fps << "fps";
      for (const auto& frame : request.video->frames)
        transcript << ' ' << frame.width << 'x' << frame.height << ':'
                   << Hash({reinterpret_cast<const char*>(frame.rgba.data()),
                            frame.rgba.size()});
    }
    transcript << ShowOptions(request.options) << '\n';
    return answer(request, cancelled, progress, result, error);
  }
  media::AudioGenerationCapabilities Capabilities() const override {
    return capabilities;
  }
  bool ValidateRequest(const media::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    return !validate || validate(request, field, error);
  }
  std::uint32_t SampleRate() const override { return rate; }
  std::uint32_t Channels() const override { return channels; }
  std::string ModelId() const override { return id; }
  bool DeviceLost() const override { return lost; }
};

struct FrameRunner final : media::FramePostprocessRunner {
  media::FramePostprocessCapabilities capabilities;
  /// What fails, by call: "prepare", "upscale", "interpolate", or a wrong
  /// answer: "size", "count", "bytes", "throw".
  std::string fault;
  std::function<void()> on_frame;
  /// The check of the last frame, which a runner may keep.
  Cancel kept;
  bool lost{false};

  media::FramePostprocessCapabilities Capabilities() const override {
    return capabilities;
  }
  bool Prepare(int width, int height, const ext::ParsedOptions& options,
               std::string* error) override {
    transcript << "  prepare " << width << 'x' << height << ShowOptions(options)
               << '\n';
    if (fault == "prepare") {
      *error = "cannot plan";
      return false;
    }
    return fault != "prepare without a reason";
  }
  bool Upscale(const ext::ImageBuffer& input, int factor,
               const ext::ParsedOptions&, const Cancel& cancelled,
               ext::ImageBuffer* output, std::string* error) override {
    transcript << "  upscale " << static_cast<int>(input.rgba[0]) << " x"
               << factor << " cancelled=" << (cancelled && cancelled())
               << " output=" << output->width << ':' << output->rgba.size()
               << '\n';
    kept = cancelled;
    if (on_frame)
      on_frame();
    if (fault == "upscale") {
      *error = "no memory";
      return false;
    }
    if (fault == "upscale without a reason")
      return false;
    if (fault == "throw")
      throw std::runtime_error("the runner threw");
    output->width = input.width * factor + (fault == "size" ? 1 : 0);
    output->height = input.height * factor;
    output->rgba.assign(
        static_cast<std::size_t>(output->width) * output->height * 4 -
            (fault == "bytes" ? 1 : 0),
        input.rgba[0]);
    return true;
  }
  bool Interpolate(const ext::ImageBuffer& first,
                   const ext::ImageBuffer& second, std::span<const float> times,
                   const ext::ParsedOptions&, const Cancel& cancelled,
                   std::vector<ext::ImageBuffer>* output,
                   std::string* error) override {
    kept = cancelled;
    transcript << "  interpolate " << static_cast<int>(first.rgba[0]) << ".."
               << static_cast<int>(second.rgba[0]) << " at";
    for (const float time : times)
      transcript << ' ' << time;
    transcript << " output=" << output->size() << '\n';
    if (on_frame)
      on_frame();
    if (fault == "interpolate") {
      *error = "no memory";
      return false;
    }
    for (const float time : times) {
      ext::ImageBuffer frame = first;
      std::ranges::fill(
          frame.rgba,
          static_cast<std::uint8_t>(std::lround(
              first.rgba[0] + time * (second.rgba[0] - first.rgba[0]))));
      if (fault == "size")
        ++frame.width;
      if (fault == "bytes")
        frame.rgba.pop_back();
      output->push_back(std::move(frame));
    }
    if (fault == "count")
      output->pop_back();
    return true;
  }
  std::string ModelId() const override { return "fake-frames"; }
  bool DeviceLost() const override { return lost; }
};

struct ObjectRunner final : media::ObjectGenerationRunner {
  media::ObjectGenerationCapabilities capabilities{
      .prompt = media::MediaSupport::kRequired,
      .image = media::MediaSupport::kOptional,
      .seed = true,
      .steps = true,
      .guidance = true,
      .formats = {"glb", "stl"},
      .request_options = {}};
  std::function<bool(const Cancel&, const media::MediaProgress&,
                     media::ObjectGenerationResult*, std::string*)>
      answer = [](const Cancel&, const media::MediaProgress& progress,
                  media::ObjectGenerationResult* result, std::string*) {
        progress("mesh", 1, 1);
        result->data = {'g', 'l', 0, 255};
        return true;
      };
  // The test sets it while the server runs.
  std::atomic<bool> lost{false};
  /// Off while other threads write the transcript.
  bool record{true};

  bool Generate(const media::ObjectGenerationRequest& request,
                const Cancel& cancelled, const media::MediaProgress& progress,
                media::ObjectGenerationResult* result,
                std::string* error) override {
    if (record)
      transcript << "  generate prompt='" << request.prompt
                 << "' format=" << request.format
                 << " steps=" << request.steps.value_or(-1)
                 << ShowOptions(request.options) << '\n';
    return answer(cancelled, progress, result, error);
  }
  media::ObjectGenerationCapabilities Capabilities() const override {
    return capabilities;
  }
  bool DeviceLost() const override { return lost; }
};

// ---- Jobs on a fake video codec ----

/// Writes the frames it is given; every call is recorded.
struct VideoIo final : server::MediaVideoIo {
  fs::path base;
  server::MediaVideoInfo info{2, 1, 10.0, 3, true};
  /// Values of the decoded frames; fewer than `info.frames` ends early.
  std::vector<std::uint8_t> frames{10, 20, 30};
  std::string fault;

  bool Decode(const fs::path& input,
              const server::MediaVideoDecodeOptions& options,
              const fs::path& raw, server::MediaVideoInfo* out,
              std::string* error,
              const std::function<bool()>& /*is_cancelled*/) override {
    transcript << "  decode " << Name(input) << " -> " << Name(raw)
               << " fps=" << options.fps << " max=" << options.max_width << 'x'
               << options.max_height << " limits=" << options.limits.max_frames
               << ',' << options.limits.max_frame_pixels << ','
               << options.limits.max_total_pixels << '\n';
    if (fault == "decode") {
      *error = "not a video";
      return false;
    }
    if (fault == "decode throws")
      throw std::runtime_error("the codec threw");
    std::ofstream file(raw, std::ios::binary);
    for (const auto value : frames)
      file << std::string(static_cast<std::size_t>(info.width) *
                              static_cast<std::size_t>(info.height) * 4,
                          static_cast<char>(value));
    *out = info;
    return true;
  }
  bool Encode(const fs::path& raw, int width, int height, double fps,
              const fs::path& audio_source, const fs::path& output,
              std::string* error,
              const std::function<bool()>& /*is_cancelled*/) override {
    const auto bytes = Read(raw);
    transcript << "  encode " << Name(raw) << ' ' << width << 'x' << height
               << " fps=" << fps << " audio='" << Name(audio_source) << "' -> "
               << Name(output) << " frames:";
    const auto frame =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4;
    for (std::size_t at = 0; at + frame <= bytes.size(); at += frame)
      transcript << ' '
                 << static_cast<int>(static_cast<unsigned char>(bytes[at]));
    transcript << " of " << bytes.size()
               << " files:" << List(output.parent_path()) << '\n';
    if (fault == "encode") {
      *error = "ffmpeg exited with status 1";
      return false;
    }
    Write(output, "MP4 " + Hash(bytes));
    return true;
  }
  bool ReplaceAudio(const fs::path& video, const fs::path& audio_wav,
                    const fs::path& output, std::string* error,
                    const std::function<bool()>& /*is_cancelled*/) override {
    transcript << "  replace audio of " << Name(video) << " by "
               << Name(audio_wav) << ' ' << fs::file_size(audio_wav) << " -> "
               << Name(output) << '\n';
    if (fault == "encode") {
      *error = "ffmpeg exited with status 1";
      return false;
    }
    Write(output, "MP4 with audio");
    return true;
  }

private:
  static std::string Name(const fs::path& path) {
    return path.filename().string();
  }
};

/// Creates the job, waits for it and records it with what it left.
void Run(std::string_view name, MediaService& service, server::MediaWork work,
         bool video_input = false) {
  static int number = 0;
  const std::string suffix = std::to_string(++number);
  transcript << name << ":\n";
  auto& store = service.store();
  const auto created = store.Create(
      "job", "object", service.model_id(), {},
      [&](const fs::path& directory, std::string*) {
        if (video_input)
          Write(directory / "input-video", "upload");
        return true;
      },
      std::move(work), suffix);
  if (!created.job)
    throw std::runtime_error(created.error);
  const auto job = Ended(store, created.job->id);
  auto shown = Show(job, true);
  transcript << "  " << shown.substr(shown.find(' ') + 1) << '\n';
  for (const auto& file : job.files) {
    server::MediaJobFile found;
    if (store.File(job.id, file, &found) != server::MediaJobResult::kOk) {
      transcript << "  " << file << " cannot be read\n";
      continue;
    }
    const auto bytes = Read(found.path);
    transcript << "  " << file << ": " << found.media_type << ' ' << found.bytes
               << ' '
               << (bytes.size() < 60 && !bytes.starts_with("RIFF")
                       ? std::regex_replace(bytes, std::regex("[^ -~]"), ".")
                       : Hash(bytes))
               << '\n';
  }
}

server::MediaServiceOptions Options(const fs::path& root,
                                    std::shared_ptr<VideoIo> io) {
  return {.storage_root = root,
          .ttl = 60s,
          .queue_capacity = 4,
          .model_id = {},
          .default_model_id = "default",
          .model_aliases = {"alias"},
          .video_io = std::move(io),
          .video_limits = {}};
}

void AudioJobs(const fs::path& base) {
  Section("audio jobs");
  const Capture quiet;
  auto io = std::make_shared<VideoIo>();
  auto owned = std::make_unique<AudioRunner>();
  auto& runner = *owned;
  runner.capabilities.score_output = true;
  runner.capabilities.plan_only = true;
  runner.capabilities.video = media::MediaSupport::kOptional;
  runner.capabilities.video_format = {4.0, 64, 32};
  runner.capabilities.max_seconds = 30;
  MediaService service(std::move(owned), Options(base / "audio", io));

  media::AudioGenerationResult result;
  const auto answer = [&](const auto&, const Cancel& cancelled,
                          const media::MediaProgress& progress,
                          media::AudioGenerationResult* out, std::string*) {
    transcript << "  progress=" << progress("sing", 3, 4)
               << " cancelled=" << cancelled() << '\n';
    *out = result;
    return true;
  };
  runner.answer = answer;
  const media::MediaAudio tone{1000, 2, std::vector<float>(3000, 0.25F)};
  server::AudioJob job;
  job.request.prompt = "a song";
  job.request.duration_seconds = 1.5;
  const auto run = [&](std::string_view name, const server::AudioJob& with) {
    Run(
        name, service,
        [&service, with](MediaJobContext& context, std::string* error) {
          return RunAudioJob(service, with, context, error);
        },
        with.video_input);
  };
  const auto with = [&](std::string_view name, auto change) {
    result = {.audio = tone,
              .score = {},
              .score_format = {},
              .finish = {},
              .seed = {},
              .telemetry_json = {}};
    auto changed = job;
    change(changed, result);
    run(name, changed);
  };
  with("wav", [](auto&, auto&) {});
  with("float wav", [](auto& job, auto&) { job.float32 = true; });
  with("score, seed and telemetry", [](auto&, auto& result) {
    result.score = "X:1\nK:C\n";
    result.score_format = "abc";
    result.finish = media::AudioGenerationFinish::kTruncated;
    result.seed = std::numeric_limits<std::uint64_t>::max();
    result.telemetry_json = R"({"b":1,"a":{"x":[1.5,null]},"b":2})";
  });
  with("telemetry that is no object",
       [](auto&, auto& result) { result.telemetry_json = "[1]"; });
  with("broken telemetry",
       [](auto&, auto& result) { result.telemetry_json = "{\"a\":"; });
  with("rate and channels of the runner", [](auto&, auto& result) {
    result.audio.sample_rate = 0;
    result.audio.channels = 0;
    result.seed = 7;
  });
  with("another rate",
       [](auto&, auto& result) { result.audio.sample_rate = 48000; });
  with("plan only", [](auto& job, auto& result) {
    job.request.plan_only = true;
    result.score = "X:1\n";
    result.score_format = "abc";
    result.seed = 5;
    result.telemetry_json = R"({"steps":3})";
  });
  with("plan only without a score",
       [](auto& job, auto&) { job.request.plan_only = true; });
  with("no samples", [](auto&, auto& result) { result.audio.samples = {}; });
  with("half a frame",
       [](auto&, auto& result) { result.audio.samples.pop_back(); });
  with("other channels",
       [](auto&, auto& result) { result.audio.channels = 1; });
  with("a rate too high",
       [](auto&, auto& result) { result.audio.sample_rate = 192001; });
  with("not a number", [](auto&, auto& result) {
    result.score = "kept?";
    result.audio.samples[7] = kNan;
  });

  const auto video = [](auto& job, auto&) {
    job.video_input = true;
    job.request.duration_seconds.reset();
    job.request.video.emplace();
  };
  with("video", video);
  with("video with a duration", [](auto& job, auto&) {
    job.video_input = true;
    job.request.duration_seconds = 2;
  });
  with("mp4", [&](auto& job, auto& result) {
    video(job, result);
    job.mp4 = true;
  });
  io->fault = "encode";
  with("a failed encode", [&](auto& job, auto& result) {
    video(job, result);
    job.mp4 = true;
    result.score = "X:1\n";
  });
  io->fault = "decode";
  with("a failed decode", video);
  io->fault = "decode throws";
  with("a decode that throws", video);
  io->fault.clear();
  io->frames.pop_back();
  with("a video that ends early", video);
  io->frames.push_back(30);
  io->info.fps = 0.05;
  with("a video too long", video);
  io->info.fps = 10;
  runner.validate = [](const auto& request, std::string*, std::string* error) {
    transcript << "  validate duration=" << *request.duration_seconds
               << " frames=" << request.video->frames.size() << '\n';
    *error = "not this one";
    return false;
  };
  with("a video the runner refuses", video);
  runner.validate = {};

  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string* error) {
    *error = "out of memory";
    return false;
  };
  run("a failed generation", job);
  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string*) { return false; };
  run("a failure without a reason", job);
  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string*) -> bool {
    throw std::runtime_error("the runner threw");
  };
  run("a runner that throws", job);
  Cancel kept;
  media::MediaProgress progress;
  runner.answer = [&](const auto& request, const Cancel& cancelled,
                      const media::MediaProgress& running, auto* result,
                      std::string* error) {
    kept = cancelled;
    progress = running;
    return answer(request, cancelled, running, result, error);
  };
  run("a check that is kept", job);
  transcript << "it says after the job: " << kept() << '\n'
             << "progress after the job: " << progress("late", 1, 2) << '\n';
  transcript << "lost=" << service.device_lost();
  runner.lost = true;
  transcript << ' ' << service.device_lost() << '\n';
}

void FrameJobs(const fs::path& base) {
  Section("frame jobs");
  const Capture quiet;
  auto io = std::make_shared<VideoIo>();
  auto owned = std::make_unique<FrameRunner>();
  auto& runner = *owned;
  runner.capabilities = {.upscale_factors = {2, 4},
                         .interpolate = true,
                         .max_interpolation_times = 2,
                         .max_input_width = 64,
                         .max_input_height = 48,
                         .request_options = {}};
  MediaService service(std::move(owned), Options(base / "frames", io));
  const ext::ParsedOptions options{{"denoise", std::int64_t{3}}};
  const auto upscale = [&](std::string_view name, int factor = 2) {
    Run(
        name, service,
        [&service, &options, factor](MediaJobContext& context,
                                     std::string* error) {
          return RunVideoUpscaleJob(service, {factor, options}, context, error);
        },
        true);
  };
  const auto interpolate = [&](std::string_view name, double fps,
                               double multiplier) {
    Run(
        name, service,
        [&service, &options, fps, multiplier](MediaJobContext& context,
                                              std::string* error) {
          return RunVideoInterpolateJob(service, {fps, multiplier, options},
                                        context, error);
        },
        true);
  };
  const auto both = [&](const std::string& name) {
    upscale("upscale: " + name);
    interpolate("interpolate: " + name, 0, 2);
  };
  upscale("upscale");
  upscale("upscale by 4", 4);
  interpolate("20 fps", 20, 0);
  interpolate("25 fps", 25, 0);
  interpolate("2x", 0, 2);
  interpolate("4x", 0, 4);
  interpolate("2.5x", 0, 2.5);
  interpolate("the source rate", 10, 0);
  interpolate("below the source rate", 5, 0);
  interpolate("neither", 0, 0);
  interpolate("241 fps", 241, 0);
  interpolate("240 fps", 240, 0);
  interpolate("not a number", kNan, 2);
  const auto original = io->info;
  io->info.has_audio = false;
  both("no audio");
  io->info = original;
  io->info.fps = 30000.0 / 1001;
  both("a fractional rate");
  io->info = original;
  io->info.width = 65;
  both("too wide");
  io->info = original;
  io->info.height = 49;
  both("too high");
  io->info = original;
  io->info.frames = 3601;
  io->info.width = 64;
  io->info.height = 48;
  io->frames.clear();
  both("no decoded frames");
  io->info = original;
  io->frames = {10, 20};
  both("frames that end early");
  io->frames = {10, 20, 30};
  io->info.frames = 1;
  both("one frame");
  io->info = original;
  io->info.frames = 0;
  upscale("upscale: zero frames");
  io->info = original;
  for (const char* fault : {"decode", "encode", "decode throws"}) {
    io->fault = fault;
    both(fault);
  }
  io->fault.clear();
  for (const char* fault : {"prepare", "prepare without a reason", "upscale",
                            "upscale without a reason", "interpolate", "size",
                            "bytes", "count", "throw"}) {
    runner.fault = fault;
    both(fault);
  }
  runner.fault.clear();

  // Output limits.
  auto limited = std::make_unique<FrameRunner>();
  auto small = Options(base / "limited", io);
  small.video_limits = {
      .max_frames = 3, .max_frame_pixels = 8, .max_total_pixels = 40};
  MediaService limits(std::move(limited), std::move(small));
  const auto bounded = [&](std::string_view name, int factor, double fps) {
    Run(
        name, limits,
        [&, factor, fps](MediaJobContext& context, std::string* error) {
          return factor > 0
                     ? RunVideoUpscaleJob(limits, {factor, {}}, context, error)
                     : RunVideoInterpolateJob(limits, {fps, 0, {}}, context,
                                              error);
        },
        true);
  };
  bounded("frames at the limit", 2, 0);
  bounded("frames too large", 3, 0);
  bounded("a video at the limit", 0, 90);
  bounded("a video too large", 0, 100);
  bounded("too many frames", 0, 130);

  // Cancelled between two frames.
  auto gate = std::make_shared<Gate>();
  runner.on_frame = [gate] { gate->Enter(); };
  (void)service.store().Create(
      "job", "object", "model", {}, {},
      [&service](MediaJobContext& context, std::string* error) {
        const bool ok = RunVideoUpscaleJob(service, {2, {}}, context, error);
        transcript << "cancelled upscale: ok=" << ok << ' ' << *error
                   << " files:" << List(context.directory()) << '\n';
        return ok;
      },
      "cancelled");
  gate->WaitEntered();
  // An image request waits for the runner until its client goes.
  int polls = 0;
  Record("an image behind the video", [&] {
    (void)UpscaleImage(service, {1, 1, {1, 2, 3, 4}}, 2, {},
                       [&] { return ++polls == 3; });
    return "upscaled";
  });
  DeleteFound(service.store(), "job_cancelled");
  gate->Open();
  Until([&] { return service.job_counts().running == 0; });
  runner.on_frame = {};

  const auto image = [&](std::string_view name) {
    Record(name, [&] {
      const auto out = UpscaleImage(
          service, {2, 1, std::vector<std::uint8_t>(8, 9)}, 4, options, {});
      return std::to_string(out.width) + "x" + std::to_string(out.height) +
             ' ' + std::to_string(out.rgba.size());
    });
  };
  image("image");
  (void)UpscaleImage(service, {1, 1, {1, 2, 3, 4}}, 2, {},
                     [] { return false; });
  transcript << "a check kept from an image: " << runner.kept() << '\n';
  Run(
      "a video whose check is kept", service,
      [&](MediaJobContext& context, std::string* error) {
        return RunVideoUpscaleJob(service, {2, {}}, context, error);
      },
      true);
  transcript << "its check: " << runner.kept() << '\n';
  Run(
      "an interpolation whose check is kept", service,
      [&](MediaJobContext& context, std::string* error) {
        return RunVideoInterpolateJob(service, {0, 2, {}}, context, error);
      },
      true);
  transcript << "its check: " << runner.kept() << '\n';
  for (const char* fault :
       {"prepare", "prepare without a reason", "upscale",
        "upscale without a reason", "size", "bytes", "throw"}) {
    runner.fault = fault;
    image(fault);
  }
}

void ObjectJobs(const fs::path& base) {
  Section("object jobs");
  const Capture quiet;
  auto owned = std::make_unique<ObjectRunner>();
  auto& runner = *owned;
  MediaService service(std::move(owned),
                       Options(base / "objects", std::make_shared<VideoIo>()));
  transcript << "model=" << service.model_id() << '\n';
  media::ObjectGenerationRequest request;
  request.prompt = "chair";
  request.steps = 4;
  request.options = {{"faces", std::int64_t{9}}};
  const auto run = [&](std::string_view name) {
    Run(name, service,
        [&service, request](MediaJobContext& context, std::string* error) {
          return RunObjectJob(service, request, context, error);
        });
  };
  run("glb");
  request.format = "stl";
  runner.answer = [](const Cancel& cancelled, const media::MediaProgress&,
                     media::ObjectGenerationResult* result, std::string*) {
    transcript << "  cancelled=" << cancelled() << '\n';
    result->data.assign(100'000, 7);
    result->seed = 11;
    result->telemetry_json = R"({"faces":12})";
    return true;
  };
  run("stl with a seed");
  for (const char* format : {"gltf", "obj", "GLB", ""}) {
    request.format = format;
    run("format '" + std::string(format) + "'");
  }
  runner.answer = [](const auto&, const auto&, auto*, std::string*) {
    return true;
  };
  run("no data");
  runner.answer = [](const auto&, const auto&, auto*, std::string* error) {
    *error = "no mesh";
    return false;
  };
  run("a failure");
  Cancel kept;
  media::MediaProgress progress;
  runner.answer = [&](const Cancel& cancelled,
                      const media::MediaProgress& running,
                      media::ObjectGenerationResult* result, std::string*) {
    kept = cancelled;
    progress = running;
    result->data = {'m'};
    return true;
  };
  run("a check that is kept");
  transcript << "it says after the job: " << kept() << '\n'
             << "progress after the job: " << progress("late", 1, 2) << '\n';
  transcript << "lost=" << service.device_lost();
  runner.lost = true;
  transcript << ' ' << service.device_lost() << '\n';
}

void Construction(const fs::path& base) {
  Section("construction");
  const Capture quiet;
  const auto io = std::make_shared<VideoIo>();
  const auto root = base / "construction";
  const auto show = [](const MediaService& service) {
    std::string out(CapabilityName(service.capability()));
    out += " model=" + service.model_id() +
           " ready=" + std::to_string(service.ready()) + " serves=";
    for (const std::string_view name :
         {"chosen", "alias", "fake-audio", "default", ""})
      out += std::to_string(service.serves_model(name));
    return out + " rate=" + std::to_string(service.sample_rate()) + 'x' +
           std::to_string(service.channels()) +
           " runners=" + std::to_string(service.audio() != nullptr) +
           std::to_string(service.frames() != nullptr) +
           std::to_string(service.objects() != nullptr);
  };
  const auto audio = [&](std::string_view name, auto change) {
    Record(name, [&] {
      auto runner = std::make_unique<AudioRunner>();
      auto options = Options(root, io);
      change(*runner, options);
      return show(MediaService(std::move(runner), std::move(options)));
    });
  };
  audio("audio", [](auto&, auto&) {});
  audio("a chosen model",
        [](auto&, auto& options) { options.model_id = "chosen"; });
  audio("the default model", [](auto& runner, auto&) { runner.id.clear(); });
  audio("no rate", [](auto& runner, auto&) { runner.rate = 0; });
  audio("the highest rate", [](auto& runner, auto&) { runner.rate = 192000; });
  audio("a rate too high", [](auto& runner, auto&) { runner.rate = 192001; });
  audio("no channels", [](auto& runner, auto&) { runner.channels = 0; });
  audio("nine channels", [](auto& runner, auto&) { runner.channels = 9; });
  audio("plan only without a score",
        [](auto& runner, auto&) { runner.capabilities.plan_only = true; });
  const auto options = [](std::vector<ext::OptionSpec> specs) {
    return [specs](auto& runner, auto&) {
      runner.capabilities.request_options = specs;
      runner.rate = 0;
    };
  };
  audio("a nameless option", options({{"", ext::OptionType::kNumber, {}, ""}}));
  audio("a path option", options({{"file", ext::OptionType::kPath, {}, ""}}));
  audio("an option twice", options({{"a", ext::OptionType::kNumber, {}, ""},
                                    {"b", ext::OptionType::kNumber, {}, ""},
                                    {"a", ext::OptionType::kInteger, {}, ""}}));
  Record("no audio runner", [&] {
    return show(MediaService(std::unique_ptr<media::AudioGenerationRunner>(),
                             Options(root, io)));
  });
  Record("no frame runner", [&] {
    return show(MediaService(std::unique_ptr<media::FramePostprocessRunner>(),
                             Options(root, io)));
  });
  Record("no object runner", [&] {
    return show(MediaService(std::unique_ptr<media::ObjectGenerationRunner>(),
                             Options(root, io)));
  });
  for (const int factor : {1, 2, 16, 17})
    Record("factor " + std::to_string(factor), [&] {
      auto runner = std::make_unique<FrameRunner>();
      runner->capabilities.upscale_factors = {2, factor};
      return show(MediaService(std::move(runner), Options(root, io)));
    });
  Record("no format", [&] {
    auto runner = std::make_unique<ObjectRunner>();
    runner->capabilities.formats.clear();
    return show(MediaService(std::move(runner), Options(root, io)));
  });
  // A service whose root is taken exists, and is not ready.
  Record("a root in use", [&] {
    const MediaService first(std::make_unique<ObjectRunner>(),
                             Options(root, io));
    const MediaService second(std::make_unique<ObjectRunner>(),
                              Options(root, io));
    return show(second) + ' ' +
           std::regex_replace(Clean(second.initialization_error(), base),
                              std::regex("process \\d+"), "process N");
  });
}

// ---- FFmpeg ----

/// This program run as FFmpeg or FFprobe.
int FakeProgram(const fs::path& directory, int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  const bool probe =
      std::ranges::find(arguments, "-show_entries") != arguments.end();
  {
    std::ofstream calls(directory / "calls", std::ios::app);
    calls << (probe ? "ffprobe" : "ffmpeg");
    for (const auto& argument : arguments)
      calls << " [" << argument << ']';
    calls << '\n';
  }
  const auto status = Read(directory / (probe ? "probe-status" : "status"));
  if (!status.empty())
    return std::stoi(status);
  if (fs::exists(directory / (probe ? "probe-hangs" : "hangs"))) {
    Write(arguments.back(), "partial");
    Write(directory / "hanging", "yes");
    // Ends by itself, so that a failed test leaves nothing behind.
    std::this_thread::sleep_for(60s);
    return 9;
  }
  if (probe) {
    std::cout << Read(directory / "probe");
    return 0;
  }
  std::ofstream(arguments.back(), std::ios::binary)
      << Read(directory / "output");
  return 0;
}

void Ffmpeg(const fs::path& base, const fs::path& self) {
  Section("ffmpeg");
  const auto directory = base / "ffmpeg";
  fs::create_directories(directory);
  using gufo::platform::SetEnv;
  using gufo::platform::UnsetEnv;
  (void)SetEnv("GUFO_MEDIA_SCENARIO_FAKE", directory.string());
  (void)SetEnv("GUFO_FFMPEG", self.string());
  (void)SetEnv("GUFO_FFPROBE", self.string());
  const auto io = server::MakeFfmpegVideoIo();
  const auto input = base / "in put.mp4";
  const auto raw = base / "raw";
  const auto calls = [&] {
    transcript << Clean(Read(directory / "calls"), base);
    std::error_code ignored;
    fs::remove(directory / "calls", ignored);
  };
  const auto decode = [&](std::string_view name, const std::string& probe,
                          std::size_t bytes,
                          server::MediaVideoDecodeOptions options = {}) {
    std::error_code ignored;
    fs::remove(raw, ignored);
    Write(directory / "probe", probe);
    Write(directory / "output", std::string(bytes, 'x'));
    server::MediaVideoInfo info;
    std::string error;
    const bool ok = io->Decode(input, options, raw, &info, &error, {});
    transcript << name << ": " << ok << ' ' << info.width << 'x' << info.height
               << " fps=" << info.fps << " frames=" << info.frames
               << " audio=" << info.has_audio << " '"
               << Clean(std::regex_replace(
                            error,
                            std::regex("^(.*): .*" + self.filename().string()),
                            "$1: <self>"),
                        base)
               << "'\n";
    calls();
  };
  const auto stream = [](int width, int height, std::string rate,
                         std::string more = {}) {
    return R"({"streams":[{"codec_type":"video","width":)" +
           std::to_string(width) + R"(,"height":)" + std::to_string(height) +
           R"(,"avg_frame_rate":")" + rate + "\"" + more + "}]}";
  };
  const std::size_t frame = std::size_t{4} * 2 * 4;
  decode("plain", stream(4, 2, "25/1"), 3 * frame);
  decode("audio first",
         R"({"streams":[{"codec_type":"audio"},{"codec_type":"video",
             "width":4,"height":2,"avg_frame_rate":"30000/1001"},
             {"codec_type":"video","width":9,"height":9,
             "avg_frame_rate":"1/1"}]})",
         frame);
  decode("a sampled rate and a smaller size", stream(4, 2, "25"), 2 * 8,
         {.fps = 12.5, .max_width = 2, .max_height = 9, .limits = {}});
  decode("a lower height", stream(101, 51, "25"), 20 * 10 * 4,
         {.fps = 0, .max_width = 100, .max_height = 10, .limits = {}});
  decode("a size below one", stream(1000, 1, "25"), 4,
         {.fps = 0, .max_width = 1, .max_height = 0, .limits = {}});
  decode("the nominal rate", stream(4, 2, "0/0", R"(,"r_frame_rate":"24/1")"),
         frame);
  for (const char* rate :
       {"0/0", "", "x", "25x", "25/", "/2", "-5", "25/-1", "1e1", " 25", "+25",
        "nan", "inf", "0.1", "0.09", "1000", "1000.5", "1/10", "0x10"})
    decode("rate '" + std::string(rate) + "'", stream(4, 2, rate), frame);
  for (const char* rotation :
       {"90", "-90", "180", "270", "89.6", "\"90\"", "null", "45"})
    decode("rotation " + std::string(rotation),
           stream(4, 2, "25",
                  R"(,"side_data_list":[{"rotation":)" + std::string(rotation) +
                      "}]"),
           frame);
  decode("rotated twice",
         stream(4, 2, "25",
                R"(,"side_data_list":[{"rotation":90},{},{"rotation":-90}])"),
         frame);
  decode("no width", R"({"streams":[{"codec_type":"video","height":2,
         "avg_frame_rate":"25"}]})",
         frame);
  decode("text sizes", R"({"streams":[{"codec_type":"video","width":"4",
         "height":2,"avg_frame_rate":"25"}]})",
         frame);
  decode("a negative width", stream(-4, 2, "25"), frame);
  decode("a rate that is a number", R"({"streams":[{"codec_type":"video",
         "width":4,"height":2,"avg_frame_rate":25}]})",
         frame);
  decode("only audio", R"({"streams":[{"codec_type":"audio"}]})", frame);
  decode("no streams", "{}", frame);
  decode("streams that are no list", R"({"streams":5})", frame);
  decode("a stream that is no object",
         R"({"streams":[5,{"codec_type":"video","width":4,"height":2,
             "avg_frame_rate":"25"}]})",
         frame);
  decode("an answer that is no object", "[]", frame);
  decode("a broken answer", "{", frame);
  decode("an empty answer", "", frame);
  decode("no frames", stream(4, 2, "25"), 0);
  decode("half a frame", stream(4, 2, "25"), frame + 1);
  const server::MediaVideoLimits limits{
      .max_frames = 3, .max_frame_pixels = 8, .max_total_pixels = 16};
  decode("at the limits", stream(4, 2, "25"), 2 * frame,
         {.fps = 0, .max_width = 0, .max_height = 0, .limits = limits});
  decode("too many frames", stream(4, 2, "25"), 3 * frame,
         {.fps = 0, .max_width = 0, .max_height = 0, .limits = limits});
  decode("frames too large", stream(3, 3, "25"), frame,
         {.fps = 0, .max_width = 0, .max_height = 0, .limits = limits});
  decode("no whole frame allowed", stream(4, 2, "25"), frame,
         {.fps = 0,
          .max_width = 0,
          .max_height = 0,
          .limits = {
              .max_frames = 3, .max_frame_pixels = 8, .max_total_pixels = 7}});
  // The answer is read up to 1 MiB.
  decode("a long answer",
         stream(4, 2, "25") + std::string((std::size_t{1} << 20U) - 200, ' '),
         frame);
  decode("too long an answer",
         stream(4, 2, "25") + std::string(std::size_t{1} << 20U, ' '), frame);
  Write(directory / "probe-status", "3");
  decode("a failed probe", stream(4, 2, "25"), frame);
  fs::remove(directory / "probe-status");
  Write(directory / "status", "4");
  decode("a failed decode", stream(4, 2, "25"), frame);

  const auto run = [&](std::string_view name, const auto& call) {
    std::string error;
    const bool ok = call(&error);
    transcript << name << ": " << ok << " '" << Clean(error, base) << "'\n";
    calls();
  };
  const auto encode = [&](int width, int height, double fps, bool audio) {
    return [&, width, height, fps, audio](std::string* error) {
      return io->Encode(raw, width, height, fps, audio ? input : fs::path(),
                        base / "out", error, {});
    };
  };
  const auto replace = [&](std::string* error) {
    return io->ReplaceAudio(input, base / "audio.wav", base / "out", error, {});
  };
  run("a failed encode", encode(4, 2, 25, false));
  run("a failed audio change", replace);
  fs::remove(directory / "status");
  run("encode", encode(4, 2, 25, false));
  for (const double fps : {30000.0 / 1001, 1.0 / 3, 0.1, 100000.0, 1234567.0,
                           59.94005994, 2.0 / 3, 0.00001})
    run("encode with audio", encode(5, 3, fps, true));
  run("change the audio", replace);

  const auto missing = (base / "no-such-program").string();
  (void)SetEnv("GUFO_FFMPEG", missing);
  const auto start = [&](std::string_view name, const auto& call) {
    std::string error;
    const bool ok = call(&error);
    // The system's reason differs by platform.
    transcript << name << ": " << ok << " '" << Clean(error, base).substr(0, 40)
               << "'\n";
  };
  start("no ffmpeg", encode(4, 2, 25, false));
  (void)SetEnv("GUFO_FFPROBE", missing);
  start("no ffprobe", [&](std::string* error) {
    server::MediaVideoInfo info;
    return io->Decode(input, {}, raw, &info, error, {});
  });
  (void)UnsetEnv("GUFO_MEDIA_SCENARIO_FAKE");
  (void)UnsetEnv("GUFO_FFMPEG");
  (void)UnsetEnv("GUFO_FFPROBE");
}

/// Video jobs whose FFmpeg hangs: it is ended, the job's files go, and the
/// next job runs.
void StuckFfmpeg(const fs::path& base, const fs::path& self) {
  Section("stuck ffmpeg");
  using gufo::platform::SetEnv;
  using gufo::platform::UnsetEnv;
  const auto directory = base / "stuck";
  fs::create_directories(directory);
  (void)SetEnv("GUFO_MEDIA_SCENARIO_FAKE", directory.string());
  (void)SetEnv("GUFO_FFMPEG", self.string());
  (void)SetEnv("GUFO_FFPROBE", self.string());
  Write(directory / "probe",
        R"({"streams":[{"codec_type":"video","width":4,"height":2,)"
        R"("avg_frame_rate":"25/1"}]})");
  Write(directory / "output", std::string(32, 'x'));
  const auto hang = [&](const char* program, bool on) {
    std::error_code ignored;
    fs::remove(directory / "hanging", ignored);
    if (on)
      Write(directory / program, "yes");
    else
      fs::remove(directory / program, ignored);
  };
  const auto make = [&](std::string_view root, std::chrono::seconds stall) {
    auto runner = std::make_unique<FrameRunner>();
    runner->capabilities.upscale_factors = {2};
    auto options = Options(base / root, nullptr);
    options.video_io = server::MakeFfmpegVideoIo({.stall = stall});
    return std::make_unique<MediaService>(std::move(runner),
                                          std::move(options));
  };
  const ext::ParsedOptions options;
  const auto work = [&options](MediaService& service) {
    return [&service, &options](MediaJobContext& context, std::string* error) {
      return RunVideoUpscaleJob(service, {2, options}, context, error);
    };
  };
  {
    // Which of two jobs logs first is open.
    const Capture quiet;
    // It stops working: not the client's fault.
    auto service = make("stalled", 2s);
    for (const char* program : {"probe-hangs", "hangs"}) {
      hang(program, true);
      Run(program, *service, work(*service), true);
      hang(program, false);
    }
    Run("the next job", *service, work(*service), true);

    // The client or the server gives up on it, long before the limit.
    service = make("cancelled", 60s);
    const auto start = [&](const std::string& suffix) {
      hang("hangs", true);
      const auto created = service->store().Create(
          "job", "object", service->model_id(), {},
          [](const fs::path& files, std::string*) {
            Write(files / "input-video", "upload");
            return true;
          },
          work(*service), suffix);
      while (!fs::exists(directory / "hanging"))
        std::this_thread::sleep_for(1ms);
      hang("hangs", false);
      return created.job->id;
    };
    const auto soon = [](std::chrono::steady_clock::time_point since) {
      return std::chrono::steady_clock::now() - since < 20s;
    };
    const auto id = start("deleted");
    auto since = std::chrono::steady_clock::now();
    DeleteFound(service->store(), id);
    Run("after a deleted job", *service, work(*service), true);
    transcript << "  soon=" << soon(since)
               << " its files:" << List(base / "cancelled" / id) << '\n';
    // A program that writes the result is ended as well.
    const auto io = server::MakeFfmpegVideoIo({.stall = 60s});
    const auto cancel = [&](std::string_view name, const auto& call) {
      hang("hangs", true);
      const auto begun = std::chrono::steady_clock::now();
      std::string error;
      bool ok = false;
      try {
        ok = call(&error, [&] { return fs::exists(directory / "hanging"); });
      } catch (const std::exception& exception) {
        error = std::string("thrown: ") + exception.what();
      }
      hang("hangs", false);
      transcript << name << ": " << ok << " '" << error
                 << "' soon=" << soon(begun) << '\n';
    };
    const auto input = directory / "input";
    const auto output = directory / "result.mp4";
    cancel("a cancelled encode", [&](std::string* error, const auto& check) {
      return io->Encode(input, 4, 2, 25, {}, output, error, check);
    });
    cancel("a cancelled audio change",
           [&](std::string* error, const auto& check) {
             return io->ReplaceAudio(input, input, output, error, check);
           });

    const auto last = start("shutdown");
    since = std::chrono::steady_clock::now();
    service.reset();
    transcript << "shutdown: soon=" << soon(since)
               << " its files:" << List(base / "cancelled" / last) << '\n';
  }
  (void)UnsetEnv("GUFO_MEDIA_SCENARIO_FAKE");
  (void)UnsetEnv("GUFO_FFMPEG");
  (void)UnsetEnv("GUFO_FFPROBE");
}

// ---- HTTP ----

/// A response without its random and changing parts.
void RecordResponse(std::string_view name, std::string text) {
  text = std::regex_replace(
      text, std::regex(R"re(("(?:created|\w+_at)":)\d+)re"), "$1N");
  transcript << name << ": " << text << '\n';
}

void Routes(const fs::path& base) {
  Section("HTTP");
  const Capture quiet;
  auto owned = std::make_unique<ObjectRunner>();
  auto gate = std::make_shared<Gate>();
  std::atomic<bool> hold{true};
  std::atomic<bool> lost{false};
  auto& runner = *owned;
  runner.record = false;
  runner.answer =
      [&, gate](const Cancel& cancelled, const media::MediaProgress& progress,
                media::ObjectGenerationResult* result, std::string* error) {
        progress("mesh", 1, 3);
        if (hold)
          gate->Enter();
        if (cancelled()) {
          *error = "cancelled";
          return false;
        }
        if (lost) {
          runner.lost = true;
          *error = "device lost while generating";
          return false;
        }
        result->data = {'m', 'e', 's', 'h'};
        return true;
      };
  auto options = Options(base / "http", std::make_shared<VideoIo>());
  options.queue_capacity = 1;
  auto service =
      std::make_shared<MediaService>(std::move(owned), std::move(options));
  std::atomic<int> losses{0};
  std::unique_ptr<server::HttpServer> http(
      new server::HttpServer("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                             {.on_device_lost = [&] { ++losses; }}, nullptr,
                             nullptr, nullptr, nullptr, service));
  std::string error;
  if (!http->start(&error))
    throw std::runtime_error(error);
  std::jthread worker([&] { http->run(false); });
  const auto send = [port = http->port()](const std::string& method,
                                          const std::string& path,
                                          const std::string& headers = {},
                                          const std::string& body = {}) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    (void)::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    const net::Socket fd = net::CreateStreamSocket(AF_INET);
    (void)net::SetSocketTimeouts(fd, 20'000);
    std::string response;
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&address),
                  sizeof(address)) == 0) {
      const std::string request =
          method + ' ' + path +
          " HTTP/1.1\r\nContent-Type: application/json\r\n" + headers +
          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      (void)net::SendNoSignal(fd, request.data(), request.size());
      char buffer[4096];
      for (;;) {
        const auto count = net::Receive(fd, buffer, sizeof(buffer));
        if (count <= 0)
          break;
        response.append(buffer, static_cast<std::size_t>(count));
      }
    }
    net::CloseSocket(fd);
    const auto end = response.find("\r\n\r\n");
    return response.substr(0, response.find("\r\n")) + ' ' +
           (end == std::string::npos ? "" : response.substr(end + 4));
  };
  const std::string jobs = "/v1/3d/generations";
  const std::string body = R"({"prompt":"chair"})";
  const auto id = [](char digit) { return std::string(24, digit); };
  const auto chosen = [&](char digit, const std::string& more = {}) {
    return "X-Gufo-Job-ID: " + id(digit) + "\r\n" + more;
  };
  const auto state = [&](std::string_view name) {
    RecordResponse(std::string(name) + " /health", send("GET", "/health"));
    RecordResponse(std::string(name) + " /ready", send("GET", "/ready"));
  };
  state("idle");
  RecordResponse("models", send("GET", "/v1/models"));
  RecordResponse("a", send("POST", jobs, chosen('a'), body));
  gate->WaitEntered();
  state("one running");
  RecordResponse("the running job", send("GET", jobs + "/object_" + id('a')));
  RecordResponse("its content",
                 send("GET", jobs + "/object_" + id('a') + "/content"));
  RecordResponse("b", send("POST", jobs, chosen('b'), body));
  state("one running, one queued");
  RecordResponse("c with a full queue", send("POST", jobs, chosen('c'), body));
  RecordResponse("cancel b", send("DELETE", jobs + "/object_" + id('b')));
  RecordResponse("a taken ID", send("POST", jobs, chosen('a'), body));
  RecordResponse("a bad ID", send("POST", jobs, "X-Gufo-Job-ID: A\r\n", body));
  auto held = std::async(std::launch::async, [&] {
    return send("POST", jobs, chosen('d', "Prefer: wait\r\n"), body);
  });
  Until([&] { return service->job_counts().queued == 1; });
  RecordResponse("cancel d", send("DELETE", jobs + "/object_" + id('d')));
  RecordResponse("d, whose POST waited", held.get());
  RecordResponse("cancel a", send("DELETE", jobs + "/object_" + id('a')));
  state("a cancelled job that still runs");
  hold = false;
  gate->Open();
  Until([&] { return service->job_counts().running == 0; });
  state("after it");
  RecordResponse("a deleted job", send("GET", jobs + "/object_" + id('a')));
  RecordResponse("e, waited for",
                 send("POST", jobs, chosen('e', "Prefer: wait\r\n"), body));
  RecordResponse("e", send("GET", jobs + "/object_" + id('e')));
  RecordResponse("e's content",
                 send("GET", jobs + "/object_" + id('e') + "/content"));
  RecordResponse("e's score",
                 send("GET", jobs + "/object_" + id('e') + "/score"));
  transcript << "hook calls=" << losses << '\n';
  lost = true;
  RecordResponse("the loss",
                 send("POST", jobs, chosen('f', "Prefer: wait\r\n"), body));
  state("lost");
  transcript << "hook calls=" << losses << '\n';
  // The server stops with a job running.
  lost = false;
  runner.lost = false;
  auto last = std::make_shared<Gate>();
  runner.answer = [last](const Cancel& cancelled, const media::MediaProgress&,
                         media::ObjectGenerationResult*, std::string* reason) {
    last->Enter();
    while (!cancelled())
      std::this_thread::sleep_for(1ms);
    *reason = "cancelled";
    return false;
  };
  (void)send("POST", jobs, chosen('1'), body);
  last->WaitEntered();
  last->Open();
  http->stop();
  worker.join();
  http.reset();
  service.reset();
  transcript << "stopped with a job running:"
             << List(base / "http" / ("object_" + id('1'))) << '\n';
}

// ---- `gufo serve` ----

/// What the fake providers answer.
struct Provider {
  bool claims{true};
  bool resolves{true};
  std::string reason;
  bool create{true};
  bool factory_throws{false};
  bool invalid{false};
  bool invalid_runner{false};
  std::string id{"runner-model"};
} provider;

struct LaunchedAudio final : media::AudioGenerationRunner {
  ~LaunchedAudio() override { std::clog << "runner unloaded\n"; }
  bool Generate(const media::AudioGenerationRequest&, const Cancel&,
                const media::MediaProgress&, media::AudioGenerationResult*,
                std::string* error) override {
    *error = "not today";
    return false;
  }
  media::AudioGenerationCapabilities Capabilities() const override {
    return {};
  }
  std::uint32_t SampleRate() const override {
    return provider.invalid_runner ? 0 : 48000;
  }
  std::string ModelId() const override { return provider.id; }
};

struct LaunchedFrames final : media::FramePostprocessRunner {
  ~LaunchedFrames() override { std::clog << "runner unloaded\n"; }
  media::FramePostprocessCapabilities Capabilities() const override {
    media::FramePostprocessCapabilities capabilities;
    capabilities.upscale_factors = {provider.invalid_runner ? 1 : 2};
    return capabilities;
  }
  std::string ModelId() const override { return provider.id; }
};

struct LaunchedObjects final : media::ObjectGenerationRunner {
  ~LaunchedObjects() override { std::clog << "runner unloaded\n"; }
  bool Generate(const media::ObjectGenerationRequest&, const Cancel&,
                const media::MediaProgress&, media::ObjectGenerationResult*,
                std::string* error) override {
    *error = "not today";
    return false;
  }
  media::ObjectGenerationCapabilities Capabilities() const override {
    media::ObjectGenerationCapabilities capabilities;
    if (provider.invalid_runner)
      capabilities.formats.clear();
    return capabilities;
  }
  std::string ModelId() const override { return provider.id; }
};

template<typename Runner, typename Base, typename Options>
std::unique_ptr<Base> CreateRunner(const Options& options, std::string* error) {
  std::clog << "create " << fs::path(options.model_root).filename().string()
            << ShowOptions(options.options) << '\n';
  if (provider.factory_throws)
    throw std::runtime_error("provider threw");
  if (provider.invalid)
    throw std::invalid_argument("invalid options");
  if (!provider.create) {
    *error = provider.reason;
    return nullptr;
  }
  return std::make_unique<Runner>();
}

bool Resolve(std::string_view root, std::string* error) {
  std::clog << "resolve " << fs::path(root).filename().string() << '\n';
  if (!provider.resolves)
    *error = provider.reason;
  return provider.resolves;
}

/// The three providers of a capability: "fake" claims a path that ends so,
/// "plain" has no artifact check and "bare" cannot create a runner.
template<typename Provided>
void AddProviders(void (*add)(Provided), decltype(Provided::create) create) {
  add({.id = "fake",
       .probe =
           [](std::string_view root) {
             std::clog << "probe fake\n";
             return provider.claims && root.ends_with("fake");
           },
       .resolve = Resolve,
       .create = create});
  add({.id = "plain",
       .probe =
           [](std::string_view root) {
             std::clog << "probe plain\n";
             return root.ends_with("plain");
           },
       .resolve = nullptr,
       .create = create});
  add({.id = "bare",
       .probe = [](std::string_view root) { return root.ends_with("bare"); },
       .resolve = nullptr,
       .create = nullptr});
  add({.id = "blind", .probe = nullptr, .resolve = nullptr, .create = create});
  add({.id = "unlisted",
       .probe = [](std::string_view root) { return root.ends_with("unl"); },
       .resolve = nullptr,
       .create = create});
  add({.id = "unavailable",
       .probe = [](std::string_view root) { return root.ends_with("unav"); },
       .resolve = nullptr,
       .create = create});
}

void Launches(const fs::path& base, server::MediaCapability capability) {
  const std::string subcommand(MediaSubcommand(capability));
  Section("launch " + subcommand);
  const std::string command = "serve " + subcommand;
  const auto run = [&](std::string_view name, server::MediaServeConfig config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false) {
    config.capability = capability;
    transcript << name << ":\n";
    std::string result;
    std::string log;
    {
      const Capture capture;
      ext::Registry registry;
      registry.BeginExtension({.name = "fake-extension"});
      const auto add = [&](std::string id, std::vector<ext::OptionSpec> options,
                           bool available = true) {
        registry.AddProvider(
            {.id = std::move(id),
             .capability = server::MediaProviderCapability(capability),
             .options = std::move(options),
             .available = available});
      };
      registry.AddProvider({.id = "bare-image",
                            .capability = ext::Capability::kImageGeneration,
                            .options = {},
                            .available = true});
      add("unknown", {});
      add("blind", {});
      add("unavailable", {}, false);
      add("plain", {{"--other", ext::OptionType::kBoolean, {command}, ""}});
      add("fake", {{"--vae", ext::OptionType::kPath, {command}, ""},
                   {"--threads", ext::OptionType::kInteger, {command}, ""}});
      add("bare", {});
      {
        server::ServeLaunchContext context(
            registry, std::move(shared),
            {.command = command, .tokens = std::move(tokens)}, check_only);
        result = Outcome([&]() -> std::string {
          const auto returned = LaunchMediaServer(context, config);
          if (returned)
            return "exit=" + std::to_string(returned->exit_code) +
                   " usage=" + std::to_string(returned->print_usage) +
                   " media=" +
                   std::to_string(context.services().media != nullptr);
          const auto& service = *context.services().media;
          std::string out = "serves " +
                            std::string(CapabilityName(service.capability())) +
                            " model='" + service.model_id() + "' aliases=";
          for (const auto& alias : service.model_aliases())
            out += '[' + alias + ']';
          const auto& limits = service.video_limits();
          return out + " limits=" + std::to_string(limits.max_frames) + ',' +
                 std::to_string(limits.max_frame_pixels) + ',' +
                 std::to_string(limits.max_total_pixels) +
                 " root:" + List(config.root);
        });
        std::clog << "launch returned\n";
      }
      log = capture.str();
    }
    log = std::regex_replace(log, std::regex("process \\d+"), "process N");
    // The system's reason differs by platform.
    log = std::regex_replace(
        log, std::regex("(cannot create media job root [^\n]*): [^\n]*"),
        "$1: ...");
    RecordLog(std::move(log), base);
    transcript << "  " << result << '\n';
  };
  const auto model = [&](const char* directory) {
    server::MediaServeConfig config;
    config.model = base / directory;
    config.root = base / ("launch-" + subcommand);
    return config;
  };
  run("no model", {});
  run("check without a model", {}, {}, {}, true);
  run("check", model("fake"), {}, {}, true);
  run("an unknown option", model("fake"), {"--nope"});
  run("an unknown option without a model", {}, {"--nope"});
  server::ServeServerConfig shared;
  shared.port = 70000;
  run("a bad port", {}, {}, shared);
  for (const std::uint64_t ttl :
       {std::uint64_t{0}, std::uint64_t{31'536'000}, std::uint64_t{31'536'001},
        std::numeric_limits<std::uint64_t>::max()}) {
    auto config = model("fake");
    config.ttl_seconds = ttl;
    run("ttl " + std::to_string(ttl), config, {}, {}, true);
    config.model.clear();
    run("ttl and no model " + std::to_string(ttl), config);
  }
  auto held = model("fake");
  {
    const Capture quiet;
    const MediaJobStore holder(
        {.root = held.root, .id_factory = {}, .now = {}});
    run("a root in use", held);
    run("check a root in use", held, {}, {}, true);
    held.model.clear();
    run("a root in use and no model", held);
  }
  auto below = model("fake");
  below.root = base / "plain-file";
  run("a root that is a file", below);
  shared = {};
  shared.log_level = server::LogLevel::kError;
  run("quiet", model("fake"), {}, shared);
  server::Logger::SetLevel(server::LogLevel::kInfo);
  run("plain", model("plain"));
  run("fake", model("fake"));
  auto named = model("fake");
  named.served_model_names = {"first", "second", "third"};
  run("names", named);
  named.served_model_names = {""};
  run("an empty name", named);
  provider.id.clear();
  run("no model ID", model("fake"));
  provider = {};
  Write(base / "vae.gguf", "x");
  run("options", model("fake"),
      {"--vae=" + (base / "vae.gguf").string(), "--threads", "4"});
  run("another provider's option", model("fake"), {"--other"});
  run("check another provider's option", model("fake"), {"--other"}, {}, true);
  run("a missing path", model("fake"),
      {"--vae=" + (base / "missing.gguf").string()});
  run("the provider option", model("fake"), {"--provider", "fake"});
  run("no provider claims it", model("unclaimed"));
  run("an unlisted provider", model("unl"));
  run("an unavailable provider", model("unav"));
  run("no factory", model("bare"));
  provider.resolves = false;
  run("incomplete artifacts", model("fake"));
  provider.reason = "shard 3 is missing";
  run("a missing shard", model("fake"));
  provider = {};
  provider.create = false;
  run("a failed load", model("fake"));
  provider.reason = "no memory";
  run("a failed load with a reason", model("fake"));
  provider = {};
  provider.factory_throws = true;
  run("a load that throws", model("fake"));
  provider = {};
  provider.invalid = true;
  run("a load that refuses its options", model("fake"));
  provider = {};
  provider.invalid_runner = true;
  run("a runner that declares nonsense", model("fake"));
  provider = {};
}

void AllLaunches(const fs::path& base) {
  AddProviders(media::RegisterAudioGenerationProvider,
               &CreateRunner<LaunchedAudio, media::AudioGenerationRunner,
                             media::AudioGenerationRunnerOptions>);
  AddProviders(media::RegisterFramePostprocessProvider,
               &CreateRunner<LaunchedFrames, media::FramePostprocessRunner,
                             media::FramePostprocessRunnerOptions>);
  AddProviders(media::RegisterObjectGenerationProvider,
               &CreateRunner<LaunchedObjects, media::ObjectGenerationRunner,
                             media::ObjectGenerationRunnerOptions>);
  for (const auto capability : {server::MediaCapability::kAudioGeneration,
                                server::MediaCapability::kFramePostprocess,
                                server::MediaCapability::kObjectGeneration})
    Launches(base, capability);
}

}  // namespace

int main(int argc, char** argv) {
  if (const char* fake = std::getenv("GUFO_MEDIA_SCENARIO_FAKE");
      fake != nullptr && *fake != '\0')
    return FakeProgram(fake, argc, argv);
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-media-scenario-" + std::to_string(gufo::platform::ProcessId()));
  fs::create_directories(base);
  Jobs(base);
  Queue(base);
  Expiry(base);
  Shutdown(base);
  RandomIds(base);
  Wav();
  Construction(base);
  AudioJobs(base);
  FrameJobs(base);
  ObjectJobs(base);
  Ffmpeg(base, fs::absolute(argv[0]));
  StuckFfmpeg(base, fs::absolute(argv[0]));
  Routes(base);
  AllLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  return Finish(argc, argv, "media_scenario_test", GUFO_MEDIA_SCENARIOS);
}
