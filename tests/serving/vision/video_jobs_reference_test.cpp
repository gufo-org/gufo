// The Rust video job service (src/serving/vision/video_jobs) against the
// frozen C++ service it replaced (video_jobs_reference.cpp): the same calls,
// clock, IDs and runner outcomes must give the same results, errors, job
// snapshots and files, and each must recover what the other stored. Every
// observation goes into a transcript; the two transcripts must be equal.
#include "tests/serving/vision/video_jobs_reference.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/platform/os/os_info.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace {

namespace fs = std::filesystem;
namespace current = gufo::server;
namespace reference = gufo::server::video_jobs_reference;
using gufo::ext::CancellationCheck;
using gufo::ext::VideoParameters;
using gufo::ext::VideoProgress;
using gufo::ext::VideoRequest;
using gufo::ext::VideoTelemetry;

// A storage root made read-only, restored before a failure exits.
fs::path read_only_root;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL video_jobs_reference_test: " << message << '\n';
  std::error_code ignored;
  if (!read_only_root.empty()) {
    fs::permissions(read_only_root, fs::perms::owner_all, ignored);
  }
  std::exit(1);
}

struct Current {
  using Service = current::VideoJobService;
  using Options = current::VideoJobServiceOptions;
  using Request = current::VideoJobRequest;
  static std::string_view Name(current::VideoJobStatus status) {
    return current::ToString(status);
  }
};

struct Reference {
  using Service = reference::VideoJobService;
  using Options = reference::VideoJobServiceOptions;
  using Request = reference::VideoJobRequest;
  static std::string_view Name(reference::VideoJobStatus status) {
    return reference::ToString(status);
  }
};

VideoParameters Preset(std::string_view name) {
  const auto* provider = gufo::ext::FindVideoProvider("minimax-h3");
  if (provider == nullptr || !provider->resolve_preset) {
    Fail("no MiniMax H3 provider");
  }
  auto parameters = provider->resolve_preset(name, nullptr);
  if (!parameters) {
    Fail("unknown preset " + std::string(name));
  }
  return std::move(*parameters);
}

// What the fake runner does with a call once released.
enum class Outcome {
  kSucceed,
  kFail,
  kThrow,
  kThrowUnknown,
  kSymlinkOutput,
  kNoOutput,
};

class Runner {
public:
  explicit Runner(fs::path outside) : outside_(std::move(outside)) {}

  void Then(Outcome outcome) {
    const std::lock_guard lock(mutex_);
    outcomes_.push_back(outcome);
  }

  bool Run(const VideoRequest& request, const CancellationCheck& cancelled,
           VideoProgress progress, void* opaque, VideoTelemetry* telemetry,
           std::string* error) {
    // Reported before the call counts, so that a job seen running has them.
    progress("inventory", 1, 1, opaque);
    progress("prompt", 1, 1, opaque);
    progress("denoiser", 2, 4, opaque);
    int call = 0;
    Outcome outcome = Outcome::kSucceed;
    {
      const std::lock_guard lock(mutex_);
      call = calls_++;
      if (!outcomes_.empty()) {
        outcome = outcomes_.front();
        outcomes_.pop_front();
      }
    }
    condition_.notify_all();
    {
      std::unique_lock lock(mutex_);
      while (released_ <= call && !cancelled()) {
        condition_.wait_for(lock, std::chrono::milliseconds(2));
      }
    }
    if (cancelled()) {
      *error = "cancelled";
      return false;
    }
    std::error_code ignored;
    switch (outcome) {
      case Outcome::kFail:
        *error = "backend said no";
        return false;
      case Outcome::kThrow:
        throw std::runtime_error("backend threw");
      case Outcome::kThrowUnknown:
        throw 42;
      case Outcome::kSymlinkOutput:
        fs::create_symlink(outside_, request.output_path, ignored);
        return true;
      case Outcome::kNoOutput:
        return true;
      case Outcome::kSucceed:
        break;
    }
    if (request.parameters.mux) {
      std::ofstream(request.output_path, std::ios::binary)
          << "mp4 of " << request.prompt;
    } else {
      fs::create_directories(request.frames_directory, ignored);
      std::ostringstream name;
      name << "frame-" << std::setw(4) << std::setfill('0')
           << request.parameters.selected_frames.front() << ".ppm";
      std::ofstream(request.frames_directory / name.str(), std::ios::binary)
          << "P6\n1 1\n255\nabc";
    }
    telemetry->prompt_tokens = 7;
    telemetry->extra_json = R"({"schema":"test","forward_ms":[1.5]})";
    return true;
  }

  void WaitForCalls(int expected) {
    std::unique_lock lock(mutex_);
    if (!condition_.wait_for(lock, std::chrono::seconds(10),
                             [&] { return calls_ >= expected; })) {
      Fail("timed out waiting for runner call " + std::to_string(expected));
    }
  }

  void Release() {
    {
      const std::lock_guard lock(mutex_);
      ++released_;
    }
    condition_.notify_all();
  }

private:
  fs::path outside_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<Outcome> outcomes_;
  int calls_{0};
  int released_{0};
};

std::string ReadAll(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

std::string Id(int number) {
  std::ostringstream id;
  id << "video_" << std::setw(24) << std::setfill('0') << std::hex << number;
  return id.str();
}

// One implementation's run of a scenario, and what it observed.
template<class Api>
class Run {
public:
  Run(fs::path root, fs::path outside)
      : root(std::move(root)), runner(std::move(outside)) {}

  ~Run() { Stop(); }
  Run(const Run&) = delete;
  Run& operator=(const Run&) = delete;

  typename Api::Options Options(std::size_t capacity) {
    return {
        .model_root = "/models/MiniMax-H3",
        .source_manifest = "/models/manifest.json",
        .storage_root = root,
        .queue_capacity = capacity,
        .artifact_ttl = std::chrono::seconds(60),
        .model_aliases = {"h3-alias"},
        .validate_model_inventory = false,
        .id_factory =
            [this] {
              if (!ids.empty()) {
                std::string id = std::move(ids.front());
                ids.pop_front();
                return id;
              }
              return Id(++next_id);
            },
        .now =
            [this] {
              if (clock_fails) {
                throw std::runtime_error("clock failed");
              }
              return clock.load();
            },
        .runner =
            [this](const VideoRequest& request, const CancellationCheck& check,
                   VideoProgress progress, void* opaque,
                   VideoTelemetry* telemetry, std::string* error) {
              return runner.Run(request, check, progress, opaque, telemetry,
                                error);
            },
    };
  }

  void Start(std::size_t capacity = 1) {
    service = std::make_unique<typename Api::Service>(Options(capacity));
    Note("start ready=" + std::to_string(service->ready()) +
         " error=" + service->initialization_error());
  }

  void Stop() { service.reset(); }

  void Note(std::string line) { transcript.push_back(std::move(line)); }

  template<class Snapshot>
  std::string Describe(const Snapshot& job) {
    std::ostringstream out;
    out << job.id << " " << Api::Name(job.status)
        << " progress=" << job.progress << " created=" << job.created_at
        << " completed=" << job.completed_at << " expires=" << job.expires_at
        << " model=" << job.model << " size=" << job.size
        << " seconds=" << job.seconds << " format=" << job.output_format
        << " code=" << job.error_code << " message=" << job.error_message
        << " first=" << job.first_frame_sha256
        << " last=" << job.last_frame_sha256;
    return out.str();
  }

  template<class Result>
  void Record(std::string_view what, const Result& result) {
    std::string line = std::string(what) + " result=" +
                       std::to_string(static_cast<int>(result.result)) +
                       " error=" + result.error;
    if (result.job) {
      line += " job=" + Describe(*result.job);
    }
    Note(std::move(line));
  }

  void Create(std::string_view what, const typename Api::Request& request) {
    Record("create " + std::string(what), service->Create(request));
  }

  void Get(const std::string& id) { Record("get " + id, service->Get(id)); }

  void Delete(const std::string& id) {
    Record("delete " + id, service->Delete(id));
  }

  void Content(const std::string& id) {
    const auto content = service->Content(id);
    std::string line = "content " + id + " result=" +
                       std::to_string(static_cast<int>(content.result)) +
                       " error=" + content.error;
    if (content.content) {
      line += " path=" + fs::relative(content.content->path, root).string() +
              " type=" + content.content->media_type +
              " bytes=" + std::to_string(content.content->bytes) +
              " data=" + ReadAll(content.content->path);
    }
    Note(std::move(line));
  }

  // Waits until `id` is finished, then records it.
  void Finish(const std::string& id) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto job = service->Get(id).job;
      if (job && Api::Name(job->status) != "queued" &&
          Api::Name(job->status) != "in_progress") {
        Get(id);
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Fail("timed out waiting for " + id);
  }

  // Waits until `path` is gone.
  void WaitGone(const fs::path& path) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::error_code ignored;
    while (fs::exists(fs::symlink_status(path, ignored))) {
      if (std::chrono::steady_clock::now() >= deadline) {
        Fail("timed out waiting for " + path.string() + " to go");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  // Every entry under the root: type, and the contents of files.
  void Tree(std::string_view what) {
    std::vector<std::string> entries;
    std::error_code error;
    for (auto it = fs::recursive_directory_iterator(root, error);
         !error && it != fs::recursive_directory_iterator();
         it.increment(error)) {
      const fs::path relative = it->path().lexically_relative(root);
      const auto status = it->symlink_status();
      std::string entry = relative.generic_string();
      if (fs::is_symlink(status)) {
        entry += " -> link";
      } else if (fs::is_directory(status)) {
        entry += "/";
      } else {
        entry += " = " + ReadAll(it->path());
      }
      entries.push_back(std::move(entry));
    }
    std::sort(entries.begin(), entries.end());
    Note("tree " + std::string(what));
    for (auto& entry : entries) {
      Note("  " + entry);
    }
  }

  fs::path root;
  Runner runner;
  std::atomic<std::int64_t> clock{1'700'000'000};
  std::atomic<bool> clock_fails{false};
  std::deque<std::string> ids;
  int next_id{0};
  std::unique_ptr<typename Api::Service> service;
  std::vector<std::string> transcript;
};

template<class Api>
typename Api::Request Video(std::string model, std::string_view preset,
                            std::string prompt = "A red fox") {
  typename Api::Request request{
      .model = std::move(model),
      .prompt = std::move(prompt),
      .size = "512x512",
      .seconds = "1",
      .output_format = "mp4",
      .parameters = Preset(preset),
      .seed = 7,
      .first_frame_bytes = {},
      .last_frame_bytes = {},
  };
  if (request.parameters.preset == "exact-1344x768") {
    request.size = "1344x768";
    request.seconds = "5";
  }
  return request;
}

template<class Api>
typename Api::Request Frame() {
  auto request = Video<Api>("minimax-h3-dev", "dev");
  request.size = "256x256";
  request.output_format = "ppm";
  request.parameters.selected_frames = {11};
  return request;
}

std::vector<std::uint8_t> Bytes(std::string_view text) {
  return {text.begin(), text.end()};
}

// Every admission check, and keyframes staged with a job.
template<class Api>
void Admission(Run<Api>& run) {
  run.Start(64);
  using Request = typename Api::Request;
  std::vector<std::pair<std::string, Request>> requests;
  const auto add = [&](std::string what, Request request) {
    requests.emplace_back(std::move(what), std::move(request));
  };
  add("fast", Video<Api>("minimax-h3", "fast"));
  add("exact", Video<Api>("minimax-h3-exact", "exact"));
  add("fast-model", Video<Api>("minimax-h3-fast", "fast"));
  add("aggressive", Video<Api>("minimax-h3-aggressive", "aggressive"));
  add("fullres", Video<Api>("minimax-h3-fullres", "fullres"));
  add("root-fullres", Video<Api>("minimax-h3", "fullres"));
  add("frame", Frame<Api>());
  add("unknown-model", Video<Api>("minimax-h4", "fast"));
  add("alias-model", Video<Api>("h3-alias", "fast"));
  add("empty-prompt", Video<Api>("minimax-h3", "fast", ""));
  add("nul-prompt", Video<Api>("minimax-h3", "fast", std::string("A\0B", 3)));
  add("preset-mismatch", Video<Api>("minimax-h3-exact", "fast"));
  add("dev-as-mp4", Video<Api>("minimax-h3-dev", "dev"));
  const auto with = [&](std::string what, auto change) {
    auto request = Video<Api>("minimax-h3", "fast");
    change(request);
    add(std::move(what), std::move(request));
  };
  with("webm", [](Request& r) { r.output_format = "webm"; });
  with("upper-mp4", [](Request& r) { r.output_format = "MP4"; });
  with("ppm-format", [](Request& r) { r.output_format = "ppm"; });
  with("size", [](Request& r) { r.size = "512x511"; });
  with("seconds-0", [](Request& r) { r.seconds = "0"; });
  with("seconds-5", [](Request& r) { r.seconds = "5"; });
  with("seconds-text", [](Request& r) { r.seconds = "one"; });
  with("frames", [](Request& r) { ++r.parameters.frames; });
  with("width", [](Request& r) { r.parameters.output_width = 511; });
  with("height", [](Request& r) { r.parameters.output_height = 511; });
  with("mux", [](Request& r) { r.parameters.mux = false; });
  with("audio", [](Request& r) { r.parameters.decode_audio = false; });
  with("selected", [](Request& r) { r.parameters.selected_frames = {1}; });
  with("evaluations", [](Request& r) { r.parameters.evaluations = 0; });
  with("first-frame",
       [](Request& r) { r.first_frame_bytes = Bytes("first image"); });
  with("last-frame",
       [](Request& r) { r.last_frame_bytes = Bytes("last image"); });
  with("both-frames", [](Request& r) {
    r.first_frame_bytes = Bytes("first");
    r.last_frame_bytes = Bytes("last");
  });
  auto frame = Frame<Api>();
  frame.parameters.selected_frames = {0, 11};
  add("frame-two-selected", frame);
  frame = Frame<Api>();
  frame.size = "512x512";
  add("frame-size", frame);
  frame = Frame<Api>();
  frame.parameters.mux = true;
  add("frame-mux", frame);
  for (const auto& [what, request] : requests) {
    run.Create(what, request);
  }
  // IDs: malformed, taken by a job, or by a directory or dangling symlink.
  for (std::string id :
       {std::string("video_00000000000000000000000G"),
        std::string("video_0001"), Id(1), Id(1000), Id(1001)}) {
    run.ids.push_back(id);
  }
  fs::create_directories(run.root / Id(1000));
  fs::create_symlink(run.root / "missing", run.root / Id(1001));
  for (const char* what :
       {"bad-id", "short-id", "duplicate-id", "taken-dir", "dangling-dir"}) {
    run.Create(what, Video<Api>("minimax-h3", "fast"));
  }
  run.runner.WaitForCalls(1);
  run.Tree("admitted");
  run.Stop();
  run.Tree("stopped");
}

// A job's way through the queue, its output, and deletion.
template<class Api>
void Lifecycle(Run<Api>& run) {
  run.Start(1);
  run.Create("first", Video<Api>("minimax-h3", "fast", "private prompt"));
  run.runner.WaitForCalls(1);
  run.Get(Id(1));
  run.Content(Id(1));
  run.Create("second", Video<Api>("minimax-h3", "fast"));
  run.Create("third", Video<Api>("minimax-h3", "fast"));
  run.Content(Id(2));
  run.Delete(Id(2));
  run.Get(Id(2));
  run.Tree("one running, one deleted");
  run.runner.Release();
  run.Finish(Id(1));
  run.Content(Id(1));
  run.Tree("completed");
  run.Get("video_0001");
  run.Get(Id(99));
  run.Content(Id(99));
  run.Content("../" + Id(1));
  run.Delete(Id(99));
  run.Delete(Id(1));
  run.Get(Id(1));
  run.Tree("deleted");
}

// How each runner outcome finishes a job, and what stays on disk.
template<class Api>
void Outcomes(Run<Api>& run) {
  fs::create_directories(run.root.parent_path());
  std::ofstream(run.root.parent_path() /
                (run.root.filename().string() + "-outside"))
      << "outside";
  run.Start(1);
  const std::vector<std::pair<Outcome, bool>> outcomes = {
      {Outcome::kFail, false},         {Outcome::kThrow, false},
      {Outcome::kThrowUnknown, false}, {Outcome::kSymlinkOutput, false},
      {Outcome::kNoOutput, false},     {Outcome::kSucceed, true},
      {Outcome::kNoOutput, true},      {Outcome::kSucceed, false},
  };
  int number = 0;
  for (const auto& [outcome, frame] : outcomes) {
    ++number;
    run.runner.Then(outcome);
    run.Create("outcome " + std::to_string(number),
               frame ? Frame<Api>() : Video<Api>("minimax-h3", "fast"));
    run.runner.WaitForCalls(number);
    run.runner.Release();
    run.Finish(Id(number));
    run.Content(Id(number));
  }
  run.Tree("finished");
}

// A running job deleted, then the service stopped with one running and one
// queued.
template<class Api>
void Cancellation(Run<Api>& run) {
  run.Start(1);
  run.Create("running", Video<Api>("minimax-h3", "fast"));
  run.runner.WaitForCalls(1);
  run.Delete(Id(1));
  run.WaitGone(run.root / Id(1));
  run.Get(Id(1));
  run.Create("next", Video<Api>("minimax-h3", "fast"));
  run.runner.WaitForCalls(2);
  run.Create("queued", Video<Api>("minimax-h3", "fast"));
  run.Stop();
  run.Tree("stopped");
}

// Expiry at the TTL, swept by any call.
template<class Api>
void Expiry(Run<Api>& run) {
  run.Start(1);
  run.Create("job", Video<Api>("minimax-h3", "fast"));
  run.runner.WaitForCalls(1);
  run.runner.Release();
  run.Finish(Id(1));
  run.clock += 59;
  run.Get(Id(1));
  run.clock += 1;
  run.Content(Id(2));
  run.Tree("expired");
  run.Get(Id(1));
}

std::string CompletedJson(std::string_view id,
                          std::string_view schema = "gufo.video-job.v2",
                          std::string_view extra = "") {
  std::string json = "{\"schema\":\"" + std::string(schema) + "\",\"id\":\"" +
                     std::string(id) +
                     "\",\"status\":\"completed\",\"progress\":100,"
                     "\"created_at\":1700000000,\"completed_at\":1700000001,"
                     "\"expires_at\":1700000100,\"model\":\"minimax-h3\","
                     "\"size\":\"512x512\",\"seconds\":\"1\","
                     "\"output_format\":\"mp4\",\"error\":null";
  json += extra;
  return json + "}\n";
}

std::string Replace(std::string text, std::string_view from,
                    std::string_view to) {
  const auto at = text.find(from);
  if (at == std::string::npos) {
    Fail("fixture lacks " + std::string(from));
  }
  return text.replace(at, from.size(), to);
}

// Restart recovery over stored job directories, valid and broken.
template<class Api>
void Recovery(Run<Api>& run) {
  const fs::path& root = run.root;
  fs::create_directories(root);
  const fs::path outside =
      root.parent_path() / (root.filename().string() + "-outside");
  fs::create_directories(outside);
  std::ofstream(outside / "output.mp4") << "outside";
  std::ofstream(outside / "job.json") << CompletedJson(Id(30));
  std::vector<std::string> ids;
  int number = 0;
  const auto job = [&](std::string json, std::string_view output = "mp4",
                       std::string id = "") {
    if (id.empty()) {
      id = Id(++number);
    }
    ids.push_back(id);
    fs::create_directories(root / id);
    if (!json.empty()) {
      std::ofstream(root / id / "job.json") << json;
    }
    if (output == "mp4") {
      std::ofstream(root / id / "output.mp4") << "video " << id;
    } else if (output == "ppm") {
      std::ofstream(root / id / "output.ppm") << "frame " << id;
    } else if (output == "symlink") {
      fs::create_symlink(outside / "output.mp4", root / id / "output.mp4");
    } else if (output == "directory") {
      fs::create_directories(root / id / "output.mp4");
    }
    return id;
  };
  const auto with = [&](std::string_view from, std::string_view to,
                        std::string_view output = "mp4") {
    const std::string id = Id(number + 1);
    job(Replace(CompletedJson(id), from, to), output);
  };
  job(CompletedJson(Id(1), "gufo.video-job.v1"));
  job(CompletedJson(
      Id(2), "gufo.video-job.v2",
      ",\"keyframes\":{\"first_frame\":{\"file\":\"first_frame.img\","
      "\"sha256\":\"aa\"},\"last_frame\":{\"sha256\":\"bb\"}}"));
  job(CompletedJson(Id(3), "gufo.video-job.v2",
                    ",\"keyframes\":{\"first_frame\":7,\"last_frame\":{}}"));
  with("\"512x512\"", "\"256x256\"", "ppm");
  with("\"mp4\"", "\"ppm\"", "ppm");
  with("gufo.video-job.v2", "gufo.video-job.v3");
  with("\"id\":\"video_", "\"id\":\"video_f");
  with("minimax-h3", "minimax-h3-fullres");
  with("minimax-h3", "minimax-h4");
  with("\"seconds\":\"1\"", "\"seconds\":\"2\"");
  with("\"512x512\"", "\"1344x768\"");
  with("\"progress\":100", "\"progress\":99");
  with("\"progress\":100", "\"progress\":100.5");
  with("\"progress\":100", "\"progress\":\"100\"");
  with("\"created_at\":1700000000", "\"created_at\":0");
  with("\"created_at\":1700000000", "\"created_at\":1e30");
  with("\"completed_at\":1700000001", "\"completed_at\":1699999999");
  with("\"expires_at\":1700000100", "\"expires_at\":1700000001");
  with("\"expires_at\":1700000100", "\"expires_at\":1700000000");
  with("\"status\":\"completed\"", "\"status\":\"failed\"");
  job(Replace(
      Replace(Replace(CompletedJson(Id(number + 1)),
                      "\"created_at\":1700000000", "\"created_at\":1699990000"),
              "\"completed_at\":1700000001", "\"completed_at\":1699990001"),
      "\"expires_at\":1700000100", "\"expires_at\":1699999999"));
  // The largest double below 2^63. At 2^63, which 9223372036854775807 reads
  // as, C++ cast out of range (undefined; INT64_MIN on x86) where Rust
  // saturates to INT64_MAX: both never expire, but report different times.
  job(Replace(CompletedJson(Id(number + 1)), "\"expires_at\":1700000100",
              "\"expires_at\":9223372036854774784"));
  job(CompletedJson(Id(number + 1)), "none");
  job(CompletedJson(Id(number + 1)), "symlink");
  job(CompletedJson(Id(number + 1)), "directory");
  job("", "mp4");
  job("not json", "mp4");
  job("[1,2]", "mp4");
  const std::string partial = job(CompletedJson(Id(number + 1)));
  std::ofstream(root / partial / "job.json.gufo-partial-1-2") << "partial";
  fs::create_directories(root / partial / "frames.gufo-partial-3-4");
  ids.push_back(Id(30));
  fs::create_directory_symlink(outside, root / Id(30));
  fs::create_directories(root / "not-a-job");
  std::ofstream(root / Id(31)) << CompletedJson(Id(31));
  ids.push_back(Id(31));
  std::ofstream(root / "stray.txt") << "stray";
  run.Tree("stored");
  run.Start(1);
  for (const auto& id : ids) {
    run.Get(id);
  }
  run.Tree("recovered");
}

// Storage that cannot be created, or written.
template<class Api>
void Storage(Run<Api>& run) {
  fs::create_directories(run.root.parent_path());
  std::ofstream(run.root) << "a file";
  run.Start(1);
  run.Create("not started", Video<Api>("minimax-h3", "fast"));
  run.Get(Id(1));
  run.Content(Id(1));
  run.Delete(Id(1));
  run.Stop();
  fs::remove(run.root);
  run.Start(1);
  read_only_root = run.root;
  fs::permissions(run.root, fs::perms::owner_read | fs::perms::owner_exec);
  run.Create("read-only", Video<Api>("minimax-h3", "fast"));
  auto keyframed = Video<Api>("minimax-h3", "fast");
  keyframed.first_frame_bytes = Bytes("first");
  run.Create("read-only keyframe", keyframed);
  fs::permissions(run.root, fs::perms::owner_all);
  read_only_root.clear();
  run.Stop();
  for (int variant = 0; variant < 4; ++variant) {
    auto options = run.Options(variant == 0 ? 0 : 1);
    if (variant == 1) {
      options.artifact_ttl = std::chrono::seconds(0);
    } else if (variant == 2) {
      options.storage_root.clear();
    } else if (variant == 3) {
      options.source_manifest.clear();
    }
    const typename Api::Service service(std::move(options));
    run.Note("config ready=" + std::to_string(service.ready()) +
             " error=" + service.initialization_error());
  }
}

// A clock that throws during Create: the call throws and admits nothing.
template<class Api>
void Clock(Run<Api>& run) {
  run.Start(1);
  run.clock_fails = true;
  try {
    run.Create("clock fails", Video<Api>("minimax-h3", "fast"));
    run.Note("create returned");
  } catch (const std::exception& exception) {
    run.Note(std::string("create threw ") + exception.what());
  }
  run.clock_fails = false;
  run.Tree("after the failed create");
  // One completed, one running and one queued job: lookups and deletions
  // with the clock failing throw and change nothing.
  run.Create("completes", Video<Api>("minimax-h3", "fast"));
  run.runner.WaitForCalls(1);
  run.runner.Release();
  run.Finish(Id(2));
  run.Create("runs", Video<Api>("minimax-h3", "fast"));
  run.runner.WaitForCalls(2);
  run.Create("waits", Video<Api>("minimax-h3", "fast"));
  run.clock_fails = true;
  for (const auto& id : {Id(2), Id(3), Id(4)}) {
    for (const std::string_view call : {"get", "content", "delete"}) {
      try {
        if (call == "get") {
          (void)run.service->Get(id);
        } else if (call == "content") {
          (void)run.service->Content(id);
        } else {
          (void)run.service->Delete(id);
        }
        run.Note(std::string(call) + " " + id + " returned");
      } catch (const std::exception& exception) {
        run.Note(std::string(call) + " " + id + " threw " + exception.what());
      }
    }
  }
  run.clock_fails = false;
  run.Get(Id(2));
  run.Get(Id(3));
  run.Get(Id(4));
  run.Tree("after the failed calls");
}

// A completed job stored by one implementation, recovered by another.
template<class Writer, class Reader>
std::vector<std::string> Handover(const fs::path& base) {
  const fs::path root = base / "storage";
  const fs::path outside = base / "outside";
  {
    Run<Writer> writer(root, outside);
    writer.Start(1);
    auto request = Video<Writer>("minimax-h3", "fast");
    request.first_frame_bytes = Bytes("first");
    writer.Create("stored", request);
    writer.runner.WaitForCalls(1);
    writer.runner.Release();
    writer.Finish(Id(1));
    if constexpr (std::is_same_v<Writer, Current>) {
      // The Rust worker adds the job's keyframe provenance to the provider's
      // report (#1602), which the frozen C++ service never did. Check that
      // member, then remove it: the rest must stay the C++ bytes.
      const auto job = writer.service->Get(Id(1)).job;
      const fs::path path = root / Id(1) / "parameters.json";
      const std::string report = ReadAll(path);
      const std::string member =
          ",\n  \"keyframes\": {\"first_frame\":{\"file\":\"first_frame.img\","
          "\"sha256\":\"" +
          (job ? job->first_frame_sha256 : std::string()) + "\"}}\n}\n";
      if (!job || job->first_frame_sha256.empty() ||
          !report.ends_with(member)) {
        Fail("parameters.json lacks the keyframe provenance: " + report);
      }
      std::ofstream(path, std::ios::binary | std::ios::trunc)
          << report.substr(0, report.size() - member.size()) << "\n}\n";
    }
  }
  Run<Reader> reader(root, outside);
  reader.Start(1);
  reader.Get(Id(1));
  reader.Content(Id(1));
  reader.Tree("recovered");
  return reader.transcript;
}

int Compare(std::string_view name, const std::vector<std::string>& expected,
            const std::vector<std::string>& actual) {
  for (std::size_t line = 0; line < std::max(expected.size(), actual.size());
       ++line) {
    const std::string want = line < expected.size() ? expected[line] : "<end>";
    const std::string got = line < actual.size() ? actual[line] : "<end>";
    if (want != got) {
      std::cerr << name << " differs at line " << line + 1
                << "\n  C++:  " << want << "\n  Rust: " << got << '\n';
      return 1;
    }
  }
  return 0;
}

template<template<class> class Scenario>
int Check(std::string_view name, const fs::path& base) {
  Run<Reference> before(base / ("reference-" + std::string(name)),
                        base / ("reference-" + std::string(name) + "-outside"));
  Scenario<Reference>{}(before);
  before.Stop();
  Run<Current> after(base / ("rust-" + std::string(name)),
                     base / ("rust-" + std::string(name) + "-outside"));
  Scenario<Current>{}(after);
  after.Stop();
  return Compare(name, before.transcript, after.transcript);
}

#define SCENARIO(Name)                                  \
  template<class Api>                                   \
  struct Name##Scenario {                               \
    void operator()(Run<Api>& run) const { Name(run); } \
  };
SCENARIO(Admission)
SCENARIO(Lifecycle)
SCENARIO(Outcomes)
SCENARIO(Cancellation)
SCENARIO(Expiry)
SCENARIO(Recovery)
SCENARIO(Storage)
SCENARIO(Clock)
#undef SCENARIO

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main() {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  const fs::path base =
      fs::temp_directory_path() / ("gufo-video-jobs-reference-" +
                                   std::to_string(gufo::platform::ProcessId()));
  std::error_code ignored;
  fs::remove_all(base, ignored);
  int failures = 0;
  failures += Check<AdmissionScenario>("admission", base);
  failures += Check<LifecycleScenario>("lifecycle", base);
  failures += Check<OutcomesScenario>("outcomes", base);
  failures += Check<CancellationScenario>("cancellation", base);
  failures += Check<ExpiryScenario>("expiry", base);
  failures += Check<RecoveryScenario>("recovery", base);
  failures += Check<StorageScenario>("storage", base);
  failures += Check<ClockScenario>("clock", base);
  const auto expected = Handover<Reference, Reference>(base / "handover-cc");
  failures += Compare("handover C++ to Rust", expected,
                      Handover<Reference, Current>(base / "handover-cr"));
  failures += Compare("handover Rust to C++", expected,
                      Handover<Current, Reference>(base / "handover-rc"));
  failures += Compare("handover Rust to Rust", expected,
                      Handover<Current, Current>(base / "handover-rr"));
  fs::permissions(base, fs::perms::owner_all, ignored);
  fs::remove_all(base, ignored);
  if (failures != 0) {
    Fail(std::to_string(failures) + " scenario(s) differ");
  }
  std::cout << "video_jobs_reference_test: ok\n";
  return 0;
}
