// Runs fixed scenarios through a media service with injected runners, through
// the programs it starts and through the media launches of `gufo serve`, and
// compares the transcript with media_scenarios.golden: what the C++ side does
// for the gufo-media-service crate. The jobs themselves are tested there, with
// media_jobs.golden. Both were recorded from the C++ service and launch that
// the crate replaced. `--record` prints a new one.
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
#include <map>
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
#include "src/formats/base64/cpp/base64.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/launch/model_serve_launch.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/media/media_service/cpp/media_host.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/media_service.hpp"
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
using server::MediaService;
using Cancel = ext::CancellationCheck;
using namespace std::chrono_literals;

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

/// `/v1/models` of `service`.
json::Value Models(const GufoMediaService* service) {
  server::HttpRequest request;
  request.method = "GET";
  request.path = "/v1/models";
  return json::parse(gufo::test::HandleMediaRoute(request, service).body);
}

/// A client of the jobs below `path`.
struct Client {
  const MediaService& service;
  std::string path;
  static inline int made{0};

  server::HttpResponse Send(const std::string& method,
                            const std::string& target,
                            const std::string& body = {},
                            const std::string& id = {}) const {
    server::HttpRequest request;
    request.method = method;
    request.path = target;
    request.body = body;
    request.headers = {{"Content-Type", "application/json"},
                       {"X-Gufo-Job-ID", id}};
    return gufo::test::HandleMediaRoute(request, service);
  }
  /// Makes a job and returns its ID.
  std::string Start(const std::string& body) {
    const std::string digits = std::to_string(++made);
    const auto response =
        Send("POST", path, body, std::string(24 - digits.size(), '0') + digits);
    if (response.status != 202)
      throw std::runtime_error(response.body);
    return json::parse(response.body).member_str("id");
  }
  bool Delete(const std::string& id) const {
    return Send("DELETE", path + '/' + id).status == 200;
  }
  /// Waits for a job and records it with what it left.
  void End(std::string_view name, const std::string& id) const {
    json::Value job;
    Until([&] {
      job = json::parse(Send("GET", path + '/' + id).body);
      const auto status = job.member_str("status");
      return status != "queued" && status != "in_progress";
    });
    transcript << name << ": " << job.member_str("status");
    if (const auto& error = *job.find("error"); !error.is_null())
      transcript << ' ' << error.member_str("code") << " '"
                 << error.member_str("message") << '\'';
    transcript << ' ' << job.find("gufo")->dump() << '\n';
    if (job.member_str("status") != "completed")
      return;
    const auto content = Send("GET", path + '/' + id + "/content");
    transcript << "  content: " << content.body.size() << ' '
               << Hash(content.body) << '\n';
  }
  void Run(std::string_view name, const std::string& body) {
    transcript << name << ":\n";
    End("  job", Start(body));
  }
};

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
    if (fault == "refuse by throwing")
      throw std::invalid_argument("not this picture");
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

/// Decodes every video to `info` and `frames`, and joins what it is given.
struct VideoIo final : server::MediaVideoIo {
  server::MediaVideoInfo info{2, 1, 10.0, 3, true};
  std::vector<std::uint8_t> frames{10, 20, 30};

  bool Decode(const fs::path&, const fs::path& raw, server::MediaVideoInfo* out,
              std::string*) override {
    std::ofstream file(raw, std::ios::binary);
    for (const auto value : frames)
      file << std::string(static_cast<std::size_t>(info.width) *
                              static_cast<std::size_t>(info.height) * 4,
                          static_cast<char>(value));
    *out = info;
    return true;
  }
  bool Encode(const fs::path& raw, int, int, double, const fs::path&,
              const fs::path& output, std::string*) override {
    Write(output, "MP4 " + Hash(Read(raw)));
    return true;
  }
  bool ReplaceAudio(const fs::path&, const fs::path&, const fs::path& output,
                    std::string*) override {
    Write(output, "MP4 with audio");
    return true;
  }
};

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

const std::string kVideo = R"("video":"data:video/mp4;base64,dXBsb2Fk")";

// ---- The directory of the jobs ----

void JobRoot(const fs::path& base) {
  Section("job root");
  const Capture quiet;
  const auto shown = [&](std::string text) {
    return std::regex_replace(Clean(std::move(text), base),
                              std::regex("process \\d+"), "process N");
  };
  const auto check = [&](const fs::path& root) {
    const auto host = server::MediaJobsHost();
    const std::string path = server::ServePathBytes(root);
    server::ServeSink error;
    void* lock = host.lock_root(server::ServeBytes(path),
                                server::ServeSink::Write, &error);
    if (lock == nullptr)
      return "0 " + shown(error.items.at(0));
    host.unlock_root(lock);
    return std::string("1");
  };
  const auto root = base / "shutdown";
  {
    const MediaService holder(std::make_unique<ObjectRunner>(),
                              Options(root, nullptr));
    transcript << "check: " << check(root) << '\n' << "a second service: ";
    try {
      const MediaService second(std::make_unique<ObjectRunner>(),
                                Options(root, nullptr));
      transcript << "started\n";
    } catch (const std::invalid_argument& error) {
      transcript << shown(error.what()) << '\n';
    }
  }
  transcript << "check a free root: " << check(root) << '\n';
  const auto deep = base / "deep" / "er" / "root";
  transcript << "check creates the root: " << check(deep) << List(deep) << '\n';
  Write(base / "plain-file", "x");
  const auto below = check(base / "plain-file" / "root");
  transcript << "a root below a file: " << below.substr(0, below.find(": "))
             << '\n';
}

// ---- What a runner declares ----

void Construction(const fs::path& base) {
  Section("construction");
  const Capture quiet;
  const auto io = std::make_shared<VideoIo>();
  const auto root = base / "construction";
  const auto show = [](const MediaService& service) {
    const auto models = Models(service.get());
    const auto& model = models.find("data")->items().front();
    const auto capability = model.member_str("capability");
    const std::string path =
        capability == "audio_generation"    ? "/v1/audio/music"
        : capability == "frame_postprocess" ? "/v1/videos/upscale"
                                            : "/v1/3d/generations";
    std::string out(capability);
    out += " model=" + std::string(model.member_str("id")) + " serves=";
    for (const std::string name :
         {"chosen", "alias", "fake-audio", "default", ""})
      out += std::to_string(
          Client{service, path}
              .Send("POST", path, R"({"model":")" + name + R"("})")
              .status != 404);
    const auto& facts = *model.find("gufo");
    if (const auto* rate = facts.find("sample_rate"))
      out += " rate=" + rate->dump() + 'x' + facts.find("channels")->dump();
    return out;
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
}

// ---- Runner calls ----

void AudioCalls(const fs::path& base) {
  Section("audio runner");
  const Capture quiet;
  auto io = std::make_shared<VideoIo>();
  auto owned = std::make_unique<AudioRunner>();
  auto& runner = *owned;
  runner.capabilities.score_output = true;
  runner.capabilities.plan_only = true;
  runner.capabilities.video = media::MediaSupport::kOptional;
  runner.capabilities.video_format = {4.0, 64, 32};
  runner.capabilities.max_seconds = 30;
  const MediaService service(std::move(owned), Options(base / "audio", io));
  Client client{service, "/v1/audio/music"};
  const std::string song = R"({"prompt":"a song","duration":1.5})";
  const std::string scene = R"({"prompt":"a song",)" + kVideo + "}";

  Cancel kept;
  media::MediaProgress progress;
  const media::MediaAudio tone{1000, 2, std::vector<float>(3000, 0.25F)};
  runner.answer = [&](const auto&, const Cancel& cancelled,
                      const media::MediaProgress& running,
                      media::AudioGenerationResult* result, std::string*) {
    kept = cancelled;
    progress = running;
    transcript << "  progress=" << running("sing", 3, 4)
               << " cancelled=" << cancelled() << '\n';
    *result = {.audio = tone,
               .score = "X:1\nK:C\n",
               .score_format = "abc",
               .finish = media::AudioGenerationFinish::kTruncated,
               .seed = std::numeric_limits<std::uint64_t>::max(),
               .telemetry_json = R"({"b":1})"};
    return true;
  };
  client.Run("a check that is kept", song);
  transcript << "it says after the job: " << kept() << '\n'
             << "progress after the job: " << progress("late", 1, 2) << '\n';
  client.Run("video", scene);
  io->frames.pop_back();
  client.Run("a video that ends early", scene);
  // The runner takes 4 frames a second and at most 30 s.
  io->frames.assign(121, 10);
  client.Run("a video too long", scene);
  io->frames = {10, 20, 30};
  // The request passes without its video, the video does not.
  runner.validate = [](const auto& request, std::string*, std::string* error) {
    if (!request.duration_seconds)
      return true;
    transcript << "  validate duration=" << *request.duration_seconds
               << " frames=" << request.video->frames.size() << '\n';
    *error = "not this one";
    return false;
  };
  client.Run("a video the runner refuses", scene);
  runner.validate = {};

  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string* error) {
    *error = "out of memory";
    return false;
  };
  client.Run("a failed generation", song);
  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string*) { return false; };
  client.Run("a failure without a reason", song);
  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string*) -> bool {
    throw std::runtime_error("the runner threw");
  };
  client.Run("a runner that throws", song);
  runner.answer = [](const auto&, const auto&, const auto&, auto*,
                     std::string*) -> bool { throw 5; };
  client.Run("a runner that throws nothing known", song);
  runner.lost = true;
  transcript << "lost: " << client.Send("GET", client.path + "/a").body << '\n';
}

void FrameCalls(const fs::path& base) {
  Section("frame runner");
  const Capture quiet;
  auto owned = std::make_unique<FrameRunner>();
  auto& runner = *owned;
  runner.capabilities = {.upscale_factors = {2, 4},
                         .interpolate = true,
                         .max_interpolation_times = 2,
                         .max_input_width = 64,
                         .max_input_height = 48,
                         .request_options = {{.name = "denoise",
                                              .type = ext::OptionType::kInteger,
                                              .commands = {},
                                              .help = ""}}};
  const MediaService service(
      std::move(owned), Options(base / "frames", std::make_shared<VideoIo>()));
  Client videos{service, "/v1/videos/upscale"};
  Client between{service, "/v1/videos/interpolate"};
  const std::string options = R"(,"gufo":{"denoise":3}})";
  const auto upscale = [&](const std::string& name) {
    videos.Run("upscale: " + name, "{" + kVideo + options);
  };
  const auto interpolate = [&](const std::string& name) {
    between.Run("interpolate: " + name,
                R"({"multiplier":4,)" + kVideo + options);
  };
  const auto png = gufo::test::EncodePng({2, 1, {9, 9, 9, 9, 9, 9, 9, 9}});
  const std::string picture =
      R"({"image":"data:image/png;base64,)" +
      gufo::core::EncodeBase64(std::span<const std::uint8_t>(png)) +
      R"(","scale":4)" + options;
  const auto image = [&](const std::string& name) {
    const auto response = videos.Send("POST", "/v1/images/upscale", picture);
    transcript << "image: " << name << ": " << response.status << ' '
               << (response.status == 200
                       ? Hash(json::parse(response.body).find("data")->dump())
                       : response.body)
               << '\n';
  };
  for (const auto& call : std::vector<std::function<void(std::string)>>{
           upscale, interpolate, image}) {
    call("a check that is kept");
    transcript << "it says afterwards: " << runner.kept() << '\n';
  }
  for (const char* fault :
       {"prepare", "prepare without a reason", "upscale",
        "upscale without a reason", "interpolate", "throw"}) {
    runner.fault = fault;
    upscale(fault);
    interpolate(fault);
    image(fault);
  }
  // An image that the runner cannot take is the client's mistake.
  runner.fault = "refuse by throwing";
  image(runner.fault);
  runner.fault.clear();
  runner.lost = true;
  transcript << "lost: " << videos.Send("GET", videos.path + "/a").body << '\n';
}

void ObjectCalls(const fs::path& base) {
  Section("object runner");
  const Capture quiet;
  auto owned = std::make_unique<ObjectRunner>();
  auto& runner = *owned;
  runner.capabilities.request_options = {{.name = "faces",
                                          .type = ext::OptionType::kInteger,
                                          .commands = {},
                                          .help = ""}};
  const MediaService service(std::move(owned),
                             Options(base / "objects", nullptr));
  Client client{service, "/v1/3d/generations"};
  const std::string chair =
      R"({"prompt":"chair","steps":4,"response_format":"stl",)"
      R"("gufo":{"faces":9}})";
  Cancel kept;
  media::MediaProgress progress;
  runner.answer = [&](const Cancel& cancelled,
                      const media::MediaProgress& running,
                      media::ObjectGenerationResult* result, std::string*) {
    kept = cancelled;
    progress = running;
    transcript << "  progress=" << running("mesh", 1, 1)
               << " cancelled=" << cancelled() << '\n';
    result->data.assign(100'000, 7);
    result->seed = 11;
    result->telemetry_json = R"({"faces":12})";
    return true;
  };
  client.Run("a check that is kept", chair);
  transcript << "it says after the job: " << kept() << '\n'
             << "progress after the job: " << progress("late", 1, 2) << '\n';
  runner.answer = [](const auto&, const auto&, auto*, std::string*) {
    return true;
  };
  client.Run("no data", chair);
  runner.answer = [](const auto&, const auto&, auto*, std::string* error) {
    *error = "no mesh";
    return false;
  };
  client.Run("a failure", chair);
  runner.lost = true;
  transcript << "lost: " << client.Send("GET", client.path + "/a").body << '\n';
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

/// Runs FFmpeg, or FFprobe, as a job does.
std::string RunProgram(
    bool probe, const std::vector<std::string>& arguments,
    const fs::path& output, const gufo::platform::ProcessLimits& limits = {},
    const std::function<bool()>& cancelled = [] { return false; }) {
  std::vector<GufoServeBytes> views;
  for (const auto& argument : arguments)
    views.push_back(server::ServeBytes(argument));
  const GufoMediaControl control{
      .job = &cancelled,
      .cancelled = [](const void* job) noexcept -> bool {
        return (*static_cast<const std::function<bool()>*>(job))();
      },
      .progress = [](const void*, GufoServeBytes, std::uint64_t,
                     std::uint64_t) noexcept -> bool { return false; }};
  const std::string file = server::ServePathBytes(output);
  const GufoMediaProgram program{.probe = probe,
                                 .arguments = views.data(),
                                 .count = views.size(),
                                 .output = server::ServeBytes(file),
                                 .control = &control};
  std::int32_t status = -1;
  server::ServeSink text;
  server::ServeSink error;
  const int result =
      server::RunMediaProgram(&program, &status, server::ServeSink::Write,
                              &text, server::ServeSink::Write, &error, limits);
  if (result == GUFO_MEDIA_OK) {
    const auto& printed = text.items.at(0);
    return "ok status=" + std::to_string(status) + " '" +
           (printed.size() < 100 ? printed : std::to_string(printed.size())) +
           '\'';
  }
  return (result == GUFO_MEDIA_FAILED ? "failed '" : "raised '") +
         error.items.at(0) + '\'';
}

/// Makes this program FFmpeg and FFprobe while it lives.
class FakePrograms {
public:
  FakePrograms(const fs::path& directory, const fs::path& self) {
    fs::create_directories(directory);
    (void)gufo::platform::SetEnv("GUFO_MEDIA_SCENARIO_FAKE",
                                 directory.string());
    (void)gufo::platform::SetEnv("GUFO_FFMPEG", self.string());
    (void)gufo::platform::SetEnv("GUFO_FFPROBE", self.string());
  }
  ~FakePrograms() {
    for (const char* name :
         {"GUFO_MEDIA_SCENARIO_FAKE", "GUFO_FFMPEG", "GUFO_FFPROBE"})
      (void)gufo::platform::UnsetEnv(name);
  }
  FakePrograms(const FakePrograms&) = delete;
  FakePrograms& operator=(const FakePrograms&) = delete;
};

void Programs(const fs::path& base, const fs::path& self) {
  Section("programs");
  const auto directory = base / "ffmpeg";
  const FakePrograms fake(directory, self);
  const auto output = base / "out put";
  const auto run = [&](std::string_view name, bool probe) {
    const auto shown = RunProgram(
        probe,
        {probe ? "-show_entries" : "-i", "", "a \"b\" $c", output.string()},
        output);
    transcript << name << ": "
               << Clean(std::regex_replace(
                            shown, std::regex("'.*" + self.filename().string()),
                            "'<self>"),
                        base)
               << '\n'
               << Clean(Read(directory / "calls"), base);
    std::error_code ignored;
    fs::remove(directory / "calls", ignored);
  };
  Write(directory / "probe", R"({"streams":[]})");
  Write(directory / "output", "made");
  run("ffprobe", true);
  run("ffmpeg", false);
  transcript << "it wrote: " << Read(output) << '\n';
  // The answer is read up to 1 MiB.
  Write(directory / "probe", std::string(std::size_t{1} << 20U, ' '));
  run("a long answer", true);
  Write(directory / "probe", std::string((std::size_t{1} << 20U) + 1, ' '));
  run("too long an answer", true);
  Write(directory / "probe-status", "3");
  run("a failed probe", true);
  Write(directory / "status", "4");
  run("a failed decode", false);

  const auto missing = (base / "no-such-program").string();
  (void)gufo::platform::SetEnv("GUFO_FFMPEG", missing);
  (void)gufo::platform::SetEnv("GUFO_FFPROBE", missing);
  // The system's reason differs by platform.
  for (const bool probe : {false, true})
    transcript << (probe ? "no ffprobe: " : "no ffmpeg: ")
               << RunProgram(probe, {"-version"}, output).substr(0, 8) << '\n';
}

/// Video jobs whose FFmpeg hangs: it is ended, the job's files go, and the
/// next job runs.
void StuckFfmpeg(const fs::path& base, const fs::path& self) {
  Section("stuck ffmpeg");
  const auto directory = base / "stuck";
  const FakePrograms fake(directory, self);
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
    options.process_limits = {.stall = stall};
    return std::make_unique<MediaService>(std::move(runner),
                                          std::move(options));
  };
  const std::string body = "{" + kVideo + "}";
  {
    // Which of two jobs logs first is open.
    const Capture quiet;
    // It stops working: not the client's fault.
    auto service = make("stalled", 2s);
    Client client{*service, "/v1/videos/upscale"};
    for (const char* program : {"probe-hangs", "hangs"}) {
      hang(program, true);
      client.Run(program, body);
      hang(program, false);
    }
    client.Run("the next job", body);

    // The client or the server gives up on it, long before the limit.
    service = make("cancelled", 60s);
    Client patient{*service, "/v1/videos/upscale"};
    const auto start = [&] {
      hang("hangs", true);
      auto id = patient.Start(body);
      while (!fs::exists(directory / "hanging"))
        std::this_thread::sleep_for(1ms);
      hang("hangs", false);
      return id;
    };
    const auto soon = [](std::chrono::steady_clock::time_point since) {
      return std::chrono::steady_clock::now() - since < 20s;
    };
    const auto id = start();
    auto since = std::chrono::steady_clock::now();
    transcript << "deleted: " << patient.Delete(id) << '\n';
    patient.Run("after a deleted job", body);
    transcript << "  soon=" << soon(since)
               << " its files:" << List(base / "cancelled" / id) << '\n';
    // A program that writes the result is ended as well.
    hang("hangs", true);
    since = std::chrono::steady_clock::now();
    const auto ended = RunProgram(
        false, {(directory / "result.mp4").string()}, directory / "result.mp4",
        {.stall = 60s}, [&] { return fs::exists(directory / "hanging"); });
    hang("hangs", false);
    transcript << "a cancelled program: " << ended << " soon=" << soon(since)
               << '\n';

    const auto last = start();
    since = std::chrono::steady_clock::now();
    service.reset();
    transcript << "shutdown: soon=" << soon(since)
               << " its files:" << List(base / "cancelled" / last) << '\n';
  }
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
  Until([&] { return gufo::test::CountMediaJobs(*service).queued == 1; });
  RecordResponse("cancel d", send("DELETE", jobs + "/object_" + id('d')));
  RecordResponse("d, whose POST waited", held.get());
  RecordResponse("cancel a", send("DELETE", jobs + "/object_" + id('a')));
  state("a cancelled job that still runs");
  hold = false;
  gate->Open();
  Until([&] { return gufo::test::CountMediaJobs(*service).running == 0; });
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

/// One of the three media servers.
struct Kind {
  ext::Capability capability;
  std::uint32_t code;
  std::string subcommand;
};

struct LaunchConfig {
  fs::path model;
  fs::path root{"media-jobs"};
  std::uint64_t ttl_seconds{3600};
  std::vector<std::string> served_model_names;
};

/// The launch of the serve command, which owns the service it starts.
struct Launch {
  const LaunchConfig& config;
  std::uint32_t capability;
  GufoMediaService* service{nullptr};

  static int Run(void* context, const GufoServeHost* host,
                 const void** service) noexcept {
    auto& self = *static_cast<Launch*>(context);
    const std::string model = server::ServePathBytes(self.config.model);
    const std::string root = server::ServePathBytes(self.config.root);
    std::vector<GufoServeBytes> names;
    for (const auto& name : self.config.served_model_names)
      names.push_back(server::ServeBytes(name));
    GufoMediaServiceOptions options{};
    options.root = server::ServeBytes(root);
    options.ttl_seconds = static_cast<std::int64_t>(self.config.ttl_seconds);
    options.names = names.data();
    options.names_len = names.size();
    const int exit = gufo_media_service_launch(host, self.capability,
                                               server::ServeBytes(model),
                                               &options, &self.service);
    *service = self.service;
    return exit;
  }
  static void Release(void* context) noexcept {
    gufo_media_service_free(static_cast<Launch*>(context)->service);
  }
};

void Launches(const fs::path& base, const Kind& kind) {
  const auto& subcommand = kind.subcommand;
  Section("launch " + subcommand);
  const std::string command = "serve " + subcommand;
  const auto run = [&](std::string_view name, const LaunchConfig& config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false) {
    transcript << name << ":\n";
    std::string result;
    std::string log;
    {
      const Capture capture;
      ext::Registry registry;
      registry.BeginExtension({.name = "fake-extension"});
      const auto add = [&](std::string id, std::vector<ext::OptionSpec> options,
                           bool available = true) {
        registry.AddProvider({.id = std::move(id),
                              .capability = kind.capability,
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
      Launch launch{config, kind.code};
      const GufoServeLaunch owner{.context = &launch,
                                  .launch = Launch::Run,
                                  .release = Launch::Release};
      {
        server::ServeLaunchContext context(
            registry, std::move(shared),
            {.command = command, .tokens = std::move(tokens)}, check_only);
        result = Outcome([&]() -> std::string {
          server::ModelServeConfig model{.capability = kind.capability,
                                         .model = config.model,
                                         .launch = &owner,
                                         .served_model_name = {},
                                         .projector = {}};
          const auto returned = server::LaunchModelServer(context, model);
          const auto* service = context.services().model.media;
          if (returned)
            return "exit=" + std::to_string(returned->exit_code) +
                   " usage=" + std::to_string(returned->print_usage) +
                   " media=" + std::to_string(service != nullptr);
          const auto models = Models(service);
          std::string out;
          for (const auto& entry : models.find("data")->items())
            out += out.empty()
                       ? "serves " +
                             std::string(entry.member_str("capability")) +
                             " model='" + std::string(entry.member_str("id")) +
                             "' aliases="
                       : '[' + std::string(entry.member_str("id")) + ']';
          return out + " root:" + List(config.root);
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
    LaunchConfig config;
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
    const MediaService holder(std::make_unique<ObjectRunner>(),
                              Options(held.root, nullptr));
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
  for (const Kind& kind :
       {Kind{ext::Capability::kAudioGeneration, GUFO_MEDIA_AUDIO_GENERATION,
             "audio-generation"},
        Kind{ext::Capability::kFramePostprocess, GUFO_MEDIA_FRAME_POSTPROCESS,
             "frame-postprocess"},
        Kind{ext::Capability::kObjectGeneration, GUFO_MEDIA_OBJECT_GENERATION,
             "object-generation"}})
    Launches(base, kind);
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
  JobRoot(base);
  Construction(base);
  AudioCalls(base);
  FrameCalls(base);
  ObjectCalls(base);
  Programs(base, fs::absolute(argv[0]));
  StuckFfmpeg(base, fs::absolute(argv[0]));
  Routes(base);
  AllLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  return Finish(argc, argv, "media_scenario_test", GUFO_MEDIA_SCENARIOS);
}
