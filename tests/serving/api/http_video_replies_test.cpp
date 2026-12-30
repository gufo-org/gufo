// Sends fixed requests over sockets to a server of the MiniMax H3 video routes
// and compares each reply, log line and trace record, apart from clocks, with
// http_video_replies.golden: what a request may ask for, what reaches the
// runner, a job's states, its content and byte ranges. The golden was recorded
// from the C++ handlers. `--record` prints a new one.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/platform/os/process.hpp"
#include "tests/serving/api/http_replies_server.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/video_jobs.hpp"

namespace {

using namespace gufo::http_replies;

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;

constexpr std::string_view kPath = "/v1/videos";
constexpr std::string_view kForm =
    "Content-Type: multipart/form-data; boundary=B\r\n";

// An 8x8 PNG.
constexpr std::string_view kPngHex =
    "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc0000"
    "00d34944415478da01c80037ff00890e1b896bb8a51d9175f4f62070f7458b646d01cd"
    "846a820061259381f9d054edc912acceee87efd4e2fcb59d8530c7da0045b40b0b32e8"
    "b78d01e387a69985e7d495948ef83db07832006e99832f770077db39e9e57ef74adf95"
    "032c71f1f5badb8a002fb5fbe52618bcb871f32656b9b6d7128bc4136aad9351e20078"
    "e9738ea030a904a918aa2eeea9cf758f5ce44265893b3a005613eb7a4548db9fe13fd1"
    "068003c7926df491591d77f792006f1563627560ef6a1999fadeb3a4bf69878c838ed5"
    "46e6ea8a8b677f8f947a010000000049454e44ae426082";

std::string Png() {
  std::string bytes;
  for (std::size_t i = 0; i < kPngHex.size(); i += 2)
    bytes += static_cast<char>(
        std::stoi(std::string(kPngHex.substr(i, 2)), nullptr, 16));
  return bytes;
}

std::string DataUrl(std::string_view type, std::string_view bytes) {
  return "data:" + std::string(type) + ";base64," +
         gufo::core::EncodeBase64(bytes);
}

/// Runs jobs as their prompt says, and tells what reached it.
struct Runner {
  std::mutex mutex;
  std::condition_variable changed;
  bool open{false};
  int waiting{0};
  int finished{0};
  std::string seen;
  std::string frame{"0123456789"};
  std::string movie{"movie"};

  bool Run(const ext::VideoRequest& request,
           const ext::CancellationCheck& cancelled, ext::VideoProgress progress,
           void* opaque, std::string* error) {
    Note(request);
    progress("denoiser", 1, 2, opaque);
    if (request.prompt.starts_with("wait")) {
      std::unique_lock lock(mutex);
      ++waiting;
      changed.notify_all();
      while (!open && !cancelled())
        changed.wait_for(lock, std::chrono::milliseconds(5));
      --waiting;
      if (!open) {
        *error = "cancelled";
        return Done(false);
      }
    }
    const std::scoped_lock lock(mutex);
    if (request.prompt == "broken") {
      *error = "the \"runner\" broke";
      return Done(false);
    }
    if (request.prompt == "throws")
      throw std::runtime_error("the runner threw");
    if (request.prompt == "no output")
      return Done(true);
    if (request.parameters.selected_frames.empty()) {
      std::ofstream(request.output_path, std::ios::binary) << movie;
    } else {
      std::string number =
          std::to_string(request.parameters.selected_frames.front());
      number.insert(0, 4 - std::min<std::size_t>(number.size(), 4), '0');
      std::error_code ignored;
      fs::create_directories(request.frames_directory, ignored);
      std::ofstream(request.frames_directory / ("frame-" + number + ".ppm"),
                    std::ios::binary)
          << frame;
    }
    return Done(true);
  }

  bool Done(bool success) {
    ++finished;
    changed.notify_all();
    return success;
  }

  void Note(const ext::VideoRequest& request) {
    const auto& p = request.parameters;
    std::ostringstream out;
    out << "prompt=" << request.prompt.substr(0, 40)
        << " bytes=" << request.prompt.size() << " seed=" << request.seed
        << " preset=" << p.preset << " internal=" << p.internal_width << 'x'
        << p.internal_height << " output=" << p.output_width << 'x'
        << p.output_height << " frames=" << p.frames
        << " evaluations=" << p.evaluations << " blocks=" << p.active_blocks
        << " reuse=" << p.reuse_interval
        << " flags=" << p.row_parallel_attention << p.decode_audio << p.mux
        << " selected=";
    for (const int selected : p.selected_frames)
      out << selected << ',';
    for (const auto& [name, path] :
         {std::pair{" first=", request.first_frame_path},
          std::pair{" last=", request.last_frame_path}})
      if (!path.empty())
        out << name << path.filename().string() << ':' << fs::file_size(path);
    if (!p.aspect_ratio.empty())
      out << " ratio=" << p.aspect_ratio;
    for (const auto& path : request.reference_paths)
      out << ' ' << path.filename().string() << ':' << fs::file_size(path);
    for (const auto& lora : request.loras)
      out << " lora=" << lora.path.string() << '@' << lora.strength;
    const std::scoped_lock lock(mutex);
    seen += out.str() + '\n';
  }

  void Open(bool value) {
    const std::scoped_lock lock(mutex);
    open = value;
    changed.notify_all();
  }
  void AwaitWaiting() {
    std::unique_lock lock(mutex);
    if (!changed.wait_for(lock, std::chrono::seconds(20),
                          [this] { return waiting > 0; }))
      throw std::runtime_error("the runner did not start");
  }
};

/// A video service with counted IDs and a set clock.
struct Bench {
  explicit Bench(const fs::path& root, std::size_t capacity = 1, int first = 0,
                 std::vector<ext::VideoLora> loras = {})
      : next(first),
        service(std::make_shared<server::VideoJobService>(
            server::VideoJobServiceOptions{
                .model_root = "/models/MiniMax-H3",
                .source_manifest = "/models/manifest.json",
                .storage_root = root,
                .queue_capacity = capacity,
                .artifact_ttl = std::chrono::hours(1),
                .model_aliases = {"video-alias"},
                .id_factory = [this] { return Id(++next); },
                .now = [this] { return now.load(); },
                .runner =
                    [this](const ext::VideoRequest& request,
                           const ext::CancellationCheck& cancelled,
                           ext::VideoProgress progress, void* opaque,
                           ext::VideoTelemetry*, std::string* error) {
                      return runner.Run(request, cancelled, progress, opaque,
                                        error);
                    },
                .loras = std::move(loras),
            })),
        served(Make({.video = service})) {}

  static std::string Id(int number) {
    const std::string digits = std::to_string(number);
    return "video_" + std::string(24 - digits.size(), '0') + digits;
  }
  [[nodiscard]] std::string Job(int number, std::string_view rest = {}) const {
    return std::string(kPath) + '/' + Id(number) + std::string(rest);
  }

  void Post(std::string_view name, std::string_view body) const {
    served.Post(name, kPath, body);
  }
  /// The members of a JSON request beside a prompt.
  void Ask(std::string_view members) const {
    served.Post(members, kPath,
                (members.starts_with("\"model\"")
                     ? R"({"prompt":"x",)"
                     : R"({"model":"minimax-h3","prompt":"x",)") +
                    std::string(members) + "}");
  }
  void Form(std::string_view name,
            const std::vector<std::array<std::string, 3>>& parts) const {
    std::string body;
    for (const auto& [field, value, file] : parts) {
      body += "--B\r\nContent-Disposition: form-data; name=\"" + field + '"';
      if (!file.empty())
        body += "; filename=\"" + file + "\"\r\nContent-Type: image/png";
      body += "\r\n\r\n" + value + "\r\n";
    }
    served.Post(name, kPath, body + "--B--\r\n", kForm);
  }
  void Method(std::string_view method, std::string_view path,
              std::string_view name = {}) const {
    served.Ask(
        std::string(method) + ' ' + std::string(path) + std::string(name),
        std::string(method) + ' ' + std::string(path) +
            " HTTP/1.1\r\nHost: test\r\nContent-Length: 0\r\n\r\n");
  }

  /// Until no job is queued or running.
  void Idle() const {
    for (int tries = 0; tries < 4000; ++tries) {
      const auto counts = service->counts();
      if (counts.queued + counts.running == 0)
        return;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("the queue does not drain");
  }
  /// What reached the runner since the last call.
  void Seen() {
    Idle();
    const std::scoped_lock lock(runner.mutex);
    transcript << "--- reached the runner\n"
               << Visible(std::exchange(runner.seen, {}));
  }

  Runner runner;
  std::atomic<int> next;
  std::atomic<std::int64_t> now{1000};
  std::shared_ptr<server::VideoJobService> service;
  Served served;
};

// ---- What a request may ask for ----

void Fields(const fs::path& base) {
  Section("fields");
  Bench bench(base / "fields", 1000);
  for (const std::string_view body :
       {"", "{", "[]", "null", "\"x\"", "{}", R"({"prompt":"x"})",
        R"({"prompt":""})", R"({"prompt":null})", R"({"prompt":1})",
        R"({"prompt":["x"]})", R"({"prompt":"a\u0000b"})",
        R"({"prompt":"\ud800"})", "{\"prompt\":\"\xc3\xa9 \\\"q\\\" \\n\"}",
        R"({"prompt":"x"} trailing)", R"({"prompt":"x","prompt":"y"})",
        R"({"model":"minimax-h3"})", "{\"prompt\":\"\xff\"}"})
    bench.Post(body, body);
  bench.Post("no model", R"({"prompt":"x","seconds":5})");
  for (const std::string_view model :
       {"null", "1", "\"\"", "\"minimax-h3\"", "\"minimax-h3-exact\"",
        "\"minimax-h3-fast\"", "\"minimax-h3-aggressive\"",
        "\"minimax-h3-dev\"", "\"minimax-h3-fullres\"", "\"video-alias\"",
        "\"MiniMax-H3\"", "\"other\"", "\"minimax-h3\\u0000\""})
    for (const std::string_view rest :
         {R"("seconds":"5")", R"("seconds":"5","gufo":{"preset":"fast"})",
          R"("seconds":"5","size":"1344x768")"})
      bench.Ask("\"model\":" + std::string(model) + ',' + std::string(rest));
  for (const std::string_view seconds : {"null",
                                         "true",
                                         "\"\"",
                                         "\"0\"",
                                         "0",
                                         "\"1\"",
                                         "1",
                                         "2",
                                         "4",
                                         "5",
                                         "\"5\"",
                                         "5.0",
                                         "5.5",
                                         "\"5.0\"",
                                         "\" 5\"",
                                         "\"05\"",
                                         "6",
                                         "10",
                                         "14",
                                         "14.375",
                                         "15",
                                         "16",
                                         "-5",
                                         "1e1",
                                         "1e400",
                                         "\"99999999999999999999\"",
                                         "\"5\\u0000\"",
                                         "[5]",
                                         "4294967301",
                                         "1e21",
                                         "-0",
                                         "5.50",
                                         "5e0"})
    bench.Ask("\"seconds\":" + std::string(seconds));
  for (const std::string_view size :
       {"null", "512", "\"\"", "\"512x512\"", "\"256x256\"", "\"1344x768\"",
        "\"768x1344\"", "\"1024x1024\"", "\"512X512\"", "\"0x0\"",
        "\"a \\\"size\\\"\"", "[]"})
    bench.Ask("\"seconds\":5,\"size\":" + std::string(size));
  for (const std::string_view extra :
       {R"("input_reference":"a.png")", R"("input_reference":null)",
        R"("references":[])", R"("user":"me","n":3)", R"("stream":true)"})
    bench.Ask("\"seconds\":5," + std::string(extra));
  bench.Seen();
}

void Options(const fs::path& base) {
  Section("options");
  Bench bench(base / "options", 1000);
  for (const std::string_view gufo : {"null",
                                      "1",
                                      "\"{}\"",
                                      "[]",
                                      "{}",
                                      R"({"unknown":1})",
                                      R"({"evaluations":4,"preset":"fast"})",
                                      R"({"preset":null})",
                                      R"({"preset":1})",
                                      R"({"preset":""})",
                                      R"({"preset":"exact"})",
                                      R"({"preset":"fast"})",
                                      R"({"preset":"aggressive"})",
                                      R"({"preset":"dev"})",
                                      R"({"preset":"exact-1344x768"})",
                                      R"({"preset":"development-256"})",
                                      R"({"preset":"none"})",
                                      R"({"preset":"a\u0000\"b"})",
                                      R"({"seed":null})",
                                      R"({"seed":0})",
                                      R"({"seed":-1})",
                                      R"({"seed":1.5})",
                                      R"({"seed":"7"})",
                                      R"({"seed":9007199254740991})",
                                      R"({"seed":9007199254740993})",
                                      R"({"seed":18446744073709551615})",
                                      R"({"seed":18446744073709551616})",
                                      R"({"seed":1e3})",
                                      R"({"seed":-0})",
                                      R"({"seed":1e300})",
                                      R"({"frames":124.0})",
                                      R"({"frames":null})",
                                      R"({"frames":0})",
                                      R"({"frames":-1})",
                                      R"({"frames":5})",
                                      R"({"frames":121})",
                                      R"({"frames":124})",
                                      R"({"frames":125})",
                                      R"({"frames":345})",
                                      R"({"frames":2147483648})",
                                      R"({"frames":"124"})",
                                      R"({"output_format":null})",
                                      R"({"output_format":1})",
                                      R"({"output_format":"mp4"})",
                                      R"({"output_format":"ppm"})",
                                      R"({"output_format":"MP4"})",
                                      R"({"output_format":""})",
                                      R"({"output_format":"webm"})",
                                      R"({"selected_frame":null})",
                                      R"({"selected_frame":3})",
                                      R"({"selected_frame":-1})",
                                      R"({"selected_frame":"3"})",
                                      R"({"frames":1,"frames":2})"})
    bench.Ask(R"("seconds":5,"gufo":)" + std::string(gufo));
  bench.Seen();
  // One diagnostic frame of the development preset.
  for (
      const std::string_view rest :
      {R"("size":"256x256")", R"("size":"256x256","gufo":{})",
       R"("size":"512x512","gufo":{"output_format":"ppm"})",
       R"("size":"256x256","gufo":{"output_format":"ppm"})",
       R"("size":"256x256","gufo":{"output_format":"mp4"})",
       R"("size":"256x256","gufo":{"output_format":"ppm","frames":5})",
       R"("size":"256x256","gufo":{"output_format":"ppm","frames":22})",
       R"("size":"256x256","gufo":{"output_format":"ppm","frames":23})",
       R"("size":"256x256","gufo":{"output_format":"ppm","frames":39})",
       R"("size":"256x256","gufo":{"output_format":"ppm","selected_frame":0})",
       R"("size":"256x256","gufo":{"output_format":"ppm","selected_frame":21})",
       R"("size":"256x256","gufo":{"output_format":"ppm","selected_frame":22})",
       R"("size":"256x256","gufo":{"output_format":"ppm","selected_frame":-1})",
       R"("size":"256x256","gufo":{"output_format":"ppm","preset":"exact"})"})
    bench.Ask(R"("model":"minimax-h3-dev","seconds":"1",)" + std::string(rest));
  bench.Ask(R"("seconds":5,"size":"256x256",)"
            R"("gufo":{"preset":"dev","output_format":"ppm"})");
  bench.Seen();
}

void Keyframes(const fs::path& base) {
  Section("keyframes");
  Bench bench(base / "keyframes", 1000);
  const std::string png = Png();
  const std::string good = '"' + DataUrl("image/png", png) + '"';
  const std::string cut = '"' + DataUrl("image/png", png.substr(0, 60)) + '"';
  const std::pair<std::string_view, std::string> images[] = {
      {"an image", good},
      {"cut", cut},
      {"no image", '"' + DataUrl("image/png", "text") + '"'},
      {"another type", '"' + DataUrl("image/webp", png) + '"'},
      {"no image type", '"' + DataUrl("text/plain", png) + '"'},
      {"empty data", R"("data:image/png;base64,")"},
      {"not base64", R"("data:image/png;base64,***")"},
      {"plain data", R"("data:image/png,abc")"},
      {"no comma", R"("data:image/png")"},
      {"a link", R"("https://127.0.0.1:1/a.png")"},
      {"a file", R"("file:///etc/hostname")"},
      {"empty", R"("")"},
      {"null", "null"},
      {"a number", "1"},
      {"an object", R"({"url":"x"})"}};
  for (const auto& [name, image] : images)
    for (const std::string_view field : {"first_frame", "last_frame"})
      bench.Post(std::string(name) + " as " + std::string(field),
                 R"({"model":"minimax-h3","prompt":"x","seconds":5,")" +
                     std::string(field) + "\":" + image + "}");
  const auto both = [&](std::string_view name, const std::string& first,
                        const std::string& last, std::string_view rest = {}) {
    bench.Post(
        name,
        R"({"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":)" +
            first + R"(,"last_frame":)" + last + std::string(rest) + "}");
  };
  both("both", good, good);
  both("both cut", cut, cut);
  both("a link and a cut one", images[9].second, cut);
  both("a cut one and a link", cut, images[9].second);
  both("a bad preset first", cut, cut, R"(,"gufo":{"preset":"none"})");
  both("a bad duration first", cut, cut, R"(,"gufo":{"frames":5})");
  bench.Seen();
}

/// What the model says of the references of a request: one that starts with
/// "bad" is refused.
bool CheckReferences(const ext::VideoRequest& request, std::string* error) {
  for (std::size_t i = 0; i < request.reference_paths.size(); ++i) {
    std::ifstream file(request.reference_paths[i], std::ios::binary);
    std::string start(3, '\0');
    file.read(start.data(), 3);
    if (start == "bad") {
      *error = "reference " + std::to_string(i + 1) + " is a \"bad\" clip";
      return false;
    }
  }
  return true;
}

/// How long the only reference that starts with "sound" is; one second is too
/// short for a video.
std::optional<std::string> ReferenceSeconds(std::span<const fs::path> paths,
                                            std::string* error) {
  std::string seconds;
  for (const auto& path : paths) {
    std::ifstream file(path, std::ios::binary);
    std::string kind;
    std::string length;
    if (!(file >> kind >> length) || kind != "sound")
      continue;
    if (length == "1") {
      *error = "a sound of 1 second";
      return std::nullopt;
    }
    seconds = seconds.empty() ? length : "";
  }
  return seconds;
}

void References(const fs::path& base) {
  Section("references");
  const auto registered = *ext::FindVideoProvider("minimax-h3");
  auto provider = registered;
  provider.check_references = CheckReferences;
  provider.reference_seconds = ReferenceSeconds;
  ext::RegisterVideoProvider(provider);
  Bench bench(base / "references", 1000);
  const std::string image = '"' + DataUrl("image/png", Png()) + '"';
  const std::string movie = '"' + DataUrl("VIDEO/mp4", "a movie") + '"';
  const std::string sound = '"' + DataUrl("audio/wav", "sound") + '"';
  const std::string bad = '"' + DataUrl("video/mp4", "bad movie") + '"';
  const auto ask = [&](std::string_view name, const std::string& references,
                       std::string_view rest = {}) {
    bench.Post(name, R"({"model":"minimax-h3","prompt":"x","seconds":5,)"
                     R"("references":)" +
                         references + std::string(rest) + "}");
  };
  ask("one of each", '[' + image + ',' + movie + ',' + sound + ']');
  ask("none", "[]");
  ask("no list", image);
  ask("a bad one", '[' + sound + ',' + bad + ']');
  ask("a link", R"(["https://127.0.0.1:1/a.mp4"])");
  ask("a number", '[' + image + ",1]");
  ask("another type", '[' + image + ",\"" + DataUrl("text/plain", "x") + "\"]");
  ask("not base64", R"(["data:video/mp4,abc"])");
  ask("beside a keyframe", '[' + image + ']', R"(,"last_frame":)" + image);
  ask("a bad preset first", '[' + bad + ']', R"(,"gufo":{"preset":"none"})");
  std::string many = image;
  for (int i = 0; i < 12; ++i)
    many += ',' + image;
  ask("too many", '[' + many + ']');
  const std::vector<std::array<std::string, 3>> fields = {
      {"model", "minimax-h3", ""}, {"prompt", "x", ""}, {"seconds", "5", ""}};
  const auto form = [&](std::string_view name,
                        const std::vector<std::array<std::string, 3>>& more) {
    auto parts = fields;
    parts.insert(parts.end(), more.begin(), more.end());
    bench.Form(name, parts);
  };
  form("files", {{"references", "a movie", "a.mp4"},
                 {"references", "a picture", "b.png"},
                 {"references", DataUrl("audio/wav", "sound"), ""}});
  form("a bad file", {{"references", "bad", "a.mp4"}});
  form("an empty file", {{"references", "", "a.mp4"}});
  // Without seconds, the video is as long as the one sound.
  const auto tone = [](std::string_view seconds) {
    return '"' + DataUrl("audio/wav", "sound " + std::string(seconds)) + '"';
  };
  const auto follow = [&](std::string_view name, const std::string& references,
                          std::string_view rest = {}) {
    bench.Post(name, R"({"model":"minimax-h3","prompt":"x","references":)" +
                         references + std::string(rest) + "}");
  };
  const std::string voice = '[' + image + ',' + tone("7.291667") + ']';
  follow("as long as a sound", voice);
  follow("null seconds", voice, R"(,"seconds":null)");
  follow("empty seconds", voice, R"(,"seconds":"")");
  follow("no sound", '[' + image + ']');
  follow("two sounds", '[' + tone("5") + ',' + tone("6") + ']');
  follow("a short sound", '[' + image + ',' + tone("1") + ']');
  follow("a sound and a bad one", '[' + tone("5") + ',' + bad + ']');
  follow("frames without seconds", voice, R"(,"gufo":{"frames":175})");
  follow("a frame without seconds", voice,
         R"(,"size":"256x256","gufo":{"preset":"dev","output_format":"ppm"})");
  bench.Form("a form without seconds", {{"model", "minimax-h3", ""},
                                        {"prompt", "x", ""},
                                        {"references", "sound 4.5", "a.wav"}});
  for (const std::string_view ratio :
       {R"("16:9")", R"("9:16")", R"("5:1")", R"("wide")", "null"})
    bench.Ask(R"("seconds":5,"gufo":{"aspect_ratio":)" + std::string(ratio) +
              '}');
  bench.Ask(R"("seconds":5,"first_frame":)" + image +
            R"(,"gufo":{"aspect_ratio":"1:1"})");
  bench.Seen();
  // The model's own answer: it is not installed here.
  ext::RegisterVideoProvider(registered);
  ask("without the model", '[' + image + ']');
}

void Forms(const fs::path& base) {
  Section("forms");
  Bench bench(base / "forms", 1000);
  const std::string png = Png();
  bench.Form("no model", {{"prompt", "y", ""}, {"seconds", "5", ""}});
  bench.Form(
      "a form",
      {{"model", "minimax-h3", ""}, {"prompt", "x", ""}, {"seconds", "5", ""}});
  bench.Form("all fields", {{"model", "minimax-h3-fast", ""},
                            {"prompt", "snow \xc3\xa9", ""},
                            {"size", "512x512", ""},
                            {"seconds", "5", ""},
                            {"user", "me", ""},
                            {"first_frame", png, "a.png"},
                            {"last_frame", png, "b.png"}});
  bench.Form("options", {{"model", "minimax-h3", ""},
                         {"prompt", "x", ""},
                         {"seconds", "5", ""},
                         {"gufo", R"({"seed":9})", ""}});
  bench.Form("a cut upload", {{"model", "minimax-h3", ""},
                              {"prompt", "x", ""},
                              {"seconds", "5", ""},
                              {"first_frame", png.substr(0, 60), "a.png"}});
  bench.Form("an empty upload", {{"model", "minimax-h3", ""},
                                 {"prompt", "x", ""},
                                 {"seconds", "5", ""},
                                 {"last_frame", "", "a.png"}});
  bench.Form("a data URL field",
             {{"model", "minimax-h3", ""},
              {"prompt", "x", ""},
              {"seconds", "5", ""},
              {"last_frame", DataUrl("image/png", png), ""}});
  bench.Form("a text field for an image", {{"model", "minimax-h3", ""},
                                           {"prompt", "x", ""},
                                           {"seconds", "5", ""},
                                           {"first_frame", "a.png", ""}});
  bench.Form("a reference", {{"model", "minimax-h3", ""},
                             {"prompt", "x", ""},
                             {"seconds", "5", ""},
                             {"input_reference", png, "a.png"}});
  bench.Form("a field twice", {{"model", "minimax-h3", ""},
                               {"prompt", "x", ""},
                               {"prompt", "y", ""},
                               {"seconds", "5", ""}});
  bench.Form("a file as prompt", {{"model", "minimax-h3", ""},
                                  {"prompt", "x", "a.txt"},
                                  {"seconds", "5", ""}});
  bench.Form("no fields", {});
  // Text that is not UTF-8.
  for (const std::string bad :
       {"model", "prompt", "size", "seconds", "gufo", "first_frame", "other"}) {
    std::vector<std::array<std::string, 3>> fields = {
        {"model", "minimax-h3", ""},
        {"prompt", "x", ""},
        {"seconds", "5", ""},
        {"size", "512x512", ""}};
    std::erase_if(fields, [&](const auto& field) { return field[0] == bad; });
    fields.push_back({bad, "caf\xe9", ""});
    bench.Form(bad + " as bytes", fields);
  }
  const std::string part =
      "--B\r\nContent-Disposition: form-data; name=\"prompt\"";
  bench.served.Post("a cut form", kPath, part, kForm);
  bench.served.Post("no boundary", kPath, part,
                    "Content-Type: multipart/form-data\r\n");
  const std::string json = R"({"model":"minimax-h3","prompt":"x","seconds":5})";
  for (const std::string_view type :
       {"", "Content-Type: text/plain\r\n",
        "Content-Type: application/json; charset=utf-8\r\n",
        "Content-Type: APPLICATION/JSON\r\n",
        "Content-Type: application/x-www-form-urlencoded\r\n",
        "Content-Type: \r\n", "Content-Type: application/json;x\r\n",
        "Content-Type: application/jsonx\r\n",
        "Content-Type: \tapplication/json \t; a=b\r\n",
        "Content-Type: multipart/mixed; boundary=B\r\n", "Content-Type: ;\r\n"})
    bench.served.Post("type " + Replace(std::string(type), "\r\n", ""), kPath,
                      json, type);
  bench.Seen();
}

// ---- A job's life ----

void States(const fs::path& base) {
  Section("states");
  Bench bench(base / "states");
  bench.Post("waits", R"({"model":"minimax-h3","prompt":"wait","seconds":5})");
  bench.runner.AwaitWaiting();
  bench.Post("queued", R"({"model":"minimax-h3","prompt":"x","seconds":5})");
  bench.Post("full", R"({"model":"minimax-h3","prompt":"x","seconds":5})");
  bench.Post("full and refused",
             R"({"model":"minimax-h3","prompt":"","seconds":5})");
  for (const int job : {1, 2, 3}) {
    bench.served.Get(bench.Job(job));
    bench.served.Get(bench.Job(job, "/content"));
  }
  bench.served.Get("/health");
  bench.served.Get("/ready");
  bench.served.Get("/v1/models");
  bench.Method("DELETE", bench.Job(2));
  bench.Method("DELETE", bench.Job(2), " again");
  bench.served.Get(bench.Job(2));
  bench.Method("DELETE", bench.Job(1));
  bench.served.Get(bench.Job(1));
  bench.Idle();
  bench.runner.Open(true);
  int job = bench.next;
  for (const std::string_view prompt : {"broken", "throws", "no output", "x"}) {
    bench.Post(prompt, R"({"model":"minimax-h3","prompt":")" +
                           std::string(prompt) + R"(","seconds":5})");
    ++job;
    bench.Idle();
    bench.served.Get(bench.Job(job));
    bench.served.Get(bench.Job(job, "/content"));
  }
  for (const std::string_view method :
       {"GET", "HEAD", "POST", "PUT", "PATCH", "OPTIONS", "DELETE"})
    for (const std::string& path :
         {std::string(kPath), std::string(kPath) + '/',
          bench.Job(job, "/content/"), bench.Job(job, "/other"),
          bench.Job(job, "/"), bench.Job(job, "?x=1"),
          std::string(kPath) + "/../videos", std::string(kPath) + "//content",
          std::string(kPath) + "/content", std::string(kPath) + "/video_%30",
          bench.Job(job, "/content"), bench.Job(job)})
      bench.Method(method, path);
  bench.Post("again", R"({"model":"minimax-h3","prompt":"x","seconds":5})");
  ++job;
  bench.Idle();
  bench.now = 1000 + 3599;
  bench.served.Get(bench.Job(job));
  bench.now = 1000 + 3600;
  bench.served.Get(bench.Job(job, "/content"));
  bench.served.Get(bench.Job(job));
  bench.Seen();
}

void Restart(const fs::path& base) {
  Section("restart");
  {
    Bench bench(base / "restart");
    bench.Post("made before",
               R"({"model":"minimax-h3","prompt":"x","seconds":5})");
    bench.Idle();
  }
  Bench bench(base / "restart", 1, 1);
  bench.served.Get(bench.Job(1));
  bench.served.Get(bench.Job(1, "/content"));
  bench.Method("DELETE", bench.Job(1));
  bench.served.Get(bench.Job(1));
}

// ---- Content ----

void Content(const fs::path& base) {
  Section("content");
  Bench bench(base / "content");
  bench.Post("a frame",
             R"({"model":"minimax-h3-dev","prompt":"x","size":"256x256",)"
             R"("seconds":"1","gufo":{"output_format":"ppm"}})");
  bench.Idle();
  bench.served.Get(bench.Job(1));
  const std::string content = bench.Job(1, "/content");
  for (const std::string_view range : {"bytes=0-",
                                       "bytes=0-0",
                                       "bytes=2-4",
                                       "bytes=9-9",
                                       "bytes=9-",
                                       "bytes=10-",
                                       "bytes=10-12",
                                       "bytes=8-99",
                                       "bytes=4-2",
                                       "bytes=-1",
                                       "bytes=-3",
                                       "bytes=-10",
                                       "bytes=-11",
                                       "bytes=-0",
                                       "bytes=-",
                                       "bytes=",
                                       "bytes=1",
                                       "bytes=a-b",
                                       "bytes=1-b",
                                       "bytes=+1-2",
                                       "bytes=1-+2",
                                       "bytes= 1-2",
                                       "bytes=1 - 2",
                                       " bytes=1-2 ",
                                       "bytes =1-2",
                                       "BYTES=1-2",
                                       "bytes=0-1,3-4",
                                       "bytes=0-1,",
                                       "items=0-1",
                                       "0-1",
                                       "",
                                       "bytes",
                                       "bytes=1-2-3",
                                       "bytes=0x1-2",
                                       "bytes=01-002",
                                       "bytes=0-18446744073709551615",
                                       "bytes=0-18446744073709551616",
                                       "bytes=18446744073709551616-",
                                       "bytes=-18446744073709551615",
                                       "bytes=-18446744073709551616",
                                       "bytes=1-2\t"})
    bench.served.Get(content, "Range: " + std::string(range) + "\r\n");
  bench.served.Get(content, "Range: bytes=0-1\r\nRange: bytes=2-3\r\n");
  bench.served.Get(content, "Range: bytes=0-1\r\nIf-Range: \"x\"\r\n");
  bench.served.Get(content, "If-None-Match: *\r\n");
  bench.Method("HEAD", content);

  {
    const std::scoped_lock lock(bench.runner.mutex);
    bench.runner.movie.clear();
    for (int i = 0; i < 300000; ++i)
      bench.runner.movie += static_cast<char>(i * 7 + i / 251);
  }
  bench.Post("a movie", R"({"model":"minimax-h3","prompt":"x","seconds":5})");
  bench.Idle();
  for (const std::string_view range :
       {"", "Range: bytes=0-\r\n", "Range: bytes=65535-196608\r\n",
        "Range: bytes=-70000\r\n"}) {
    const std::string reply = bench.served.Raw(
        "GET " + bench.Job(2, "/content") + " HTTP/1.1\r\nHost: test\r\n" +
        std::string(range) + "\r\n");
    const std::size_t head = reply.find("\r\n\r\n") + 4;
    std::uint64_t sum = 14695981039346656037ULL;
    for (const char c : reply.substr(head))
      sum = (sum ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    transcript << "--- a movie " << Visible(range)
               << Visible(Stable(reply.substr(0, head))) << reply.size() - head
               << " bytes, sum " << sum << '\n';
  }
  const fs::path file = base / "content" / Bench::Id(2) / "output.mp4";
  std::ofstream(file, std::ios::binary | std::ios::trunc) << "short";
  bench.served.Get(bench.Job(2, "/content"));
  bench.served.Get(bench.Job(2, "/content"), "Range: bytes=9-\r\n");
  std::ofstream(file, std::ios::binary | std::ios::trunc).close();
  bench.served.Get(bench.Job(2, "/content"));
  bench.served.Get(bench.Job(2, "/content"), "Range: bytes=0-\r\n");
  bench.served.Get(bench.Job(2, "/content"), "Range: bytes=-1\r\n");
  fs::remove(file);
  bench.served.Get(bench.Job(2, "/content"));
  bench.served.Get(bench.Job(2));
}

// ---- Limits ----

void Limits(const fs::path& base) {
  Section("limits");
  Bench bench(base / "limits");
  const auto length = [&](std::string_view name, std::size_t bytes) {
    const std::string reply = bench.served.Raw(
        "POST " + std::string(kPath) + " HTTP/1.1\r\nHost: test\r\n" +
        "Content-Length: " + std::to_string(bytes) + "\r\n\r\n");
    transcript << "--- " << name << '\n' << Visible(Stable(reply)) << '\n';
  };
  length("a body too large", std::size_t{1} << 40U);
  bench.Post("a long prompt",
             R"({"model":"minimax-h3","seconds":5,"prompt":")" +
                 std::string(300000, 'p') + "\"}");
  bench.Idle();
  for (const std::size_t over : {0, 1})
    bench.Form(over == 0 ? "the largest upload" : "an upload too large",
               {{"model", "minimax-h3", ""},
                {"prompt", "x", ""},
                {"seconds", "5", ""},
                {"last_frame", std::string((20U << 20U) + over, 'i'), "a"}});
  bench.Ask(R"("seconds":1,"size":"256x256",)"
            R"("gufo":{"preset":"fast","output_format":"ppm"})");
  bench.Post("a NUL in the prompt",
             R"({"model":"minimax-h3","prompt":"a\u0000b","seconds":5})");
  bench.Post("a deep body",
             R"({"model":"minimax-h3","prompt":"x","seconds":5,"a":)" +
                 std::string(2000, '[') + std::string(2000, ']') + "}");
  bench.Post(
      "a long preset",
      R"({"model":"minimax-h3","prompt":"x","seconds":5,"gufo":{"preset":")" +
          std::string(2000, 'p') + "\"}}");
  bench.Post("a long model", R"({"prompt":"x","seconds":5,"model":")" +
                                 std::string(2000, 'm') + "\"}");
  bench.served.Get(std::string(kPath) + '/' + std::string(2000, 'v'));
  bench.Seen();
}

/// Few steps, and the presets that need a LoRA for them.
void Turbo(const fs::path& base) {
  const auto ask = [](Bench& bench) {
    for (const std::string_view members :
         {R"("model":"minimax-h3-turbo","seconds":5)",
          R"("model":"minimax-h3-turbo-544","seconds":5)",
          R"("model":"minimax-h3-turbo-544","seconds":5,"size":"960x544")",
          R"("model":"minimax-h3-turbo-fullres","seconds":5,)"
          R"("size":"1344x768")",
          R"("seconds":5,"size":"960x544")",
          R"("seconds":5,"size":"960x544","gufo":{"preset":"fast"})",
          R"("seconds":5,"gufo":{"preset":"turbo","steps":4})",
          R"("seconds":5,"gufo":{"preset":"fast","steps":2})",
          R"("seconds":5,"gufo":{"steps":100})",
          R"("seconds":5,"gufo":{"steps":1})",
          R"("seconds":5,"gufo":{"steps":101})",
          R"("seconds":5,"gufo":{"steps":4.5})",
          R"("seconds":5,"gufo":{"steps":"4"})",
          R"("seconds":5,"gufo":{"steps":null})"})
      bench.Ask(members);
    bench.served.Get("/v1/models");
    bench.Seen();
  };
  Section("few steps without a LoRA");
  Bench plain(base / "plain", 1000);
  ask(plain);
  Section("few steps with LoRAs");
  Bench loras(base / "loras", 1000, 0,
              {{.path = "turbo.safetensors"},
               {.path = "style.safetensors", .strength = 0.5F}});
  ask(loras);
}

// ---- Without a service, log lines and trace records ----

void NoService(const fs::path& base) {
  Section("no service");
  const auto ask = [](const Served& served) {
    for (const std::string_view method : {"GET", "POST", "DELETE"})
      for (const std::string_view path :
           {"/v1/videos", "/v1/videos/", "/v1/videos/x", "/v1/videos/x/content",
            "/v1/videosx", "/v1/video"})
        served.Ask(std::string(method) + ' ' + std::string(path),
                   std::string(method) + ' ' + std::string(path) +
                       " HTTP/1.1\r\nHost: test\r\nContent-Length: "
                       "0\r\n\r\n");
  };
  ask(Served(Make({})));
  // The storage is a file, so the service does not start.
  std::ofstream(base / "occupied") << "x";
  const Bench broken(base / "occupied");
  ask(broken.served);
  broken.served.Get("/health");
  broken.served.Get("/ready");
  broken.served.Get("/v1/models");
}

void Talk(const Bench& bench) {
  const auto send = [&](std::string_view method, const std::string& path,
                        std::string_view body = {},
                        std::string_view headers = {}) {
    (void)bench.served.Raw(std::string(method) + ' ' + path +
                           " HTTP/1.1\r\nHost: test\r\n" +
                           std::string(headers) +
                           "Content-Length: " + std::to_string(body.size()) +
                           "\r\n\r\n" + std::string(body));
  };
  const std::string path(kPath);
  send("POST", path,
       R"({"model":"minimax-h3","prompt":"a private prompt","seconds":5})");
  bench.Idle();
  send("POST", path, R"({"model":"minimax-h3","prompt":"x","seconds":3})");
  send(
      "POST", path,
      R"({"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":"a.png"})");
  send("GET", bench.Job(1));
  send("GET", bench.Job(1, "/content"));
  send("GET", bench.Job(1, "/content"), {}, "Range: bytes=0-1\r\n");
  send("GET", bench.Job(1, "/content"), {}, "Range: bytes=9-\r\n");
  send("PUT", bench.Job(1));
  send("DELETE", bench.Job(1));
  send("GET", bench.Job(1));
  send("GET", bench.Job(1, "/content"));
  const std::string form =
      "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
      "minimax-h3\r\n"
      "--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n"
      "a private prompt\r\n--B--\r\n";
  send("POST", path, form, kForm);
}

/// The lines of requests; those of the job's worker come when it runs.
std::string RequestLines(const std::string& log) {
  std::istringstream lines(ByRequest(StableLog(log)));
  std::string out;
  for (std::string line; std::getline(lines, line);)
    if (line.find("request") != std::string::npos)
      out += line + '\n';
  return Visible(out);
}

void LogsAndTrace(const fs::path& base) {
  Section("logs");
  for (const auto& [level, name] :
       {std::pair{LogLevel::kInfo, "info"}, {LogLevel::kDebug, "debug"}})
    transcript << "--- " << name << '\n'
               << RequestLines(Capture(level, [&] {
                    Talk(Bench(base / (std::string("log-") + name)));
                  }));
  // Nothing: a trace does not take what clients send to the media routes.
  Section("trace");
  const fs::path trace = base / "trace.jsonl";
  if (const auto error = server::Trace::Open(trace.string()))
    throw std::runtime_error(*error);
  (void)Capture(LogLevel::kInfo, [&] { Talk(Bench(base / "traced")); });
  server::Trace::Close();
  std::ifstream recorded(trace, std::ios::binary);
  std::ostringstream content;
  content << recorded.rdbuf();
  transcript << Visible(ByRequest(StableLog(content.str())));
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main(int argc, char** argv) try {
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-http-video-" + std::to_string(gufo::platform::ProcessId()));
  std::error_code ignored;
  fs::remove_all(base, ignored);
  fs::create_directories(base);
  std::ostringstream logs;
  auto* sink = std::clog.rdbuf(logs.rdbuf());
  NoService(base);
  Section("no provider");
  {
    const Bench bench(base / "no-provider");
    bench.Ask(R"("seconds":5)");
    bench.Ask(R"("seconds":5,"gufo":{"preset":"fast"})");
    bench.Ask(R"("seconds":"")");
  }
  ext::Registry registry;
  minimax_h3_register(registry);
  Fields(base);
  Options(base);
  Keyframes(base);
  References(base);
  Forms(base);
  States(base);
  Restart(base);
  Content(base);
  Limits(base);
  Turbo(base);
  std::clog.rdbuf(sink);
  LogsAndTrace(base);
  fs::remove_all(base, ignored);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_HTTP_VIDEO_REPLIES, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "http_video_replies_test: " << failures
              << " section(s) differ\n";
    return 1;
  }
  std::cout << "http_video_replies_test: ok\n";
  return 0;
} catch (const std::exception& error) {
  const std::string text = transcript.str();
  std::cerr << "http_video_replies_test: " << error.what() << " after:\n"
            << text.substr(text.size() -
                           std::min<std::size_t>(text.size(), 1500))
            << '\n';
  return 1;
}
