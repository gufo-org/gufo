// The experimental media routes against CPU fake runners and a fake video
// container: no model, no FFmpeg, no device and no socket. Covers request
// mapping, every 400 before inference, the job lifecycle, cancellation,
// `Prefer: wait` and content types.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/experimental/audio_generation.hpp"
#include "gufo/ext/experimental/frame_postprocess.hpp"
#include "gufo/ext/experimental/object_generation.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/media_service.hpp"

namespace {

namespace json = gufo::json;
namespace experimental = gufo::ext::experimental;
using gufo::ext::ImageBuffer;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::MediaService;
using gufo::server::MediaServiceOptions;
using gufo::server::MediaVideoInfo;
using gufo::server::MediaVideoIo;

int g_checks = 0;
// Job roots, removed when the suite passes.
std::vector<std::filesystem::path> g_roots;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL media_api_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  ++g_checks;
  if (!condition)
    Fail(message);
}

std::filesystem::path TempRoot(std::string_view name) {
  auto root =
      std::filesystem::temp_directory_path() /
      ("gufo-media-api-test-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       "-" + std::string(name));
  std::filesystem::remove_all(root);
  g_roots.push_back(root);
  return root;
}

// ---------------------------------------------------------------------------
// Fake video container: "FAKEVID <w> <h> <fps> <audio>\n" then RGBA frames.
// ---------------------------------------------------------------------------

std::string FakeVideo(int width, int height, double fps,
                      const std::vector<std::uint8_t>& frame_values,
                      bool audio) {
  std::ostringstream out;
  out << "FAKEVID " << width << ' ' << height << ' ' << fps << ' '
      << (audio ? 1 : 0) << '\n';
  std::string bytes = out.str();
  for (const std::uint8_t value : frame_values)
    bytes.append(static_cast<std::size_t>(width) * height * 4,
                 static_cast<char>(value));
  return bytes;
}

struct FakeHeader {
  int width{0};
  int height{0};
  double fps{0};
  int audio{0};
  std::string frames;
};

bool ReadFake(const std::filesystem::path& path, FakeHeader* header) {
  std::ifstream input(path, std::ios::binary);
  std::string magic;
  input >> magic >> header->width >> header->height >> header->fps >>
      header->audio;
  if (magic != "FAKEVID")
    return false;
  input.get();
  header->frames.assign(std::istreambuf_iterator<char>(input), {});
  return true;
}

class FakeVideoIo final : public MediaVideoIo {
public:
  std::atomic<int> encodes{0};
  bool Decode(const std::filesystem::path& input,
              const std::filesystem::path& raw, MediaVideoInfo* info,
              std::string* error) override {
    FakeHeader header;
    if (!ReadFake(input, &header)) {
      *error = "not a video";
      return false;
    }
    const std::size_t frame =
        static_cast<std::size_t>(header.width) * header.height * 4;
    const std::size_t frames = header.frames.size() / frame;
    std::ofstream(raw, std::ios::binary) << header.frames;
    *info = {.width = header.width,
             .height = header.height,
             .fps = header.fps,
             .frames = frames,
             .has_audio = header.audio != 0};
    return true;
  }
  bool Encode(const std::filesystem::path& raw, int width, int height,
              double fps, const std::filesystem::path& audio_source,
              const std::filesystem::path& output,
              std::string* /*error*/) override {
    ++encodes;
    std::ifstream input(raw, std::ios::binary);
    std::string frames((std::istreambuf_iterator<char>(input)), {});
    std::ofstream out(output, std::ios::binary);
    out << "FAKEVID " << width << ' ' << height << ' ' << fps << ' '
        << (audio_source.empty() ? 0 : 1) << '\n'
        << frames;
    return true;
  }
  bool ReplaceAudio(const std::filesystem::path& video,
                    const std::filesystem::path& audio_wav,
                    const std::filesystem::path& output,
                    std::string* /*error*/) override {
    std::ifstream input(video, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(input)), {});
    std::ofstream(output, std::ios::binary)
        << bytes << "AUDIO " << std::filesystem::file_size(audio_wav);
    return true;
  }
};

// ---------------------------------------------------------------------------
// Fake runners.
// ---------------------------------------------------------------------------

// Holds Generate until released or cancelled.
struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool block{false};
  bool released{false};
  bool entered{false};

  bool Pass(const gufo::ext::CancellationCheck& cancelled) {
    std::unique_lock lock(mutex);
    entered = true;
    changed.notify_all();
    while (block && !released) {
      if (cancelled && cancelled())
        return false;
      changed.wait_for(lock, std::chrono::milliseconds(5));
    }
    return true;
  }
  void Release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
  void WaitEntered() {
    std::unique_lock lock(mutex);
    if (!changed.wait_for(lock, std::chrono::seconds(10),
                          [this] { return entered; }))
      Fail("runner never started");
  }
};

class FakeAudioRunner final : public experimental::AudioGenerationRunner {
public:
  explicit FakeAudioRunner(experimental::AudioGenerationCapabilities caps)
      : caps_(std::move(caps)) {}

  std::shared_ptr<Gate> gate = std::make_shared<Gate>();
  std::shared_ptr<std::vector<experimental::AudioGenerationRequest>> seen =
      std::make_shared<std::vector<experimental::AudioGenerationRequest>>();
  std::shared_ptr<std::atomic<bool>> fail =
      std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<std::atomic<bool>> cancelled_seen =
      std::make_shared<std::atomic<bool>>(false);

  bool Generate(const experimental::AudioGenerationRequest& request,
                const gufo::ext::CancellationCheck& is_cancelled,
                const experimental::MediaProgress& progress,
                experimental::AudioGenerationResult* result,
                std::string* error) override {
    seen->push_back(request);
    if (!gate->Pass(is_cancelled)) {
      cancelled_seen->store(true);
      *error = "cancelled";
      return false;
    }
    if (fail->load()) {
      *error = "fake failure";
      return false;
    }
    if (!progress("generate", 1, 2) || !progress("generate", 2, 2)) {
      cancelled_seen->store(true);
      *error = "cancelled";
      return false;
    }
    if (request.plan_only || caps_.score_output) {
      result->score = "X:1\nK:C\nCDEF|";
      result->score_format = "abc";
    }
    if (request.plan_only)
      return true;
    const double seconds = request.duration_seconds.value_or(1.0);
    const auto frames = static_cast<std::size_t>(seconds * SampleRate());
    result->audio.sample_rate = SampleRate();
    result->audio.channels = Channels();
    result->audio.samples.assign(frames * Channels(), 0.25F);
    result->seed = request.seed.value_or(7);
    result->finish = experimental::AudioGenerationFinish::kTruncated;
    result->telemetry_json = R"({"steps_run":3})";
    return true;
  }
  experimental::AudioGenerationCapabilities Capabilities() const override {
    return caps_;
  }
  bool ValidateRequest(const experimental::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    if (request.prompt == "rejected by runner") {
      *field = "prompt";
      *error = "the fake refuses this prompt";
      return false;
    }
    if (request.video && !request.video->frames.empty() &&
        request.duration_seconds.value_or(0.0) > 2.5) {
      *field = "video";
      *error = "the fake scores at most 2.5 s of video";
      return false;
    }
    return true;
  }
  std::uint32_t SampleRate() const override { return 1000; }
  std::string ModelId() const override { return "fake-music"; }

private:
  experimental::AudioGenerationCapabilities caps_;
};

class FakeFrameRunner final : public experimental::FramePostprocessRunner {
public:
  std::shared_ptr<Gate> gate = std::make_shared<Gate>();
  std::shared_ptr<std::vector<std::vector<float>>> times =
      std::make_shared<std::vector<std::vector<float>>>();
  std::shared_ptr<std::vector<std::pair<int, int>>> prepared =
      std::make_shared<std::vector<std::pair<int, int>>>();
  std::shared_ptr<gufo::ext::ParsedOptions> last_options =
      std::make_shared<gufo::ext::ParsedOptions>();

  experimental::FramePostprocessCapabilities Capabilities() const override {
    return {.upscale_factors = {2, 4},
            .interpolate = true,
            .max_interpolation_times = 1,
            .max_input_width = 64,
            .max_input_height = 64,
            .request_options = {{.name = "denoise",
                                 .type = gufo::ext::OptionType::kNumber,
                                 .commands = {},
                                 .help = "Denoise strength"}}};
  }
  bool Prepare(int width, int height, const gufo::ext::ParsedOptions& options,
               std::string*) override {
    prepared->emplace_back(width, height);
    *last_options = options;
    return true;
  }
  bool Upscale(const ImageBuffer& input, int factor,
               const gufo::ext::ParsedOptions&,
               const gufo::ext::CancellationCheck& cancelled,
               ImageBuffer* output, std::string*) override {
    if (!gate->Pass(cancelled))
      return false;
    output->width = input.width * factor;
    output->height = input.height * factor;
    output->rgba.assign(
        static_cast<std::size_t>(output->width) * output->height * 4,
        input.rgba.empty() ? 0 : input.rgba.front());
    return true;
  }
  bool Interpolate(const ImageBuffer& first, const ImageBuffer& second,
                   std::span<const float> t, const gufo::ext::ParsedOptions&,
                   const gufo::ext::CancellationCheck&,
                   std::vector<ImageBuffer>* output, std::string*) override {
    times->emplace_back(t.begin(), t.end());
    for (const float time : t) {
      ImageBuffer frame{
          .width = first.width, .height = first.height, .rgba = {}};
      const float value = first.rgba.front() +
                          time * (second.rgba.front() - first.rgba.front());
      frame.rgba.assign(first.rgba.size(),
                        static_cast<std::uint8_t>(value + 0.5F));
      output->push_back(std::move(frame));
    }
    return true;
  }
  std::string ModelId() const override { return "fake-frames"; }
};

class FakeObjectRunner final : public experimental::ObjectGenerationRunner {
public:
  bool Generate(const experimental::ObjectGenerationRequest& request,
                const gufo::ext::CancellationCheck&,
                const experimental::MediaProgress& progress,
                experimental::ObjectGenerationResult* result,
                std::string*) override {
    progress("mesh", 1, 1);
    const std::string bytes = "glTF" + std::to_string(request.image->width);
    result->data.assign(bytes.begin(), bytes.end());
    result->seed = request.seed;
    return true;
  }
  experimental::ObjectGenerationCapabilities Capabilities() const override {
    return {.prompt = experimental::MediaSupport::kUnsupported,
            .image = experimental::MediaSupport::kRequired,
            .seed = true,
            .steps = false,
            .guidance = false,
            .formats = {"glb", "obj"},
            .request_options = {}};
  }
};

// ---------------------------------------------------------------------------
// Requests.
// ---------------------------------------------------------------------------

HttpRequest Request(
    std::string method, std::string path, std::string body = {},
    std::string content_type = "application/json",
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  HttpRequest request;
  request.method = std::move(method);
  request.path = std::move(path);
  request.body = std::move(body);
  request.headers = std::move(headers);
  if (!content_type.empty())
    request.headers.emplace_back("Content-Type", std::move(content_type));
  request.request_id = "test";
  return request;
}

// The answer of the Rust route, with a file as its body.
HttpResponse Handle(const HttpRequest& request, MediaService& service) {
  return gufo::test::HandleMediaRoute(request, service);
}

HttpResponse Post(MediaService& service, const std::string& path,
                  const std::string& body, bool wait = false) {
  std::vector<std::pair<std::string, std::string>> headers;
  if (wait)
    headers.emplace_back("Prefer", "wait");
  return Handle(
      Request("POST", path, body, "application/json", std::move(headers)),
      service);
}

HttpResponse Get(MediaService& service, const std::string& path) {
  return Handle(Request("GET", path, {}, {}), service);
}

json::Value Json(const HttpResponse& response) {
  try {
    return json::parse(response.body);
  } catch (const std::exception&) {
    Fail("response is not JSON: " + response.body.substr(0, 200));
  }
}

std::string Header(const HttpResponse& response, std::string_view name) {
  for (const auto& [key, value] : response.headers) {
    if (key == name)
      return value;
  }
  return {};
}

void ExpectError(const HttpResponse& response, int status,
                 std::string_view param, const std::string& what) {
  if (response.status != status)
    Fail(what + ": status " + std::to_string(response.status) + " body " +
         response.body);
  const auto body = Json(response);
  const auto* error = body.find("error");
  Check(error != nullptr && error->is_object(), what + ": error object");
  const auto* actual = error->find("param");
  const std::string got =
      actual != nullptr && actual->is_string() ? actual->str() : "";
  Check(got == param, what + ": param '" + got + "' want '" +
                          std::string(param) + "' body " + response.body);
}

json::Value WaitJob(MediaService& service, const std::string& path,
                    const std::string& id) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(20);
  for (;;) {
    auto job = Json(Get(service, path + "/" + id));
    const auto status = job.member_str("status");
    if ((status != "queued" && status != "in_progress") ||
        std::chrono::steady_clock::now() > deadline)
      return job;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void CheckCounts(const MediaService& service, int queued, int running,
                 const std::string& what) {
  const auto counts = gufo::test::CountMediaJobs(service);
  Check(counts.queued == queued && counts.running == running,
        what + ": queued " + std::to_string(counts.queued) + " running " +
            std::to_string(counts.running));
}

std::string DataUrl(std::string_view type, std::string_view bytes) {
  return "data:" + std::string(type) + ";base64," +
         gufo::core::EncodeBase64(bytes);
}

std::string PngDataUrl(int width, int height, std::uint8_t value) {
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4,
                                 value);
  for (std::size_t i = 3; i < rgba.size(); i += 4)
    rgba[i] = 255;
  const auto png =
      gufo::core::EncodePngRgba(static_cast<std::uint32_t>(width),
                                static_cast<std::uint32_t>(height), rgba);
  return DataUrl(
      "image/png",
      std::string_view(reinterpret_cast<const char*>(png.data()), png.size()));
}

std::string Multipart(
    const std::vector<std::pair<std::string, std::string>>& fields,
    const std::vector<std::pair<std::string, std::string>>& files) {
  std::string body;
  for (const auto& [name, value] : fields)
    body += "--XyZ\r\nContent-Disposition: form-data; name=\"" + name +
            "\"\r\n\r\n" + value + "\r\n";
  for (const auto& [name, value] : files)
    body += "--XyZ\r\nContent-Disposition: form-data; name=\"" + name +
            "\"; filename=\"f\"\r\nContent-Type: application/octet-stream\r\n"
            "\r\n" +
            value + "\r\n";
  body += "--XyZ--\r\n";
  return body;
}

/// `count` 16-bit samples of 0.5.
std::string MonoWav(std::uint32_t rate, std::uint32_t count) {
  std::string out = "RIFF";
  const auto number = [&](std::uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i)
      out += static_cast<char>((value >> (8 * i)) & 0xff);
  };
  number(36 + 2 * count, 4);
  out += "WAVEfmt ";
  number(16, 4);
  number(1, 2);
  number(1, 2);
  number(rate, 4);
  number(2 * rate, 4);
  number(2, 2);
  number(16, 2);
  out += "data";
  number(2 * count, 4);
  for (std::uint32_t i = 0; i < count; ++i)
    number(16384, 2);
  return out;
}

// ---------------------------------------------------------------------------
// Services.
// ---------------------------------------------------------------------------

experimental::AudioGenerationCapabilities MusicCapabilities() {
  experimental::AudioGenerationCapabilities caps;
  caps.music = true;
  caps.sound_effects = false;
  caps.prompt = experimental::MediaSupport::kRequired;
  caps.lyrics = experimental::MediaSupport::kOptional;
  caps.tempo_key_meter = experimental::MediaSupport::kOptional;
  caps.language = experimental::MediaSupport::kOptional;
  caps.reference_audio = experimental::MediaSupport::kOptional;
  caps.score = experimental::MediaSupport::kOptional;
  caps.score_formats = {"abc"};
  caps.score_output = true;
  caps.plan_only = true;
  caps.guidance = false;
  caps.steps = true;
  caps.duration = experimental::AudioDurationControl::kExact;
  caps.max_seconds = 30.0;
  caps.request_options = {{.name = "temperature",
                           .type = gufo::ext::OptionType::kNumber,
                           .commands = {},
                           .help = "Sampling temperature"},
                          {.name = "stages",
                           .type = gufo::ext::OptionType::kInteger,
                           .commands = {},
                           .help = ""}};
  return caps;
}

experimental::AudioGenerationCapabilities FoleyCapabilities() {
  experimental::AudioGenerationCapabilities caps;
  caps.music = false;
  caps.sound_effects = true;
  caps.prompt = experimental::MediaSupport::kOptional;
  caps.negative_prompt = experimental::MediaSupport::kOptional;
  caps.video = experimental::MediaSupport::kOptional;
  caps.image = experimental::MediaSupport::kOptional;
  caps.duration = experimental::AudioDurationControl::kExact;
  return caps;
}

struct AudioFixture {
  FakeAudioRunner* runner{nullptr};
  std::shared_ptr<FakeVideoIo> io = std::make_shared<FakeVideoIo>();
  std::filesystem::path root;
  std::unique_ptr<MediaService> service;
};

AudioFixture MakeAudio(experimental::AudioGenerationCapabilities caps,
                       std::string_view name, std::size_t queue = 4) {
  AudioFixture fixture;
  auto runner = std::make_unique<FakeAudioRunner>(std::move(caps));
  fixture.runner = runner.get();
  fixture.root = TempRoot(name);
  fixture.service = std::make_unique<MediaService>(
      std::move(runner), MediaServiceOptions{.storage_root = fixture.root,
                                             .ttl = std::chrono::seconds(60),
                                             .queue_capacity = queue,
                                             .model_id = {},
                                             .default_model_id = "fallback",
                                             .model_aliases = {"music-alias"},
                                             .video_io = fixture.io,
                                             .video_limits = {}});
  return fixture;
}

struct FrameFixture {
  FakeFrameRunner* runner{nullptr};
  std::shared_ptr<FakeVideoIo> io = std::make_shared<FakeVideoIo>();
  std::filesystem::path root;
  std::unique_ptr<MediaService> service;
};

FrameFixture MakeFrames(std::string_view name) {
  FrameFixture fixture;
  auto runner = std::make_unique<FakeFrameRunner>();
  fixture.runner = runner.get();
  fixture.root = TempRoot(name);
  fixture.service = std::make_unique<MediaService>(
      std::move(runner), MediaServiceOptions{.storage_root = fixture.root,
                                             .ttl = std::chrono::seconds(60),
                                             .queue_capacity = 4,
                                             .model_id = "frames",
                                             .default_model_id = {},
                                             .model_aliases = {},
                                             .video_io = fixture.io,
                                             .video_limits = {}});
  return fixture;
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

void TestSchedule() {
  const auto two = experimental::InterpolationSchedule(3, 1.0, 2.0);
  Check(two.size() == 5, "2x schedule length");
  Check(two[0].index == 0 && two[0].time == 0.0F, "2x first copy");
  Check(two[1].index == 0 && two[1].time == 0.5F, "2x midpoint");
  Check(two[4].index == 2 && two[4].time == 0.0F, "2x last copy");
  const auto film = experimental::InterpolationSchedule(5, 24.0, 30.0);
  Check(film.size() == 6 && film[5].index == 4 && film[5].time == 0.0F,
        "24 to 30 fps length");
  Check(film[1].index == 0 && std::abs(film[1].time - 0.8F) < 1e-5F,
        "24 to 30 fps second frame");
  Check(experimental::InterpolationSchedule(0, 24.0, 30.0).empty(),
        "empty source");
}

void TestPaths() {
  auto fixture = MakeAudio(MusicCapabilities(), "paths");
  GufoApiHost host{};
  host.media = fixture.service->get();
  const auto routed = [&](const std::string& path) {
    return gufo::test::FindRouteAnswer(host, Request("GET", path, "", {}))
        .has_value();
  };
  Check(routed("/v1/audio/music"), "music path");
  Check(routed("/v1/audio/music/audio_1/content"), "music job path");
  Check(routed("/v1/images/upscale"), "image upscale path");
  Check(routed("/v1/videos/interpolate/video_1"), "interpolate job");
  Check(routed("/v1/3d/generations"), "3d path");
  Check(!routed("/v1/audio/musical"), "prefix is not a route");
  // The video route answers these; there is no service behind it here.
  const auto video = [&](const std::string& path) {
    const auto answer =
        gufo::test::FindRouteAnswer(host, Request("GET", path, "", {}));
    return answer && answer->status == 503 &&
           answer->body.find("video_service_unavailable") != std::string::npos;
  };
  Check(video("/v1/videos"), "H3 videos stay H3");
  Check(video("/v1/videos/video_1"), "H3 jobs stay H3");
}

void TestRootLock() {
  // Startup removes every marked job directory under the root, so a second
  // live service on the same root must refuse to start instead.
  const auto root = TempRoot("root-lock");
  const auto start = [&root]() -> std::string {
    try {
      const MediaService service(std::make_unique<FakeObjectRunner>(),
                                 MediaServiceOptions{.storage_root = root});
      return {};
    } catch (const std::invalid_argument& error) {
      return error.what();
    }
  };
  {
    const MediaService first(std::make_unique<FakeObjectRunner>(),
                             MediaServiceOptions{.storage_root = root});
    const std::string busy = start();
    Check(busy.find("in use") != std::string::npos,
          "a second service on the same root refuses: " + busy);
  }
  const std::string free_error = start();
  Check(free_error.empty(), "the root is free afterwards: " + free_error);
}

void TestUnreadableRootEntry() {
  // An entry the server cannot look into is left alone, not a startup error.
  const auto root = TempRoot("root-unreadable");
  std::filesystem::create_directories(root / "locked");
  std::filesystem::permissions(root / "locked", std::filesystem::perms::none);
  // Root, and Windows, can still look inside: nothing to check there.
  std::error_code unreadable;
  std::filesystem::directory_iterator probe(root / "locked", unreadable);
  if (!unreadable) {
    std::filesystem::permissions(root / "locked",
                                 std::filesystem::perms::owner_all);
    std::cout << "media_api_test: unreadable entry not enforced; skipped\n";
    return;
  }
  bool ready = false;
  std::string message;
  try {
    const MediaService service(std::make_unique<FakeObjectRunner>(),
                               MediaServiceOptions{.storage_root = root});
    ready = true;
  } catch (const std::exception& exception) {
    message = exception.what();
  }
  std::filesystem::permissions(root / "locked",
                               std::filesystem::perms::owner_all);
  Check(ready, "a service starts beside an unreadable entry: " + message);
}

/// The served names as `GET /v1/models` lists them.
std::vector<json::Value> Models(MediaService& service) {
  const auto listed = Json(Get(service, "/v1/models"));
  const auto& items = listed.find("data")->items();
  return {items.begin(), items.end()};
}

void TestMusicModelJson() {
  auto fixture = MakeAudio(MusicCapabilities(), "model-json");
  auto& service = *fixture.service;
  const auto model = Models(service).front();
  Check(model.member_str("id") == "fake-music", "runner model ID");
  Check(Models(service).at(1).member_str("id") == "music-alias", "alias");
  const auto& description = *model.find("gufo");
  Check(description.find("experimental")->as_bool(), "experimental flag");
  const auto& fields = *description.find("fields");
  Check(fields.member_str("prompt") == "required", "prompt required");
  Check(fields.member_str("lyrics") == "optional", "lyrics optional");
  Check(fields.member_str("bpm") == "optional", "bpm listed");
  Check(fields.find("video") == nullptr, "undeclared video not listed");
  Check(fields.find("guidance") == nullptr, "undeclared guidance not listed");
  Check(description.member_str("duration") == "exact", "duration control");
  Check(description.find("routes")->size() == 1, "music route only");
  Check(description.find("options")->size() == 2, "request options listed");
  Check(description.find("sample_rate")->as_double() == 1000, "sample rate");
}

void TestMusicMapping() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-mapping");
  auto& service = *fixture.service;
  const auto response = Post(
      service, "/v1/audio/music",
      R"({"model":"music-alias","prompt":"indie pop","lyrics":"[Verse]\nla",
          "language":"en","bpm":120,"key":"C major","beats_per_bar":4,
          "duration":2,"seed":42,"steps":8,
          "gufo":{"temperature":0.7,"stages":2}})",
      /*wait=*/true);
  Check(response.status == 200,
        "Prefer: wait returns the content: " + response.body.substr(0, 200));
  Check(Header(response, "Content-Type") == "audio/wav", "WAV content type");
  Check(Header(response, "Preference-Applied") == "wait", "wait applied");
  Check(Header(response, "Location").starts_with("/v1/audio/music/audio_"),
        "Location names the job");
  Check(
      response.body.starts_with("RIFF") && response.body.substr(8, 4) == "WAVE",
      "RIFF WAVE");
  Check(response.body.size() == 44 + 2000 * 2 * 2, "2 s stereo PCM16 at 1 kHz");
  const auto float_wav = Post(service, "/v1/audio/music",
                              R"({"prompt":"indie pop","duration":2,
                                  "response_format":"wav_float"})",
                              /*wait=*/true);
  Check(float_wav.status == 200 && float_wav.body.size() == 44 + 2000 * 2 * 4,
        "2 s stereo float32 at 1 kHz: " + float_wav.body.substr(0, 200));
  Check(float_wav.body.size() > 44 && float_wav.body[20] == 3 &&
            float_wav.body[34] == 32,
        "IEEE float format tag and 32-bit samples");
  Check(fixture.runner->seen->size() == 2, "two generations");
  const auto& seen = fixture.runner->seen->front();
  Check(seen.kind == experimental::AudioGenerationKind::kMusic, "music kind");
  Check(seen.prompt == "indie pop" && seen.lyrics == "[Verse]\nla",
        "prompt and lyrics");
  Check(seen.language == "en" && seen.key == "C major", "language and key");
  Check(seen.bpm == 120.0 && seen.beats_per_bar == 4, "bpm and meter");
  Check(seen.duration_seconds == 2.0 && seen.seed == 42u && seen.steps == 8,
        "duration, seed and steps");
  Check(!seen.video.has_value(), "no video");
  Check(*gufo::ext::FindOption<double>(seen.options, "temperature") == 0.7,
        "number option");
  Check(*gufo::ext::FindOption<std::int64_t>(seen.options, "stages") == 2,
        "integer option");
  // The job record carries the result metadata and the score file.
  const std::string id = Header(response, "Location")
                             .substr(std::string("/v1/audio/music/").size());
  const auto job = Json(Get(service, "/v1/audio/music/" + id));
  Check(job.member_str("status") == "completed", "completed");
  Check(job.member_str("object") == "audio.music", "object name");
  Check(job.find("progress")->as_double() == 100, "progress 100");
  const auto& gufo = *job.find("gufo");
  Check(gufo.member_str("finish") == "truncated", "truncated finish");
  Check(gufo.find("seed")->as_double() == 42, "seed reported");
  Check(gufo.find("telemetry")->find("steps_run")->as_double() == 3,
        "telemetry");
  const auto score = Get(service, "/v1/audio/music/" + id + "/score");
  Check(score.status == 200 && score.body.starts_with("X:1"), "score file");
  Check(Header(score, "Content-Type").starts_with("text/plain"),
        "score content type");
}

void TestMusicPlanOnlyAndScore() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-plan");
  auto& service = *fixture.service;
  const auto plan = Post(service, "/v1/audio/music",
                         R"({"prompt":"folk","plan_only":true})", true);
  Check(plan.status == 200 && plan.body.starts_with("X:1"),
        "plan_only returns the score: " + plan.body);
  const auto played =
      Post(service, "/v1/audio/music",
           R"({"prompt":"folk","score":"X:1\nCDE","score_format":"abc",
               "duration":1})",
           true);
  Check(played.status == 200, "score accepted");
  Check(fixture.runner->seen->back().score == "X:1\nCDE", "score mapped");
  const auto defaulted = Post(service, "/v1/audio/music",
                              R"({"prompt":"folk","score":"X:1\nEDC",
                                  "duration":1})",
                              true);
  Check(defaulted.status == 200 &&
            fixture.runner->seen->back().score_format == "abc",
        "a score without a format takes the first declared one: " +
            defaulted.body.substr(0, 200));
}

void TestMusicRejections() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-400");
  auto& service = *fixture.service;
  const auto post = [&](const std::string& body) {
    return Post(service, "/v1/audio/music", body);
  };
  ExpectError(post(R"({"prompt":"p","duration":1,"tempo":3})"), 400, "tempo",
              "unknown field");
  ExpectError(post(R"({"prompt":"p","duration":1,"guidance":3})"), 400,
              "guidance", "undeclared guidance");
  ExpectError(post(R"({"prompt":"p","duration":1,"negative_prompt":"x"})"), 400,
              "negative_prompt", "undeclared negative prompt");
  ExpectError(post(R"({"duration":1})"), 400, "prompt", "required prompt");
  ExpectError(post(R"({"prompt":"p","duration":1,"bpm":120})"), 400, "key",
              "bpm without key");
  ExpectError(post(R"({"prompt":"p","duration":1,"bpm":"fast"})"), 400, "bpm",
              "bpm type");
  ExpectError(post(R"({"prompt":"p","duration":31})"), 400, "duration",
              "duration over max");
  ExpectError(post(R"({"prompt":"p"})"), 400, "duration", "exact duration");
  ExpectError(post(R"({"prompt":"p","duration":-1})"), 400, "duration",
              "negative duration");
  // The error code says what the client must change.
  const auto code = [&](const std::string& body) {
    return Json(post(body)).find("error")->member_str("code");
  };
  Check(code(R"({"prompt":"p","duration":1,"guidance":3})") ==
            "unsupported_parameter",
        "undeclared field code");
  Check(code(R"({"duration":1})") == "missing_parameter",
        "required field code");
  Check(code(R"({"prompt":"p","duration":1,"bpm":120})") == "missing_parameter",
        "incomplete tempo code");
  Check(code(R"({"prompt":"p"})") == "missing_parameter",
        "exact duration code");
  Check(code(R"({"prompt":"p","duration":-1})") == "invalid_value",
        "negative duration code");
  Check(code(R"({"prompt":"p","duration":31})") == "invalid_value",
        "duration over max code");
  ExpectError(post(R"({"prompt":"p","duration":1,"seed":-1})"), 400, "seed",
              "negative seed");
  ExpectError(post(R"({"prompt":"p","duration":1,"seed":1.5})"), 400, "seed",
              "fractional seed");
  ExpectError(post(R"({"prompt":"p","duration":1,"gufo":{"top_k":5}})"), 400,
              "gufo.top_k", "undeclared provider option");
  ExpectError(post(R"({"prompt":"p","duration":1,"gufo":{"stages":1.5}})"), 400,
              "gufo.stages", "option type");
  ExpectError(post(R"({"prompt":"p","duration":1,"gufo":3})"), 400, "gufo",
              "gufo object");
  ExpectError(post(R"({"prompt":"p","duration":1,"response_format":"mp3"})"),
              400, "response_format", "response format");
  ExpectError(post(R"({"prompt":"p","duration":1,"response_format":"mp4"})"),
              400, "response_format", "mp4 without video");
  ExpectError(post(R"({"prompt":"p","duration":1,"video_id":"video_x"})"), 400,
              "video_id", "unknown video_id");
  ExpectError(post(R"({"prompt":"p","duration":1,"video":"aGk="})"), 400,
              "video", "video not a data URL");
  ExpectError(
      post(R"({"prompt":"p","duration":1,"score":"X","score_format":"midi"})"),
      400, "score_format", "score format");
  ExpectError(post(R"({"prompt":"p","duration":1,"score_format":"abc"})"), 400,
              "score_format", "score format without score");
  ExpectError(
      post(
          R"({"prompt":"p","duration":1,"image":"data:image/png;base64,AAAA"})"),
      400, "image", "undeclared image");
  ExpectError(post(R"({"prompt":"rejected by runner","duration":1})"), 400,
              "prompt", "runner validation");
  ExpectError(post(R"({"model":"other","prompt":"p","duration":1})"), 404,
              "model", "unknown model");
  ExpectError(post("{not json"), 400, "", "invalid JSON");
  ExpectError(post("[1]"), 400, "", "JSON array");
  ExpectError(
      Handle(Request("POST", "/v1/audio/music", "x", "text/plain"), service),
      400, "", "content type");
  // Sound effects are another route: musical fields are unknown there, and
  // a music-only model does not serve it.
  ExpectError(Post(service, "/v1/audio/sound-effects",
                   R"({"prompt":"door","lyrics":"x"})"),
              400, "lyrics", "lyrics on sound effects");
  ExpectError(Post(service, "/v1/audio/sound-effects",
                   R"({"prompt":"door","duration":1})"),
              400, "model", "route not declared");
  // Other capabilities' routes are unavailable here.
  ExpectError(Post(service, "/v1/images/upscale", "{}"), 503, "",
              "frame route on audio model");
  ExpectError(Post(service, "/v1/3d/generations", "{}"), 503, "",
              "object route on audio model");
  ExpectError(Get(service, "/v1/audio/music"), 405, "", "GET collection");
  Check(fixture.runner->seen->empty(), "no rejected request reached Generate");
}

void TestMultipart() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-multipart");
  auto& service = *fixture.service;
  const std::string wav = MonoWav(8000, 800);
  const auto response = Handle(
      Request("POST", "/v1/audio/music",
              Multipart({{"prompt", "jazz"},
                         {"duration", "1.5"},
                         {"plan_only", "false"},
                         {"gufo", R"({"temperature":1})"}},
                        {{"reference_audio", wav}}),
              "multipart/form-data; boundary=XyZ", {{"Prefer", "wait=30"}}),
      service);
  Check(response.status == 200, "multipart request: " + response.body);
  const auto& seen = fixture.runner->seen->back();
  Check(seen.duration_seconds == 1.5, "multipart number");
  Check(seen.reference_audio.sample_rate == 8000 &&
            seen.reference_audio.samples.size() == 800,
        "reference audio decoded");
  ExpectError(
      Handle(Request("POST", "/v1/audio/music",
                     Multipart({{"prompt", "p"}, {"duration", "x"}}, {}),
                     "multipart/form-data; boundary=XyZ"),
             service),
      400, "duration", "multipart number type");
  ExpectError(Handle(Request("POST", "/v1/audio/music",
                             Multipart({{"prompt", "p"}, {"duration", "1"}},
                                       {{"reference_audio", "not audio"}}),
                             "multipart/form-data; boundary=XyZ"),
                     service),
              400, "reference_audio", "undecodable audio");
  // Options sent as a file part are read, not dropped.
  ExpectError(Handle(Request("POST", "/v1/audio/music",
                             Multipart({{"prompt", "p"}, {"duration", "1"}},
                                       {{"gufo", R"({"top_k":5})"}}),
                             "multipart/form-data; boundary=XyZ"),
                     service),
              400, "gufo.top_k", "undeclared option in a gufo file part");
  const auto file_options =
      Handle(Request("POST", "/v1/audio/music",
                     Multipart({{"prompt", "p"}, {"duration", "1"}},
                               {{"gufo", R"({"temperature":0.25})"}}),
                     "multipart/form-data; boundary=XyZ", {{"Prefer", "wait"}}),
             service);
  Check(
      file_options.status == 200 &&
          *gufo::ext::FindOption<double>(fixture.runner->seen->back().options,
                                         "temperature") == 0.25,
      "gufo file part reaches the runner: " + file_options.body.substr(0, 200));
}

void TestJobLifecycle() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-lifecycle", 1);
  auto& service = *fixture.service;
  CheckCounts(service, 0, 0, "no jobs yet");
  fixture.runner->gate->block = true;
  const auto created =
      Post(service, "/v1/audio/music", R"({"prompt":"a","duration":1})");
  Check(created.status == 202, "202 on create");
  const auto job = Json(created);
  const std::string id = job.member_str("id");
  Check(id.starts_with("audio_") && id.size() == 6 + 24, "job ID shape");
  Check(job.member_str("status") == "queued", "queued");
  Check(Header(created, "Location") == "/v1/audio/music/" + id, "Location");
  fixture.runner->gate->WaitEntered();
  const auto running = Json(Get(service, "/v1/audio/music/" + id));
  Check(running.member_str("status") == "in_progress", "in progress");
  CheckCounts(service, 0, 1, "one job running");
  ExpectError(Get(service, "/v1/audio/music/" + id + "/content"), 409, "",
              "content before completion");
  // One queued job fits; the next is refused.
  const auto queued =
      Post(service, "/v1/audio/music", R"({"prompt":"b","duration":1})");
  Check(queued.status == 202, "second job queued");
  CheckCounts(service, 1, 1, "one running, one queued");
  ExpectError(
      Post(service, "/v1/audio/music", R"({"prompt":"c","duration":1})"), 429,
      "", "queue full");
  // `Prefer: wait=0` returns the job while it runs.
  const auto waited = Handle(
      Request("POST", "/v1/audio/music", R"({"prompt":"d","duration":1})",
              "application/json", {{"Prefer", "wait=0"}}),
      service);
  Check(waited.status == 429, "wait does not bypass the queue");
  fixture.runner->gate->Release();
  const auto done = WaitJob(service, "/v1/audio/music", id);
  Check(done.member_str("status") == "completed", "completed after release");
  Check(done.find("expires_at")->as_double() > 0, "expiry set");
  const auto content = Get(service, "/v1/audio/music/" + id + "/content");
  Check(content.status == 200 && Header(content, "Content-Type") == "audio/wav",
        "content");
  ExpectError(Get(service, "/v1/audio/sound-effects/" + id), 404, "",
              "job under another route family");
  ExpectError(Get(service, "/v1/audio/music/" + id + "/other"), 404, "",
              "unknown job file");
  ExpectError(Handle(Request("POST", "/v1/audio/music/" + id, "", {}), service),
              405, "", "POST on a job");
  const auto deleted =
      Handle(Request("DELETE", "/v1/audio/music/" + id, "", {}), service);
  Check(deleted.status == 200, "deleted");
  Check(!std::filesystem::exists(fixture.root / id),
        "delete removes the job's files");
  Check(Json(deleted).find("deleted")->as_bool(), "deleted flag");
  ExpectError(Get(service, "/v1/audio/music/" + id), 404, "",
              "gone after delete");
  const auto second = Json(queued).member_str("id");
  Check(WaitJob(service, "/v1/audio/music", second).member_str("status") ==
            "completed",
        "queued job ran");
  CheckCounts(service, 0, 0, "idle once both jobs finished");
}

void TestCancellation() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-cancel");
  auto& service = *fixture.service;
  fixture.runner->gate->block = true;
  const auto created =
      Post(service, "/v1/audio/music", R"({"prompt":"a","duration":1})");
  const std::string id = Json(created).member_str("id");
  fixture.runner->gate->WaitEntered();
  const auto deleted =
      Handle(Request("DELETE", "/v1/audio/music/" + id, "", {}), service);
  Check(deleted.status == 200, "delete a running job");
  for (int i = 0; i < 2000 && !fixture.runner->cancelled_seen->load(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  Check(fixture.runner->cancelled_seen->load(), "runner saw the cancellation");
  ExpectError(Get(service, "/v1/audio/music/" + id), 404, "",
              "deleted job is gone");
  // `Prefer: wait=0` answers with the job while it is still queued.
  const auto queued = Handle(
      Request("POST", "/v1/audio/music", R"({"prompt":"q","duration":1})",
              "application/json", {{"Prefer", "respond-async, wait=0"}}),
      service);
  Check(queued.status == 202, "wait=0 returns the job");
  Check(Json(queued).member_str("status") != "completed", "not finished yet");
  // The worker moves on.
  fixture.runner->gate->Release();
  const auto next =
      Post(service, "/v1/audio/music", R"({"prompt":"b","duration":1})", true);
  Check(next.status == 200, "next job after a cancellation");
}

// `Prefer: wait` ends when the client leaves; its job goes on.
void TestWaitEndsWithTheClient() {
  auto fixture = MakeAudio(MusicCapabilities(), "wait-left");
  fixture.runner->gate->block = true;
  auto request =
      Request("POST", "/v1/audio/music", R"({"prompt":"a","duration":1})",
              "application/json", {{"Prefer", "wait=20"}});
  std::atomic<bool> left{false};
  request.is_cancelled = [&] { return left.load(); };
  std::jthread leaving([&] {
    fixture.runner->gate->WaitEntered();
    left = true;
  });
  const auto start = std::chrono::steady_clock::now();
  const auto response = Handle(request, *fixture.service);
  Check(std::chrono::steady_clock::now() - start < std::chrono::seconds(10),
        "the wait ended with the client");
  Check(response.status == 202, "a wait whose client left");
  Check(Json(response).member_str("status") == "in_progress",
        "the reply shows the running job");
  CheckCounts(*fixture.service, 0, 1, "its job goes on");
  fixture.runner->gate->Release();
}

// `X-Gufo-Job-ID` names the job before its POST returns.
void TestChosenJobId() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-chosen-id");
  auto& service = *fixture.service;
  fixture.runner->gate->block = true;
  const auto post = [&service](const std::string& digits) {
    return Handle(Request("POST", "/v1/audio/music",
                          R"({"prompt":"a","duration":1})", "application/json",
                          {{"Prefer", "wait"}, {"X-Gufo-Job-ID", digits}}),
                  service);
  };
  const std::string digits = "0123456789abcdef01234567";
  const std::string path = "/v1/audio/music/audio_" + digits;

  auto held =
      std::async(std::launch::async, [&] { return post(digits).status; });
  fixture.runner->gate->WaitEntered();
  Check(Json(Get(service, path)).member_str("status") == "in_progress",
        "readable while its POST is held");
  const auto refused = post(digits);
  Check(refused.status == 409 &&
            Json(refused).find("error")->member_str("code") == "job_exists",
        "an ID names one job");
  Check(std::filesystem::exists(fixture.root / ("audio_" + digits) /
                                ".gufo-media-job"),
        "the refused job left the first one's files alone");
  Check(Handle(Request("DELETE", path, "", {}), service).status == 200,
        "cancelled while its POST is held");
  Check(held.get() == 404, "the held POST reports the deleted job");

  for (const std::string bad :
       {"0123", "0123456789ABCDEF01234567", "../../../../../etc/passwd",
        "0123456789abcdef012345678"})
    ExpectError(post(bad), 400, "X-Gufo-Job-ID", "malformed ID " + bad);
}

void TestFailure() {
  auto fixture = MakeAudio(MusicCapabilities(), "music-fail");
  auto& service = *fixture.service;
  fixture.runner->fail->store(true);
  const auto waited =
      Post(service, "/v1/audio/music", R"({"prompt":"a","duration":1})", true);
  Check(waited.status == 500, "failed job with Prefer: wait");
  Check(Json(waited).find("error")->member_str("message") == "fake failure",
        "runner error reported");
  const auto created =
      Post(service, "/v1/audio/music", R"({"prompt":"a","duration":1})");
  const auto job =
      WaitJob(service, "/v1/audio/music", Json(created).member_str("id"));
  Check(job.member_str("status") == "failed", "failed status");
  Check(job.find("error")->member_str("code") == "generation_failed",
        "error code");
}

void TestFoley() {
  auto fixture = MakeAudio(FoleyCapabilities(), "foley");
  auto& service = *fixture.service;
  const std::string video =
      FakeVideo(2, 2, 4.0, {1, 2, 3, 4, 5, 6, 7, 8}, false);
  const auto mp4 = Post(service, "/v1/audio/sound-effects",
                        R"({"prompt":"footsteps","response_format":"mp4",
                            "video":")" +
                            DataUrl("video/mp4", video) + R"("})",
                        true);
  Check(mp4.status == 200, "foley mp4: " + mp4.body.substr(0, 200));
  Check(Header(mp4, "Content-Type") == "video/mp4", "mp4 content type");
  Check(mp4.body.find("AUDIO ") != std::string::npos, "audio mixed in");
  const auto& seen = fixture.runner->seen->back();
  Check(seen.kind == experimental::AudioGenerationKind::kSoundEffects,
        "sound effects kind");
  Check(seen.video.has_value() && seen.video->frames.size() == 8 &&
            seen.video->fps == 4.0,
        "video frames decoded for the runner");
  Check(seen.duration_seconds == 2.0, "exact duration follows the video");
  // The runner checks a duration taken from the video, too.
  const auto runner_refused = Post(
      service, "/v1/audio/sound-effects",
      R"({"prompt":"wind","video":")" +
          DataUrl(
              "video/mp4",
              FakeVideo(1, 1, 4.0, std::vector<std::uint8_t>(12, 1), false)) +
          R"("})",
      true);
  Check(
      runner_refused.status == 400 &&
          Json(runner_refused)
                  .find("error")
                  ->member_str("message")
                  .find("2.5 s") != std::string::npos,
      "the runner refuses a 3 s video: " + runner_refused.body.substr(0, 200));
  // A duration taken from the video meets the same bound as a requested one.
  const auto long_video = Post(
      service, "/v1/audio/sound-effects",
      R"({"prompt":"wind","video":")" +
          DataUrl(
              "video/mp4",
              FakeVideo(1, 1, 0.1, std::vector<std::uint8_t>(361, 1), false)) +
          R"("})",
      true);
  Check(
      long_video.status == 400 &&
          Json(long_video).find("error")->member_str("code") == "invalid_input",
      "a 3610 s video exceeds the host bound: " +
          long_video.body.substr(0, 200));
  // No declared bound still leaves the host's hour.
  ExpectError(Post(service, "/v1/audio/sound-effects",
                   R"({"prompt":"rain","duration":3601})"),
              400, "duration", "host duration bound");
  // A wait longer than a day is a day, not an overflowed deadline.
  const auto long_wait =
      Handle(Request("POST", "/v1/audio/sound-effects",
                     R"({"prompt":"rain","duration":1})", "application/json",
                     {{"Prefer", "wait=99999999999"}}),
             service);
  Check(long_wait.status == 200, "clamped wait still waits");
  const auto overflowing_wait =
      Handle(Request("POST", "/v1/audio/sound-effects",
                     R"({"prompt":"rain","duration":1})", "application/json",
                     {{"Prefer", "wait=99999999999999999999999"}}),
             service);
  Check(overflowing_wait.status == 200, "a wait past int64 is a day");
  // Text only, then an undeclared conditioning field.
  const auto wav = Post(service, "/v1/audio/sound-effects",
                        R"({"prompt":"rain","duration":1})", true);
  Check(Header(wav, "Content-Type") == "audio/wav", "text to audio");
  ExpectError(Post(service, "/v1/audio/sound-effects",
                   R"({"prompt":"rain","duration":1,
                       "reference_audio":"data:audio/wav;base64,AAAA"})"),
              400, "reference_audio", "undeclared reference audio");
  ExpectError(
      Post(service, "/v1/audio/music", R"({"prompt":"x","duration":1})"), 400,
      "model", "foley model does not make music");
}

void TestImageUpscale() {
  auto fixture = MakeFrames("image-upscale");
  auto& service = *fixture.service;
  const auto response = Post(service, "/v1/images/upscale",
                             R"({"image":")" + PngDataUrl(3, 2, 90) +
                                 R"(","scale":4,"gufo":{"denoise":0.5}})");
  Check(response.status == 200, "image upscale: " + response.body);
  const auto body = Json(response);
  const std::string b64 =
      body.find("data")->items().front().member_str("b64_json");
  std::vector<std::uint8_t> png;
  Check(gufo::core::DecodeBase64(b64, {}, png) == gufo::core::Base64Status::kOk,
        "base64 PNG");
  const auto image = gufo::core::DecodeImageRgba(png);
  Check(image.width == 12 && image.height == 8, "4x size");
  Check(image.rgba[0] == 90, "pixels from the runner");
  Check(*gufo::ext::FindOption<double>(*fixture.runner->last_options,
                                       "denoise") == 0.5,
        "request option reached the runner");
  const auto multipart = Handle(
      Request("POST", "/v1/images/upscale",
              Multipart({{"scale", "2"}}, {{"image",
                                            [] {
                                              const auto url =
                                                  PngDataUrl(1, 1, 5);
                                              std::string bytes;
                                              (void)gufo::core::DecodeBase64(
                                                  url.substr(url.find(',') + 1),
                                                  {}, bytes);
                                              return bytes;
                                            }()}}),
              "multipart/form-data; boundary=XyZ"),
      service);
  Check(multipart.status == 200, "multipart upload: " + multipart.body);
  ExpectError(Post(service, "/v1/images/upscale",
                   R"({"image":")" + PngDataUrl(2, 2, 1) + R"(","scale":3})"),
              400, "scale", "undeclared scale");
  ExpectError(Post(service, "/v1/images/upscale", R"({"scale":2})"), 400,
              "image", "missing image");
  ExpectError(Post(service, "/v1/images/upscale",
                   R"({"image":")" + PngDataUrl(65, 2, 1) + R"("})"),
              400, "image", "input too large");
  ExpectError(Post(service, "/v1/images/upscale",
                   R"({"image":"data:image/png;base64,AAAA"})"),
              400, "image", "undecodable image");
  ExpectError(Post(service, "/v1/images/upscale",
                   R"({"image":")" + PngDataUrl(2, 2, 1) +
                       R"(","response_format":"url"})"),
              400, "response_format", "url response");
  ExpectError(Post(service, "/v1/images/upscale",
                   R"({"image":")" + PngDataUrl(2, 2, 1) +
                       R"(","gufo":{"denoise":"high"}})"),
              400, "gufo.denoise", "option type");
  ExpectError(Post(service, "/v1/audio/music", "{}"), 503, "",
              "audio route on a frame model");
}

void TestImageUpscaleWaitIsCancellable() {
  // A video job holds the runner for its whole clip; an image request waiting
  // behind it must still end when its client goes away or the server stops.
  auto fixture = MakeFrames("image-wait");
  auto& service = *fixture.service;
  fixture.runner->gate->block = true;
  const auto video = Post(
      service, "/v1/videos/upscale",
      R"({"video":")" + DataUrl("video/mp4", FakeVideo(1, 1, 1.0, {1}, false)) +
          R"("})");
  Check(video.status == 202, "a video job: " + video.body);
  fixture.runner->gate->WaitEntered();
  auto request = Request("POST", "/v1/images/upscale",
                         R"({"image":")" + PngDataUrl(2, 2, 1) + R"("})");
  request.is_cancelled = [] { return true; };
  auto answer = std::async(std::launch::async,
                           [&] { return Handle(request, service).status; });
  const bool finished =
      answer.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  fixture.runner->gate->Release();
  Check(finished, "a cancelled image request stops waiting");
  Check(answer.get() != 200, "and was not upscaled");
}

void TestVideoUpscaleAndInterpolate() {
  auto fixture = MakeFrames("video");
  auto& service = *fixture.service;
  const std::string video = FakeVideo(2, 1, 10.0, {0, 100, 200}, true);
  const auto upscaled = Post(
      service, "/v1/videos/upscale",
      R"({"scale":2,"video":")" + DataUrl("video/mp4", video) + R"("})", true);
  Check(upscaled.status == 200, "video upscale: " + upscaled.body);
  Check(Header(upscaled, "Content-Type") == "video/mp4", "mp4");
  Check(upscaled.body.starts_with("FAKEVID 4 2 10 1\n"),
        "upscaled size, rate and audio copy");
  Check(upscaled.body.size() == 17 + 3 * 4 * 2 * 4, "three upscaled frames");
  const std::string upscale_id =
      Header(upscaled, "Location")
          .substr(std::string("/v1/videos/upscale/").size());
  // Chain: interpolate the upscaled job by video_id, doubling the rate.
  const auto doubled =
      Post(service, "/v1/videos/interpolate",
           R"({"video_id":")" + upscale_id + R"(","fps":20})", true);
  Check(doubled.status == 200, "interpolate: " + doubled.body);
  const std::size_t frame = 4 * 2 * 4;
  const std::string header = "FAKEVID 4 2 20 1\n";
  Check(doubled.body.starts_with(header), "doubled rate");
  Check(doubled.body.size() == header.size() + 5 * frame, "2N - 1 frames");
  const auto value = [&](std::size_t index) {
    return static_cast<unsigned char>(
        doubled.body[header.size() + index * frame]);
  };
  Check(value(0) == 0 && value(1) == 50 && value(2) == 100 && value(3) == 150 &&
            value(4) == 200,
        "copies and midpoints in order");
  Check(fixture.runner->times->size() == 2 &&
            fixture.runner->times->front() == std::vector<float>{0.5F},
        "one time per call at the declared maximum");
  const auto job = Json(Get(
      service, "/v1/videos/interpolate/" +
                   Header(doubled, "Location")
                       .substr(std::string("/v1/videos/interpolate/").size())));
  Check(job.member_str("object") == "video.interpolation", "object name");
  Check(job.find("gufo")->find("frames")->as_double() == 5, "frame count");
  // A multiplier splits each pair at several times.
  fixture.runner->times->clear();
  const auto tripled = Post(
      service, "/v1/videos/interpolate",
      R"({"multiplier":3,"video":")" +
          DataUrl("video/mp4", FakeVideo(1, 1, 1.0, {0, 90}, false)) + R"("})",
      true);
  Check(tripled.status == 200, "multiplier");
  Check(tripled.body.starts_with("FAKEVID 1 1 3 0\n") &&
            tripled.body.size() == 16 + 4 * 4,
        "four frames at 3 fps");
  Check(fixture.runner->times->size() == 2,
        "split into max_interpolation_times");
  const auto too_fast = Post(
      service, "/v1/videos/interpolate",
      R"({"multiplier":16,"video":")" +
          DataUrl("video/mp4", FakeVideo(1, 1, 30.0, {0, 90}, false)) + R"("})",
      true);
  Check(too_fast.status == 400 &&
            Json(too_fast).find("error")->member_str("code") == "invalid_input",
        "a multiplied rate above 240 fps: " + too_fast.body.substr(0, 200));
  ExpectError(
      Post(service, "/v1/videos/interpolate",
           R"({"fps":20,"multiplier":2,"video_id":")" + upscale_id + R"("})"),
      400, "multiplier", "fps and multiplier");
  ExpectError(Post(service, "/v1/videos/interpolate",
                   R"({"video_id":")" + upscale_id + R"("})"),
              400, "fps", "fps or multiplier required");
  ExpectError(Post(service, "/v1/videos/interpolate", R"({"fps":30})"), 400,
              "video", "video required");
  ExpectError(Post(service, "/v1/videos/upscale",
                   R"({"scale":3,"video_id":")" + upscale_id + R"("})"),
              400, "scale", "undeclared scale");
  ExpectError(Post(service, "/v1/videos/upscale",
                   R"({"video_id":")" + upscale_id +
                       R"(","video":"data:video/mp4;base64,AAAA"})"),
              400, "video_id", "video and video_id");
  ExpectError(Post(service, "/v1/videos/upscale",
                   R"({"video_id":")" + upscale_id + R"(","size":"4k"})"),
              400, "size", "unknown field");
  // A target rate at or below the source fails the job, not the request.
  const auto slower =
      Post(service, "/v1/videos/interpolate",
           R"({"video_id":")" + upscale_id + R"(","fps":5})", true);
  Check(slower.status == 400 &&
            Json(slower).find("error")->member_str("code") == "invalid_input",
        "slower target fails the job as the client's error: " + slower.body);
  // The declared input limit applies to decoded videos too.
  const auto large = Post(
      service, "/v1/videos/upscale",
      R"({"video":")" +
          DataUrl("video/mp4", FakeVideo(65, 1, 1.0, {1}, false)) + R"("})",
      true);
  Check(large.status == 400 &&
            Json(large).find("error")->member_str("message").find(
                "at most 64x64") != std::string::npos,
        "video over the input limit: " + large.body);
  // A failed job keeps no staged input or raw frames until it expires.
  const auto failed_directory =
      fixture.root / Header(large, "Location")
                         .substr(std::string("/v1/videos/upscale/").size());
  std::vector<std::string> left;
  for (const auto& entry :
       std::filesystem::directory_iterator(failed_directory))
    left.push_back(entry.path().filename().string());
  Check(left == std::vector<std::string>{".gufo-media-job"},
        "failed job directory holds only its marker, " +
            std::to_string(left.size()) + " entries");
  // A completed job keeps only what it published.
  std::vector<std::string> kept;
  for (const auto& entry :
       std::filesystem::directory_iterator(fixture.root / upscale_id))
    kept.push_back(entry.path().filename().string());
  std::sort(kept.begin(), kept.end());
  Check(kept == std::vector<std::string>{".gufo-media-job", "content"},
        "completed job directory holds its marker and content, " +
            std::to_string(kept.size()) + " entries");
}

void TestObjects() {
  auto runner = std::make_unique<FakeObjectRunner>();
  MediaService service(
      std::move(runner),
      MediaServiceOptions{.storage_root = TempRoot("objects"),
                          .ttl = std::chrono::seconds(60),
                          .queue_capacity = 4,
                          .model_id = {},
                          .default_model_id = "fake-3d",
                          .model_aliases = {},
                          .video_io = std::make_shared<FakeVideoIo>(),
                          .video_limits = {}});
  Check(Models(service).front().member_str("id") == "fake-3d",
        "default model ID");
  const auto created =
      Post(service, "/v1/3d/generations",
           R"({"image":")" + PngDataUrl(5, 5, 1) + R"(","seed":9})");
  Check(created.status == 202, "3d job created");
  const std::string id = Json(created).member_str("id");
  Check(id.starts_with("object_"), "object job ID");
  const auto job = WaitJob(service, "/v1/3d/generations", id);
  Check(job.member_str("status") == "completed", "3d completed");
  Check(job.find("gufo")->member_str("format") == "glb", "default format");
  const auto content = Get(service, "/v1/3d/generations/" + id + "/content");
  Check(content.status == 200 &&
            Header(content, "Content-Type") == "model/gltf-binary" &&
            content.body == "glTF5",
        "GLB content");
  const auto obj = Post(
      service, "/v1/3d/generations",
      R"({"image":")" + PngDataUrl(5, 5, 1) + R"(","response_format":"obj"})",
      true);
  Check(Header(obj, "Content-Type") == "model/obj", "declared second format");
  ExpectError(Post(service, "/v1/3d/generations", R"({"seed":1})"), 400,
              "image", "required image");
  ExpectError(
      Post(service, "/v1/3d/generations",
           R"({"prompt":"chair","image":")" + PngDataUrl(1, 1, 1) + R"("})"),
      400, "prompt", "undeclared prompt");
  ExpectError(Post(service, "/v1/3d/generations",
                   R"({"steps":4,"image":")" + PngDataUrl(1, 1, 1) + R"("})"),
              400, "steps", "undeclared steps");
  ExpectError(Post(service, "/v1/3d/generations",
                   R"({"response_format":"usdz","image":")" +
                       PngDataUrl(1, 1, 1) + R"("})"),
              400, "response_format", "undeclared format");
  Check(Models(service).front().find("gufo")->find("fields")->member_str(
            "image") == "required",
        "3d fields listed");
}

}  // namespace

int main() {
  TestSchedule();
  TestPaths();
  TestRootLock();
  TestUnreadableRootEntry();
  TestMusicModelJson();
  TestMusicMapping();
  TestMusicPlanOnlyAndScore();
  TestMusicRejections();
  TestMultipart();
  TestJobLifecycle();
  TestCancellation();
  TestWaitEndsWithTheClient();
  TestChosenJobId();
  TestFailure();
  TestFoley();
  TestImageUpscale();
  TestImageUpscaleWaitIsCancellable();
  TestVideoUpscaleAndInterpolate();
  TestObjects();
  for (const auto& root : g_roots) {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
  std::cout << "media_api_test: " << g_checks << " checks passed\n";
  return 0;
}
