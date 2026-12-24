// Sends fixed requests over sockets to an HttpServer of every kind and
// compares each reply, byte for byte apart from clocks and random IDs, with
// http_replies.golden: which path and method each kind of server answers, the
// status line, header order, bodies, event framing, refused requests, log
// lines and trace records. The golden was recorded from the C++ handlers.
// `--record` prints a new one.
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
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "src/serving/media/media_service/cpp/media_video.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"

namespace {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;

std::ostringstream transcript;

void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

std::string Replace(std::string text, const char* pattern,
                    const char* replacement) {
  return std::regex_replace(text, std::regex(pattern), replacement);
}

/// Control and non-ASCII bytes as \xNN; a line feed also breaks the line.
std::string Visible(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '\n') {
      out += "\\n\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (byte < 0x20 || byte >= 0x7f) {
      out += "\\x";
      out += kHex[byte >> 4U];
      out += kHex[byte & 15U];
    } else {
      out += c;
    }
  }
  if (!out.empty() && !out.ends_with('\n'))
    out += '\n';
  return out;
}

/// Without the values that depend on the clock or a random generator.
std::string Stable(std::string text) {
  text = Replace(std::move(text), "\r\n([Dd])ate: [^\r]*", "\r\n$1ate: <date>");
  text = Replace(
      std::move(text),
      R"re((created|created_at|completed_at|expires_at)(\\?"):[0-9]{9,}(\.[0-9]+)?)re",
      "$1$2:<time>");
  text = Replace(std::move(text), ";dur=[0-9.e-]+", ";dur=<time>");
  text = Replace(std::move(text),
                 "(chatcmpl-|cmpl-|resp_|msg_|call_|rs_|fc_)[a-z0-9]{12,20}\\b",
                 "$1<id>");
  return text;
}

/// Everything the server sends until it closes; a reset is part of the reply.
std::string Exchange(int port, std::string_view request,
                     bool half_close = false) {
  const net::Socket fd = ConnectTo("127.0.0.1", port);
  (void)net::SendNoSignal(fd, request.data(), request.size());
  if (half_close)
    net::ShutdownSocket(fd, net::ShutdownHow::kWrite);
  std::string response;
  std::array<char, 4096> buffer{};
  for (;;) {
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count < 0)
      response += "<reset>";
    if (count <= 0)
      break;
    response.append(buffer.data(), static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

struct Served {
  explicit Served(std::unique_ptr<HttpServer> selected)
      : server(std::move(selected)) {
    std::string error;
    if (!server->start(&error))
      throw std::runtime_error(error);
    worker = std::jthread([this] { server->run(false); });
  }
  ~Served() {
    server->stop();
    worker.join();
  }
  Served(const Served&) = delete;
  Served& operator=(const Served&) = delete;

  std::string Raw(std::string_view request, bool half_close = false) const {
    return Exchange(server->port(), request, half_close);
  }

  void Ask(std::string_view name, std::string_view request,
           bool half_close = false) const {
    transcript << "--- " << name << '\n'
               << Visible(Stable(Raw(request, half_close)));
  }
  /// Records only whether the reply to a request that fails while it streams
  /// is cut. Whether its header leaves before that varies from run to run.
  void Cut(std::string_view name, std::string_view target,
           std::string_view body, std::string_view headers = {}) const {
    const std::string reply =
        Raw("POST " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
            std::string(headers) + "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
    transcript << "--- " << name << '\n'
               << (reply.ends_with("\r\n0\r\n\r\n") ? "complete" : "cut")
               << '\n';
  }
  void Get(std::string_view target, std::string_view headers = {}) const {
    Ask("GET " + std::string(target), "GET " + std::string(target) +
                                          " HTTP/1.1\r\nHost: test\r\n" +
                                          std::string(headers) + "\r\n");
  }
  void Post(
      std::string_view name, std::string_view target, std::string_view body,
      std::string_view headers = "Content-Type: application/json\r\n") const {
    Ask(std::string(name) + ": POST " + std::string(target),
        "POST " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
            std::string(headers) + "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
  }

  std::unique_ptr<HttpServer> server;
  std::jthread worker;
};

struct Services {
  std::shared_ptr<FakeBackend> text;
  std::shared_ptr<server::VideoJobService> video;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> image;
  std::shared_ptr<server::EmbeddingService> embedding;
  std::shared_ptr<server::DecisionService> decision;
  std::shared_ptr<server::RerankService> rerank;
  std::shared_ptr<server::MediaService> media;
};

std::unique_ptr<HttpServer> Make(const Services& services,
                                 server::HttpServerOptions options = {}) {
  return std::make_unique<HttpServer>(
      "127.0.0.1", 0, services.text, services.video, services.tts, services.asr,
      std::move(options), services.image, services.embedding, services.decision,
      services.rerank, services.media);
}

// ---- One fake service of each kind ----

std::shared_ptr<server::EmbeddingService> Embedding() {
  return std::make_shared<server::EmbeddingService>(
      server::EmbeddingServiceOptions{
          .model_root = {},
          .provider_options = {},
          .validate_model = false,
          .model_id = "embedding-test-with-a-long-name",
          .model_aliases = {"embedding-alias-with-a-long-name"},
          .prompts = {},
          .default_prompt_name = {},
          .runner =
              [](const std::vector<server::EmbeddingInput>& inputs,
                 const server::EmbeddingRequestOptions&,
                 server::EmbeddingBatch* batch, std::string*) {
                for (std::size_t i = 0; i < inputs.size(); ++i) {
                  batch->embeddings.push_back({0.6F, 0.8F});
                  batch->token_counts.push_back(4);
                }
                return server::EmbeddingStatus::kOk;
              },
      });
}

std::shared_ptr<server::RerankService> Rerank() {
  return std::make_shared<server::RerankService>(server::RerankServiceOptions{
      .model_root = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "rerank-test-with-a-long-name",
      .model_aliases = {"rerank-alias-with-a-long-name"},
      .runner =
          [](const server::RerankInput&,
             std::span<const server::RerankInput> documents,
             const server::RerankRequestOptions&, const std::function<bool()>&,
             server::RerankScores* out, std::string*) {
            for (const auto& document : documents) {
              const auto size = document.content.front().value.size();
              out->scores.push_back(static_cast<float>(size));
              out->token_counts.push_back(size + 2);
            }
            return server::RerankStatus::kOk;
          },
  });
}

/// Sets `started`, and scores only once the client has gone, which sets `left`.
std::shared_ptr<server::RerankService> PatientRerank(std::atomic<bool>& started,
                                                     std::atomic<bool>& left) {
  return std::make_shared<server::RerankService>(server::RerankServiceOptions{
      .model_root = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "rerank-test",
      .model_aliases = {},
      .runner =
          [&started, &left](const server::RerankInput&,
                            std::span<const server::RerankInput> documents,
                            const server::RerankRequestOptions&,
                            const std::function<bool()>& cancelled,
                            server::RerankScores* out, std::string*) {
            started = true;
            while (!cancelled())
              std::this_thread::sleep_for(std::chrono::milliseconds(2));
            left = true;
            out->scores.assign(documents.size(), 1.0F);
            out->token_counts.assign(documents.size(), 1);
            return server::RerankStatus::kOk;
          },
  });
}

/// As `PatientRerank`, for a transcription.
std::shared_ptr<server::AsrService> PatientAsr(std::atomic<bool>& started,
                                               std::atomic<bool>& left) {
  return std::make_shared<server::AsrService>(server::AsrServiceOptions{
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "asr-test",
      .model_aliases = {},
      .runner =
          [&started, &left](const ext::TranscriptionRequest&,
                            const ext::CancellationCheck& cancelled,
                            ext::TranscriptionResult*, std::string* error) {
            started = true;
            while (!cancelled())
              std::this_thread::sleep_for(std::chrono::milliseconds(2));
            left = true;
            *error = "stopped";
            return false;
          },
      .live = {},
      .voice = {}});
}

std::shared_ptr<server::DecisionService> Decision() {
  struct Runner : ext::DecisionRunner {
    gufo::json::Value Decide(const gufo::json::Value& request) override {
      if (!request.contains("questions"))
        throw std::invalid_argument("questions required");
      if (request.contains("fail"))
        throw std::runtime_error("decision broke");
      return gufo::json::parse(
          R"({"answers":{"refund":{"type":"noul","noul":0.9}},"usage":{"input_tokens":38,"output_tokens":0}})");
    }
    bool Multimodal() const override { return true; }
  };
  return std::make_shared<server::DecisionService>(
      std::make_unique<Runner>(), "runner", "decision-test-with-a-long-name",
      std::vector<std::string>{"decision-alias-with-a-long-name"});
}

/// Holds a job until the test lets it go on.
struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool closed{false};
  bool entered{false};

  bool Pass(const ext::CancellationCheck& cancelled) {
    std::unique_lock lock(mutex);
    entered = true;
    changed.notify_all();
    while (closed) {
      if (cancelled())
        return false;
      changed.wait_for(lock, std::chrono::milliseconds(5));
    }
    return true;
  }
  void Close() {
    const std::lock_guard lock(mutex);
    closed = true;
    entered = false;
  }
  void WaitEntered() {
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return entered; });
  }
  void Open() {
    const std::lock_guard lock(mutex);
    closed = false;
    changed.notify_all();
  }
};

/// Tells what reached the model: the prompt "report" answers with every value
/// of the request, any other with an image that shows the seed.
class ReportingImageRunner final : public ext::ImageRunner {
public:
  explicit ReportingImageRunner(ext::ImageCapabilities capabilities)
      : capabilities_(capabilities) {}
  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck& cancelled) override {
    if (gate != nullptr)
      (void)gate->Pass(cancelled);
    if (request.prompt.starts_with("report"))
      throw std::runtime_error(Report(request));
    active_ = request.loras;
    const auto seed = static_cast<std::uint8_t>(request.seed);
    return {.image = {.width = 2,
                      .height = 1,
                      .rgba = {seed, 2, 3, 255, 4, 5, 6, 128}},
            .metrics = {.total_ms = 12.5,
                        .steps = request.steps ? request.steps : 20,
                        .guidance_scale = 3.5F}};
  }
  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return capabilities_;
  }
  void ValidateRequest(const ext::ImageRequest& request) const override {
    if (request.prompt == "refused")
      throw std::invalid_argument("the provider refuses this prompt");
  }
  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string&) override {
    return {name + "-format", name.size(), 4, 16};
  }
  std::vector<ext::ImageLora> ActiveLoras() const override { return active_; }

  std::shared_ptr<Gate> gate;

private:
  static std::string Report(const ext::ImageRequest& request) {
    std::ostringstream out;
    const auto bytes = [&](const std::vector<std::uint8_t>& values) {
      for (const int value : values)
        out << ' ' << value;
    };
    const auto pixels = [&](const ext::ImageBuffer& image) {
      out << image.width << 'x' << image.height;
      bytes(image.rgba);
    };
    out << request.width << 'x' << request.height << " steps=" << request.steps
        << " seed=" << request.seed
        << " background=" << static_cast<int>(request.background)
        << " strength=" << request.strength << " negative=["
        << request.negative_prompt << "] guidance=";
    if (request.guidance_scale)
      out << *request.guidance_scale;
    out << " prompt=[" << request.prompt << ']';
    for (const auto& lora : request.loras)
      out << " lora=" << lora.name << ':' << lora.scale;
    for (const auto& image : request.images) {
      out << " reference=";
      pixels(image);
    }
    if (request.init_image) {
      out << " start=";
      pixels(*request.init_image);
    }
    if (request.mask) {
      out << " mask=" << request.mask->width << 'x' << request.mask->height;
      bytes(request.mask->values);
    }
    return out.str();
  }

  ext::ImageCapabilities capabilities_;
  std::vector<ext::ImageLora> active_;
};

std::shared_ptr<server::ImageService> ReportingImage(
    ext::ImageCapabilities capabilities, std::shared_ptr<Gate> gate = {}) {
  auto runner = std::make_shared<ReportingImageRunner>(capabilities);
  runner->gate = std::move(gate);
  return std::make_shared<server::ImageService>(
      std::move(runner), "image-test", std::vector<std::string>{"image-alias"},
      server::ImageLoraOptions{
          .files = {{"ink", "/adapters/a/style.safetensors"},
                    {"oil", "/adapters/b/style.safetensors"},
                    {"soft", "/adapters/soft.safetensors"}},
          .defaults = {{"soft", 0.8F}, {"ink", 0.1F}}},
      9);
}

std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image) {
  return gufo::core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                                   static_cast<std::uint32_t>(image.height),
                                   image.rgba);
}

std::string Png(std::vector<std::uint8_t> rgba) {
  const auto png =
      EncodePng({.width = 2, .height = 1, .rgba = std::move(rgba)});
  return {png.begin(), png.end()};
}

/// The fields of a multipart form; one with a file name is an upload.
struct Part {
  std::string name;
  std::string value;
  std::string file{};
};

std::string FormBody(const std::vector<Part>& parts) {
  std::string body;
  for (const auto& [name, value, file] : parts) {
    body += "--B\r\nContent-Disposition: form-data; name=\"" + name + '"';
    if (!file.empty())
      body += "; filename=\"" + file + "\"\r\nContent-Type: image/png";
    body += "\r\n\r\n" + value + "\r\n";
  }
  return body + "--B--\r\n";
}

std::shared_ptr<server::ImageService> Image() {
  return std::make_shared<server::ImageService>(
      std::make_shared<server::CallbackImageRunner>(
          [](const ext::ImageRequest& request, const ext::CancellationCheck&) {
            if (request.prompt == "broken")
              throw std::runtime_error("image broke");
            if (request.prompt == "too large")
              throw ext::ImageResourceError("does not fit now");
            return ext::ImageResult{
                .image = {.width = 2,
                          .height = 1,
                          .rgba = {1, 2, 3, 255, 4, 5, 6, 255}},
                .metrics = {.steps = 4}};
          },
          ext::ImageCapabilities{true, true}),
      "image-test-with-a-long-name",
      std::vector<std::string>{"image-alias-with-a-long-name"});
}

std::shared_ptr<server::TtsService> Tts() {
  return std::make_shared<server::TtsService>(server::TtsServiceOptions{
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .validate_model = false,
      .conditioning = std::nullopt,
      .model_id = "tts-test-with-a-long-name",
      .model_aliases = {"tts-alias-with-a-long-name"},
      .voices = {"ryan"},
      .voice_presets = {},
      .runner =
          [](const ext::SynthesisRequest& request,
             const ext::CancellationCheck&, ext::SynthesisResult* result,
             std::string* error) {
            if (request.text == "broken") {
              *error = "speech broke";
              return false;
            }
            result->sample_rate = 24000;
            result->code_groups = 1;
            result->samples = {0.0F, 0.5F, -0.5F, 1.0F};
            result->codes = {1, 2};
            result->sample_count = 4;
            if (request.on_audio) {
              (void)request.on_audio(std::span(result->samples).first(2));
              (void)request.on_audio(std::span(result->samples).last(2));
            }
            return true;
          },
  });
}

std::shared_ptr<server::AsrService> Asr() {
  return std::make_shared<server::AsrService>(server::AsrServiceOptions{
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "asr-test-with-a-long-name",
      .model_aliases = {"asr-alias-with-a-long-name"},
      .runner =
          [](const ext::TranscriptionRequest& request,
             const ext::CancellationCheck&, ext::TranscriptionResult* result,
             std::string* error) {
            if (request.context == "broken") {
              *error = "speech recognition broke";
              return false;
            }
            result->language = "English";
            result->text = "hello world";
            result->generated_ids = {1, 2};
            result->audio_samples = 16000;
            result->audio_tokens = 13;
            result->chunks = 1;
            if (request.on_text) {
              (void)request.on_text("hello");
              (void)request.on_text("hello world");
            }
            return true;
          },
      .live = {},
      .voice = {},
  });
}

std::shared_ptr<server::VideoJobService> Video(const fs::path& root) {
  auto next = std::make_shared<int>(0);
  return std::make_shared<server::VideoJobService>(
      server::VideoJobServiceOptions{
          .model_root = "/models/MiniMax-H3",
          .source_manifest = "/models/manifest.json",
          .storage_root = root,
          .queue_capacity = 1,
          .artifact_ttl = std::chrono::hours(1),
          .model_aliases = {"video-alias-with-a-long-name"},
          .validate_model_inventory = false,
          .id_factory =
              [next] {
                const std::string digits = std::to_string(++*next);
                return "video_" + std::string(24 - digits.size(), '0') + digits;
              },
          .now = [] { return 1000; },
          .runner =
              [](const ext::VideoRequest& request,
                 const ext::CancellationCheck&, ext::VideoProgress progress,
                 void* opaque, ext::VideoTelemetry*, std::string*) {
                progress("denoiser", 1, 2, opaque);
                std::error_code ignored;
                fs::create_directories(request.frames_directory, ignored);
                std::ofstream(request.frames_directory / "frame-0004.ppm",
                              std::ios::binary)
                    << "0123456789";
                return true;
              },
      });
}

class ObjectRunner final : public ext::experimental::ObjectGenerationRunner {
public:
  bool Generate(const ext::experimental::ObjectGenerationRequest& request,
                const ext::CancellationCheck&,
                const ext::experimental::MediaProgress&,
                ext::experimental::ObjectGenerationResult* result,
                std::string* error) override {
    if (request.prompt == "broken") {
      *error = "object broke";
      return false;
    }
    const std::string bytes = "glTF" + request.prompt;
    result->data.assign(bytes.begin(), bytes.end());
    return true;
  }
  ext::experimental::ObjectGenerationCapabilities Capabilities()
      const override {
    return {.prompt = ext::experimental::MediaSupport::kRequired,
            .image = ext::experimental::MediaSupport::kUnsupported,
            .seed = false,
            .steps = false,
            .guidance = false,
            .formats = {"glb"},
            .request_options = {}};
  }
};

std::shared_ptr<server::MediaService> Media(const fs::path& root) {
  return std::make_shared<server::MediaService>(
      std::make_unique<ObjectRunner>(),
      server::MediaServiceOptions{.storage_root = root,
                                  .model_id = "media-test-with-a-long-name"});
}

// ---- Media models that tell what reached them ----

namespace experimental = ext::experimental;

void Print(std::ostream& out, const ext::ImageBuffer& image) {
  out << image.width << 'x' << image.height;
  for (const int value : image.rgba)
    out << ' ' << value;
}

void Print(std::ostream& out, const ext::ParsedOptions& options) {
  for (const auto& [name, value] : options) {
    out << ' ' << name << '=';
    std::visit([&](const auto& held) { out << held; }, value);
    out << '#' << value.index();
  }
}

template<typename T>
void Print(std::ostream& out, std::string_view name,
           const std::optional<T>& value) {
  out << ' ' << name << '=';
  if (value)
    out << '[' << *value << ']';
}

experimental::MediaRequestOptions EveryOption() {
  return {{.name = "flag",
           .type = ext::OptionType::kBoolean,
           .commands = {},
           .help = "A flag"},
          {.name = "count",
           .type = ext::OptionType::kInteger,
           .commands = {},
           .help = ""},
          {.name = "ratio",
           .type = ext::OptionType::kNumber,
           .commands = {},
           .help = "A ratio"},
          {.name = "text",
           .type = ext::OptionType::kString,
           .commands = {},
           .help = ""}};
}

class ReportingAudioRunner final : public experimental::AudioGenerationRunner {
public:
  ReportingAudioRunner(experimental::AudioGenerationCapabilities capabilities,
                       std::shared_ptr<Gate> gate)
      : capabilities_(std::move(capabilities)), gate_(std::move(gate)) {}

  bool Generate(const experimental::AudioGenerationRequest& request,
                const ext::CancellationCheck& cancelled,
                const experimental::MediaProgress& progress,
                experimental::AudioGenerationResult* result,
                std::string* error) override {
    if (!gate_->Pass(cancelled)) {
      *error = "stopped";
      return false;
    }
    if (request.prompt == "broken") {
      *error = "audio broke";
      return false;
    }
    if (request.prompt == "throws")
      throw std::runtime_error("audio threw");
    if (!progress("generate", 1, 2))
      return false;
    result->score = Report(request);
    result->score_format = "abc";
    if (request.plan_only)
      return true;
    result->audio.sample_rate = SampleRate();
    result->audio.channels = Channels();
    result->audio.samples = {0.0F, 0.5F, -0.5F, 1.5F};
    result->seed = request.seed.value_or(7);
    result->finish = experimental::AudioGenerationFinish::kTruncated;
    result->telemetry_json = R"({"steps_run":3})";
    return true;
  }
  experimental::AudioGenerationCapabilities Capabilities() const override {
    return capabilities_;
  }
  bool ValidateRequest(const experimental::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    if (request.prompt == "refused" || request.prompt == "refused silently") {
      *field = "prompt";
      if (request.prompt == "refused")
        *error = "the model refuses this prompt";
      return false;
    }
    return true;
  }
  std::uint32_t SampleRate() const override { return 1000; }
  std::string ModelId() const override { return "audio-test"; }

private:
  static std::string Report(
      const experimental::AudioGenerationRequest& request) {
    std::ostringstream out;
    out << "kind=" << static_cast<int>(request.kind) << " prompt=["
        << request.prompt << "] negative=[" << request.negative_prompt
        << "] lyrics=[" << request.lyrics << ']';
    Print(out, "language", request.language);
    Print(out, "bpm", request.bpm);
    Print(out, "key", request.key);
    Print(out, "meter", request.beats_per_bar);
    Print(out, "seconds", request.duration_seconds);
    out << " score=[" << request.score << "] format=[" << request.score_format
        << "] plan=" << request.plan_only;
    Print(out, "guidance", request.guidance);
    Print(out, "steps", request.steps);
    Print(out, "seed", request.seed);
    Print(out, request.options);
    if (!request.reference_audio.samples.empty()) {
      out << " reference=" << request.reference_audio.sample_rate << '/'
          << request.reference_audio.channels;
      for (const float sample : request.reference_audio.samples)
        out << ' ' << sample;
    }
    if (request.image) {
      out << " image=";
      Print(out, *request.image);
    }
    if (request.video) {
      out << " video=" << request.video->fps;
      for (const auto& frame : request.video->frames) {
        out << ' ';
        Print(out, frame);
      }
    }
    return out.str() + '\n';
  }

  experimental::AudioGenerationCapabilities capabilities_;
  std::shared_ptr<Gate> gate_;
};

/// `flag` in the request's options answers with what the model was given.
class ReportingFrameRunner final : public experimental::FramePostprocessRunner {
public:
  /// The largest input is 4x3, or any when not `bounded`.
  explicit ReportingFrameRunner(bool everything, bool bounded = true)
      : everything_(everything), bounded_(bounded) {}

  experimental::FramePostprocessCapabilities Capabilities() const override {
    if (!everything_)
      return {.upscale_factors = {},
              .interpolate = false,
              .max_interpolation_times = 0,
              .max_input_width = 0,
              .max_input_height = 0,
              .request_options = {}};
    return {.upscale_factors = {2, 4},
            .interpolate = true,
            .max_interpolation_times = 1,
            .max_input_width = bounded_ ? 4 : 0,
            .max_input_height = bounded_ ? 3 : 0,
            .request_options = EveryOption()};
  }
  bool Prepare(int width, int height, const ext::ParsedOptions& options,
               std::string* error) override {
    const auto* flag = ext::FindOption<bool>(options, "flag");
    if (flag == nullptr || !*flag)
      return true;
    std::ostringstream out;
    out << "prepare " << width << 'x' << height;
    Print(out, options);
    *error = out.str();
    return false;
  }
  bool Upscale(const ext::ImageBuffer& input, int factor,
               const ext::ParsedOptions&, const ext::CancellationCheck&,
               ext::ImageBuffer* output, std::string*) override {
    // This pixel stands for the loss of the device.
    lost_ = input.rgba.front() == 66;
    output->width = input.width * factor;
    output->height = input.height * factor;
    output->rgba.assign(
        static_cast<std::size_t>(output->width) * output->height * 4,
        input.rgba.front());
    return true;
  }
  bool Interpolate(const ext::ImageBuffer& first,
                   const ext::ImageBuffer& second, std::span<const float> times,
                   const ext::ParsedOptions&, const ext::CancellationCheck&,
                   std::vector<ext::ImageBuffer>* output,
                   std::string*) override {
    for (const float time : times) {
      ext::ImageBuffer frame{
          .width = first.width, .height = first.height, .rgba = {}};
      const float value =
          static_cast<float>(first.rgba.front()) +
          time * static_cast<float>(second.rgba.front() - first.rgba.front());
      frame.rgba.assign(first.rgba.size(),
                        static_cast<std::uint8_t>(value + 0.5F));
      output->push_back(std::move(frame));
    }
    return true;
  }
  std::string ModelId() const override { return "frames-test"; }
  bool DeviceLost() const override { return lost_; }

private:
  bool everything_;
  bool bounded_;
  std::atomic<bool> lost_{false};
};

class ReportingObjectRunner final
    : public experimental::ObjectGenerationRunner {
public:
  bool Generate(const experimental::ObjectGenerationRequest& request,
                const ext::CancellationCheck&,
                const experimental::MediaProgress& progress,
                experimental::ObjectGenerationResult* result,
                std::string*) override {
    progress("mesh", 1, 1);
    std::ostringstream out;
    out << "prompt=[" << request.prompt << "] format=" << request.format;
    Print(out, "seed", request.seed);
    Print(out, "steps", request.steps);
    Print(out, "guidance", request.guidance);
    Print(out, request.options);
    out << " image=";
    Print(out, *request.image);
    const std::string bytes = out.str();
    result->data.assign(bytes.begin(), bytes.end());
    result->seed = request.seed;
    result->telemetry_json = R"({"faces":12})";
    return true;
  }
  experimental::ObjectGenerationCapabilities Capabilities() const override {
    return {.prompt = experimental::MediaSupport::kOptional,
            .image = experimental::MediaSupport::kRequired,
            .seed = true,
            .steps = true,
            .guidance = true,
            .formats = {"glb", "obj"},
            .request_options = EveryOption()};
  }
  bool ValidateRequest(const experimental::ObjectGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    if (request.prompt != "refused")
      return true;
    *field = "prompt";
    *error = "the model refuses this prompt";
    return false;
  }
};

/// Videos as "FAKEVID <width> <height> <fps> <audio>\n" and RGBA frames.
class PlainVideoIo final : public server::MediaVideoIo {
public:
  bool Decode(const fs::path& input,
              const server::MediaVideoDecodeOptions& options,
              const fs::path& raw, server::MediaVideoInfo* info,
              std::string* error, const std::function<bool()>&) override {
    std::ifstream file(input, std::ios::binary);
    std::string magic;
    int audio = 0;
    file >> magic >> info->width >> info->height >> info->fps >> audio;
    if (magic != "FAKEVID") {
      *error = "not a video";
      return false;
    }
    file.get();
    const std::string frames((std::istreambuf_iterator<char>(file)), {});
    info->frames = frames.size() /
                   (static_cast<std::size_t>(info->width) * info->height * 4);
    info->has_audio = audio != 0;
    if (info->frames > options.limits.max_frames) {
      *error = "too many frames";
      return false;
    }
    std::ofstream(raw, std::ios::binary) << frames;
    return true;
  }
  bool Encode(const fs::path& raw, int width, int height, double fps,
              const fs::path& audio_source, const fs::path& output,
              std::string*, const std::function<bool()>&) override {
    std::ifstream file(raw, std::ios::binary);
    std::ofstream(output, std::ios::binary)
        << "FAKEVID " << width << ' ' << height << ' ' << fps << ' '
        << (audio_source.empty() ? 0 : 1) << '\n'
        << std::string((std::istreambuf_iterator<char>(file)), {});
    return true;
  }
  bool ReplaceAudio(const fs::path& video, const fs::path& audio_wav,
                    const fs::path& output, std::string*,
                    const std::function<bool()>&) override {
    std::ifstream file(video, std::ios::binary);
    std::ofstream(output, std::ios::binary)
        << std::string((std::istreambuf_iterator<char>(file)), {}) << "AUDIO "
        << fs::file_size(audio_wav);
    return true;
  }
};

std::string FakeVideo(int width, int height, std::string_view fps, bool audio,
                      std::initializer_list<int> frames) {
  std::string out = "FAKEVID " + std::to_string(width) + ' ' +
                    std::to_string(height) + ' ' + std::string(fps) +
                    (audio ? " 1\n" : " 0\n");
  for (const int value : frames)
    out.append(static_cast<std::size_t>(width) * height * 4,
               static_cast<char>(value));
  return out;
}

std::string Base64(std::string_view bytes) {
  return gufo::core::EncodeBase64(std::span(
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

/// Four 16-bit mono samples at 8 kHz.
std::string FakeWav() {
  std::string out = "RIFF";
  const auto number = [&](std::uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i)
      out += static_cast<char>((value >> (8 * i)) & 0xff);
  };
  number(44, 4);
  out += "WAVEfmt ";
  number(16, 4);
  number(1, 2);
  number(1, 2);
  number(8000, 4);
  number(16000, 4);
  number(2, 2);
  number(16, 2);
  out += "data";
  number(8, 4);
  for (const std::uint32_t sample : {0U, 16384U, 49152U, 8192U})
    number(sample, 2);
  return out;
}

template<typename Runner>
std::shared_ptr<server::MediaService> MediaOf(std::unique_ptr<Runner> runner,
                                              const fs::path& root,
                                              std::size_t queue = 4) {
  return std::make_shared<server::MediaService>(
      std::move(runner),
      server::MediaServiceOptions{.storage_root = root,
                                  .ttl = std::chrono::seconds(600),
                                  .queue_capacity = queue,
                                  .model_id = "media-test",
                                  .default_model_id = {},
                                  .model_aliases = {"media-alias"},
                                  .video_io = std::make_shared<PlainVideoIo>(),
                                  .video_limits = {}});
}

// ---- Which path and method each kind of server answers ----

constexpr std::string_view kPaths[] = {
    "/",
    "/health",
    "/v1/health",
    "/healthz",
    "/ready",
    "/v1/ready",
    "/readyz",
    "/models",
    "/v1/models",
    "/v1/models/test",
    "/metrics",
    "/v1/metrics",
    "/voice",
    "/props",
    "/slots",
    "/v1/slots",
    "/lora-adapters",
    "/cache",
    "/cache/events",
    "/tokenize",
    "/apply-template",
    "/infill",
    "/completion",
    "/completions",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/chat/completions/input_tokens",
    "/v1/responses",
    "/v1/responses/input_tokens",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/embeddings",
    "/embeddings",
    "/embedding",
    "/v1/rerank",
    "/v1/reranking",
    "/rerank",
    "/reranking",
    "/v2/rerank",
    "/v1/systemone",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/upscale",
    "/sdapi/v1/txt2img",
    "/sdapi/v1/img2img",
    "/sdapi/v1/loras",
    "/sdapi/v1/sd-models",
    "/sdapi/v1/samplers",
    "/sdapi/v1/options",
    "/sdapi/v1/unknown",
    "/v1/audio/speech",
    "/v1/audio/speech/stream",
    "/v1/audio/voices",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/realtime",
    "/v1/audio/music",
    "/v1/audio/music/x",
    "/v1/videos",
    "/v1/videos/",
    "/v1/videos/x",
    "/v1/videos/x/content",
    "/v1/videos/x/y/content",
    "/v1/videos/upscale",
    "/v1/videos/interpolate",
    "/v1/3d/generations",
    "/v1/3d/generations/x",
    "/v1/3d/generations/x/content",
    // Spellings a router may normalize; none may start to match.
    "/health/",
    "//health",
    "/HEALTH",
    "/%68ealth",
    "/v1/../health",
    "/v1/models/",
    "/v1/chat/completions/",
    "/v1/videos/%78",
    "/v1/videos/x%2Fcontent",
    "/{path}",
    "/*",
};

/// Status and error code, or the start of another body.
std::string Outcome(const std::string& reply) {
  const auto line = reply.substr(0, reply.find("\r\n"));
  const auto end = reply.find("\r\n\r\n");
  if (!line.starts_with("HTTP/1.1 ") || end == std::string::npos)
    return line;
  std::string out = line.substr(9, 3);
  if (const auto allow = HeaderField(reply, "allow"); !allow.empty())
    out += " allow=" + allow;
  const std::string body = reply.substr(end + 4);
  if (const auto code = body.find("\"code\":\""); code != std::string::npos)
    return out + " " +
           body.substr(code + 8, body.find('"', code + 8) - code - 8);
  return body.empty() ? out + " empty" : out;
}

/// One connection for the whole matrix, opened again when the server closes it.
class KeptConnection {
public:
  explicit KeptConnection(int port) : port_(port) {}
  ~KeptConnection() { Close(); }
  KeptConnection(const KeptConnection&) = delete;
  KeptConnection& operator=(const KeptConnection&) = delete;

  /// The reply to `request`; `bodiless` when it never has a body.
  std::string Ask(std::string_view request, bool bodiless) {
    if (fd_ == net::kInvalidSocket)
      fd_ = ConnectTo("127.0.0.1", port_);
    (void)net::SendNoSignal(fd_, request.data(), request.size());
    std::string reply;
    std::array<char, 4096> buffer{};
    while (!Complete(reply, bodiless)) {
      const auto count = net::Receive(fd_, buffer.data(), buffer.size());
      if (count <= 0) {
        Close();
        return reply;
      }
      reply.append(buffer.data(), static_cast<std::size_t>(count));
    }
    if (HeaderField(reply, "connection") == "close")
      Close();
    return reply;
  }

private:
  static bool Complete(const std::string& reply, bool bodiless) {
    const auto end = reply.find("\r\n\r\n");
    if (end == std::string::npos)
      return false;
    if (bodiless)
      return true;
    const std::string length = HeaderField(reply, "content-length");
    return length.empty() ? reply.ends_with("0\r\n\r\n")
                          : reply.size() >= end + 4 + std::stoul(length);
  }
  void Close() {
    if (fd_ != net::kInvalidSocket)
      net::CloseSocket(fd_);
    fd_ = net::kInvalidSocket;
  }

  int port_;
  net::Socket fd_{net::kInvalidSocket};
};

void Matrix(std::string_view kind, const Services& services) {
  Section("routes of a server with " + std::string(kind));
  server::HttpServerOptions options;
  options.keep_alive = true;
  const Served served(Make(services, options));
  KeptConnection connection(served.server->port());
  for (const auto path : kPaths) {
    std::map<std::string, std::string> outcomes;
    std::vector<std::string> order;
    for (const std::string_view method :
         {"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"}) {
      std::string request = std::string(method) + " " + std::string(path) +
                            " HTTP/1.1\r\nHost: test\r\n";
      if (method == "POST" || method == "PUT" || method == "PATCH")
        request += "Content-Type: application/json\r\nContent-Length: 2\r\n";
      request += "\r\n";
      if (method == "POST" || method == "PUT" || method == "PATCH")
        request += "{}";
      const auto outcome = Outcome(
          connection.Ask(request, method == "HEAD" || method == "OPTIONS"));
      auto& methods = outcomes[outcome];
      if (methods.empty())
        order.push_back(outcome);
      else
        methods += ',';
      methods += method;
    }
    transcript << path;
    for (const auto& outcome : order)
      transcript << " | " << outcomes[outcome] << ' ' << outcome;
    transcript << '\n';
  }
}

void Common(const Served& served) {
  served.Get("/health");
  served.Get("/ready");
  served.Get("/v1/models");
}

// ---- Whole replies ----

void TextReplies() {
  Section("text server");
  const auto backend = std::make_shared<FakeBackend>();
  backend->names = {"test", "alias-with-a-long-name"};
  backend->served_path = "/models/test.gguf";
  backend->served_build = "build";
  backend->token_ids = std::vector<std::uint32_t>{1, 2, 151645};
  backend->chat_token_count = 7;
  backend->rendered_prompt = "<user>\"hi\"\n\xc3\xa9";
  const Served served(Make({.text = backend}));
  Common(served);
  served.Get("/props?model=other%20name");
  served.Get("/slots");
  served.Get("/lora-adapters");
  served.Get("/missing?x=1");
  served.Ask("HEAD /health", "HEAD /health HTTP/1.1\r\nHost: test\r\n\r\n");
  served.Post("tokens", "/tokenize", R"({"content":"hi"})");
  served.Post("tokens", "/tokenize", R"({"content":"hi","add_special":true})");
  served.Post("no json", "/tokenize", "{");
  served.Post("template", "/apply-template",
              R"({"messages":[{"role":"user","content":"hi"}]})");
  served.Post("lora", "/lora-adapters", R"([{"id":3,"scale":1}])");
  served.Post("stub", "/infill", "{}");

  const std::string user = R"("messages":[{"role":"user","content":"hi"}])";
  struct Api {
    std::string_view path;
    std::string body;
  };
  const Api apis[] = {
      {"/v1/completions", R"("prompt":"hi")"},
      {"/v1/chat/completions", user},
      {"/v1/responses", R"("input":"hi")"},
      {"/v1/messages", R"("max_tokens":9,)" + user},
  };
  for (const auto& [path, body] : apis) {
    const std::string open = "{" + body;
    served.Post("answer", path, open + "}");
    served.Post("alias-with-a-long-name", path,
                open + R"(,"model":"alias-with-a-long-name"})");
    served.Post("other model", path, open + R"(,"model":"other"})");
    served.Post("cut body", path, open);
    served.Post("not an object", path, "[]");
    served.Post("empty body", path, "");
    served.Post("wrong type", path, open + R"(,"temperature":"hot"})");
    served.Post("wrong content type", path, open + "}",
                "Content-Type: text/plain\r\n");
    served.Post("stream", path, open + R"(,"stream":true})");
    backend->admit = true;
    served.Post("admitted stream", path, open + R"(,"stream":true})");
    backend->admit = false;
    // Bytes that are not UTF-8, and characters JSON or SSE escape.
    backend->SetOutput("a\"\\\n\r\t\x01\xff\xe2\x82\xac\xf0\x9f\x98\x80</s>");
    served.Post("special text", path, open + "}");
    served.Post("special text stream", path, open + R"(,"stream":true})");
    backend->SetOutput("ok");
    // Each failure before and after the first token.
    for (const int failure : {1, 2, 4, 5, 6, 8, 9}) {
      backend->failure = failure;
      const std::string name = "failure " + std::to_string(failure);
      served.Post(name, path, open + "}");
      served.Post(name + " stream", path, open + R"(,"stream":true})");
    }
    backend->failure = 0;
    backend->reject_memory = true;
    served.Post("no memory", path, open + "}");
    served.Post("no memory stream", path, open + R"(,"stream":true})");
    backend->reject_memory = false;
  }
  served.Post("usage", "/v1/chat/completions",
              "{" + user +
                  R"(,"stream":true,"stream_options":{"include_usage":true}})");
  served.Post(
      "logprobs", "/v1/chat/completions",
      "{" + user + R"(,"stream":true,"logprobs":true,"top_logprobs":1})");
  served.Post("progress", "/v1/completions",
              R"({"prompt":"hi","stream":true,"return_progress":true})");
  served.Post("llama completion", "/completion", R"({"prompt":"hi"})");
  served.Post("count", "/v1/messages/count_tokens", "{" + user + "}");
  served.Post("count", "/v1/chat/completions/input_tokens", "{" + user + "}");
  served.Post("count", "/v1/responses/input_tokens", R"({"input":"hi"})");
  backend->SetOutput(
      "<tool_call>\n<function=get>\n<parameter=q>\n1\n</parameter>\n"
      "</function>\n</tool_call>");
  const std::string tools =
      R"(,"tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])";
  served.Post("tool call", "/v1/chat/completions", "{" + user + tools + "}");
  served.Post("tool call stream", "/v1/chat/completions",
              "{" + user + tools + R"(,"stream":true})");

  backend->failure = 7;
  served.Post("device lost in a stream", "/v1/chat/completions",
              "{" + user + R"(,"stream":true})");
  Common(served);
  served.Post("after the loss", "/v1/chat/completions", "{" + user + "}");
  served.Post("after the loss", "/v1/embeddings", "{}");
}

void ServiceReplies(const fs::path& base) {
  {
    Section("embedding server");
    const Served served(Make({.embedding = Embedding()}));
    Common(served);
    served.Post("answer", "/v1/embeddings", R"({"input":["a","b"]})");
    served.Post("base64", "/v1/embeddings",
                R"({"input":"a","encoding_format":"base64"})");
    served.Post("native", "/embeddings", R"({"content":"a"})");
    served.Post("other model", "/v1/embeddings",
                R"({"model":"x","input":"a"})");
    served.Post("cut body", "/v1/embeddings", "{");
  }
  {
    Section("rerank server");
    const Served served(Make({.rerank = Rerank()}));
    Common(served);
    served.Post("answer", "/v1/rerank",
                R"({"query":"q","documents":["a","abc"]})");
    served.Post("tei", "/rerank", R"({"query":"q","texts":["a","abc"]})");
    served.Post("cut body", "/v1/rerank", "{");
  }
  {
    Section("servers whose model did not load");
    const Served embeddings(
        Make({.embedding = std::make_shared<server::EmbeddingService>(
                  server::EmbeddingServiceOptions{.model_root = "no-model"})}));
    embeddings.Post("embeddings", "/v1/embeddings", R"({"input":"a"})");
    embeddings.Get("/v1/embeddings");
    embeddings.Get("/v1/models");
    embeddings.Get("/ready");
    const Served rerank(
        Make({.rerank = std::make_shared<server::RerankService>(
                  server::RerankServiceOptions{.model_root = "no-model"})}));
    rerank.Post("rerank", "/v1/rerank", R"({"query":"q","documents":["a"]})");
    rerank.Get("/v1/rerank");
  }
  {
    Section("decision server");
    const Served served(Make({.decision = Decision()}));
    Common(served);
    served.Post("answer", "/v1/systemone", R"({"questions":{}})");
    served.Post("refused", "/v1/systemone", "{}");
    served.Post("broken", "/v1/systemone", R"({"questions":{},"fail":1})");
    served.Post("other model", "/v1/systemone", R"({"model":"x"})");
    served.Post("model is a number", "/v1/systemone", R"({"model":1})");
    served.Post("cut body", "/v1/systemone", "{");
  }
  {
    Section("image server");
    const Served served(Make({.image = Image()}));
    Common(served);
    for (const std::string_view prompt : {"a", "broken", "too large"})
      for (const std::string_view path :
           {"/v1/images/generations", "/sdapi/v1/txt2img"})
        served.Post(prompt, path,
                    R"({"prompt":")" + std::string(prompt) +
                        R"(","size":"512x512","seed":1})");
    served.Post("cut body", "/v1/images/generations", "{");
    served.Post("wrong content type", "/v1/images/generations", "{}",
                "Content-Type: text/plain\r\n");
    served.Post("no form", "/v1/images/edits", "{}");
    for (const std::string_view path :
         {"/sdapi/v1/loras", "/sdapi/v1/sd-models", "/sdapi/v1/samplers",
          "/sdapi/v1/options"})
      served.Get(path);
  }
  {
    Section("image requests");
    const Served served(
        Make({.image = ReportingImage({.edits = true,
                                       .transparent_background = true,
                                       .guidance = true,
                                       .image_to_image = true,
                                       .inpainting = true})}));
    const std::string red = Png({200, 1, 2, 255, 9, 8, 7, 0});
    const std::string blue = Png({1, 2, 200, 255, 255, 255, 255, 255});
    const auto generate = [&](std::string_view name, std::string_view body) {
      served.Post(name, "/v1/images/generations", body);
    };
    const auto edit = [&](std::string_view name,
                          const std::vector<Part>& parts) {
      served.Post(name, "/v1/images/edits", FormBody(parts),
                  "Content-Type: multipart/form-data; boundary=B\r\n");
    };
    generate("one image", R"({"prompt":"a","size":"64x64","seed":7})");
    generate("three images", R"({"prompt":"a","size":"64x64","seed":7,"n":3})");
    generate("the seeds start again",
             R"({"prompt":"a","size":"64x64","seed":9007199254740991,"n":2})");
    generate("a client's members",
             R"({"model":"image-alias","prompt":"a cube","n":2,"size":"64x64",)"
             R"("quality":"high","output_format":"png",)"
             R"("output_compression":80,"background":"opaque",)"
             R"("input_fidelity":"high","seed":1})");
    generate("every value",
             R"({"prompt":"report","negative_prompt":"blur","size":"96x64",)"
             R"("steps":12,"seed":5,"guidance_scale":2.5,)"
             R"("background":"transparent","response_format":"b64_json",)"
             R"("loras":[{"name":"oil","scale":0.5}]})");
    generate("the defaults", R"({"prompt":"report","seed":5})");
    generate("no adapters", R"({"prompt":"report","seed":5,"loras":[]})");
    for (const std::string_view member :
         {R"("n":0)", R"("n":11)", R"("size":"63x64")", R"("size":"big")",
          R"("steps":1)", R"("steps":101)", R"("seed":-1)",
          R"("seed":9007199254740992)", R"("model":"other")",
          R"("response_format":"url")", R"("output_format":"jpeg")",
          R"("stream":true)", R"("guidance_scale":101)",
          R"("loras":[{"name":"none","scale":1}])",
          R"("loras":[{"name":"oil","scale":11}])", R"("background":"green")"})
      generate(member, R"({"prompt":"a",)" + std::string(member) + "}");
    generate("no prompt", "{}");
    generate("not an object", "[]");
    generate("the provider refuses", R"({"prompt":"refused","seed":1})");
    served.Get("/v1/images/generations");
    edit("an edit", {{"prompt", "a"},
                     {"size", "64x64"},
                     {"seed", "3"},
                     {"image[]", red, "0.png"}});
    edit("two images of an edit", {{"prompt", "a"},
                                   {"size", "64x64"},
                                   {"seed", "3"},
                                   {"n", "2"},
                                   {"image", red, "0.png"}});
    edit("a client's edit", {{"model", "image-alias"},
                             {"prompt", "make it blue"},
                             {"n", "1"},
                             {"size", "64x64"},
                             {"quality", "high"},
                             {"output_format", "png"},
                             {"output_compression", "80"},
                             {"background", "opaque"},
                             {"input_fidelity", "high"},
                             {"seed", "1"},
                             {"image[]", red, "0.png"}});
    edit("two references", {{"prompt", "report"},
                            {"seed", "3"},
                            {"image[]", red, "0.png"},
                            {"image[]", blue, "1.png"}});
    edit("a start image", {{"prompt", "report"},
                           {"seed", "3"},
                           {"strength", "0.25"},
                           {"image[]", red, "0.png"},
                           {"image[]", blue, "1.png"}});
    edit("a mask", {{"prompt", "report"},
                    {"seed", "3"},
                    {"image", blue, "0.png"},
                    {"mask", red, "mask.png"}});
    edit("no image", {{"prompt", "a"}});
    edit("a broken image", {{"prompt", "a"}, {"image", "PNG?", "0.png"}});
    const auto sdapi = [&](std::string_view name, std::string_view route,
                           std::string_view body) {
      served.Post(name, "/sdapi/v1/" + std::string(route), body);
    };
    const std::string start = gufo::core::EncodeBase64(red);
    const std::string second = gufo::core::EncodeBase64(blue);
    sdapi("two images", "txt2img",
          R"({"prompt":"a \"b\"","negative_prompt":"blur","width":64,)"
          R"("height":64,"steps":12,"cfg_scale":2.3,"seed":5,"batch_size":2,)"
          R"("lora":[{"path":"ink/style.safetensors","multiplier":0.7}],)"
          R"("unknown":[1.50,{"z":null,"a":1e3}]})");
    served.Get("/sdapi/v1/loras");
    sdapi("the model's values", "txt2img",
          R"({"prompt":"a","width":64,"height":64,"seed":5})");
    served.Get("/sdapi/v1/loras");
    sdapi("every value", "txt2img",
          R"({"prompt":"report","negative_prompt":"blur","width":96,)"
          R"("height":64,"steps":12,"cfg_scale":2.3,"seed":5,)"
          R"("lora":[{"path":"soft.safetensors","multiplier":-1.5}]})");
    sdapi("a start image", "img2img",
          R"({"prompt":"a","width":64,"height":64,"seed":5,)"
          R"("denoising_strength":0.35,"init_images":[")" +
              start + R"("]})");
    for (const std::string_view invert : {"0", "1"})
      sdapi("a mask, inverted " + std::string(invert), "img2img",
            R"({"prompt":"report","seed":5,"init_images":[")" + second +
                R"("],"mask":"data:image/png;base64,)" + start +
                R"(","inpainting_mask_invert":)" + std::string(invert) + "}");
    sdapi("no start image", "img2img", R"({"prompt":"a"})");
    sdapi("not base64", "img2img", R"({"prompt":"a","init_images":["*"]})");
    sdapi("not an image", "img2img",
          R"({"prompt":"a","init_images":["AAAA"]})");
    sdapi("a URL", "img2img",
          R"({"prompt":"a","init_images":["http://localhost/a.png"]})");
    sdapi("an unknown adapter", "txt2img",
          R"({"prompt":"a","lora":[{"path":"ink","multiplier":1}]})");
    sdapi("the provider refuses", "txt2img", R"({"prompt":"refused"})");
    sdapi("cut body", "txt2img", "{");
    sdapi("this checkpoint", "options",
          R"({"sd_model_checkpoint":"image-alias"})");
    sdapi("another checkpoint", "options",
          R"({"sd_model_checkpoint":"other"})");
    sdapi("other options", "options", R"({"CLIP_stop_at_last_layers":2})");
    sdapi("cut body", "options", "{");
    sdapi("not an object", "options", "[]");
    for (const std::string_view route :
         {"txt2img", "schedulers", "upscalers", "latent-upscale-modes",
          "progress", "unknown", ""})
      served.Get("/sdapi/v1/" + std::string(route));
    for (const std::string_view route : {"loras", "progress", "unknown"})
      sdapi("the wrong method", route, "{}");
  }
  {
    Section("image model without edits");
    const Served served(Make({.image = ReportingImage({})}));
    served.Post("an edit", "/v1/images/edits", "{}");
    for (const std::string_view member :
         {R"("negative_prompt":"blur")", R"("guidance_scale":2)",
          R"("background":"transparent")"})
      served.Post(
          member, "/v1/images/generations",
          R"({"prompt":"a","size":"64x64",)" + std::string(member) + "}");
    served.Post("a start image", "/sdapi/v1/img2img",
                R"({"prompt":"a","denoising_strength":0.5,"init_images":[")" +
                    gufo::core::EncodeBase64(EncodePng(
                        {.width = 1, .height = 1, .rgba = {1, 2, 3, 255}})) +
                    R"("]})");
  }
  {
    Section("speech server");
    const Served served(Make({.tts = Tts()}));
    Common(served);
    served.Get("/v1/audio/voices");
    for (const std::string_view format :
         {R"("response_format":"wav")", R"("response_format":"pcm")",
          R"("response_format":"pcm","stream_format":"sse")"}) {
      served.Post(
          "answer", "/v1/audio/speech",
          R"({"model":"tts-test-with-a-long-name","input":"a","voice":"ryan",)" +
              std::string(format) + "}");
      const std::string broken =
          R"({"model":"tts-test-with-a-long-name","input":"broken","voice":"ryan",)" +
          std::string(format) + "}";
      if (format != R"("response_format":"pcm")") {
        served.Post("broken", "/v1/audio/speech", broken);
        continue;
      }
      // Raw audio has no place for an error, so the server cuts the reply.
      served.Cut("broken raw audio", "/v1/audio/speech", broken);
    }
    served.Post("cut body", "/v1/audio/speech", "{");
    served.Get("/v1/audio/speech/stream");
    const std::string close("\x88\x80\0\0\0\0", 6);
    served.Ask("handshake, then close",
               "GET /v1/audio/speech/stream HTTP/1.1\r\nHost: test\r\n"
               "Upgrade: websocket\r\nConnection: keep-alive, Upgrade\r\n"
               "Sec-WebSocket-Version: 13\r\n"
               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
               "Sec-WebSocket-Protocol: realtime, key\r\n\r\n" +
                   close);
    served.Get("/v1/audio/speech/stream",
               "Upgrade: websocket\r\nConnection: Upgrade\r\n"
               "Sec-WebSocket-Version: 8\r\n"
               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n");
  }
  {
    Section("transcription server");
    const Served served(Make({.asr = Asr()}));
    Common(served);
    // 0.1 s of 16 kHz silence.
    std::string wav("RIFF\xa4\x0c\0\0WAVEfmt \x10\0\0\0\1\0\1\0", 24);
    wav += std::string("\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0data\x80\x0c\0\0", 20);
    wav += std::string(3200, '\0');
    const auto form =
        [&](const std::vector<std::pair<std::string, std::string>>& fields) {
          std::string body;
          for (const auto& [name, value] : fields)
            body += "--B\r\nContent-Disposition: form-data; name=\"" + name +
                    (name == "file" ? "\"; filename=\"a.wav\"" : "\"") +
                    "\r\n\r\n" + value + "\r\n";
          return body + "--B--\r\n";
        };
    const auto post = [&](std::string_view name, const std::string& body) {
      served.Post(name, "/v1/audio/transcriptions", body,
                  "Content-Type: multipart/form-data; boundary=B\r\n");
    };
    for (const std::string format :
         {"json", "text", "verbose_json", "diarized_json", "srt"})
      post(format, form({{"file", wav}, {"response_format", format}}));
    post("stream", form({{"file", wav}, {"stream", "true"}}));
    post("diarized stream", form({{"file", wav},
                                  {"stream", "true"},
                                  {"response_format", "diarized_json"}}));
    post("broken", form({{"file", wav}, {"prompt", "broken"}}));
    post("broken stream",
         form({{"file", wav}, {"prompt", "broken"}, {"stream", "true"}}));
    post("no file", form({{"model", "asr-test-with-a-long-name"}}));
    post("not audio", form({{"file", "text"}}));
    post("a field twice", form({{"file", wav}, {"file", wav}}));
    post("cut form", "--B\r\nContent-Disposition: form-data; name=\"file\"");
    served.Post("no form", "/v1/audio/transcriptions", "{}");
    served.Get("/v1/realtime");
  }
  {
    Section("video server");
    const auto service = Video(base / "video");
    const Served served(Make({.video = service}));
    Common(served);
    const std::string id = "video_" + std::string(23, '0') + "1";
    served.Post(
        "create", "/v1/videos",
        R"({"model":"minimax-h3-dev","prompt":"x","size":"256x256","seconds":"1",)"
        R"("gufo":{"seed":7,"frames":22,"output_format":"ppm","selected_frame":4}})");
    for (int tries = 0; tries < 500; ++tries) {
      const auto found = service->Get(id);
      if (found.job && found.job->status == server::VideoJobStatus::kCompleted)
        break;
      if (tries == 499)
        throw std::runtime_error(
            "the video job did not finish:\n" +
            transcript.str().substr(transcript.str().rfind("--- ")));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    served.Get("/v1/videos/" + id);
    served.Get("/v1/videos/" + id + "/content");
    for (const std::string range :
         {"bytes=2-4", "bytes=-3", "bytes=8-99", "bytes=10-", "bytes=0-1,3-4",
          "BYTES=0-0", "items=0-1"})
      served.Get("/v1/videos/" + id + "/content", "Range: " + range + "\r\n");
    served.Post("cut body", "/v1/videos", "{");
    served.Ask("delete",
               "DELETE /v1/videos/" + id + " HTTP/1.1\r\nHost: test\r\n\r\n");
    served.Get("/v1/videos/" + id);
  }
  {
    Section("media server");
    const Served served(Make({.media = Media(base / "media")}));
    Common(served);
    const std::string headers =
        "Content-Type: application/json\r\nPrefer: wait\r\n"
        "X-Gufo-Job-ID: 0123456789abcdef01234567\r\n";
    served.Post("wait", "/v1/3d/generations", R"({"prompt":"chair"})", headers);
    served.Post("again", "/v1/3d/generations", R"({"prompt":"chair"})",
                headers);
    served.Post("broken", "/v1/3d/generations", R"({"prompt":"broken"})",
                "Content-Type: application/json\r\nPrefer: wait\r\n"
                "X-Gufo-Job-ID: 0123456789abcdef01234568\r\n");
    served.Post("bad id", "/v1/3d/generations", R"({"prompt":"chair"})",
                "Content-Type: application/json\r\nX-Gufo-Job-ID: 1\r\n");
    served.Post("cut body", "/v1/3d/generations", "{");
  }
}

// ---- The media routes ----

/// Posts requests with IDs it counts, and reads the jobs they made.
struct MediaClient {
  const Served& served;
  std::string path;
  int next{0};

  [[nodiscard]] std::string Id() const {
    const std::string digits = std::to_string(next);
    return std::string(24 - digits.size(), '0') + digits;
  }
  static std::string Json(std::string_view extra = {}) {
    return "Content-Type: application/json\r\n" + std::string(extra);
  }
  static std::string Form(std::string_view extra = {}) {
    return "Content-Type: multipart/form-data; boundary=B\r\n" +
           std::string(extra);
  }
  /// A request refused before it makes a job.
  void Refused(std::string_view name, std::string_view body) const {
    served.Post(name, path, body);
  }
  void RefusedForm(std::string_view name,
                   const std::vector<Part>& parts) const {
    served.Post(name, path, FormBody(parts), Form());
  }
  void Post(std::string_view name, std::string_view body, std::string headers,
            std::string_view prefer = "Prefer: wait\r\n") {
    ++next;
    headers += "X-Gufo-Job-ID: " + Id() + "\r\n" + std::string(prefer);
    served.Post(name, path, body, headers);
  }
  void Read(std::string_view prefix, std::string_view rest = {}) const {
    served.Get(path + '/' + std::string(prefix) + Id() + std::string(rest));
  }
  void Ask(std::string_view method, std::string_view target) const {
    served.Ask(std::string(method) + ' ' + std::string(target),
               std::string(method) + ' ' + std::string(target) +
                   " HTTP/1.1\r\nHost: test\r\nContent-Length: 0\r\n\r\n");
  }
};

void AudioReplies(const fs::path& base) {
  using experimental::MediaSupport;
  experimental::AudioGenerationCapabilities every;
  every.sound_effects = true;
  every.prompt = MediaSupport::kOptional;
  every.negative_prompt = MediaSupport::kOptional;
  every.lyrics = MediaSupport::kOptional;
  every.tempo_key_meter = MediaSupport::kOptional;
  every.language = MediaSupport::kOptional;
  every.reference_audio = MediaSupport::kOptional;
  every.video = MediaSupport::kOptional;
  every.image = MediaSupport::kOptional;
  every.score = MediaSupport::kOptional;
  every.score_formats = {"abc", "midi"};
  every.score_output = true;
  every.plan_only = true;
  every.guidance = true;
  every.steps = true;
  every.duration = experimental::AudioDurationControl::kExact;
  every.max_seconds = 30.0;
  every.request_options = EveryOption();
  const auto gate = std::make_shared<Gate>();
  {
    Section("media audio");
    const Served served(Make(
        {.media = MediaOf(std::make_unique<ReportingAudioRunner>(every, gate),
                          base / "audio")}));
    Common(served);
    MediaClient music{.served = served, .path = "/v1/audio/music"};
    music.Post(
        "every field",
        R"({"model":"media-alias","prompt":"song \u00e9",)"
        R"("negative_prompt":"noise","lyrics":"la\nla","language":"en",)"
        R"("bpm":120.5,"key":"C major","beats_per_bar":3,"duration":1.5,)"
        R"("seed":9007199254740991,"steps":12,"guidance":2.5,)"
        R"("score":"X:1","plan_only":false,"response_format":"wav",)"
        R"("gufo":{"flag":true,"count":3,"ratio":0.25,"text":"t"}})",
        MediaClient::Json());
    music.Read("audio_");
    music.Read("audio_", "/score");
    music.Read("audio_", "/content");
    music.Read("audio_", "/other");
    music.Read("audio_", "/");
    music.Read("audio_", "/content/");
    music.Read("audio_", "?a=b");
    music.Ask("POST", "/v1/audio/music/audio_" + music.Id());
    music.Ask("PUT", "/v1/audio/music/audio_" + music.Id() + "/content");
    music.Ask("HEAD", "/v1/audio/music/audio_" + music.Id());
    music.Ask("GET", "/v1/audio/sound-effects/audio_" + music.Id());
    music.Ask("GET", "/v1/audio/music/");
    music.Ask("GET", "/v1/audio/music");
    music.Ask("DELETE", "/v1/audio/music/audio_" + music.Id());
    music.Read("audio_");
    music.Ask("DELETE", "/v1/audio/music/audio_" + music.Id());
    music.Post("defaults", R"({"duration":1,"prompt":null})",
               MediaClient::Json());
    music.Read("audio_", "/score");
    music.Post("floats", R"({"duration":1,"response_format":"wav_float"})",
               MediaClient::Json());
    music.Post("a plan", R"({"prompt":"p","duration":1,"plan_only":true})",
               MediaClient::Json());
    music.Read("audio_");
    music.Read("audio_", "/content");
    music.Read("audio_", "/score");
    music.Post(
        "a form",
        FormBody({{"prompt", "form"},
                  {"duration", "2"},
                  {"seed", "5"},
                  {"plan_only", "true"},
                  {"score", "X:2"},
                  {"score_format", "midi"},
                  {"gufo", R"({"ratio":1})", "options.json"},
                  {"reference_audio", FakeWav(), "a.wav"},
                  {"image", Png({1, 2, 3, 255, 4, 5, 6, 128}), "a.png"}}),
        MediaClient::Form());
    music.Read("audio_", "/score");
    const std::string wav_url = "data:audio/wav;base64," + Base64(FakeWav());
    music.Post("audio as a URL",
               R"({"duration":1,"reference_audio":")" + wav_url + "\"}",
               MediaClient::Json());
    music.Read("audio_", "/score");
    music.Post("a job that fails", R"({"prompt":"broken","duration":1})",
               MediaClient::Json());
    music.Read("audio_");
    music.Read("audio_", "/content");
    music.Post("a job that throws", R"({"prompt":"throws","duration":1})",
               MediaClient::Json());
    music.Read("audio_");
    for (const std::string_view prefer :
         {"wait=10", "WAIT", "respond-async, wait=20", "wait=0; wait",
          "wait=x, wait", "wait=99999999999999999999"})
      music.Post("Prefer " + std::string(prefer), R"({"duration":1})",
                 MediaClient::Json(),
                 "Prefer: " + std::string(prefer) + "\r\n");

    MediaClient sound{
        .served = served, .path = "/v1/audio/sound-effects", .next = 100};
    const std::string video = FakeVideo(2, 1, "10", true, {10, 20, 30});
    sound.Post("for a video",
               FormBody({{"prompt", "steps"}, {"video", video, "a.mp4"}}),
               MediaClient::Form());
    sound.Read("audio_");
    sound.Read("audio_", "/score");
    sound.Post(
        "in the video",
        FormBody({{"video", video, "a.mp4"}, {"response_format", "mp4"}}),
        MediaClient::Form());
    sound.Read("audio_");
    sound.Post("not a video", FormBody({{"video", "bytes", "a.mp4"}}),
               MediaClient::Form());
    sound.Read("audio_");
    sound.Refused("lyrics", R"({"lyrics":"la","duration":1})");
    sound.Refused("unknown video_id",
                  R"({"video_id":"video_000000000000000000000001"})");
    sound.Refused("video_id of audio",
                  R"({"video_id":"audio_000000000000000000000100"})");

    for (
        const std::string_view body :
        {R"({"duration":1,"size":"a"})",
         R"({"duration":1,"model":"other"})",
         R"({"duration":1,"model":3})",
         R"({"duration":1,"prompt":5})",
         R"({"duration":1,"bpm":"fast"})",
         R"({"duration":1,"bpm":"12x"})",
         R"({"duration":1,"bpm":""})",
         R"({"duration":1,"bpm":true})",
         R"({"duration":1,"bpm":"inf"})",
         R"({"duration":1,"bpm":-3})",
         R"({"duration":1,"bpm":-3,"key":"C","beats_per_bar":4})",
         R"({"duration":1,"bpm":90,"key":"C","beats_per_bar":0})",
         R"({"duration":1,"bpm":90,"key":"C","beats_per_bar":65})",
         R"({"duration":1,"bpm":90,"key":"C","beats_per_bar":3.5})",
         R"({"duration":1,"beats_per_bar":0})",
         R"({"duration":1,"beats_per_bar":65})",
         R"({"duration":1,"beats_per_bar":3.5})",
         R"({"duration":0})",
         R"({"duration":31})",
         R"({"prompt":"a"})",
         R"({"duration":1,"score_format":"abc"})",
         R"({"duration":1,"score":"X","score_format":"pdf"})",
         R"({"duration":1,"plan_only":"yes"})",
         R"({"duration":1,"seed":-1})",
         R"({"duration":1,"seed":1.5})",
         R"({"duration":1,"seed":1e16})",
         R"({"duration":1,"steps":0})",
         R"({"duration":1,"steps":100000})",
         R"({"duration":1,"response_format":"mp3"})",
         R"({"duration":1,"response_format":"mp4"})",
         R"({"duration":1,"reference_audio":"http://a/b.wav"})",
         R"({"duration":1,"reference_audio":"data:audio/wav;base64,!"})",
         R"({"duration":1,"reference_audio":"data:audio/wav;base64,AAAA"})",
         R"({"duration":1,"reference_audio":"data:audio/wav;base64,"})",
         R"({"duration":1,"image":"data:image/png;base64,AAAA"})",
         R"({"duration":1,"gufo":[]})",
         R"({"duration":1,"gufo":null,"x":1})",
         R"({"duration":1,"gufo":{"other":1}})",
         R"({"duration":1,"gufo":{"flag":1}})",
         R"({"duration":1,"gufo":{"count":1.5}})",
         R"({"duration":1,"gufo":{"count":"1"}})",
         R"({"duration":1,"gufo":{"ratio":"1"}})",
         R"({"duration":1,"gufo":{"text":1}})",
         R"({"duration":1,"prompt":"refused"})",
         R"({"duration":1,"prompt":"refused silently"})",
         "[]",
         "",
         "{",
         R"({"duration":1,"video":"data:video/mp4;base64,AAAA","video_id":"a"})"})
      music.Refused(body, body);
    music.RefusedForm("a repeated field", {{"prompt", "a"}, {"prompt", "b"}});
    music.RefusedForm("a prompt as a file", {{"prompt", "a", "a.txt"}});
    music.RefusedForm("a number as a file", {{"duration", "1", "a.txt"}});
    music.RefusedForm("a flag as a file",
                      {{"duration", "1"}, {"plan_only", "true", "a.txt"}});
    music.RefusedForm("an unknown file",
                      {{"duration", "1"}, {"other", "b", "a.txt"}});
    music.RefusedForm("an empty file",
                      {{"duration", "1"}, {"image", "", "a.png"}});
    music.RefusedForm("options that are not JSON",
                      {{"duration", "1"}, {"gufo", "{"}});
    served.Post("a cut form", music.path, "--B\r\n", MediaClient::Form());
    served.Post("a form without a boundary", music.path, "--B--\r\n",
                "Content-Type: multipart/form-data\r\n");
    served.Post("text", music.path, "a", "Content-Type: text/plain\r\n");
    served.Post("no content type", music.path, "{}", "");
    served.Post("JSON in capitals", music.path, "{}",
                "Content-Type: Application/JSON\r\n");
    for (const std::string_view id :
         {"0123456789ABCDEF01234567", "0123456789abcdef0123456",
          "0123456789abcdef0123456g"})
      served.Post(
          "job ID " + std::string(id), music.path, R"({"duration":1})",
          MediaClient::Json("X-Gufo-Job-ID: " + std::string(id) + "\r\n"));
    for (const std::string_view path :
         {"/v1/images/upscale", "/v1/videos/upscale", "/v1/videos/interpolate",
          "/v1/3d/generations"})
      served.Post("another model", path, "{}");
    music.Post("a negative guidance", R"({"duration":1,"guidance":-1})",
               MediaClient::Json());
    // The server picks the ID when the client gives none.
    transcript << "--- a job ID of the server\n"
               << Visible(Stable(Replace(
                      served.Raw("POST /v1/audio/music HTTP/1.1\r\nHost: "
                                 "test\r\nContent-Type: application/json\r\n"
                                 "Content-Length: 14\r\n\r\n{\"duration\":1}"),
                      "audio_[0-9a-f]{24}", "audio_<id>")));
  }
  {
    Section("media jobs that wait");
    const auto media =
        MediaOf(std::make_unique<ReportingAudioRunner>(every, gate),
                base / "waiting", 1);
    const Served served(Make({.media = media}));
    MediaClient music{.served = served, .path = "/v1/audio/music"};
    const std::string body = R"({"prompt":"a","duration":1})";
    gate->Close();
    music.Post("the first", body, MediaClient::Json(), {});
    gate->WaitEntered();
    music.Read("audio_");
    music.Read("audio_", "/content");
    music.Read("audio_", "/score");
    music.next = 0;
    music.Post("the same ID", body, MediaClient::Json(), {});
    music.Post("waits in the queue", body, MediaClient::Json(),
               "Prefer: wait=0\r\n");
    music.Read("audio_");
    music.Post("a full queue", body, MediaClient::Json());
    served.Get("/ready");
    served.Get("/health");
    music.next = 2;
    music.Ask("DELETE", "/v1/audio/music/audio_" + music.Id());
    music.Read("audio_");
    // Deleting a job answers the request that waits for it.
    std::string answer;
    {
      const std::jthread waiting([&] {
        answer = served.Raw(
            "POST /v1/audio/music HTTP/1.1\r\nHost: test\r\nContent-Type: "
            "application/json\r\nPrefer: wait\r\nX-Gufo-Job-ID: "
            "000000000000000000000004\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
      });
      const std::string job = "audio_000000000000000000000004";
      // Not over HTTP, which would count request IDs. The first job still
      // runs, so this one is the only one that waits.
      while (media->job_counts().queued == 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      music.Ask("DELETE", "/v1/audio/music/" + job);
    }
    transcript << "--- the job was deleted while a request waited\n"
               << Visible(Stable(answer));
    music.next = 1;
    music.Ask("DELETE", "/v1/audio/music/audio_" + music.Id());
    music.Read("audio_");
    gate->Open();
    music.next = 4;
    music.Post("after them", body, MediaClient::Json());
  }
  {
    Section("media audio that needs only a prompt");
    experimental::AudioGenerationCapabilities plain;
    plain.seed = false;
    plain.duration = experimental::AudioDurationControl::kNone;
    const Served served(Make(
        {.media = MediaOf(std::make_unique<ReportingAudioRunner>(plain, gate),
                          base / "plain-audio")}));
    Common(served);
    MediaClient music{.served = served, .path = "/v1/audio/music"};
    music.Post("a prompt", R"({"prompt":"a"})", MediaClient::Json());
    music.Read("audio_");
    music.Read("audio_", "/score");
    const std::string png = Base64(Png({1, 2, 3, 255, 4, 5, 6, 128}));
    for (const std::string& body :
         {std::string("{}"), std::string(R"({"prompt":""})"),
          std::string(R"({"prompt":"a","negative_prompt":"b"})"),
          std::string(R"({"prompt":"a","lyrics":"b"})"),
          std::string(R"({"prompt":"a","language":"b"})"),
          std::string(R"({"prompt":"a","bpm":90})"),
          std::string(R"({"prompt":"a","key":"C"})"),
          std::string(R"({"prompt":"a","beats_per_bar":4})"),
          std::string(R"({"prompt":"a","duration":1})"),
          std::string(R"({"prompt":"a","seed":1})"),
          std::string(R"({"prompt":"a","steps":1})"),
          std::string(R"({"prompt":"a","guidance":1})"),
          std::string(R"({"prompt":"a","score":"X"})"),
          std::string(R"({"prompt":"a","plan_only":true})"),
          std::string(R"({"prompt":"a","gufo":{"flag":true}})"),
          std::string(R"({"prompt":"a","video":"data:video/mp4;base64,AAAA"})"),
          R"({"prompt":"a","reference_audio":"data:audio/wav;base64,)" +
              Base64(FakeWav()) + "\"}",
          R"({"prompt":"a","image":"data:image/png;base64,)" + png + "\"}"})
      music.Refused(body.substr(0, 60), body);
    served.Post("sound effects", "/v1/audio/sound-effects",
                R"({"prompt":"a"})");
  }
}

void FrameReplies(const fs::path& base) {
  const std::string png = Png({10, 2, 3, 255, 4, 5, 6, 128});
  const std::string png_url = "data:image/png;base64," + Base64(png);
  const std::string video = FakeVideo(2, 1, "10", true, {10, 20, 30});
  {
    Section("media frames");
    const Served served(
        Make({.media = MediaOf(std::make_unique<ReportingFrameRunner>(true),
                               base / "frames")}));
    Common(served);
    const MediaClient image{.served = served, .path = "/v1/images/upscale"};
    image.Refused("an image", R"({"image":")" + png_url + "\"}");
    image.Refused("four times", R"({"model":"media-alias","scale":4,)"
                                R"("response_format":"b64_json","image":")" +
                                    png_url + "\"}");
    image.RefusedForm("a form", {{"image", png, "a.png"}, {"scale", "2"}});
    image.Refused("options",
                  R"({"gufo":{"flag":true,"count":-2,"ratio":1e3,"text":""},)"
                  R"("image":")" +
                      png_url + "\"}");
    for (const std::string_view body :
         {"{}", R"({"image":""})", R"({"image":7})", R"({"scale":3})",
          R"({"scale":"2x"})", R"({"response_format":"url"})",
          R"({"prompt":"a"})", R"({"model":"other"})",
          R"({"image":"data:image/png;base64,AAAA"})"})
      image.Refused(body, body);
    image.RefusedForm("too large",
                      {{"image",
                        [] {
                          const auto wide = EncodePng(
                              {.width = 5,
                               .height = 1,
                               .rgba = std::vector<std::uint8_t>(20, 9)});
                          return std::string(wide.begin(), wide.end());
                        }(),
                        "a.png"}});
    image.Ask("GET", "/v1/images/upscale");
    image.Ask("GET", "/v1/images/upscale/a");

    MediaClient upscale{.served = served, .path = "/v1/videos/upscale"};
    upscale.Post("a video", FormBody({{"video", video, "a.mp4"}}),
                 MediaClient::Form());
    upscale.Read("video_");
    upscale.Read("video_", "/content");
    upscale.Read("video_", "/score");
    upscale.Post("the result again, four times",
                 R"({"video_id":"video_000000000000000000000001","scale":4})",
                 MediaClient::Json());
    upscale.Read("video_");
    upscale.Post("a video as a URL",
                 R"({"video":"data:video/mp4;base64,)" + Base64(video) + "\"}",
                 MediaClient::Json());
    upscale.Post("options",
                 FormBody({{"video", video, "a.mp4"},
                           {"gufo", R"({"flag":true,"text":"a"})"}}),
                 MediaClient::Form());
    upscale.Read("video_");
    upscale.Post("not a video", FormBody({{"video", "bytes", "a.mp4"}}),
                 MediaClient::Form());
    upscale.Post(
        "frames too large",
        FormBody({{"video", FakeVideo(5, 1, "10", false, {1}), "a.mp4"}}),
        MediaClient::Form());
    for (const std::string_view body :
         {"{}", R"({"video_id":"x"})",
          R"({"video_id":"video_000000000000000000000009"})",
          R"({"video_id":"../a"})", R"({"video_id":3})", R"({"scale":8})",
          R"({"fps":3})",
          R"({"video":"data:video/mp4;base64,AAAA","video_id":"a"})"})
      upscale.Refused(body, body);

    MediaClient between{
        .served = served, .path = "/v1/videos/interpolate", .next = 20};
    between.Post("twice the frames",
                 FormBody({{"video", video, "a.mp4"}, {"multiplier", "2"}}),
                 MediaClient::Form());
    between.Read("video_");
    between.Read("video_", "/content");
    between.Post("15 frames per second",
                 FormBody({{"video", video, "a.mp4"}, {"fps", "15"}}),
                 MediaClient::Form());
    between.Read("video_");
    // A finished job shows the frame rate of its result, a failed one the
    // rate the client asked for.
    between.Post("a failed job",
                 FormBody({{"video", video, "a.mp4"},
                           {"fps", "15"},
                           {"gufo", R"({"flag":true})"}}),
                 MediaClient::Form());
    between.Read("video_");
    between.Ask("GET", "/v1/videos/upscale/video_" + between.Id());
    between.Ask("DELETE", "/v1/videos/interpolate/video_" + between.Id());
    for (const std::string_view body :
         {"{}", R"({"fps":0})", R"({"fps":241})", R"({"fps":30})",
          R"({"multiplier":1})", R"({"multiplier":17})",
          R"({"fps":30,"multiplier":2})", R"({"scale":2})"})
      between.Refused(body, body);
    served.Get("/v1/videos/video_000000000000000000000001");
    served.Post("audio", "/v1/audio/music", "{}");
  }
  {
    Section("media frames without a factor");
    const Served served(
        Make({.media = MediaOf(std::make_unique<ReportingFrameRunner>(false),
                               base / "no-frames")}));
    Common(served);
    served.Post("image", "/v1/images/upscale", R"({"image":""})");
    served.Post("video", "/v1/videos/upscale", "{}");
    served.Post("frames", "/v1/videos/interpolate", R"({"fps":2})");
  }
}

void ObjectReplies(const fs::path& base) {
  Section("media objects");
  const std::string png = Png({1, 2, 3, 255, 4, 5, 6, 128});
  const std::string image =
      R"("image":"data:image/png;base64,)" + Base64(png) + '"';
  const Served served(
      Make({.media = MediaOf(std::make_unique<ReportingObjectRunner>(),
                             base / "objects")}));
  Common(served);
  MediaClient objects{.served = served, .path = "/v1/3d/generations"};
  objects.Post("every field",
               R"({"model":"media-test","prompt":"chair","seed":4,"steps":5,)"
               R"("guidance":1.5,"response_format":"obj",)"
               R"("gufo":{"count":-1,"text":"\u00e9"},)" +
                   image + '}',
               MediaClient::Json());
  objects.Read("object_");
  objects.Read("object_", "/content");
  objects.Post("a form", FormBody({{"image", png, "a.png"}}),
               MediaClient::Form());
  objects.Read("object_");
  for (const std::string& fields :
       {std::string(), std::string(R"("prompt":"refused",)"),
        std::string(R"("response_format":"stl",)"),
        std::string(R"("seed":18446744073709551615,)"),
        std::string(R"("steps":-1,)"), std::string(R"("lyrics":"a",)")})
    objects.Refused(fields.empty() ? "no image" : fields,
                    fields.empty() ? "{}" : '{' + fields + image + '}');
}

// ---- Requests the transport refuses or reads in an unusual form ----

/// A finished job "music" of the store with one file "content".
void PutJob(server::MediaService& service, std::string_view id,
            std::string media_type) {
  const auto made = service.store().Create(
      "audio", "music", "media-test", {}, {},
      [media_type](server::MediaJobContext& context, std::string*) {
        std::ofstream(context.directory() / "content", std::ios::binary)
            << "FAKEVID 2 1 10 0\n12345678";
        context.Publish("content", media_type);
        return true;
      },
      std::string(id));
  if (made.result != server::MediaJobResult::kOk)
    throw std::runtime_error(made.error);
  while (service.job_counts().queued + service.job_counts().running > 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

/// Cases that need a certain state of the server.
void StateReplies(const fs::path& base) {
  using experimental::MediaSupport;
  const std::string song = R"({"prompt":"a","duration":1})";
  const auto png = [](int width, int height, std::uint8_t value) {
    const auto bytes =
        EncodePng({.width = width,
                   .height = height,
                   .rgba = std::vector<std::uint8_t>(
                       static_cast<std::size_t>(width) * height * 4, value)});
    return std::string(bytes.begin(), bytes.end());
  };
  {
    Section("media jobs in the store");
    experimental::AudioGenerationCapabilities able;
    able.prompt = MediaSupport::kOptional;
    able.video = MediaSupport::kOptional;
    able.score_output = true;
    able.plan_only = true;
    able.duration = experimental::AudioDurationControl::kExact;
    able.max_seconds = 30.0;
    const auto gate = std::make_shared<Gate>();
    const auto media = MediaOf(
        std::make_unique<ReportingAudioRunner>(able, gate), base / "store");
    const Served served(Make({.media = media}));
    MediaClient music{.served = served, .path = "/v1/audio/music"};
    // A job made by mistake would wait at the gate and be counted.
    gate->Close();
    served.Post("a bad job ID", music.path, song,
                MediaClient::Json("X-Gufo-Job-ID: 1\r\n"));
    served.Get("/health");
    transcript << "job directories:";
    for (const auto& entry : fs::directory_iterator(base / "store"))
      if (entry.is_directory())
        transcript << ' ' << entry.path().filename().string();
    transcript << '\n';
    gate->Open();

    music.Post("a song", song, MediaClient::Json());
    const std::string id = "audio_" + music.Id();
    music.Refused("the video_id of a song",
                  R"({"duration":1,"video_id":")" + id + "\"}");
    PutJob(*media, "video", "video/mp4");
    music.Refused("the video_id of a video",
                  R"({"duration":1,"response_format":"mp4",)"
                  R"("video_id":"audio_video","plan_only":true})");
    music.RefusedForm("a plan in a video",
                      {{"video", FakeVideo(2, 1, "10", true, {1}), "a.mp4"},
                       {"response_format", "mp4"},
                       {"plan_only", "true"}});
    fs::remove(base / "store" / id / "content");
    music.Read("audio_", "/content");
    music.Read("audio_");
  }
  {
    Section("a video_id for a model without video");
    experimental::AudioGenerationCapabilities plain;
    plain.prompt = MediaSupport::kOptional;
    const auto media = MediaOf(
        std::make_unique<ReportingAudioRunner>(plain, std::make_shared<Gate>()),
        base / "no-video");
    const Served served(Make({.media = media}));
    PutJob(*media, "video", "video/mp4");
    const MediaClient music{.served = served, .path = "/v1/audio/music"};
    music.Refused("video_id", R"({"prompt":"a","video_id":"audio_video"})");
  }
  {
    Section("limits of an upscaled image");
    const Served served(
        Make({.media = MediaOf(std::make_unique<ReportingFrameRunner>(true),
                               base / "limits")}));
    const MediaClient image{.served = served, .path = "/v1/images/upscale"};
    image.RefusedForm("the largest size", {{"image", png(4, 3, 9), "a.png"}});
    image.RefusedForm("one row more", {{"image", png(4, 4, 9), "a.png"}});
  }
  {
    Section("an upscaled image over 32 megapixels");
    const Served served(Make(
        {.media = MediaOf(std::make_unique<ReportingFrameRunner>(true, false),
                          base / "megapixels")}));
    const MediaClient image{.served = served, .path = "/v1/images/upscale"};
    // 32 Mi pixels are 2048x1024 four times as wide and high.
    image.RefusedForm("one column more",
                      {{"image", png(2049, 1024, 9), "a.png"}, {"scale", "4"}});
  }
  {
    Section("the device is lost during a media request");
    const Served served(
        Make({.media = MediaOf(std::make_unique<ReportingFrameRunner>(true),
                               base / "lost")}));
    const MediaClient image{.served = served, .path = "/v1/images/upscale"};
    image.RefusedForm("the loss", {{"image", png(1, 1, 66), "a.png"}});
  }
  {
    Section("sdapi while an image runs");
    const auto gate = std::make_shared<Gate>();
    const Served served(Make({.image = ReportingImage({}, gate)}));
    served.Post("no checkpoint", "/sdapi/v1/options",
                R"({"sd_model_checkpoint":null})");
    gate->Close();
    std::string answer;
    {
      const std::string body = R"({"prompt":"a","seed":1})";
      const std::jthread running([&] {
        answer = served.Raw(
            "POST /sdapi/v1/txt2img HTTP/1.1\r\nHost: test\r\nContent-Type: "
            "application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
      });
      gate->WaitEntered();
      served.Get("/sdapi/v1/progress");
      gate->Open();
    }
    transcript << "--- the image\n" << Visible(Stable(answer));
    served.Get("/sdapi/v1/progress");
  }
}

/// Repeats what it was asked, and gives the result that `prompt` names.
bool Hear(const ext::TranscriptionRequest& request,
          const ext::CancellationCheck&, ext::TranscriptionResult* result,
          std::string* error) {
  const std::string_view prompt = request.context;
  result->language = "English";
  result->audio_samples = 16000;
  result->chunks = 1;
  const auto native = ext::TranscriptionTimestampSource::kNative;
  if (prompt == "speakers" || prompt == "one speaker") {
    result->text = "one two three";
    result->segment_timestamp_source = native;
    result->segments = {{0.0, 0.25, "one", "A"}, {0.25, 0.5, "two", "B"}};
    if (prompt == "speakers") {
      result->segments.push_back({0.5, 0.6, "", "B"});
      result->segments.push_back({0.6, 1.0, "three", std::nullopt});
    }
  } else if (prompt == "words" || prompt == "unaligned words") {
    result->text = "one two";
    result->segment_timestamp_source = native;
    result->word_timestamp_source =
        ext::TranscriptionTimestampSource::kForcedAlignment;
    result->segments = {{0.0, 1.0, "", "A"}};
    result->words = {{0.0, 0.5, "one", "A"}, {0.5, 1.0, "two", "A"}};
    if (prompt == "unaligned words") {
      result->alignment_status = "partial";
      result->unaligned_words = 1;
    }
  } else if (prompt == "a late word") {
    result->text = "one";
    result->word_timestamp_source = native;
    result->words = {{0.0, 9.0, "one", std::nullopt}};
  } else if (prompt == "no sample rate") {
    result->text = "one";
    result->sample_rate = 0;
  } else if (prompt == "broken text") {
    result->text = "a\xff\"b\n";
  } else if (prompt == "nothing") {
    result->text = "";
  } else if (prompt == "a changed start") {
    if (request.on_text)
      (void)request.on_text("one");
    result->text = "two";
  } else if (prompt == "bad audio" || prompt == "a bad request") {
    (prompt == "bad audio" ? result->invalid_audio : result->invalid_request) =
        true;
    *error = prompt;
    return false;
  } else if (prompt == "throws") {
    throw std::runtime_error("the model threw");
  } else {
    result->generated_token_count = 7;
    result->text = "context=" + request.context +
                   " language=" + request.language.value_or("none") +
                   " tokens=" + std::to_string(request.max_new_tokens) +
                   " samples=" + std::to_string(request.pcm16k.size()) +
                   " wav=" + std::to_string(request.wav.size());
  }
  return true;
}

/// Refuses with what it was asked, or gives the audio that the text names.
bool Say(const ext::SynthesisRequest& request, const ext::CancellationCheck&,
         ext::SynthesisResult* result, std::string* error) {
  result->sample_rate = 24000;
  result->code_groups = 2;
  result->codes = {1, 2, 3, 4};
  if (request.text == "throws")
    throw std::runtime_error("the model threw");
  if (request.text == "loud") {
    result->samples = {-2.0F, 2.0F, 0.25F};
  } else if (request.text == "not a number") {
    result->samples = {0.0F, std::numeric_limits<float>::quiet_NaN()};
  } else if (request.text == "no sample rate") {
    result->samples = {0.0F};
    result->sample_rate = 0;
  } else if (request.text != "nothing") {
    const auto& sampling = request.sampling;
    std::ostringstream asked;
    asked << "speaker=" << request.speaker << " language=" << request.language
          << " instruct=" << request.instruct
          << " reference=" << request.reference_audio.samples.size() << '@'
          << request.reference_audio.sample_rate << 'x'
          << request.reference_audio.channels << ' ' << request.reference_text
          << " embedding=" << request.speaker_embedding_only
          << " tokens=" << request.max_new_tokens
          << " sample=" << sampling.sample << " seed=" << sampling.seed
          << " top_k=" << sampling.top_k
          << " temperature=" << sampling.temperature
          << " top_p=" << sampling.top_p
          << " predictor=" << sampling.predictor_sample << ','
          << sampling.predictor_top_k << ',' << sampling.predictor_temperature
          << ',' << sampling.predictor_top_p
          << " repetition=" << sampling.repetition_penalty;
    *error = asked.str();
    return false;
  }
  result->sample_count = result->samples.size();
  if (request.on_audio && !request.on_audio(result->samples))
    return false;
  return true;
}

void AudioOptionReplies() {
  {
    Section("every transcription option");
    const Served served(
        Make({.asr = std::make_shared<server::AsrService>(
                  server::AsrServiceOptions{.model_root = {},
                                            .projector_path = {},
                                            .provider_options = {},
                                            .validate_model = false,
                                            .model_id = "asr-test",
                                            .model_aliases = {"asr-alias"},
                                            .runner = Hear,
                                            .live = {},
                                            .voice = {}})}));
    std::string wav("RIFF\xa4\x0c\0\0WAVEfmt \x10\0\0\0\1\0\1\0", 24);
    wav += std::string("\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0data\x80\x0c\0\0", 20);
    wav += std::string(3200, '\0');
    using Fields = std::vector<std::pair<std::string, std::string>>;
    const auto post = [&](std::string_view name, const Fields& fields,
                          bool file = true) {
      std::string body;
      const auto add = [&](const std::string& head, const std::string& value) {
        body += "--B\r\nContent-Disposition: form-data; name=\"" + head +
                "\"\r\n\r\n" + value + "\r\n";
      };
      if (file)
        add("file\"; filename=\"a.wav", wav);
      for (const auto& [key, value] : fields)
        add(key, value);
      body += "--B--\r\n";
      const std::string_view type =
          "Content-Type: multipart/form-data; boundary=B\r\n";
      if (name.starts_with("throws, a stream"))
        served.Cut(name, "/v1/audio/transcriptions", body, type);
      else
        served.Post(name, "/v1/audio/transcriptions", body, type);
    };
    post("all options", {{"model", "asr-alias"},
                         {"language", "it"},
                         {"prompt", "names"},
                         {"temperature", "0.0"},
                         {"max_tokens", "9"},
                         {"stream", "false"},
                         {"unknown", "x"}});
    post("empty options", {{"language", ""}, {"prompt", ""}});
    post("an empty file", {{"file", ""}}, false);
    for (const auto& [key, value] :
         Fields{{"model", "other"},
                {"model", ""},
                {"response_format", ""},
                {"temperature", "0.5"},
                {"temperature", "-0"},
                {"temperature", "nan"},
                {"temperature", "0x"},
                {"temperature", ""},
                {"max_tokens", "0"},
                {"max_tokens", "-1"},
                {"max_tokens", "1.0"},
                {"max_tokens", "99999999999999999999999"},
                {"stream", "yes"},
                {"stream", ""},
                {"include[]", "logprobs"},
                {"timestamp_granularities[]", "word"},
                {"timestamp_granularities[]", "letter"}})
      post(key + " '" + value + "'", {{key, value}});
    for (const std::string field : {"language", "prompt"}) {
      post("the longest " + field,
           {{field, std::string(16384, 'a')}, {"response_format", "srt"}});
      post("a longer " + field, {{field, std::string(16385, 'a')}});
    }
    for (const std::string format : {"text", "verbose_json", "srt"})
      post("a stream of " + format,
           {{"stream", "true"}, {"response_format", format}});
    Fields many;
    for (int i = 0; i < 11; ++i)
      many.emplace_back("field" + std::to_string(i), "x");
    post("twelve fields", many);
    many.emplace_back("field11", "x");
    post("thirteen fields", many);
    post("a repeated prompt", {{"prompt", "a"}, {"prompt", "b"}});
    for (const std::string prompt :
         {"speakers", "one speaker", "words", "unaligned words", "a late word",
          "no sample rate", "broken text", "nothing", "a changed start",
          "bad audio", "a bad request", "throws"}) {
      for (const std::string format :
           {"json", "text", "verbose_json", "diarized_json"})
        post(prompt + ", " + format,
             {{"prompt", prompt}, {"response_format", format}});
      for (const std::string format : {"json", "diarized_json"})
        post(prompt + ", a stream of " + format, {{"prompt", prompt},
                                                  {"response_format", format},
                                                  {"stream", "true"}});
    }
    for (const Fields& rows : {Fields{{"timestamp_granularities[]", "word"}},
                               Fields{{"timestamp_granularities[]", "segment"}},
                               Fields{{"timestamp_granularities[]", "segment"},
                                      {"timestamp_granularities[]", "word"}}}) {
      Fields fields = rows;
      fields.emplace_back("prompt", "words");
      fields.emplace_back("response_format", "verbose_json");
      post("timestamps of " + std::to_string(rows.size()) + ' ' +
               rows.front().second,
           fields);
    }
    served.Ask("another method",
               "PUT /v1/audio/transcriptions HTTP/1.1\r\nHost: test\r\n\r\n");
  }
  {
    Section("every speech option");
    server::TtsServiceOptions options{
        .model_root = {},
        .projector_path = {},
        .provider_options = {},
        .validate_model = false,
        .conditioning = std::nullopt,
        .model_id = "tts-test",
        .model_aliases = {"tts-alias"},
        .voices = {"ryan"},
        .voice_presets = {{"narrator",
                           {.reference_audio = {24000, 1, {0.1F, 0.2F}},
                            .reference_text = "Ciao.",
                            .language = "italian"}},
                          {"plain",
                           {.reference_audio = {16000, 1, {0.3F}},
                            .speaker_embedding_only = true}}},
        .runner = Say};
    options.variant = ext::TtsVariant::kBase;
    const Served served(
        Make({.tts = std::make_shared<server::TtsService>(options)}));
    served.Get("/v1/audio/voices");
    const auto post = [&](std::string_view members) {
      served.Post(members, "/v1/audio/speech",
                  R"({"model":"tts-test",)" + std::string(members) + "}");
    };
    for (
        const std::string_view members :
        {R"("input":"a","voice":"narrator")",
         R"("input":"a","voice":"narrator","language":"german")",
         R"("input":"a","voice":"plain")", R"("input":"a","voice":"other")",
         R"("input":"a")", R"("input":"")", R"("voice":"narrator")",
         R"("input":"a","voice":"narrator","max_new_tokens":9,"seed":3)",
         R"("input":"a","voice":"narrator","temperature":0.5,"top_p":0.25,"top_k":4)",
         R"("input":"a","voice":"narrator","repetition_penalty":1.5)",
         R"("input":"a","voice":"narrator","response_format":"mp3")",
         R"("input":"a","voice":"narrator","stream_format":"sse")"})
      post(members);
    served.Post("another model", "/v1/audio/speech",
                R"({"model":"other","input":"a","voice":"narrator"})");
    served.Post("an alias", "/v1/audio/speech",
                R"({"model":"tts-alias","input":"a","voice":"narrator"})");
    served.Post("throws", "/v1/audio/speech",
                R"({"voice":"narrator","input":"throws"})");
    served.Cut("throws, a stream", "/v1/audio/speech",
               R"({"voice":"narrator","input":"throws","stream_format":"sse",)"
               R"("response_format":"pcm"})");
    for (const std::string text :
         {"loud", "not a number", "no sample rate", "nothing"})
      for (const std::string_view format :
           {R"("response_format":"wav")",
            R"("response_format":"pcm","stream_format":"sse")"})
        post(R"("voice":"narrator","input":")" + text + "\"," +
             std::string(format));
    post(R"("voice":"narrator","input":"loud","response_format":"pcm")");
    served.Ask("another method",
               "PUT /v1/audio/speech HTTP/1.1\r\nHost: test\r\n\r\n");
    served.Ask("another method for voices",
               "POST /v1/audio/voices HTTP/1.1\r\nHost: test\r\n"
               "Content-Length: 0\r\n\r\n");
  }
}

void Transport() {
  Section("transport");
  server::HttpServerOptions options;
  options.max_request_body_bytes = 64;
  RunningServer running(options);
  const auto ask = [&](std::string_view name, const std::string& request,
                       bool half_close = false) {
    transcript << "--- " << name << '\n'
               << Visible(Stable(
                      Exchange(running.server.port(), request, half_close)));
  };
  const std::string get = "GET /health HTTP/1.1\r\n";
  ask("no host", get + "\r\n");
  ask("two hosts", get + "Host: a\r\nHost: b\r\n\r\n");
  ask("bare line feeds", "GET /health HTTP/1.1\nHost: test\n\n");
  ask("an empty line first", "\r\n" + get + "\r\n");
  ask("HTTP/1.0", "GET /health HTTP/1.0\r\n\r\n");
  ask("HTTP/2.0", "GET /health HTTP/2.0\r\n\r\n");
  ask("no version", "GET /health\r\n\r\n");
  ask("absolute target", "GET http://test/health HTTP/1.1\r\n\r\n");
  ask("CONNECT", "CONNECT test:80 HTTP/1.1\r\n\r\n");
  ask("OPTIONS *", "OPTIONS * HTTP/1.1\r\n\r\n");
  ask("unknown method", "FROB /health HTTP/1.1\r\n\r\n");
  ask("lowercase method", "get /health HTTP/1.1\r\n\r\n");
  ask("a space in the target", "GET /he alth HTTP/1.1\r\n\r\n");
  ask("a fragment", "GET /health#x HTTP/1.1\r\n\r\n");
  ask("target bytes past ASCII", "GET /\xc3\xa9 HTTP/1.1\r\n\r\n");
  ask("a header without a colon", get + "nocolon\r\n\r\n");
  ask("a folded header", get + "A: b\r\n c\r\n\r\n");
  ask("a control byte in a header", get + "A: b\x01\r\n\r\n");
  ask("a header that is not UTF-8", get + "A: \xff\r\n\r\n");
  std::string many;
  for (int i = 0; i < 100; ++i)
    many += "h" + std::to_string(i) + ": v\r\n";
  ask("100 headers", get + many + "\r\n");
  ask("101 headers", get + many + "h: v\r\n\r\n");
  ask("102 headers", get + many + "h: v\r\ni: v\r\n\r\n");

  const std::string echo = "POST /echo HTTP/1.1\r\n";
  const std::string chunked = echo + "Transfer-Encoding: chunked\r\n";
  ask("a body", echo + "Content-Length: 5\r\n\r\nhello");
  ask("no length", echo + "\r\n");
  ask("a body at the limit",
      echo + "Content-Length: 64\r\n\r\n" + std::string(64, 'x'));
  ask("a length past the limit", echo + "Content-Length: 65\r\n\r\n");
  ask("a length past the limit on a missing route",
      "POST /missing HTTP/1.1\r\nContent-Length: 65\r\n\r\n");
  ask("a length that is no number", echo + "Content-Length: x\r\n\r\n");
  ask("two lengths", echo + "Content-Length: 1\r\nContent-Length: 2\r\n\r\nab");
  // Only a client that stops sending ends this request.
  ask("a cut body", echo + "Content-Length: 5\r\n\r\nhe", true);
  ask("chunks", chunked + "\r\n2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\n\r\n");
  ask("chunks past the limit",
      chunked + "\r\n41\r\n" + std::string(65, 'x') + "\r\n0\r\n\r\n");
  ask("a malformed chunk", chunked + "\r\nzz\r\n");
  ask("chunks beside a length", chunked + "Content-Length: 2\r\n\r\n0\r\n\r\n");
  ask("another coding", echo + "Transfer-Encoding: gzip, chunked\r\n\r\n");
  ask("a compressed body",
      echo + "Content-Encoding: gzip\r\nContent-Length: 2\r\n\r\nxy");
  ask("GET with a body", get + "Content-Length: 2\r\n\r\nxy");
  ask("preflight",
      "OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://a\r\n"
      "Access-Control-Request-Method: POST\r\n"
      "Access-Control-Request-Headers: x-a, ,Authorization\r\n\r\n");
  ask("preflight with a bad header name",
      "OPTIONS /missing HTTP/1.1\r\n"
      "Access-Control-Request-Headers: x a\r\n\r\n");
  ask("a stream", "POST /stream HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
  ask("a stream to HTTP/1.0",
      "POST /stream HTTP/1.0\r\nContent-Length: 0\r\n\r\n");
  ask("a stream that fails",
      "POST /stream HTTP/1.1\r\nContent-Length: 1\r\n\r\nx");
  ask("a stream that throws",
      "POST /stream-error HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
  ask("an event stream that throws",
      "POST /sse-finish HTTP/1.1\r\nContent-Length: 1\r\n\r\nx");
}

void Connections() {
  Section("connections");
  {
    server::HttpServerOptions options;
    options.keep_alive = true;
    options.max_requests_per_connection = 3;
    RunningServer running(options);
    const std::string health = "GET /health HTTP/1.1\r\n\r\n";
    transcript << "--- three pipelined requests\n"
               << Visible(Stable(Exchange(running.server.port(),
                                          health + health + health)));
    transcript << "--- HTTP/1.0 keep-alive, then close\n"
               << Visible(Stable(Exchange(running.server.port(),
                                          "GET /health HTTP/1.0\r\n"
                                          "Connection: keep-alive\r\n\r\n"
                                          "GET /health HTTP/1.1\r\n"
                                          "Connection: close\r\n\r\n")));
  }
  {
    server::HttpServerOptions options;
    options.max_connections = 1;
    RunningServer running(options);
    const net::Socket held = running.Connect();
    SendAll(held, "POST /sse-held HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    std::string head;
    std::array<char, 4096> buffer{};
    while (head.find("data: first") == std::string::npos) {
      const auto count = net::Receive(held, buffer.data(), buffer.size());
      if (count <= 0)
        throw std::runtime_error("the held stream did not start");
      head.append(buffer.data(), static_cast<std::size_t>(count));
    }
    for (const std::string path : {"/health", "/ready", "/v1/models"})
      transcript << "--- no connection free: GET " << path << '\n'
                 << Visible(
                        Stable(Exchange(running.server.port(),
                                        "GET " + path + " HTTP/1.1\r\n\r\n")));
    running.held_stream.release();
    while (net::Receive(held, buffer.data(), buffer.size()) > 0) {
    }
    net::CloseSocket(held);
  }
}

// ---- Log lines and trace records ----

/// The lines grouped by request. A client may have its reply, and send the
/// next request, before the server logs that the first one completed.
std::string ByRequest(const std::string& text) {
  static const std::regex id(R"re(request"?[=:]"?r([0-9]+))re");
  std::vector<std::pair<int, std::string>> lines;
  std::istringstream input(text);
  for (std::string line; std::getline(input, line);) {
    std::smatch match;
    const bool found = std::regex_search(line, match, id);
    lines.emplace_back(found ? std::stoi(match[1]) : 0, line + '\n');
  }
  std::ranges::stable_sort(lines, {}, &std::pair<int, std::string>::first);
  std::string out;
  for (const auto& [unused, line] : lines)
    out += line;
  return out;
}

void LogsAndTrace(const fs::path& base) {
  Section("logs");
  const auto stable = [](std::string text) {
    text = Replace(std::move(text),
                   "(^|\n)[^\n]*?(TRACE|DEBUG|INFO|WARN|ERROR)", "$1$2");
    text =
        Replace(std::move(text),
                "(duration_ms|synthesis_ms|monotonic_us)=[0-9.]+", "$1=<time>");
    text =
        Replace(std::move(text), "127\\.0\\.0\\.1:[0-9]+", "127.0.0.1:<port>");
    text =
        Replace(std::move(text), "\"(ts|time|timestamp)\":(\"[^\"]*\"|[0-9.]+)",
                "\"$1\":<time>");
    // The memory figures end a line of a completed request.
    text = Replace(std::move(text),
                   " (rss|mem|memory|ram|vram|gtt|host|gpu)[a-z_]*=[^\n]*",
                   " <memory>");
    return Stable(std::move(text));
  };
  const auto requests = [](const Served& served) {
    const std::string body = R"({"messages":[{"role":"user","content":"hi"}])";
    const auto post = [&](std::string_view path, std::string_view text) {
      (void)served.Raw(
          "POST " + std::string(path) + " HTTP/1.1\r\nContent-Length: " +
          std::to_string(text.size()) + "\r\n\r\n" + std::string(text));
    };
    (void)served.Raw("GET /health HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /v1/models?secret HTTP/1.1\r\n\r\n");
    (void)served.Raw("OPTIONS /v1/models HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /missing HTTP/1.1\r\n\r\n");
    (void)served.Raw("DELETE /missing HTTP/1.1\r\n\r\n");
    (void)served.Raw("POST /echo HTTP/1.1\r\nContent-Length: 99999\r\n\r\n");
    post("/tokenize", R"({"content":"hi"})");
    post("/v1/chat/completions", body + "}");
    post("/v1/chat/completions", body + R"(,"stream":true})");
    post("/v1/chat/completions", "{");
    post("/v1/messages", body + R"(,"max_tokens":4,"stream":true})");
    post("/v1/responses", R"({"input":"hi"})");
  };
  const auto capture = [&](LogLevel level, const std::function<void()>& run) {
    const LogLevel previous = Logger::Level();
    Logger::SetLevel(level);
    std::ostringstream output;
    auto* sink = std::clog.rdbuf(output.rdbuf());
    run();
    std::clog.rdbuf(sink);
    Logger::SetLevel(previous);
    return output.str();
  };
  server::HttpServerOptions options;
  options.max_request_body_bytes = 4096;
  const fs::path trace = base / "trace.jsonl";
  for (const auto level : {LogLevel::kDebug, LogLevel::kInfo}) {
    transcript << "--- level " << LogLevelName(level) << '\n';
    transcript << Visible(ByRequest(stable(capture(level, [&] {
      const auto backend = std::make_shared<FakeBackend>();
      const Served served(Make({.text = backend}, options));
      requests(served);
      for (const int failure : {4, 6, 1}) {
        backend->failure = failure;
        requests(served);
      }
    }))));
  }
  transcript << "--- rerank: wrong methods, then a client that leaves\n";
  transcript << Visible(ByRequest(stable(capture(LogLevel::kInfo, [&] {
    std::atomic<bool> started{false};
    std::atomic<bool> left{false};
    const Served served(Make({.rerank = PatientRerank(started, left)}));
    (void)served.Raw("DELETE /v1/rerank HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /v1/rerank HTTP/1.1\r\n\r\n");
    const std::string body = R"({"query":"q","documents":["a"]})";
    const std::string request = "POST /v1/rerank HTTP/1.1\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
    const net::Socket fd = ConnectTo("127.0.0.1", served.server->port());
    (void)net::SendNoSignal(fd, request.data(), request.size());
    while (!started)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    net::CloseSocket(fd);
    // A server stop cancels the request too, so it must come after the client.
    while (!left)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }))));
  for (const std::string stream : {"false", "true"}) {
    transcript << "--- transcription: a client that leaves, stream=" << stream
               << '\n';
    transcript << Visible(ByRequest(stable(capture(LogLevel::kInfo, [&] {
      std::atomic<bool> started{false};
      std::atomic<bool> left{false};
      const Served served(Make({.asr = PatientAsr(started, left)}));
      const std::string body =
          FormBody({{"file", FakeWav(), "a.wav"}, {"stream", stream, ""}});
      const std::string request =
          "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: "
          "multipart/form-data; boundary=B\r\nContent-Length: " +
          std::to_string(body.size()) + "\r\n\r\n" + body;
      const net::Socket fd = ConnectTo("127.0.0.1", served.server->port());
      (void)net::SendNoSignal(fd, request.data(), request.size());
      while (!started)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      net::CloseSocket(fd);
      while (!left)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }))));
  }
  transcript << "--- trace\n";
  if (const auto error = server::Trace::Open(trace.string()))
    throw std::runtime_error(*error);
  (void)capture(LogLevel::kInfo, [&] {
    const auto backend = std::make_shared<FakeBackend>();
    const Served served(Make({.text = backend}, options));
    requests(served);
    for (const int failure : {4, 6}) {
      backend->failure = failure;
      requests(served);
    }
  });
  server::Trace::Close();
  std::ifstream recorded(trace, std::ios::binary);
  std::ostringstream content;
  content << recorded.rdbuf();
  transcript << Visible(ByRequest(stable(content.str())));
}

std::map<std::string, std::string> Sections(std::istream& golden) {
  std::map<std::string, std::string> sections;
  std::string* current = nullptr;
  for (std::string line; std::getline(golden, line);) {
    if (line.ends_with('\r'))
      line.pop_back();
    if (line.starts_with("=== "))
      current = &sections[line];
    else if (current != nullptr)
      *current += line + '\n';
  }
  return sections;
}

int Compare(std::istream& golden) {
  auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  int failures = 0;
  for (const auto& [name, actual] : Sections(recorded)) {
    std::istringstream want_lines(expected[name]);
    std::istringstream got_lines(actual);
    expected.erase(name);
    std::string request;
    for (int number = 1;; ++number) {
      std::string want;
      std::string got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got)
        break;
      if (want.starts_with("--- "))
        request = want;
      if (more_want != more_got || want != got) {
        std::cerr << name << ' ' << request << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  for (const auto& [name, unused] : expected) {
    std::cerr << name << " was not recorded\n";
    ++failures;
  }
  return failures;
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main(int argc, char** argv) {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-http-replies-" + std::to_string(gufo::platform::ProcessId()));
  fs::create_directories(base);
  std::ostringstream logs;
  auto* sink = std::clog.rdbuf(logs.rdbuf());
  Matrix("no service", {});
  Matrix("text", {.text = std::make_shared<FakeBackend>()});
  Matrix("embeddings", {.embedding = Embedding()});
  Matrix("rerank", {.rerank = Rerank()});
  Matrix("decisions", {.decision = Decision()});
  Matrix("images", {.image = Image()});
  Matrix("speech", {.tts = Tts()});
  Matrix("transcription", {.asr = Asr()});
  Matrix("video", {.video = Video(base / "matrix-video")});
  Matrix("media", {.media = Media(base / "matrix-media")});
  Matrix("text, embeddings, rerank, images, video and media",
         {.text = std::make_shared<FakeBackend>(),
          .video = Video(base / "all-video"),
          .image = Image(),
          .embedding = Embedding(),
          .rerank = Rerank(),
          .media = Media(base / "all-media")});
  TextReplies();
  ServiceReplies(base);
  AudioReplies(base);
  FrameReplies(base);
  ObjectReplies(base);
  StateReplies(base);
  AudioOptionReplies();
  Transport();
  Connections();
  std::clog.rdbuf(sink);
  LogsAndTrace(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_HTTP_REPLIES, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "http_replies_test: " << failures << " section(s) differ\n";
    return 1;
  }
  std::cout << "http_replies_test: ok\n";
  return 0;
}
