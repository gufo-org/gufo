#pragma once

// Stand-in models of http_replies_test: they say what the server asked of
// them, and answer or fail as they are told.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

namespace gufo::http_replies {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;
namespace experimental = ext::experimental;

/// Everything the test compares.
inline std::ostringstream transcript;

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

inline void Print(std::ostream& out, const ext::ImageBuffer& image) {
  out << image.width << 'x' << image.height;
  for (const int value : image.rgba)
    out << ' ' << value;
}

inline void Print(std::ostream& out, const ext::ParsedOptions& options) {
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

inline experimental::MediaRequestOptions EveryOption() {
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

/// Says what the server asked of it, and fails or lacks what it is told to.
class PlainBackend final : public server::TextGenerationBackend {
public:
  std::string model_id() const override { return "plain"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 4096; }
  RequestCapabilities request_capabilities() const override {
    return {.images = false, .lora_count = 2};
  }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  SamplingDefaults defaults;
  std::vector<server::LoraListing> lora_adapters() const override {
    return listing;
  }
  std::vector<server::LoraListing> listing;
  void replace_lora(std::span<const ext::TextLoraScale> entries) override {
    Say("replace_lora", entries);
    if (entries.size() > 1)
      throw std::invalid_argument("only one \"adapter\"");
  }
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancelled, bool stream, bool ignore_eos,
      std::string_view client, const std::vector<std::string>& stops,
      bool progress, bool cache_prompt, bool cache_persist, bool cache_capture,
      std::span<const ext::TextLoraScale> lora) override {
    Say("start_complete", lora);
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling, cancelled, stream, ignore_eos, client,
        stops, progress, cache_prompt, cache_persist, cache_capture);
  }
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const gufo::sampling::SamplingConfig& sampling,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view client,
                  const std::vector<std::string>& stops, bool cache_prompt,
                  bool cache_persist, bool cache_capture) override {
    transcript << "asked: prompt=" << prompt.substr(0, 40)
               << " tokens=" << max_tokens << " client=" << client
               << " cache=" << cache_prompt << cache_persist << cache_capture
               << " temperature=" << sampling.temperature
               << " top_k=" << sampling.top_k << " top_p=" << sampling.top_p
               << " min_p=" << sampling.min_p << " seed=" << sampling.seed
               << " repeat=" << sampling.repeat_penalty << '/'
               << sampling.repeat_last_n
               << " frequency=" << sampling.frequency_penalty
               << " presence=" << sampling.presence_penalty << " stops=";
    for (const auto& stop : stops)
      transcript << '[' << stop << ']';
    transcript << '\n';
    Fail();
    return result;
  }
  std::optional<std::size_t> count_chat_tokens(
      const server::ChatRequest& chat) const override {
    Say("count", chat);
    Fail();
    return known ? std::optional(std::size_t{70000}) : std::nullopt;
  }
  std::optional<std::string> render_chat_prompt(
      const server::ChatRequest& chat) const override {
    Say("render", chat);
    Fail();
    return known ? std::optional(std::string("a\"\n\xff\xe2\x82\xac"))
                 : std::nullopt;
  }
  std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override {
    transcript << "tokenize: " << text << '\n';
    Fail();
    return known ? std::optional(ids) : std::nullopt;
  }
  Result chat(const server::ChatRequest&, std::size_t,
              const gufo::sampling::SamplingConfig&, const CancellationCheck&,
              const TokenCallback&) override {
    return result;
  }

  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }

  std::vector<std::uint32_t> ids;
  Result result;
  bool known{true};
  std::string failure;

private:
  static void Say(std::string_view what,
                  std::span<const ext::TextLoraScale> lora) {
    transcript << what << ":";
    for (const auto& [id, scale] : lora)
      transcript << ' ' << id << '=' << scale;
    transcript << '\n';
  }
  static void Say(std::string_view what, const server::ChatRequest& chat) {
    transcript << what << ": messages=" << chat.messages.size()
               << " tools=" << chat.tools.size() << " client=" << chat.client_id
               << '\n';
  }
  void Fail() const {
    using Code = server::TextGenerationErrorCode;
    if (failure == "length")
      throw std::length_error("the \"prompt\" is too long");
    if (failure == "argument")
      throw std::invalid_argument("the prompt is\ninvalid");
    if (failure == "tokens")
      throw gufo::core::PromptTooLong(5000, 4096, "over the context");
    if (failure == "runtime")
      throw std::runtime_error("the model failed");
    if (failure == "empty")
      throw std::runtime_error("");
    if (failure == "number")
      throw 7;
    if (failure == "memory")
      throw server::TextGenerationError(Code::kInsufficientMemory,
                                        "no room for the prompt", 4096, 512);
    if (failure == "device")
      throw server::TextGenerationError(Code::kDeviceLost,
                                        server::kDeviceLostMessage);
  }
};

}  // namespace gufo::http_replies
