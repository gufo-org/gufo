// The models of `gufo serve image|video` in gufo_services_program. The prompt
// of a request says what the model does; vision_program_test.py runs them.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/ext/image.hpp"
#include "src/ext/video.hpp"
#include "tests/cli/src/serve/fake_model.hpp"

namespace gufo::fake {
namespace {

std::string NameOf(const std::filesystem::path& path) {
  return path.filename().string();
}

/// The first word of a prompt.
std::string TaskOf(std::string_view prompt) {
  return std::string(prompt.substr(0, prompt.find(' ')));
}

struct Illustrator final : ext::ImageRunner {
  explicit Illustrator(std::string name) : model(std::move(name)) {}

  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck& cancelled) override {
    unload.Keep(cancelled);
    std::ostringstream line;
    line << "image " << request.width << "x" << request.height
         << " steps=" << request.steps << " seed=" << request.seed
         << " background=" << static_cast<int>(request.background)
         << " images=" << request.images.size()
         << " init=" << request.init_image.has_value()
         << " mask=" << request.mask.has_value()
         << " strength=" << request.strength
         << " guidance=" << request.guidance_scale.value_or(-1) << " negative='"
         << request.negative_prompt << "' loras=";
    for (const auto& lora : request.loras)
      line << lora.name << ":" << lora.scale << ",";
    Tell(line.str());
    active = request.loras;
    const auto task = TaskOf(request.prompt);
    if (task == "memory")
      throw ext::ImageResourceError("the graph does not fit");
    if (!Obey(task, cancelled, &lost))
      throw std::runtime_error("cancelled");
    if (lost)
      throw std::runtime_error("the device is lost");
    ext::ImageResult result;
    result.image = {request.width, request.height, {}};
    // Tells the images of a batch apart.
    const auto seed = static_cast<std::uint8_t>(request.seed);
    for (int pixel = 0; pixel < request.width * request.height; ++pixel)
      result.image.rgba.insert(result.image.rgba.end(), {seed, 20, 30, 255});
    result.metrics = {.prompt_ms = 1,
                      .denoise_ms = 2,
                      .vae_ms = 3,
                      .total_ms = 6,
                      .steps = std::max(request.steps, 4)};
    return result;
  }
  std::optional<ext::ImageCapabilities> Capabilities() const override {
    if (model == "undeclared")
      return std::nullopt;
    if (model == "no edits")
      return ext::ImageCapabilities{};
    return ext::ImageCapabilities{.edits = true,
                                  .transparent_background = true,
                                  .guidance = true,
                                  .image_to_image = true,
                                  .inpainting = true};
  }
  void ValidateRequest(const ext::ImageRequest& request) const override {
    if (TaskOf(request.prompt) == "invalid")
      throw std::invalid_argument("the model refuses the request");
  }
  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    Tell("adapter " + name + " from " + NameOf(path));
    if (!std::filesystem::exists(path))
      throw std::runtime_error("cannot open the adapter " + NameOf(path));
    if (NameOf(path) == "refused.safetensors")
      throw std::invalid_argument("the adapter fits no weight: " + name);
    if (NameOf(path) == "broken.safetensors")
      throw std::runtime_error("the adapter threw");
    return {.format = "peft", .targets = 3, .min_rank = 4, .max_rank = 16};
  }
  void SetLoraSchedule(const std::string& name,
                       const ext::ImageLoraSchedule& schedule) override {
    std::string line = "schedule of " + name + (schedule.shift ? " shift" : "");
    for (const float sigma : schedule.sigmas)
      line += " " + std::to_string(sigma);
    Tell(line);
  }
  std::vector<ext::ImageLora> ActiveLoras() const override { return active; }
  bool DeviceLost() const override { return lost; }

  std::string model;
  std::vector<ext::ImageLora> active;
  bool lost{false};
  Unload unload;
};

struct Director final : ext::VideoRunner {
  bool Generate(const ext::VideoRequest& request,
                const ext::CancellationCheck& cancelled,
                ext::VideoProgress progress, void* opaque,
                ext::VideoTelemetry* telemetry, std::string* error) override {
    unload.Keep(cancelled);
    const auto& made = request.parameters;
    std::ostringstream line;
    line << "video " << made.preset << " " << made.output_width << "x"
         << made.output_height << " frames=" << made.frames
         << " steps=" << made.evaluations << " mux=" << made.mux
         << " selected=" << made.selected_frames.size()
         << " seed=" << request.seed
         << " first=" << NameOf(request.first_frame_path)
         << " last=" << NameOf(request.last_frame_path)
         << " manifest=" << NameOf(request.source_manifest);
    if (!made.aspect_ratio.empty())
      line << " ratio=" << made.aspect_ratio;
    for (const auto& path : request.reference_paths)
      line << " reference=" << NameOf(path);
    Tell(line.str());
    progress("prompt", 1, 1, opaque);
    progress("denoiser", 1, 2, opaque);
    const auto task = TaskOf(request.prompt);
    bool lost = false;
    if (!Obey(task, cancelled, &lost)) {
      progress("denoiser", 2, 2, opaque);
      *error = "cancelled";
      return false;
    }
    // Without the words after it, a runner that does not report its loss.
    if (lost && request.prompt.ends_with("for good"))
      lost_for_good = true;
    if (task == "fail" || lost)
      *error = lost ? "the device is lost" : "the graph failed";
    if (task == "fail" || task == "silent" || lost)
      return false;
    if (task != "empty")
      Write(request);
    telemetry->prompt_tokens = 6;
    telemetry->total_ms = 5;
    return true;
  }

  bool DeviceLost() const override { return lost_for_good; }

  static void Write(const ext::VideoRequest& request) {
    if (request.parameters.mux) {
      std::ofstream(request.output_path, std::ios::binary) << "0123456789";
      return;
    }
    std::filesystem::create_directories(request.frames_directory);
    for (const int frame : request.parameters.selected_frames) {
      const auto digits = std::to_string(frame);
      std::ofstream(request.frames_directory /
                        ("frame-" + std::string(4 - digits.size(), '0') +
                         digits + ".ppm"),
                    std::ios::binary)
          << "P6\n1 1\n255\nabc";
    }
  }
  std::atomic<bool> lost_for_good{false};
  Unload unload;
};

/// The directory's name says how the load goes.
template<typename Make>
auto Load(const std::string& root, std::string* error, Make make)
    -> decltype(make(root)) {
  const auto name = NameOf(root);
  if (name == "broken")
    throw std::runtime_error("the load threw");
  if (name == "odd")
    throw 7;  // no std::exception
  if (name == "refused") {
    *error = "weights are missing";
    return nullptr;
  }
  Tell("loaded " + name);
  return make(name);
}

std::unique_ptr<ext::ImageRunner> LoadImages(
    const ext::ImageRunnerOptions& options, std::string* error) {
  Tell("options=" + std::to_string(options.options.size()));
  return Load(options.model_root, error, [](const std::string& name) {
    return std::unique_ptr<ext::ImageRunner>(new Illustrator(name));
  });
}

std::unique_ptr<ext::VideoRunner> LoadVideos(const std::string& root,
                                             std::string* error) {
  return Load(root, error, [](const std::string&) {
    return std::unique_ptr<ext::VideoRunner>(new Director);
  });
}

bool Known(std::string_view root) {
  return !root.ends_with("unknown");
}

bool Resolve(std::string_view root, std::string_view manifest,
             std::string* error) {
  *error = "transformer is missing";
  if (root.ends_with("silent"))
    error->clear();
  return !root.ends_with("incomplete") && !root.ends_with("silent") &&
         !manifest.empty();
}

std::optional<ext::VideoParameters> Preset(std::string_view name,
                                           std::string* error) {
  // The names and sizes the job service knows.
  const bool dev = name == "dev";
  if (!dev && name != "fast" && name != "exact") {
    *error = "unknown preset '" + std::string(name) + "'";
    return std::nullopt;
  }
  const int size = dev ? 256 : 512;
  return ext::VideoParameters{.preset = dev              ? "development-256"
                                        : name == "fast" ? "fast-384"
                                                         : "exact-512",
                              .internal_width = dev ? 256 : 384,
                              .internal_height = dev ? 256 : 384,
                              .output_width = size,
                              .output_height = size,
                              .frames = dev ? 9 : 124,
                              .evaluations = name == "exact" ? 8 : 4,
                              .active_blocks = 2,
                              .reuse_interval = 1,
                              .decode_audio = !dev,
                              .mux = !dev,
                              .selected_frames = {}};
}

std::optional<int> Frames(std::string_view seconds, std::string* error) {
  if (seconds.size() == 1 && seconds[0] > '0' && seconds[0] < '9')
    return 24 * (seconds[0] - '0') + 4;
  *error = "seconds must be from 1 to 8";
  return std::nullopt;
}

bool Valid(const ext::VideoParameters& parameters, std::string* error) {
  *error = "frames are out of range";
  return parameters.frames <= 150;
}

std::string Parameters(const ext::VideoParameters& parameters,
                       std::uint64_t seed, std::string_view prompt_sha256) {
  return R"({"preset":")" + parameters.preset + R"(","seed":)" +
         std::to_string(seed) + R"(,"prompt_sha256":")" +
         std::string(prompt_sha256) + "\"}";
}

std::string Telemetry(const ext::VideoTelemetry& telemetry) {
  return R"({"prompt_tokens":)" + std::to_string(telemetry.prompt_tokens) + "}";
}

}  // namespace

void RegisterVisionModels() {
  ext::RegisterImageProvider({.id = "fake-illustrator",
                              .probe = Known,
                              .create_with_options = LoadImages});
  ext::RegisterVideoProvider({.id = "minimax-h3",
                              .probe = Known,
                              .resolve = Resolve,
                              .create = LoadVideos,
                              .resolve_preset = Preset,
                              .resolve_duration_frames = Frames,
                              .validate_parameters = Valid,
                              .parameters_json = Parameters,
                              .telemetry_json = Telemetry});
}

}  // namespace gufo::fake
