#include "src/ext/video.hpp"

#include <array>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "src/serving/program/model/cpp/video_host.hpp"

namespace {

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

struct Preset {
  bool known = false;
  GufoVideoParameters parameters{};
  std::string name;
  std::vector<std::int32_t> selected_frames;
  std::string error;
};

Preset Resolve(std::string_view name) {
  Preset preset;
  gufo::cli::VideoPreset(
      Bytes(name), &preset,
      [](void* context, const GufoVideoParameters* parameters) {
        auto& preset = *static_cast<Preset*>(context);
        preset.known = true;
        preset.parameters = *parameters;
        preset.name.assign(
            reinterpret_cast<const char*>(parameters->preset.data),
            parameters->preset.len);
        preset.selected_frames.assign(
            parameters->selected_frames,
            parameters->selected_frames + parameters->selected_frame_count);
      },
      {.out = &preset,
       .failed =
           [](void* out, std::int32_t, GufoCliBytes error) {
             static_cast<Preset*>(out)->error = View(error);
           },
       .text = nullptr});
  return preset;
}

struct Description {
  std::int32_t status = -1;
  std::string text;
  bool generation = false;

  [[nodiscard]] GufoCliOut Out() {
    return {.out = this,
            .failed =
                [](void* out, std::int32_t status, GufoCliBytes text) {
                  static_cast<Description*>(out)->Take(status, text);
                },
            .text =
                [](void* out, GufoCliBytes text) {
                  static_cast<Description*>(out)->Take(0, text);
                }};
  }

private:
  void Take(std::int32_t given, GufoCliBytes bytes);
};

Description Describe(const Preset& preset) {
  auto parameters = preset.parameters;
  parameters.preset = {
      reinterpret_cast<const std::uint8_t*>(preset.name.data()),
      preset.name.size()};
  parameters.selected_frames = preset.selected_frames.data();
  parameters.selected_frame_count = preset.selected_frames.size();
  Description description;
  gufo::cli::VideoDescribe(
      &parameters, 42,
      Bytes("df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169"),
      description.Out());
  return description;
}

void TestPresets() {
  const auto fast = Resolve("fast");
  Expect(fast.known, "fast preset is known");
  Expect(fast.parameters.internal_width == 384, "fast internal width");
  Expect(fast.parameters.output_width == 512, "fast output width");
  Expect(fast.parameters.evaluations == 19, "fast denoiser evaluations");
  Expect(fast.parameters.active_blocks == 45, "fast blocks");
  Expect(fast.parameters.reuse_interval == 2, "fast reuse");

  const auto aggressive = Resolve("aggressive");
  Expect(aggressive.known, "aggressive preset is known");
  Expect(aggressive.parameters.internal_width == 320,
         "aggressive internal width");
  Expect(aggressive.parameters.active_blocks == 40, "aggressive blocks");
  Expect(aggressive.parameters.reuse_interval == 3, "aggressive reuse");

  const auto exact = Resolve("exact-1344x768");
  Expect(exact.known && exact.parameters.internal_width == 1344 &&
             exact.parameters.internal_height == 768 &&
             exact.parameters.frames == 124 &&
             exact.parameters.evaluations == 49,
         "full-resolution CLI contract");

  const auto dev = Resolve("dev");
  Expect(dev.known && !dev.parameters.mux, "development skips mux");
  Expect(!dev.parameters.decode_audio, "development skips audio");
  Expect(dev.selected_frames == std::vector<std::int32_t>({0, 11, 21}),
         "development selected frames");

  const auto unknown = Resolve("nope");
  Expect(!unknown.known && !unknown.error.empty(),
         "an unknown preset gives an error");
}

void TestDescription() {
  auto preset = Resolve("fast");
  const auto described = Describe(preset);
  Expect(described.status == 0, "the preset is valid");
  Expect(described.text.find("gufo.minimax-h3-text-generation.v1") !=
             std::string::npos,
         "versioned parameter schema");
  Expect(described.text.find("\"token_reduction\": false") != std::string::npos,
         "token reduction remains disabled");
  Expect(described.text.find("df0ff96bcdb3a350") != std::string::npos,
         "the prompt's hash is reported");
  Expect(described.text.find("\"seed\": 42") != std::string::npos,
         "the seed is reported");
  preset.parameters.internal_width = 7;
  const auto refused = Describe(preset);
  Expect(refused.status == 2 && !refused.text.empty(),
         "an unsupported width gives an error");
}

// A generation without a model: it keeps its request, then does as told.
enum class Outcome : std::uint8_t { kDone, kFailed, kInterrupted };
Outcome g_outcome = Outcome::kDone;  // NOLINT
gufo::ext::VideoRequest g_request;   // NOLINT
bool g_loaded = false;               // NOLINT

class FakeRunner final : public gufo::ext::VideoRunner {
public:
  FakeRunner() { g_loaded = true; }
  ~FakeRunner() override { g_loaded = false; }

  bool Generate(const gufo::ext::VideoRequest& request,
                const gufo::ext::CancellationCheck& is_cancelled,
                gufo::ext::VideoProgress progress, void* progress_opaque,
                gufo::ext::VideoTelemetry* telemetry,
                std::string* error) override {
    g_request = request;
    progress("denoise", 1, 2, progress_opaque);
    Expect(!is_cancelled(), "nothing cancels before a signal");
    if (g_outcome == Outcome::kDone) {
      telemetry->extra_json = "{\"fake\": 1}";
      return true;
    }
    *error = "the runner's error";
    if (g_outcome == Outcome::kInterrupted) {
      std::raise(SIGINT);
      const auto end =
          std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (!is_cancelled() && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      Expect(is_cancelled(), "SIGINT cancels the generation");
    }
    return false;
  }
};

void Description::Take(std::int32_t given, GufoCliBytes bytes) {
  if (generation)
    Expect(g_loaded, "the model is loaded while the result is handled");
  status = given;
  text = View(bytes);
}

Description Generate(Outcome outcome, const GufoCliVideoRequest& request) {
  g_outcome = outcome;
  Description generated;
  generated.generation = true;
  gufo::cli::VideoGenerate(&request, generated.Out());
  Expect(!g_loaded, "the model is freed at the end");
  return generated;
}

void TestGeneration() {
  const auto* registered = gufo::ext::FindVideoProvider("minimax-h3");
  Expect(registered != nullptr, "the provider is registered");
  auto provider = *registered;
  provider.create =
      [](const std::string&,
         std::string*) -> std::unique_ptr<gufo::ext::VideoRunner> {
    return std::make_unique<FakeRunner>();
  };
  gufo::ext::RegisterVideoProvider(std::move(provider));

  const auto preset = Resolve("fast");
  GufoCliVideoRequest request{};
  request.model = Bytes("model");
  request.output = Bytes("out.mp4");
  request.first_frame = Bytes("first.png");
  request.last_frame = Bytes("last.png");
  const std::array references{Bytes("a.png"), Bytes("b.mp4")};
  request.references = references.data();
  request.reference_count = references.size();
  request.frames_dir = Bytes("frames");
  request.latents_dir = Bytes("latents");
  request.prompt = Bytes("a cat");
  request.seed = 7;
  request.parameters = preset.parameters;
  request.parameters.preset = {
      reinterpret_cast<const std::uint8_t*>(preset.name.data()),
      preset.name.size()};
  request.parameters.selected_frames = preset.selected_frames.data();

  const auto done = Generate(Outcome::kDone, request);
  Expect(done.status == 0 && done.text == "{\"fake\": 1}",
         "a generation gives its telemetry");
  Expect(g_request.model_root == "model" &&
             g_request.output_path == "out.mp4" &&
             g_request.first_frame_path == "first.png" &&
             g_request.last_frame_path == "last.png" &&
             g_request.reference_paths ==
                 std::vector<std::filesystem::path>{"a.png", "b.mp4"} &&
             g_request.frames_directory == "frames" &&
             g_request.latents_directory == "latents" &&
             g_request.prompt == "a cat" && g_request.seed == 7 &&
             g_request.parameters.preset == preset.name,
         "every value reaches its place in the request");
  Expect(g_request.source_manifest == gufo::cli::DefaultH3SourceManifest(),
         "without a manifest, the pinned one");
  static std::string progress;
  request.progress = [](GufoCliBytes phase, std::int32_t completed,
                        std::int32_t total) {
    progress = std::string(View(phase)) + ' ' + std::to_string(completed) +
               '/' + std::to_string(total);
  };
  request.has_manifest = true;
  request.manifest = Bytes("manifest.json");
  const auto failed = Generate(Outcome::kFailed, request);
  Expect(failed.status == 1 && failed.text == "the runner's error",
         "a failed generation exits 1 with its error");
  Expect(progress == "denoise 1/2", "the progress arrives");
  Expect(g_request.source_manifest == "manifest.json", "the given manifest");
#ifdef SIGHUP
  // POSIX signals only: raise() on Windows does not reach the console handler.
  const auto interrupted = Generate(Outcome::kInterrupted, request);
  Expect(interrupted.status == 130 && interrupted.text == "the runner's error",
         "an interrupted generation exits 130");
#endif
}

void TestReferenceLength() {
  auto provider = *gufo::ext::FindVideoProvider("minimax-h3");
  // The first file's name is the answer.
  provider.reference_seconds =
      [](std::span<const std::filesystem::path> paths,
         std::string* error) -> std::optional<std::string> {
    const std::string name = paths.front().string();
    if (name != "bad")
      return name == "silent" ? "" : name;
    *error = "a bad file";
    return std::nullopt;
  };
  gufo::ext::RegisterVideoProvider(provider);
  const auto ask = [](std::string_view name, Description* refused) {
    const std::array references{Bytes(name), Bytes("b.png")};
    std::int32_t frames = 0;
    gufo::cli::VideoReferenceFrames(references.data(), references.size(),
                                    &frames, refused->Out());
    return frames;
  };
  Description refused;
  Expect(ask("7.291667", &refused) == 175 && refused.status == -1,
         "the sound's length in frames");
  Expect(ask("silent", &refused) == 0 && refused.status == -1,
         "no sound leaves the length open");
  Expect(ask("bad", &refused) == 0 && refused.status == 2 &&
             refused.text == "a bad file",
         "files that cannot be followed are refused");
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main() {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  TestPresets();
  TestDescription();
  TestGeneration();
  TestReferenceLength();
  std::cout << "All MiniMax H3 video CLI tests passed.\n";
  return 0;
}
