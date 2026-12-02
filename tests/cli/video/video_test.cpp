#include "src/cli/video/video.hpp"

#include <cstdlib>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/ext/video.hpp"

namespace {

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

// The arguments `gufo video --model /models/h3 [--output out.mp4] A fox`
// gives, before `edit`. src/cli/dispatch reads the command line itself.
std::optional<gufo::cli::VideoCliOptions> Resolve(
    const std::function<void(gufo::cli::VideoArguments&)>& edit,
    std::string* error, bool output = true) {
  auto arguments = gufo::cli::DefaultVideoArguments();
  arguments.options.request.model_root = "/models/h3";
  arguments.options.request.prompt = "A fox";
  if (output)
    arguments.options.request.output_path = "out.mp4";
  edit(arguments);
  return gufo::cli::ResolveVideoOptions(std::move(arguments), error);
}

void TestPresets() {
  std::string error;
  auto options = Resolve([](auto& a) { a.overrides.preset = "fast"; }, &error);
  Expect(options.has_value(), "fast preset parses");
  Expect(options->request.parameters.internal_width == 384,
         "fast internal width");
  Expect(options->request.parameters.output_width == 512, "fast output width");
  Expect(options->request.parameters.evaluations == 19,
         "fast denoiser evaluations");
  Expect(options->request.parameters.active_blocks == 45, "fast blocks");
  Expect(options->request.parameters.reuse_interval == 2, "fast reuse");
  Expect(options->request.seed == 42, "default seed");
  Expect(options->parameters_path == "out.mp4.parameters.json" &&
             options->telemetry_path == "out.mp4.telemetry.json",
         "reports default beside the output");
  const auto* provider = gufo::ext::FindVideoProvider("minimax-h3");
  Expect(provider != nullptr && provider->parameters_json != nullptr,
         "minimax-h3 provider available");
  const std::string parameters = provider->parameters_json(
      options->request.parameters, 42,
      "df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169");
  Expect(parameters.find("gufo.minimax-h3-text-generation.v1") !=
             std::string::npos,
         "versioned parameter schema");
  Expect(parameters.find("\"token_reduction\": false") != std::string::npos,
         "token reduction remains disabled");

  options = Resolve([](auto& a) { a.overrides.preset = "aggressive"; }, &error);
  Expect(options.has_value(), "aggressive preset parses");
  Expect(options->request.parameters.internal_width == 320,
         "aggressive internal width");
  Expect(options->request.parameters.active_blocks == 40, "aggressive blocks");
  Expect(options->request.parameters.reuse_interval == 3, "aggressive reuse");

  options =
      Resolve([](auto& a) { a.overrides.preset = "exact-1344x768"; }, &error);
  Expect(options.has_value(), "full-resolution exact preset parses");
  Expect(options->request.parameters.internal_width == 1344 &&
             options->request.parameters.internal_height == 768 &&
             options->request.parameters.frames == 124 &&
             options->request.parameters.evaluations == 49,
         "full-resolution CLI contract");
}

void TestDevelopmentAndOverrides() {
  std::string error;
  auto options = Resolve(
      [](auto& a) {
        a.overrides.preset = "dev";
        a.options.request.frames_directory = "frames";
        a.options.request.seed = 123;
      },
      &error, false);
  Expect(options.has_value(), "development preset parses");
  Expect(!options->request.parameters.mux, "development skips mux");
  Expect(!options->request.parameters.decode_audio, "development skips audio");
  Expect(options->request.parameters.selected_frames ==
             std::vector<int>({0, 11, 21}),
         "development selected frames");
  Expect(options->request.seed == 123, "seed override");
  Expect(options->parameters_path == "frames.parameters.json",
         "reports default beside the frames without mux");

  options = Resolve(
      [](auto& a) {
        a.overrides.preset = "dev";
        a.options.request.frames_directory = "frames";
        a.options.request.latents_directory = "latents";
        a.overrides.width = 320;
        a.overrides.height = 320;
        a.overrides.steps = 7;
        a.overrides.blocks = 48;
        a.overrides.kernel = "scalar";
      },
      &error, false);
  Expect(options.has_value(), "custom controls parse");
  Expect(options->request.parameters.internal_width == 320, "width override");
  Expect(options->request.parameters.evaluations == 7, "step override");
  Expect(options->request.parameters.active_blocks == 48, "block override");
  Expect(options->request.latents_directory == "latents",
         "latent diagnostic output override");
  Expect(!options->request.parameters.row_parallel_attention,
         "scalar attention fallback override");
  Expect(!Resolve([](auto& a) { a.overrides.kernel = "fast"; }, &error) &&
             error == "--attention-kernel must be row-parallel or scalar",
         "unknown attention kernel is rejected");
}

void TestSelectedFramesAndFailures() {
  std::string error;
  const auto dev = [](gufo::cli::VideoArguments& a) {
    a.overrides.preset = "dev";
    a.options.request.frames_directory = "frames";
  };
  auto options = Resolve(
      [&](auto& a) {
        dev(a);
        a.overrides.selected_frames = "last,first,middle";
      },
      &error, false);
  Expect(options.has_value(), "symbolic selected frames parse");
  Expect(options->request.parameters.selected_frames ==
             std::vector<int>({0, 11, 21}),
         "selected frames normalize");

  auto anchored = Resolve(
      [&](auto& a) {
        dev(a);
        a.options.request.first_frame_path = "input.png";
      },
      &error, false);
  Expect(anchored.has_value(), "first-frame input accepted");
  Expect(anchored && anchored->request.first_frame_path == "input.png" &&
             anchored->request.last_frame_path.empty(),
         "keyframe anchor paths reach the request");

  auto both = Resolve(
      [&](auto& a) {
        dev(a);
        a.options.request.first_frame_path = "a.png";
        a.options.request.last_frame_path = "b.png";
      },
      &error, false);
  Expect(both && both->request.first_frame_path == "a.png" &&
             both->request.last_frame_path == "b.png",
         "both keyframe anchors parse together");

  Expect(!Resolve([](auto& a) { a.overrides.no_audio = true; }, &error),
         "audio cannot be disabled while muxing");
  Expect(!Resolve([](auto& a) { a.overrides.selected_frames = ""; }, &error) &&
             !error.empty(),
         "explicit empty frame selection is rejected");
  Expect(!Resolve([](auto& a) { a.options.request.prompt.clear(); }, &error) &&
             error == "MiniMax H3 video requires --model and a prompt",
         "a prompt is required");
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main() {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  TestPresets();
  TestDevelopmentAndOverrides();
  TestSelectedFramesAndFailures();
  std::cout << "All MiniMax H3 video CLI tests passed.\n";
  return 0;
}
