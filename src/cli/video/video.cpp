#include "src/cli/video/video.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/ext/video.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/program_path.hpp"
#include "src/platform/os/shutdown_signal.hpp"

#ifndef GUFO_H3_SOURCE_MANIFEST
#define GUFO_H3_SOURCE_MANIFEST \
  "share/gufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
#endif
#ifndef GUFO_H3_INSTALLED_SOURCE_MANIFEST
#define GUFO_H3_INSTALLED_SOURCE_MANIFEST GUFO_H3_SOURCE_MANIFEST
#endif

namespace gufo::cli {

namespace {

volatile std::sig_atomic_t g_cancel_requested = 0;  // NOLINT

std::uint64_t NextReportNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

void HandleInterrupt(int) {
  g_cancel_requested = 1;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

template<typename Integer>
bool ParseInteger(std::string_view text, Integer* output) {
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *output);
  return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

std::optional<std::vector<int>> ParseSelectedFrames(std::string_view text,
                                                    int frames,
                                                    std::string* error) {
  std::vector<int> result;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t comma = text.find(',', begin);
    const std::size_t end =
        comma == std::string_view::npos ? text.size() : comma;
    const std::string_view item = text.substr(begin, end - begin);
    int frame = -1;
    if (item == "first") {
      frame = 0;
    } else if (item == "middle") {
      frame = frames / 2;
    } else if (item == "last") {
      frame = frames - 1;
    } else if (!ParseInteger(item, &frame)) {
      SetError(error,
               "invalid MiniMax H3 selected frame: " + std::string(item));
      return std::nullopt;
    }
    result.push_back(frame);
    if (comma == std::string_view::npos) {
      break;
    }
    begin = comma + 1;
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code filesystem_error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
  }
  if (filesystem_error) {
    SetError(error, "cannot create H3 report directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(getpid()) + "-" +
                                        std::to_string(NextReportNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output << contents;
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      SetError(error, "cannot write H3 report");
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    SetError(error, "cannot publish H3 report: " + filesystem_error.message());
    return false;
  }
  return true;
}

std::string PromptSha256(std::string_view prompt) {
  return crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(prompt.data()), prompt.size()));
}

std::optional<ext::VideoParameters> ResolveGenerationPreset(
    std::string_view preset, std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_preset) {
    return provider->resolve_preset(preset, error);
  }
  if (error)
    *error = "video provider 'minimax-h3' not available";
  return std::nullopt;
}

bool ValidateGenerationParameters(const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  if (error)
    *error = "video provider 'minimax-h3' not available";
  return false;
}

std::string GenerationParametersJson(const ext::VideoParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->parameters_json) {
    return provider->parameters_json(parameters, seed, prompt_sha256);
  }
  return "{}";
}

std::string GenerationTelemetryJson(const ext::VideoTelemetry& telemetry) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->telemetry_json) {
    return provider->telemetry_json(telemetry);
  }
  return "{}";
}

struct CliProgress {
  std::atomic<bool>* cancellation{nullptr};
  bool profile{false};
};

void PrintProgress(std::string_view phase, int completed, int total,
                   void* opaque) {
  auto* state = static_cast<CliProgress*>(opaque);
  if (state == nullptr) {
    return;
  }
  if (g_cancel_requested != 0 && state->cancellation != nullptr) {
    state->cancellation->store(true, std::memory_order_relaxed);
  }
  if (state->profile) {
    std::cerr << "h3: " << phase << ' ' << completed << '/' << total << '\n';
  }
}

}  // namespace

std::filesystem::path DefaultH3SourceManifest() {
  std::filesystem::path build_path = GUFO_H3_SOURCE_MANIFEST;
  std::error_code error;
  if (std::filesystem::is_regular_file(build_path, error)) {
    return build_path;
  }
  // Beside the running executable, so a relocated install (the portable
  // Linux archive) finds it; else the configured install prefix.
  try {
    if (auto installed = platform::InstalledData(
            platform::ExecutablePath(),
            "models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")) {
      return *installed;
    }
  } catch (const std::runtime_error&) {
  }
  return GUFO_H3_INSTALLED_SOURCE_MANIFEST;
}

VideoArguments DefaultVideoArguments() {
  VideoArguments arguments;
  arguments.options.request.seed = 42;
  arguments.options.request.source_manifest = DefaultH3SourceManifest();
  return arguments;
}

std::optional<VideoCliOptions> ResolveVideoOptions(VideoArguments arguments,
                                                   std::string* error) {
  auto& [options, overrides] = arguments;
  auto parameters = ResolveGenerationPreset(overrides.preset, error);
  if (!parameters)
    return std::nullopt;
  auto& p = *parameters;
  p.internal_width = overrides.width.value_or(p.internal_width);
  p.internal_height = overrides.height.value_or(p.internal_height);
  p.output_width = overrides.output_width.value_or(p.output_width);
  p.output_height = overrides.output_height.value_or(p.output_height);
  p.frames = overrides.frames.value_or(p.frames);
  p.evaluations = overrides.steps.value_or(p.evaluations);
  p.active_blocks = overrides.blocks.value_or(p.active_blocks);
  p.reuse_interval = overrides.reuse.value_or(p.reuse_interval);
  if (overrides.kernel != "row-parallel" && overrides.kernel != "scalar") {
    SetError(error, "--attention-kernel must be row-parallel or scalar");
    return std::nullopt;
  }
  p.row_parallel_attention = overrides.kernel == "row-parallel";
  if (overrides.no_audio)
    p.decode_audio = false;
  if (overrides.no_mux)
    p.mux = false;
  if (overrides.selected_frames) {
    auto frames =
        ParseSelectedFrames(*overrides.selected_frames, p.frames, error);
    if (!frames)
      return std::nullopt;
    p.selected_frames = std::move(*frames);
  }
  options.request.parameters = std::move(p);
  if (options.request.model_root.empty() || options.request.prompt.empty()) {
    SetError(error, "MiniMax H3 video requires --model and a prompt");
    return std::nullopt;
  }
  if (!options.request.parameters.mux &&
      options.request.frames_directory.empty()) {
    SetError(error, "--no-mux requires --frames-dir");
    return std::nullopt;
  }
  if (!options.request.parameters.decode_audio &&
      options.request.parameters.mux) {
    SetError(error, "--no-audio requires --no-mux");
    return std::nullopt;
  }
  if (options.request.parameters.mux && options.request.output_path.empty()) {
    SetError(error, "the selected H3 preset requires --output");
    return std::nullopt;
  }
  if (!ValidateGenerationParameters(options.request.parameters, error)) {
    return std::nullopt;
  }
  const std::filesystem::path report_base =
      options.request.parameters.mux ? options.request.output_path
                                     : options.request.frames_directory;
  if (options.parameters_path.empty()) {
    options.parameters_path = report_base.string() + ".parameters.json";
  }
  if (options.telemetry_path.empty()) {
    options.telemetry_path = report_base.string() + ".telemetry.json";
  }
  return options;
}

int RunVideo(VideoArguments arguments, bool* print_usage) {
  std::string error;
  auto options = ResolveVideoOptions(std::move(arguments), &error);
  if (!options.has_value()) {
    *print_usage = true;
    if (error.empty()) {
      return 0;
    }
    std::cerr << "Error: " << error << '\n';
    return 2;
  }
  if (!WriteAtomic(options->parameters_path,
                   GenerationParametersJson(
                       options->request.parameters, options->request.seed,
                       PromptSha256(options->request.prompt)),
                   &error)) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }

  g_cancel_requested = 0;
  std::optional<platform::ShutdownSignalGuard> interrupt_guard;
  try {
    interrupt_guard.emplace(HandleInterrupt);
  } catch (const std::system_error&) {
  }
  std::atomic<bool> cancellation{false};
  std::jthread interrupt_watcher([&cancellation](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (g_cancel_requested != 0) {
        cancellation.store(true, std::memory_order_relaxed);
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  CliProgress progress{&cancellation, options->profile};
  ext::VideoTelemetry telemetry;
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (!provider || !provider->create) {
    std::cerr << "Error: MiniMax H3 video provider not registered\n";
    return 1;
  }
  auto runner = provider->create(options->request.model_root.string(), &error);
  if (!runner) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }
  const bool generated = runner->Generate(
      options->request,
      [&] { return cancellation.load(std::memory_order_relaxed); },
      PrintProgress, &progress, &telemetry, &error);
  interrupt_watcher.request_stop();
  interrupt_watcher.join();
  interrupt_guard.reset();
  if (!generated) {
    std::cerr << "Error: " << error << '\n';
    return cancellation.load(std::memory_order_relaxed) ? 130 : 1;
  }
  const std::string report = GenerationTelemetryJson(telemetry);
  if (!WriteAtomic(options->telemetry_path, report, &error)) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }
  if (options->profile) {
    std::cerr << report;
  }
  return 0;
}

}  // namespace gufo::cli
