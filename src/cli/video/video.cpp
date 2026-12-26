#include "src/cli/video/video.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#include "src/cli/cli_host.hpp"
#include "src/ext/video.hpp"
#include "src/ext/video_parameters/cpp/video_parameters.hpp"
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

// Set by the signal handler and read by the watcher thread and the runner.
std::atomic<int> g_cancel_requested{0};  // NOLINT
static_assert(std::atomic<int>::is_always_lock_free);

void HandleInterrupt(int) {
  g_cancel_requested = 1;
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

const ext::VideoProvider* Provider() {
  return ext::FindVideoProvider("minimax-h3");
}

ext::VideoRequest RequestOf(const GufoCliVideoRequest& request) {
  return {.model_root = PathOf(request.model),
          .source_manifest = request.has_manifest ? PathOf(request.manifest)
                                                  : DefaultH3SourceManifest(),
          .output_path = PathOf(request.output),
          .frames_directory = PathOf(request.frames_dir),
          .latents_directory = PathOf(request.latents_dir),
          .prompt = Native(request.prompt),
          .seed = request.seed,
          .parameters = ext::ReadVideoParameters(request.parameters),
          .first_frame_path = PathOf(request.first_frame),
          .last_frame_path = PathOf(request.last_frame)};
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

// Gives the exit code with the telemetry report or an error to `report`,
// while the runner still holds the model.
template<typename Report>
void Generate(const GufoCliVideoRequest& cli_request, const Report& report) {
  const auto request = RequestOf(cli_request);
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
  CliProgress progress{&cancellation, cli_request.profile};
  ext::VideoTelemetry telemetry;
  const auto* provider = Provider();
  if (!provider || !provider->create) {
    report(1, "MiniMax H3 video provider not registered");
    return;
  }
  std::string error;
  auto runner = provider->create(request.model_root.string(), &error);
  if (!runner) {
    report(1, error);
    return;
  }
  const bool generated = runner->Generate(
      request, [&] { return cancellation.load(std::memory_order_relaxed); },
      PrintProgress, &progress, &telemetry, &error);
  interrupt_watcher.request_stop();
  interrupt_watcher.join();
  interrupt_guard.reset();
  if (!generated) {
    report(cancellation.load(std::memory_order_relaxed) ? 130 : 1, error);
    return;
  }
  report(0, provider->telemetry_json ? provider->telemetry_json(telemetry)
                                     : std::string("{}"));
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

void VideoPreset(GufoCliBytes name, void* context,
                 GufoCliVideoPresetResultFn result) noexcept {
  std::string error;
  std::optional<ext::VideoParameters> preset;
  const auto* provider = Provider();
  if (provider && provider->resolve_preset)
    preset = provider->resolve_preset(Native(name), &error);
  else
    error = "video provider 'minimax-h3' not available";
  FlushOutput();
  if (!preset) {
    result(context, nullptr, Bytes(error));
    return;
  }
  const auto parameters = ext::LendVideoParameters(*preset);
  result(context, &parameters, {});
}

void VideoDescribe(const GufoVideoParameters* parameters, std::uint64_t seed,
                   GufoCliBytes prompt_sha256, void* context,
                   GufoCliVideoResultFn result) noexcept {
  const auto described = ext::ReadVideoParameters(*parameters);
  std::string text;
  const auto* provider = Provider();
  bool valid = false;
  if (provider && provider->validate_parameters)
    valid = provider->validate_parameters(described, &text);
  else
    text = "video provider 'minimax-h3' not available";
  if (valid)
    text = provider->parameters_json
               ? provider->parameters_json(described, seed, View(prompt_sha256))
               : "{}";
  FlushOutput();
  result(context, valid ? 0 : 2, Bytes(text));
}

void VideoGenerate(const GufoCliVideoRequest* request, void* context,
                   GufoCliVideoResultFn result) noexcept {
  Generate(*request, [&](std::int32_t status, const std::string& text) {
    FlushOutput();
    result(context, status, Bytes(text));
  });
}

}  // namespace gufo::cli
