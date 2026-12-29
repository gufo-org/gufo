#include "src/serving/program/model/cpp/video_host.hpp"

#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/ext/video.hpp"
#include "src/ext/video_parameters/cpp/video_parameters.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/program_path.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/diagnostics/kfd_refusal.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"

#ifndef GUFO_H3_SOURCE_MANIFEST
#define GUFO_H3_SOURCE_MANIFEST \
  "share/gufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
#endif
#ifndef GUFO_H3_INSTALLED_SOURCE_MANIFEST
#define GUFO_H3_INSTALLED_SOURCE_MANIFEST GUFO_H3_SOURCE_MANIFEST
#endif

namespace gufo::cli {

namespace {

// Set by the signal handler and read by the runner.
std::atomic<int> g_cancel_requested{0};  // NOLINT
static_assert(std::atomic<int>::is_always_lock_free);

void HandleInterrupt(int) {
  g_cancel_requested = 1;
}

const ext::VideoProvider* Provider() {
  return ext::FindVideoProvider("minimax-h3");
}

std::vector<std::filesystem::path> PathsOf(const GufoCliBytes* paths,
                                           std::size_t count) {
  std::vector<std::filesystem::path> list;
  list.reserve(count);
  for (std::size_t index = 0; index < count; ++index)
    list.push_back(PathOf(paths[index]));
  return list;
}

ext::VideoRequest RequestOf(const GufoCliVideoRequest& request) {
  return {
      .model_root = PathOf(request.model),
      .source_manifest = request.has_manifest ? PathOf(request.manifest)
                                              : DefaultH3SourceManifest(),
      .output_path = PathOf(request.output),
      .frames_directory = PathOf(request.frames_dir),
      .latents_directory = PathOf(request.latents_dir),
      .prompt = Native(request.prompt),
      .seed = request.seed,
      .parameters = ext::ReadVideoParameters(request.parameters),
      .first_frame_path = PathOf(request.first_frame),
      .last_frame_path = PathOf(request.last_frame),
      .reference_paths = PathsOf(request.references, request.reference_count),
      .loras = VideoLorasOf(request.loras, request.lora_count)};
}

// `opaque` is the request's GufoCliVideoProgressFn, null without `--profile`.
void Progress(std::string_view phase, int completed, int total, void* opaque) {
  const auto report = *static_cast<GufoCliVideoProgressFn*>(opaque);
  if (report == nullptr)
    return;
  FlushOutput();
  report({reinterpret_cast<const std::uint8_t*>(phase.data()), phase.size()},
         completed, total);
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
                 GufoCliVideoParametersFn parameters, GufoCliOut out) noexcept {
  const auto* provider = Provider();
  if (!provider || !provider->resolve_preset)
    return FlushOutput();
  std::string error;
  const auto preset = provider->resolve_preset(Native(name), &error);
  if (!preset) {
    Fail(out, 2, error);
    return;
  }
  FlushOutput();
  const auto lent = ext::LendVideoParameters(*preset);
  parameters(context, &lent);
}

void VideoReferenceFrames(const GufoCliBytes* references,
                          std::size_t reference_count, std::int32_t* frames,
                          GufoCliOut out) noexcept {
  const auto* provider = Provider();
  if (!provider || !provider->reference_seconds ||
      !provider->resolve_duration_frames)
    return FlushOutput();
  std::string error;
  const auto seconds =
      provider->reference_seconds(PathsOf(references, reference_count), &error);
  if (seconds && seconds->empty())
    return FlushOutput();
  const auto resolved =
      seconds ? provider->resolve_duration_frames(*seconds, &error)
              : std::nullopt;
  if (!resolved) {
    Fail(out, 2, error);
    return;
  }
  FlushOutput();
  *frames = *resolved;
}

void VideoDescribe(const GufoVideoParameters* parameters, std::uint64_t seed,
                   GufoCliBytes prompt_sha256, GufoCliOut out) noexcept {
  const auto* provider = Provider();
  if (!provider || !provider->validate_parameters)
    return FlushOutput();
  const auto described = ext::ReadVideoParameters(*parameters);
  std::string error;
  if (!provider->validate_parameters(described, &error)) {
    Fail(out, 2, error);
    return;
  }
  Give(out,
       provider->parameters_json
           ? provider->parameters_json(described, seed, View(prompt_sha256))
           : "{}");
}

void VideoGenerate(const GufoCliVideoRequest* cli_request,
                   GufoCliOut out) noexcept {
  const auto request = RequestOf(*cli_request);
  g_cancel_requested = 0;
  std::optional<platform::ShutdownSignalGuard> interrupt_guard;
  try {
    interrupt_guard.emplace(HandleInterrupt);
  } catch (const std::system_error&) {
  }
  const auto* provider = Provider();
  if (!provider || !provider->create)
    return FlushOutput();
  std::string error;
  diagnostics::LogKfdMapRefusal();
  const auto runner = provider->create(request.model_root.string(), &error);
  if (!runner) {
    Fail(out, 1, error);
    return;
  }
  ext::VideoTelemetry telemetry;
  auto progress = cli_request->progress;
  const bool generated = runner->Generate(
      request, [] { return g_cancel_requested != 0; }, Progress, &progress,
      &telemetry, &error);
  const bool interrupted = g_cancel_requested != 0;
  interrupt_guard.reset();
  if (!generated) {
    Fail(out, interrupted ? 130 : 1, error);
    return;
  }
  Give(out,
       provider->telemetry_json ? provider->telemetry_json(telemetry) : "{}");
}

}  // namespace gufo::cli
