#include "src/serving/program/model/cpp/program_host.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/ext/extension_host/extension_host.hpp"
#include "src/platform/os/gpu_runtime_defaults.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/program_path.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/diagnostics/bandwidth.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/extension_diagnostics.hpp"
#include "src/serving/program/model/cpp/interrupt.hpp"
#include "src/serving/program/model/cpp/loaded_text.hpp"
#include "src/serving/program/model/cpp/serve_request.hpp"
#include "src/serving/program/model/cpp/transcribe_host.hpp"
#include "src/serving/program/model/cpp/video_host.hpp"

#ifndef GUFO_RELEASE_VERSION
#define GUFO_RELEASE_VERSION "development"
#endif
#ifndef GUFO_REVISION
#define GUFO_REVISION "unknown"
#endif
#ifndef GUFO_EVAL_SOURCE_DATA
#define GUFO_EVAL_SOURCE_DATA ""
#endif
#ifndef GUFO_EVAL_INSTALLED_DATA
#define GUFO_EVAL_INSTALLED_DATA ""
#endif

// `main` and the dispatcher are Rust (src/cli); this file gives them
// the extension host and the C translation shims for engine-backed commands.
// See gufo/cli.h and gufo/program_model.h.

// C translation shims for the Rust command implementations.
void ProbeHip(void* context, GufoCliHipProbe* probe,
              GufoCliHipDeviceFn device) noexcept;
void MeasureBandwidth(const GufoCliBenchmarkOptions* options, void* context,
                      GufoCliBandwidthPathFn path) noexcept;
bool MeasureAllocation(const GufoCliBenchmarkOptions* options,
                       GufoCliPages* pages, void* context,
                       GufoCliAllocationPathFn path) noexcept;
void DiagnoseMachine(GufoCliBytes section, void* context,
                     GufoCliMachineResultFn result) noexcept;
bool ProbeSpeak(GufoCliBytes model, void* context,
                GufoCliSpeakProviderFn report) noexcept;
std::int32_t SpeakDriver(GufoCliBytes provider,
                         const GufoCliSpeakRequest* request) noexcept;
void Decide(GufoCliRegistry* registry, const GufoCliDecideRequest* request,
            void* context, GufoCliDecisionRunFn run, GufoCliOut out) noexcept;

namespace {

constexpr std::string_view kGufoReleaseVersion = GUFO_RELEASE_VERSION;
constexpr std::string_view kGufoRevision = GUFO_REVISION;
constexpr std::string_view kEvalSourceData = GUFO_EVAL_SOURCE_DATA;
constexpr std::string_view kEvalInstalledData = GUFO_EVAL_INSTALLED_DATA;

// The installed suite beside the running executable, so a relocated install
// (the portable Linux archive) finds it; else the configured install prefix.
// The dispatcher reads the path as UTF-8, also on Windows.
std::string EvalInstalledData() {
  try {
    if (auto installed = gufo::platform::InstalledData(
            gufo::platform::ExecutablePath(), "eval/antirez-ds4.json"))
      return gufo::ext::extension_host::PathBytes(*installed);
  } catch (const std::runtime_error&) {
  }
  return std::string(kEvalInstalledData);
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// Rust writes to the same streams after the callback returns.
void Flush() noexcept {
  gufo::cli::FlushOutput();
}

// A command exception escapes a callback as it escaped `main` before:
// noexcept turns it into std::terminate instead of unwinding through Rust.

bool StderrIsTerminal() noexcept {
  return gufo::platform::StderrIsTerminal();
}

void DisableExtensionModules() noexcept {
  gufo::ext::extension_host::DisableModules();
}

void PrepareServe() noexcept {
  gufo::server::PrepareServeProcess();
  Flush();
}

void ExitOnSignal(bool enabled) noexcept {
  static std::optional<gufo::platform::ShutdownSignalGuard> guard;
  guard.reset();
  if (enabled)
    guard.emplace(gufo::platform::ExitOnShutdownSignal(
        "\nStopped. The next start resumes the download.\n"));
}

}  // namespace

// Windows passes argv in the ANSI code page, while the dispatcher and the
// extension crate read UTF-8: arguments cross as UTF-8 and C++ commands get
// them back in the native encoding. On POSIX both conversions keep the bytes.
void GufoCliArgument(const char* argument, void* context,
                     GufoCliArgumentFn add) noexcept {
  const auto text = gufo::ext::extension_host::PathBytes(argument);
  add(context, reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
}

std::int32_t GufoCliWithHost(void* context, GufoCliRunFn run) noexcept {
  // Every command passes through here before it can reach the GPU, and the
  // HIP runtime reads its environment once.
  gufo::platform::ApplyGpuRuntimeDefaults();
  const gufo::ext::extension_host::Config extension_config;
  const gufo::ext::extension_host::Host extension_host(extension_config);
  const std::string eval_installed_data = EvalInstalledData();
  const GufoCliHost host{
      .release_version = Bytes(kGufoReleaseVersion),
      .revision = Bytes(kGufoRevision),
      .eval_source_data = Bytes(kEvalSourceData),
      .eval_installed_data = Bytes(eval_installed_data),
      .text = &gufo::cli::kTextHost,
      .extension_config = extension_config.get(),
      .extension_host = extension_host.get(),
      .model =
          {
              .list_extensions = gufo::cli::ListExtensions,
              .disable_extension_modules = DisableExtensionModules,
              .open_registry = gufo::cli::OpenRegistry,
              .close_registry = gufo::cli::CloseRegistry,
              .provider_options = gufo::cli::ListProviderOptions,
              .transcribe = &gufo::cli::kTranscribeHost,
              .video_preset = gufo::cli::VideoPreset,
              .video_reference_frames = gufo::cli::VideoReferenceFrames,
              .video_describe = gufo::cli::VideoDescribe,
              .video_generate = gufo::cli::VideoGenerate,
              .prepare_serve_process = PrepareServe,
              .open_server = gufo::cli::OpenServer,
              .close_server = gufo::cli::CloseServer,
              .exit_on_signal = ExitOnSignal,
              .stderr_is_terminal = StderrIsTerminal,
              .probe_hip = ProbeHip,
              .decide = Decide,
              .catch_interrupt = gufo::cli::CatchInterrupt,
              .interrupted = gufo::cli::Interrupted,
              .flush_output = Flush,
              .probe_speak = ProbeSpeak,
              .speak_driver = SpeakDriver,
              .read_memory = gufo::diagnostics::ReadMemory,
              .measure_bandwidth = MeasureBandwidth,
              .measure_allocation = MeasureAllocation,
              .diagnose_machine = DiagnoseMachine,
              .peers = &gufo::cli::PeersHost(),
          },
  };
  Flush();
  return run(context, &host);
}
