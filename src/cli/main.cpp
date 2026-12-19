#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "src/cli/banner.hpp"
#include "src/cli/bench/bench.hpp"
#include "src/cli/cli_host.hpp"
#include "src/cli/decide/decide.hpp"
#include "src/cli/diagnose/diagnose.h"
#include "src/cli/extension_diagnostics.hpp"
#include "src/cli/prompt/prompt.hpp"
#include "src/cli/serve/serve_request.hpp"
#include "src/cli/speak/speak.hpp"
#include "src/cli/transcribe/transcribe.hpp"
#include "src/cli/video/video.hpp"
#include "src/ext/extension_host/extension_host.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/program_path.hpp"
#include "src/serving/launch/serve_launch.hpp"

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

// The dispatcher is Rust (src/cli/dispatch); this file hands it the C++
// commands and the extension host. See include/gufo/cli.h.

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

// Windows passes argv in the ANSI code page, while the dispatcher and the
// extension crate read UTF-8: arguments cross as UTF-8 and C++ commands get
// them back in the native encoding. On POSIX both conversions keep the bytes.
std::string Utf8(const char* arg) {
  return gufo::ext::extension_host::PathBytes(std::filesystem::path(arg));
}

std::vector<const char*> Pointers(const std::vector<std::string>& strings) {
  std::vector<const char*> pointers;
  pointers.reserve(strings.size());
  for (const auto& arg : strings)
    pointers.push_back(arg.c_str());
  return pointers;
}

using gufo::cli::Native;
using gufo::cli::PathOf;
using gufo::cli::Strings;

// Rust writes to the same streams after the callback returns.
void Flush() {
  gufo::cli::FlushOutput();
}

// A command exception escapes a callback as it escaped `main` before:
// noexcept turns it into std::terminate instead of unwinding through Rust.

std::int32_t Diagnose(const GufoCliDiagnoseRequest* request) noexcept {
  const int code = gufo::cli::RunDiagnose({
      .json = request->json,
      .fingerprint = request->fingerprint,
      .validate_artifact = gufo::cli::Native(request->validate_artifact),
      .benchmark = gufo::cli::Native(request->benchmark),
      .backends = gufo::cli::Native(request->backends),
      .warmup = request->warmup,
      .repetitions = request->repetitions,
      .duration_ms = request->duration_ms,
      .working_set_mib = gufo::cli::Native(request->working_set_mib),
      .output = gufo::cli::Native(request->output),
      .section = gufo::cli::Native(request->section),
  });
  Flush();
  return code;
}

void PrintBanner(const GufoCliBytes* options, std::size_t count) noexcept {
  const auto strings = Strings(options, count);
  const auto pointers = Pointers(strings);
  gufo::cli::PrintStartupBanner(kGufoReleaseVersion, pointers);
  Flush();
}

void PrintExtensionDiagnostics() noexcept {
  std::cout << gufo::cli::ExtensionDiagnostics(false);
  Flush();
}

void DisableExtensionModules() noexcept {
  gufo::ext::extension_host::DisableModules();
}

void PrepareServe() noexcept {
  gufo::server::PrepareServeProcess();
  Flush();
}

// A serving exception escapes as it escaped `gufo serve` before: noexcept
// turns it into std::terminate, which the serve process handlers report.
std::int32_t Serve(GufoCliRegistry* registry,
                   const GufoCliServeRequest* request,
                   bool* print_usage) noexcept {
  const auto result = gufo::server::RunServer(
      registry->registry, gufo::cli::ServeConfigOf(*request));
  *print_usage = result.print_usage;
  Flush();
  return result.exit_code;
}

std::int32_t Prompt(GufoCliRegistry* registry,
                    const GufoCliTextRequest* request,
                    bool* print_usage) noexcept {
  const int code = gufo::cli::RunPrompt(
      registry->registry, gufo::cli::TextCommandLineOf(*request), print_usage);
  Flush();
  return code;
}

std::int32_t Chat(GufoCliRegistry* registry, const GufoCliTextRequest* request,
                  bool* print_usage) noexcept {
  const int code = gufo::cli::RunChat(
      registry->registry, gufo::cli::TextCommandLineOf(*request), print_usage);
  Flush();
  return code;
}

std::int32_t Bench(GufoCliRegistry* registry,
                   const GufoCliBenchRequest* request,
                   bool* print_usage) noexcept {
  const int code = gufo::cli::RunBench(
      registry->registry, gufo::cli::BenchCommandLineOf(*request), print_usage);
  Flush();
  return code;
}

std::int32_t Probe() noexcept {
  const int code = gufo::cli::RunProbe();
  Flush();
  return code;
}

std::int32_t Decide(GufoCliRegistry* registry,
                    const GufoCliDecideRequest* request) noexcept {
  const int code = gufo::cli::RunDecide(
      registry->registry,
      {.model = PathOf(request->model),
       .mmproj = PathOf(request->mmproj),
       .request = PathOf(request->request),
       .context = request->context,
       .jsonl = request->jsonl,
       .provider_options =
           Strings(request->provider_options, request->provider_option_count)});
  Flush();
  return code;
}

std::int32_t Transcribe(GufoCliRegistry* registry,
                        const GufoCliTranscribeRequest* request) noexcept {
  const int code = gufo::cli::RunTranscribe(
      registry->registry,
      {.model = PathOf(request->model),
       .mmproj = PathOf(request->mmproj),
       .audio = PathOf(request->audio),
       .language = Native(request->language),
       .context = Native(request->prompt),
       .format = Native(request->format),
       .maximum_tokens =
           request->max_tokens.set
               ? std::optional<std::size_t>(request->max_tokens.value)
               : std::nullopt,
       .capacity = request->context,
       .repeat = request->repeat,
       .warmup = request->warmup,
       .live = request->live,
       .positionals = Strings(request->positionals, request->positional_count),
       .provider_options =
           Strings(request->provider_options, request->provider_option_count)});
  Flush();
  return code;
}

std::int32_t Speak(const GufoCliSpeakRequest* request) noexcept {
  gufo::ext::SpeakOptions options;
  options.model = Native(request->model);
  options.projector_path = Native(request->mmproj);
  options.text = Native(request->text);
  options.audio_path = Native(request->audio);
  options.mode = Native(request->mode);
  options.system = Native(request->system);
  options.tools_path = Native(request->tools);
  options.reasoning = request->reasoning;
  options.language = Native(request->language);
  options.voice = Native(request->voice);
  options.output_path = Native(request->output);
  options.format = Native(request->format);
  options.max_frames = request->max_frames;
  options.context = request->context;
  options.seed = request->seed;
  options.temperature = request->temperature;
  options.top_k = request->top_k;
  const int code = gufo::cli::RunSpeak(
      std::move(options),
      Strings(request->positionals, request->positional_count));
  Flush();
  return code;
}

std::optional<int> Override(GufoCliVideoOverride value) {
  return value.set ? std::optional<int>(value.value) : std::nullopt;
}

std::int32_t Video(const GufoCliVideoRequest* request,
                   bool* print_usage) noexcept {
  auto arguments = gufo::cli::DefaultVideoArguments();
  auto& [options, overrides] = arguments;
  auto& video = options.request;
  video.model_root = PathOf(request->model);
  video.output_path = PathOf(request->output);
  video.first_frame_path = PathOf(request->first_frame);
  video.last_frame_path = PathOf(request->last_frame);
  video.seed = request->seed;
  video.frames_directory = PathOf(request->frames_dir);
  video.latents_directory = PathOf(request->latents_dir);
  if (request->has_manifest)
    video.source_manifest = PathOf(request->manifest);
  video.prompt = Native(request->prompt);
  options.parameters_path = PathOf(request->parameters);
  options.telemetry_path = PathOf(request->report);
  options.profile = request->profile;
  overrides.preset = Native(request->preset);
  if (request->has_selected_frames)
    overrides.selected_frames = Native(request->selected_frames);
  overrides.kernel = Native(request->kernel);
  overrides.width = Override(request->width);
  overrides.height = Override(request->height);
  overrides.output_width = Override(request->output_width);
  overrides.output_height = Override(request->output_height);
  overrides.frames = Override(request->frames);
  overrides.steps = Override(request->steps);
  overrides.blocks = Override(request->blocks);
  overrides.reuse = Override(request->reuse);
  overrides.no_audio = request->no_audio;
  overrides.no_mux = request->no_mux;
  const int code = gufo::cli::RunVideo(std::move(arguments), print_usage);
  Flush();
  return code;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::vector<std::string> utf8;
  utf8.reserve(static_cast<std::size_t>(argc));
  for (const char* arg : std::span(argv, static_cast<std::size_t>(argc)))
    utf8.push_back(Utf8(arg));
  std::vector<GufoCliBytes> args;
  args.reserve(utf8.size());
  for (const auto& arg : utf8)
    args.push_back(Bytes(arg));
  const gufo::ext::extension_host::Config extension_config;
  const gufo::ext::extension_host::Host extension_host(extension_config);
  const std::string eval_installed_data = EvalInstalledData();
  const GufoCliHost host{
      .release_version = Bytes(kGufoReleaseVersion),
      .revision = Bytes(kGufoRevision),
      .eval_source_data = Bytes(kEvalSourceData),
      .eval_installed_data = Bytes(eval_installed_data),
      .print_banner = PrintBanner,
      .print_extension_diagnostics = PrintExtensionDiagnostics,
      .prompt = Prompt,
      .chat = Chat,
      .bench = Bench,
      .diagnose = Diagnose,
      .probe = Probe,
      .extension_config = extension_config.get(),
      .extension_host = extension_host.get(),
      .disable_extension_modules = DisableExtensionModules,
      .open_registry = gufo::cli::OpenRegistry,
      .close_registry = gufo::cli::CloseRegistry,
      .provider_options = gufo::cli::ListProviderOptions,
      .parse_float = gufo::cli::ParseFloat,
      .decide = Decide,
      .transcribe = Transcribe,
      .speak = Speak,
      .video = Video,
      .parse_float_chars = gufo::cli::ParseFloatChars,
      .prepare_serve_process = PrepareServe,
      .serve = Serve,
  };
  Flush();
  return gufo_cli_main(args.data(), args.size(), &host);
}
