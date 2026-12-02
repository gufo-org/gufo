#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/cli.h"
#include "src/cli/banner.hpp"
#include "src/cli/bench/bench.hpp"
#include "src/cli/decide/decide.hpp"
#include "src/cli/diagnose/diagnose.h"
#include "src/cli/extension_diagnostics.hpp"
#include "src/cli/prompt/prompt.hpp"
#include "src/cli/serve/serve.hpp"
#include "src/cli/speak/speak.hpp"
#include "src/cli/transcribe/transcribe.hpp"
#include "src/cli/video/video.hpp"
#include "src/ext/extension_host/extension_host.hpp"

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

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// Windows passes argv in the ANSI code page, while the dispatcher and the
// extension crate read UTF-8: arguments cross as UTF-8 and C++ commands get
// them back in the native encoding. On POSIX both conversions keep the bytes.
std::string Utf8(const char* arg) {
  return gufo::ext::extension_host::PathBytes(std::filesystem::path(arg));
}

std::vector<std::string> Strings(const GufoCliBytes* args, std::size_t count) {
  std::vector<std::string> strings;
  strings.reserve(count);
  for (const auto& arg : std::span(args, count))
    strings.push_back(gufo::ext::extension_host::PathOf(
                          {reinterpret_cast<const char*>(arg.data), arg.len})
                          .string());
  return strings;
}

std::vector<const char*> Pointers(const std::vector<std::string>& strings) {
  std::vector<const char*> pointers;
  pointers.reserve(strings.size());
  for (const auto& arg : strings)
    pointers.push_back(arg.c_str());
  return pointers;
}

// Rust writes to the same streams after the callback returns.
void Flush() {
  std::cout.flush();
  std::cerr.flush();
  std::fflush(stdout);
  std::fflush(stderr);
}

// A command exception escapes the callback as it escaped `main` before:
// noexcept turns it into std::terminate instead of unwinding through Rust.
template<int (*Run)(std::span<const char* const>)>
std::int32_t Command(const GufoCliBytes* args, std::size_t count) noexcept {
  const auto strings = Strings(args, count);
  const auto pointers = Pointers(strings);
  const int code = Run(pointers);
  Flush();
  return code;
}

// `gufo diagnose` sees its own name first, as before the dispatcher.
std::int32_t Diagnose(const GufoCliBytes* args, std::size_t count) noexcept {
  auto strings = Strings(args, count);
  strings.insert(strings.begin(), "diagnose");
  const auto pointers = Pointers(strings);
  const int code = gufo::cli::RunDiagnose(pointers);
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
  const GufoCliHost host{
      .release_version = Bytes(kGufoReleaseVersion),
      .revision = Bytes(kGufoRevision),
      .eval_source_data = Bytes(kEvalSourceData),
      .eval_installed_data = Bytes(kEvalInstalledData),
      .print_banner = PrintBanner,
      .print_extension_diagnostics = PrintExtensionDiagnostics,
      .serve = Command<gufo::cli::RunServe>,
      .prompt = Command<gufo::cli::RunPrompt>,
      .chat = Command<gufo::cli::RunChat>,
      .bench = Command<gufo::cli::RunBench>,
      .video = Command<gufo::cli::RunVideo>,
      .transcribe = Command<gufo::cli::RunTranscribe>,
      .speak = Command<gufo::cli::RunSpeak>,
      .decide = Command<gufo::cli::RunDecide>,
      .diagnose = Diagnose,
      .probe = Command<gufo::cli::RunProbe>,
      .extension_config = extension_config.get(),
      .extension_host = extension_host.get(),
      .disable_extension_modules = DisableExtensionModules,
  };
  Flush();
  return gufo_cli_main(args.data(), args.size(), &host);
}
