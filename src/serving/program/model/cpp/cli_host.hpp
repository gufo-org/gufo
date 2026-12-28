#ifndef GUFO_CLI_CLI_HOST_HPP_
#define GUFO_CLI_CLI_HOST_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "gufo/ext/video.hpp"
#include "src/runtime/sampling/sampling.hpp"

// What the C++ side gives the Rust dispatcher (include/gufo/cli.h) beyond
// program_host.cpp: the registry and provider options callbacks, and
// the conversions of its typed requests into the commands'
// options.

// The registry a command opens before reading its command line.
struct GufoCliRegistry {
  gufo::ext::Registry registry;
};

namespace gufo::cli {

GufoCliRegistry* OpenRegistry() noexcept;
void CloseRegistry(GufoCliRegistry* registry) noexcept;
// The declarations of providers that apply to `command`.
void ListProviderOptions(GufoCliRegistry* registry, GufoCliBytes command,
                         void* context, GufoCliProviderOptionFn add) noexcept;

// Rust writes to the same streams after a callback returns.
void FlushOutput();

// Gives `out` the text or the failure, after what C++ printed. `Fail` returns
// false, as a failed call does.
void Give(const GufoCliOut& out, std::string_view text);
bool Fail(const GufoCliOut& out, std::int32_t status, std::string_view message);

// Values cross as UTF-8 and reach the commands in the native encoding, as
// the arguments do.
std::string_view View(GufoCliBytes bytes);
std::filesystem::path PathOf(GufoCliBytes bytes);
std::string Native(GufoCliBytes bytes);
std::vector<std::string> Strings(const GufoCliBytes* items, std::size_t count);

// Each `Set` keeps `target` when the option was not set.
template<typename T>
void Set(const GufoCliUnsigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

template<typename T>
void Set(const GufoCliSigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

void Set(const GufoCliFloat& option, float* target);
void Set(const GufoCliString& option, std::string* target);
void Set(const GufoCliString& option, std::filesystem::path* target);
// The sampling options set, and which ones the command line supplied.
ext::TextLoraOptions TextLoraOf(const GufoCliLora& options);
std::vector<ext::VideoLora> VideoLorasOf(const GufoCliLoraFile* files,
                                         std::size_t count);
void SetSampling(const GufoCliSampling& options,
                 sampling::SamplingConfig* config,
                 sampling::SamplingOverrides* supplied);

// What the command line set, over the defaults.
[[nodiscard]] ext::TextPromptOptions PromptOptionsOf(
    const GufoCliTextRequest& request);
[[nodiscard]] ext::TextBenchOptions BenchOptionsOf(
    const GufoCliBenchRequest& request);

}  // namespace gufo::cli

#endif  // GUFO_CLI_CLI_HOST_HPP_
