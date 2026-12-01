#include "src/cli/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/extension_manager.h"
#include "src/cli/extension/host.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::cli {
namespace {
using extension_host::Bytes;
using extension_host::Text;

std::vector<GufoExtensionBytes> Views(const std::vector<std::string>& args) {
  std::vector<GufoExtensionBytes> views;
  for (const auto& arg : args)
    views.push_back(Bytes(arg));
  return views;
}
}  // namespace

// The command runs in Rust (src/core/extension_manager); it prints its own
// usage, results and `Error: ...` lines through the host, which runs the
// Hugging Face transfer (download.cpp) and the model sources.
int RunModel(std::span<const char* const> args) {
  try {
    std::vector<GufoExtensionBytes> arguments;
    for (const char* arg : args)
      arguments.push_back(Bytes({arg, std::strlen(arg)}));
    const extension_host::Config config;
    const extension_host::Host host;
    std::int32_t exit_code = 1;
    const auto status = gufo_model_run(arguments.data(), arguments.size(),
                                       config.get(), host.get(), &exit_code);
    host.Rethrow();
    if (status == GUFO_EXTENSION_OK)
      return exit_code;
    if (status == GUFO_EXTENSION_NO_MEMORY)
      throw std::bad_alloc();
    std::cerr << "Error: internal error in gufo model\n";
    return 1;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}

std::vector<std::string> ResolveModelArguments(
    std::span<const char* const> args) {
  std::vector<std::string> resolved(args.begin(), args.end());
  // Only a command line with a --model value enters Rust.
  if (resolved.size() < 3 || resolved[1] == "model" ||
      resolved[1] == "extension" || resolved[1] == "help" ||
      std::none_of(resolved.begin() + 2, resolved.end(), [](const auto& arg) {
        return arg == "--model" || arg == "-m" || arg.starts_with("--model=");
      }))
    return resolved;
  // The crate reads paths as UTF-8; commands keep the native encoding.
  std::vector<std::string> utf8;
  for (const auto& arg : resolved)
    utf8.push_back(extension_host::PathBytes(std::filesystem::path(arg)));
  const auto views = Views(utf8);
  struct Replacer {
    std::vector<std::string>* resolved;
    std::string message;
    core::ffi::CallbackFailure failure;
  } replacer{&resolved, {}, {}};
  const extension_host::Config config;
  const extension_host::Host host;
  const auto status = gufo_model_resolve_arguments(
      views.data(), views.size(), config.get(), host.get(),
      [](void* context, std::size_t index, GufoExtensionBytes value) noexcept {
        auto& replacer = *static_cast<Replacer*>(context);
        return replacer.failure.Guard(1, [&] {
          (*replacer.resolved)[index] =
              extension_host::PathOf(Text(value)).string();
          return 0;
        });
      },
      [](void* context, const std::uint8_t* data, std::size_t len) noexcept {
        auto& replacer = *static_cast<Replacer*>(context);
        replacer.failure.Guard([&] { replacer.message = Text({data, len}); });
      },
      &replacer);
  host.Rethrow();
  replacer.failure.Rethrow();
  if (status == GUFO_EXTENSION_REJECTED)
    throw std::runtime_error(replacer.message);
  if (status == GUFO_EXTENSION_NO_MEMORY)
    throw std::bad_alloc();
  if (status != GUFO_EXTENSION_OK)
    throw std::runtime_error("internal error in gufo model");
  return resolved;
}

}  // namespace gufo::cli
