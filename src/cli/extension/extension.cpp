#include "src/cli/extension/extension.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

#include "gufo/extension_manager.h"
#include "src/cli/extension/host.hpp"
#include "src/cli/extension/modules.hpp"

namespace gufo::cli {
// The command runs in Rust (src/core/extension_manager); it prints its own
// usage, results and `Error: ...` lines through the host.
int RunExtension(std::span<const char* const> args) {
  extension_modules::Disable();
  try {
    std::vector<GufoExtensionBytes> arguments;
    for (const char* arg : args)
      arguments.push_back(extension_host::Bytes({arg, std::strlen(arg)}));
    const extension_host::Config config;
    const extension_host::Host host;
    std::int32_t exit_code = 1;
    const auto status =
        gufo_extension_run(arguments.data(), arguments.size(), config.get(),
                           host.get(), &exit_code);
    host.Rethrow();
    if (status == GUFO_EXTENSION_OK)
      return exit_code;
    if (status == GUFO_EXTENSION_NO_MEMORY)
      throw std::bad_alloc();
    std::cerr << "Error: internal error in gufo extension\n";
    return 1;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
}  // namespace gufo::cli
