#pragma once

// What the Rust `gufo extension` and `gufo model` commands
// (src/ext/extension_manager) ask of C++: the callbacks of
// include/gufo/extension_manager.h over the platform layer, the module
// checks of extension_modules.cpp, the built-in extension registry and the
// model sources. gufo-cli runs the commands with them.

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "gufo/extension_manager.h"

namespace gufo::ext::extension_host {
GufoExtensionBytes Bytes(std::string_view text);
std::string_view Text(GufoExtensionBytes bytes);
// Paths cross the interface as path::u8string().
std::filesystem::path PathOf(std::string_view bytes);
std::string PathBytes(const std::filesystem::path& path);

// Throws what a call that did not return OK reported: `message` for
// REJECTED, std::bad_alloc for NO_MEMORY.
void Check(GufoExtensionStatus status, const std::string& message);

// This gufo as the command sees it.
class Config {
public:
  Config();
  Config(const Config&) = delete;
  Config& operator=(const Config&) = delete;
  const GufoExtensionConfig* get() const { return &config_; }

private:
  std::string user_data_directory_;
  std::string user_cache_directory_;
  GufoExtensionConfig config_{};
};

// The host callbacks. Holds the store lock until destroyed. A callback turns
// a std::exception into HOST_FAILED with its text; any other exception ends
// the process, as it ended the C++ commands.
class Host {
public:
  explicit Host(const Config& config);
  ~Host();
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;
  const GufoExtensionHost* get() const;

  // Defined in extension_host.cpp, where the callbacks reach it through the
  // context.
  struct State;

private:
  std::unique_ptr<State> state_;
};

// `gufo extension` manages the store without loading it: the built-in
// registries stop loading installed modules.
void DisableModules();
}  // namespace gufo::ext::extension_host
