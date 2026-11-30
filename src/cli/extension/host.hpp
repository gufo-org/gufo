#pragma once

// What the Rust `gufo extension` command (src/core/extension_manager) asks
// of C++: the callbacks of include/gufo/extension_manager.h over the
// platform layer, SHA-256, the HTTPS transport, modules.cpp and the
// extension registry.

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "gufo/extension_manager.h"

namespace gufo::cli::extension_host {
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
  GufoExtensionConfig config_{};
};

// The host callbacks. Holds the store lock until destroyed. Rethrow() after
// each call: a callback records an exception other than std::exception.
class Host {
public:
  Host();
  ~Host();
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;
  const GufoExtensionHost* get() const;
  void Rethrow() const;

  // Defined in host.cpp, where the callbacks reach it through the context.
  struct State;

private:
  std::unique_ptr<State> state_;
};
}  // namespace gufo::cli::extension_host
