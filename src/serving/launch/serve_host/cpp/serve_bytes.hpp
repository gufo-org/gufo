#ifndef GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_

// Text and paths as they cross the C interface of a Rust service or launcher.
// Header-only: the services do not link the launch code.
#include <gufo/serve_host.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace gufo::server {

inline GufoServeBytes ServeBytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

inline std::string_view ServeText(GufoServeBytes bytes) {
  return bytes.len == 0
             ? std::string_view()
             : std::string_view(reinterpret_cast<const char*>(bytes.data),
                                bytes.len);
}

/// A path as it crosses the C interface: native bytes on POSIX, UTF-8 on
/// Windows.
inline std::string ServePathBytes(const std::filesystem::path& path) {
  const auto text = path.u8string();
  return {reinterpret_cast<const char*>(text.data()), text.size()};
}

inline std::filesystem::path ServePathOf(GufoServeBytes bytes) {
  const auto text = ServeText(bytes);
  return std::filesystem::path(std::u8string(
      reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_
