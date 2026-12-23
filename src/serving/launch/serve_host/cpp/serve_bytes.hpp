#ifndef GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_

// Text and paths as they cross the C interface of a Rust service or launcher.
// Header-only: the services do not link the launch code.
#include <gufo/serve_host.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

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

/// The served names, primary first, as the C interface takes them. The ranges
/// point into both arguments, which must outlive every use of the result.
inline std::vector<GufoServeBytes> ServedNameBytes(
    const std::string& model_id, const std::vector<std::string>& aliases) {
  std::vector<GufoServeBytes> names{ServeBytes(model_id)};
  for (const auto& alias : aliases)
    names.push_back(ServeBytes(alias));
  return names;
}
std::vector<GufoServeBytes> ServedNameBytes(
    const std::string&&, const std::vector<std::string>&) = delete;
std::vector<GufoServeBytes> ServedNameBytes(
    const std::string&, const std::vector<std::string>&&) = delete;
std::vector<GufoServeBytes> ServedNameBytes(
    const std::string&&, const std::vector<std::string>&&) = delete;

/// Collects what a Rust service writes, one item per call.
struct ServeSink {
  std::vector<std::string> items;
  core::ffi::CallbackFailure failure;

  static void Write(void* context, const std::uint8_t* data,
                    std::size_t len) noexcept {
    core::ffi::Call<ServeSink>(context, [&](ServeSink& sink) {
      sink.items.emplace_back(ServeText({data, len}));
    });
  }

  /// Throws unless the call that wrote here succeeded.
  void Check(bool written) const {
    failure.Rethrow();
    if (!written)
      throw std::logic_error("Rust serving service failed internally");
  }
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_BYTES_HPP_
