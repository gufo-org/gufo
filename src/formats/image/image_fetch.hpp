#ifndef GUFO_CORE_IMAGE_FETCH_HPP_
#define GUFO_CORE_IMAGE_FETCH_HPP_
// The HTTPS fetch behind ReadImageUrl, ReadAudioUrl and ReadVideoUrl.
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"

namespace gufo::core {

using AddressFilter = bool (*)(std::span<const std::uint8_t>) noexcept;
inline constexpr std::string_view kRemoteMediaDisabledError =
    "remote media URLs are disabled; use inline base64 or a data URL";
/// True when `url` is not an inline payload and should be rejected when remote
/// media is disabled. With `allow_raw_base64`, scheme-less raw base64 is
/// accepted while any non-`data:` scheme (e.g. `https:`, `http:`, `file:`) is
/// treated as remote.
[[nodiscard]] bool IsRemoteMediaUrl(std::string_view url,
                                    bool allow_raw_base64 = false) noexcept;
/// False while a server or test scope has disabled remote media URL fetches.
[[nodiscard]] bool RemoteMediaAllowed() noexcept;
/// Disables remote media URL fetches on the current thread while in scope.
/// Used per request by `HttpServer::dispatch_request` so concurrent in-process
/// servers remain isolated.
class ScopedThreadRemoteMediaDisable {
public:
  ScopedThreadRemoteMediaDisable() noexcept;
  ~ScopedThreadRemoteMediaDisable() noexcept;
  ScopedThreadRemoteMediaDisable(const ScopedThreadRemoteMediaDisable&) =
      delete;
  ScopedThreadRemoteMediaDisable& operator=(
      const ScopedThreadRemoteMediaDisable&) = delete;
  ScopedThreadRemoteMediaDisable(ScopedThreadRemoteMediaDisable&&) = delete;
  ScopedThreadRemoteMediaDisable& operator=(ScopedThreadRemoteMediaDisable&&) =
      delete;
};
/// Disables remote media URL fetches across the process while in scope.
/// Used by `gufo serve` alongside the per-request thread guard so background
/// worker threads spawned by extensions cannot bypass `--no-remote-media`.
class ScopedProcessRemoteMediaDisable {
public:
  ScopedProcessRemoteMediaDisable() noexcept;
  ~ScopedProcessRemoteMediaDisable() noexcept;
  ScopedProcessRemoteMediaDisable(const ScopedProcessRemoteMediaDisable&) =
      delete;
  ScopedProcessRemoteMediaDisable& operator=(
      const ScopedProcessRemoteMediaDisable&) = delete;
  ScopedProcessRemoteMediaDisable(ScopedProcessRemoteMediaDisable&&) = delete;
  ScopedProcessRemoteMediaDisable& operator=(
      ScopedProcessRemoteMediaDisable&&) = delete;
};
/// Downloads `url` within `budget`, connecting only to addresses `allow`
/// accepts; ReadImageUrl passes IsPublicImageAddress, tests a loopback filter.
[[nodiscard]] std::vector<std::uint8_t> FetchMediaUrl(std::string_view url,
                                                      ImageReadBudget& budget,
                                                      AddressFilter allow);

}  // namespace gufo::core
#endif
