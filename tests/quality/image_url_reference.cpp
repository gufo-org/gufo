// Frozen copy of the curl image download src/core/image.cpp replaced in
// #1510. Only the address filter changed: it comes from the caller, through
// CURLOPT_OPENSOCKETDATA, instead of IsPublicImageAddress.
#include "tests/quality/image_url_reference.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/core/platform/socket.hpp"

namespace gufo::core::reference {

std::vector<std::uint8_t> FetchMediaUrl(std::string_view url,
                                        ImageReadBudget& budget,
                                        AddressFilter allow) {
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count();
  if (!url.starts_with("https://") || url.size() > 8192) {
    throw std::invalid_argument(
        "image URL must use HTTPS or a base64 data URL");
  }
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl)
    throw std::runtime_error("cannot initialize image download");
  std::vector<std::uint8_t> bytes;
  const std::string address(url);
  const auto set = [&](CURLoption option, auto value) {
    if (curl_easy_setopt(curl.get(), option, value) != CURLE_OK)
      throw std::runtime_error("cannot configure image download");
  };
  set(CURLOPT_URL, address.c_str());
  set(CURLOPT_PROTOCOLS_STR, "https");
  set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
  set(CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
  // A proxy would hide the destination address from our socket callback.
  set(CURLOPT_PROXY, "");
  set(CURLOPT_FOLLOWLOCATION, 1L);
  set(CURLOPT_MAXREDIRS, 3L);
  set(CURLOPT_TIMEOUT_MS, static_cast<long>(remaining_ms));
  set(CURLOPT_CONNECTTIMEOUT_MS,
      std::min(5000L, static_cast<long>(remaining_ms)));
  set(CURLOPT_NOSIGNAL, 1L);
  set(CURLOPT_FAILONERROR, 1L);
  set(CURLOPT_MAXFILESIZE_LARGE,
      static_cast<curl_off_t>(budget.remaining_bytes));
  set(CURLOPT_OPENSOCKETDATA, &allow);
  set(
      CURLOPT_OPENSOCKETFUNCTION,
      +[](void* filter, curlsocktype purpose,
          curl_sockaddr* endpoint) -> curl_socket_t {
        if (purpose != CURLSOCKTYPE_IPCXN)
          return CURL_SOCKET_BAD;
        std::span<const std::uint8_t> ip;
        if (endpoint->family == AF_INET &&
            endpoint->addrlen >= sizeof(sockaddr_in)) {
          const auto* v4 =
              reinterpret_cast<const sockaddr_in*>(&endpoint->addr);
          ip = {reinterpret_cast<const std::uint8_t*>(&v4->sin_addr), 4};
        } else if (endpoint->family == AF_INET6 &&
                   endpoint->addrlen >= sizeof(sockaddr_in6)) {
          const auto* v6 =
              reinterpret_cast<const sockaddr_in6*>(&endpoint->addr);
          if (v6->sin6_scope_id != 0)
            return CURL_SOCKET_BAD;
          ip = {reinterpret_cast<const std::uint8_t*>(&v6->sin6_addr), 16};
        }
        if (!(*static_cast<AddressFilter*>(filter))(ip))
          return CURL_SOCKET_BAD;
        return ::socket(endpoint->family,
                        endpoint->socktype | platform::kSocketCloexec,
                        endpoint->protocol);
      });
  struct Download {
    std::vector<std::uint8_t>& bytes;
    ImageReadBudget& budget;
  } download{bytes, budget};
  set(CURLOPT_WRITEDATA, &download);
  set(
      CURLOPT_WRITEFUNCTION,
      +[](char* data, std::size_t size, std::size_t count,
          void* opaque) -> std::size_t {
        auto& state = *static_cast<Download*>(opaque);
        auto& output = state.bytes;
        if (size != 0 && count > state.budget.remaining_bytes / size) {
          return 0;
        }
        const std::size_t length = size * count;
        state.budget.remaining_bytes -= length;
        try {
          output.insert(output.end(), data, data + length);
        } catch (...) {
          return 0;
        }
        return length;
      });
  if (curl_easy_perform(curl.get()) != CURLE_OK || bytes.empty()) {
    throw std::invalid_argument(
        "cannot download image within size/time limits");
  }
  return bytes;
}

}  // namespace gufo::core::reference
