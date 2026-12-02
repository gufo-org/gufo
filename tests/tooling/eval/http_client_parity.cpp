// Runs one request with the settings of the `gufo eval` client
// (src/tooling/eval/src/client.rs) or through the image URL download and
// prints the result as one JSON line for
// tests/tooling/eval/http_client_parity.py.
//
// http_client_parity eval BASE_URL PATH GET|POST BODY_FILE TIMEOUT_MS TOKEN
// http_client_parity image URL BUDGET_BYTES TIMEOUT_MS
//   [public]
//   Images may come only from 127.0.0.1, or with `public` only from public
//   addresses.
#include <gufo/http_client.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/image/image_fetch.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace {

std::string Quoted(std::string_view text) {
  std::string quoted = "\"";
  for (const char c : text)
    quoted += c == '"' || c == '\\' || c < ' ' ? '?' : c;
  return quoted + "\"";
}

std::string Body(std::span<const std::uint8_t> bytes) {
  return ",\"body_sha256\":\"" + gufo::crypto::Sha256Hex(bytes) +
         "\",\"body_length\":" + std::to_string(bytes.size());
}

template<class Result>
std::string Json(const Result& result) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(result.body.data());
  return std::string("{\"transport_ok\":") +
         (result.transport_ok ? "true" : "false") +
         ",\"status_code\":" + std::to_string(result.status_code) +
         Body(std::span(bytes, result.body.size())) +
         ",\"transport_code\":" + Quoted(result.transport_code) + "}";
}

struct EvalResult {
  bool transport_ok{false};
  long status_code{0};
  std::string body;
  std::string transport_code;
};

GufoHttpBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// One request as the `gufo eval` client sends it: the base URL without
// trailing slashes, its headers, a 30 s connect limit (also capping a whole
// GET), no redirects and at most 64 MiB of body. Keep in step with
// src/tooling/eval/src/client.rs.
EvalResult Eval(std::string base_url, std::string_view method,
                std::string_view path, std::string_view body,
                std::chrono::milliseconds timeout, const std::string& token) {
  constexpr std::chrono::milliseconds kConnectAndGet{30000};
  while (!base_url.empty() && base_url.back() == '/')
    base_url.pop_back();
  std::string url = base_url;
  if (path.empty() || path.front() != '/')
    url.push_back('/');
  url.append(path);
  const bool post = method == "POST";
  std::vector<GufoHttpHeader> headers{
      {Bytes("User-Agent"), Bytes("gufo-eval/1")},
      {Bytes("Accept"), Bytes("application/json")}};
  if (post)
    headers.push_back({Bytes("Content-Type"), Bytes("application/json")});
  const std::string authorization = "Bearer " + token;
  if (!token.empty())
    headers.push_back({Bytes("Authorization"), Bytes(authorization)});
  const auto total = post ? timeout : std::min(timeout, kConnectAndGet);
  const GufoHttpRequest request(post ? GUFO_HTTP_POST : GUFO_HTTP_GET,
                                Bytes(url), headers.data(), headers.size(),
                                Bytes(body), kConnectAndGet.count(),
                                total.count(), std::uint64_t{64} << 20,
                                /*flags=*/0, /*max_redirects=*/0,
                                /*head=*/nullptr, /*allow_address=*/nullptr,
                                /*low_speed_bytes=*/0,
                                /*low_speed_seconds=*/0, /*cancelled=*/nullptr);
  EvalResult result;
  std::pair<std::string*, gufo::core::ffi::CallbackFailure> sink{&result.body,
                                                                 {}};
  const GufoHttpBodySink append = [](void* context, const std::uint8_t* data,
                                     std::size_t len) noexcept {
    auto& state = *static_cast<decltype(sink)*>(context);
    return state.second.Guard(1, [&] {
      state.first->append(reinterpret_cast<const char*>(data), len);
      return 0;
    });
  };
  std::uint16_t status = 0;
  const char* error = nullptr;
  const std::int32_t code =
      gufo_http_fetch(&request, append, &sink, &status, &error);
  sink.second.Rethrow();
  result.transport_ok = code == GUFO_HTTP_OK;
  result.status_code = status;
  if (!result.transport_ok) {
    result.body.clear();
    result.transport_code = code == GUFO_HTTP_FAILED ? error : "internal_error";
  }
  return result;
}

bool Loopback(std::span<const std::uint8_t> address) noexcept {
  return address.size() == 4 && address[0] == 127 && address[1] == 0 &&
         address[2] == 0 && address[3] == 1;
}

// `public` reads through ReadImageUrl, which allows public addresses only.
std::string Image(char** argv, bool public_only) {
  gufo::core::ImageReadBudget budget;
  budget.remaining_bytes = std::stoull(argv[3]);
  budget.deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(std::stoll(argv[4]));
  try {
    const auto bytes =
        public_only ? gufo::core::ReadImageUrl(argv[2], budget)
                    : gufo::core::FetchMediaUrl(argv[2], budget, Loopback);
    return "{\"ok\":true" + Body(bytes) +
           ",\"remaining\":" + std::to_string(budget.remaining_bytes) + "}";
  } catch (const std::exception& error) {
    return "{\"ok\":false,\"error\":" + Quoted(error.what()) + "}";
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view profile = argc > 1 ? argv[1] : "";
  const bool image = profile == "image" && (argc == 5 || argc == 6);
  if (!(profile == "eval" && argc == 8) && !image) {
    std::cerr
        << "usage: http_client_parity eval BASE_URL PATH GET|POST "
           "BODY_FILE TIMEOUT_MS TOKEN\n"
           "       http_client_parity image URL BUDGET_BYTES TIMEOUT_MS\n";
    return 2;
  }
  if (profile == "image") {
    std::cout << Image(argv, argc == 6 && std::string_view(argv[5]) == "public")
              << "\n";
    return 0;
  }
  std::ifstream file(argv[5], std::ios::binary);
  const std::string body{std::istreambuf_iterator<char>(file), {}};
  const std::chrono::milliseconds timeout(std::stoll(argv[6]));
  std::cout << Json(Eval(argv[2], argv[4], argv[3], body, timeout, argv[7]))
            << "\n";
}
