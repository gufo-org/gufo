// Runs one request through the frozen curl client and then the Rust client,
// in one process and one environment, and prints both results as one JSON
// line for tests/quality/http_client_parity.py.
//
// http_client_parity eval BASE_URL PATH GET|POST BODY_FILE TIMEOUT_MS TOKEN
// http_client_parity image URL BUDGET_BYTES TIMEOUT_MS
//   Either may end with rust-only. Images may come only from 127.0.0.1.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/image_fetch.hpp"
#include "src/eval/http_client.hpp"
#include "tests/quality/eval_http_client_reference.hpp"
#include "tests/quality/image_url_reference.hpp"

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

template<class Client>
std::string Run(const Client& client, std::string_view method,
                std::string_view path, std::string_view body) {
  return Json(method == "POST" ? client.PostJson(path, body)
                               : client.Get(path));
}

bool Loopback(std::span<const std::uint8_t> address) noexcept {
  return address.size() == 4 && address[0] == 127 && address[1] == 0 &&
         address[2] == 0 && address[3] == 1;
}

template<class Fetch>
std::string Image(Fetch fetch, char** argv) {
  gufo::core::ImageReadBudget budget;
  budget.remaining_bytes = std::stoull(argv[3]);
  budget.deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(std::stoll(argv[4]));
  try {
    const auto bytes = fetch(argv[2], budget, Loopback);
    return "{\"ok\":true" + Body(bytes) +
           ",\"remaining\":" + std::to_string(budget.remaining_bytes) + "}";
  } catch (const std::exception& error) {
    return "{\"ok\":false,\"error\":" + Quoted(error.what()) + "}";
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view profile = argc > 1 ? argv[1] : "";
  const int fixed = profile == "eval" ? 8 : profile == "image" ? 5 : 0;
  if (fixed == 0 || (argc != fixed && argc != fixed + 1)) {
    std::cerr << "usage: http_client_parity eval BASE_URL PATH GET|POST "
                 "BODY_FILE TIMEOUT_MS TOKEN [rust-only]\n"
                 "       http_client_parity image URL BUDGET_BYTES "
                 "TIMEOUT_MS [rust-only]\n";
    return 2;
  }
  const bool reference = argc == fixed;
  std::string expected = "null", rust;
  if (profile == "image") {
    if (reference)
      expected = Image(gufo::core::reference::FetchMediaUrl, argv);
    rust = Image(gufo::core::FetchMediaUrl, argv);
  } else {
    std::ifstream file(argv[5], std::ios::binary);
    const std::string body{std::istreambuf_iterator<char>(file), {}};
    const std::chrono::milliseconds timeout(std::stoll(argv[6]));
    if (reference)
      expected =
          Run(gufo::eval::reference::HttpClient(argv[2], argv[7], timeout),
              argv[4], argv[3], body);
    rust = Run(gufo::eval::HttpClient(argv[2], argv[7], timeout), argv[4],
               argv[3], body);
  }
  std::cout << "{\"reference\":" << expected << ",\"rust\":" << rust << "}\n";
}
