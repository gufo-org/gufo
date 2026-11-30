// Runs one request through the frozen curl client and then the Rust client,
// in one process and one environment, and prints both results as one JSON
// line for tests/quality/eval_http_client_parity.py.
//
// eval_http_client_parity BASE_URL PATH GET|POST BODY_FILE TIMEOUT_MS TOKEN
//   [rust-only]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>

#include "src/core/crypto/sha256.hpp"
#include "src/eval/http_client.hpp"
#include "tests/quality/eval_http_client_reference.hpp"

namespace {

template<class Result>
std::string Json(const Result& result) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(result.body.data());
  std::string code;
  for (const char c : result.transport_code)
    code += c == '"' || c == '\\' ? '?' : c;
  return std::string("{\"transport_ok\":") +
         (result.transport_ok ? "true" : "false") +
         ",\"status_code\":" + std::to_string(result.status_code) +
         ",\"body_sha256\":\"" +
         gufo::crypto::Sha256Hex(std::span(bytes, result.body.size())) +
         "\",\"body_length\":" + std::to_string(result.body.size()) +
         ",\"transport_code\":\"" + code + "\"}";
}

template<class Client>
std::string Run(const Client& client, std::string_view method,
                std::string_view path, std::string_view body) {
  return Json(method == "POST" ? client.PostJson(path, body)
                               : client.Get(path));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    std::cerr << "usage: eval_http_client_parity BASE_URL PATH GET|POST "
                 "BODY_FILE TIMEOUT_MS TOKEN [rust-only]\n";
    return 2;
  }
  std::ifstream file(argv[4], std::ios::binary);
  const std::string body{std::istreambuf_iterator<char>(file), {}};
  const std::chrono::milliseconds timeout(std::stoll(argv[5]));
  std::string reference = "null";
  if (argc == 7)
    reference =
        Run(gufo::eval::reference::HttpClient(argv[1], argv[6], timeout),
            argv[3], argv[2], body);
  const std::string rust =
      Run(gufo::eval::HttpClient(argv[1], argv[6], timeout), argv[3], argv[2],
          body);
  std::cout << "{\"reference\":" << reference << ",\"rust\":" << rust << "}\n";
}
