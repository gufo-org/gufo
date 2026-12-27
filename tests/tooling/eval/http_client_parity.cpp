// Runs one request of the `gufo eval` client
// (src/tooling/eval/src/client.rs) or through the image URL download and
// prints the result as one JSON line for
// tests/tooling/eval/http_client_parity.py.
//
// http_client_parity eval BASE_URL PATH GET|POST BODY_FILE TIMEOUT_MS TOKEN
// http_client_parity image URL BUDGET_BYTES TIMEOUT_MS
#include <gufo/eval_client_testing.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/image/image.hpp"
#include "src/platform/crypto/sha256.hpp"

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

GufoEvalBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string Text(GufoEvalBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

// One request of the `gufo eval` client itself.
EvalResult Eval(std::string_view base_url, std::string_view method,
                std::string_view path, std::string_view body,
                std::chrono::milliseconds timeout, std::string_view token) {
  const GufoEvalRequest request{
      Bytes(base_url), Bytes(token),
      Bytes(path),     method == "POST",
      Bytes(body),     static_cast<std::uint64_t>(timeout.count())};
  std::optional<EvalResult> result;
  gufo_eval_client_request(
      &request,
      [](void* context, const GufoEvalResult* found) {
        *static_cast<std::optional<EvalResult>*>(context) =
            EvalResult{found->transport_ok, found->status_code,
                       Text(found->body), Text(found->transport_code)};
      },
      &result);
  if (!result)
    throw std::runtime_error("the eval client refused the request");
  return *std::move(result);
}

std::string Image(char** argv) {
  gufo::core::ImageReadBudget budget;
  budget.remaining_bytes = std::stoull(argv[3]);
  budget.deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(std::stoll(argv[4]));
  try {
    const auto bytes = gufo::core::ReadImageUrl(argv[2], budget);
    return "{\"ok\":true" + Body(bytes) +
           ",\"remaining\":" + std::to_string(budget.remaining_bytes) + "}";
  } catch (const std::exception& error) {
    return "{\"ok\":false,\"error\":" + Quoted(error.what()) + "}";
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view profile = argc > 1 ? argv[1] : "";
  const bool image = profile == "image" && argc == 5;
  if (!(profile == "eval" && argc == 8) && !image) {
    std::cerr
        << "usage: http_client_parity eval BASE_URL PATH GET|POST "
           "BODY_FILE TIMEOUT_MS TOKEN\n"
           "       http_client_parity image URL BUDGET_BYTES TIMEOUT_MS\n";
    return 2;
  }
  if (profile == "image") {
    std::cout << Image(argv) << "\n";
    return 0;
  }
  std::ifstream file(argv[5], std::ios::binary);
  const std::string body{std::istreambuf_iterator<char>(file), {}};
  const std::chrono::milliseconds timeout(std::stoll(argv[6]));
  std::cout << Json(Eval(argv[2], argv[4], argv[3], body, timeout, argv[7]))
            << "\n";
}
