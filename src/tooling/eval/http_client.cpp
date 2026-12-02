#include "src/tooling/eval/http_client.hpp"

#include <gufo/http_client.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::eval {
namespace {

constexpr std::uint64_t kMaximumResponseBytes = std::uint64_t{64} << 20;
constexpr std::chrono::milliseconds kConnectAndGetTimeout{30000};

GufoHttpBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

HttpClient::HttpClient(std::string base_url, std::string bearer_token,
                       std::chrono::milliseconds request_timeout)
    : base_url_(NormalizeBaseUrl(std::move(base_url))),
      bearer_token_(std::move(bearer_token)),
      request_timeout_(request_timeout) {
  if (request_timeout.count() <= 0 || request_timeout.count() > LONG_MAX)
    throw std::invalid_argument(
        "eval request timeout must be positive and bounded");
}

HttpResult HttpClient::Get(std::string_view relative_path) const {
  return Request("GET", relative_path, "");
}

HttpResult HttpClient::PostJson(std::string_view relative_path,
                                std::string_view body) const {
  return Request("POST", relative_path, body);
}

HttpResult HttpClient::Request(std::string_view method,
                               std::string_view relative_path,
                               std::string_view body) const {
  HttpResult result;
  std::string url = base_url_;
  if (relative_path.empty() || relative_path.front() != '/')
    url.push_back('/');
  url.append(relative_path);
  const bool post = method == "POST";
  std::vector<GufoHttpHeader> headers{
      {Bytes("User-Agent"), Bytes("gufo-eval/1")},
      {Bytes("Accept"), Bytes("application/json")}};
  if (post)
    headers.push_back({Bytes("Content-Type"), Bytes("application/json")});
  const std::string authorization = "Bearer " + bearer_token_;
  if (!bearer_token_.empty())
    headers.push_back({Bytes("Authorization"), Bytes(authorization)});
  // Non-streaming completions may remain silent while generating 16K tokens.
  // Bound the whole transfer, including a server that trickles partial bytes.
  const auto timeout = post ? request_timeout_
                            : std::min(request_timeout_, kConnectAndGetTimeout);
  const GufoHttpRequest request(post ? GUFO_HTTP_POST : GUFO_HTTP_GET,
                                Bytes(url), headers.data(), headers.size(),
                                Bytes(body), kConnectAndGetTimeout.count(),
                                timeout.count(), kMaximumResponseBytes);
  std::pair<std::string*, core::ffi::CallbackFailure> sink{&result.body, {}};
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
  const auto started = std::chrono::steady_clock::now();
  const std::int32_t code =
      gufo_http_fetch(&request, append, &sink, &status, &error);
  result.elapsed_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started)
                          .count();
  sink.second.Rethrow();
  result.transport_ok = code == GUFO_HTTP_OK;
  result.status_code = status;
  if (!result.transport_ok) {
    result.body.clear();
    result.transport_code = code == GUFO_HTTP_FAILED ? error : "internal_error";
  }
  return result;
}

bool ValidateBaseUrl(std::string_view base_url, std::string* error) {
  const bool http = base_url.starts_with("http://");
  const bool https = base_url.starts_with("https://");
  if (!http && !https) {
    SetError(error, "--base-url must use http:// or https://");
    return false;
  }
  if (base_url.find('?') != std::string_view::npos ||
      base_url.find('#') != std::string_view::npos) {
    SetError(error, "--base-url must not contain a query or fragment");
    return false;
  }
  const std::size_t authority_start = base_url.find("://") + 3;
  const std::size_t authority_end = base_url.find('/', authority_start);
  const std::string_view authority =
      base_url.substr(authority_start, authority_end - authority_start);
  if (authority.empty()) {
    SetError(error, "--base-url is missing a host");
    return false;
  }
  if (authority.find('@') != std::string_view::npos) {
    SetError(error, "--base-url must not embed credentials");
    return false;
  }
  return true;
}

std::string NormalizeBaseUrl(std::string base_url) {
  while (!base_url.empty() && base_url.back() == '/') {
    base_url.pop_back();
  }
  return base_url;
}

}  // namespace gufo::eval
