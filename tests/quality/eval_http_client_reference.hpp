// Frozen copy of the curl client src/eval/http_client.hpp replaced in #1510;
// the parity test compares the Rust client against it.
#ifndef GUFO_TESTS_QUALITY_EVAL_HTTP_CLIENT_REFERENCE_HPP_
#define GUFO_TESTS_QUALITY_EVAL_HTTP_CLIENT_REFERENCE_HPP_

#include <chrono>
#include <string>
#include <string_view>

namespace gufo::eval::reference {

struct HttpResult {
  bool transport_ok{false};
  long status_code{0};
  std::string body;
  std::string transport_code;
  double elapsed_ms{0.0};
};

class HttpClient {
public:
  static constexpr auto kRequestTimeout = std::chrono::minutes(30);
  HttpClient(std::string base_url, std::string bearer_token,
             std::chrono::milliseconds request_timeout = kRequestTimeout);

  [[nodiscard]] const std::string& base_url() const noexcept {
    return base_url_;
  }

  [[nodiscard]] HttpResult Get(std::string_view relative_path) const;
  [[nodiscard]] HttpResult PostJson(std::string_view relative_path,
                                    std::string_view body) const;

private:
  [[nodiscard]] HttpResult Request(std::string_view method,
                                   std::string_view relative_path,
                                   std::string_view body) const;

  std::string base_url_;
  std::string bearer_token_;
  std::chrono::milliseconds request_timeout_;
};

[[nodiscard]] bool ValidateBaseUrl(std::string_view base_url,
                                   std::string* error = nullptr);

[[nodiscard]] std::string NormalizeBaseUrl(std::string base_url);

}  // namespace gufo::eval::reference

#endif  // GUFO_TESTS_QUALITY_EVAL_HTTP_CLIENT_REFERENCE_HPP_
