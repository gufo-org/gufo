#ifndef GUFO_SERVER_SAMPLING_REQUEST_HPP_
#define GUFO_SERVER_SAMPLING_REQUEST_HPP_

#include <optional>
#include <string>
#include <string_view>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/sampling/sampling.hpp"

// gufo/chat_request.h, which only the .cpp files include.
struct GufoChatSampling;

namespace gufo::server {

struct SamplingRequestError {
  std::string message;
  std::string code;
};

namespace detail {

inline std::string SamplingErrorCode(std::string_view field) {
  std::string code = "invalid_";
  code.append(field);
  for (char& character : code) {
    if (character == '-') {
      character = '_';
    }
  }
  return code;
}

}  // namespace detail

/// Reads all shared sampling controls, using defaults for omitted fields. The
/// checks are in src/protocol/chat_request; `output` counts only without an
/// error.
[[nodiscard]] std::optional<SamplingRequestError> ParseSamplingConfig(
    const json::Value& body, const sampling::SamplingConfig& defaults,
    sampling::SamplingConfig* output);

/// Applies the options a request sets to `output`, which holds the server's
/// defaults, and checks the result.
[[nodiscard]] std::optional<SamplingRequestError> ApplySampling(
    const GufoChatSampling& options, sampling::SamplingConfig* output);

}  // namespace gufo::server

#endif  // GUFO_SERVER_SAMPLING_REQUEST_HPP_
