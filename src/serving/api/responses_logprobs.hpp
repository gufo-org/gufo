#ifndef GUFO_SERVER_RESPONSES_LOGPROBS_HPP_
#define GUFO_SERVER_RESPONSES_LOGPROBS_HPP_

#include "src/serving/text/logprobs.hpp"

namespace gufo::server {

inline std::optional<SamplingRequestError> ParseResponsesLogprobs(
    const json::Value& body, sampling::SamplingConfig* config) {
  config->logprobs.reset();
  bool enabled = false;
  if (const auto* include = body.find("include");
      include && !include->is_null()) {
    if (!include->is_array())
      return SamplingRequestError{"'include' must be an array of strings",
                                  "invalid_include"};
    for (const auto& value : include->items()) {
      if (!value.is_string())
        return SamplingRequestError{"'include' must be an array of strings",
                                    "invalid_include"};
      enabled |= value.str() == "message.output_text.logprobs";
    }
  }
  std::uint32_t count = 0;
  if (auto error = detail::ReadSamplingInteger(body, "top_logprobs", 0U, 20U,
                                               &count, true))
    return error;
  if (enabled)
    config->logprobs = count;
  return std::nullopt;
}

/// A range in the UTF-8-normalized, unfiltered model output.
struct TextSourceSpan {
  std::size_t begin;
  std::size_t size;
};

}  // namespace gufo::server
#endif  // GUFO_SERVER_RESPONSES_LOGPROBS_HPP_
