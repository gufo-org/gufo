#ifndef GUFO_SERVER_GENERATION_MARKUP_HPP_
#define GUFO_SERVER_GENERATION_MARKUP_HPP_

#include <optional>
#include <string>

#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"

namespace gufo::server {

/// The tools one request was admitted with, as its reply is parsed.
struct AdmittedTools {
  /// The runner's dialect; nullopt keeps the legacy detection. An identity
  /// that is neither built in nor registered recognizes no calls.
  std::optional<std::string> dialect;
  /// The model writes Qwen tool values without framing newlines
  /// (QwenVerbatimValues), so the parser keeps every byte of a value.
  bool qwen_verbatim_values{false};
  /// The model's grammar ends reasoning at the compact Qwen call header
  /// (QwenCompactCallHeader).
  bool qwen_compact_call_header{false};
  /// The grammar holds tool arguments to their schemas
  /// (TextModelRunner::EnforcesToolArguments).
  bool enforces_arguments{true};
};

/// The markup of the dialect the request was admitted with.
GenerationMarkup RequestMarkup(const AdmittedTools& admitted);

}  // namespace gufo::server

#endif  // GUFO_SERVER_GENERATION_MARKUP_HPP_
