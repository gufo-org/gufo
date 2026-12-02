#ifndef GUFO_CLI_SPECULATIVE_FLAGS_HPP_
#define GUFO_CLI_SPECULATIVE_FLAGS_HPP_

#include <cstdint>
#include <string>

#include "src/cli/arg_parser.hpp"
#include "src/serving/text/speculative_settings.hpp"

namespace gufo::cli {

/// The values of `--draft-tokens`, `--min-draft-tokens` and `--draft-policy`
/// that `parser` was given.
inline server::SpeculativeFlags GivenSpeculativeFlags(
    const ArgParser& parser, std::uint32_t max_draft_tokens,
    std::uint32_t min_draft_tokens, const std::string& draft_policy) {
  server::SpeculativeFlags flags;
  if (parser.WasSupplied("--draft-tokens")) {
    flags.max_draft_tokens = max_draft_tokens;
  }
  if (parser.WasSupplied("--min-draft-tokens")) {
    flags.min_draft_tokens = min_draft_tokens;
  }
  if (parser.WasSupplied("--draft-policy")) {
    flags.draft_policy = draft_policy;
  }
  return flags;
}

}  // namespace gufo::cli

#endif  // GUFO_CLI_SPECULATIVE_FLAGS_HPP_
