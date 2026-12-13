#ifndef GUFO_CLI_TRANSCRIBE_HPP_
#define GUFO_CLI_TRANSCRIBE_HPP_

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "gufo/ext/registry.hpp"

namespace gufo::cli {

/// `gufo transcribe` after its command line was read (src/cli/dispatch).
struct TranscribeRequest {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::filesystem::path audio;
  std::string language;
  std::string context;
  std::string format = "text";
  /// Absent takes the provider's DefaultNewTokens().
  std::optional<std::size_t> maximum_tokens;
  std::size_t capacity = 1024;
  std::size_t repeat = 1;
  std::size_t warmup = 0;
  bool live = false;
  std::vector<std::string> positionals;
  /// The provider option tokens, as `ext::ParseOptions` reads them.
  std::vector<std::string> provider_options;
};

/// Validates and runs the transcription; returns the exit code.
[[nodiscard]] int RunTranscribe(const ext::Registry& registry,
                                TranscribeRequest arguments);

}  // namespace gufo::cli

#endif  // GUFO_CLI_TRANSCRIBE_HPP_
