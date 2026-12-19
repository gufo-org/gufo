#ifndef GUFO_CLI_PROMPT_HPP_
#define GUFO_CLI_PROMPT_HPP_

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::cli {

class ProviderOptions;

/// Options for `gufo prompt` and `gufo chat` execution.
using PromptOptions = ext::TextPromptOptions;

/// `gufo prompt` or `gufo chat` after the Rust dispatcher read its command
/// line (src/cli/dispatch/src/prompt.rs): the options it set over the
/// defaults, with `sampling_supplied` naming the sampling options given, and
/// what only the checks below need.
struct TextCommandLine {
  PromptOptions options;
  /// `--speculative` was given; otherwise the draft models imply a backend.
  bool speculative_given = false;
  /// Deprecated options given; each is warned about and ignored.
  bool draft_tokens_given = false;
  bool min_draft_tokens_given = false;
  bool draft_policy_given = false;
  /// The provider option tokens, as `ext::ParseOptions` reads them.
  std::vector<std::string> provider_tokens;
};

/// Shared by CLI validation and the runner's request builder.
[[nodiscard]] inline std::optional<ReasoningEffort> ParseReasoningEffort(
    std::string_view value) {
  if (value == "minimal") {
    return ReasoningEffort::kMinimal;
  }
  if (value == "low") {
    return ReasoningEffort::kLow;
  }
  if (value == "medium") {
    return ReasoningEffort::kMedium;
  }
  if (value == "high") {
    return ReasoningEffort::kHigh;
  }
  if (value == "xhigh") {
    return ReasoningEffort::kXHigh;
  }
  if (value == "max") {
    return ReasoningEffort::kMax;
  }
  return std::nullopt;
}

/// The checks after reading: provider options, sampling, speculative and
/// reasoning settings, with the deprecation warnings. nullopt after setting
/// `error_msg`.
[[nodiscard]] std::optional<PromptOptions> CheckTextCommandLine(
    TextCommandLine line, ProviderOptions& provider,
    std::string* error_msg = nullptr);

/// `CheckTextCommandLine` with the options providers declare for `prompt`.
[[nodiscard]] std::optional<PromptOptions> CheckPromptOptions(
    TextCommandLine line, std::string* error_msg = nullptr);

/// Executes the prompt CLI workflow over the registry the command opened.
/// Sets `print_usage` when the command's help follows what it printed.
[[nodiscard]] int RunPrompt(const ext::Registry& registry, TextCommandLine line,
                            bool* print_usage);

/// Executes the interactive multi-turn terminal chat workflow, as RunPrompt.
[[nodiscard]] int RunChat(const ext::Registry& registry, TextCommandLine line,
                          bool* print_usage);

}  // namespace gufo::cli

#endif  // GUFO_CLI_PROMPT_HPP_
