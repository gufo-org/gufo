#ifndef GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_
#define GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "gufo/ext/text.hpp"

// `gufo prompt`, `chat` and `bench` driven from argument lists, as the gufo
// binary drives them: Rust reads the arguments and runs the command
// (gufo_cli_parse_command, gufo_cli_run_text_command) over
// src/serving/program/model/cpp/loaded_text.cpp. The registry and the provider
// options are those of `ext::RegisterBuiltExtensions` in the test binary.

namespace gufo::test {

/// The options the model of `gufo prompt` is created with for `args`, or
/// nullopt with the parse, provider option or sampling error in `error`. The
/// checks that Rust makes are tested there and in tests/cli/dispatch/text.
std::optional<ext::TextPromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error = nullptr);

/// The options of `gufo bench` for `args`, as ParsePromptOptions.
std::optional<ext::TextBenchOptions> ParseBenchOptions(
    std::span<const char* const> args, std::string* error = nullptr);

/// The help of `command`.
std::string TextCommandHelp(std::string_view command);

/// Runs `command` (`prompt`, `chat` or `bench`) with `args`, printing as the
/// binary does, and returns the exit code.
int RunTextCommand(std::string_view command, std::span<const char* const> args);

}  // namespace gufo::test

#endif  // GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_
