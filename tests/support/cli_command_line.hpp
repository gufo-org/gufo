#ifndef GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_
#define GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "src/cli/bench/bench.hpp"
#include "src/cli/prompt/prompt.hpp"

// `gufo prompt`, `chat` and `bench` driven from argument lists, as the gufo
// binary drives them: the Rust dispatcher reads the arguments
// (gufo_cli_parse_command), src/cli/cli_host.cpp converts the request and
// the C++ command checks and runs it. The registry and the provider options
// are those of `ext::RegisterBuiltExtensions` in the test binary.

namespace gufo::test {

/// The checked options of `gufo prompt` for `args`, or nullopt with the
/// parse or check error in `error` (empty for a help request).
std::optional<cli::PromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error = nullptr);

/// The checked options of `gufo bench` for `args`, as ParsePromptOptions.
std::optional<cli::BenchOptions> ParseBenchOptions(
    std::span<const char* const> args, std::string* error = nullptr);

/// Runs `command` (`prompt`, `chat` or `bench`) with `args` and returns the
/// exit code. Errors go to std::cerr and help to std::cout, as the binary
/// prints them.
int RunTextCommand(std::string_view command, std::span<const char* const> args);

}  // namespace gufo::test

#endif  // GUFO_TESTS_SUPPORT_CLI_COMMAND_LINE_HPP_
