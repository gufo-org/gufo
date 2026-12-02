#ifndef GUFO_CLI_BENCH_HPP_
#define GUFO_CLI_BENCH_HPP_

#include <optional>
#include <string>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::cli {

class ProviderOptions;

using BenchOptions = ext::TextBenchOptions;

/// `gufo bench` after the Rust dispatcher read its command line
/// (src/cli/dispatch/src/bench.rs): the options it set over the defaults and
/// what only the checks below need.
struct BenchCommandLine {
  BenchOptions options;
  /// `--n-prompt` and `--n-gen` were given: giving one drops the other's
  /// default workload.
  bool n_prompt_given = false;
  bool n_gen_given = false;
  /// `--speculative` was given; otherwise the draft models imply a backend.
  bool speculative_given = false;
  /// Deprecated options given; each is warned about and ignored.
  bool draft_tokens_given = false;
  bool min_draft_tokens_given = false;
  bool draft_policy_given = false;
  /// The provider option tokens, as `ext::ParseOptions` reads them.
  std::vector<std::string> provider_tokens;
};

/// The checks after reading: workloads, provider options, sampling and
/// speculative settings, with the deprecation warnings. nullopt after
/// setting `error_msg`.
[[nodiscard]] std::optional<BenchOptions> CheckBenchCommandLine(
    BenchCommandLine line, ProviderOptions& provider,
    std::string* error_msg = nullptr);

/// `CheckBenchCommandLine` with the options providers declare for `bench`.
[[nodiscard]] std::optional<BenchOptions> CheckBenchOptions(
    BenchCommandLine line, std::string* error_msg = nullptr);

/// Runs the benchmark over the registry the command opened. Sets
/// `print_usage` when the command's help follows what it printed.
[[nodiscard]] int RunBench(const ext::Registry& registry, BenchCommandLine line,
                           bool* print_usage);

}  // namespace gufo::cli

#endif  // GUFO_CLI_BENCH_HPP_
