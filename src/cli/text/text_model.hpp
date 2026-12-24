#ifndef GUFO_CLI_TEXT_TEXT_MODEL_HPP_
#define GUFO_CLI_TEXT_TEXT_MODEL_HPP_

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <variant>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "src/cli/provider_options.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/serving/text/text_generation_backend.hpp"

/// The model of one `gufo prompt`, `gufo chat` or `gufo bench`, which run in
/// Rust (src/cli/dispatch/src/text_run.rs, bench_run.rs).
struct GufoCliTextModel {
  gufo::cli::ProviderOptions provider_options;
  std::variant<gufo::ext::TextPromptOptions, gufo::ext::TextBenchOptions>
      options;

  std::chrono::steady_clock::time_point load_start;
  const gufo::ext::TextProvider* provider = nullptr;
  /// Null for a model directory.
  std::shared_ptr<const gufo::core::GgufReader> reader;

  std::unique_ptr<gufo::server::TextGenerationBackend> backend;
  gufo::ext::ChatRequest conversation;
  gufo::server::TextGenerationBackend::Result result;
  gufo::ext::ReasoningMarkup markup;
};

namespace gufo::cli {

/// `GufoCliHost::text`.
extern const GufoCliTextHost kTextHost;

/// What a benchmark run does with the prompt cache. Without `capture` it takes
/// no checkpoint, which could split a prefill pass.
struct RunCache {
  bool reuse = false;
  bool capture = false;
};

/// One run of `gufo bench` on a loaded backend: no answer text and no end of
/// text.
server::TextGenerationBackend::Result MeasureRun(
    server::TextGenerationBackend& backend, std::string_view prompt,
    std::size_t tokens, const sampling::SamplingConfig& sampling,
    RunCache cache);

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_TEXT_MODEL_HPP_
