#ifndef GUFO_CLI_TEXT_TEXT_MODEL_HPP_
#define GUFO_CLI_TEXT_TEXT_MODEL_HPP_

#include <chrono>
#include <memory>
#include <string>
#include <variant>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "src/cli/provider_options.hpp"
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

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_TEXT_MODEL_HPP_
