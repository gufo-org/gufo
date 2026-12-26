#ifndef GUFO_CLI_TEXT_LOADED_TEXT_HPP_
#define GUFO_CLI_TEXT_LOADED_TEXT_HPP_

#include <chrono>
#include <memory>
#include <string>
#include <variant>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "src/serving/program/model/cpp/load_text_engine.hpp"
#include "src/serving/program/model/cpp/provider_options.hpp"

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

  gufo::cli::TextEngine engine;
  gufo::ext::ChatRequest conversation;
};

namespace gufo::cli {

/// `GufoCliHost::text`.
extern const GufoCliTextHost kTextHost;

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_LOADED_TEXT_HPP_
