#ifndef GUFO_CLI_TEXT_TEXT_ENGINE_HPP_
#define GUFO_CLI_TEXT_TEXT_ENGINE_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "gufo/ext/text.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::cli {

/// Whether this build can load a text runner.
[[nodiscard]] bool HasTextEngine();

/// Completes the runner options for the provider that owns the model; false,
/// with the error set, rejects the load.
using PrepareTextRunner = std::function<bool(
    const ext::TextProvider&, ext::TextRunnerOptions*, std::string*)>;

/// The server's backend with one session for `model_path`, or null with
/// `error` set. These two functions have a source file of their own, so the
/// test program of tests/cli/text can put a model without weights there.
[[nodiscard]] std::unique_ptr<server::TextGenerationBackend> LoadTextEngine(
    const std::string& model_path, std::uint32_t max_context,
    const std::string& vision_model, const PrepareTextRunner& prepare,
    std::string* error);

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_TEXT_ENGINE_HPP_
