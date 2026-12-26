#ifndef GUFO_CLI_TEXT_TEXT_ENGINE_HPP_
#define GUFO_CLI_TEXT_TEXT_ENGINE_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "gufo/ext/text.hpp"
#include "gufo/text_model.h"
#include "src/serving/text/chat_request.hpp"

namespace gufo::cli {

/// Whether this build can load a text runner.
[[nodiscard]] bool HasTextEngine();

/// Completes the runner options for the provider that owns the model; false,
/// with the error set, rejects the load.
using PrepareTextRunner = std::function<bool(
    const ext::TextProvider&, ext::TextRunnerOptions*, std::string*)>;

/// The requests of a loaded model.
struct TextEngine {
  /// Keeps the model; null when it did not load.
  std::shared_ptr<const GufoTextBackend> backend;
  /// `TextModel::NewChat`; valid while `backend` is.
  std::function<GufoTextModelChat*(server::DecodedChatRequest request,
                                   GufoTextModelChatFacts* facts)>
      new_chat;
  std::string model_id;
};

/// The server's model with one session for `model_path`, or no backend and
/// `error` set. These two functions have a source file of their own, so the
/// test program of tests/cli/dispatch/text can put a model without weights
/// there.
[[nodiscard]] TextEngine LoadTextEngine(const std::string& model_path,
                                        std::uint32_t max_context,
                                        const std::string& vision_model,
                                        const PrepareTextRunner& prepare,
                                        std::string* error);

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_TEXT_ENGINE_HPP_
