#ifndef GUFO_TESTS_SUPPORT_TEXT_SCRIPTED_TEXT_HPP_
#define GUFO_TESTS_SUPPORT_TEXT_SCRIPTED_TEXT_HPP_

// TEST-ONLY, never linked into the product: a C++ TextGenerationBackend as
// the GufoTextBackend the product's Rust routes take.
#include <gufo/text_model.h>

#include <functional>
#include <memory>
#include <optional>

#include "src/serving/text/chat_request.hpp"
#include "tests/support/text/text_generation_backend.hpp"

namespace gufo::server {

class ScriptedText {
public:
  struct Options {
    /// Answers every chat body in place of the decoder.
    std::optional<DecodedChatRequest> decoded{};
    /// A streamed chat that was started but not run is kept for the next
    /// start, so that a test can ask for the headers and the body of one
    /// reply in two calls.
    bool keep_unread{false};
  };

  /// A null `backend` gives a null `get()`. InferenceBackend brings its own
  /// GufoTextBackend.
  explicit ScriptedText(std::shared_ptr<TextGenerationBackend> backend)
      : ScriptedText(std::move(backend), Options{}) {}
  ScriptedText(std::shared_ptr<TextGenerationBackend> backend, Options options);
  ~ScriptedText();
  ScriptedText(const ScriptedText&) = delete;
  ScriptedText& operator=(const ScriptedText&) = delete;

  [[nodiscard]] const GufoTextBackend* get() const;
  /// As TextModel::NewChat, for `get()`.
  [[nodiscard]] static GufoTextModelChat* NewChat(
      DecodedChatRequest request, GufoTextModelChatFacts* facts);

private:
  struct Impl;
  std::shared_ptr<TextGenerationBackend> backend_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_TEXT_SCRIPTED_TEXT_HPP_
