#ifndef GUFO_MODELS_QWEN3_TTS_TEXT_STREAM_HPP_
#define GUFO_MODELS_QWEN3_TTS_TEXT_STREAM_HPP_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_tts/tokenizer.hpp"

namespace gufo::models::qwen3_tts {

/// Tokenizes text that arrives in pieces. The token IDs equal those of
/// encoding the whole text at once: a word is encoded only once the next
/// word has begun, at an ASCII space or tab that follows other text, where
/// no Qwen2 pre-token can continue.
class IncrementalTextTokenizer {
public:
  explicit IncrementalTextTokenizer(const Tokenizer& tokenizer)
      : tokenizer_(&tokenizer) {}

  void Append(std::string_view text) { pending_.append(text); }

  /// Appends to `ids` the IDs of every word that can no longer change; with
  /// `end`, of all remaining text.
  [[nodiscard]] bool Drain(bool end, std::vector<std::uint32_t>* ids,
                           std::string* error = nullptr);

  [[nodiscard]] bool empty() const noexcept { return pending_.empty(); }

private:
  const Tokenizer* tokenizer_;
  std::string pending_;
};

}  // namespace gufo::models::qwen3_tts

#endif  // GUFO_MODELS_QWEN3_TTS_TEXT_STREAM_HPP_
