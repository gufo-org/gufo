#ifndef GUFO_MODELS_QWEN3_TTS_TOKENIZER_HPP_
#define GUFO_MODELS_QWEN3_TTS_TOKENIZER_HPP_

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::qwen3_tts {

/// Qwen2 byte-level BPE tokenizer used by Qwen3-TTS.
///
/// The CustomVoice checkpoints distribute the tokenizer as vocab.json,
/// merges.txt, and tokenizer_config.json rather than tokenizer.json.
class Tokenizer {
public:
  [[nodiscard]] static bool Load(const std::filesystem::path& model_root,
                                 Tokenizer* output,
                                 std::string* error = nullptr);

  [[nodiscard]] bool Encode(std::string_view text,
                            std::vector<std::uint32_t>* ids,
                            std::string* error = nullptr) const;

  [[nodiscard]] bool EncodeAssistantPrompt(std::string_view text,
                                           std::vector<std::uint32_t>* ids,
                                           std::string* error = nullptr) const;

  [[nodiscard]] bool EncodeInstructionPrompt(
      std::string_view instruction, std::vector<std::uint32_t>* ids,
      std::string* error = nullptr) const;

  [[nodiscard]] bool EncodeReferencePrompt(std::string_view text,
                                           std::vector<std::uint32_t>* ids,
                                           std::string* error = nullptr) const;

  [[nodiscard]] std::size_t vocabulary_size() const noexcept {
    return vocab_.size() + added_tokens_.size();
  }

private:
  struct AddedToken {
    std::string content;
    std::uint32_t id{0};
  };

  [[nodiscard]] bool EncodePlain(std::string_view text,
                                 std::vector<std::uint32_t>* ids,
                                 std::string* error) const;
  [[nodiscard]] bool ApplyBpe(std::string_view piece,
                              std::vector<std::uint32_t>* ids,
                              std::string* error) const;

  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::unordered_map<std::string, std::uint32_t> merge_ranks_;
  std::unordered_map<std::string, std::uint32_t> added_tokens_;
  std::vector<AddedToken> added_alternatives_;
  std::array<std::string, 256> byte_encoder_;
};

/// The length of the longest prefix of `text` whose token IDs cannot change
/// when more text is appended, so live text can be encoded in pieces with the
/// IDs of the whole. A prefix ends where a pre-token must start: before an
/// ASCII space or tab that follows non-whitespace, before non-ASCII
/// punctuation (such as `，` or `。`) that follows a letter, or before a line
/// break that follows a letter or digit. Returns zero when
/// there is none; an incomplete UTF-8 sequence at the end stays outside.
[[nodiscard]] std::size_t StableTextPrefix(std::string_view text);

}  // namespace gufo::models::qwen3_tts

#endif  // GUFO_MODELS_QWEN3_TTS_TOKENIZER_HPP_
