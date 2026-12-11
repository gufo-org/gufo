// ScriptDraftExtension's grouping and triggers on a small byte-level
// vocabulary.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace {

using gufo::tokenization::QwenTokenizer;
using gufo::tokenization::TokenId;
using Ids = std::vector<std::int32_t>;

/// A vocabulary entry for UTF-8 `bytes`: the GPT-2 byte-to-unicode spelling.
std::string ByteLevel(std::string_view bytes) {
  std::string out;
  for (const char ch : bytes) {
    const auto b = static_cast<unsigned char>(ch);
    unsigned code = b;
    if (!((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE)) {
      unsigned shift = 0;
      for (unsigned k = 0; k < b; ++k)
        if (!((k >= '!' && k <= '~') || (k >= 0xA1 && k <= 0xAC) || k >= 0xAE))
          ++shift;
      code = 256 + shift;
    }
    if (code < 0x80) {
      out.push_back(static_cast<char>(code));
    } else {
      out.push_back(static_cast<char>(0xC0 | (code >> 6)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }
  return out;
}

int Fail(const char* message) {
  std::cerr << message << "\n";
  return EXIT_FAILURE;
}

}  // namespace

int main() {
  // IDs 0-3 stand for the draft prefix.
  const std::vector<std::string_view> texts = {
      "a",      // 0
      "é",      // 1: triggers Latin from the prefix
      "я",      // 2: triggers Cyrillic from the prefix
      "!",      // 3
      " nebo",  // 4: Latin word without an accent
      "ování",  // 5: Latin word
      "é,",     // 6: triggers Latin, not a word
      "при",    // 7: Cyrillic
      "日本",   // 8: Han
      "です",   // 9: Kana
      "日の",   // 10: Kana and Han, joins Kana
      "\xC3",   // 11: half of a letter
      "→",      // 12: no script
      "x2",     // 13: not a word
  };
  std::vector<std::string> vocab;
  for (const auto text : texts)
    vocab.push_back(ByteLevel(text));
  vocab.emplace_back(gufo::tokenization::kImEnd);  // 14: special
  const std::unordered_map<std::string, TokenId> specials = {
      {std::string(gufo::tokenization::kImEnd), 14}};
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocab, {}, specials, &error);
  if (tokenizer == nullptr) {
    std::cerr << "tokenizer fixture failed: " << error << "\n";
    return EXIT_FAILURE;
  }
  const auto extension = gufo::models::qwen4exp::ScriptDraftExtension(
      *tokenizer, 4, static_cast<std::uint32_t>(vocab.size()));
  const auto& groups = extension.groups;
  // Latin, Greek, Cyrillic, Armenian, Hebrew, Arabic, Indic, Thai, Georgian,
  // Hangul, Kana, Han.
  if (groups.size() != 12)
    return Fail("expected one group per script");
  if (groups[0].ids != Ids{4, 5} || groups[0].triggers != Ids{1, 5, 6})
    return Fail("Latin group or triggers");
  if (groups[2].ids != Ids{7} || groups[2].triggers != Ids{2, 7})
    return Fail("Cyrillic group or triggers");
  if (groups[10].ids != Ids{9, 10} || groups[10].triggers != Ids{9, 10})
    return Fail("Kana group or triggers");
  if (groups[11].ids != Ids{8} || groups[11].triggers != Ids{8, 10})
    return Fail("Han group or triggers");
  for (const std::size_t g : {1, 3, 4, 5, 6, 7, 8, 9})
    if (!groups[g].ids.empty() || !groups[g].triggers.empty())
      return Fail("a script without tokens has a group");
  return EXIT_SUCCESS;
}
