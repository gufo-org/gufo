#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::models::qwen4exp {
namespace {

/// Extension groups in device order. Kana sits next to Han so Japanese, which
/// triggers both, scores one contiguous run of rows.
enum Script : std::size_t {
  kLatin,
  kGreek,
  kCyrillic,
  kArmenian,
  kHebrew,
  kArabic,
  kIndic,
  kThai,
  kGeorgian,
  kHangul,
  kKana,
  kHan,
  kScripts,
};
static_assert(kScripts <= speculative::kDraftExtensionGroups);

/// The script of a letter outside ASCII, by Unicode block.
std::optional<Script> ScriptOf(char32_t c) {
  if ((c >= 0xC0 && c < 0x250 && c != 0xD7 && c != 0xF7) ||
      (c >= 0x1E00 && c < 0x1F00))
    return kLatin;
  if ((c >= 0x370 && c < 0x400) || (c >= 0x1F00 && c < 0x2000))
    return kGreek;
  if (c >= 0x400 && c < 0x530)
    return kCyrillic;
  if (c >= 0x530 && c < 0x590)
    return kArmenian;
  if (c >= 0x590 && c < 0x600)
    return kHebrew;
  if ((c >= 0x600 && c < 0x700) || (c >= 0x750 && c < 0x780) ||
      (c >= 0xFB50 && c < 0xFE00) || (c >= 0xFE70 && c < 0xFF00))
    return kArabic;
  if (c >= 0x900 && c < 0xE00)
    return kIndic;
  if (c >= 0xE00 && c < 0xE80)
    return kThai;
  if (c >= 0x10A0 && c < 0x1100)
    return kGeorgian;
  if ((c >= 0xAC00 && c < 0xD7B0) || (c >= 0x1100 && c < 0x1200) ||
      (c >= 0x3130 && c < 0x3190))
    return kHangul;
  if (c >= 0x3040 && c < 0x3100)
    return kKana;
  if ((c >= 0x4E00 && c < 0xA000) || (c >= 0x3400 && c < 0x4DC0) ||
      (c >= 0xF900 && c < 0xFB00))
    return kHan;
  return std::nullopt;
}

/// A token's text as code points. A byte-level token may hold part of a
/// UTF-8 sequence; `valid` is false then, and the whole sequences it does
/// hold are still decoded.
struct Decoded {
  std::u32string text;
  bool valid{true};
};

Decoded DecodeUtf8(std::string_view bytes) {
  Decoded out;
  for (std::size_t i = 0; i < bytes.size();) {
    const auto lead = static_cast<unsigned char>(bytes[i]);
    std::size_t length = 0;
    char32_t c = 0;
    if (lead < 0x80) {
      length = 1;
      c = lead;
    } else if ((lead & 0xE0) == 0xC0) {
      length = 2;
      c = lead & 0x1F;
    } else if ((lead & 0xF0) == 0xE0) {
      length = 3;
      c = lead & 0x0F;
    } else if ((lead & 0xF8) == 0xF0) {
      length = 4;
      c = lead & 0x07;
    }
    bool whole = length != 0 && i + length <= bytes.size();
    for (std::size_t k = 1; whole && k < length; ++k) {
      const auto next = static_cast<unsigned char>(bytes[i + k]);
      whole = (next & 0xC0) == 0x80;
      c = c << 6 | (next & 0x3F);
    }
    if (!whole) {
      out.valid = false;
      ++i;
      continue;
    }
    out.text.push_back(c);
    i += length;
  }
  return out;
}

bool AsciiLetter(char32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// A Latin word or word piece, optionally after one space: " nebo", "ování".
bool LatinWord(const Decoded& token) {
  std::u32string_view text = token.text;
  if (!text.empty() && text.front() == U' ')
    text.remove_prefix(1);
  if (!token.valid || text.empty())
    return false;
  for (const char32_t c : text)
    if (!AsciiLetter(c) && ScriptOf(c) != kLatin)
      return false;
  return true;
}

}  // namespace

DraftExtensionTokens ScriptDraftExtension(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
    std::uint32_t vocab) {
  DraftExtensionTokens out;
  out.groups.resize(kScripts);
  for (std::uint32_t id = 0; id < vocab; ++id) {
    const auto token = static_cast<tokenization::TokenId>(id);
    if (tokenizer.IsSpecialToken(token))
      continue;
    const Decoded decoded = DecodeUtf8(tokenizer.DecodeTokenCopy(token));
    std::array<bool, kScripts> has{};
    for (const char32_t c : decoded.text)
      if (const auto script = ScriptOf(c))
        has[*script] = true;
    for (std::size_t s = 0; s < kScripts; ++s)
      if (has[s])
        out.groups[s].triggers.push_back(static_cast<std::int32_t>(id));
    if (id < prefix)
      continue;
    // Each token joins one group: Latin words first, then the first script
    // it holds in device order.
    std::optional<std::size_t> group;
    if (LatinWord(decoded)) {
      group = kLatin;
    } else {
      for (std::size_t s = kLatin + 1; s < kScripts && !group; ++s)
        if (has[s])
          group = s;
    }
    if (group)
      out.groups[*group].ids.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

}  // namespace gufo::models::qwen4exp
