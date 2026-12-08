#include "src/families/qwen/text/tokenizer.hpp"

#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/formats/json/cpp/json.hpp"

namespace gufo::tokenization {

namespace {

std::string FormatHexByteToken(std::uint8_t byte_val) {
  char buf[8];
  static_cast<void>(std::snprintf(buf, sizeof(buf), "<0x%02X>", byte_val));
  return {buf};
}

constexpr int HexCharToInt(char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

std::string ByteToGpt2Utf8(std::uint8_t b) {
  static const auto b2u_map = []() {
    std::array<std::string, 256> table;
    for (int i = '!'; i <= '~'; ++i) {
      table[i] = std::string(1, static_cast<char>(i));
    }
    for (int i = 161; i <= 172; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    for (int i = 174; i <= 255; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    int n = 0;
    for (int i = 0; i < 256; ++i) {
      if ((i < '!' || i > '~') && (i < 161 || i > 172) &&
          (i < 174 || i > 255)) {
        const int cp = 256 + n;
        char buf[3] = {static_cast<char>(0xC0 | (cp >> 6)),
                       static_cast<char>(0x80 | (cp & 0x3F)), 0};
        table[i] = buf;
        ++n;
      }
    }
    return table;
  }();
  return b2u_map[b];
}

std::string UnescapeGpt2Bytes(std::string_view text) {
  static const auto u2b_map = []() {
    std::unordered_map<char32_t, std::uint8_t> m;
    for (int b = '!'; b <= '~'; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 161; b <= 172; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 174; b <= 255; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if ((b < '!' || b > '~') && (b < 161 || b > 172) &&
          (b < 174 || b > 255)) {
        m[static_cast<char32_t>(256 + n)] = static_cast<std::uint8_t>(b);
        ++n;
      }
    }
    return m;
  }();

  std::string result;
  result.reserve(text.size());

  std::size_t i = 0;
  while (i < text.size()) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    char32_t cp = b0;
    std::size_t len = 1;

    if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size()) {
      cp =
          ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
      len = 2;
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size()) {
      cp = ((b0 & 0x0F) << 12) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 2]) & 0x3F);
      len = 3;
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size()) {
      cp = ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 3]) & 0x3F);
      len = 4;
    }

    auto it = u2b_map.find(cp);
    if (it != u2b_map.end()) {
      result.push_back(static_cast<char>(it->second));
    } else {
      result.append(text.substr(i, len));
    }
    i += len;
  }

  return result;
}

struct Utf8CodePoint {
  UChar32 value{0};
  std::size_t length{1};
};

Utf8CodePoint DecodeUtf8(std::string_view text, std::size_t offset) noexcept {
  const auto first = static_cast<std::uint8_t>(text[offset]);
  if (first < 0x80U) {
    return {.value = first, .length = 1};
  }

  std::size_t length = 0;
  UChar32 value = 0;
  if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = static_cast<UChar32>(first & 0x1FU);
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = static_cast<UChar32>(first & 0x0FU);
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = static_cast<UChar32>(first & 0x07U);
  } else {
    return {.value = first, .length = 1};
  }
  if (offset + length > text.size()) {
    return {.value = first, .length = 1};
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto byte = static_cast<std::uint8_t>(text[offset + index]);
    if ((byte & 0xC0U) != 0x80U) {
      return {.value = first, .length = 1};
    }
    value = static_cast<UChar32>((value << 6U) | (byte & 0x3FU));
  }
  return {.value = value, .length = length};
}

bool IsUnicodeLetter(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & U_GC_L_MASK) != 0;
}

bool IsUnicodeLetterOrMark(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & (U_GC_L_MASK | U_GC_M_MASK)) != 0;
}

bool IsUnicodeNumber(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_DECIMAL_DIGIT_NUMBER || category == U_LETTER_NUMBER ||
         category == U_OTHER_NUMBER;
}

bool IsUnicodeWhitespace(UChar32 value) noexcept {
  return u_isUWhiteSpace(value) != 0;
}

bool IsNewline(UChar32 value) noexcept {
  return value == '\r' || value == '\n';
}

std::size_t Qwen35ContractionEnd(std::string_view text,
                                 std::size_t offset) noexcept {
  if (text[offset] != '\'') {
    return offset;
  }
  constexpr std::array<std::string_view, 7> kSuffixes = {
      "s", "t", "re", "ve", "m", "ll", "d",
  };
  for (const std::string_view suffix : kSuffixes) {
    std::size_t end = offset + 1;
    bool matches = true;
    for (const char letter : suffix) {
      if (end == text.size()) {
        matches = false;
        break;
      }
      const auto next = DecodeUtf8(text, end);
      if (u_foldCase(next.value, U_FOLD_CASE_DEFAULT) != letter) {
        matches = false;
        break;
      }
      end += next.length;
    }
    if (matches) {
      return end;
    }
  }
  return offset;
}

// The split after NFC. Qwen3.5 words are `[\p{L}\p{M}]+`; Qwen3's are
// `\p{L}+`, so with `marks_in_words` false a combining mark is no word
// character and falls to the punctuation branch, as in the Qwen3 pattern.
std::size_t Qwen35PieceEnd(std::string_view text, std::size_t offset,
                           bool marks_in_words = true) {
  const auto word = [marks_in_words](UChar32 value) noexcept {
    return marks_in_words ? IsUnicodeLetterOrMark(value)
                          : IsUnicodeLetter(value);
  };
  if (const std::size_t contraction = Qwen35ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (word(first.value)) {
    std::size_t end = offset + first.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!word(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value) && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (word(next.value)) {
      std::size_t end = offset + first.length + next.length;
      while (end < text.size()) {
        const Utf8CodePoint letter = DecodeUtf8(text, end);
        if (!word(letter.value)) {
          break;
        }
        end += letter.length;
      }
      return end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    return offset + first.length;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !word(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) && !word(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || word(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    // \s+(?!\S) consumes all trailing whitespace, but backtracks one
    // codepoint before non-whitespace so the next piece can own its prefix.
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

// Whether a vocabulary entry is one of the control tokens matched before BPE.
bool IsSpecialTokenName(std::string_view t) noexcept {
  return t == kEndOfText || t == kImStart || t == kImEnd ||
         t == "<tool_call>" || t == "</tool_call>" || t == "<tool_response>" ||
         t == "</tool_response>" || t == "<think>" || t == "</think>" ||
         t == "<tts_pad>" || t == "<tts_text_bos>" || t == "<tts_text_eod>" ||
         t == "<tts_text_bos_single>" || t == kObjectRefStart ||
         t == kObjectRefEnd || t == kVisionStart || t == kVisionEnd ||
         t == kImagePad || t == kVideoPad || t == kQuadStart || t == kQuadEnd ||
         (t.size() >= 4 && t.starts_with("<|") && t.ends_with("|>"));
}

// The Qwen3.5 tokenizer.json split, which Qwen35PieceEnd implements after NFC
// (the pre-tokenizer GGUF conversions name "qwen35").
constexpr std::string_view kQwen35SplitRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// The Qwen3 split, as in Qwen3-Reranker-0.6B's tokenizer.json: words are
// letters only, so Qwen35PieceEnd runs without marks in words.
constexpr std::string_view kQwen3SplitRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

bool IsNullOr(const json::Value* value, auto&& accepted) {
  return value == nullptr || value->is_null() || accepted(*value);
}

bool IsFalse(const json::Value* value) {
  return IsNullOr(
      value, [](const json::Value& v) { return v.is_bool() && !v.as_bool(); });
}

bool HasType(const json::Value& value, std::string_view type) {
  return value.is_object() && value.member_str("type") == type;
}

// The byte-level stage this tokenizer implements: no prefix space, and no
// GPT-2 split of its own after the Qwen split.
bool IsPlainByteLevel(const json::Value& value) {
  return HasType(value, "ByteLevel") &&
         IsFalse(value.find("add_prefix_space")) &&
         IsFalse(value.find("use_regex"));
}

// Modern Qwen tokenizer.json files wrap the byte-level stage in a Sequence:
// the post-processor is [ByteLevel, TemplateProcessing] and the decoder may
// also be a Sequence. The engine never applies the template (it encodes
// without BOS/EOS and decodes with byte-level unescape), so only a
// TemplateProcessing that merely appends the pooling EOS the runner already
// appends by hand is inert: single [A, <|endoftext|>], pair
// [A, B, <|endoftext|>]. Unpatched code rejected Sequence-wrapped pipelines
// with an explicit "not byte level" error and never produced wrong ids; this
// change widens which pipelines are accepted to the inert Sequence forms and
// hardens which rejections occur: every other stage must be a plain
// ByteLevel, so [ByteLevel, Metaspace] or [ByteLevel,
// TemplateProcessing-with-BOS] stay rejected instead of loading while the
// engine ignores the second stage.
bool IsSequenceId(const json::Value& entry, std::string_view want) {
  if (!entry.is_object() || entry.size() != 1) {
    return false;
  }
  const json::Value* sequence = entry.find("Sequence");
  return sequence != nullptr && sequence->is_object() &&
         sequence->member_str("id") == want;
}

bool IsEosSpecial(const json::Value& entry) {
  if (!entry.is_object() || entry.size() != 1) {
    return false;
  }
  const json::Value* special = entry.find("SpecialToken");
  return special != nullptr && special->is_object() &&
         special->member_str("id") == "<|endoftext|>";
}

// A TemplateProcessing the engine can ignore: it only appends the single
// end-of-sequence token the runner already appends by hand.
bool IsInertTemplateProcessing(const json::Value& value) {
  if (!HasType(value, "TemplateProcessing")) {
    return false;
  }
  const json::Value* single = value.find("single");
  const json::Value* pair = value.find("pair");
  if (single == nullptr || !single->is_array() || pair == nullptr ||
      !pair->is_array()) {
    return false;
  }
  if (single->size() != 2 || pair->size() != 3) {
    return false;
  }
  return IsSequenceId(single->items()[0], "A") &&
         IsEosSpecial(single->items()[1]) &&
         IsSequenceId(pair->items()[0], "A") &&
         IsSequenceId(pair->items()[1], "B") && IsEosSpecial(pair->items()[2]);
}

bool IsByteLevelOrSequence(const json::Value& value) {
  if (IsPlainByteLevel(value)) {
    return true;
  }
  if (!HasType(value, "Sequence")) {
    return false;
  }
  const char* kLists[] = {"processors", "decoders", "pretokenizers"};
  bool found_list = false;
  bool has_byte_level = false;
  for (const char* key : kLists) {
    const json::Value* list = value.find(key);
    if (list == nullptr || !list->is_array()) {
      continue;
    }
    found_list = true;
    if (list->size() == 0) {
      return false;
    }
    for (const auto& stage : list->items()) {
      if (IsPlainByteLevel(stage)) {
        has_byte_level = true;
        continue;
      }
      if (IsInertTemplateProcessing(stage)) {
        continue;
      }
      if (HasType(stage, "Sequence") && IsByteLevelOrSequence(stage)) {
        has_byte_level = true;
        continue;
      }
      return false;
    }
  }
  return found_list && has_byte_level;
}

// Only the NFC normalization with the Qwen3.5 or Qwen3 split, and Qwen4's
// pipeline (no normalization, the Qwen3.5 split, ignore_merges), are
// implemented; any other would encode differently from the reference
// tokenizer.
std::optional<std::string> UnsupportedTokenizerJsonPipeline(
    const json::Value& root, bool* qwen3_split, bool* qwen4) {
  // The caller has checked that `model` is a BPE object.
  const json::Value& model = *root.find("model");
  const json::Value* normalizer = root.find("normalizer");
  const json::Value* ignore_merges = model.find("ignore_merges");
  *qwen4 = (normalizer == nullptr || normalizer->is_null()) &&
           ignore_merges != nullptr && ignore_merges->is_bool() &&
           ignore_merges->as_bool();
  if (!*qwen4 && (normalizer == nullptr || !HasType(*normalizer, "NFC") ||
                  normalizer->size() != 1)) {
    return "tokenizer.json normalizer is not NFC";
  }
  const json::Value* pre = root.find("pre_tokenizer");
  const json::Value* stages = pre != nullptr && HasType(*pre, "Sequence")
                                  ? pre->find("pretokenizers")
                                  : nullptr;
  if (stages == nullptr || !stages->is_array() || stages->size() != 2) {
    return "tokenizer.json pre-tokenizer is not the Qwen3.5 split and byte "
           "level";
  }
  const json::Value& split = stages->items()[0];
  const json::Value* pattern =
      HasType(split, "Split") ? split.find("pattern") : nullptr;
  const json::Value* regex =
      pattern != nullptr ? pattern->find("Regex") : nullptr;
  if (regex == nullptr || !regex->is_string() ||
      (regex->str() != kQwen35SplitRegex && regex->str() != kQwen3SplitRegex) ||
      split.member_str("behavior") != "Isolated" ||
      !IsFalse(split.find("invert"))) {
    return "tokenizer.json split is not the Qwen3.5 or Qwen3 pattern";
  }
  *qwen3_split = regex->str() == kQwen3SplitRegex;
  if (*qwen4 && *qwen3_split) {
    return "tokenizer.json split is not the Qwen3.5 pattern";
  }
  if (!IsPlainByteLevel(stages->items()[1])) {
    return "tokenizer.json pre-tokenizer does not end in plain byte level";
  }
  if (!IsNullOr(root.find("decoder"), IsByteLevelOrSequence) ||
      !IsNullOr(root.find("post_processor"), IsByteLevelOrSequence)) {
    return "tokenizer.json decoder or post-processor is not byte level";
  }
  const auto empty_string = [](const json::Value& v) {
    return v.is_string() && v.str().empty();
  };
  if (!IsNullOr(model.find("dropout"),
                [](const json::Value&) { return false; }) ||
      !IsNullOr(model.find("unk_token"),
                [](const json::Value&) { return false; }) ||
      !IsNullOr(model.find("continuing_subword_prefix"), empty_string) ||
      !IsNullOr(model.find("end_of_word_suffix"), empty_string) ||
      !IsFalse(model.find("byte_fallback")) ||
      (!*qwen4 && !IsFalse(model.find("ignore_merges")))) {
    return "tokenizer.json BPE options are not the defaults";
  }
  return std::nullopt;
}

}  // namespace

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromTokenizerJson(
    std::string_view text, std::size_t vocab_size, std::string* error_msg) {
  const auto fail = [&](std::string message) -> std::unique_ptr<QwenTokenizer> {
    if (error_msg != nullptr) {
      *error_msg = std::move(message);
    }
    return nullptr;
  };
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& e) {
    return fail(std::string("invalid tokenizer.json: ") + e.what());
  }
  const json::Value* model = root.find("model");
  if (model == nullptr || model->member_str("type") != "BPE") {
    return fail("tokenizer.json is not a BPE tokenizer");
  }
  const json::Value* vocab = model->find("vocab");
  const json::Value* merge_list = model->find("merges");
  if (vocab == nullptr || !vocab->is_object() || merge_list == nullptr ||
      !merge_list->is_array()) {
    return fail("tokenizer.json misses its vocabulary or merges");
  }
  const json::Value* added = root.find("added_tokens");
  if (added != nullptr && !added->is_array()) {
    return fail("tokenizer.json added_tokens is not an array");
  }
  bool qwen3_split = false;
  bool qwen4 = false;
  if (auto unsupported =
          UnsupportedTokenizerJsonPipeline(root, &qwen3_split, &qwen4)) {
    return fail(std::move(*unsupported));
  }
  // Every id addresses an embedding row: below `vocab_size` when it is given,
  // otherwise dense over the entries.
  const std::size_t id_limit =
      vocab_size != 0 ? vocab_size
                      : vocab->size() + (added ? added->size() : 0);
  // GGUF conversions pad unused ids to the model's vocabulary size with
  // "[PAD<id>]"; the same table keeps ids and decoding identical.
  std::vector<std::string> tokens;
  std::vector<bool> present;
  std::string place_error;
  const auto place = [&](const json::Value& id_value,
                         const std::string& token) {
    constexpr std::size_t kInvalid = std::numeric_limits<std::size_t>::max();
    const std::size_t id = id_value.as_size(kInvalid);
    if (id >= id_limit || id >= kInvalidTokenId) {
      place_error = "tokenizer.json id out of range: " + token;
      return false;
    }
    if (id >= tokens.size()) {
      tokens.resize(id + 1);
      present.resize(id + 1, false);
    }
    // An added token repeats its vocabulary entry; anything else is a
    // conflict.
    if (present[id] && tokens[id] != token) {
      place_error = "tokenizer.json assigns id " + std::to_string(id) +
                    " to both " + tokens[id] + " and " + token;
      return false;
    }
    tokens[id] = token;
    present[id] = true;
    return true;
  };
  for (const auto& [token, id] : vocab->members()) {
    if (!place(id, token)) {
      return fail(place_error);
    }
  }
  if (added != nullptr) {
    for (const auto& entry : added->items()) {
      const json::Value* id = entry.find("id");
      const json::Value* content = entry.find("content");
      if (id == nullptr || content == nullptr || !content->is_string()) {
        return fail("tokenizer.json has an invalid added token");
      }
      // Only control tokens are matched whole before BPE.
      if (!IsSpecialTokenName(content->str()) ||
          !IsFalse(entry.find("lstrip")) || !IsFalse(entry.find("rstrip")) ||
          !IsFalse(entry.find("single_word"))) {
        return fail("tokenizer.json has an unsupported added token: " +
                    content->str());
      }
      if (!place(*id, content->str())) {
        return fail(place_error);
      }
    }
  }
  if (tokens.size() < vocab_size) {
    tokens.resize(vocab_size);
    present.resize(vocab_size, false);
  }
  std::unordered_map<std::string_view, TokenId> ids;
  ids.reserve(tokens.size());
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (!present[i]) {
      tokens[i] = "[PAD" + std::to_string(i) + "]";
    }
  }
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (!ids.emplace(tokens[i], static_cast<TokenId>(i)).second) {
      return fail("tokenizer.json repeats the token " + tokens[i]);
    }
  }
  // CreateFromVocabulary splits each merge at its single space, so neither
  // part may hold one; both parts and their concatenation are entries.
  std::vector<std::string> merges;
  merges.reserve(merge_list->size());
  for (const auto& m : merge_list->items()) {
    std::string left;
    std::string right;
    if (m.is_string()) {
      const std::string& merge = m.str();
      const auto space = merge.find(' ');
      if (space == std::string::npos) {
        return fail("tokenizer.json has an invalid merge: " + merge);
      }
      left = merge.substr(0, space);
      right = merge.substr(space + 1);
    } else if (m.is_array() && m.size() == 2 && m.items()[0].is_string() &&
               m.items()[1].is_string()) {
      left = m.items()[0].str();
      right = m.items()[1].str();
    } else {
      return fail("tokenizer.json has an invalid merge");
    }
    if (left.empty() || right.empty() || left.find(' ') != std::string::npos ||
        right.find(' ') != std::string::npos || !ids.contains(left) ||
        !ids.contains(right) || !ids.contains(left + right)) {
      return fail("tokenizer.json has an invalid merge: " + left + " " + right);
    }
    merges.push_back(left + " " + right);
  }
  // The same scan as CreateFromGguf over the same table.
  std::unordered_map<std::string, TokenId> special_tokens;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (IsSpecialTokenName(tokens[i])) {
      special_tokens[tokens[i]] = static_cast<TokenId>(i);
    }
  }
  auto tokenizer =
      CreateFromVocabulary(tokens, merges, special_tokens, error_msg);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  tokenizer->pre_tokenizer_ = qwen4         ? PreTokenizer::kQwen4
                              : qwen3_split ? PreTokenizer::kQwen3
                                            : PreTokenizer::kQwen35;
  // As the official GGUF metadata: <|endoftext|> is both BOS and padding.
  if (tokenizer->endoftext_token_id_ != kInvalidTokenId) {
    tokenizer->bos_token_id_ = tokenizer->endoftext_token_id_;
    tokenizer->pad_token_id_ = tokenizer->endoftext_token_id_;
  }
  return tokenizer;
}

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto token_views =
      reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (token_views.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF metadata missing 'tokenizer.ggml.tokens'";
    }
    return nullptr;
  }

  std::vector<std::string> tokens;
  tokens.reserve(token_views.size());
  for (const auto& tv : token_views) {
    tokens.emplace_back(tv);
  }

  const auto merge_views =
      reader.GetMetadataStringArray("tokenizer.ggml.merges");
  std::vector<std::string> merges;
  merges.reserve(merge_views.size());
  for (const auto& mv : merge_views) {
    merges.emplace_back(mv);
  }

  std::unordered_map<std::string, TokenId> special_tokens;
  // Dynamic lookup of special tokens from GGUF vocabulary table
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (IsSpecialTokenName(tokens[i])) {
      special_tokens[tokens[i]] = static_cast<TokenId>(i);
    }
  }

  auto tokenizer =
      CreateFromVocabulary(tokens, merges, special_tokens, error_msg);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  // Qwen4 keeps the Qwen3.5 vocabulary and split, but its reference encoder
  // (tiktoken) applies no Unicode normalization.
  if (const auto pre = reader.GetMetadataString("tokenizer.ggml.pre");
      pre == std::optional<std::string_view>{"qwen35"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen35;
  } else if (pre == std::optional<std::string_view>{"qwen4"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen4;
  }

  if (auto eos = reader.GetMetadataUint32("tokenizer.ggml.eos_token_id")) {
    tokenizer->eos_token_id_ = *eos;
  } else if (auto it = special_tokens.find(std::string(kImEnd));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  }

  if (auto bos = reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")) {
    tokenizer->bos_token_id_ = *bos;
  } else if (auto it = special_tokens.find(std::string(kImStart));
             it != special_tokens.end()) {
    tokenizer->bos_token_id_ = it->second;
  }

  if (auto pad = reader.GetMetadataUint32("tokenizer.ggml.padding_token_id")) {
    tokenizer->pad_token_id_ = *pad;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->pad_token_id_ = it->second;
  }

  return tokenizer;
}

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromVocabulary(
    std::span<const std::string> tokens, std::span<const std::string> merges,
    const std::unordered_map<std::string, TokenId>& special_tokens,
    std::string* error_msg, VocabularyLoadOptions load_options) {
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "Vocabulary cannot be empty";
    }
    return nullptr;
  }

  auto tokenizer = std::unique_ptr<QwenTokenizer>(new QwenTokenizer());
  tokenizer->id_to_token_.reserve(tokens.size());
  tokenizer->token_to_id_.reserve(tokens.size());

  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokenizer->id_to_token_.push_back(tokens[i]);
    tokenizer->token_to_id_[tokens[i]] = static_cast<TokenId>(i);
  }

  // Parse BPE merges
  tokenizer->merge_ranks_.reserve(merges.size());
  for (std::uint32_t rank = 0; rank < merges.size(); ++rank) {
    const auto& merge = merges[rank];
    const auto space_pos = merge.find(' ');
    if (space_pos == std::string::npos) {
      continue;
    }
    const std::string part1 = merge.substr(0, space_pos);
    const std::string part2 = merge.substr(space_pos + 1);

    auto it1 = tokenizer->token_to_id_.find(part1);
    auto it2 = tokenizer->token_to_id_.find(part2);
    if (it1 != tokenizer->token_to_id_.end() &&
        it2 != tokenizer->token_to_id_.end()) {
      // The merged token is fixed by the pair, so resolve it once here
      // instead of rebuilding the string on every merge.
      const auto merged = tokenizer->token_to_id_.find(part1 + part2);
      tokenizer->merge_ranks_[{it1->second, it2->second}] = {
          .rank = rank,
          .token = merged != tokenizer->token_to_id_.end() ? merged->second
                                                           : kInvalidTokenId,
      };
    }
  }

  // Register special tokens
  tokenizer->special_token_list_.reserve(special_tokens.size());
  for (const auto& [name, id] : special_tokens) {
    tokenizer->special_token_list_.emplace_back(name, id);
    tokenizer->special_token_to_id_[name] = id;
    tokenizer->is_special_token_[id] = true;
    if (id < tokenizer->id_to_token_.size()) {
      tokenizer->id_to_token_[id] = name;
      tokenizer->token_to_id_[name] = id;
    }
  }

  tokenizer->endoftext_token_id_ =
      tokenizer->FindSpecialToken(kEndOfText).value_or(kInvalidTokenId);
  tokenizer->eos_token_id_ = tokenizer->FindSpecialToken(kImEnd).value_or(
      tokenizer->endoftext_token_id_);
  tokenizer->bos_token_id_ =
      tokenizer->FindSpecialToken(kImStart).value_or(kInvalidTokenId);
  tokenizer->pad_token_id_ = tokenizer->endoftext_token_id_;
  tokenizer->InitializeByteTokens(load_options.eager_decoded_tokens);
  return tokenizer;
}

void QwenTokenizer::InitializeByteTokens(bool eager_decoded_tokens) {
  if (eager_decoded_tokens) {
    id_to_decoded_token_.resize(id_to_token_.size());
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
      if (is_special_token_.contains(static_cast<TokenId>(i))) {
        id_to_decoded_token_[i] = id_to_token_[i];
      } else {
        const auto& tok = id_to_token_[i];
        if (tok.size() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
          const int h1 = HexCharToInt(tok[3]);
          const int h2 = HexCharToInt(tok[4]);
          if (h1 >= 0 && h2 >= 0) {
            const auto byte_val = static_cast<std::uint8_t>((h1 << 4) | h2);
            id_to_decoded_token_[i] =
                std::string(1, static_cast<char>(byte_val));
            continue;
          }
        }
        id_to_decoded_token_[i] = UnescapeGpt2Bytes(tok);
      }
    }
  }

  for (std::size_t b = 0; b < 256; ++b) {
    const auto byte_val = static_cast<std::uint8_t>(b);
    const std::string gpt2_utf8 = ByteToGpt2Utf8(byte_val);
    auto it = token_to_id_.find(gpt2_utf8);
    if (it != token_to_id_.end()) {
      byte_tokens_[b] = it->second;
    } else {
      const std::string direct_char(1, static_cast<char>(byte_val));
      auto direct_it = token_to_id_.find(direct_char);
      if (direct_it != token_to_id_.end()) {
        byte_tokens_[b] = direct_it->second;
      } else {
        const std::string hex_token = FormatHexByteToken(byte_val);
        auto hex_it = token_to_id_.find(hex_token);
        if (hex_it != token_to_id_.end()) {
          byte_tokens_[b] = hex_it->second;
        } else {
          byte_tokens_[b] = kInvalidTokenId;
        }
      }
    }
  }
}

std::vector<TokenId> QwenTokenizer::BpeMergeChunk(
    std::string_view chunk) const {
  if (chunk.empty()) {
    return {};
  }

  // Initial tokenization at byte level
  std::vector<TokenId> word_tokens;
  word_tokens.reserve(chunk.size());

  for (const unsigned char c : chunk) {
    const TokenId tid = byte_tokens_[c];
    if (tid != kInvalidTokenId) {
      word_tokens.push_back(tid);
    }
  }

  if (word_tokens.size() <= 1) {
    return word_tokens;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. Rescanning the whole word per merge is quadratic in the piece, and
  // pre-tokenizer pieces are unbounded (a run of letters or of spaces is one
  // piece), so hold the symbols in a linked list and the candidate pairs in a
  // heap. Stale entries are discarded when popped.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  const std::size_t count = word_tokens.size();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;  ///< Left symbol; also the left-to-right tie-break.
    TokenId left;
    TokenId right;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    const auto merge =
        merge_ranks_.find({word_tokens[index], word_tokens[right]});
    if (merge != merge_ranks_.end()) {
      candidates.push({
          .rank = merge->second.rank,
          .index = index,
          .left = word_tokens[index],
          .right = word_tokens[right],
      });
    }
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    const std::size_t right = following[best.index];
    if (word_tokens[best.index] != best.left || right == kNoSymbol ||
        word_tokens[right] != best.right) {
      continue;  // A neighbouring merge already replaced this pair.
    }

    const auto merge = merge_ranks_.find({best.left, best.right});
    if (merge == merge_ranks_.end() || merge->second.token == kInvalidTokenId) {
      break;  // Ranked pair with no vocabulary entry: stop merging.
    }

    word_tokens[best.index] = merge->second.token;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    word_tokens[right] = kInvalidTokenId;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
  }

  std::vector<TokenId> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    merged.push_back(word_tokens[i]);
  }
  return merged;
}

std::vector<TokenId> QwenTokenizer::BpeEncodeText(std::string_view text) const {
  if (pre_tokenizer_ == PreTokenizer::kNone) {
    return BpeMergeChunk(text);
  }

  // Qwen's tokenizer.json normalizes each non-special span before applying
  // its Unicode split regex. ASCII needs neither conversion nor allocation.
  std::string normalized;
  if (pre_tokenizer_ != PreTokenizer::kQwen4 &&
      std::ranges::any_of(text,
                          [](unsigned char byte) { return byte >= 0x80; })) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status))
      throw std::runtime_error("could not initialize Qwen NFC normalization");
    icu::StringByteSink<std::string> sink(&normalized);
    nfc->normalizeUTF8(0, icu::StringPiece(text), sink, nullptr, status);
    if (U_FAILURE(status))
      throw std::runtime_error("Qwen NFC normalization failed");
    text = normalized;
  }

  std::vector<TokenId> tokens;
  // Repeated words have identical BPE merges within this normalized span.
  // Keep a small request-local memo: no cross-request state or lock, and no
  // retained copies of long/unbounded pieces.
  std::unordered_map<std::string_view, std::vector<TokenId>> pieces;
  if (text.size() >= 1024)
    pieces.reserve(128);
  // Qwen4 (tiktoken, tokenizer.json ignore_merges) emits a piece that is a
  // vocabulary entry as that entry, even where no merge chain reaches it.
  std::string whole;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::size_t end =
        Qwen35PieceEnd(text, offset, pre_tokenizer_ != PreTokenizer::kQwen3);
    const auto piece = text.substr(offset, end - offset);
    if (pre_tokenizer_ == PreTokenizer::kQwen4 && piece.size() > 1) {
      whole.clear();
      for (const unsigned char byte : piece)
        whole += ByteToGpt2Utf8(byte);
      if (const auto found = token_to_id_.find(whole);
          found != token_to_id_.end() &&
          !is_special_token_.contains(found->second)) {
        tokens.push_back(found->second);
        offset = end;
        continue;
      }
    }
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64) {
      if (const auto found = pieces.find(piece); found != pieces.end()) {
        tokens.insert(tokens.end(), found->second.begin(), found->second.end());
        offset = end;
        continue;
      }
    }
    auto piece_tokens = BpeMergeChunk(piece);
    tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64 &&
        pieces.size() < 128)
      pieces.emplace(piece, std::move(piece_tokens));
    offset = end;
  }
  return tokens;
}

std::vector<TokenId> QwenTokenizer::Encode(
    std::string_view text, const TokenizerOptions& options) const {
  std::vector<TokenId> tokens;
  if (text.empty()) {
    if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
      tokens.push_back(bos_token_id_);
    }
    if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
      tokens.push_back(eos_token_id_);
    }
    return tokens;
  }

  if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
    tokens.push_back(bos_token_id_);
  }

  if (!options.parse_special_tokens || special_token_to_id_.empty()) {
    const auto chunk_tokens = BpeEncodeText(text);
    tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
  } else {
    // Scan text for special token delimiters. Searching every special from
    // the cursor on each turn costs a full pass per delimiter, so a long
    // conversation pays for its own length once per turn. Each special keeps
    // its next occurrence instead and only re-searches once the cursor has
    // passed it, which walks the text once overall.
    std::vector<std::size_t> occurrence(special_token_list_.size());
    for (std::size_t i = 0; i < special_token_list_.size(); ++i) {
      occurrence[i] = text.find(special_token_list_[i].first);
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
      std::size_t next_special_pos = std::string_view::npos;
      std::string_view matched_special;
      TokenId matched_id = kInvalidTokenId;

      for (std::size_t i = 0; i < special_token_list_.size(); ++i) {
        const auto& [special_str, id] = special_token_list_[i];
        if (occurrence[i] != std::string_view::npos && occurrence[i] < pos) {
          occurrence[i] = text.find(special_str, pos);
        }
        const auto found = occurrence[i];
        if (found == std::string_view::npos) {
          continue;
        }
        // Prefer the earliest match, and the longest where two specials
        // start together.
        if (next_special_pos == std::string_view::npos ||
            found < next_special_pos ||
            (found == next_special_pos &&
             special_str.size() > matched_special.size())) {
          next_special_pos = found;
          matched_special = special_str;
          matched_id = id;
        }
      }

      if (next_special_pos == std::string_view::npos) {
        // No more special tokens; encode remainder
        const auto chunk = text.substr(pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
        break;
      }

      if (next_special_pos > pos) {
        const auto chunk = text.substr(pos, next_special_pos - pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
      }

      tokens.push_back(matched_id);
      pos = next_special_pos + matched_special.size();
    }
  }

  if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
    tokens.push_back(eos_token_id_);
  }

  return tokens;
}

std::string QwenTokenizer::Decode(std::span<const TokenId> tokens) const {
  std::string result;
  for (const TokenId id : tokens) {
    result.append(DecodeTokenCopy(id));
  }
  return result;
}

std::string_view QwenTokenizer::DecodeToken(TokenId token_id) const noexcept {
  if (token_id < id_to_decoded_token_.size()) {
    return id_to_decoded_token_[token_id];
  }
  if (token_id < id_to_token_.size()) {
    return id_to_token_[token_id];
  }
  return "";
}

std::string QwenTokenizer::DecodeTokenCopy(TokenId token_id) const {
  if (token_id >= id_to_token_.size()) {
    return {};
  }
  if (!id_to_decoded_token_.empty()) {
    return id_to_decoded_token_[token_id];
  }
  if (is_special_token_.contains(token_id)) {
    return id_to_token_[token_id];
  }
  const std::string& token = id_to_token_[token_id];
  if (token.size() == 6 && token.starts_with("<0x") && token.ends_with('>')) {
    const int high = HexCharToInt(token[3]);
    const int low = HexCharToInt(token[4]);
    if (high >= 0 && low >= 0) {
      return std::string(
          1, static_cast<char>(static_cast<std::uint8_t>((high << 4) | low)));
    }
  }
  return UnescapeGpt2Bytes(token);
}

std::optional<TokenId> QwenTokenizer::FindSpecialToken(
    std::string_view token_str) const noexcept {
  auto it = special_token_to_id_.find(std::string(token_str));
  if (it != special_token_to_id_.end()) {
    return it->second;
  }
  return std::nullopt;
}

bool QwenTokenizer::IsSpecialToken(TokenId id) const noexcept {
  return is_special_token_.contains(id);
}

}  // namespace gufo::tokenization
