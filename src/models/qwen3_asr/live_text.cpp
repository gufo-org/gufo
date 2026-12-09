#include "src/models/qwen3_asr/live_text.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_asr {

namespace {

bool IsSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n';
}

bool IsContinuation(char c) {
  return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U;
}

/// True when the code point starting at `at` belongs to a script written
/// without spaces between words: Han, kana, Bopomofo, CJK punctuation and
/// full-width forms. Hangul is written with spaces and is not one of them.
bool IsStandaloneCharacter(std::string_view text, std::size_t at) {
  const auto lead = static_cast<unsigned char>(text[at]);
  if (lead < 0xE0U) {
    return false;  // ASCII and two-byte sequences stay below U+0800.
  }
  if (lead >= 0xF0U) {
    if (lead > 0xF4U || at + 3U >= text.size()) {
      return false;
    }
    const std::uint32_t point =
        ((lead & 0x07U) << 18U) |
        ((static_cast<unsigned char>(text[at + 1U]) & 0x3FU) << 12U) |
        ((static_cast<unsigned char>(text[at + 2U]) & 0x3FU) << 6U) |
        (static_cast<unsigned char>(text[at + 3U]) & 0x3FU);
    return (point >= 0x20000U && point <= 0x2FA1FU) ||  // CJK Ext B-F + Compat
           (point >= 0x30000U && point <= 0x323AFU);    // CJK Ext G-I
  }
  if (at + 2U >= text.size()) {
    return false;
  }
  const std::uint32_t point =
      ((lead & 0x0FU) << 12U) |
      ((static_cast<unsigned char>(text[at + 1U]) & 0x3FU) << 6U) |
      (static_cast<unsigned char>(text[at + 2U]) & 0x3FU);
  return (point >= 0x2E80U && point < 0x3130U) ||  // Radicals to Bopomofo
         (point >= 0x3190U && point < 0xA000U) ||  // Kanbun to Han
         (point >= 0xF900U && point < 0xFB00U) ||  // Compatibility Han
         (point >= 0xFF00U && point < 0xFFF0U);    // Full-width forms
}

/// Returns the end of the unit after any spaces at `at`.
std::size_t SkipUnit(std::string_view text, std::size_t at) {
  while (at < text.size() && IsSpace(text[at])) {
    ++at;
  }
  if (at == text.size()) {
    return at;
  }
  if (IsStandaloneCharacter(text, at)) {
    ++at;
    while (at < text.size() && IsContinuation(text[at])) {
      ++at;
    }
    return at;
  }
  while (at < text.size() && !IsSpace(text[at]) &&
         !IsStandaloneCharacter(text, at)) {
    ++at;
    while (at < text.size() && IsContinuation(text[at])) {
      ++at;
    }
  }
  return at;
}

std::size_t CountUnits(std::string_view text, std::size_t begin,
                       std::size_t end) {
  std::size_t units = 0U;
  const std::string_view range = text.substr(0U, end);
  for (std::size_t at = begin; at < range.size();) {
    const std::size_t next = SkipUnit(range, at);
    if (next == at) {
      break;
    }
    bool blank = true;
    for (std::size_t i = at; i < next; ++i) {
      blank = blank && IsSpace(range[i]);
    }
    if (!blank) {
      ++units;
    }
    at = next;
  }
  return units;
}

}  // namespace

/// Returns the longest UTF-8-aligned stable prefix shared by two consecutive
/// live hypotheses (LocalAgreement-2), stopping before the provisional word
/// touching the audio frontier.
std::string_view StableLivePrefix(std::string_view previous,
                                  std::string_view current) {
  const std::size_t limit = std::min(previous.size(), current.size());
  std::size_t common = 0U;
  while (common < limit && previous[common] == current[common]) {
    ++common;
  }
  if (common == 0U) {
    return {};
  }
  std::size_t last_space = std::string_view::npos;
  for (std::size_t i = 0U; i < common; ++i) {
    if (previous[i] == ' ' || previous[i] == '\t' || previous[i] == '\n') {
      last_space = i;
    }
  }
  std::size_t boundary = 0U;
  if (last_space != std::string_view::npos) {
    boundary = last_space;
  } else {
    // An ASCII prefix without a space is one unfinished word: hold it back.
    if (static_cast<unsigned char>(previous[common - 1U]) < 0x80U) {
      return {};
    }
    // Non-whitespace scripts (e.g. CJK): hold back at least one full UTF-8
    // code point before committing.
    boundary = common;
    while (boundary > 0U && boundary < previous.size() &&
           (static_cast<unsigned char>(previous[boundary]) & 0xC0U) == 0x80U) {
      --boundary;
    }
    if (boundary > 0U) {
      --boundary;
      while (boundary > 0U && (static_cast<unsigned char>(previous[boundary]) &
                               0xC0U) == 0x80U) {
        --boundary;
      }
    }
  }
  while (boundary > 0U &&
         (static_cast<unsigned char>(previous[boundary]) & 0xC0U) == 0x80U) {
    --boundary;
  }
  return current.substr(0U, boundary);
}

std::string LiveFinalSuffix(std::string_view emitted,
                            std::string_view final_text) {
  if (final_text.empty()) {
    return {};
  }
  if (emitted.empty()) {
    return std::string(final_text);
  }
  if (final_text.starts_with(emitted)) {
    return std::string(final_text.substr(emitted.size()));
  }
  // A revision inside text already sent: the sent text stays, and the final
  // text continues after as many units as were sent past the last space both
  // agree on, so nothing is sent twice or cut inside a character. A unit is a
  // run of characters between spaces, except that each character of a script
  // written without spaces (Han, kana) is a unit of its own.
  std::size_t common = 0U;
  while (common < emitted.size() && common < final_text.size() &&
         emitted[common] == final_text[common]) {
    ++common;
  }
  std::size_t boundary = common;
  while (boundary > 0U && !IsSpace(emitted[boundary - 1U])) {
    --boundary;
  }
  const std::size_t sent_units = CountUnits(emitted, boundary, emitted.size());
  std::size_t at = boundary;
  for (std::size_t unit = 0U; unit < sent_units && at < final_text.size();
       ++unit) {
    at = SkipUnit(final_text, at);
  }
  return std::string(final_text.substr(at));
}

}  // namespace gufo::models::qwen3_asr
