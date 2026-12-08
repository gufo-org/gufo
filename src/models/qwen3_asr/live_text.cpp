#include "src/models/qwen3_asr/live_text.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_asr {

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
  // text continues after as many words (or, in text without spaces, code
  // points) as were sent past the last word both agree on, so nothing is sent
  // twice or cut inside a word or a character.
  const auto is_space = [](char c) {
    return c == ' ' || c == '\t' || c == '\n';
  };
  const auto is_continuation = [](char c) {
    return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U;
  };
  std::size_t common = 0U;
  while (common < emitted.size() && common < final_text.size() &&
         emitted[common] == final_text[common]) {
    ++common;
  }
  std::size_t boundary = common;
  while (boundary > 0U && !is_space(emitted[boundary - 1U])) {
    --boundary;
  }
  const bool words = boundary > 0U || std::ranges::any_of(emitted, is_space) ||
                     std::ranges::all_of(emitted, [](char c) {
                       return static_cast<unsigned char>(c) < 0x80U;
                     });
  std::size_t at = boundary;
  if (words) {
    std::size_t sent_words = 0U;
    for (std::size_t i = boundary; i < emitted.size();) {
      while (i < emitted.size() && is_space(emitted[i])) {
        ++i;
      }
      if (i == emitted.size()) {
        break;
      }
      ++sent_words;
      while (i < emitted.size() && !is_space(emitted[i])) {
        ++i;
      }
    }
    for (std::size_t word = 0U; word < sent_words; ++word) {
      while (at < final_text.size() && is_space(final_text[at])) {
        ++at;
      }
      while (at < final_text.size() && !is_space(final_text[at])) {
        ++at;
      }
    }
  } else {
    const std::size_t sent_points =
        static_cast<std::size_t>(std::ranges::count_if(
            emitted, [&](char c) { return !is_continuation(c); }));
    for (std::size_t point = 0U; point < sent_points && at < final_text.size();
         ++point) {
      ++at;
      while (at < final_text.size() && is_continuation(final_text[at])) {
        ++at;
      }
    }
  }
  return std::string(final_text.substr(at));
}

}  // namespace gufo::models::qwen3_asr
