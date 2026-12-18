#ifndef GUFO_RUNTIME_SPECULATIVE_NUMBERED_LINES_HPP_
#define GUFO_RUNTIME_SPECULATIVE_NUMBERED_LINES_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::speculative {

/// Text that tools show with line numbers (`cat -n`, read tools) and that an
/// answer copies without them. A numbered line is optional blanks, a line
/// number, and a separator: a tab, `→`, or `:`/`|` with one optional space.
/// Runs of at least kMinNumberedLines lines numbered n, n + 1, ... form a
/// block; each block's text, without the numbers, is one entry.
inline constexpr std::size_t kMinNumberedLines = 3;

namespace detail {

struct NumberedLine {
  bool numbered{false};
  std::uint64_t number{0};
  std::size_t text{0};  ///< offset of the line's text after its separator
};

inline NumberedLine ParseNumberedLine(std::string_view line) {
  std::size_t i = 0;
  while (i < line.size() && (line[i] == ' ' || line[i] == '\t'))
    ++i;
  const std::size_t digits = i;
  std::uint64_t number = 0;
  while (i < line.size() && i - digits < 9 && line[i] >= '0' && line[i] <= '9')
    number = 10 * number + static_cast<std::uint64_t>(line[i++] - '0');
  if (i == digits || i == line.size())
    return {};
  if (line[i] == '\t')
    return {true, number, i + 1};
  if (line.substr(i, 3) == "\xE2\x86\x92")  // →
    return {true, number, i + 3};
  if (line[i] == ':' || line[i] == '|') {
    ++i;
    if (i < line.size() && line[i] == ' ')
      ++i;
    return {true, number, i};
  }
  return {};
}

}  // namespace detail

/// The numbered blocks of `text`, without their line numbers.
inline std::vector<std::string> StripNumberedLines(std::string_view text) {
  std::vector<std::string> blocks;
  std::string block;
  std::size_t lines = 0;
  std::uint64_t next = 0;
  const auto finish = [&] {
    if (lines >= kMinNumberedLines)
      blocks.push_back(std::move(block));
    block.clear();
    lines = 0;
  };
  std::size_t start = 0;
  while (start <= text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos)
      end = text.size();
    const auto line = text.substr(start, end - start);
    const auto parsed = detail::ParseNumberedLine(line);
    if (!parsed.numbered || (lines != 0 && parsed.number != next))
      finish();
    if (parsed.numbered) {
      if (lines != 0)
        block += '\n';
      block += line.substr(parsed.text);
      ++lines;
      next = parsed.number + 1;
    }
    start = end + 1;
  }
  finish();
  return blocks;
}

}  // namespace gufo::speculative

#endif  // GUFO_RUNTIME_SPECULATIVE_NUMBERED_LINES_HPP_
