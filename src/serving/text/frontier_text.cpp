#include "src/serving/text/frontier_text.hpp"

#include <algorithm>
#include <string_view>

namespace gufo::server {
namespace {
// Unicode White_Space and the separators Python's str.strip also removes:
// what chat templates trim from the ends of message content.
bool TrimmedWhitespace(std::string_view text) {
  if (text.empty())
    return false;
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    char32_t cp = lead;
    std::size_t length = 1;
    if (lead >= 0x80) {
      // No whitespace needs four bytes.
      if ((lead & 0xE0) == 0xC0) {
        cp = lead & 0x1F;
        length = 2;
      } else if ((lead & 0xF0) == 0xE0) {
        cp = lead & 0x0F;
        length = 3;
      } else {
        return false;
      }
      if (i + length > text.size())
        return false;
      for (std::size_t k = 1; k < length; ++k) {
        const auto next = static_cast<unsigned char>(text[i + k]);
        if ((next & 0xC0) != 0x80)
          return false;
        cp = (cp << 6) | (next & 0x3F);
      }
    }
    if (!((cp >= 0x09 && cp <= 0x0D) || cp == 0x20 ||
          (cp >= 0x1C && cp <= 0x1F) || cp == 0x85 || cp == 0xA0 ||
          cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
          cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000))
      return false;
    i += length;
  }
  return true;
}
}  // namespace

std::optional<FrontierEnd> FrontierTextEnd(
    std::span<const ContinuationToken> frontier,
    std::span<const ContinuationToken> prompt, std::size_t common,
    const ext::TextModelRunner& runner, TrimEdges edges) {
  const auto piece = [&](ContinuationToken token) {
    return runner.Decode(std::span<const ContinuationToken>(&token, 1));
  };
  // Whether frontier token `at` closes a reply's reasoning, whose end the
  // client got without its whitespace.
  const auto closes_reasoning = [&](std::size_t at) {
    if (edges.starts.empty() || at < edges.starts.front() ||
        at == frontier.size())
      return false;
    const auto close = runner.ReasoningDelimiters().close;
    return !close.empty() && piece(frontier[at]) == close;
  };
  std::size_t f = common, p = common;
  // Bytes one side has consumed past the other's last token boundary.
  std::string ahead;
  bool frontier_ahead = false;
  // Whitespace was just dropped at a reply edge. A prompt ending there would
  // gain whitespace it never had, unless later text follows the edge.
  bool trimmed = false;
  for (;;) {
    if (ahead.empty()) {
      if (f == frontier.size())
        return FrontierEnd{p, {}, f};
      if (p == prompt.size()) {
        if (trimmed || f == common)
          return std::nullopt;
        return FrontierEnd{p, {}, f};
      }
      if (frontier[f] == prompt[p]) {
        ++f;
        ++p;
        trimmed = false;
        continue;
      }
      trimmed = false;
      ahead = piece(frontier[f++]);
      frontier_ahead = true;
      if (ahead.empty())
        return std::nullopt;
    }
    const auto lagging = frontier_ahead ? prompt : frontier;
    auto& at = frontier_ahead ? p : f;
    if (at == lagging.size()) {
      if (frontier_ahead)
        return std::nullopt;
      return FrontierEnd{p, std::move(ahead), f};
    }
    const auto next = piece(lagging[at++]);
    const auto n = std::min(ahead.size(), next.size());
    if (next.empty() || ahead.compare(0, n, next, 0, n) != 0) {
      --at;
      if (!frontier_ahead || !TrimmedWhitespace(ahead))
        return std::nullopt;
      // `ahead` is the rest of frontier token f - 1; all of it when the
      // whitespace starts at that token.
      const auto first = f - 1;
      const bool whole = ahead.size() == piece(frontier[first]).size();
      while (f < frontier.size() && frontier[f] != prompt[p] &&
             TrimmedWhitespace(piece(frontier[f])))
        ++f;
      if (f < frontier.size() && frontier[f] != prompt[p])
        return std::nullopt;
      if (std::ranges::find(edges.ends, f) == edges.ends.end() &&
          (!whole ||
           std::ranges::find(edges.starts, first) == edges.starts.end()) &&
          !closes_reasoning(f))
        return std::nullopt;
      trimmed = true;
      ahead.clear();
      continue;
    }
    if (next.size() <= ahead.size()) {
      ahead.erase(0, n);
    } else {
      ahead = next.substr(n);
      frontier_ahead = !frontier_ahead;
    }
  }
}

}  // namespace gufo::server
