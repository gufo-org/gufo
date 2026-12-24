#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {
namespace {
constexpr std::uint32_t kTerminal = 1U << 31;
constexpr std::uint32_t kLexeme = 1U << 30;
}  // namespace

std::string JsonConstraint::ForcedPrefix(const State& state,
                                         std::size_t max_bytes,
                                         const WhitespaceStyle* style,
                                         char previous_byte) const {
  if (state.empty() || max_bytes == 0 || Complete(state) || InReasoning(state))
    return {};
  const auto* ws_lexeme = JsonSchemaLexeme::Whitespace().get();
  Stacks cur = state.Get();
  std::string out;
  out.reserve(std::min<std::size_t>(max_bytes, 64));
  char prev = previous_byte;
  bool depth_changed = false;
  while (out.size() < max_bytes) {
    if (cur.empty() || Complete(cur) || InReasoning(cur))
      break;
    std::bitset<256> bytes;
    bool optional_ws = false;
    bool blocked = false;
    for (const auto& stack : cur) {
      if (stack.symbols.empty()) {
        blocked = true;
        break;
      }
      const auto sym = stack.symbols.back();
      if (sym & kLexeme) {
        if (lexemes_.at(sym & ~kLexeme).get() == ws_lexeme) {
          optional_ws = true;
        } else {
          blocked = true;
          break;
        }
      } else {
        bytes |= classes_.at(sym & ~kTerminal);
      }
    }
    if (blocked || bytes.count() != 1) {
      // Even when the value after ':' offers a choice (boolean, number, union),
      // emit the observed post-colon space (e.g., `": "`) so pretty-printed
      // BPE tokenizers match their merged `": "` token instead of stopping at
      // bare `":"`.
      if (optional_ws && style != nullptr && !out.empty() && prev == ':' &&
          style->has_colon && !style->after_colon.empty() &&
          out.size() + style->after_colon.size() <= max_bytes) {
        auto next = cur;
        bool ok = true;
        for (unsigned char b : style->after_colon) {
          next = Advance(next, b);
          if (next.empty()) {
            ok = false;
            break;
          }
        }
        if (ok)
          out.append(style->after_colon);
      }
      break;
    }
    unsigned char forced = 0;
    for (std::size_t b = 0; b < 256; ++b) {
      if (bytes.test(b)) {
        forced = static_cast<unsigned char>(b);
        break;
      }
    }
    std::string_view ws;
    if (optional_ws) {
      if (style == nullptr)
        break;
      const bool pretty_indented =
          (style->has_open &&
           style->after_open.find('\n') != std::string::npos) ||
          (style->has_comma &&
           style->after_comma.find('\n') != std::string::npos);
      if (depth_changed && pretty_indented)
        break;
      if (forced == ':' || forced == ',' || prev == ' ' || prev == '\t') {
        ws = {};
      } else if (prev == '\n') {
        if (forced == '}' || forced == ']') {
          if (!style->has_close)
            break;
          ws = style->before_close;
        } else if (style->has_comma) {
          ws = style->after_comma;
        } else if (style->has_open) {
          ws = style->after_open;
        } else {
          break;
        }
        if (!ws.empty() && ws.front() == '\n')
          ws.remove_prefix(1);
      } else if (forced == '}' || forced == ']') {
        if (style->has_close) {
          ws = style->before_close;
        } else if (style->has_open && !pretty_indented) {
          ws = {};
        } else {
          break;
        }
      } else if (prev == ':') {
        if (!style->has_colon)
          break;
        ws = style->after_colon;
      } else if (prev == ',') {
        if (style->has_comma) {
          ws = style->after_comma;
        } else if (style->has_open) {
          ws = style->after_open;
        } else {
          break;
        }
      } else if (prev == '{' || prev == '[') {
        if (!style->has_open)
          break;
        ws = style->after_open;
      } else if (prev == '\0') {
        ws = {};
      } else {
        break;
      }
    }
    if (out.size() + ws.size() + 1 > max_bytes)
      break;
    auto next = cur;
    bool ok = true;
    for (unsigned char b : ws) {
      next = Advance(next, b);
      if (next.empty()) {
        ok = false;
        break;
      }
    }
    if (!ok)
      break;
    next = Advance(next, forced);
    if (next.empty())
      break;
    out.append(ws);
    out.push_back(static_cast<char>(forced));
    if (forced == '{' || forced == '[' || forced == '}' || forced == ']')
      depth_changed = true;
    prev = static_cast<char>(forced);
    cur = std::move(next);
  }
  return out;
}

std::vector<std::uint32_t> ConstraintVocabulary::TokenizeForcedPrefix(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::string_view bytes, std::size_t max_tokens) const {
  if (bytes.empty() || max_tokens == 0)
    return {};
  const auto is_letter = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  const auto is_json_punct = [](unsigned char c) {
    return c == '"' || c == ':' || c == ',' || c == '{' || c == '}' ||
           c == '[' || c == ']';
  };
  // 1-D Viterbi DP over the vocabulary trie: minimize (token_count,
  // sum_of_token_ids). In BPE vocabularies, lower token IDs correspond to
  // earlier merge ranks, so among equal-token-count splits this selects the
  // canonical BPE split (e.g. `customer` + `_record` over `customer_r` +
  // `ecord`). Forbid tokens that straddle a JSON punctuation/letter boundary.
  const std::size_t n = bytes.size();
  constexpr std::uint32_t kInf = UINT32_MAX;
  struct NodeCost {
    std::uint32_t count{kInf};
    std::uint64_t id_sum{UINT64_MAX};
    std::uint32_t prev{0};
    std::uint32_t token{kInf};
  };
  std::vector<NodeCost> dp(n + 1);
  dp[0] = {.count = 0, .id_sum = 0, .prev = 0, .token = kInf};
  std::size_t farthest = 0;

  for (std::size_t i = 0; i < n; ++i) {
    if (dp[i].count == kInf)
      continue;
    std::uint32_t node = 0;
    bool saw_letter = false;
    bool saw_punct = false;
    for (std::size_t step = 0; i + step < n; ++step) {
      const auto want = static_cast<unsigned char>(bytes[i + step]);
      if (is_letter(want))
        saw_letter = true;
      else if (is_json_punct(want))
        saw_punct = true;
      if (step > 0 && saw_letter && saw_punct)
        break;
      auto child = trie_[node].child;
      while (child != UINT32_MAX && trie_[child].byte != want)
        child = trie_[child].sibling;
      if (child == UINT32_MAX)
        break;
      node = child;
      std::uint32_t best_tok = kInf;
      for (auto tok = trie_[node].token; tok != UINT32_MAX;
           tok = next_token_[tok]) {
        if (!pieces_[tok].stop && tok < best_tok)
          best_tok = tok;
      }
      if (best_tok == kInf)
        continue;
      const std::size_t next_pos = i + step + 1;
      const std::uint32_t cand_count = dp[i].count + 1;
      const std::uint64_t cand_sum = dp[i].id_sum + best_tok;
      if (cand_count < dp[next_pos].count ||
          (cand_count == dp[next_pos].count &&
           cand_sum < dp[next_pos].id_sum)) {
        dp[next_pos] = {.count = cand_count,
                        .id_sum = cand_sum,
                        .prev = static_cast<std::uint32_t>(i),
                        .token = best_tok};
        if (next_pos > farthest)
          farthest = next_pos;
      }
    }
  }
  if (farthest == 0)
    return {};
  std::vector<std::uint32_t> path;
  for (std::size_t pos = farthest; pos > 0; pos = dp[pos].prev)
    path.push_back(dp[pos].token);
  std::ranges::reverse(path);

  std::vector<std::uint32_t> tokens;
  tokens.reserve(std::min(max_tokens, path.size()));
  auto cur = state;
  for (const auto tok : path) {
    if (tokens.size() >= max_tokens || !Allows(grammar, cur, tok))
      break;
    cur = Accept(grammar, cur, tok);
    tokens.push_back(tok);
  }
  return tokens;
}

}  // namespace gufo::sampling
