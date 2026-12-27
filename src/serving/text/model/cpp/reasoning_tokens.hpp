#ifndef GUFO_SERVER_REASONING_TOKENS_HPP_
#define GUFO_SERVER_REASONING_TOKENS_HPP_

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::server {

/// Generated tokens with reasoning text, excluding the delimiters. Text output
/// has none. Reasoning the prompt opened ends at `close`, after any repeated
/// `open`; an automatic output counts only a block it opens itself, after blank
/// text. An unclosed block counts to the end.
[[nodiscard]] std::size_t CountReasoningTokens(
    std::string_view text, std::span<const std::size_t> ends,
    ext::InitialOutputState initial, const ext::ReasoningMarkup& reasoning);
[[nodiscard]] std::size_t CountReasoningTokens(
    std::span<const tokenization::TokenId> tokens,
    ext::InitialOutputState initial, const ext::ReasoningMarkup& reasoning,
    const std::function<std::string(tokenization::TokenId)>& decode);

}  // namespace gufo::server

#endif  // GUFO_SERVER_REASONING_TOKENS_HPP_
