// Clef-2's request: the prompt with the token span of every question and
// option, and the answers. It follows the official joint_schema_model.py
// (Cloudflare/clef-2) token by token and field by field. No GPU code.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::clef_2 {

using Tokens = std::vector<std::uint32_t>;
/// Text to tokens; spellings of control tokens in it become those tokens, as
/// the official tokenizer reads them.
using Tokenize = std::function<Tokens(std::string_view)>;

/// Half-open range of prompt positions.
struct TokenSpan {
  std::uint32_t begin{0};
  std::uint32_t end{0};
  bool operator==(const TokenSpan&) const = default;
};

/// The values are the rows of the head's type embedding.
enum class QuestionType : std::uint8_t { kNoul = 0, kChoice = 1, kScore = 2 };

struct Question {
  std::string id;
  QuestionType type{QuestionType::kNoul};
  TokenSpan instructions;
  /// In prompt order, which for a choice is not the request's order.
  std::vector<TokenSpan> options;
  std::vector<std::string> option_ids;
};

struct EncodedRequest {
  Tokens tokens;
  std::vector<Question> questions;
};

/// The state as the prompt shows it, and any other value: a string as it is,
/// everything else as Python's json.dumps(ensure_ascii=False, sort_keys=True,
/// separators=(",", ":")) writes it.
[[nodiscard]] std::string Render(const json::Value& value);

/// Throws std::invalid_argument for a request the model cannot answer.
void Validate(const json::Value& request);

/// The text before the state, after which the tokens of the media go.
[[nodiscard]] std::string_view PromptHead() noexcept;

/// The prompt of a valid request. `media` goes between the head and the state.
/// A state that does not fit is cut at its end; std::invalid_argument when the
/// questions alone exceed `max_tokens`.
[[nodiscard]] EncodedRequest Encode(const json::Value& request,
                                    const Tokenize& tokenize,
                                    std::span<const std::uint32_t> media,
                                    std::size_t max_tokens);

/// The response body for one logit per option of every question.
[[nodiscard]] json::Value Answer(const json::Value& request,
                                 const EncodedRequest& encoded,
                                 std::span<const std::vector<float>> logits);

}  // namespace gufo::models::clef_2
