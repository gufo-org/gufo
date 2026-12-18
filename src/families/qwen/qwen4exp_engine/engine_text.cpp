// Text on the target: tokenizer queries and the prompt's numbered lines as
// greedy copies write them.
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/runtime/speculative/numbered_lines.hpp"

namespace gufo::models::qwen4exp {

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

std::uint8_t Model::TokenShape(std::int32_t token) const {
  std::call_once(token_shapes_once_, [&] {
    token_shapes_.resize(VocabSize());
    for (std::size_t t = 0; t < token_shapes_.size(); ++t) {
      const std::string text = TokenText(static_cast<std::int32_t>(t));
      std::uint8_t shape = 0;
      if (text.find('\n') != std::string::npos)
        shape |= 1;
      if (text.find_first_not_of(" \t") == std::string::npos)
        shape |= 2;
      token_shapes_[t] = shape;
    }
  });
  return token >= 0 && static_cast<std::size_t>(token) < token_shapes_.size()
             ? token_shapes_[static_cast<std::size_t>(token)]
             : 0;
}

bool Model::IsLineBreakToken(std::int32_t token) const {
  return (TokenShape(token) & 1) != 0;
}

bool Model::IsBlankToken(std::int32_t token) const {
  return (TokenShape(token) & 2) != 0;
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

void Session::ClearLineView() {
  view_lookup_.Clear();
  view_tokens_.clear();
  view_scanned_ = 0;
  view_last_ = -1;
}

void Session::ExtendLineView() {
  // The prompt part of the history: answers are copied from the prompt.
  const auto request_start = lookup_.Save().request_start;
  const std::size_t end =
      request_start == speculative::PromptLookup<>::kNoState
          ? tokens_.size()
          : std::min<std::size_t>(request_start, tokens_.size());
  if (view_scanned_ > tokens_.size() ||
      (view_scanned_ != 0 && tokens_[view_scanned_ - 1] != view_last_))
    ClearLineView();
  if (end <= view_scanned_)
    return;
  const auto& tokenizer = *model_->tokenizer_;
  std::vector<tokenization::TokenId> range(tokens_.begin() + view_scanned_,
                                           tokens_.begin() + end);
  const auto blocks = speculative::StripNumberedLines(tokenizer.Decode(range));
  for (const auto& block : blocks) {
    for (const auto token :
         tokenizer.Encode(block, {.parse_special_tokens = false}))
      view_tokens_.push_back(static_cast<std::int32_t>(token));
    view_tokens_.push_back(-1);
  }
  view_scanned_ = end;
  view_last_ = tokens_[end - 1];
  if (!blocks.empty())
    view_lookup_.Extend(view_tokens_);
}

}  // namespace gufo::models::qwen4exp
