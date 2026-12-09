#include "src/models/qwen3_tts/text_stream.hpp"

namespace gufo::models::qwen3_tts {
namespace {

bool IsAsciiSpace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' ||
         ch == '\f';
}

}  // namespace

bool IncrementalTextTokenizer::Drain(bool end, std::vector<std::uint32_t>* ids,
                                     std::string* error) {
  std::size_t cut = end ? pending_.size() : 0;
  for (std::size_t i = pending_.size(); !end && i > 1; --i) {
    // A space or tab ends any pre-token before it unless that pre-token is
    // whitespace itself; a line break can still join a punctuation run.
    const char ch = pending_[i - 1];
    if ((ch == ' ' || ch == '\t') && !IsAsciiSpace(pending_[i - 2])) {
      cut = i - 1;
      break;
    }
  }
  if (cut == 0) {
    return true;
  }
  std::vector<std::uint32_t> encoded;
  if (!tokenizer_->Encode(std::string_view(pending_).substr(0, cut), &encoded,
                          error)) {
    return false;
  }
  ids->insert(ids->end(), encoded.begin(), encoded.end());
  pending_.erase(0, cut);
  return true;
}

}  // namespace gufo::models::qwen3_tts
