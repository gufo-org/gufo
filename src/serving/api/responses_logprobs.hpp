#ifndef GUFO_SERVER_RESPONSES_LOGPROBS_HPP_
#define GUFO_SERVER_RESPONSES_LOGPROBS_HPP_

#include "src/serving/text/logprobs.hpp"

namespace gufo::server {

/// A range in the UTF-8-normalized, unfiltered model output.
struct TextSourceSpan {
  std::size_t begin;
  std::size_t size;
};

}  // namespace gufo::server
#endif  // GUFO_SERVER_RESPONSES_LOGPROBS_HPP_
