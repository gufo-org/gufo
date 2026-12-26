#ifndef GUFO_SERVER_TEXT_PUBLICATION_WAIT_HPP_
#define GUFO_SERVER_TEXT_PUBLICATION_WAIT_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gufo::server {

struct TextPendingPublication {
  static constexpr std::size_t kMinimumGainTokens = 4096;
  std::uint64_t checkpoint_id{};
  std::size_t available_tokens{};
  std::size_t pending_tokens{};

  [[nodiscard]] std::size_t Gain() const {
    return pending_tokens - std::min(pending_tokens, available_tokens);
  }
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_PUBLICATION_WAIT_HPP_
