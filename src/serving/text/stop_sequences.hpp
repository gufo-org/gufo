#ifndef GUFO_SERVER_STOP_SEQUENCES_HPP_
#define GUFO_SERVER_STOP_SEQUENCES_HPP_

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::server {

inline constexpr std::size_t kMaxStopSequences = 64;
inline constexpr std::size_t kMaxStopSequenceBytes = 4096;
inline constexpr std::size_t kMaxStopTotalBytes = 16384;

inline void ValidateStopSequences(const std::vector<std::string>& sequences,
                                  std::size_t max_count = kMaxStopSequences) {
  if (sequences.size() > max_count)
    throw std::invalid_argument("too many stop sequences (maximum " +
                                std::to_string(max_count) + ")");
  std::size_t bytes = 0;
  for (const auto& sequence : sequences) {
    if (sequence.empty() || sequence.size() > kMaxStopSequenceBytes)
      throw std::invalid_argument("stop sequences must contain 1 to " +
                                  std::to_string(kMaxStopSequenceBytes) +
                                  " UTF-8 bytes");
    bytes += sequence.size();
    if (bytes > kMaxStopTotalBytes)
      throw std::invalid_argument("stop sequences exceed the total byte limit");
  }
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_STOP_SEQUENCES_HPP_
