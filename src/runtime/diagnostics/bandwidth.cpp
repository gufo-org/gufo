#include "src/runtime/diagnostics/bandwidth.hpp"

namespace gufo::diagnostics {

std::uint64_t ReadMemory(const std::uint8_t* data, std::size_t size) noexcept {
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < size; ++i)
    sum += data[i];
  return sum;
}

}  // namespace gufo::diagnostics
