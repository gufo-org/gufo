#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

// Physical bytes of one K or V row. Kernel arguments stay in logical channels.
constexpr std::size_t KvCacheRowBytes(std::size_t channels) noexcept {
#if defined(GUFO_QWEN4_KV8)
  return channels / 32 * 34;
#else
  return channels * sizeof(std::uint16_t);  // FP16
#endif
}

}  // namespace gufo::models::qwen4exp::rocm
