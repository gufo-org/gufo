#ifndef GUFO_FAMILIES_QWEN_EAGER_STREAMED_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_STREAMED_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::qwen::eager {

/// Reads an array without keeping it in the caches. A model's weights do not
/// fit them and are used once per pass, so filling the caches with weights
/// costs bandwidth and evicts the activations.
///
/// `base` is the same for a whole wave, and the reads stay within 2 GiB of it.
template<typename Value>
class Streamed {
  static_assert(sizeof(Value) == 4 || sizeof(Value) == 12 ||
                sizeof(Value) == 16);

public:
  __device__ __forceinline__ explicit Streamed(const Value* base) {
    const auto address = reinterpret_cast<std::uint64_t>(base);
    const std::uint64_t low = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(address)));
    const std::uint64_t high =
        static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<std::uint32_t>(address >> 32U)));
    resource_ = __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(low | (high << 32U)), kStride, kRecords,
        kFormat);
  }

  __device__ __forceinline__ Value operator[](std::uint32_t index) const {
    const int offset = static_cast<int>(index * sizeof(Value));
    if constexpr (sizeof(Value) == 4)
      return __builtin_bit_cast(Value, __builtin_amdgcn_raw_buffer_load_b32(
                                           resource_, offset, 0, kNoAllocate));
    if constexpr (sizeof(Value) == 12) {
      const auto words = __builtin_amdgcn_raw_buffer_load_b96(resource_, offset,
                                                              0, kNoAllocate);
      const Words value{{words[0], words[1], words[2]}};
      return __builtin_bit_cast(Value, value);
    }
    if constexpr (sizeof(Value) == 16)
      return __builtin_bit_cast(Value, __builtin_amdgcn_raw_buffer_load_b128(
                                           resource_, offset, 0, kNoAllocate));
  }

private:
  struct Words {
    std::uint32_t words[3];
  };
  static constexpr short kStride = 0;
  static constexpr int kRecords = 0x7FFFFFFF;
  static constexpr int kFormat = 0x31004000;
  /// The SLC and DLC bits, which on gfx11 stream through the L2 cache and ask
  /// for no allocation in the memory-side cache.
  static constexpr int kNoAllocate = 6;

  __amdgpu_buffer_rsrc_t resource_;
};

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_STREAMED_HPP_
