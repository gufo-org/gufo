#pragma once

#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>

namespace gufo::test {
// Corrupt a single device logit before the production finite-row check.
template<std::size_t Row>
void PoisonLogit(const float* logits, std::uint32_t* flags, std::size_t rows,
                 std::size_t vocab, hipStream_t stream) {
  if (Row >= rows)
    throw std::logic_error("poison row outside batch");
  HIP_CHECK(hipMemsetAsync(const_cast<float*>(logits) + Row * vocab, 0xff,
                           sizeof(float), stream));
  hip::CheckLoraLogits(logits, flags, rows, vocab, stream);
}
inline void PoisonLastLogit(const float* logits, std::uint32_t* flags,
                            std::size_t rows, std::size_t vocab,
                            hipStream_t stream) {
  HIP_CHECK(hipMemsetAsync(const_cast<float*>(logits) + (rows - 1) * vocab,
                           0xff, sizeof(float), stream));
  hip::CheckLoraLogits(logits, flags, rows, vocab, stream);
}
}  // namespace gufo::test
