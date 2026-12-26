#ifndef GUFO_FORMATS_GGUF_TENSOR_SIZER_HPP_
#define GUFO_FORMATS_GGUF_TENSOR_SIZER_HPP_

#include <cstddef>
#include <cstdint>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::core {

/// Encoded bytes of a tensor whose storage type core does not know, or zero
/// when nothing describes it. Called while the header parses: `file` has its
/// metadata, but no tensors yet.
using TensorSizer = std::size_t (*)(const GgufReader& file, std::uint32_t type,
                                    std::uint64_t elements,
                                    std::uint64_t first_dimension) noexcept;

/// Installs the sizer every reader opened from now on asks after core's own
/// types miss; null removes it. The tensor format registry
/// (runtime/quant/tensor_format.hpp) is its only production caller.
void SetTensorSizer(TensorSizer sizer) noexcept;

}  // namespace gufo::core

#endif  // GUFO_FORMATS_GGUF_TENSOR_SIZER_HPP_
