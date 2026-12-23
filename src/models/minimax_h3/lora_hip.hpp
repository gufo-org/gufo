#ifndef GUFO_MODELS_MINIMAX_H3_LORA_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_LORA_HIP_HPP_

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <string>
#include <string_view>

#include "src/models/minimax_h3/lora.hpp"

namespace gufo::minimax_h3 {

/// Folds any matching LoRA patches for `tensor_name` in-place onto a GPU
/// row-major BF16 weight matrix `[rows, cols]` using FP32 accumulation.
[[nodiscard]] bool ApplyLoraToBf16Weight(
    const LoraSet* loras, std::string_view tensor_name, void* d_weight_bf16,
    std::size_t rows, std::size_t cols, int device, hipStream_t stream,
    std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // GUFO_MODELS_MINIMAX_H3_LORA_HIP_HPP_
