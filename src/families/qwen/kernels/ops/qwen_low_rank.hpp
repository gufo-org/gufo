#ifndef GUFO_MODELS_QWEN_HIP_OPS_LOW_RANK_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_LOW_RANK_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/low_rank.hpp>

namespace gufo::hip {

void LaunchSwiGLUQuantizeQ8_1WithPrimal(const float* gate, const float* up,
                                        void* q8_1_out, float* primal,
                                        std::size_t batch, std::size_t k,
                                        hipStream_t stream);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_OPS_LOW_RANK_HPP_
