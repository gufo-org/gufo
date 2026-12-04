// Wave32 WGP-mode Q8_0 routed MoE decode kernels for Qwen4-35B-A3B.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4_35b_a3b::rocm {

/// Scratch bytes required by HalowireMoeQ8DecodeRouted (HIP-graph safe).
std::size_t HalowireMoeQ8ScratchBytes(int max_tokens, int hidden_size,
                                      int expert_ff, int experts_used);

/// Runs Q8_0 routed MoE decode: fused gate/up + SwiGLU into `gate_buf`,
/// followed by down projection into `down_buf` (for 1..8 tokens).
/// Returns true on success.
bool HalowireMoeQ8DecodeRouted(const void* gate_w, const void* up_w,
                               const void* down_w, const float* x,
                               const std::int32_t* ids, float* gate_buf,
                               float* down_buf, void* scratch,
                               std::size_t scratch_bytes, int hidden_size,
                               int expert_ff, int n_tokens, int experts_used,
                               hipStream_t stream);

}  // namespace gufo::models::qwen4_35b_a3b::rocm
