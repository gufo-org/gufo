#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_SSM_BOUNDARY_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_SSM_BOUNDARY_HIP_HPP_

// The convolution rows at the tile edges of the fused SSM projection that
// kernels_gemm.hip.cpp launches (DenseF16SsmGemm). Private to that unit, like
// kernels_common.hip.hpp.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_regw_launch.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr unsigned kSsmProjectionTileTokens = kRegWTileTokens;

// The fused projection leaves each 128-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS. A
// thread takes four channels of a tile's three boundary tokens.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride,
                                      std::uint32_t history_stride) {
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::uint32_t t0 = blockIdx.y * kSsmProjectionTileTokens;
  if (c >= channels) {
    return;
  }
  float4 taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    taps[j] = *reinterpret_cast<const float4*>(w + (c + j) * 4);
  // Input rows t0 - 3 .. t0 + 2.
  float4 v[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int src = static_cast<int>(t0) - 3 + j;
    v[j] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (src < 0)
      v[j] = *reinterpret_cast<const float4*>(
          history + static_cast<std::size_t>(src + 3) * history_stride + c);
    else if (src < static_cast<int>(n_tokens))
      v[j] = *reinterpret_cast<const float4*>(
          qkv + static_cast<std::size_t>(src) * stride + c);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const std::uint32_t t = t0 + z;
    if (t >= n_tokens)
      break;
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * channels +
                               c) = float4{
        SsmConv4Value(taps[0], v[z].x, v[z + 1].x, v[z + 2].x, v[z + 3].x),
        SsmConv4Value(taps[1], v[z].y, v[z + 1].y, v[z + 2].y, v[z + 3].y),
        SsmConv4Value(taps[2], v[z].z, v[z + 1].z, v[z + 2].z, v[z + 3].z),
        SsmConv4Value(taps[3], v[z].w, v[z + 1].w, v[z + 2].w, v[z + 3].w)};
  }
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_SSM_BOUNDARY_HIP_HPP_
