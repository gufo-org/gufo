#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_LAUNCH_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_LAUNCH_HIP_HPP_

// The register-weight GEMMs of kernels_regw_gemm.hip.cpp, launched by the
// dense routes of kernels_gemm.hip.cpp. Private to the HIP units.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Token rows of a RegWGemm tile; SsmConvBoundaryKernel follows its edges.
inline constexpr int kRegWTileTokens = 128;

enum class RegWOut {
  kPlain,  // y[batch][m]
  kSsm,    // the SSM projection fused with its convolution
};

struct RegWArgs {
  const void* w{nullptr};
  const __half* x{nullptr};  // [batch][stride]
  float* y{nullptr};
  std::size_t batch{0};
  std::size_t m{0};       // a multiple of 256
  std::size_t k{0};       // a multiple of 64
  std::size_t stride{0};  // values between activation rows
  unsigned first_row_tile{0};
  // Row tiles of a token tile that run back to back; divides the row tiles.
  unsigned row_group{1};
  unsigned group_tokens{0};  // set by LaunchRegWGemm
  // kSsm: taps [channels][4], output [batch][channels], raw rows to keep.
  const float* conv_w{nullptr};
  float* conv_out{nullptr};
  std::uint32_t conv_channels{0};
  PassCheckpoints checkpoints{};
};

/// Rows [256 first_row_tile, + 256 row_tiles) of w times x.
void LaunchRegWGemm(DenseWeights weights, RegWOut out, RegWArgs args,
                    unsigned row_tiles, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_REGW_LAUNCH_HIP_HPP_
