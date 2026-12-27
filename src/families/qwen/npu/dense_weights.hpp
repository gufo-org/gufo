#pragma once

#include <cstdint>
#include <functional>

namespace gufo::npu {

// Packs the weights [K][N] of one matrix product of the dense designs
// (kernels/qwen3pre, kernels/qwen3aud) at `out`: per column tile of 128
// outputs its K tiles of 64 inputs, 1024 bfp16ebs8 blocks each (8 consecutive
// inputs of an output, 9 bytes), then `extra` K tiles that it leaves alone.
// column(n, out) writes the K weights of output n into zeroed values.
constexpr std::size_t kDenseBlockBytes = 9, kDenseTileBlocks = 1024;
void PackDenseWeights(int K, int N, int extra, std::uint8_t* out,
                      const std::function<void(int, float*)>& column);

}  // namespace gufo::npu
