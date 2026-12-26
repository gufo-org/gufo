#include "src/families/qwen/npu/dense_weights.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#include "src/platform/npu/host_ops.hpp"

namespace gufo::npu {

void PackDenseWeights(int K, int N, int extra, std::uint8_t* out,
                      const std::function<void(int, float*)>& column) {
  constexpr int kInputs = 64, kOutputs = 128;
  const int steps = K / kInputs;
  host::ParallelFor(
      std::size_t(N / kOutputs), 1, [&](std::size_t lo, std::size_t hi) {
        std::vector<float> columns(std::size_t(kOutputs) * std::size_t(K));
        std::vector<float> blocks(8 * kDenseTileBlocks);
        for (std::size_t tile = lo; tile < hi; ++tile) {
          std::ranges::fill(columns, 0.0f);
          for (int c = 0; c < kOutputs; ++c)
            column(int(tile) * kOutputs + c,
                   columns.data() + std::size_t(c) * std::size_t(K));
          for (int step = 0; step < steps; ++step) {
            float* block = blocks.data();
            // [superblock 8][block row 8][b 2][c 8] blocks of 8 consecutive k
            for (int sb = 0; sb < 8; ++sb)
              for (int br = 0; br < 8; ++br)
                for (int b = 0; b < 2; ++b)
                  for (int c = 0; c < 8; ++c, block += 8)
                    std::memcpy(
                        block,
                        columns.data() +
                            std::size_t(sb * 16 + b * 8 + c) * std::size_t(K) +
                            std::size_t(step * kInputs + br * 8),
                        8 * sizeof(float));
            host::EncodeBfp16Blocks(
                blocks.data(), kDenseTileBlocks,
                out + (tile * std::size_t(steps + extra) + std::size_t(step)) *
                          kDenseTileBlocks * kDenseBlockBytes,
                kDenseBlockBytes);
          }
        }
      });
}

}  // namespace gufo::npu
