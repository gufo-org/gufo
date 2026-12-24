#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_TILE_ORDER_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_TILE_ORDER_HIP_HPP_

// Launch order of the wide prefill GEMM tiles (kernels_gemm.hip.cpp,
// kernels_regw_gemm.hip.cpp). Private to the HIP units.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Tile order of the wide prefill GEMMs (grid.x token tiles, grid.y row
/// tiles): token tiles go in groups, and each group sweeps every row tile in
/// launch order before the next group starts, so a group's activations stay
/// in the caches while the weights stream past. A smaller group keeps them
/// cached more surely but streams the weights once more per group, so the
/// group size follows the weight bytes (RasterGroupTokens). Grids up to one
/// group keep their order. Only the block-to-tile assignment changes, so
/// every output tile is computed by the same code from the same operands.
struct RasterTile {
  unsigned token_tile;  // absolute token tile
  unsigned group_tile;  // token tile within its group
  unsigned row_tile;
  unsigned group_width;  // token tiles in this group
};

/// Token rows per raster group for an m x k weight matrix stored in
/// `block_bytes` per 32 values (34 for Q8_0, 64 for F16/BF16). Measured on
/// gfx1151 (dense GEMM bench, 4,096 and 14,208 tokens): matrices up to
/// 8 MiB (router, recurrent gates, indexer, shared-expert and HC
/// projections) are fastest with 256-token groups, larger ones (attention,
/// GDN input and output projections) with 1,024; a single 4,096-token group
/// was up to a third slower on the small matrices. The larger matrices keep
/// one group below 4,096 tokens: 1,024-token groups slowed Qwen4 prefill by
/// up to 2 % at 1,536 to 3,072 tokens.
__host__ __device__ __forceinline__ unsigned RasterGroupTokens(
    std::size_t batch, std::size_t m, std::size_t k, unsigned block_bytes) {
  if (m * (k / 32) * block_bytes <= (std::size_t{8} << 20))
    return 256U;
  if (block_bytes == 64 && m * (k / 32) * block_bytes > (std::size_t{24} << 20))
    return 4096U;
  return batch >= 4096 ? 1024U : 4096U;
}

template<int BN>
__device__ __forceinline__ RasterTile GroupedRasterTile(unsigned group_tokens) {
  const unsigned group_tiles = max(1U, group_tokens / BN);
  const unsigned per_group = group_tiles * gridDim.y;
  const unsigned linear = (blockIdx.y * gridDim.x) + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * group_tiles;
  const unsigned width = min(group_tiles, gridDim.x - first);
  const unsigned rem = linear - (group * per_group);
  return {first + (rem % width), rem % width, rem / width, width};
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_TILE_ORDER_HIP_HPP_
