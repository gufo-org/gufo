#ifndef GUFO_FAMILIES_QWEN_EAGER_TILED_GEMM_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_TILED_GEMM_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <span>
#include <unordered_set>

#include "src/families/qwen/eager/packed_rows.hpp"

namespace gufo::qwen::eager {

// Prompt GEMMs over BF16 weights stored in tiles of 16 rows by 16 columns: the
// first eight columns of the 16 rows, then the last eight, 512 bytes in all.
// The tiles of one block of 16 columns are contiguous. The waves that share a
// token tile advance through the columns together, so they read the weights
// front to back at the memory rate, where a row-major matrix gives each wave a
// stream of its own.

/// The tokens an input of `tokens` must have storage for. The extra ones are
/// read and ignored.
[[nodiscard]] constexpr std::size_t TiledGemmTokenCapacity(std::size_t tokens) {
  return (tokens + 63) / 64 * 64;
}

/// How the products of an output are summed. BF16 products are exact in FP32,
/// so the order alone decides the result. These are the orders of the library
/// kernels the models were validated with, bit for bit.
enum class TiledGemmOrder {
  /// hipBLASLt's BF16 WMMA kernel: `v_dot2_f32_bf16` over ascending column
  /// pairs. Token tile `t` starts at column `128 * (t % 32)`, for as many
  /// starts as the columns hold, and wraps.
  kPairs,
  /// hipBLAS's FP32 kernel for more than 64 tokens: one fused multiply-add per
  /// column. The start column depends on the row, not on the token.
  kSingles,
  /// The same up to 64 tokens: three partial sums, of every third block of 16
  /// columns, added last.
  kSinglesOfThree,
};

/// The order hipBLAS's FP32 kernels sum `tokens` in.
[[nodiscard]] constexpr TiledGemmOrder TiledGemmSingles(std::size_t tokens) {
  return tokens <= 64 ? TiledGemmOrder::kSinglesOfThree
                      : TiledGemmOrder::kSingles;
}

/// Rows and columns a tiled GEMM covers.
[[nodiscard]] bool SupportsTiledGemm(std::size_t rows, std::size_t columns);

/// The matrices of a model that hold tiles instead of rows.
class TiledWeights {
public:
  /// Rearranges `sources`, which must be in memory the GPU can write, in place
  /// on `stream` and waits. Returns false and leaves all of them row-major when
  /// a shape is not covered or the device has no memory for a copy of the
  /// largest matrix.
  [[nodiscard]] bool Tile(std::span<const PackedSource> sources,
                          hipStream_t stream);

  [[nodiscard]] bool Contains(const void* weights_bfloat16) const {
    return matrices_.contains(weights_bfloat16);
  }

private:
  std::unordered_set<const void*> matrices_;
};

/// A matrix of a GEMM and where its `[batch, rows]` results go.
struct TiledProduct {
  const void* weights{nullptr};
  float* output{nullptr};
  std::size_t rows{0};
};

inline constexpr std::size_t kTiledGemmMaxProducts = 3;

/// `output[batch, rows] = inputs[batch, columns] * weights[rows, columns]^T`
/// with FP32 results for up to three tiled matrices, in one launch if that is
/// faster. Returns false for a shape it does not cover.
[[nodiscard]] bool LaunchTiledGemm(std::span<const TiledProduct> products,
                                   const void* inputs_bfloat16,
                                   std::size_t batch, std::size_t columns,
                                   TiledGemmOrder order, hipStream_t stream);

/// The BF16 products `silu(gate) * up` of two such GEMMs in the order of
/// `kPairs`, which are rounded to BF16 before, as is the activation. False when
/// the separate kernels are faster.
[[nodiscard]] bool LaunchTiledSwiGLU(const void* gate_tiled,
                                     const void* up_tiled,
                                     const void* inputs_bfloat16,
                                     void* output_bfloat16, std::size_t batch,
                                     std::size_t rows, std::size_t columns,
                                     hipStream_t stream);

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_TILED_GEMM_HPP_
