#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::minimax_h3::dit_ops {
// Projection operands are packed into 512-byte fragments of 16 rows and 16
// columns, [K/16][row/16][K%16/8][row%16][8]. Activations hold PaddedRows(rows)
// rows, whose tail is never read back.
constexpr __host__ __device__ std::uint32_t PaddedRows(std::uint32_t rows) {
  return (rows + 63U) / 64U * 64U;
}
// Keys are multiplied by log2(e) / sqrt(128), so that the weight of a key is
// 2^(query * key).
constexpr float kKeyScale = 0.12751743F;

// Exact BF16 permutation from [row][K]. Columns must be divisible by 64. The
// input and the output must not overlap.
void LaunchPackDense(const std::uint16_t* input, std::uint16_t* output,
                     std::uint32_t rows, std::uint32_t columns,
                     hipStream_t stream);
// Restore row-major diagnostic tensors; same extent/non-overlap contract.
void LaunchUnpackDense(const std::uint16_t* input, std::uint16_t* output,
                       std::uint32_t rows, std::uint32_t columns,
                       hipStream_t stream);
// Pack the checkpoint's interleaved [head][Q, K, V][128] rows with the queries
// and keys of every head first, then all values.
void LaunchPackQkvWeights(const std::uint16_t* input, std::uint16_t* output,
                          hipStream_t stream);
// Pack the gate and up halves separately, without changing BF16 weights.
void LaunchPackFfnUpWeights(const std::uint16_t* input, std::uint16_t* output,
                            hipStream_t stream);
// RMSNorm and MLP AdaLN (modulation slots 3/4) of row-major activations, in the
// packed layout.
void LaunchPackedMlpAdaLn(const std::uint16_t* input,
                          const std::uint16_t* weight,
                          const std::uint16_t* modulation,
                          const std::uint32_t* row_map, std::uint16_t* output,
                          std::uint32_t rows, hipStream_t stream);
// The same before attention (slots 0/1).
void LaunchPackedAttentionAdaLn(const std::uint16_t* input,
                                const std::uint16_t* weight,
                                const std::uint16_t* modulation,
                                const std::uint32_t* row_map,
                                std::uint16_t* output, std::uint32_t rows,
                                hipStream_t stream);
// Weights and input are packed. Queries and keys follow RMSNorm and RoPE, and
// keys include kKeyScale. They are [head][row/16][d/16] fragments of
// [row%16][d%16] over PaddedRows(rows). Values are the same fragments
// transposed, with zero tails; their columns d%16 >= 8 hold the last eight rows
// before the first eight. All outputs must be disjoint from one another and the
// packed input.
void LaunchQkv(const std::uint16_t* packed_weight,
               const std::uint16_t* packed_input,
               const std::uint16_t* query_weight,
               const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
               const std::uint16_t* rope_sin, std::uint16_t* query,
               std::uint16_t* key, std::uint16_t* value, std::uint32_t rows,
               hipStream_t stream);
// Both inputs are packed. The projections round to BF16 before SwiGLU;
// the output is already packed for LaunchFfnDown.
void LaunchFfnUp(const std::uint16_t* packed_weight,
                 const std::uint16_t* packed_input, std::uint16_t* output,
                 const float* silu_lookup, std::uint32_t rows,
                 hipStream_t stream);
// H3's 14336 -> 5376 feed-forward projection of packed operands, rounded to
// BF16, times the gate in modulation slot 5, plus the residual. The residual
// and the output are row-major and may be the same tensor.
void LaunchFfnDown(const std::uint16_t* packed_weight,
                   const std::uint16_t* packed_input,
                   const std::uint16_t* residual,
                   const std::uint16_t* modulation,
                   const std::uint32_t* row_map, std::uint16_t* output,
                   std::uint32_t rows, hipStream_t stream);
// The same for the 7168 -> 5376 attention output, with the gate in slot 2.
void LaunchAttentionOutput(const std::uint16_t* packed_weight,
                           const std::uint16_t* packed_input,
                           const std::uint16_t* residual,
                           const std::uint16_t* modulation,
                           const std::uint32_t* row_map, std::uint16_t* output,
                           std::uint32_t rows, hipStream_t stream);
// The attention output alone, for diagnostics.
void LaunchAttentionBranch(const std::uint16_t* packed_weight,
                           const std::uint16_t* packed_input,
                           std::uint16_t* output, std::uint32_t rows,
                           hipStream_t stream);
}  // namespace gufo::minimax_h3::dit_ops
