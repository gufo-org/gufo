#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_DENSE_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_DENSE_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

// Native FP32 projections and attention of the VisualVAE transformer blocks.
//
// Activations are packed in groups of sixteen rows, [row/16][channel][row%16],
// so a wave holds one channel of its rows in scalar registers. Weights are
// packed in groups of 128 output columns, [column/128][channel][column%128],
// so the 32 lanes hold one channel of four columns each. Row tails of the
// last group are zero.
namespace gufo::minimax_h3::video_vae_ops {

constexpr std::uint32_t kRowGroup = 16;
constexpr std::uint32_t kColumnGroup = 128;
constexpr std::uint32_t kVaeHeadDimension = 64;

constexpr std::uint32_t PackedRows(std::uint32_t rows) {
  return (rows + kRowGroup - 1U) / kRowGroup * kRowGroup;
}
// Attention processes this many queries per workgroup.
constexpr std::uint32_t PackedQueryRows(std::uint32_t rows) {
  return (rows + kColumnGroup - 1U) / kColumnGroup * kColumnGroup;
}

// Source column of every packed column. The QKV projection packs one head's
// query and key into each of the first `heads` groups, with the RoPE partners
// d and d+24 in one lane, followed by the values of two heads per group.
std::uint32_t PackedQkvColumn(std::uint32_t column, std::uint32_t heads);
// Every group holds 64 gate columns followed by the matching 64 up columns.
std::uint32_t PackedSwiGluColumn(std::uint32_t column, std::uint32_t width);

// packed[column/128][channel][column%128] = weight[order[column]][channel]
void LaunchPackWeight(const float* weight, const std::uint32_t* order,
                      float* packed, std::uint32_t columns,
                      std::uint32_t channels, hipStream_t stream);

// QKV projection, per-head query/key RMS norm and rotary embedding. Writes
// query [head][row/128][d][row%128], key [head][row/16][d][row%16] and value
// [head][row][d], all over PackedRows(rows).
void LaunchQkvProjection(const float* input, const float* weight,
                         const float* bias, const float* cosine,
                         const float* sine, float* query, float* key,
                         float* value, std::uint32_t rows, std::uint32_t heads,
                         float epsilon, hipStream_t stream);

// Full softmax attention over the layouts above; the output is packed by row
// groups, [row/16][head*64 + d][row%16], for the output projection.
void LaunchVideoAttention(const float* query, const float* key,
                          const float* value, float* output, std::uint32_t rows,
                          std::uint32_t heads, hipStream_t stream);

// residual[row][column] += (input * weight + bias) * scale
void LaunchResidualProjection(const float* input, const float* weight,
                              const float* bias, const float* scale,
                              float* residual, std::uint32_t rows,
                              std::uint32_t columns, std::uint32_t channels,
                              hipStream_t stream);

// output[row/16][column][row%16] = silu(gate) * up
void LaunchSwiGluProjection(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t width,
                            std::uint32_t channels, hipStream_t stream);

// output[row][column] = input * weight + bias
void LaunchOutputProjection(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t columns,
                            std::uint32_t channels, hipStream_t stream);

}  // namespace gufo::minimax_h3::video_vae_ops

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_DENSE_HIP_HPP_
