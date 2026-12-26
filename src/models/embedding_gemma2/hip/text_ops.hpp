#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_TEXT_OPS_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_TEXT_OPS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::embedding_gemma2::hip {

// The text encoder's own kernels. A batch has `rows` rows, a multiple of 16.
// Weights and activations are packed (see packed.hpp), float32 matrices are
// row-major, and void buffers hold BF16.

struct QkvLayout {
  std::uint32_t num_heads{0};
  std::uint32_t num_key_value_heads{0};
  std::uint32_t head_dim{0};
};

/// Where each row's sequence begins and ends, and its position in it. A row
/// between sequences has an empty one.
struct RowBounds {
  std::uint32_t begin, end, position;
};

/// Rows [first, first + count) of a batch of `rows` rows, all multiples of 16.
/// The encoder runs what does not mix rows in chunks, whose activations stay in
/// the cache.
struct Chunk {
  std::uint32_t rows, first, count;
};

/// state = bf16(scale * table[token]), and the same in `embeddings`, packed.
void LaunchEmbeddingLookup(const void* table, const std::uint32_t* token_ids,
                           float* state, void* embeddings, std::size_t rows,
                           std::size_t hidden, float scale, hipStream_t stream);

/// Packs the query, key and value projections of a layer for LaunchQkv.
void PackQkvWeights(const std::uint16_t* weight, const QkvLayout& layout,
                    std::uint32_t inner, std::uint16_t* packed);

/// Projects, normalizes every head, and turns the queries and keys by their
/// position. `rotary` has a row of head_dim / 2 cosines and as many sines for
/// each position. `input` has the rows of `chunk`, and `bounds` and the results
/// those of the batch. Writes the operands in the order LaunchAttention reads.
/// Returns false for an unsupported geometry.
[[nodiscard]] bool LaunchQkv(const void* weight, const void* input,
                             const void* query_norm, const void* key_norm,
                             const float* rotary, const RowBounds* bounds,
                             void* query, void* key, void* value, Chunk chunk,
                             const QkvLayout& layout, std::uint32_t inner,
                             float epsilon, hipStream_t stream);

/// Bidirectional attention with scale 1. A row attends to the rows of its own
/// sequence within `window` on either side, or to all of them if `window` is
/// zero. `output` gets the rows packed in chunks of `chunk_rows`, a multiple of
/// 32, one behind the other. All rows share a launch, because the last blocks
/// of a launch leave compute units idle. Returns false for an unsupported
/// geometry.
///
/// A sequence that begins at a multiple of 16 gives the same bits wherever it
/// is in the batch.
[[nodiscard]] bool LaunchAttention(const void* query, const void* key,
                                   const void* value, void* output,
                                   const RowBounds* bounds, std::uint32_t rows,
                                   std::uint32_t chunk_rows,
                                   const QkvLayout& layout,
                                   std::uint32_t window, hipStream_t stream);

/// values = RMS norm of `scale` * values, times `weight`.
void LaunchScaledNorm(float* values, const void* weight, std::size_t rows,
                      std::uint32_t width, float scale, float epsilon,
                      hipStream_t stream);

/// output = gelu_tanh(input * weight^T) * factor, rounded to BF16.
void LaunchGate(const void* weight, const void* input, const float* factor,
                std::size_t rows, void* output, std::uint32_t width,
                std::uint32_t inner, hipStream_t stream);

/// Sums the rows [bounds[2 * s], bounds[2 * s + 1]) of each sequence s.
void LaunchSumRows(const float* projected, const std::uint32_t* bounds,
                   float* sums, std::size_t sequences, std::uint32_t width,
                   hipStream_t stream);

}  // namespace gufo::models::embedding_gemma2::hip
#endif
