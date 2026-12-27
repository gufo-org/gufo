#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_VISION_OPS_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_VISION_OPS_HPP_
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::embedding_gemma2::hip {
// Fixed released vision geometry: 768 channels, 12 heads of 64 channels,
// row-major patches, no padded keys. Void buffers and weights are BF16;
// the residual stream and GEMM outputs stay float32.

/// Patches that the attention's queries, keys and values have memory for: the
/// attention reads whole tiles of 16.
__host__ __device__ constexpr std::uint32_t VisionPaddedPatches(
    std::size_t patches) {
  return static_cast<std::uint32_t>((patches + 15) / 16 * 16);
}
/// Rows or columns that the checkpoint's position table has.
constexpr std::uint32_t kVisionPositions = 10240;

/// Writes packed activations of 768 channels.
void LaunchVisionPixels(const float* pixels, void* bf16, std::size_t patches,
                        hipStream_t stream);
void LaunchVisionPositions(const float* projected, const void* table,
                           float* state, std::size_t patches,
                           std::uint32_t columns, hipStream_t stream);
/// Fills [kVisionPositions][32] numbers: 16 cosines, then their sines.
void FillVisionRotary(float* rotary);
/// Projects packed activations with packed weights, then head RMS normalization
/// (unweighted for V) and independent x/y axial RoPE.
/// Writes `query`, `key` and `value` in the order LaunchVisionAttention reads.
void LaunchVisionQkv(const void* weight, const void* input,
                     const void* query_norm, const void* key_norm,
                     const float* rotary, void* query, void* key, void* value,
                     std::size_t patches, std::uint32_t columns,
                     hipStream_t stream);
/// Writes packed activations of 768 channels.
void LaunchVisionAttention(const void* query, const void* key,
                           const void* value, void* context,
                           std::size_t patches, hipStream_t stream);
/// Spatial 3x3 average, sqrt(768) scaling and projector input RMS norm, packed.
void LaunchVisionPool(const float* state, void* pooled, std::uint32_t rows,
                      std::uint32_t columns, hipStream_t stream);
/// Replaces `count` placeholder rows from `first` on in both the residual and
/// the packed embeddings of a text batch of `rows` rows.
void LaunchVisionInsert(const float* features, float* state, void* embeddings,
                        std::size_t rows, std::size_t first, std::size_t count,
                        hipStream_t stream);
}  // namespace gufo::models::embedding_gemma2::hip
#endif
