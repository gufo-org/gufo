#ifndef GUFO_MODELS_QWEN3_TTS_HIP_TALKER_OPS_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_TALKER_OPS_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::qwen3_tts::hip {

/// Largest number of concurrent decode slots supported in one batched step.
constexpr std::size_t kBfloat16MaxBatchSlots = 8;

/// Per-slot KV cache descriptors for batched decode attention and QK-norm/RoPE.
/// Passed by value in kernel arguments so each slot reads its own KV buffer,
/// position, and capacity with zero extra device allocations.
struct BatchedSlotAttentionArgs {
  float* key_caches[kBfloat16MaxBatchSlots]{};
  float* value_caches[kBfloat16MaxBatchSlots]{};
  std::uint32_t positions[kBfloat16MaxBatchSlots]{};
  std::uint32_t capacities[kBfloat16MaxBatchSlots]{};
  std::uint32_t slots{0};
  std::uint32_t tokens_per_slot{1};
};

/// Causal attention with the eager checkpoint's BF16 QK, scaling, probability,
/// and output boundaries; the softmax reduction itself remains FP32.
void LaunchBfloat16Attention(const float* query, const float* key,
                             const float* value, float* key_cache,
                             float* value_cache, void* output_bfloat16,
                             std::size_t layer, std::size_t position,
                             std::size_t tokens, std::size_t capacity,
                             std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, hipStream_t stream,
                             bool cache_written);

/// Per-slot batched form of `LaunchBfloat16QkNormRoPE`. Every slot runs the
/// exact same head normalization, RoPE rotation, V rounding, and cache store
/// as a standalone `batch_size = tokens_per_slot` launch.
[[nodiscard]] bool LaunchBfloat16QkNormRoPEBatched(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, const BatchedSlotAttentionArgs& slot_args,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, float rope_theta, float epsilon,
    std::uint32_t layer_index, hipStream_t stream);

/// Per-slot batched form of `LaunchBfloat16Attention` (assumes caches were
/// already written by `LaunchBfloat16QkNormRoPEBatched`). Every slot computes
/// the exact same dot products, softmax, and P@V reduction order as `B == 1`.
void LaunchBfloat16AttentionBatched(const float* query, void* output_bfloat16,
                                    const BatchedSlotAttentionArgs& slot_args,
                                    std::size_t layer, std::size_t heads,
                                    std::size_t kv_heads, std::size_t head_dim,
                                    hipStream_t stream);

/// Looks up `count` token IDs from a BF16 embedding table into contiguous FP32
/// rows `[count, hidden_size]`, matching `LaunchEmbeddingLookup` bit-for-bit.
void LaunchBatchedBfloat16EmbeddingLookup(const void* table_bfloat16,
                                          const std::uint32_t* token_ids,
                                          float* output, std::size_t count,
                                          std::size_t hidden_size,
                                          hipStream_t stream);

/// Extracts the last token row `(s * stride + offset)` from each of `slots`
/// BF16 rows into a compact `[slots, hidden_size]` BF16 buffer.
void LaunchGatherStridedBfloat16Rows(const void* input_bfloat16,
                                     void* output_bfloat16, std::size_t slots,
                                     std::size_t row_stride,
                                     std::size_t row_offset,
                                     std::size_t hidden_size,
                                     hipStream_t stream);

void LaunchBfloat16PerHeadRMSNorm(float* values, const float* weight,
                                  std::size_t batch_size,
                                  std::uint32_t num_heads,
                                  std::uint32_t head_dim, float epsilon,
                                  hipStream_t stream);

void LaunchBfloat16RoPEAndRoundV(float* query, float* key, float* value,
                                 std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t num_key_value_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t start_position, float rope_theta,
                                 hipStream_t stream);

/// Fuses the q/k per-head RMSNorm, the q/k rotation and the V rounding into one
/// launch. Equivalent to the standalone per-head RMSNorm and RoPE kernels,
/// including every intermediate BF16 rounding.
///
/// When `key_cache` is non-null this also stores the rotated key and the
/// rounded value at `start_position` of the shared attention cache, writing the
/// same bytes as the standalone cache-write kernel. The caller then asks the
/// attention launcher to skip its own write.
///
/// Returns false without launching when `head_dim` exceeds one workgroup, so
/// the caller can fall back to the separate launches.
[[nodiscard]] bool LaunchBfloat16QkNormRoPE(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream);

/// Optionally adds `update` into `hidden`, then applies the checkpoint RMSNorm:
/// round normalization to BF16 before multiplying its weight. A null update
/// performs normalization alone, using the same reduction and rounding.
void LaunchBfloat16ResidualAddRMSNorm(float* hidden, const float* update,
                                      const float* weight,
                                      void* output_bfloat16,
                                      std::size_t batch_size,
                                      std::size_t dimension, float epsilon,
                                      hipStream_t stream);

void LaunchRoundBfloat16InPlace(float* values, std::size_t count,
                                hipStream_t stream);

void LaunchBfloat16ToFloat(const void* input_bfloat16, float* output,
                           std::size_t count, hipStream_t stream);

void LaunchBfloat16SwiGlu(const float* gate, const float* up, float* output,
                          void* output_bfloat16, std::size_t count,
                          hipStream_t stream);

void LaunchBfloat16BiasSilu(const float* input, const void* bias_bfloat16,
                            float* output, void* output_bfloat16,
                            std::size_t rows, std::size_t columns,
                            hipStream_t stream);

void LaunchBfloat16Bias(const float* input, const void* bias_bfloat16,
                        float* output, std::size_t rows, std::size_t columns,
                        hipStream_t stream);

/// Looks up every code in a frame-major `[frames, groups]` tensor and writes
/// the BF16-rounded sum of its group-specific codec embeddings as
/// frame-major `[frames, hidden_size]`.
///
/// `text_embedding` is optional. When present it holds one `hidden_size` row
/// that is added after rounding the codec sum to BF16. The final add rounds
/// again, matching the two upstream BF16 operations in one dispatch.
void LaunchBatchedCodecEmbeddingSum(
    const void* const* embedding_tables_bfloat16, const std::uint32_t* codes,
    const float* text_embedding, float* output, std::size_t frames,
    std::size_t groups, std::size_t hidden_size, hipStream_t stream,
    bool per_frame_text = false);

/// Computes `output[(b * rows) + m] = sum_k weights[(m * columns) + k] *
/// inputs[(b * columns) + k]` for the decode-time projections, accumulating in
/// float32. Matches the row-major weight layout and column-major output of the
/// batched BF16 GEMM.
///
/// One workgroup reduces one output row, so every row issues eight
/// independently scheduled coalesced streams and the projection reaches the
/// gfx1151 DRAM roofline instead of the tile-shaped batched path. All `batch`
/// columns share a single pass over the weights. The reduction order is fixed,
/// which keeps the result reproducible.
///
/// Returns false without launching when the batch or layout is not supported,
/// so the caller can fall back to the batched GEMM.
[[nodiscard]] bool LaunchBfloat16Gemv(const void* weights_bfloat16,
                                      const void* inputs_bfloat16,
                                      float* output, std::size_t batch,
                                      std::size_t rows, std::size_t columns,
                                      hipStream_t stream);

/// One projection of a grouped GEMV: a `rows x columns` BF16 weight matrix and
/// where its `batch x rows` float32 result goes.
struct Bfloat16GemvGroup {
  const void* weights_bfloat16{nullptr};
  float* output{nullptr};
  std::size_t rows{0};
};

/// Largest number of projections a single grouped launch can cover. Decode
/// needs three (query, key, value) and two (gate, up).
constexpr std::size_t kBfloat16GemvMaxGroups = 3;

/// Runs several projections that share one input in a single dispatch.
///
/// Each workgroup still reduces exactly one output row with the same fixed
/// order as `LaunchBfloat16Gemv`, so the results are bit-identical to invoking
/// that function once per group; only the launch count changes. Decode issues
/// well over a thousand kernels per codec frame, and at the measured ~2.4 us
/// gfx1151 dispatch gap that count, not the arithmetic, is what the projections
/// still have to spare.
///
/// Returns false without launching when the group count, batch, or layout is
/// not supported, so the caller can fall back to per-group launches.
[[nodiscard]] bool LaunchBfloat16GemvGrouped(const Bfloat16GemvGroup* groups,
                                             std::size_t group_count,
                                             const void* inputs_bfloat16,
                                             std::size_t batch,
                                             std::size_t columns,
                                             hipStream_t stream);

/// Adds a BF16 bias row to each float32 input row and stores the BF16-rounded
/// result directly as BF16.
void LaunchBfloat16BiasToBfloat16(const float* input, const void* bias_bfloat16,
                                  void* output_bfloat16, std::size_t rows,
                                  std::size_t columns, hipStream_t stream);

/// Precomputes `output[v][r] = bf16(sum_k weights[r][k] * table[v][k] +
/// bias[r])` using the exact same `PackedDot` and 8-wave reduction order as
/// `LaunchBfloat16Gemv`, keeping precomputed predictor embeddings bit-identical
/// to on-the-fly projection. Returns false if alignment/shape is unsupported.
[[nodiscard]] bool LaunchPrecomputeProjectedEmbeddings(
    const void* weights_bfloat16, const void* bias_bfloat16,
    const void* table_bfloat16, void* output_bfloat16, std::size_t vocab_size,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Looks up row `*device_code` from a precomputed BF16 table and writes it as
/// float32 to `output`. Reading the code from device memory avoids a host sync
/// between autoregressive code-predictor steps.
void LaunchProjectedPredictorLookupIndirect(const void* table_bfloat16,
                                            const std::uint32_t* device_code,
                                            std::uint32_t vocab_size,
                                            float* output,
                                            std::size_t hidden_size,
                                            hipStream_t stream);

/// Batched indirect lookup from a precomputed BF16 table for `batch` active
/// slots. For each slot `b`, reads `frame_codes[b * code_stride + code_offset]`
/// and writes that row as float32 to
/// `output[(b * out_row_stride + out_row_offset) * hidden_size]`.
void LaunchBatchedProjectedPredictorLookupIndirect(
    const void* table_bfloat16, const std::uint32_t* frame_codes,
    std::size_t code_stride, std::size_t code_offset, std::uint32_t vocab_size,
    float* output, std::size_t out_row_stride, std::size_t out_row_offset,
    std::size_t batch, std::size_t hidden_size, hipStream_t stream);

/// Scatters `batch` contiguous float32 rows of width `hidden_size` into
/// `output[(b * out_row_stride + out_row_offset) * hidden_size]`.
void LaunchScatterStridedFloatRows(const float* input, float* output,
                                   std::size_t batch,
                                   std::size_t out_row_stride,
                                   std::size_t out_row_offset,
                                   std::size_t hidden_size, hipStream_t stream);

/// Device-readable sampling controls for the code predictor so one captured
/// HIP graph handles both greedy and sampled decode across parameter changes.
struct PredictorSampleParams {
  std::uint32_t top_k{0};
  float top_p{1.0F};
  float temperature{1.0F};
  std::uint32_t sample{0};
};

/// Selects one code-predictor token on device: exact greedy argmax when
/// `params->sample == 0`, or temperature + top-k (preserving boundary ties) +
/// nucleus top-p + canonical uniform draw when `params->sample != 0`.
/// Sets `*nonfinite_flag = 1` if any logit is NaN or Inf.
/// Returns false without launching if `vocab_size` is unsupported (> 2048).
[[nodiscard]] bool LaunchSamplePredictorToken(
    const float* logits, std::uint32_t vocab_size, bool round_bfloat16,
    const PredictorSampleParams* params, const double* uniform,
    std::uint32_t* out_code, std::uint32_t* nonfinite_flag, hipStream_t stream);

/// Single-token QK RMSNorm + RoPE + V rounding + KV cache write reading its
/// cache position from `*device_position`, enabling HIP graph replay across
/// decode steps.
[[nodiscard]] bool LaunchBfloat16QkNormRoPEIndirectPos(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    const std::uint32_t* device_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream);

/// Single-token causal BF16 attention reading its cache position from
/// `*device_position` with fixed shared-memory capacity `shared_capacity`
/// (must satisfy `*device_position + 1 <= shared_capacity`), enabling HIP
/// graph replay across decode steps.
void LaunchBfloat16AttentionIndirectPos(
    const float* query, const float* key, const float* value, float* key_cache,
    float* value_cache, void* output_bfloat16, std::size_t layer,
    const std::uint32_t* device_position, std::size_t shared_capacity,
    std::size_t capacity, std::size_t heads, std::size_t kv_heads,
    std::size_t head_dim, hipStream_t stream, bool cache_written);

/// Fuses the gate and up projections with the BF16 SwiGLU activation into one
/// dispatch. Each workgroup reduces one output row of both matrices in the
/// same fixed order as `LaunchBfloat16Gemv`, shares the input loads between
/// gate and up, and writes the BF16 result directly to `output_bfloat16` (which
/// must not alias `inputs_bfloat16`).
[[nodiscard]] bool LaunchBfloat16GemvSwiGlu(
    const void* gate_weights_bfloat16, const void* up_weights_bfloat16,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Group size shared by the split-scale Q8_0 and Q4_1 GPU decode formats.
constexpr std::size_t kQuantGroupSize = 32;

/// Quantizes a row-major `[rows, columns]` BF16 matrix on device into 16-byte
/// aligned split-scale Q8_0 (`int8` payload + FP16 scale per 32 weights).
[[nodiscard]] bool LaunchQuantizeBf16ToSplitQ8_0(
    const void* src_bfloat16, std::int8_t* dst_qs, std::uint16_t* dst_scales,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Quantizes a row-major `[rows, columns]` BF16 matrix on device into 16-byte
/// aligned asymmetric split-scale Q4_1 (packed 4-bit nibbles + packed
/// `half2(scale, min)` per 32 weights).
[[nodiscard]] bool LaunchQuantizeBf16ToSplitQ4_1(const void* src_bfloat16,
                                                 std::uint8_t* dst_qs,
                                                 std::uint32_t* dst_scales_mins,
                                                 std::size_t rows,
                                                 std::size_t columns,
                                                 hipStream_t stream);

struct SplitQ8_0GemvGroup {
  const std::int8_t* qs{nullptr};
  const std::uint16_t* scales{nullptr};
  float* output{nullptr};
  std::size_t rows{0};
};

struct SplitQ4_1GemvGroup {
  const std::uint8_t* qs{nullptr};
  const std::uint32_t* scales_mins{nullptr};
  float* output{nullptr};
  std::size_t rows{0};
};

/// Single-wavefront-per-row (zero-LDS) split-scale Q8_0 W8A16 GEMV against
/// BF16 inputs.
[[nodiscard]] bool LaunchSplitQ8_0Gemv(const std::int8_t* qs,
                                       const std::uint16_t* scales,
                                       const void* inputs_bfloat16,
                                       float* output, std::size_t batch,
                                       std::size_t rows, std::size_t columns,
                                       hipStream_t stream);

[[nodiscard]] bool LaunchSplitQ8_0GemvGrouped(const SplitQ8_0GemvGroup* groups,
                                              std::size_t group_count,
                                              const void* inputs_bfloat16,
                                              std::size_t batch,
                                              std::size_t columns,
                                              hipStream_t stream);

/// Single-wavefront-per-row (zero-LDS) asymmetric split-scale Q4_1 W4A16 GEMV
/// against BF16 inputs.
[[nodiscard]] bool LaunchSplitQ4_1Gemv(const std::uint8_t* qs,
                                       const std::uint32_t* scales_mins,
                                       const void* inputs_bfloat16,
                                       float* output, std::size_t batch,
                                       std::size_t rows, std::size_t columns,
                                       hipStream_t stream);

[[nodiscard]] bool LaunchSplitQ4_1GemvGrouped(const SplitQ4_1GemvGroup* groups,
                                              std::size_t group_count,
                                              const void* inputs_bfloat16,
                                              std::size_t batch,
                                              std::size_t columns,
                                              hipStream_t stream);

/// Fused split-scale Q8_0 gate+up GEMV + BF16 SwiGLU (`output_bfloat16` must
/// not alias `inputs_bfloat16`).
[[nodiscard]] bool LaunchSplitQ8_0GemvSwiGlu(
    const std::int8_t* gate_qs, const std::uint16_t* gate_scales,
    const std::int8_t* up_qs, const std::uint16_t* up_scales,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Fused asymmetric split-scale Q4_1 gate+up GEMV + BF16 SwiGLU
/// (`output_bfloat16` must not alias `inputs_bfloat16`). Shares BF16 input
/// loads and per-group activation sums across both gate and up rows.
[[nodiscard]] bool LaunchSplitQ4_1GemvSwiGlu(
    const std::uint8_t* gate_qs, const std::uint32_t* gate_scales_mins,
    const std::uint8_t* up_qs, const std::uint32_t* up_scales_mins,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

}  // namespace gufo::models::qwen3_tts::hip
#endif

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_TALKER_OPS_HPP_
