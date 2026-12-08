#ifndef GUFO_FAMILIES_QWEN_EAGER_EAGER_OPS_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_EAGER_OPS_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::qwen::eager {

/// How an RMSNorm applies its reciprocal root mean square. HF Qwen3 multiplies
/// in FP32 (`kFloat`); modules written as
/// `x * rsqrt(mean(x.float() ** 2) + eps).to(x.dtype) * weight` round the
/// factor to BF16 first (`kBfloat16`).
enum class RmsScale : std::uint8_t {
  kFloat,
  kBfloat16,
};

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
void LaunchBfloat16ResidualAddRMSNorm(
    float* hidden, const float* update, const float* weight,
    void* output_bfloat16, std::size_t batch_size, std::size_t dimension,
    float epsilon, hipStream_t stream, RmsScale scale = RmsScale::kFloat);

/// As `LaunchBfloat16ResidualAddRMSNorm` with a BF16 update (a projection that
/// wrote its BF16 boundary directly); the results are identical.
void LaunchBfloat16ResidualAddRMSNormFromBfloat16(
    float* hidden, const void* update_bfloat16, const float* weight,
    void* output_bfloat16, std::size_t batch_size, std::size_t dimension,
    float epsilon, hipStream_t stream, RmsScale scale = RmsScale::kFloat);

/// Fills `table` with the BF16 RoPE cosine and sine of every dimension pair
/// (`[positions][head_dim / 2][2]` floats), as the fused norm kernels round
/// them.
void LaunchBfloat16RotaryTable(float* table, std::size_t positions,
                               std::uint32_t head_dim, float rope_theta,
                               hipStream_t stream);

/// Per-head q/k RMSNorm, RoPE at `start_position + row` and V rounding, as
/// `LaunchBfloat16QkNormRoPE`, writing BF16 head-major results instead of
/// updating the inputs: query row r of head h goes to
/// `query_out[(h * query_stride + query_row + r) * head_dim]`, key/value rows
/// to `[(h * cache_stride + cache_row + r) * head_dim]`. Inputs are row-major
/// `[rows][heads * head_dim]` FP32. `head_dim` must be 128. `rotary` is a
/// `LaunchBfloat16RotaryTable` table covering every position.
void LaunchBfloat16QkNormRoPEHeadMajor(
    const float* query, const float* key, const float* value,
    const float* query_weight, const float* key_weight, std::size_t rows,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t start_position, const float* rotary,
    float epsilon, RmsScale scale, void* query_out, std::size_t query_stride,
    std::size_t query_row, void* key_out, void* value_out,
    std::size_t cache_stride, std::size_t cache_row, hipStream_t stream);

/// As `LaunchBfloat16QkNormRoPEHeadMajor` with BF16 query, key and value rows.
void LaunchBfloat16QkNormRoPEHeadMajorFromBfloat16(
    const void* query, const void* key, const void* value,
    const float* query_weight, const float* key_weight, std::size_t rows,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t start_position, const float* rotary,
    float epsilon, RmsScale scale, void* query_out, std::size_t query_stride,
    std::size_t query_row, void* key_out, void* value_out,
    std::size_t cache_stride, std::size_t cache_row, hipStream_t stream);

/// Scratch floats `LaunchBfloat16DecodeAttention` needs for `capacity` keys.
[[nodiscard]] std::size_t DecodeAttentionScratch(std::size_t capacity,
                                                 std::size_t heads);

/// One query row against a BF16 head-major cache (`[kv_heads][stride][128]`,
/// first `keys` rows visible). Splits the keys across workgroups and merges
/// the partial softmax, so long contexts fill the GPU. Scores and the softmax
/// stay FP32; probabilities are rounded to BF16 before the value product, as
/// PyTorch's fused BF16 attention does. `query` is BF16 `[heads][128]`;
/// `output` is BF16 `[heads * 128]`.
void LaunchBfloat16DecodeAttention(const void* query, const void* key_cache,
                                   const void* value_cache, std::size_t stride,
                                   std::size_t keys, std::size_t heads,
                                   std::size_t kv_heads, float* scratch,
                                   void* output, hipStream_t stream);

void LaunchRoundBfloat16InPlace(float* values, std::size_t count,
                                hipStream_t stream);

void LaunchBfloat16ToFloat(const void* input_bfloat16, float* output,
                           std::size_t count, hipStream_t stream);

void LaunchBfloat16SwiGlu(const float* gate, const float* up, float* output,
                          void* output_bfloat16, std::size_t count,
                          hipStream_t stream);

/// As `LaunchBfloat16SwiGlu` with BF16 gate and up, writing BF16 only.
void LaunchBfloat16SwiGluFromBfloat16(const void* gate_bfloat16,
                                      const void* up_bfloat16,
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

/// Batch-invariant BF16 WMMA GEMM (`output[b][row] = sum_k weights[row][k] *
/// inputs[b][k]`). Accumulates in FP32 over strictly increasing 16-wide K
/// steps with no split-K, so every output row is bit-identical regardless of
/// `batch` — required for exact Talker KV prefix reuse across varying suffix
/// lengths. Returns false without launching if shape/alignment is unsupported.
[[nodiscard]] bool LaunchBfloat16PrefillGemm(const void* weights_bfloat16,
                                             const void* inputs_bfloat16,
                                             float* output, std::size_t batch,
                                             std::size_t rows,
                                             std::size_t columns,
                                             hipStream_t stream);

/// Packs positions `[0, tokens)` of the talker's already BF16-rounded FP32
/// key/value caches into contiguous `[layers * kv_heads, tokens, head_dim]`
/// BF16 bit snapshots without precision loss.
void LaunchSaveKvPrefixBf16(const float* key_cache, const float* value_cache,
                            std::uint16_t* snapshot_key,
                            std::uint16_t* snapshot_value,
                            std::size_t total_heads, std::size_t capacity,
                            std::size_t tokens, std::size_t head_dim,
                            hipStream_t stream);

/// Restores `[0, copy_tokens)` from a `[layers * kv_heads, snapshot_tokens,
/// head_dim]` BF16 bit snapshot back into the talker's FP32 key/value caches.
void LaunchRestoreKvPrefixBf16(const std::uint16_t* snapshot_key,
                               const std::uint16_t* snapshot_value,
                               float* key_cache, float* value_cache,
                               std::size_t total_heads, std::size_t capacity,
                               std::size_t snapshot_tokens,
                               std::size_t copy_tokens, std::size_t head_dim,
                               hipStream_t stream);

}  // namespace gufo::qwen::eager
#endif

#endif  // GUFO_FAMILIES_QWEN_EAGER_EAGER_OPS_HPP_
