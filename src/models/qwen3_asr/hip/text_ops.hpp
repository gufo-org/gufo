#ifndef GUFO_MODELS_QWEN3_ASR_HIP_TEXT_OPS_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_TEXT_OPS_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::qwen3_asr::hip {

/// Maximum number of concurrent decode slots batched in a single GPU step.
inline constexpr std::size_t kTextMaxBatchSlots = 8;

/// Per-slot KV cache metadata passed by value to batched decode kernels.
struct TextSlotAttentionArgs {
  float* key_caches[kTextMaxBatchSlots]{};
  float* value_caches[kTextMaxBatchSlots]{};
  std::uint32_t positions[kTextMaxBatchSlots]{};
  std::uint32_t capacities[kTextMaxBatchSlots]{};
  std::uint32_t slots{0U};
};

/// Reproduces the Qwen3 BF16 q/k RMSNorm, RoPE, value rounding, and optional
/// float32 KV-cache write in one dispatch.
[[nodiscard]] bool LaunchTextQkNormRoPE(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream);

/// Graph-capturable batch-one variant of LaunchTextQkNormRoPE reading its
/// sequence position from device memory.
[[nodiscard]] bool LaunchTextQkNormRoPEIndirectPos(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    const std::uint32_t* device_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream);

/// Batched per-slot variant of LaunchTextQkNormRoPE across independent KV
/// caches and sequence positions (`1..kTextMaxBatchSlots`).
[[nodiscard]] bool LaunchTextQkNormRoPEBatched(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, const TextSlotAttentionArgs& slot_args,
    std::uint32_t layer_index, hipStream_t stream);

/// Exact Qwen3 RMSNorm ordering: normalize in float32, round to BF16, multiply
/// by the BF16 scale, and round again.
void LaunchTextRMSNorm(const float* input, const float* weight,
                       void* output_bfloat16, std::size_t batch_size,
                       std::size_t dimension, float epsilon,
                       hipStream_t stream);

/// Adds a BF16-rounded residual and emits the following BF16 RMSNorm in one
/// pass. `hidden` retains the unnormalized layer output as float32 values that
/// are exactly representable as BF16.
void LaunchTextResidualAddRMSNorm(float* hidden, const float* update,
                                  const float* weight, void* output_bfloat16,
                                  std::size_t batch_size, std::size_t dimension,
                                  float epsilon, hipStream_t stream);

void LaunchTextSwiGLU(const float* gate, const float* up, void* output_bfloat16,
                      std::size_t count, hipStream_t stream);

void LaunchTextRoundBfloat16(float* values, std::size_t count,
                             hipStream_t stream);

void LaunchTextBfloat16ToFloat(const void* input_bfloat16, float* output,
                               std::size_t count, hipStream_t stream);

/// BF16 embedding-table row gather. Model-private replacement for the shared
/// qwen lookup, which additionally decodes quantized tables this checkpoint
/// never uses.
void LaunchTextEmbeddingLookup(const void* table_bfloat16,
                               const std::uint32_t* token_ids, float* output,
                               std::size_t batch_size, std::size_t hidden_size,
                               hipStream_t stream);

/// Batch-one BF16 decode GEMV, one wave per row. This is the geometry-agnostic
/// fallback for shapes LaunchTextDecodeGemv() rejects; it reproduces the shared
/// qwen wave32 single-row kernel's accumulation order exactly.
void LaunchTextRowGemv(const void* weights_bfloat16, const float* input,
                       float* output, std::size_t rows, std::size_t columns,
                       hipStream_t stream);

/// Multi-token attention over the float32 KV cache, one block per (head,
/// query).
///
/// QK, scaling, softmax output and final context use the official eager BF16
/// rounding boundaries. q/k/v normalization already appended to the cache.
void LaunchTextBatchedAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t start_position, std::size_t tokens, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, hipStream_t stream);

/// Batch-one decode attention over the float32 KV cache.
///
/// Reproduces LaunchTextBatchedAttention arithmetic and raises the number of
/// loads in flight: the generic kernel issues one 16-byte key load
/// per wave per position and reduces it immediately, which leaves it bound by
/// load latency at roughly an eighth of the DRAM read rate. Score reductions
/// per position are independent and the context accumulator stays single and in
/// ascending position order, so results are bit-identical.
///
/// Returns false for any geometry it does not cover -- notably a context
/// shorter than the length at which the batched kernel switches accumulation
/// order, where the caller must keep using the batched kernel to stay
/// bit-identical.
[[nodiscard]] bool LaunchTextDecodeAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t position, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    hipStream_t stream);

/// Graph-capturable batch-one decode attention reading its sequence position
/// from device memory with a fixed shared-memory score buffer capacity.
/// Reproduces LaunchTextBatchedAttention / LaunchTextDecodeAttention bit for
/// bit across both short (< 64) and long (>= 64) contexts.
[[nodiscard]] bool LaunchTextDecodeAttentionIndirectPos(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    const std::uint32_t* device_position, std::uint32_t max_context,
    std::uint32_t shared_capacity, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    hipStream_t stream);

/// Batched per-slot decode attention over independent KV caches and positions.
/// Reproduces batch-one attention bit for bit for every slot.
[[nodiscard]] bool LaunchTextAttentionBatched(
    const float* query, float* out_context, void* out_context_bfloat16,
    const TextSlotAttentionArgs& slot_args, std::uint32_t layer_index,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_sequence, hipStream_t stream);

/// One weight tensor in a batch-one decode GEMV dispatch.
struct TextDecodeGemvTensor {
  const void* weights_bfloat16{nullptr};
  float* output{nullptr};
  std::uint32_t rows{0U};
};

/// Largest number of tensors one decode GEMV dispatch can cover.
constexpr std::uint32_t kTextDecodeGemvMaxTensors = 3;

/// Batch-one BF16 decode GEMV over up to `kTextDecodeGemvMaxTensors` weight
/// tensors that share a single activation vector, so q/k/v and gate/up each run
/// as one dispatch over their concatenated rows.
///
/// Two properties matter and both were measured on gfx1151 against the 240 GB/s
/// DRAM read ceiling (tools/bench/asr_decode_gemv_bench.hip):
///
///   * the activation vector is staged in LDS once per block, which stops it
///     from competing with the weight stream for the vector cache -- that
///     contention alone was a quarter of the kernel's runtime;
///   * concatenating rows keeps every SIMD occupied for the narrow projections,
///     where one wave per row leaves the machine less than half busy.
///
/// Each row's products are still summed in ascending `k` with a single
/// accumulator and reduced by the same butterfly, so results are bit-identical
/// to the unfused route and greedy decode reproduces the official token IDs.
///
/// Returns false when the request is outside the supported geometry -- the
/// caller must then fall back to the general route.
[[nodiscard]] bool LaunchTextDecodeGemv(const TextDecodeGemvTensor* tensors,
                                        std::uint32_t count,
                                        const void* input_bfloat16,
                                        std::size_t columns,
                                        hipStream_t stream);

/// Batched BF16 decode GEMV (`1 <= batch <= kTextMaxBatchSlots`) over up to
/// `kTextDecodeGemvMaxTensors` shared-input weight tensors. Each weight row is
/// streamed once from DRAM and contracted against all `batch` LDS-tiled
/// activation vectors in the exact `DecodeDot8` left-to-right order, producing
/// bit-identical outputs to `batch` independent `LaunchTextDecodeGemv` calls.
[[nodiscard]] bool LaunchTextDecodeGemvBatched(
    const TextDecodeGemvTensor* tensors, std::uint32_t count,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream);

/// Exact greedy maximum, choosing the lowest index only for equal logits.
/// Any nonfinite logit returns UINT32_MAX so generation fails closed.
///
/// `scratch` must hold at least TextArgmaxScratchElements() floats, which lets
/// the scan run across the whole grid instead of on a single compute unit. Both
/// routes select the same token: a maximum and a minimum index are order
/// independent. Passing nullptr uses the single-block route.
void LaunchTextArgmax(const float* logits, std::uint32_t* output_token,
                      std::size_t count, float* scratch, hipStream_t stream);

/// Float count LaunchTextArgmax() needs for its grid-wide scratch.
[[nodiscard]] std::size_t TextArgmaxScratchElements();

/// Group size shared by split-scale Q8_0 and Q4_1 GPU decode quantization.
inline constexpr std::size_t kTextQuantGroupSize = 32U;

/// Quantizes a row-major `[rows, columns]` BF16 matrix on device into 16-byte
/// aligned split-scale Q8_0 (`int8` payload + FP16 scale per 32 weights).
[[nodiscard]] bool LaunchTextQuantizeBf16ToSplitQ8_0(
    const void* src_bfloat16, std::int8_t* dst_qs, void* dst_scales_fp16,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Quantizes a row-major `[rows, columns]` BF16 matrix on device into 16-byte
/// aligned asymmetric split-scale Q4_1 (packed 4-bit nibbles + packed
/// `(scale, min)` `__half2` per 32 weights).
[[nodiscard]] bool LaunchTextQuantizeBf16ToSplitQ4_1(
    const void* src_bfloat16, std::uint8_t* dst_qs, void* dst_scales_mins_half2,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Dequantizes a split-scale Q8_0 matrix into a row-major BF16 scratch matrix
/// for prefill GEMM so BF16 weight regions do not need to stay resident.
[[nodiscard]] bool LaunchTextDequantSplitQ8_0ToBf16(
    const std::int8_t* qs, const void* scales_fp16, void* dst_bfloat16,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Dequantizes a split-scale Q4_1 matrix into a row-major BF16 scratch matrix
/// for prefill GEMM so BF16 weight regions do not need to stay resident.
[[nodiscard]] bool LaunchTextDequantSplitQ4_1ToBf16(
    const std::uint8_t* qs, const void* scales_mins_half2, void* dst_bfloat16,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// One split-scale Q8_0 weight matrix in a grouped decode GEMV dispatch.
struct TextQ8_0GemvTensor {
  const std::int8_t* qs{nullptr};
  const void* scales_fp16{nullptr};
  float* output{nullptr};
  std::uint32_t rows{0U};
};

/// One split-scale Q4_1 weight matrix in a grouped decode GEMV dispatch.
struct TextQ4_1GemvTensor {
  const std::uint8_t* qs{nullptr};
  const void* scales_mins_half2{nullptr};
  float* output{nullptr};
  std::uint32_t rows{0U};
};

/// LDS-staged split-scale Q8_0 decode GEMV (`1 <= batch <= kTextMaxBatchSlots`)
/// over up to `kTextDecodeGemvMaxTensors` shared-input weight matrices.
[[nodiscard]] bool LaunchTextQ8_0DecodeGemvBatched(
    const TextQ8_0GemvTensor* tensors, std::uint32_t count,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream);

/// LDS-staged split-scale Q4_1 decode GEMV (`1 <= batch <= kTextMaxBatchSlots`)
/// with precomputed per-group activation sums in LDS.
[[nodiscard]] bool LaunchTextQ4_1DecodeGemvBatched(
    const TextQ4_1GemvTensor* tensors, std::uint32_t count,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream);

/// Fused LDS-staged split-scale Q8_0 gate+up GEMV + BF16 SwiGLU
/// (`1 <= batch <= kTextMaxBatchSlots`).
[[nodiscard]] bool LaunchTextQ8_0DecodeSwiGluGemv(
    const std::int8_t* gate_qs, const void* gate_scales_fp16,
    const std::int8_t* up_qs, const void* up_scales_fp16,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Fused LDS-staged split-scale Q4_1 gate+up GEMV + BF16 SwiGLU
/// (`1 <= batch <= kTextMaxBatchSlots`).
[[nodiscard]] bool LaunchTextQ4_1DecodeSwiGluGemv(
    const std::uint8_t* gate_qs, const void* gate_scales_mins_half2,
    const std::uint8_t* up_qs, const void* up_scales_mins_half2,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Fused RDNA 3.5 BF16-WMMA prefill GEMM directly from split-scale Q8_0
/// weights (`batch >= 2`, `columns % 32 == 0`), avoiding BF16 scratch dequant.
[[nodiscard]] bool LaunchTextQ8_0PrefillGemm(
    const std::int8_t* qs, const void* scales_fp16, const void* inputs_bfloat16,
    float* output, std::size_t batch, std::size_t rows, std::size_t columns,
    hipStream_t stream);

/// Fused RDNA 3.5 BF16-WMMA prefill GEMM directly from split-scale Q4_1
/// weights (`batch >= 2`, `columns % 32 == 0`), avoiding BF16 scratch dequant.
[[nodiscard]] bool LaunchTextQ4_1PrefillGemm(
    const std::uint8_t* qs, const void* scales_mins_half2,
    const void* inputs_bfloat16, float* output, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Paired fused RDNA 3.5 BF16-WMMA prefill gate+up+SwiGLU GEMM from split-scale
/// Q8_0 weights (`batch >= 2`, `columns % 32 == 0`), writing BF16 directly.
[[nodiscard]] bool LaunchTextQ8_0PrefillSwiGluGemm(
    const std::int8_t* gate_qs, const void* gate_scales_fp16,
    const std::int8_t* up_qs, const void* up_scales_fp16,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Paired fused RDNA 3.5 BF16-WMMA prefill gate+up+SwiGLU GEMM from split-scale
/// Q4_1 weights (`batch >= 2`, `columns % 32 == 0`), writing BF16 directly.
[[nodiscard]] bool LaunchTextQ4_1PrefillSwiGluGemm(
    const std::uint8_t* gate_qs, const void* gate_scales_mins_half2,
    const std::uint8_t* up_qs, const void* up_scales_mins_half2,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

}  // namespace gufo::models::qwen3_asr::hip
#endif

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_TEXT_OPS_HPP_
