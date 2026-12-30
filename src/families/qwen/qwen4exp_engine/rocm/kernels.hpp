#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <vector>

#include "src/families/qwen/hip_common/rope.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/c11_weights.hpp"
#include "src/families/qwen/qwen4exp_kernels/hc_mix.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

/// Model-private HIP launchers for everything outside the quantized GEMM
/// tier. Activations are row-major float32 [tokens][dim] unless noted; every
/// launch is asynchronous on `stream`. Weights referenced here are device
/// pointers in their GGUF encoding.
namespace gufo::models::qwen4exp::rocm {

// Sessions are indexed by the GDN activity mask; rows within a session
// are bounded by the decode kernels and the seven rollback prefixes.
inline constexpr std::uint32_t kDecodeSessions = 16;
inline constexpr std::uint32_t kDecodeRows = 8;
inline constexpr std::uint32_t kDecodeBatchRows = kDecodeSessions * kDecodeRows;
static_assert(kDecodeSessions < 32);

/// Stable per-prefix rollback addresses. Growing the depth does not move
/// existing buffers or invalidate graphs captured for a smaller batch.
struct RollbackRows {
  float* rows[7]{};
};

// Recurrent rollback keeps the state after the first token, then exact
// FP32 keys/decays/betas/errors for later tokens. No inverse or quantization.
constexpr std::size_t GdnRollbackRowFloats(std::uint32_t row,
                                           std::uint32_t k_heads,
                                           std::uint32_t v_heads,
                                           std::uint32_t dim) {
  return row == 0 ? std::size_t{v_heads} * dim * dim
                  : std::size_t{k_heads} * dim + v_heads * (dim + 2);
}
/// Rollback inputs of every linear-attention layer (RestoreGdnLayers).
struct GdnRestoreLayers {
  static constexpr int kMax = 40;
  float* state[kMax]{};
  RollbackRows rows[kMax]{};
  float* conv[kMax]{};
  const float* conv_src[kMax]{};
  int count{0};
};

/// RestoreGdnState of every layer plus its convolution history copy
/// (conv_src to conv, conv_elems floats) in one launch. False, with nothing
/// queued, when an address is not 16-byte aligned or there are too many
/// layers; the caller then restores the layers one by one.
bool RestoreGdnLayers(const GdnRestoreLayers& layers, std::uint32_t keep,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream);

/// Deferred recurrent-state writes of the fused decode route. A layer's
/// state is the one in memory followed by `rows` update rows (keys, decays,
/// betas and errors, GdnRollbackRowFloats(1, ...)) in its ring of
/// kGdnChainSlots, from slot `start`. A decode pass rebuilds the state from
/// them with RestoreGdnState's arithmetic, appends its own rows after them
/// and stores no state; with `flush` it first stores the rebuilt state. The
/// host flushes before the chain would exceed kGdnChainRows, so a pass's rows
/// never overwrite the ones it replays.
inline constexpr std::uint32_t kGdnChainSlots = 24;
inline constexpr std::uint32_t kGdnChainRows = 16;
// A pass of up to eight rows writes after a chain of kGdnChainRows.
static_assert(kGdnChainSlots >= kGdnChainRows + 8);
struct GdnChainWords {
  std::uint32_t conv;   ///< kept rows of a chained verification's history
  std::uint32_t start;  ///< first ring slot of the chain
  std::uint32_t rows;   ///< update rows in the chain
  std::uint32_t flush;  ///< nonzero: store the rebuilt state first
};
/// The chains of every linear-attention layer (ApplyGdnChains).
struct GdnChainLayers {
  static constexpr int kMax = 40;
  float* state[kMax]{};
  const float* ring[kMax]{};
  int count{0};
};
/// Stores every layer's rebuilt state: `rows` update rows from ring slot
/// `start`.
void ApplyGdnChains(const GdnChainLayers& layers, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t k_heads,
                    std::uint32_t v_heads, hipStream_t stream);

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream);

/// GGUF type ids the runtime accepts for the small-matrix and lookup paths.
enum class WeightType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kBF16 = 30,
};

/// Byte ranges a decode pass reads soon (weights): PrefetchRanges reads them
/// so that their later reads hit the last-level cache (MALL).
struct PrefetchRanges {
  static constexpr int kMax = 4;
  const void* data[kMax]{};
  std::size_t bytes[kMax]{};
  int count{0};
};

/// Touches every cache line of `ranges` with `blocks` blocks; the values are
/// discarded. Only the cache state changes.
void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream);

/// res[t][s][hidden] = table[tokens[t]] for every stream s (Q8_0 rows).
void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream);

/// out[t][d] = rmsnorm(x[t][d]) * gamma[d]; `groups` independent norms of
/// `dim/groups` elements each share the gamma row. gamma may be null.
void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream);

/// Hyper-connection mix epilogue: mixed[t][i] = mean_s xn[t][s][i] *
/// sigmoid(gate[t][s][i]); with `inject_w` ([streams][hc_dim] f32) also
/// inject[t][s] = dot(inject_w[s], xn[t]).
/// Partial sums per inject logit the fused epilogue emits; `inject` holds
/// n_tokens * streams * HcInjectParts(hidden) floats.
std::uint32_t HcInjectParts(std::uint32_t hidden);
std::uint32_t HcInjectPartsVec4(std::uint32_t hidden);
/// A non-null `mixed_q8` (hidden % 32 == 0) also receives mixed as the
/// small-batch projections' Q8_1 rows, byte-identical to
/// qwen4exp_mmq_quantize_q8_1.
void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8 = nullptr);
/// Four adjacent hidden lanes per thread. The model's four-stream geometry
/// emits HcInjectPartsVec4(hidden) partial sums per inject logit.
void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream);
/// The vec4 epilogue over an F16 `xn` (the F16 mixer input route); the
/// four-stream geometry is the caller's contract. Non-null `mixed_half` /
/// `mixed_q8` also receive the mixed rows as F16 and in the W8A8 tiled Q8
/// layout (K = hidden). `half_stride` halves separate mixed_half's rows (0:
/// hidden).
void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t half_stride = 0,
                          std::size_t xn_pad = 0);

/// res[t][s][i] += block_out[t][i] * 2*sigmoid(inject[t][s] / streams), and
/// when `gamma` is non-null also the next mixer's grouped RMSNorm of the
/// updated residual into `xn`.
/// `inject` is [t][s][inject_parts] partial sums (1 part for a plain GEMM).
/// Concatenated decode requests retain scalar reduction with `decode=true`.
void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode = false, const hip::SteeringTerm& steer = {},
               const float* steer_scales = nullptr);
/// The one-block-per-stream HcCombine that also writes xn's Q8_1 rows (as
/// qwen4exp_mmq_quantize_q8_1 would) to `xn_q8` for a small-batch mixer down
/// projection. False, with nothing launched, without `gamma` or unless
/// hidden % 32 == 0.
bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream,
                   const hip::SteeringTerm& steer = {},
                   const float* steer_scales = nullptr);
/// HcMixQ8Fused, the fused decode mixer (HcFusedMix), is a Qwen4expOps entry.
/// HcCombine writing the normalized output as F16, the width the next
/// mixer's projection and epilogue consume on the F16 mixer input route.
/// A non-null `xn_q8` also receives the norm quantized into the tiled Q8
/// layout (`Q8TiledBytes(n_tokens, streams * hidden)`) for the W8A8 down
/// projection; hidden must be a multiple of 32. A non-null `defer_w`
/// ([tokens][streams]) defers the residual update: res is left unchanged,
/// the stream weights land in defer_w, and true is returned. The update is
/// then owed by HcCombineMoeF16 (prior_out, prior_w) or HcApplyDeferred.
/// A deferring combine given `inject_w` also writes the next mixer's
/// inject partials to `inject_out` (see HcCombineMoeF16). A non-null
/// `res16` (with defer_w) reads the residual from its BF16 rows instead.
///
/// The combines above take an optional `steer`: the steering term of the
/// block output's write, applied to the row as the combine reads it. A
/// deferring HcCombineF16 also stores the steered row over block_out for
/// the combine that settles the update. The F16 combines and the mixers that
/// read their rows leave `xn_pad` halves after each token's norm row (four
/// streams of whole 128-wide chunks only).
bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w = nullptr, float* inject_out = nullptr,
                  const float* inject_w = nullptr,
                  const std::uint16_t* res16 = nullptr,
                  const hip::SteeringTerm& steer = {}, std::size_t xn_pad = 0);
/// res16 (BF16 bits of `count` residual values, count % 4 == 0) as F32.
void ExpandRes16(const std::uint16_t* src, float* dst, std::size_t count,
                 hipStream_t stream);
/// Applies the residual update a deferring HcCombineF16 left out (four
/// streams), with the same arithmetic.
void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream);
/// HcCombineF16 with the MoE epilogue fused in: the block output is
/// MoeEpilogueVec4F16's result over `expert_out` ([tokens][used][hidden]
/// F16 rows), `weights`, the gated shared expert; it is formed in
/// registers and never written. Returns false (launching nothing) for a
/// geometry the fused kernel does not cover (four 2,560-wide streams).
/// A null gamma updates only the residual; a null xn_q8 leaves its rows out.
/// A non-null `prior_out` first applies a deferred HcCombineF16 update
/// (its block output and `prior_w` stream weights). A non-null `inject_w`
/// (with gamma and `prior_out`) also writes the next mixer's inject partials
/// to `inject_out`, as HcMixF16Gemm would from the F16 norm; they may
/// replace this combine's own `inject` logits. A non-null `res16` takes the
/// updated residual as BF16 (wide prefill); it is read from res16 when
/// `res16_in`, else from res. The expert rows are `expert_stride` halves
/// apart (0: hidden).
bool HcCombineMoeF16(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const float* inject_w = nullptr,
    std::uint16_t* res16 = nullptr, bool res16_in = false,
    const hip::SteeringTerm& steer = {}, std::size_t xn_pad = 0,
    std::size_t expert_stride = 0);
/// The same for F32 expert rows.
bool HcCombineMoeF32(
    float* res, const float* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const float* inject_w = nullptr,
    std::uint16_t* res16 = nullptr, bool res16_in = false,
    const hip::SteeringTerm& steer = {}, std::size_t xn_pad = 0,
    std::size_t expert_stride = 0);

/// x[i] = silu(x[i] * scale), in place over `count` floats.
void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream);
/// SiluScale over `rows` rows of `k` that also writes x's Q8_1 rows, each
/// `k_padded` wide, to `x_q8` as qwen4exp_mmq_quantize_q8_1 would (the padding
/// blocks are left as they are). False, with nothing launched, unless k and
/// k_padded >= k are multiples of 32.
bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream);
/// gate[i] = silu(gate[i]) * up[i], in place in `gate`.
void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream);
/// out[i] = silu(gate[i]) * up[i] as F16 (`count` elements).
void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream);
/// silu(gate) * up over n_rows rows of k elements, written only into the
/// W8A8 tiled Q8 layout `out_q8`; false (nothing launched) unless k % 32 == 0.
bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream);
/// x[i] *= sigmoid(g[i]).
void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream);
/// SigmoidMul that also writes x's Q8_1 rows to `x_q8` as
/// qwen4exp_mmq_quantize_q8_1 would for unpadded rows. False, with nothing
/// launched, unless count is a multiple of 32.
bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream);

/// out[t][m] = sum_k W[m][k] * x[t][k] for F32/BF16/F16 weights; meant for
/// the narrow projections (routers, alpha/beta, indexer, inject) that the
/// quantized tier does not cover.
/// Converts `count` floats to BF16 (or F16) for a 16-bit hipBLAS GEMM.
void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream);
/// NarrowActivations to F16 for `rows` rows of `cols` floats, storing row r
/// at out + r * stride (stride >= cols, in halves; the gaps are not written).
/// cols and stride are multiples of 4; x is 16-byte aligned.
void NarrowActivationRows(const float* x, __half* out, std::size_t rows,
                          std::size_t cols, std::size_t stride,
                          hipStream_t stream);
/// Expands `count` Q8_0 weights (whole 32-element blocks) to F32.
void ExpandQ8_0(const void* q8, float* out, std::size_t count,
                hipStream_t stream);

/// W8A8 route for wide batches over Q8_0 weights: activations quantized per
/// 32-wide block into the tiled fragment layout (`Q8TiledBytes(batch, k)`
/// bytes, padded to the GEMM's 128-token macro tile), then an int8 WMMA
/// GEMM. out is [batch][m]. W8A8Gemm returns false, launching nothing, when
/// k is not a multiple of 32.
std::size_t Q8TiledBytes(std::size_t batch, std::size_t k);
void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream);
bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream);
/// W8A8Gemm over a planar Q8_0 head (qwen4exp_mmq_q8_0p_convert): the same
/// outputs bit for bit. False, launching nothing, for a shape it cannot take.
bool W8A8GemmPlanar(const void* w, const void* x_tiled, float* out,
                    std::size_t batch, std::size_t m, std::size_t k,
                    hipStream_t stream);
/// Native wave64 launch, selected by W8A8Gemm for wide output projections.
/// Resolve the kernel before serving, without executing a projection.
hipError_t PrepareW8A8GemmWave64();
void W8A8GemmWave64(const void* w, const void* x_tiled, float* out,
                    std::size_t batch, std::size_t m, std::size_t k,
                    hipStream_t stream);

/// Q8_0 HC down projection [rank, hc_dim] ([320,10240] Flash-Next,
/// [256,8192] Qwen4-35B-A3B), SiLU(x / 4), then F16 output. Matches the
/// separate operators' rounding. Supports at least 96 tokens.
bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, std::uint32_t rank,
                   std::uint32_t hc_dim, hipStream_t stream);

/// Weight rows of the dense F16 WMMA routes (AttentionF16Gemm, DenseF16Gemm,
/// DenseF16SsmGemm): Q8_0 codes decoded to F16
/// in LDS, or F16 rows staged as they are (a BF16 projection uploaded as
/// F16). The overloads without it take Q8_0.
/// kC12: the F16 rows' 12.25-bit copy (DeviceTensor::c12, rows of
/// kC12BlockBytes per 32 weights with the escaped blocks' F16 rows after
/// them), giving the same F16 values and results as kF16.
enum class DenseWeights { kQ8_0, kF16, kC12 };

/// Stacked Q8_0 QKV projection [(2 heads + 2 kv_heads) x 256, hidden], head
/// normalization and RoPE: [13312,2560] Flash-Next, [9216,2048] Qwen4, or a
/// Flash-Next TP2 rank's 12 query heads and one KV head [6656,2560].
/// Writes Q/gates in F32 and K/V caches in F16, preserving separate rounding.
/// Fixed geometry: 256 dimensions, 64 rotary.
/// Requires at least 1024 tokens; cache capacity must include position +
/// tokens.
/// With yarn enabled, applies YaRN with its constants (see rope_scaling.hpp).
bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, std::uint32_t heads,
                      std::uint32_t hidden, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      const YarnRope& yarn = {}, std::uint32_t kv_heads = 2,
                      std::size_t input_stride = 0);
bool AttentionF16Gemm(DenseWeights weights_format, const void* weights,
                      const __half* input, const float* q_gamma,
                      const float* k_gamma, float* query, float* gate,
                      __half* keys, __half* values, std::uint32_t n_tokens,
                      const std::uint32_t* position, float theta, float eps,
                      std::uint32_t heads, std::uint32_t hidden,
                      hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      const YarnRope& yarn = {}, std::uint32_t kv_heads = 2,
                      std::size_t input_stride = 0);

/// The same over F16 or 12.25-bit rows (UD-Q8_K_XL's mixers as stored) and the
/// F16 norm `xn`, its rows `xn_stride` halves apart: any token count, a row's
/// output the same in each. Refuses kQ8_0.
bool HcDownF16Gemm(DenseWeights weights_format, const void* w, const __half* xn,
                   std::size_t xn_stride, __half* out, std::uint32_t n_tokens,
                   std::uint32_t rank, std::uint32_t hc_dim,
                   hipStream_t stream);

/// Exact Q8_0 HC up projection and F16-input mixer (hidden a multiple of
/// 64, rank of 32). Returns false below 96 tokens or for other shapes. low_rank
/// must not overlap mixed_half, whose rows are `half_stride` halves apart (0:
/// hidden); side outputs are optional.
bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::size_t half_stride = 0, std::size_t xn_pad = 0);
/// Its `up` rows in any DenseWeights format; from one token but for kQ8_0.
bool HcMixF16Gemm(DenseWeights weights_format, const void* up,
                  const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::size_t half_stride = 0, std::size_t xn_pad = 0);
/// F16 activation rows [batch][k], Q8_0 weights dequantized to F16 in LDS,
/// F32 accumulation. out is [batch][m]. Unsupported shapes launch nothing.
bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t input_stride = 0);
/// input_stride is in half elements; zero means k. Padded rows are supported
/// by the wide output projections (DenseF16PaddedStride).
bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride = 0);
bool DenseF16Gemm(DenseWeights weights_format, const void* w, const __half* x,
                  float* out, std::size_t batch, std::size_t m, std::size_t k,
                  hipStream_t stream, std::size_t input_stride = 0);
/// The input row stride DenseF16Gemm reads fastest for an m x k projection
/// over `batch` rows when it accepts padded rows (the [hidden, 4,096] and
/// [hidden, 6,144] output projections and a TP2 rank's half of one, from
/// 1,024 rows), else zero. Rows
/// 32 halves apart leave the 8 and 12 KiB pitches whose token tiles contend
/// for the same cache sets: the C12 [2048, 4096] GEMM takes 3.6 instead of
/// 4.8 ms at 7,214 tokens. Only the input addresses change.
std::size_t DenseF16PaddedStride(std::size_t batch, std::size_t m,
                                 std::size_t k);
/// BF16 weight rows [m][k] times BF16 activation rows [batch][k] with one
/// F32 K16 chain per output, in K order for every token: a row's result does
/// not depend on its position in the batch (BlasLt::Gemm). out is [batch][m].
bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream);

/// Most checkpoints one prefill pass captures in place.
inline constexpr std::uint32_t kMaxPassCheckpoints = 4;

/// Prefixes of a prefill pass, in rows from its start and ascending, whose
/// state an in-pass checkpoint captures while the pass continues.
struct PassCheckpoints {
  std::uint32_t tokens[kMaxPassCheckpoints] = {};
  std::uint32_t count = 0;
};

/// SSM Q8_0 projection fused with its four-tap convolution. Supports
/// [m=16384,k=2560,channels=10240] (Flash-Next) and [12288,2048,8192]
/// (Qwen4-35B-A3B), and at least 1024 tokens. qkvz retains
/// every Z row plus the QKV rows required for tile boundaries and rolling
/// history; other QKV rows are not written. convolved is [tokens][channels].
/// history is read only; pass convolved=true to GatedDeltaNet to consume
/// this result and update history. Speculative snapshots need all raw QKV
/// rows and must use DenseF16Gemm instead. Unsupported shapes launch nothing.
/// A non-null `z_stream` receives the Z rows' tiles (the same products)
/// after the QKV tiles (ordered through `z_start`), so they run beside the
/// convolution boundary and the work that follows it until a reader of the
/// Z rows waits for them. `history_stride` is the pitch of the three history
/// rows (0: `channels`); a pass's second part gives the raw rows before it.
bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, PassCheckpoints checkpoints = {},
                     hipStream_t z_stream = nullptr,
                     hipEvent_t z_start = nullptr, std::size_t input_stride = 0,
                     std::uint32_t history_stride = 0);
bool DenseF16SsmGemm(DenseWeights weights_format, const void* w,
                     const __half* x, const float* conv_w, const float* history,
                     float* qkvz, float* convolved, std::uint32_t n_tokens,
                     std::uint32_t m, std::uint32_t k, std::uint32_t channels,
                     std::uint32_t kernel, hipStream_t stream,
                     PassCheckpoints checkpoints = {},
                     hipStream_t z_stream = nullptr,
                     hipEvent_t z_start = nullptr, std::size_t input_stride = 0,
                     std::uint32_t history_stride = 0);

/// Routed expert GEMMs. RoutedCompact sorts the (token, slot) assignments
/// by expert into `rows_token`/`rows_slot` (RoutedCompactRows(slots,
/// experts) entries, -1 for padding) with every bucket padded to 16 rows
/// (`pad_bounds`, experts + 1 entries) from the per-expert `counts`.
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts);
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream);

/// Routed expert GEMM on the F16 WMMA cores over F16 activation rows
/// `x` ([rows][k]): the weights are dequantized to F16 after the LDS read
/// and the whole K extent accumulates in F32. `tiles` (n_tiles entries)
/// packs each launched (expert, 48-row token tile) as expert | tile << 16,
/// so empty tiles cost nothing. Exactly one of `out` (F32) and `out_half`
/// (F16) receives the result; a non-null `swiglu_gate` (the gate
/// projection's F32 output over the same rows) turns it into
/// silu(gate) * result.
/// `tile_rows` is the token rows per tile the map was built with: 16 or 48,
/// or 128 for the prefill down projection and Q8_0 gate/up (Q5_1/Q8_0, F16
/// output and no `swiglu_gate`). Every tile height gives each row the same
/// bits.
/// Q4_K and Q5_K need k % 256 == 0, Q5_1 and Q8_0 k % 64 == 0; other types
/// and tile widths return false. `x_stride` halves separate x's rows (0: k).
/// 128-row tiles without `rows_in` read the rows RoutedGatedF16Gemm left in
/// place; they also take an `out_stride` in halves (0: m).
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   std::size_t x_stride = 0, std::size_t out_stride = 0);

/// Paired Q4_K/Q5_K gate/up GEMM with SwiGLU and F16 output. Uses the same
/// routing layout as RoutedF16Gemm, with 128 token rows per tile. The two
/// projections share one launch and never materialize the gate output;
/// every row equals the separate gate and up launches bit for bit.
/// Without `rows_out` (m % 64 == 0) the rows stay in the buckets' order, each
/// tile as 64-column panels (RoutedPanelAt), RoutedCompactRows rows in all.
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        std::size_t x_stride = 0);

/// Token rows of RoutedInt8Q4K's tiles for mmq tiles of `mmq_cols` columns.
std::uint32_t RoutedInt8TileRows(std::uint32_t mmq_cols);

/// Routed Q4_K products of a prompt pass with the integer arithmetic of
/// qwen4exp_mmq_q4_K_moe_raw, bit for bit. `tiles` (expert | tile << 16) cut
/// the buckets of qwen4exp_mmq_routed_rows into RoutedInt8TileRows rows, and
/// `x` rows come from qwen4exp_mmq_quantize_rows. With `w_up`, `w` is the gate
/// and the output the SwiGLU of the two (m % 128 == 0, otherwise m % 256 == 0).
/// F32 output rows [rows_out][m]. `mmq_cols` is the tile width the mmq launch
/// would take (qwen4exp_mmq_set_routed_tile_cols): the order of its float sums
/// depends on it.
bool RoutedInt8Q4K(const void* w, const void* w_up, const void* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   const std::int32_t* bounds, const std::int32_t* rows_in,
                   const std::int32_t* rows_out, float* out, std::size_t m,
                   std::size_t k, std::uint32_t mmq_cols, hipStream_t stream);

/// A BF16 projection whose K is whole 2048-wide chunks, in 12.25 bits per
/// weight (DeviceTensor::c12): per row, per 2048-weight chunk, 2048 code
/// bytes (seven mantissa bits above the sign bit), 1024 bytes of 4-bit
/// exponent codes (byte 4g + i: element 8g + i in the low nibble, 8g + i + 4
/// in the high) and 64 block bytes. Element j of 32-wide block b has
/// BF16 exponent h_b + code_j, with h_b the block byte. A block byte of 0
/// marks a block stored as F16 at `side` (32 F16 per block) instead, its index
/// in the block's first four sign/mantissa bytes. Decoding rounds each BF16
/// value to F16 as HalfProjection does, so products match its F16 rows; a
/// `bf16` copy (and its side blocks) keeps the BF16 values, matching
/// SmallGemm's BF16 rows. Every other block byte lies in [kC12MinBase,
/// kC12MaxBase], where the F16 decode scales by 2^(h_b - 113), an F16.
struct C12Weights {
  const void* rows{nullptr};
  const void* side{nullptr};
  bool bf16{false};
};
inline constexpr std::size_t kC12BlockBytes = 49;  // per 32 weights
/// Block exponent bases the encoder keeps (largest exponents 104-143: block
/// maxima from 2^-23 to below 2^17); other blocks go to `side`.
inline constexpr int kC12MinBase = 89;
inline constexpr int kC12MaxBase = 128;
inline constexpr std::uint32_t kC12ChunkK = 2048;
/// A 512-wide projection (the shared expert's down rows) is one chunk of 512:
/// 512 code bytes, 256 nibble bytes, 16 block bytes per row.
inline constexpr std::uint32_t kC12NarrowK = 512;
/// So is a 256-wide one (the HC mixers' up rows).
inline constexpr std::uint32_t kC12MixerK = 256;

/// SmallGemm of an F16 projection's 12.25-bit copy, one to eight token rows:
/// the same outputs at fewer bytes read. Returns false (launching nothing)
/// for other widths and shapes. `again`: the next launch multiplies the pass's
/// further rows with the same weights.
bool SmallGemmC12(const C12Weights& w, const float* x, float* out,
                  std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                  hipStream_t stream, StepMark mark = {}, bool again = false);
/// Encodes BF16 rows of `cols` (whole kC12ChunkK chunks, or one narrower
/// chunk) in C12Weights' layout at `out`. A block whose exponents span more
/// than 16 values, or whose base falls outside [kC12MinBase, kC12MaxBase],
/// is kept as its decoded values in `side`: `values`, the
/// F16 narrowing of HalfProjection or the BF16 rows themselves. Returns false
/// when more than `side_capacity` blocks need that.
bool EncodeC12(const std::uint16_t* bf, const std::uint16_t* values,
               std::size_t rows, std::size_t cols, std::uint8_t* out,
               std::vector<std::uint16_t>* side, std::size_t side_capacity);
/// SmallGemmC12 of a 512-wide copy whose input is SwiGLU(gate, up) of
/// [n_tokens][512] rows: SiluF(gate) * up, rounded as Swiglu stores it (the
/// rows are not written).
bool SmallGemmC12Swiglu(const C12Weights& w, const float* gate, const float* up,
                        float* out, std::uint32_t n_tokens, std::uint32_t m,
                        hipStream_t stream);
/// SmallGemmPair of two such copies (any width SmallGemmC12 takes).
bool SmallGemmC12Pair(const C12Weights& a, const C12Weights& b, const float* x,
                      float* out_a, float* out_b, std::uint32_t n_tokens,
                      std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k,
                      hipStream_t stream);

/// SmallGemmC12 of up to C11MaxRows(k) token rows over a projection's
/// entropy-coded copy: the same outputs at 11% fewer bytes read. `claims` is a
/// zeroed device word that launches on one stream share; it is zero again after
/// each. Returns false (launching nothing) for other shapes.
bool SmallGemmC11(const C11Weights& w, const float* x, float* out,
                  std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                  std::uint32_t* claims, hipStream_t stream,
                  StepMark mark = {});
/// What SmallGemmC11 counts in `claims` over its weights.
constexpr std::uint32_t C11Units(std::uint32_t m, std::uint32_t k) {
  return m * (k / kC11ChunkK) / 2;
}

/// F32/BF16/F16 projection in groups of up to eight token rows. Each token
/// keeps the same accumulation order at every batch width.
void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream);
/// SmallGemm over any number of token rows through the whole-pass route a
/// row of a 1-8 row call takes when w and x are 16-byte aligned and k is a
/// multiple of 512, so each row is the same as in its own call. Returns
/// false (launching nothing) for other shapes.
bool SmallGemmWholeRows(const void* w, WeightType type, const float* x,
                        float* out, std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, hipStream_t stream);
/// SmallGemm (whole: SmallGemmWholeRows when it accepts the shape) with
/// `group` token rows per column of the grouped launch over more than eight
/// rows (1, 2, 4 or 8; 0 for the default). Diagnostic: every group width
/// gives each row the same result.
void SmallGemmGrouped(const void* w, WeightType type, const float* x,
                      float* out, std::uint32_t n_tokens, std::uint32_t m,
                      std::uint32_t k, unsigned group, bool whole,
                      hipStream_t stream);
/// SmallGemm of two projections of one input in one launch: a [m_a][k] to
/// out_a and b [m_b][k] to out_b, each the same as its own SmallGemm. One
/// F16 token row only; returns false (launching nothing) otherwise.
bool SmallGemmPair(const void* a, const void* b, WeightType type,
                   const float* x, float* out_a, float* out_b,
                   std::uint32_t n_tokens, std::uint32_t m_a, std::uint32_t m_b,
                   std::uint32_t k, hipStream_t stream);

/// PLE gate: for every stream s, sc = dot(key_n[t][s], query_n[t][s]) /
/// sqrt(hidden); gated[t][s][i] = value[t][i] * sigmoid(sgn(sc) *
/// sqrt(max(|sc|, 1e-6))).
void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream);

/// Dilated depthwise causal conv over tokens with SiLU:
/// out[t][c] = silu(sum_k w[c*kernel+k] * in[t - (kernel-1-k)*dilation][c]),
/// where tokens before the chunk come from `history` ([hist][channels],
/// oldest first). `history` is then advanced past the chunk.
/// `snapshots`, when populated, receives the history as it stands after
/// each proper prefix: [n_tokens-1][hist][channels]. The full batch's
/// history remains in `history`.
void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream);

/// res[t][c] += gated[t][c] + conv[t][c] over hc_dim channels.
void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream);

/// Copies rolling history at a prefix without advancing the live history.
void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream);

/// The recurrent state and rolling convolution history at each prefix of
/// `tokens` (ascending rows from the pass start). Null entries skip that
/// part of a checkpoint.
struct GdnCheckpoint {
  float* state[kMaxPassCheckpoints] = {};
  float* history[kMaxPassCheckpoints] = {};
  std::uint32_t tokens[kMaxPassCheckpoints] = {};
  std::uint32_t count = 0;
};

/// The alpha/beta projection GatedDeltaNet runs before its recurrence:
/// out[t][2 * v_heads] = SmallGemm(w [2 * v_heads][k], x [t][k]). `out` is the
/// `alpha_beta` argument. A fused decode pass computes it in the same launch.
struct GdnAlphaBeta {
  const void* w{nullptr};
  WeightType type{WeightType::kF32};
  const float* x{nullptr};
  float* out{nullptr};
  std::uint32_t k{0};
};

/// The last kRows gates of a stacked QKV/Z projection. Fused decode can
/// project them beside the recurrence into the unused end of that buffer.
struct GdnZTail {
  static constexpr std::uint32_t kRows = 1024;
  static constexpr std::uint32_t kCols = 2048;
  const void* weights{nullptr};  ///< row-major [kRows][kCols], Q8_0
  const void* input{nullptr};    ///< [n_tokens][kCols], unpadded Q8_1
  float* out{nullptr};           ///< [n_tokens][kRows]
};

/// A verification rollback that the next decode pass applies itself
/// (Executor::Rollback): when `*keep` is nonzero at run time, the layer's
/// recurrent state and convolution history are the ones after the first
/// `keep` rows of the last verification, rebuilt from its rollback rows
/// (RestoreGdnState's arithmetic and the history copy) instead of read from
/// `state` and `conv_state`. A null `keep` reads them as they are. The row
/// addresses are read from device memory at run time, so a captured graph
/// sees rows allocated after its capture.
struct GdnPending {
  const std::uint32_t* keep{nullptr};
  const RollbackRows* state_rows{nullptr};  ///< device
  const RollbackRows* conv_rows{nullptr};   ///< device
  /// With a ring, the pass takes the fused route and chains its recurrent
  /// state (GdnChainWords, device; `keep` is then zero).
  const GdnChainWords* chain{nullptr};
  float* ring{nullptr};  ///< [kGdnChainSlots][update row]
};

/// Gated DeltaNet over a chunk of tokens for one layer. Runs the causal
/// conv (with rolling `conv_state`, [kernel-1][channels]) and the recurrence
/// on `state` ([v_heads][d][d]) sequentially over tokens, parallel over heads
/// and value dims. `alpha_beta` holds both projections per token:
/// [t][alpha(v_heads) | beta(v_heads)]. Outputs the normalized,
/// sigmoid-gated attention rows [tokens][v_heads*d] ready for the output
/// projection.
/// `state_snapshots` ([n_tokens-1][v_heads*d*d]) and `conv_snapshots`
/// ([n_tokens-1][(kernel-1)*channels]), when populated, receive the state after
/// each proper prefix. The live state already holds the full batch.
/// Scratch: `conv_scratch` ((n_tokens + kernel) * channels), `qn`/`kn`
/// (n_tokens * k_heads * d), `raw` (n_tokens * v_heads * d). The `row_split`
/// route for 128-wide heads without snapshots (prefill) runs as one fused
/// launch and leaves `qn`, `kn` and `raw` untouched.
/// `qkv` rows are `qkv_stride` floats apart and `z` rows `z_stride`, so a
/// stacked [qkv|z] projection feeds both without unpacking. A non-null
/// `out_q8` receives the rows quantized into the W8A8 tiled layout
/// (K = v_heads * d) instead of `out`. With null `out_q8`, a non-null
/// `out_half` receives F16 rows instead of `out`. With both null, a non-null
/// `out_q8_1` also receives the rows' unpadded Q8_1 rows (as
/// qwen4exp_mmq_quantize_q8_1 writes them; d == 128). The reader of `z` waits
/// for `z_ready` when it is set. Returns false when that wait cannot be
/// queued. `convolved`
/// consumes convolution rows already in conv_scratch; it requires null
/// speculative snapshots.
/// With `tail.weights` the last GdnZTail::kRows are absent from each `z`
/// row. This requires fused decode with 2..8 tokens and F16 alpha/beta.
bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, float* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   std::uint32_t d, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half = nullptr, GdnCheckpoint checkpoint = {},
                   std::uint32_t out_half_stride = 0, void* out_q8_1 = nullptr,
                   hipEvent_t z_ready = nullptr, void* fused_state = nullptr,
                   GdnAlphaBeta projection = {}, GdnPending pending = {},
                   GdnZTail tail = {});

/// Bytes of the zeroed device state GatedDeltaNet's `fused_state` points to.
/// With it, a pass of one to eight rows that keeps its convolution history
/// (128-wide heads, F32 output, no in-pass checkpoint) runs as one launch.
std::size_t GdnFusedStateBytes();

/// Private rows for one request in a decode batch. Scratch regions and all
/// recurrent/history/rollback buffers must be disjoint between requests.
struct GdnBatchItem {
  const float* qkv;
  const float* z;
  const float* alpha_beta;
  float* conv_state;
  float* conv_scratch;
  float* qn;
  float* kn;
  float* raw;
  float* state;
  float* out;
  RollbackRows state_snapshots;
  RollbackRows conv_snapshots;
  std::uint32_t n_tokens;
  /// With a ring, the request chains its recurrent state as the fused decode
  /// route does (GdnChainWords): it replays `chain`'s update rows, writes
  /// its own to the next ring slots and stores the state only on a flush;
  /// `state_snapshots` are then unused. `conv_history`, when set, is the
  /// kept history of a chained rollback (read before `conv_state`).
  float* ring{nullptr};
  const float* conv_history{nullptr};
  GdnChainWords chain{};
};

/// Runs the decode arithmetic for 1–16 independent requests of 1–8 rows,
/// 128-wide heads and four convolution taps. `items` is device-accessible;
/// inactive requests are untouched. The caller zeros their output rows.
/// A non-null `out_q8_1` also receives every output row's unpadded Q8_1
/// row (quantize_q8_1's bytes) at its element offset from `out_base`.
/// With `fused_state` (`count` zeroed GdnFusedStateBytes() blocks), the
/// requests run in one launch with the same bytes. `chained` promises a ring
/// in every active item and takes separate launches instead, again with the
/// same bytes: faster for many requests, and no
/// block waits for another.
bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream,
                        const float* out_base = nullptr,
                        void* out_q8_1 = nullptr, void* fused_state = nullptr,
                        bool chained = false);

/// Splits the interleaved [q|gate] projection (rows `qg_stride` apart) into
/// q [t][heads][d] and gate [t][heads*d]. With non-null `k`, the row
/// continues with k and v (`kv_width` each), copied out contiguously.
void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream);

/// Optional BF16 [128, cols] projection of the FP32 mixer input into a
/// power-of-two ring of 128-wide FP32 rows. Both inputs are 16-byte aligned;
/// cols is a multiple of 512.
struct RawIndexerKeys {
  const void* weights{};
  const float* input{};
  float* ring{};
  std::uint32_t capacity{};
  std::uint32_t cols{};
};

/// Unpacks a stacked Q/gate/K/V projection, normalizes and rotates Q/K,
/// and writes the F16 caches. With keys.ring, also stores the raw indexer
/// keys (one to eight decode rows). Returns false for unsupported shapes.
/// With zero query heads, packed contains only K/V and q/gate may be null.
/// With yarn enabled, applies YaRN with its constants (see rope_scaling.hpp).
bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      bool prefill = false, const YarnRope& yarn = {},
                      RawIndexerKeys keys = {});

/// NEOX partial rotary on x [t][heads][d] at positions start_pos + t.
/// Positions are read from device memory (`start_pos` points at the
/// session's control block) so a captured decode graph replays at any
/// position.
/// With yarn enabled, applies YaRN with its constants (see rope_scaling.hpp).
void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope = nullptr,
          const YarnRope& yarn = {});

/// Stores f32 rows into the f16 cache at positions start_pos + t:
/// cache[(start_pos + t)][row_dim].
void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream);
/// Stores raw indexer rows in a power-of-two ring of `capacity` rows.
void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream);

/// Pools raw indexer keys ([pos % capacity][dim] f32) of the blocks the batch
/// completes, [*first_block, (*start_pos + n_tokens) / ratio), into block
/// keys: mean over `ratio` positions, RMSNorm with gamma, rotary at the
/// block start position, then round once to F16 for scoring.
/// `grid_blocks` bounds how many blocks one launch
/// can pool (a device-side bound is not available at launch time).
/// With yarn enabled, applies YaRN with its constants (see rope_scaling.hpp).
void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope = nullptr,
                       const YarnRope& yarn = {});

/// Dynamic YaRN: re-rotates `n_rows` cached post-RoPE key rows of `heads`
/// heads (`head_dim` apart, first `rotary` dimensions rotated split-half)
/// from the scaling `from` to `to`. Row r of `source` is at rope position
/// (first_row + r) * pos_stride. `destination` may alias `source`.
void RerotateKeys(const __half* source, __half* destination,
                  std::uint32_t first_row, std::uint32_t n_rows,
                  std::uint32_t heads, std::uint32_t head_dim,
                  std::uint32_t rotary, std::uint32_t pos_stride, float theta,
                  const qwen::vision::DeviceRope* rope, const YarnRope& from,
                  const YarnRope& to, hipStream_t stream);

/// Per query t (position *start_pos + first_token + t): scores every
/// complete block below its own tail, keeps the `budget` highest, and
/// writes a visibility bitmap (`mask_words` uint32 per query, bit b = block
/// b visible). Every block is visible when the count fits the budget.
/// Queries retain F32 precision; pooled cache keys are F16. Scores
/// still accumulate in FP32. `scores` holds n_tokens * max_blocks floats
/// plus kSelectScoreExtraFloats (the matrix-core path's key magnitudes);
/// the selection equals the exact F32 scorer's for every batch width;
/// blocks past max_blocks are neither scored nor selected, whatever the
/// device position (`mask_words` * 32 must cover max_blocks).
/// `live_blocks`, when nonzero, bounds the complete blocks of the last
/// query (eager launches only: a captured graph must cover max_blocks).
inline constexpr std::size_t kSelectScoreExtraFloats = 128;
/// `deep_rows`, when not null, holds SelectBlocksDeep's row states for these
/// queries: only the rows it handed back are scored and marked, against its
/// key magnitudes (the launch then needs no key_max of its own).
/// For a narrow pass (at most eight rows), optional `lists` and `counts`
/// receive the selected blocks in ascending order, with stride `budget`.
struct SelectDeepRow;
void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks = 0,
                  const SelectDeepRow* deep_rows = nullptr,
                  const std::uint32_t* deep_key_max = nullptr,
                  std::uint32_t* lists = nullptr,
                  std::uint32_t* counts = nullptr);

/// Prompt selection at depth without a score matrix. Per query, a strided
/// sample of exact scores places a threshold; one matrix-core sweep over
/// every key keeps the blocks whose score may reach it (within the sweep's
/// error bound, see SelectScoreWmmaKernel); the kept blocks are rescored
/// exactly and ranked. The mask equals SelectBlocks' bit for bit. A row
/// whose sample misjudges the threshold (fewer than `budget` exact scores
/// reach it, or more than kSelectDeepCandidates blocks are kept), or that
/// is shallower than kSelectDeepMinBlocks, is handed back in its row state:
/// pass `rows` and key_max to SelectBlocks for the same queries to finish
/// it. Eager launches only (`live_blocks` bounds every query's blocks).
/// `scratch` holds SelectDeepScratchBytes(n_tokens) bytes.
inline constexpr std::uint32_t kSelectDeepMinBlocks = 16384;
inline constexpr std::uint32_t kSelectDeepCandidates = 4096;
/// Most key blocks SelectBlocksDeep samples per launch to place thresholds.
inline constexpr std::uint32_t kSelectDeepSamples = 4096;
struct SelectDeepRow {
  float floor;           ///< sweep scores at or above it are kept
  float threshold;       ///< the sample's threshold, exact score units
  std::uint32_t count;   ///< blocks the sweep kept
  std::uint32_t handed;  ///< nonzero: SelectBlocks finishes the row
};
[[nodiscard]] std::size_t SelectDeepScratchBytes(std::uint32_t n_tokens);
struct SelectDeepScratch {
  SelectDeepRow* rows;        ///< [n_tokens]
  std::uint32_t* candidates;  ///< [n_tokens][kSelectDeepCandidates]
  std::uint32_t* key_max;     ///< [kSelectDim] F16 magnitude bits
  std::uint32_t* sample_pos;  ///< [kSelectDeepSamples] sampled blocks
  __half* sample_keys;        ///< [kSelectDeepSamples][kSelectDim]
  float* sample_scores;       ///< [n_tokens][kSelectDeepSamples]
};
[[nodiscard]] SelectDeepScratch SelectDeepLayout(void* scratch,
                                                 std::uint32_t n_tokens);
void SelectBlocksDeep(const float* q, const __half* blocks, std::uint32_t* mask,
                      SelectDeepScratch scratch, std::uint32_t n_tokens,
                      const std::uint32_t* start_pos, std::uint32_t first_token,
                      std::uint32_t ratio, std::uint32_t budget,
                      std::uint32_t mask_words, std::uint32_t max_blocks,
                      std::uint32_t live_blocks, hipStream_t stream);

/// Per-token attention (decode and narrow batches). With `partials`
/// (n_tokens * heads * splits * (d + 2) floats) the key tiles are split
/// across `splits` blocks per row and merged in a second launch.
/// For a split merge, passing both `gate` and `gated_q8` applies the sigmoid
/// gate to `out` and also emits its unpadded Q8_1 rows.
/// With `lists` (n_tokens * list_capacity entries), `counts` (n_tokens) and a
/// mask at ratio 4, each row's selected blocks are first compacted once into
/// `lists`; `list_capacity` is the selection budget (blocks per row). The
/// output is bitwise identical to the mask walk. Null lists use the mask walk.
/// Set `lists_ready` only for lists already filled by SelectBlocks.
/// Complete blocks past a row's `mask_words` * 32 bits are not selected,
/// whatever the device position; keys up to the position must exist.
/// Rows seeing at most `dense_extent` keys ignore the mask and sweep densely,
/// as they do without one; pass the token budget so a row's arithmetic does
/// not depend on whether its batch crosses the budget.
void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists = nullptr,
               std::uint32_t* counts = nullptr, std::uint32_t list_capacity = 0,
               std::uint32_t dense_extent = 0, bool lists_ready = false,
               const float* gate = nullptr, void* gated_q8 = nullptr);

/// One row of a decode batch's sparse attention: the session it belongs to
/// and its index among that session's rows, so row `local` of the session is
/// at position *start_pos + local.
struct AttentionBatchRow {
  const std::uint32_t* start_pos;
  std::uint32_t local;
  std::uint32_t session;
};
/// A session's caches for one attention layer and the indexer blocks its
/// rows complete (PoolIndexerBlocks' first_block, n_tokens and grid bound).
struct AttentionBatchSession {
  __half* k_cache;
  __half* v_cache;
  float* ring;
  __half* blocks;
  const std::uint32_t* start_pos;
  const std::uint32_t* first_block;
  std::uint32_t n_tokens;
  std::uint32_t pool_blocks;
};
/// Device tables of a batch: rows[n_rows] and the layer's sessions.
struct AttentionBatchTable {
  const AttentionBatchRow* rows;
  const AttentionBatchSession* sessions;
};

/// The single-session decode launches above for every session of a decode
/// batch at once: activations are the batch's consecutive rows and each row
/// takes its session's caches and position from `table`. Each kernel runs
/// the same arithmetic per row as the single-session launch, so a session's
/// results do not depend on the rest of the batch. Unscaled rotary without
/// vision positions only. PrepareAttentionBatch returns false (nothing
/// launched) for geometries PrepareAttention would refuse.
bool PrepareAttentionBatch(const float* packed, std::uint32_t stride,
                           const float* q_gamma, const float* k_gamma, float* q,
                           float* gate, std::uint32_t n_rows,
                           std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t d, std::uint32_t rotary_dim,
                           float theta, float eps, AttentionBatchTable table,
                           hipStream_t stream);
/// StoreRows of each row into its session's indexer ring.
void StoreRowsBatch(const float* src, std::uint32_t n_rows,
                    std::uint32_t row_dim, std::uint32_t capacity,
                    AttentionBatchTable table, hipStream_t stream);
/// Rope of each row at its session's position.
void RopeBatch(float* x, std::uint32_t n_rows, std::uint32_t heads,
               std::uint32_t d, std::uint32_t rotary_dim, float theta,
               AttentionBatchTable table, hipStream_t stream);
/// PoolIndexerBlocks of `n_sessions` sessions; `grid_blocks` bounds every
/// session's pool_blocks.
void PoolIndexerBlocksBatch(const float* gamma, std::uint32_t n_sessions,
                            std::uint32_t grid_blocks, std::uint32_t ratio,
                            std::uint32_t dim, std::uint32_t rotary_dim,
                            float theta, float eps, std::uint32_t capacity,
                            AttentionBatchTable table, hipStream_t stream);
/// SelectBlocks of each row (first_token 0, no live bound) against its
/// session's pooled blocks. `max_blocks` is the score row stride: at least
/// every session's own max_blocks, which no row's complete blocks exceed.
void SelectBlocksBatch(const float* q, std::uint32_t* mask, float* scores,
                       std::uint32_t n_rows, std::uint32_t heads,
                       std::uint32_t dim, std::uint32_t ratio,
                       std::uint32_t budget, std::uint32_t mask_words,
                       std::uint32_t max_blocks, AttentionBatchTable table,
                       hipStream_t stream);
/// Attention with split partials and compacted lists for each row against
/// its session's caches (the decode route of Attention). A null `mask`
/// sweeps every row densely, as Attention does before the token budget.
void AttentionBatch(const float* q, const std::uint32_t* mask,
                    std::uint32_t mask_words, float* out, float* partials,
                    std::uint32_t splits, std::uint32_t n_rows,
                    std::uint32_t heads, std::uint32_t kv_heads,
                    std::uint32_t d, std::uint32_t ratio, std::uint32_t* lists,
                    std::uint32_t* counts, std::uint32_t list_capacity,
                    std::uint32_t dense_extent, AttentionBatchTable table,
                    hipStream_t stream);

/// Maximum visible sparse context for this WMMA geometry, or zero when the
/// geometry is unsupported. Checkpoint planning uses the same dispatch limit.
[[nodiscard]] std::uint32_t WmmaCausalAttentionContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio);

/// Fused causal attention on the WMMA cores for wide batches: scores, online
/// softmax, PV and the sigmoid output gate in one launch. `mask` follows
/// Attention's block-selection contract (null for the dense window). Returns
/// false, launching nothing, when the geometry is not the model's 24 x 256
/// heads over two KV heads. `last_only` computes only the final dense query
/// tile, retaining its key sweep and leaving earlier output rows untouched.
/// Returns false when the visible extent exceeds
/// WmmaCausalAttentionContextLimit or the mask stride; the caller falls back
/// to Attention.
/// With a mask, each tile packs four consecutive queries from the first row
/// and gathers the union of their selections, so a row's rounding depends on
/// which queries share its tile. A prompt split therefore matches one pass
/// only when every pass after the first starts on a multiple of four.
/// Session::Feed keeps its own passes there, and the serving runner rounds
/// pass ends and checkpoints to TextRunnerCapabilities::prefill_alignment
/// (asserted in TextRunnerPool::Request::Prefill).
bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only = false);

/// counts[e] = number of (token, slot) pairs routed to expert e.
void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream);

/// Softmax over `n_experts` logits per token (rows `stride` apart), top-k
/// selection, renormalized weights. ids [t][k] int32, weights [t][k] f32.
void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream);

/// Bytes of the zeroed device state IndexerDecodeFused takes.
std::size_t IndexerFusedStateBytes();

struct IndexerFusedArgs {
  const void* wk;  ///< key projection [dim][k]
  const void* wq;  ///< query projection [heads * dim][k], same type
  WeightType type;
  const float* x;  ///< [n_tokens][k]
  std::uint32_t k;
  float* ik;    ///< raw keys [n_tokens][dim]
  float* iq;    ///< normalized, rotated queries [n_tokens][heads][dim]
  float* ring;  ///< raw key ring [capacity][dim]
  const float* q_gamma;
  const float* k_gamma;
  __half* blocks;  ///< pooled block keys
  const std::uint32_t* first_block;
  const std::uint32_t* start_pos;
  std::uint32_t n_tokens, heads, dim, ratio, rotary_dim;
  float theta, eps;
  std::uint32_t capacity;     ///< ring rows, a power of two
  std::uint32_t pool_blocks;  ///< PoolIndexerBlocks' grid_blocks
  const qwen::vision::DeviceRope* rope;
  YarnRope yarn;
  void* state;  ///< IndexerFusedStateBytes() of zeroed device memory
};

/// One launch for a sparse decode pass's indexer: the key and query
/// projections (SmallGemm), StoreRows of the keys, RmsNormRows and Rope of
/// the queries and PoolIndexerBlocks, with the same values. Returns false
/// without launching for a shape it does not cover.
bool IndexerDecodeFused(const IndexerFusedArgs& args, hipStream_t stream);

/// Bytes of the zeroed device state RouterBatch takes.
std::size_t RouterBatchStateBytes();
// Shared-memory limit of the slot-order kernel, not a row limit.
inline constexpr std::uint32_t kRouterBatchSlots = 1024;
/// A 9-128-token decode batch's router in one launch: the logits [t][m] as
/// SmallGemmWholeRows writes them, ids and weights as RouterTopK selects
/// them, the gate/up expert groups of qwen4exp_mmq_moe_gated_vec_routed and
/// the down projection's slot order and runs of
/// qwen4exp_mmq_moe_down_vec_routed (3 * tokens * top_k + 1 ints). False,
/// launching nothing, for other shapes.
bool RouterBatch(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, std::int32_t* groups,
                 std::int32_t* order, hipStream_t stream);
/// Bytes of the zeroed device state RouterFused takes.
std::size_t RouterFusedStateBytes();

/// Offset in 32-bit words per slot, past the gate records and anchor list.
inline constexpr std::size_t kRouterDownOffset = 12;

/// SmallGemm of the router rows (logits [t][m], rows `m` apart) and RouterTopK
/// over their first `n_experts` columns in one launch, with the same values.
/// A non-null `counts` also receives ExpertCounts of the chosen ids.
/// For 4..8 rows, 256 experts and top-8 on wave32, `groups` can receive
/// the narrow gated projection's slot records, anchor list and down masks.
/// Reserve kRouterDownOffset * slots + 4 * (slots + 1) aligned words.
/// Returns false without launching for a shape it does not cover.
bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream,
                 std::uint32_t* counts = nullptr,
                 std::int32_t* groups = nullptr, StepMark mark = {});

/// out[t][i] = sum_s weights[t][s] * expert_out[t*k + s][i]
///           + sigmoid(gate[t * gate_stride]) * shared[t][i].
void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream);
/// Same contract, four adjacent lanes per thread (`dim % 4 == 0`, else the
/// scalar kernel runs).
void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream);
/// MoeEpilogueVec4 over F16 expert rows `expert_stride` halves apart
/// (0: dim).
void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream,
                        std::size_t expert_stride = 0);

/// dst[t] = *row < 0 ? alt[t] : base[*row + t] (rows of `width` floats).
void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream);

/// MtpHidden followed by one RMS norm over the full residual. A negative
/// device index selects the single carried row, not a trunk checkpoint.
inline constexpr std::uint32_t kMtpHiddenNormDim = 8192;
void MtpHiddenNorm(const float* base, const float* alt, const std::int32_t* row,
                   const float* gamma, float* dst, std::uint32_t n_tokens,
                   float eps, hipStream_t stream);

/// Add the projected embedding once to each projected hidden branch.
void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream);

inline constexpr std::uint32_t kArgmaxParts = 64;
struct ArgmaxCandidate {
  float value;
  std::int32_t index;
};
/// The tokens of a draft head's rows: rows below `prefix` are token IDs, row
/// prefix + i is table[i]. Empty slots (-1) and rows past the table are
/// UINT32_MAX.
struct DraftIds {
  std::uint32_t prefix{UINT32_MAX};
  const std::int32_t* table{nullptr};
  std::uint32_t table_rows{0};
};
/// The token of the largest of `rows` draft logits into out[0], the lowest row
/// winning ties (std::max_element's choice, NaNs included), and the float bits
/// of its softmax probability into out[1]. `out` may be mapped host memory;
/// scratch holds kArgmaxParts candidates.
void SelectDraftToken(const float* logits, ArgmaxCandidate* scratch,
                      std::int32_t* out, std::uint32_t rows,
                      const DraftIds& ids, hipStream_t stream);

/// Gather selected IDs and their original logits from independent rows.
/// The caller checks finite values only for the verification prefix it visits.
// Sorted sparse histories, one per verification row. Penalty arithmetic is
// FP64, matching SamplerState; output values remain the original logits.
struct GreedyPenaltyRows {
  const sampling::TokenPenalty* penalties;
  std::uint32_t offsets[8]{};
};
struct PenaltyArgmaxCandidate {
  double value;
  std::int32_t index;
};
void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream);

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream);

/// Exact top-64 unpenalized tokens plus every penalized token, retaining
/// original F32 logits. This union contains the target's complete top-k for
/// k <= 64, even when penalties promote tokens. The CPU keeps its existing
/// FP64 penalties, filtering, normalization and rejection sampler.
/// Each ID workspace holds rows * MtpCandidateWorkspaceSize(vocab) entries.
/// Output row r starts at r * 64 + penalties.offsets[r]; invalid IDs have
/// -infinity logits.
void VerificationCandidates(const float* logits, GreedyPenaltyRows penalties,
                            std::uint32_t* ids, std::uint32_t* scratch_ids,
                            sampling::LogitCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream,
                            const std::uint32_t* allowed_masks = nullptr,
                            std::uint32_t mask_stride = 0,
                            std::uint32_t mask_active = 0);

/// GGML Q4_K bytes for Q8_0 rows (cols a multiple of 256), computed with
/// ggml's reference quantize_row_q4_K_ref arithmetic on the dequantized
/// values. One launch; the result depends only on the input bytes.
void QuantizeQ8_0ToQ4K(const void* q8, void* q4k, std::size_t rows,
                       std::uint32_t cols, hipStream_t stream);
/// Two-bit codes of 32 draft-head weights: weight 16 h + 4 s + b is bits
/// 8 b + 2 s of words[h], so (word >> 2 s) & 0x03030303 holds the codes of
/// four consecutive weights, in the byte order of their Q8_1 inputs. Code c
/// stands for (c - 1.5) times the group's scale.
struct DraftSketchGroup {
  std::uint32_t words[2];
};

/// A two-bit sketch of Q4_K rows (cols a multiple of 256, at most 256
/// groups): per 32 weights one DraftSketchGroup and one byte e, the group's
/// scale being row_scales[row] * 2^(-e / 16).
void SketchQ4K(const void* q4k, void* codes, void* scales, void* row_scales,
               std::size_t rows, std::uint32_t cols, hipStream_t stream);

/// Draft logits of empty table slots (table[i] < 0) become -infinity.
void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream);

/// Number of IDs in each of the two selection buffers.
std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab);

/// The kMtpCandidates largest finite logits of `rows` (at most 262,144) draft
/// head rows with their tokens, in descending order, the lowest row first among
/// equal ones; fewer when fewer are finite. `out` is host memory the device
/// maps; scratch holds a word per 256 rows.
void SelectDraftCandidates(const float* logits, std::uint32_t* scratch,
                           MtpCandidateLogits* out, std::uint32_t rows,
                           const DraftIds& ids, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_HPP_
