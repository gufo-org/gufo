// NemoChonk prefill GEMMs on F16 WMMA (gfx11 v_wmma_f32_16x16x16_f16).
//
// Arithmetic contract, identical for every tile shape and launch:
//   * Weights enter the WMMA as their exact integer values (Q8_0 int8, MXFP4
//     kvalues -12..12) in F16; the per-32-value block scale is applied in F32:
//       tmp = WMMA(x[k0..k0+16), q) ; tmp = WMMA(x[k0+16..k0+32), q, tmp)
//       acc = fma(scale, tmp, acc)            (8 lanes' worth per fragment)
//     over the 32-value blocks in ascending k, starting from acc = 0.
//   * Activations are F16: kF16 rounds each F32 value once (|x| must stay
//     below 65504; the engine feeds normed activations and relu2 outputs
//     <= 256); kF16x2 splits x = hi + lo (hi = f16(x), lo = f16(x - hi)) and
//     issues hi, lo for each half block into the same tmp (near-F32 inputs).
//   * Each output element depends only on its token row, its weight row and
//     k: no split-K, no atomics, no cross-row reductions. Token tile sizes,
//     a token's place in its tile or bucket, padding and the number of rows
//     per call therefore never change a value (bit-identical for 1..N rows).
//
// Results differ from the F32 decode GEMV (GemvQ8 / MoeUp / MoeDown) by the
// activation rounding and the WMMA's internal F32 accumulation order.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

enum class ActPrecision : int {
  kF16 = 0,    // one F16 rounding of every activation
  kF16x2 = 1,  // F16 hi + F16 lo, two WMMAs per fragment
  // kF16, and the MoE GEMMs fold each MXFP4 block's E8M0 scale into its F16
  // weights (kvalue * 2^(e - kFoldBias), exact for e in [kFoldMinE,
  // kFoldMaxE], see Mxfp4ScaleRange) and sum K in F32 over fixed chunks of
  // 64 (one 4-WMMA chain each) instead of a scaled FMA per 32-block. Other
  // values than kF16; the dense GEMMs and attention run as kF16.
  kF16Fold = 2,
};

/// The fold mode's weight exponent bias and the E8M0 range it is exact for:
/// every nonzero kvalue {1, ..., 12} * 2^(e - 119) stays a normal F16.
inline constexpr int kFoldBias = 119;
inline constexpr int kFoldMinE = 105;  // 1 * 2^-14
inline constexpr int kFoldMaxE = 131;  // 12 * 2^12 = 49152

/// The fold biases each row on its own: kFoldBias while its first chunk's
/// two blocks are in [kFoldMinE, kFoldMaxE], else a power of two centred on
/// them (undone exactly in F32 in the epilogue); exact while every nonzero
/// block of the row stays within the shifted window (fold_excess == 0).
struct E8m0Range {
  int lo{255}, hi{0};          // over blocks with a nonzero weight
  int lo_all{255}, hi_all{0};  // over all blocks
  // Largest distance of a nonzero block's exponent outside its row's window.
  int fold_excess{0};
  /// The fold is exact (every weight an exact F16 after its row's bias).
  [[nodiscard]] bool FoldExact() const { return fold_excess <= 0; }
};

/// The E8M0 exponent range of all `experts` experts of w (synchronous; for
/// load time). Blocks whose 32 weights are all +-0 are exact at any scale
/// and only enter lo_all / hi_all.
[[nodiscard]] E8m0Range Mxfp4ScaleRange(hipStream_t s, const Mxfp4Experts& w,
                                        int experts);

/// Row stride (floats) for prefill activations with k columns: k, plus 64
/// floats (256 bytes) when k is a multiple of 256. A GemmQ8 tile reads 128
/// rows of x at the same K offset; with a packed power-of-two-ish row stride
/// they share a few cache sets and DRAM channels (measured at 2048 rows:
/// k 4096 20 -> 33 TF/s, k 12288 19 -> 26, k 1536 24 -> 29). Like
/// Q8RowStride for the weights.
[[nodiscard]] constexpr int ActStride(int k) {
  return k % 256 == 0 ? k + 64 : k;
}

/// Writes w.d in the order of Q8Matrix::dc to `dc` (n k / 32 values, k a
/// multiple of 64).
void ChunkQ8Scales(hipStream_t s, const Q8Matrix& w, __half* dc);

/// y[t*ldy + r] = epilogue(sum_k W[r][k] x[t*ldx + k]) for r < w.n, t < rows
/// (any rows >= 1). w.k must be a multiple of 64; x rows 16-byte aligned
/// (ldx a multiple of 4). Epilogues as GemvQ8.
void GemmQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep,
            ActPrecision p = ActPrecision::kF16);
/// The GDP input projection with GdpConv fused (kF16, prompt passes):
/// proj = W x as GemmQ8 (ld ldp) for the columns >= channels, and for the
/// conv channels only the raw values the history and tile boundaries need
/// (other conv-channel columns of proj are left unwritten); conv_out
/// [rows][channels] = GdpConv(proj, hist, conv_w) except that the q/k L2
/// norm (channels below norm_channels, rows of 128) sums its squares in a
/// fixed order of its own (any rows, tile or pass); hist [3][channels] is
/// moved on. channels and norm_channels multiples of 256. A non-null `cap`
/// with n > 0 also writes, as GdpConvCapture (nemochonk_kernels.hpp) after
/// the plain GEMM, the history after each capture row (pass rows,
/// ascending) to its dst [3][channels].
void GemmQ8GdpConv(hipStream_t s, const Q8Matrix& w, const float* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap = nullptr);
/// The same on F16 activations (rounded once from the F32 ones, rows of ldx
/// halves): the same values as the F32 call.
void GemmQ8GdpConv(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap = nullptr);

/// kF16 GemmQ8 on F16 activations (x already rounded to F16 once, rows
/// 8-byte aligned, ldx a multiple of 4): the same values as the F32 call.
void GemmQ8(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
            float* y, int ldy, int rows, Epilogue ep);

/// kF16 GemmQ8, kStore, with F16 outputs: y[t*ldy + r] is the F32 call's
/// value rounded to F16 once (rows of ldy halves). For a GEMM whose only
/// consumer rounds its input to F16 (latent_down into MoeUpGemm).
void GemmQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx,
            _Float16* y, int ldy, int rows);

/// kF16 GemmQ8 from F16 x to F16 y, kStore or kRelu2: y[t*ldy + r] is the
/// F32 call's value rounded to F16 once. For a GEMM whose only consumer
/// rounds its input to F16 (up_shexp / dense_up into the down GEMM).
void GemmQ8(hipStream_t s, const Q8Matrix& w, const _Float16* x, int ldx,
            _Float16* y, int ldy, int rows, Epilogue ep);

/// Q6_K prefill scale-fold constants: multiplying (d * scale) by kQ6FoldScale
/// (exact power of two, 2^8) before F16 conversion keeps every nonzero
/// sub-block in [kQ6FoldMinScale, kQ6FoldMaxScale] a normal F16 (with
/// |q * ds| <= 32 * 2047 = 65504) and undoes the power of two exactly in F32
/// before the epilogue.
inline constexpr float kQ6FoldScale = 256.0f;
inline constexpr float kQ6FoldInv = 1.0f / 256.0f;
inline constexpr float kQ6FoldMinScale = 6.103515625e-5f / 256.0f;  // 2^-22
inline constexpr float kQ6FoldMaxScale = 2047.0f / 256.0f;

/// True when every superblock d of `w` is finite and every nonzero 16-element
/// sub-block scale satisfies |d * scale| in [kQ6FoldMinScale, kQ6FoldMaxScale]
/// (synchronous; for load time).
[[nodiscard]] bool Q6ScaleFoldExact(hipStream_t s, const Q6Matrix& w);

/// Q6_K counterparts of GemmQ8 / GemmQ8GdpConv (w.k a multiple of 256).
void GemmQ6(hipStream_t s, const Q6Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep,
            ActPrecision p = ActPrecision::kF16);
void GemmQ6(hipStream_t s, const Q6Matrix& w, const _Float16* x, int ldx,
            float* y, int ldy, int rows, Epilogue ep);
void GemmQ6(hipStream_t s, const Q6Matrix& w, const float* x, int ldx,
            _Float16* y, int ldy, int rows);
void GemmQ6(hipStream_t s, const Q6Matrix& w, const _Float16* x, int ldx,
            _Float16* y, int ldy, int rows, Epilogue ep);
void GemmQ6GdpConv(hipStream_t s, const Q6Matrix& w, const float* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap = nullptr);
void GemmQ6GdpConv(hipStream_t s, const Q6Matrix& w, const _Float16* x, int ldx,
                   float* proj, int ldp, const float* conv_w, float* hist,
                   float* conv_out, int channels, int norm_channels, int rows,
                   const RowCaptures* cap = nullptr);

/// Tokens per MoE grouping pass: MoeUpGemm / MoeDownGemm calls of up to
/// this many tokens read each expert's weights once.
inline constexpr int kMoePassTokens = 32768;

/// Device scratch for MoeUpGemm / MoeDownGemm. Any rows: up to kMoePassTokens
/// tokens are grouped and streamed in one pass (each expert's weights are read
/// once per call); larger calls run in passes of 2048, which changes no value.
[[nodiscard]] std::size_t MoeGemmScratchBytes();

/// relu2(W_up[ids[t][j]] latent[t]) for the 10 slots: latent [rows][up.k],
/// ids [rows][10]. The (token, slot) pairs are grouped per expert on the
/// device (stable counting sort) and each expert's bucket is tiled.
/// h is the buffer of [rows][10][up.n] F32 that MoeDownGemm reads with the
/// same ids, rows and precision. kF16x2: h[t][j][..] in F32. kF16: an
/// intermediate layout (per pass of kMoePassTokens tokens, the F16 values down
/// rounds h to, in bucket order), not to be read by anything else.
void MoeUpGemm(hipStream_t s, const Mxfp4Experts& up, const float* latent,
               const std::int32_t* ids, float* h, int rows, void* scratch,
               ActPrecision p = ActPrecision::kF16);

/// MoeUpGemm on an F16 latent (each value the F32 latent rounded once, rows
/// of up.k halves): the same h as the F32 call, kF16 / kF16Fold only.
void MoeUpGemm(hipStream_t s, const Mxfp4Experts& up, const _Float16* latent,
               const std::int32_t* ids, float* h, int rows, void* scratch,
               ActPrecision p = ActPrecision::kF16);

/// yslot[t][j][0..down.n) = W_down[ids[t][j]] h[t][j]; then out[t] =
/// sum_j w[t][j] yslot[t][j] in slot order (exactly MoeDown's combine).
/// Follows the MoeUpGemm that wrote h, with the same ids, rows and scratch
/// (unchanged in between); p may differ only within kF16 / kF16Fold. A
/// one-pass call (rows <= kMoePassTokens) at kF16 / kF16Fold reuses that
/// call's grouping from the scratch.
void MoeDownGemm(hipStream_t s, const Mxfp4Experts& down, const float* h,
                 const std::int32_t* ids, const float* weights, float* yslot,
                 float* out, int rows, void* scratch,
                 ActPrecision p = ActPrecision::kF16);

/// MoeDown's slot-order combine alone: out[t][m] = w[t][0] y[t][0][m] +
/// ... + w[t][9] y[t][9][m] over rows of 768.
void MoeCombine(hipStream_t s, const float* yslot, const float* weights,
                float* out, int rows);

/// Attention with Attention()'s semantics (16 query heads of 256 over one
/// F16 K/V head, NoPE, scale 1/16; with `sel` non-null token t attends to
/// keys sel[t][0..count[t]) in ascending order, else to keys 0..pos0 + t) on
/// WMMA. sel_ld is a multiple of 64: whole blocks of a list are read. Online
/// softmax over blocks of 64 consecutive entries of the token's key list (keys
/// at absolute positions 64 b.. when dense) in a fixed order; Q and P enter as
/// F16 (kF16: rounded once, as llama.cpp) or F16 hi + lo (kF16x2; lo scaled by
/// 2^11 into its own accumulator) against the exact F16 K and V. A row's output
/// depends only on its query, its key list and the cache: bit-identical
/// whatever rows share the launch (not bit-equal to Attention()). q rows of
/// stride ldq (16-byte aligned), out [rows][16 * 256].
void AttentionPrefill(hipStream_t s, const float* q, int ldq,
                      const __half* k_cache, const __half* v_cache, int pos0,
                      int rows, const std::int32_t* sel,
                      const std::int32_t* count, int sel_ld, float* out,
                      ActPrecision p = ActPrecision::kF16x2, int ldo = 4096);

}  // namespace gufo::models::nemochonk::hipk
