// Decode and verification kernels that merge chains of small dependent
// launches on the MQA, dense-FFN, head and MTP paths. Each one computes the
// values the kernels it replaces compute, in their order, so every output is
// bit-identical to theirs.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// The MQA projection's decode epilogue in one launch: the key and value rows
/// (proj columns k_off, v_off) to their caches as F16 (StoreF16Rows), the
/// LayerNorm of the indexer key (columns idx_off) to the index cache
/// (LayerNorm + StoreF16Rows), and, when xq is not null, the indexer query's
/// LayerNorm of xa to xq (LayerNorm), each in the separate kernels'
/// arithmetic.
void MqaProjEpilogue(hipStream_t s, const float* proj, int ld_proj, int k_off,
                     int v_off, int idx_off, __half* k_cache, __half* v_cache,
                     __half* idx_cache, int pos0, int rows, const float* k_norm,
                     const float* k_norm_b, const float* xa, int ldxa,
                     const float* q_norm, const float* q_norm_b, float* xq,
                     float eps);

/// RmsNorm / EmbedQ8 for rows of 3,072 values (the row in registers, every
/// load in flight at once): the same values. False (launching nothing) for
/// other widths.
bool RmsNormRows(hipStream_t s, const float* x, int ldx, const float* w,
                 float* out, int ldo, int dim, int rows, float eps,
                 bool out_f16);
bool EmbedRows(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
               int ldq, const std::int32_t* ids, int rows, float* streams,
               int copies);

/// The MTP layer's input rows: EmbedQ8 of `ids` (one copy, to emb), then
/// RmsNorm of it with enorm to hid[t][0, k) and of h[t] with hnorm to
/// hid[t][k, 2 k), in one launch (k == 3072).
void MtpInput(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
              int ldq, const std::int32_t* ids, int rows, float* emb,
              const float* h, const float* enorm, const float* hnorm,
              float* hid, int ld_hid, float eps);

/// res = mx + upd (whole rows of ld), RmsNorm(res, w0) to out0 and
/// RmsNorm(mx, w1) to out1, in one launch (rows of 3,072 values).
void MtpResidualNorm(hipStream_t s, const float* mx, const float* upd,
                     float* res, int ld, int rows, const float* w0, float* out0,
                     const float* w1, float* out1, int ldo, float eps);

/// res += upd (whole rows of ld), then RmsNorm of the last row with w to out
/// when out is not null, in one launch.
void MtpOutput(hipStream_t s, float* res, const float* upd, int ld, int rows,
               const float* w, float* out, float eps);

/// ArgmaxRows without the probability for rows of 262,144 values (ld a
/// multiple of 4, x 16-byte aligned, at most 16 rows): the same ids. False
/// (launching nothing) otherwise.
bool ArgmaxFast(hipStream_t s, const float* x, int ld, int n, int rows,
                std::int32_t* out);

/// TopK for rows of at most 4,096 keys (pos0 + rows <= 4096, k == 2048):
/// the same ids and counts in one radix-select pass over the row in
/// registers and one prefix sum. Returns false (launching nothing) outside
/// that range.
bool TopKSmall(hipStream_t s, const float* score, int ld, int pos0, int rows,
               int k, std::int32_t* sel, std::int32_t* count);

/// AttentionSplitKernel + AttentionCombineKernel at 32 splits of at most 64
/// keys a token (at most 2,048 keys: sparse selections, or dense rows up to
/// position 2,047) in one launch: 512-thread split blocks load their keys and
/// values at once and spread the dots, softmax and value sums over all their
/// threads; each token's combine blocks wait for its splits on a device
/// counter (left at zero by every launch). `part` is the split kernel's
/// scratch. Returns false (launching nothing) outside that range.
bool AttentionSplitCombine(hipStream_t s, const float* q, int ldq,
                           const __half* k_cache, const __half* v_cache,
                           int pos0, int rows, const std::int32_t* sel,
                           const std::int32_t* count, int sel_ld, float* out,
                           int ldo, float* part, int tree_mode);

}  // namespace gufo::models::nemochonk::hipk
