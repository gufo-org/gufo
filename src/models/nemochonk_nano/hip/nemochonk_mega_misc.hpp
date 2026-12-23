// Decode and verification kernels that merge chains of small dependent
// launches on the MQA, dense-FFN, head and MTP paths. Each one computes the
// values the kernels it replaces compute, in their order, so every output is
// bit-identical to theirs.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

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

/// One session's rows [row0, ...) of an MqaProjEpilogueLanes launch.
struct MqaCacheLane {
  __half* k_cache{};
  __half* v_cache{};
  __half* idx_cache{};
  int pos0{0};
  int row0{0};
};
inline constexpr int kMqaMaxLanes = 16;
struct MqaCacheLanes {
  int n{0};
  MqaCacheLane lane[kMqaMaxLanes]{};
};

/// MqaProjEpilogue of a batch in one launch: row t's key, value and
/// indexer key go to the caches of its lane (the last lane with row0 <= t)
/// at the lane's pos0 + t - row0; xq (when not null) for every row.
void MqaProjEpilogueLanes(hipStream_t s, const float* proj, int ld_proj,
                          int k_off, int v_off, int idx_off,
                          const MqaCacheLanes& lanes, int rows,
                          const float* k_norm, const float* k_norm_b,
                          const float* xa, int ldxa, const float* q_norm,
                          const float* q_norm_b, float* xq, float eps);

/// RmsNorm / EmbedQ8 for rows of 3,072 values (the row in registers, every
/// load in flight at once): the same values. False (launching nothing) for
/// other widths.
bool RmsNormRows(hipStream_t s, const float* x, int ldx, const float* w,
                 float* out, int ldo, int dim, int rows, float eps,
                 bool out_f16);
bool EmbedRows(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
               int ldq, const std::int32_t* ids, int rows, float* streams,
               int copies);
bool EmbedRowsQ6(hipStream_t s, const std::uint8_t* ql, const std::uint8_t* qh,
                 const std::int8_t* scales, const __half* d, int k, int ld_ql,
                 const std::int32_t* ids, int rows, float* streams, int copies);

/// The MTP layer's input rows: EmbedQ8 of `ids` (one copy, to emb), then
/// RmsNorm of it with enorm to hid[t][0, k) and of h[t] with hnorm to
/// hid[t][k, 2 k), in one launch (k == 3072). Null `ids`: row t embeds
/// token args.id[t] (at most MtpIds::kMax rows), which travels with the
/// launch.
struct MtpIds {
  static constexpr int kMax = 16;
  std::int32_t id[kMax]{};
};
void MtpInput(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
              int ldq, const std::int32_t* ids, int rows, float* emb,
              const float* h, const float* enorm, const float* hnorm,
              float* hid, int ld_hid, float eps, const MtpIds& args = {});
void MtpInputQ6(hipStream_t s, const std::uint8_t* ql, const std::uint8_t* qh,
                const std::int8_t* scales, const __half* d, int k, int ld_ql,
                const std::int32_t* ids, int rows, float* emb, const float* h,
                const float* enorm, const float* hnorm, float* hid, int ld_hid,
                float eps, const MtpIds& args = {});

/// res = mx + upd (whole rows of ld), RmsNorm(res, w0) to out0 and
/// RmsNorm(mx, w1) to out1, in one launch (rows of 3,072 values).
/// (Without w1 only the first norm.)
void MtpResidualNorm(hipStream_t s, const float* mx, const float* upd,
                     float* res, int ld, int rows, const float* w0, float* out0,
                     const float* w1, float* out1, int ldo, float eps);

/// res += upd (whole rows of ld), then RmsNorm of the last row with w to out
/// when out is not null (of every row t to out[t][3072] with `every_row`),
/// in one launch. With `upd_add` the update is upd + upd_add.
void MtpOutput(hipStream_t s, float* res, const float* upd, int ld, int rows,
               const float* w, float* out, float eps, bool every_row = false,
               const float* upd_add = nullptr);

/// ArgmaxRows without the probability for rows of 262,144 values (ld a
/// multiple of 4, x 16-byte aligned, at most 16 rows): the same ids, and
/// with `value` each row's x[id]. False (launching nothing) otherwise.
bool ArgmaxFast(hipStream_t s, const float* x, int ld, int n, int rows,
                std::int32_t* out, float* value = nullptr);

/// TopK for rows of at most 4,096 keys (pos0 + rows <= 4096, k == 2048):
/// the same ids and counts in one radix-select pass over the row in
/// registers and one prefix sum. Returns false (launching nothing) outside
/// that range.
bool TopKSmall(hipStream_t s, const float* score, int ld, int pos0, int rows,
               int k, std::int32_t* sel, std::int32_t* count);

/// One lane of TopKSmallLanes: its score rows (ld, at pos0) and its batch
/// rows [row0, row0 + rows) of sel / count.
struct TopKLane {
  const float* score{};
  int ld{0};
  int pos0{0};
  int row0{0};
  int rows{0};
};
struct TopKLanes {
  static constexpr int kMax = 16;
  int n{0};
  TopKLane lane[kMax]{};
};
/// TopKSmall of every lane in its range (pos0 + rows <= 4096, k == 2048)
/// in one launch: the same ids and counts. Returns the mask of the lanes it
/// selected for (bit l: lane l).
unsigned TopKSmallLanes(hipStream_t s, const TopKLanes& lanes, int k,
                        std::int32_t* sel, std::int32_t* count);

/// Attention's online softmax over 32 splits of at most 64 keys a token (at
/// most 2,048 keys: sparse selections, or dense rows up to position 2,047) in
/// one launch: 512-thread split blocks load their keys and values at once and
/// spread the dots, softmax and value sums over all their threads; each token's
/// combine blocks wait for its splits on a device counter (left at zero by
/// every launch, unless a wait gave up: ResetAttentionCounters). `part` is
/// scratch ([32][rows][16][258]). Returns false (launching nothing) outside
/// that range.
bool AttentionSplitCombine(hipStream_t s, const float* q, int ldq,
                           const __half* k_cache, const __half* v_cache,
                           int pos0, int rows, const std::int32_t* sel,
                           const std::int32_t* count, int sel_ld, float* out,
                           int ldo, float* part, int tree_mode,
                           const WaitBound& waits);

/// One session's rows [row0, row0 + rows) of an AttentionLanes launch: its
/// caches, position and (sparse) selections at the batch rows' sel/count.
struct AttnLane {
  const __half* k_cache{};
  const __half* v_cache{};
  int pos0{0};
  int row0{0};
  int rows{0};
  bool sparse{false};
};
inline constexpr int kAttnMaxLanes = 16;
struct AttnLanes {
  int n{0};
  AttnLane lane[kAttnMaxLanes]{};
};

/// AttentionSplitCombine of every lane in one launch (all lanes' splits
/// first, then the combine blocks): each lane's values are the ones its own
/// AttentionSplitCombine computes. False (launching nothing) unless every
/// lane is in that kernel's range and the rows total at most 16.
bool AttentionSplitCombineLanes(hipStream_t s, const float* q, int ldq,
                                const AttnLanes& lanes, const std::int32_t* sel,
                                const std::int32_t* count, int sel_ld,
                                float* out, int ldo, float* part,
                                const WaitBound& waits);

/// Zeroes the counters of the two launches above (after a wait gave up).
void ResetAttentionCounters(hipStream_t s);

}  // namespace gufo::models::nemochonk::hipk
