// The MTP drafts' shortlist head: a 1-bit copy of the output head ranks the
// whole vocabulary, and the Q8 head rescores the best kShortlist rows. Only
// drafts read it; verification always uses the full Q8 head, so it changes
// which tokens are proposed, never the output. Every reduction has a fixed
// order: the same hidden state gives the same shortlist and pick.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Input dimensions the sign copy keeps: the ones whose weight columns have
/// the most energy. With 16 rows a chunk the shortlist holds the head's argmax
/// for 99.7% of 1,520 drafts of chat replies (1,280 columns: 98.5%, 1,024:
/// 97.3%).
inline constexpr int kSignDims = 1536;

/// Rows of a chunk of SignScoresChunkTop.
inline constexpr int kSignChunk = 2048;

/// The matrix row in slot `slot` of the sign copy of n rows. A chunk's slots
/// hold rows a chunk count apart, so the best k of every chunk are close to
/// the best of all rows. Likely tokens have neighbouring ids: chunks of
/// consecutive rows lost the argmax of 2.1% of those drafts, not 0.3%.
__host__ __device__ constexpr int SignRow(int slot, int n) {
  const int chunks = n / kSignChunk;
  return n % kSignChunk != 0 ? slot
                             : slot % kSignChunk * chunks + slot / kSignChunk;
}

/// Signs of the kept columns of a Q8 matrix, word-major (bits[w][n]: bit i
/// of word w of slot s is weight dims[32 w + i] of row SignRow(s, n), set
/// when it is >= 0), and each slot's mean absolute kept weight.
struct SignMatrix {
  const std::uint32_t* bits{nullptr};  // [kSignDims / 32][n slots]
  const float* scale{nullptr};         // [n slots]
  const std::int32_t* dims{nullptr};   // [kSignDims], ascending
  int n{0};
};

/// The energy of each of `src`'s k columns, over every 16th row, and the sum
/// of its values there (unless null).
void ColumnEnergy(hipStream_t s, const Q8Matrix& src, float* energy,
                  float* sum = nullptr);
void ColumnEnergy(hipStream_t s, const Q6Matrix& src, float* energy,
                  float* sum = nullptr);

/// The sign copy of `src`'s columns `dims` into bits and scale.
void BuildSignMatrix(hipStream_t s, const Q8Matrix& src,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale);
void BuildSignMatrix(hipStream_t s, const Q6Matrix& src,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale);

/// Chunks of SignScoresChunkTop over n rows (kSignChunk each).
int ChunkCount(int n);

/// score[s] = scale[s] * sum_i (bit i of s ? x[dims[i]] : -x[dims[i]]), and
/// the rows of the `k` best slots of each chunk (larger score, then lower
/// slot), best first: ids[chunk][k], ChunkCount(n) * k in all. x is one full
/// input row.
void SignScoresChunkTop(hipStream_t s, const SignMatrix& w, const float* x,
                        int k, std::int32_t* ids);

/// y[j] = row rows[j] of the Q8 or Q6 matrix dotted with x, for j < m.
void GatherGemvQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y);
void GatherGemvQ6(hipStream_t s, const Q6Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y);

/// GatherGemv for each of `lanes` lanes: lane l's m rows rows[l m ..]
/// against x + l ldx, to y[l m ..].
void GatherGemvQ8Lanes(hipStream_t s, const Q8Matrix& w,
                       const std::int32_t* rows, int m, const float* x, int ldx,
                       int lanes, float* y);
void GatherGemvQ6Lanes(hipStream_t s, const Q6Matrix& w,
                       const std::int32_t* rows, int m, const float* x, int ldx,
                       int lanes, float* y);

/// The largest of logits[0..m) (lowest index on ties): ids of it to
/// `token`, and its softmax probability over the m values to `prob`.
void ShortlistPick(hipStream_t s, const float* logits, const std::int32_t* ids,
                   int m, std::int32_t* token, float* prob);
/// ShortlistPick of each of `lanes` lanes (logits and ids [lanes][m]) to
/// token[l] and prob[l].
void ShortlistPickLanes(hipStream_t s, const float* logits,
                        const std::int32_t* ids, int m, int lanes,
                        std::int32_t* token, float* prob);

/// idx[i] = table[idx[i]] for i < k.
void MapIds(hipStream_t s, const std::int32_t* table, std::int32_t* idx, int k);

}  // namespace gufo::models::nemochonk::hipk
