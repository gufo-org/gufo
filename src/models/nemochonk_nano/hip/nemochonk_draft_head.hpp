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
/// the most energy. Half of them rank the head's argmax in the shortlist as
/// all 3,072 do (99.8% of the inputs at 12 of 2,048 rows, 99.9% at 16).
inline constexpr int kSignDims = 1536;

/// Signs of the kept columns of a Q8 matrix, word-major (bits[w][n]: bit i
/// of word w of row r is weight dims[32 w + i] of r, set when it is >= 0),
/// and each row's mean absolute kept weight.
struct SignMatrix {
  const std::uint32_t* bits{nullptr};  // [kSignDims / 32][n]
  const float* scale{nullptr};         // [n]
  const std::int32_t* dims{nullptr};   // [kSignDims], ascending
  int n{0};
};

/// The energy of each of `src`'s k columns, over every 16th row.
void ColumnEnergy(hipStream_t s, const Q8Matrix& src, float* energy);

/// The sign copy of `src`'s columns `dims` into bits and scale.
void BuildSignMatrix(hipStream_t s, const Q8Matrix& src,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale);

/// Chunks of SignScoresChunkTop over n rows (2048 each).
int ChunkCount(int n);

/// score[r] = scale[r] * sum_i (bit i of r ? x[dims[i]] : -x[dims[i]]), and
/// the `k` best rows of each chunk (larger score, then lower row), best
/// first: ids[chunk][k], ChunkCount(n) * k in all. x is one full input row.
void SignScoresChunkTop(hipStream_t s, const SignMatrix& w, const float* x,
                        int k, std::int32_t* ids);

/// y[j] = row rows[j] of the Q8 matrix dotted with x, for j < m.
void GatherGemvQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y);

/// GatherGemvQ8 for each of `lanes` lanes: lane l's m rows rows[l m ..]
/// against x + l ldx, to y[l m ..].
void GatherGemvQ8Lanes(hipStream_t s, const Q8Matrix& w,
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
