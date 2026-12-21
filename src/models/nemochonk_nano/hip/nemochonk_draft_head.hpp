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

/// Signs of every weight of a Q8 matrix, word-major (bits[w][n]: bit i of
/// word w of row r is weight 32 w + i of r, set when it is >= 0), and each
/// row's mean absolute weight.
struct SignMatrix {
  const std::uint32_t* bits{nullptr};  // [k / 32][n]
  const float* scale{nullptr};         // [n]
  int n{0};
  int k{0};
};

/// The sign copy of `src` (its n and k) into bits and scale.
void BuildSignMatrix(hipStream_t s, const Q8Matrix& src, std::uint32_t* bits,
                     float* scale);

/// score[r] = scale[r] * sum_i (bit ? x[i] : -x[i]) for every row (k 3072).
void SignScores(hipStream_t s, const SignMatrix& w, const float* x,
                float* score);

/// Chunks of ChunkTop over n scores (2048 each).
int ChunkCount(int n);
/// The `k` best scores of each chunk (larger, then lower index), best
/// first: ids[chunk][k], ChunkCount(n) * k in all.
void ChunkTop(hipStream_t s, const float* score, int n, int k,
              std::int32_t* ids);

/// Fused SignScores + ChunkTop (k 3072): keeps scores in registers and
/// builds the 48 KiB sign LUT once per persistent block.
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
