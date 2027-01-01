// MTP draft shortlist rescoring and pick kernels: after ScreenDraftShortlist
// ranks the vocabulary via ScreenMatrix, GatherGemvQ8* rescores the best
// kShortlist rows exactly in Q8 and ShortlistPick* selects the draft.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// The energy of each of `src`'s k columns, over every 16th row, and the sum
/// of its values there (unless null).
void ColumnEnergy(hipStream_t s, const Q8Matrix& src, float* energy,
                  float* sum = nullptr);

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
