// Speculative decoding's per-step glue (accept, drafting, predictions):
// small kernels that replace copy launches and host round trips.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// values[r] = x[r * ld + clamp(ids[r], 0, n - 1)] for r < rows (at most
/// 16), one launch; ids and values may be pinned host memory.
void PickedValues(hipStream_t s, const float* x, int ld, int n,
                  const std::int32_t* ids, int rows, float* values);

/// TopRow followed by MapIds for a draft's shortlist (n <= 2048, k <= 8):
/// the k largest of x, best first (larger value, then lower position; NaN
/// never picked), their ids through `table` to ids and values to vals (past
/// the values there are: id 0x7FFFFFFF, -inf). The same results in one
/// one-wave launch. False (launching nothing) for other shapes. Of `rows`
/// rows of x and table, n apart, in one launch, a wave each, to rows of ids
/// and vals ld_out apart.
bool TopRowMapSmall(hipStream_t s, const float* x, int n, int k,
                    const std::int32_t* table, std::int32_t* ids, float* vals,
                    int rows = 1, int ld_out = 0);

}  // namespace gufo::models::nemochonk::hipk
