// Which rows of the drafts' sign copy read their second part: device code
// shared by the kernels of one row (nemochonk_draft_head.hip) and of several
// (nemochonk_mega_batch.hip), which must keep the same ones.
#pragma once

#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"

namespace gufo::models::nemochonk::hipk {

/// Entry v of the table of input group `c`: the sum of its four inputs times
/// their columns' spreads, those of clear bits subtracted.
__device__ __forceinline__ float SignEntry(const float* __restrict__ x, int4 c,
                                           float4 spread, int v) {
  const float a = x[c.x] * spread.x, b = x[c.y] * spread.y;
  const float d = x[c.z] * spread.z, e = x[c.w] * spread.w;
  float t = (v & 1) ? a : -a;
  t += (v & 2) ? b : -b;
  t += (v & 4) ? d : -d;
  t += (v & 8) ? e : -e;
  return t;
}

/// The score a slot of the chunk needs to be kept, from the lead's scores v0
/// and v1 of the thread's two slots (0 for a slot past the matrix). Called by
/// a whole block of kSignChunk / 2 threads; `sums` is LDS, free again after
/// the block's next barrier.
__device__ __forceinline__ float SignThreshold(
    float v0, float v1, float (&sums)[2][kSignChunk / 64]) {
  static_assert(kSignChunk / 64 == 32);
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const auto wave_sum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off /= 2)
      v += __shfl_xor(v, off, 32);
    return v;
  };
  const float a = wave_sum(v0 + v1), b = wave_sum(v0 * v0 + v1 * v1);
  if (lane == 0) {
    sums[0][wave] = a;
    sums[1][wave] = b;
  }
  __syncthreads();
  const float mean = wave_sum(sums[0][lane]) / kSignChunk;
  const float square = wave_sum(sums[1][lane]) / kSignChunk;
  return mean + kSignKeep * sqrtf(fmaxf(square - mean * mean, 0.0f));
}

}  // namespace gufo::models::nemochonk::hipk
