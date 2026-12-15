#pragma once

// Device-side steering for kernels that consume a residual write. A kernel
// that owns whole rows folds the steering term of its write in place of a
// separate SteerKernel pass: it reduces the row's projection onto the
// direction with SteerRowScale, then adds scale * v[i] to each element as it
// consumes it. Include only from HIP translation units.

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/runtime/lora/steering_kernels.hpp"

namespace gufo::hip {

/// Threads per part that reduce one row's projection (SteerKernel's block).
inline constexpr unsigned kSteerThreads = 256;

/// Ends a row's projection: sums the kSteerThreads per-thread partials of
/// the calling part in SteerKernel's fixed shared-memory tree and returns
/// -coefficient * (y . v). Every thread of the block calls it (it holds block
/// barriers, the last one after the read, so `partial` may be reused).
__device__ inline float SteerTree(const SteeringTerm& term, float* partial,
                                  unsigned tx) {
  __syncthreads();
  for (unsigned half = kSteerThreads / 2; half > 0; half /= 2) {
    if (tx < half)
      partial[tx] += partial[tx + half];
    __syncthreads();
  }
  const float scale = -term.coefficient * partial[0];
  __syncthreads();
  return scale;
}

/// The scale that steers one row: -coefficient * (y . v) for ablation,
/// coefficient for addition. Thread `tx` of a kSteerThreads part sums
/// elements tx, tx + kSteerThreads, ... in order, and SteerTree adds the
/// partials (`partial`: the part's kSteerThreads floats of shared memory):
/// SteerKernel's order, so every consumer that steers a row this way gives
/// it the bits of the standalone kernel, whatever its own layout, and a
/// row's scale does not depend on the batch. Every thread of the block calls
/// it with the same term.
template<typename Load>
__device__ inline float SteerRowScale(Load load, const SteeringTerm& term,
                                      unsigned width, float* partial,
                                      unsigned tx = threadIdx.x) {
  if (!term.ablate)
    return term.coefficient;
  float sum = 0.0F;
  // Unrolled for memory-level parallelism; the FMA order is unchanged.
#pragma unroll 4
  for (unsigned i = tx; i < width; i += kSteerThreads)
    sum = fmaf(load(i), term.v[i], sum);
  partial[tx] = sum;
  return SteerTree(term, partial, tx);
}

/// One element of a steered row: y + scale * v[i], rounded once.
__device__ inline float SteerElement(float y, float scale,
                                     const SteeringTerm& term, unsigned i) {
  return fmaf(scale, term.v[i], y);
}

/// Steers a row a kSteerThreads block holds in registers, element
/// threadIdx.x + c * kSteerThreads in b[c] (lanes at or past `width` hold
/// anything and are left alone), with SteerRowScale's order and `partial`.
template<unsigned kHeld>
__device__ inline void SteerHeldRow(float (&b)[kHeld], const SteeringTerm& term,
                                    unsigned width, float* partial) {
  float scale = term.coefficient;
  if (term.ablate) {
    float sum = 0.0F;
#pragma unroll
    for (unsigned c = 0; c < kHeld; ++c) {
      const unsigned i = threadIdx.x + c * kSteerThreads;
      if (i < width)
        sum = fmaf(b[c], term.v[i], sum);
    }
    partial[threadIdx.x] = sum;
    scale = SteerTree(term, partial, threadIdx.x);
  }
#pragma unroll
  for (unsigned c = 0; c < kHeld; ++c) {
    const unsigned i = threadIdx.x + c * kSteerThreads;
    if (i < width)
      b[c] = SteerElement(b[c], scale, term, i);
  }
}

}  // namespace gufo::hip
