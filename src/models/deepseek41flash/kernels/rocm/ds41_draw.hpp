// The seeded noise of a draw (ds41_v41_draws), shared by the target's
// selection and the drafter's proposals.
#ifndef DS41_DRAW_HPP_
#define DS41_DRAW_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

/* temperature * g, with g the standard Gumbel value of `token` under `key`:
 * -log(-log(1 - u)), u the token's hash (SplitMix64's finalizer) over 2^64,
 * so that the largest values, from the smallest u, keep their resolution.
 * 0 at temperature 0. */
__device__ __forceinline__ float ds41_gumbel_noise(float temperature,
                                                   uint64_t key,
                                                   uint32_t token) {
#pragma clang fp reassociate(off) contract(off)
  if (!(temperature > 0.0f))
    return 0.0f;
  uint64_t z = key + ((uint64_t)token + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  const float u = fminf(fmaxf((float)z, 1.0f) * 0x1p-64f, 1.0f - 0x1p-24f);
  const float e = u < 0x1p-10f ? u * (1.0f + u * (0.5f + u * (1.0f / 3.0f)))
                               : -logf(1.0f - u);
  return -temperature * logf(e);
}

__device__ __forceinline__ float ds41_draw_noise(const ds41_v41_draws& draws,
                                                 uint32_t row, uint32_t token) {
  return ds41_gumbel_noise(draws.temperature[row], draws.key[row], token);
}

#endif  // DS41_DRAW_HPP_
