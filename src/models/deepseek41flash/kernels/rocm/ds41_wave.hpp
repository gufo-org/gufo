#ifndef DS41_WAVE_HPP_
#define DS41_WAVE_HPP_

/* Lane exchanges within a wave of 32. */

#include <hip/hip_runtime.h>

#include <cmath>

/* What __shfl_xor(v, offset) returns, for the offsets of a reduction: the value
 * of lane i ^ offset, 0 from an inactive one. On RDNA 3.5 a DPP move or
 * v_permlanex16, not a round trip through the LDS (ds_bpermute). */
__device__ __forceinline__ int ds41_xor_lane(int v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}
__device__ __forceinline__ unsigned ds41_xor_lane(unsigned v, int offset) {
  return static_cast<unsigned>(ds41_xor_lane(static_cast<int>(v), offset));
}
__device__ __forceinline__ float ds41_xor_lane(float v, int offset) {
  return __builtin_bit_cast(float,
                            ds41_xor_lane(__builtin_bit_cast(int, v), offset));
}

/* The wave's sum and its largest value, in every lane, by halves: offsets 16 to
 * 1. A loop over other steps unrolls, or its offset is a branch at run time. */
__device__ __forceinline__ float ds41_wave_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += ds41_xor_lane(v, o);
  return v;
}
__device__ __forceinline__ float ds41_wave_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, ds41_xor_lane(v, o));
  return v;
}

#endif  // DS41_WAVE_HPP_
