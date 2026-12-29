#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_PANEL_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_PANEL_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

// The FP32 product shared by the VisualVAE's projections and convolutions. A
// wave holds sixteen rows in scalar registers and four of 128 columns in each
// lane, so that two multiply-adds issue at once.
namespace gufo::minimax_h3::video_vae_ops {

constexpr std::uint32_t kRowGroup = 16;
constexpr std::uint32_t kColumnGroup = 128;

using Float4 = __attribute__((ext_vector_type(4))) float;
using Float8 = __attribute__((ext_vector_type(8))) float;
using Global = const __attribute__((address_space(1))) char*;
using GlobalFloat4 = const __attribute__((address_space(1))) Float4*;
using ConstantFloat8 = const __attribute__((address_space(4))) Float8*;

__device__ __forceinline__ Float4 Load4(const float* source) {
  return *reinterpret_cast<const Float4*>(source);
}

__device__ __forceinline__ void ScheduleBarrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// Keeps a per-lane address offset in its register across the loop.
__device__ __forceinline__ void OpaqueVector([[maybe_unused]] unsigned& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+v"(value));
#endif
}

// sums[s] += scalars(i)[s] * vectors(i) over a number of terms divisible by
// four. Each of four operand slots is refilled right after its last use, so
// three terms load while one multiplies, and no operand is copied; the
// scheduling barriers keep that order.
template<typename LoadScalars, typename LoadVector>
__device__ __forceinline__ void Accumulate(Float4 (&sums)[kRowGroup],
                                           unsigned terms,
                                           LoadScalars load_scalars,
                                           LoadVector load_vector) {
  constexpr unsigned kSlots = 4;
  Float8 scalars[kSlots][2];
  Float4 vectors[kSlots];
  const auto load = [&](unsigned slot) {
    ScheduleBarrier();
    load_scalars(scalars[slot]);
    vectors[slot] = load_vector();
    ScheduleBarrier();
  };
  const auto multiply = [&](unsigned slot) {
#pragma unroll
    for (unsigned s = 0; s < kRowGroup; ++s)
#pragma unroll
      for (unsigned c = 0; c < 4; ++c)
        sums[s][c] =
            fmaf(scalars[slot][s / 8][s % 8], vectors[slot][c], sums[s][c]);
  };
#pragma unroll
  for (unsigned slot = 0; slot < kSlots; ++slot)
    load(slot);
#pragma unroll 1
  for (unsigned left = terms / kSlots; left > 1; --left) {
#pragma unroll
    for (unsigned slot = 0; slot < kSlots; ++slot) {
      multiply(slot);
      load(slot);
    }
  }
#pragma unroll
  for (unsigned slot = 0; slot < kSlots; ++slot) {
    multiply(slot);
    ScheduleBarrier();
  }
}

}  // namespace gufo::minimax_h3::video_vae_ops

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_PANEL_HIP_HPP_
