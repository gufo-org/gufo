#ifndef GUFO_FAMILIES_QWEN_EAGER_PACKED_ROW_SUMS_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_PACKED_ROW_SUMS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/streamed.hpp"

// What a kernel needs to multiply packed rows.

namespace gufo::qwen::eager {

struct PackedUnit {
  std::uint32_t words[kPackedUnitWords];
};

/// The eight weights of unit `index` of a row as FP32.
__device__ __forceinline__ void UnpackUnit(
    PackedUnit unit, PackedRow info, const PackedEscape* __restrict__ escapes,
    std::uint32_t index, float* weights) {
  const std::uint32_t a = unit.words[0], b = unit.words[1], c = unit.words[2];
  // Each field moved to bits [20, 32): sign, exponent code, mantissa. The
  // shift of a signed field leaves its sign in place.
  const std::uint32_t fields[kPackedUnitWeights] = {
      a << 20U, a << 8U, (a >> 4U) | (b << 28U),
      b << 16U, b << 4U, (b >> 8U) | (c << 24U),
      c << 12U, c};
#pragma unroll
  for (unsigned k = 0; k < kPackedUnitWeights; ++k)
    weights[k] = __uint_as_float(
        (static_cast<std::uint32_t>(static_cast<std::int32_t>(fields[k]) >> 4) &
         0x87FF0000U) +
        info.exponent_base);
  if (info.escape_count == 0)
    return;
#pragma unroll
  for (unsigned k = 0; k < kPackedUnitWeights; ++k)
    if ((fields[k] & 0x78000000U) == 0)
      weights[k] = 0.0F;
  for (std::uint32_t e = 0; e < info.escape_count; ++e) {
    const PackedEscape escape = escapes[info.escape_begin + e];
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      if (escape.column == index * kPackedUnitWeights + k)
        weights[k] = __uint_as_float(escape.bits);
  }
}

/// Weight `column` of the row that starts at `units` as FP32.
__device__ __forceinline__ float UnpackWeight(
    const PackedUnit* __restrict__ units, PackedRow info,
    const PackedEscape* __restrict__ escapes, std::uint32_t column) {
  const PackedUnit& unit = units[column / kPackedUnitWeights];
  const std::uint32_t bit = column % kPackedUnitWeights * 12;
  std::uint32_t field = unit.words[bit / 32] >> (bit % 32);
  if (bit % 32 > 20)
    field |= unit.words[bit / 32 + 1] << (32 - bit % 32);
  if ((field & 0x780U) == 0)
    for (std::uint32_t e = 0; e < info.escape_count; ++e)
      if (escapes[info.escape_begin + e].column == column)
        return __uint_as_float(escapes[info.escape_begin + e].bits);
  return __uint_as_float(
      (((field & 0x800U) << 20U) | ((field & 0x7FFU) << 16U)) +
      info.exponent_base);
}

__device__ __forceinline__ float LowBfloat16(std::uint32_t word) {
  return __uint_as_float(word << 16U);
}

__device__ __forceinline__ float HighBfloat16(std::uint32_t word) {
  return __uint_as_float(word & 0xFFFF0000U);
}

/// The products of one unit, summed left to right. BF16 products are exact in
/// FP32, so contracting them into the sum does not change it.
__device__ __forceinline__ float UnitDot(const float* weights, uint4 x) {
  return (weights[0] * LowBfloat16(x.x)) + (weights[1] * HighBfloat16(x.x)) +
         (weights[2] * LowBfloat16(x.y)) + (weights[3] * HighBfloat16(x.y)) +
         (weights[4] * LowBfloat16(x.z)) + (weights[5] * HighBfloat16(x.z)) +
         (weights[6] * LowBfloat16(x.w)) + (weights[7] * HighBfloat16(x.w));
}

/// Waves of 32 lanes that stream one row, and the 32-unit sets each of them
/// loads before it uses the first.
struct PackedShape {
  unsigned waves;
  unsigned sets;
  /// The sets whose inputs it holds at once, which many vectors have no
  /// registers for; zero for all.
  unsigned input_sets{0};
};

/// The value of the lane whose number differs in bit `kBit`.
template<unsigned kBit>
__device__ __forceinline__ float OtherLane(float value) {
  const int bits = __float_as_int(value);
  if constexpr (kBit == 16)
    return __int_as_float(__builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210U, 0xFEDCBA98U, false, false));
  else
    return __int_as_float(
        __builtin_amdgcn_update_dpp(bits, bits, 0x160 + kBit, 0xF, 0xF, false));
}

/// Adds the lanes that differ in bit `kBit`, then those that differ in the next
/// lower one, and so on, of `kCount` values. Half the lanes take one value and
/// half another, so every step leaves half the values.
template<unsigned kBit, unsigned kCount>
__device__ __forceinline__ void FoldLanes(float* values) {
  if constexpr (kBit != 0) {
    const bool upper = (threadIdx.x & kBit) != 0;
#pragma unroll
    for (unsigned i = 0; i < kCount / 2; ++i) {
      const float a = values[2 * i];
      const float b = values[(2 * i) + 1];
      values[i] = (upper ? b : a) + OtherLane<kBit>(upper ? a : b);
    }
    if constexpr (kCount % 2 != 0)
      values[kCount / 2] =
          values[kCount - 1] + OtherLane<kBit>(values[kCount - 1]);
    FoldLanes<kBit / 2, (kCount + 1) / 2>(values);
  }
}

/// The waves of the summation order a wave of `kShape` adds to.
template<unsigned kOrderWaves, PackedShape kShape>
inline constexpr unsigned kPackedSums =
    kShape.sets < kOrderWaves / kShape.waves ? kShape.sets
                                             : kOrderWaves / kShape.waves;

/// The products of `kRows` packed rows at once with every input vector over the
/// sets `wave`, `wave + kShape.waves`, ... of the rows. Set `i` adds to wave
/// `i % kOrderWaves` of the summation order. A lane each calls
/// `store(row, v, i, total)` with the total of wave `i * kShape.waves + wave`,
/// `i < kPackedSums`; those after it are zero. That needs a multiple of the
/// order's waves per round, or a single round. `ready` runs between the loads
/// of the first weights and those of the first inputs.
template<unsigned kOrderWaves, PackedShape kShape, unsigned kVectors,
         unsigned kRows, typename Ready, typename Store>
__device__ __forceinline__ void SumPackedRows(
    const PackedUnit* const (&units)[kRows], const PackedRow (&infos)[kRows],
    const PackedEscape* __restrict__ escapes, const uint4* __restrict__ inputs,
    std::uint32_t units_per_row, unsigned wave, Ready&& ready, Store&& store) {
  constexpr unsigned kSums = kPackedSums<kOrderWaves, kShape>;
  constexpr unsigned kCount = kVectors * kRows * kSums;
  constexpr unsigned kStride = kShape.waves * 32;
  constexpr unsigned kInputs =
      kShape.input_sets != 0 ? kShape.input_sets : kShape.sets;
  std::uint32_t first = (wave * 32) + (threadIdx.x % 32);
  // Opaque, or a kernel that calls this in a loop keeps every address it
  // derives from it in registers.
  asm volatile("" : "+v"(first));
  __builtin_assume(first < kStride);
  std::uint32_t index = first;
  float sums[kCount] = {};
  do {
    PackedUnit unit[kRows][kShape.sets];
#pragma unroll
    for (unsigned r = 0; r < kRows; ++r)
#pragma unroll
      for (unsigned s = 0; s < kShape.sets; ++s)
        unit[r][s] = Streamed<PackedUnit>(units[r])[index + (s * kStride)];
    if (index == first)
      ready();
#pragma unroll
    for (unsigned begin = 0; begin < kShape.sets; begin += kInputs) {
      uint4 x[kInputs][kVectors];
#pragma unroll
      for (unsigned i = 0; i < kInputs; ++i)
#pragma unroll
        for (unsigned v = 0; v < kVectors; ++v)
          x[i][v] =
              (inputs + (v * units_per_row) + ((begin + i) * kStride))[index];
#pragma unroll
      for (unsigned i = 0; i < kInputs; ++i) {
        const unsigned s = begin + i;
#pragma unroll
        for (unsigned r = 0; r < kRows; ++r) {
          float weights[kPackedUnitWeights];
          UnpackUnit(unit[r][s], infos[r], escapes, index + (s * kStride),
                     weights);
#pragma unroll
          for (unsigned v = 0; v < kVectors; ++v) {
            float& sum = sums[(((v * kRows) + r) * kSums) + (s % kSums)];
            sum += UnitDot(weights, x[i][v]);
            // Pinned: LLVM would sink the products to the last use of the sum
            // and keep the weights and the inputs of all sets until then.
            asm volatile("" : "+v"(sum));
          }
        }
        // Unpacked weights take most registers: only those of one set at a
        // time.
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    index += kShape.sets * kStride;
  } while (index < units_per_row);
  FoldLanes<16, kCount>(sums);
  const unsigned lane = __builtin_bitreverse32(threadIdx.x % 32) >> 27U;
#pragma unroll
  for (unsigned at = 0; at < kCount; at += 32) {
    const unsigned i = at + lane;
    if (i < kCount)
      store(i / kSums % kRows, i / kSums / kRows, i % kSums, sums[at / 32]);
  }
}

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_PACKED_ROW_SUMS_HPP_
