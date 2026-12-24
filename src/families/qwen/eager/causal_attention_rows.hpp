#ifndef GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_ROWS_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_ROWS_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/eager/decode_stages.hpp"
#include "src/families/qwen/eager/streamed.hpp"

// The attention of a workgroup over a causal prefix, for the kernels in
// causal_attention.hip and decode_program.hip.

namespace gufo::qwen::eager::causal {

inline constexpr int kHeadDim = 128;
inline constexpr int kThreads = 128;
inline constexpr int kLanes = 32;
inline constexpr int kWaves = kThreads / kLanes;
inline constexpr int kVectors = kHeadDim / 4;
/// Query heads that read the same key head.
inline constexpr int kSharing = 2;
/// The number of keys from which the reference sums a score over lanes.
inline constexpr int kLaneSums = 64;

// Eight BF16 values, two per register.
using Words = __attribute__((ext_vector_type(4))) unsigned;

/// The keys a row of scores has room for in local memory: `length` in whole
/// rounds.
template<int kTokens>
__host__ __device__ constexpr int Pitch(int length) {
  constexpr int kStep = kTokens <= 2 ? 64 : 32;
  return (length + kStep - 1) / kStep * kStep;
}

__device__ __forceinline__ float Widen(unsigned pair, int index) {
  return __uint_as_float(index % 2 != 0 ? pair & 0xFFFF0000U : pair << 16U);
}

// The value of lane `lane ^ kStride`.
template<int kStride>
__device__ __forceinline__ float Across(float value) {
  const int bits = __float_as_int(value);
  if constexpr (kStride == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210, 0xFEDCBA98, false, false));
  } else {
    // DPP_ROW_XMASK, which an addition absorbs.
    return __int_as_float(
        __builtin_amdgcn_mov_dpp(bits, 0x160 | kStride, 0xF, 0xF, true));
  }
}

template<int kStride, typename Combine>
__device__ __forceinline__ float ReduceLanes(float value, Combine combine) {
  value = combine(value, Across<kStride>(value));
  if constexpr (kStride > 1) {
    return ReduceLanes<kStride / 2>(value, combine);
  } else {
    return value;
  }
}

// Halves the lanes of two vectors at once: the sums of `first` end up in the
// lanes without the stride's bit and those of `second` in the others. The
// lanes with that bit may hold the two in each other's place already.
template<int kStride, bool kPlaced>
__device__ __forceinline__ float Merge(float first, float second, int lane) {
  if constexpr (kPlaced) {
    return first + Across<kStride>(second);
  } else {
    const bool low = (lane & kStride) == 0;
    return (low ? first : second) + Across<kStride>(low ? second : first);
  }
}

/// Thirty-two values, each summed over the lanes, collected in the order of a
/// binary counter: at most one partial result per level is live. Lane `l`
/// holds the first `kPlaced` values in the order `value ^ (Reverse(l) %
/// kPlaced)`, and so on; it ends with the sum of value `Reverse(l)`.
template<int kPlaced>
struct LaneSums {
  float level[5];

  __device__ __forceinline__ float Push(int index, float value, int lane) {
    if ((index & 1) == 0) {
      level[0] = value;
      return value;
    }
    value = Merge<16, (kPlaced > 1)>(level[0], value, lane);
    if ((index & 2) == 0) {
      level[1] = value;
      return value;
    }
    value = Merge<8, (kPlaced > 2)>(level[1], value, lane);
    if ((index & 4) == 0) {
      level[2] = value;
      return value;
    }
    value = Merge<4, (kPlaced > 4)>(level[2], value, lane);
    if ((index & 8) == 0) {
      level[3] = value;
      return value;
    }
    value = Merge<2, (kPlaced > 8)>(level[3], value, lane);
    if ((index & 16) == 0) {
      level[4] = value;
      return value;
    }
    return Merge<1, (kPlaced > 16)>(level[4], value, lane);
  }
};

// Element `column` of the cache rows from `first` on. Rows past the last one
// have no weight, but they may not exist.
template<typename T, int kCount>
__device__ __forceinline__ void LoadRows(const float* rows, int column,
                                         int first, int length,
                                         T (&run)[kCount]) {
  constexpr int kStride = kHeadDim * sizeof(float) / sizeof(T);
  const Streamed<T> streamed(reinterpret_cast<const T*>(rows));
#pragma unroll
  for (int row = 0; row < kCount; ++row) {
    run[row] = streamed[static_cast<std::uint32_t>(
        min(first + row, length - 1) * kStride + column)];
  }
}

/// The context of both query heads of a key head for `kTokens` consecutive
/// tokens, of which token `t` sees the first `visible + t` of the `length` keys
/// in the caches. Row `2 t + q` is token `t` of query head `q`: `query_of(row,
/// vector)` loads four dimensions of its query, and its scores go to
/// `scores + row * Pitch(length)`. Every thread ends with its dimension of each
/// row.
///
/// `ready()` returns when the queries are there and the caches complete, of
/// which the first `settled` keys were before.
template<int kTokens, typename Query, typename Ready>
__device__ __forceinline__ void Attend(const float* keys, const float* values,
                                       int visible, int length, int settled,
                                       int thread, Query query_of, Ready ready,
                                       std::uint16_t* scores,
                                       float (&context)[kTokens * kSharing]) {
  constexpr int kRows = kTokens * kSharing;
  const int lane = thread % kLanes;
  const int wave = thread / kLanes;
  const int pitch = Pitch<kTokens>(length);
  const float scale = 1.0F / sqrtf(static_cast<float>(kHeadDim));
  const auto score_of = [&](float dot, int row, int key) GUFO_INLINE {
    const float score = static_cast<float>(
        hip_bfloat16(static_cast<float>(hip_bfloat16(dot)) * scale));
    return hip_bfloat16(key < visible + (row / kSharing) ? score : -INFINITY)
        .data;
  };

  if (visible >= kLaneSums) {
    // A lane holds four dimensions of every query and reads the same four of
    // each key; the sums over the lanes of 32 scores share their steps.
    constexpr int kKeys = kLanes / kRows;
    const int result =
        static_cast<int>(__brev(static_cast<unsigned>(lane)) >> 27U);
    const int score_row = result % kRows;
    const int score_key = result / kRows;
    const auto load = [&](int first, float4(&run)[kKeys]) GUFO_INLINE {
      LoadRows(keys, lane, first, length, run);
    };
    float4 next[kKeys];
    if (settled >= kWaves * kKeys) {
      load(wave * kKeys, next);
      ready();
    } else {
      ready();
      load(wave * kKeys, next);
    }
    float4 rows[kRows];
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      rows[row] = query_of(row ^ score_row, lane);
    }
    for (int base = wave * kKeys; base < pitch; base += kWaves * kKeys) {
      float4 current[kKeys];
#pragma unroll
      for (int key = 0; key < kKeys; ++key) {
        current[key] = next[key];
      }
      load(base + (kWaves * kKeys), next);
      LaneSums<kRows> sums;
      float dot = 0.0F;
#pragma unroll
      for (int key = 0; key < kKeys; ++key) {
#pragma unroll
        for (int row = 0; row < kRows; ++row) {
          const float4 left = rows[row];
          const float4 right = current[key];
          float sum = left.x * right.x;
          sum = __builtin_fmaf(left.y, right.y, sum);
          sum = __builtin_fmaf(left.z, right.z, sum);
          sum = __builtin_fmaf(left.w, right.w, sum);
          dot = sums.Push((key * kRows) + row, sum, lane);
        }
      }
      const int key = base + score_key;
      scores[(score_row * pitch) + key] = score_of(dot, score_row, key);
    }
  } else {
    ready();
    // One key per lane, its dimensions in order.
    const auto* key = reinterpret_cast<const float4*>(
        keys + static_cast<std::size_t>(min(thread, length - 1)) * kHeadDim);
    float dots[kRows]{};
#pragma unroll 4
    for (int vector = 0; vector < kVectors; ++vector) {
      const float4 right = key[vector];
#pragma unroll
      for (int row = 0; row < kRows; ++row) {
        const float4 left = query_of(row, vector);
        float sum = left.x * right.x;
        sum = __builtin_fmaf(left.y, right.y, sum);
        sum = __builtin_fmaf(left.z, right.z, sum);
        sum = __builtin_fmaf(left.w, right.w, sum);
        dots[row] += sum;
      }
    }
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      if (thread < pitch) {
        scores[(row * pitch) + thread] = score_of(dots[row], row, thread);
      }
    }
  }
  __syncthreads();

  // Each wave takes the softmax of its own rows.
  constexpr int kOwned = kRows < kWaves ? 1 : kRows / kWaves;
#pragma unroll
  for (int owned = 0; owned < kOwned; ++owned) {
    const int row = (wave * kOwned) + owned;
    if (row >= kRows) {
      break;
    }
    std::uint16_t* const own = scores + (row * pitch) + lane;
    float maximum = -INFINITY;
    for (int key = 0; key < pitch; key += kLanes) {
      maximum = fmaxf(maximum, Widen(own[key], 0));
    }
    maximum = ReduceLanes<16>(maximum, [](float left, float right) GUFO_INLINE {
      return fmaxf(left, right);
    });
    // The reference sums the keys of 256 threads and then halves the threads.
    constexpr int kParts = 8;
    float parts[kParts]{};
    for (int key = 0; key < pitch; key += kParts * kLanes) {
#pragma unroll
      for (int part = 0; part < kParts; ++part) {
        if (key + (part * kLanes) < pitch) {
          parts[part] += expf(Widen(own[key + (part * kLanes)], 0) - maximum);
        }
      }
    }
#pragma unroll
    for (int stride = kParts / 2; stride != 0; stride /= 2) {
#pragma unroll
      for (int part = 0; part < stride; ++part) {
        parts[part] += parts[part + stride];
      }
    }
    const float total =
        ReduceLanes<16>(parts[0], [](float left, float right)
                                      GUFO_INLINE { return left + right; });
    const float inverse = 1.0F / total;
    for (int key = 0; key < pitch; key += kLanes) {
      own[key] =
          hip_bfloat16(expf(Widen(own[key], 0) - maximum) * inverse).data;
    }
  }
  __syncthreads();

  // A lane reads this many values ahead: few workgroups run for few tokens, and
  // they must keep the memory busy between them.
  constexpr int kValueRun = kTokens == 1 ? 32 : 8;
  const auto load = [&](int first, float (&run)[kValueRun]) GUFO_INLINE {
    LoadRows(values, thread % kHeadDim, first, length, run);
  };
#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    context[row] = 0.0F;
  }
  float next[kValueRun];
  load(0, next);
  for (int base = 0; base < length; base += kValueRun) {
    float current[kValueRun];
#pragma unroll
    for (int key = 0; key < kValueRun; ++key) {
      current[key] = next[key];
    }
    load(base + kValueRun, next);
#pragma unroll
    for (int part = 0; part < kValueRun; part += 8) {
#pragma unroll
      for (int row = 0; row < kRows; ++row) {
        const Words left = *reinterpret_cast<const Words*>(
            scores + (row * pitch) + base + part);
#pragma unroll
        for (int key = 0; key < 8; ++key) {
          context[row] = __builtin_fmaf(Widen(left[key / 2], key),
                                        current[part + key], context[row]);
        }
      }
    }
  }
}

}  // namespace gufo::qwen::eager::causal

#endif  // GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_ROWS_HPP_
