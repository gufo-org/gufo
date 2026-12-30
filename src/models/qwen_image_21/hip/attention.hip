#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/wmma.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {

__device__ __forceinline__ Accumulator Fp16Product(Fragment a, Fragment b,
                                                   Accumulator c) {
  using Matrix = __attribute__((ext_vector_type(16))) _Float16;
  OpaqueVector(a);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((Matrix)a, (Matrix)b, c);
}

__device__ __forceinline__ unsigned Pack(_Float16 low, _Float16 high) {
  union {
    _Float16 f[2];
    unsigned u;
  } value;
  value.f[0] = low;
  value.f[1] = high;
  return value.u;
}

// total + low + high.
__device__ __forceinline__ float Add(unsigned packed, float total) {
  using Pair = __attribute__((ext_vector_type(2))) _Float16;
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, packed), Pair{1, 1},
                                total, false);
}

// A probability is 2^((dot + bias) * kScoreScale). When one overflows FP16, a
// new bias puts the largest at 2^kTop.
constexpr float kTop = 8;

// Online softmax over packed 16-key blocks. Every wave owns 16 queries and
// both matrix products: QK in BF16 and PV in FP16, both accumulating in FP32.
// Scores, normalization and sums stay in FP32; only the probability operand
// is rounded (to nearest, 11 significant bits; the output keeps 8).
template<int Channels, bool Masked>
__global__ __launch_bounds__(256) void PackedAttention(
    const std::uint16_t* queries, int query_stride, KeySpans keys,
    std::uint16_t* output, int heads, int rows, const int* limits) {
  static_assert(Channels == 128 || Channels == 72);
  constexpr int kSteps = (Channels + 15) / 16;
  // Fragments in registers; a divisor of the 2 * kSteps of a block. The masks
  // take the registers of four of them.
  constexpr int kAhead = Channels == 72 ? 5 : Masked ? 4 : 8;
  // The waves of a work group stay within this many keys of each other, so
  // that they share the cache lines they load.
  constexpr int kInStep = 64;
  // Scores are dot products divided by sqrt(channels), here as base-two
  // exponents.
  constexpr float kScoreScale =
      (Channels == 128 ? 0.08838834764831845F : 0.11785113019775793F) *
      1.4426950408889634F;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int slot = lane % 16, half = lane / 16;
  const int head = blockIdx.y;
  const int first = blockIdx.x * 128 + wave * 16;
  if (first >= rows)
    return;
  const int query = first + slot;
  unsigned offset = slot * 16;
  // Lanes 0-15 of a product hold its even rows and lanes 16-31 its odd rows,
  // and each half reads its own copy of both operands. The PV product
  // therefore takes the keys of its own parity first in either half.
  unsigned own_keys = offset + half * 256, other_keys = offset + !half * 256;
  Fragment q[kSteps];
  {
    auto source =
        (Bytes)(queries + (std::size_t(head) * query_stride + first / 16) *
                              HeadBlock(Channels));
#pragma unroll
    for (int d = 0; d < kSteps; ++d, source += 512)
      q[d] = Load(source, offset);
  }
  // The keys that this query sees, and those that any of the wave sees.
  int limit = 1, last = 0;
  if constexpr (Masked) {
    if (query < rows)
      limit = limits[query];
    last = __builtin_amdgcn_readfirstlane(limits[min(first + 15, rows - 1)]);
  }
  Accumulator value[kSteps]{};
  // The infinite sum rebases on the first block.
  float bias = 0, sum = INFINITY;
  int base = 0;
  for (int s = 0; s < 3; ++s) {
    int count = keys.rows[s];
    if constexpr (Masked)
      count = min(count, last - base);
    if (count <= 0)
      continue;
    auto next =
        (Bytes)(keys.data[s] + std::size_t(head / keys.repeat) *
                                   keys.stride[s] * 2 * HeadBlock(Channels));
    // The matrix instructions of a block read its fragments in order.
    // Loads run kAhead instructions early and pass the end of the span.
    Fragment ring[kAhead];
    const auto load = [&](int i) {
      Barrier();
      if (i % kSteps == 0)
        OpaqueScalar(next);
      if (i % (2 * kSteps) < kSteps) {
        OpaqueVector(offset);
        ring[i % kAhead] = Load(next, offset);
      } else {
        OpaqueVector(own_keys);
        OpaqueVector(other_keys);
        ring[i % kAhead] = Load(next, own_keys, next, other_keys);
      }
      next += 512;
      Barrier();
    };
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      load(i);
    for (int start = 0; start < count; start += 16) {
      // Masked waves end at keys of their own.
      if (!Masked && start % kInStep == 0)
        __syncthreads();
      Accumulator dot;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dot[i] = bias;
#pragma unroll
      for (int d = 0; d < kSteps; ++d) {
        dot = Bf16Product(ring[d % kAhead], q[d], dot);
        load(d + kAhead);
      }
      if constexpr (Masked) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (base + start + 2 * i + half >= min(limit, base + count))
            dot[i] = -INFINITY;
      } else if (start + 16 > count) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (start + 2 * i + half >= count)
            dot[i] = -INFINITY;
      }
      unsigned p[4];
      const auto probabilities = [&] {
        float total = sum;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p[i] = Pack(static_cast<_Float16>(
                          __builtin_amdgcn_exp2f(dot[2 * i] * kScoreScale)),
                      static_cast<_Float16>(__builtin_amdgcn_exp2f(
                          dot[2 * i + 1] * kScoreScale)));
          total = Add(p[i], total);
        }
        return total;
      };
      float total = probabilities();
      const auto rebase = [&] {
        bool overflow = !isfinite(total);
        overflow |= Exchange(unsigned(overflow)) != 0;
        float top = dot[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
          top = fmaxf(top, dot[i]);
        top = fmaxf(top, Exchange(top));
        const bool empty = !isfinite(sum);
        const float shift = overflow ? kTop / kScoreScale - top : 0;
        const float correction =
            empty ? 0 : __builtin_amdgcn_exp2f(shift * kScoreScale);
        sum = empty ? 0 : sum * correction;
#pragma unroll
        for (int c = 0; c < kSteps; ++c)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            value[c][i] *= correction;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          dot[i] += shift;
        bias += shift;
        total = probabilities();
      };
      if (__builtin_amdgcn_ballot_w32(!isfinite(total)))
        rebase();
      sum = total;
      Fragment row;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        row[i] = p[i];
        row[4 + i] = Exchange(p[i]);
      }
      // The sums round by the values of keys without probability, too. Where
      // some limit falls into the block, every limit takes a product of its
      // own, without the values past it.
      const int visible = Masked ? min(limit, base + count) - base - start : 16;
      const bool ends = Masked && __builtin_amdgcn_ballot_w32(
                                      visible > 0 && visible < 16) != 0;
      const auto below = [&](int end) {
        Fragment mask;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int key = 4 * i + half;
          mask[i] =
              (key < end ? 0xffffU : 0U) | (key + 2 < end ? 0xffff0000U : 0U);
          mask[4 + i] = Exchange(mask[i]);
        }
        return mask;
      };
#pragma unroll
      for (int c = 0; c < kSteps; ++c) {
        const auto& values = ring[(c + kSteps) % kAhead];
        Accumulator sums = value[c];
        if (!ends)
          sums = Fp16Product(values, row, value[c]);
        else
#pragma nounroll
          for (int end = 1; end <= 16; ++end) {
            const bool own = min(visible, 16) == end;
            if (!__builtin_amdgcn_ballot_w32(own))
              continue;
            const auto product =
                Fp16Product(values & below(end), row, value[c]);
            if (own)
              sums = product;
          }
        value[c] = sums;
        load(c + kSteps + kAhead);
      }
    }
    base += count;
  }
  sum += Exchange(sum);
  const std::size_t stride = PaddedRows(rows) * 16;
#pragma unroll
  for (int c = 0; c < kSteps; ++c) {
    unsigned own[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      own[i] = unsigned(Bf16(value[c][2 * i] / sum).data) |
               unsigned(Bf16(value[c][2 * i + 1] / sum).data) << 16;
    const uint4 run = HalfRow(own, half);
    const int channel = c * 16 + half * 8;
    // 128-wide heads fill whole fragments of PackDense16.
    auto* target =
        Channels == 128
            ? output + (head * kSteps + c) * stride + first * 16 + half * 128 +
                  slot * 8
            : output + (std::size_t(query) * heads + head) * Channels + channel;
    if (query < rows && channel < Channels)
      *reinterpret_cast<uint4*>(target) = run;
  }
}

}  // namespace

void Attention128(const std::uint16_t* queries, int query_stride,
                  const KeySpans& keys, std::uint16_t* output, int heads,
                  int rows, hipStream_t stream, const int* limits) {
  const dim3 grid((rows + 127) / 128, heads);
  if (limits)
    PackedAttention<128, true><<<grid, 256, 0, stream>>>(
        queries, query_stride, keys, output, heads, rows, limits);
  else
    PackedAttention<128, false><<<grid, 256, 0, stream>>>(
        queries, query_stride, keys, output, heads, rows, nullptr);
}

void Attention72(const std::uint16_t* queries, int query_stride,
                 const KeySpans& keys, std::uint16_t* output, int heads,
                 int rows, hipStream_t stream) {
  PackedAttention<72, false>
      <<<dim3((rows + 127) / 128, heads), 256, 0, stream>>>(
          queries, query_stride, keys, output, heads, rows, nullptr);
}

}  // namespace gufo::models::qwen_image_21::hip
