#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_WMMA_HIP_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_WMMA_HIP_HPP_

// Building blocks of the encoders' matrix-core kernels, for wave32.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "packed.hpp"

namespace gufo::models::embedding_gemma2::hip {

// Eight 32-bit registers of a lane: 16 BF16 numbers, or eight sums. Operands
// stay in 32-bit registers because casts of 16-bit vectors cost extra moves.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using HalfFragment = __attribute__((ext_vector_type(4))) unsigned;
using Sums = __attribute__((ext_vector_type(8))) float;
using Values = __attribute__((ext_vector_type(4))) float;
using Bytes = const __attribute__((address_space(1))) char*;

// A matrix instruction leaves the even rows of its first operand in the lower
// half of the wave and the odd ones in the upper half. With the operand's rows
// loaded in this order a lane has eight adjacent rows of the result.
constexpr __device__ __forceinline__ unsigned Swizzle(unsigned slot) {
  return ((slot & 1U) << 3U) | (slot >> 1U);
}

__device__ __forceinline__ Fragment LoadFragment(Bytes fragment,
                                                 unsigned offset) {
  using Global = const __attribute__((address_space(1))) HalfFragment;
  const HalfFragment low = *(Global*)(fragment + offset);
  const HalfFragment high = *(Global*)(fragment + kFragmentBytes / 2 + offset);
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}
__device__ __forceinline__ Fragment LoadFragment(const std::uint16_t* fragment,
                                                 unsigned row) {
  return LoadFragment((Bytes)fragment, row * 16);
}

// c[row of a][row of b] += a * b over 16 BF16 numbers.
__device__ __forceinline__ Sums Product(Fragment a, Fragment b, Sums c) {
  using Operand = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(Operand, a), __builtin_bit_cast(Operand, b), c);
}

// Text for the register constraints of inline assembly.
struct RegisterText {
  char text[16]{};
  unsigned length = 0;
  constexpr const char* data() const { return text; }
  constexpr unsigned size() const { return length; }
};
constexpr RegisterText FragmentRegisters(int first, const char* prefix) {
  RegisterText r;
  const auto put = [&](char c) { r.text[r.length++] = c; };
  const auto number = [&](int n) {
    if (n >= 100)
      put(static_cast<char>('0' + n / 100));
    if (n >= 10)
      put(static_cast<char>('0' + n / 10 % 10));
    put(static_cast<char>('0' + n % 10));
  };
  while (*prefix != 0)
    put(*prefix++);
  put('{');
  put('v');
  put('[');
  number(first);
  put(':');
  number(first + 7);
  put(']');
  put('}');
  return r;
}

// Product() with the operands in the registers from A, B and C on. The
// instruction issues faster if its operands start in different register banks
// (the number modulo four), which the register allocator does not see to.
//
// The compiler cannot see this instruction, so it adds no wait state for one
// that multiplies the sums of the product right before it: do not write that.
template<int A, int B, int C>
__device__ __forceinline__ void ProductIn([[maybe_unused]] Fragment a,
                                          [[maybe_unused]] Fragment b,
                                          [[maybe_unused]] Sums& c) {
  static_assert(A % 4 != B % 4 && B % 4 != C % 4 && A % 4 != C % 4);
#if defined(__HIP_DEVICE_COMPILE__)
  asm("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0"
      : (FragmentRegisters(C, "+"))(c)
      : (FragmentRegisters(A, ""))(a), (FragmentRegisters(B, ""))(b));
#endif
}

// Calls f with the constants 0 to N - 1.
template<int N, class F>
__device__ __forceinline__ void Repeat(const F& f) {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

// Hides a value from the optimizer, which would otherwise fold 64-bit
// addresses in vector registers.
template<class T>
__device__ __forceinline__ void OpaqueVector([[maybe_unused]] T& x) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+v"(x));
#endif
}
// Makes the compiler compute a value that nothing reads.
__device__ __forceinline__ void Keep([[maybe_unused]] unsigned x) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : : "v"(x));
#endif
}
template<class T>
__device__ __forceinline__ void OpaqueScalar([[maybe_unused]] T& x) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+s"(x));
#endif
}

// Keeps instructions in source order.
__device__ __forceinline__ void Barrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// __syncthreads() for shared memory only.
__device__ __forceinline__ void SynchronizeShared() {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ unsigned Exchange(unsigned x) {
  return __builtin_amdgcn_permlanex16(0U, x, 0x76543210U, 0xfedcba98U, true,
                                      false);
}
__device__ __forceinline__ float Exchange(float x) {
  return __uint_as_float(Exchange(__float_as_uint(x)));
}

__device__ __forceinline__ float ToFloat(std::uint16_t bf16) {
  return __uint_as_float(static_cast<std::uint32_t>(bf16) << 16U);
}
// Rounds to nearest even, in the upper half. NaNs keep a quiet payload.
__device__ __forceinline__ unsigned RoundToBf16(float value) {
  const unsigned bits = __float_as_uint(value);
  return value != value ? bits | 0x400000U
                        : bits + 0x7fffU + ((bits >> 16U) & 1U);
}
__device__ __forceinline__ unsigned Pack(float low, float high) {
  return RoundToBf16(low) >> 16U | (RoundToBf16(high) & 0xffff0000U);
}
__device__ __forceinline__ HalfFragment Pack(Sums x) {
  return {Pack(x[0], x[1]), Pack(x[2], x[3]), Pack(x[4], x[5]),
          Pack(x[6], x[7])};
}

// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), as x / (1 + 2^-e).
__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kLinear = -2.30220820F, kCubic = kLinear * 0.044715F;
  const float exponent = x * fmaf(kCubic, x * x, kLinear);
  return x / (1.0F + __builtin_amdgcn_exp2f(exponent));
}

__device__ __forceinline__ Sums LoadSums(const float* at) {
  const Values low = *reinterpret_cast<const Values*>(at);
  const Values high = *reinterpret_cast<const Values*>(at + 4);
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}
__device__ __forceinline__ void Store(float* at, Sums x) {
  *reinterpret_cast<Values*>(at) = x.s0123;
  *reinterpret_cast<Values*>(at + 4) = x.s4567;
}
__device__ __forceinline__ Sums LoadWeights(const std::uint16_t* at) {
  const HalfFragment x = *reinterpret_cast<const HalfFragment*>(at);
  const auto low = [](unsigned v) { return __uint_as_float(v << 16U); };
  const auto high = [](unsigned v) { return __uint_as_float(v & 0xffff0000U); };
  return {low(x[0]), high(x[0]), low(x[1]), high(x[1]),
          low(x[2]), high(x[2]), low(x[3]), high(x[3])};
}
__device__ __forceinline__ float AddUp(Sums x) {
  return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
}
// Sums over the sixteen lanes of a half of the wave.
__device__ __forceinline__ float SumHalf(Sums x) {
  float sum = AddUp(x);
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1)
    sum += __shfl_xor(sum, offset, 32);
  return sum;
}

// Eight adjacent columns, from `column` on, of a row of a packed matrix.
__device__ __forceinline__ void StorePacked(std::uint16_t* matrix,
                                            std::uint32_t rows,
                                            std::uint32_t row,
                                            std::uint32_t column, Sums x) {
  *reinterpret_cast<HalfFragment*>(matrix + PackedIndex(rows, row, column)) =
      Pack(x);
}

// A projection computes tiles of 64 channels by 64 rows in four waves, which
// split the inner dimension: a wave alone would mostly wait for its next
// operands. The split does not depend on the rows, so that neither do the sums
// of a row. Afterwards each wave has 16 of the rows, with all 64 channels.
// blockIdx.z continues blockIdx.x, and may leave work groups past the last row.
constexpr int kTileFragments = 4;
constexpr int kTileWaves = 4;
constexpr int kTileThreads = kTileWaves * 32;
using TileSums = Sums[kTileFragments][kTileFragments];

// Work groups start in x, y, z order: passes over a few thousand rows keep
// their input in the 32 MiB system-level cache while the channels advance.
inline dim3 ProjectionGrid(std::size_t rows, std::uint32_t channels,
                           std::uint32_t inner) {
  constexpr std::uint32_t kPassBytes = 16U << 20U;
  const std::uint32_t tiles = PaddedRows(rows) / 64U;
  const std::uint32_t limit = kPassBytes / (inner * 2U * 64U);
  const std::uint32_t passes =
      tiles < limit ? 1U : (tiles + limit / 2U) / limit;
  return dim3((tiles + passes - 1U) / passes, channels / 64U, passes);
}

struct Tile {
  int channel, row, part;
};
__device__ __forceinline__ Tile WaveTile() {
  return {static_cast<int>(blockIdx.y) * kTileFragments * 16,
          static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x) *
              kTileFragments * 16,
          static_cast<int>(__builtin_amdgcn_readfirstlane(threadIdx.x / 32))};
}

// Sums `own` fragments of 16 rows over the four parts of the inner dimension.
template<bool Add = false>
__device__ __forceinline__ void Combine(int part, TileSums& sum,
                                        Sums (&own)[kTileFragments]) {
  __shared__ Values shared[kTileWaves][kTileFragments][2][32];
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < kTileFragments; ++j) {
    if (j != part) {
#pragma unroll
      for (int i = 0; i < kTileFragments; ++i) {
        shared[part][i][0][lane] = sum[i][j].s0123;
        shared[part][i][1][lane] = sum[i][j].s4567;
      }
    }
    SynchronizeShared();
    if (j == part) {
#pragma unroll
      for (int i = 0; i < kTileFragments; ++i) {
        // (0 + 1) + (2 + 3) for every part, so that a row's result does not
        // depend on its place in the tile.
        const auto& peer = shared[part ^ 1][i];
        const auto& third = shared[part ^ 2][i];
        const auto& fourth = shared[part ^ 3][i];
        Sums total = sum[i][j];
        total.s0123 =
            total.s0123 + peer[0][lane] + (third[0][lane] + fourth[0][lane]);
        total.s4567 =
            total.s4567 + peer[1][lane] + (third[1][lane] + fourth[1][lane]);
        own[i] = Add ? own[i] + total : total;
      }
    }
    if (j + 1 < kTileFragments)
      SynchronizeShared();
  }
}

// sum[i][j] += weight[i * 16 ...] * input[j * 16 ...] over `steps` packed
// columns of fragments. A lane gets eight adjacent channels of one row or,
// transposed, eight adjacent rows of one channel. A wave refills every operand
// register right after its last use, so that loads run ahead of the products.
template<bool Transposed, int Outputs = kTileFragments,
         int Inputs = kTileFragments>
__device__ __forceinline__ void MultiplySteps(Bytes w, Bytes x,
                                              int weight_stride,
                                              int input_stride, int steps,
                                              Sums (&sum)[Outputs][Inputs]) {
  constexpr int kN = kTileFragments;
  const unsigned slot = threadIdx.x % 16;
  unsigned weight_offset = (Transposed ? slot : Swizzle(slot)) * 16;
  unsigned input_offset = (Transposed ? Swizzle(slot) : slot) * 16;
  Fragment a[Outputs], b[Inputs];
  const auto load_weight = [&](int i) {
    Barrier();
    OpaqueVector(weight_offset);
    a[i] = LoadFragment(w + i * kFragmentBytes, weight_offset);
    Barrier();
  };
  const auto load_input = [&](int j) {
    Barrier();
    if (j == 0)
      OpaqueScalar(x);
    OpaqueVector(input_offset);
    b[j] = LoadFragment(x + j * kFragmentBytes, input_offset);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < Outputs; ++i)
    load_weight(i);
#pragma unroll
  for (int j = 0; j < Inputs; ++j)
    load_input(j);
  for (int step = 0; step < steps; ++step) {
    // The last step reloads itself.
    if (step + 1 < steps) {
      w += weight_stride;
      x += input_stride;
    }
    OpaqueScalar(w);
    Repeat<Inputs>([&](auto j) {
      Repeat<Outputs>([&](auto i) {
        // One bank each for the weights, the input and the sums.
        constexpr int kWeights = 16 + i * 8;
        constexpr int kInputs = 17 + (kN + j) * 8;
        constexpr int kSums = 18 + (kN * (j + 1) + kN + i) * 8;
        if constexpr (Transposed)
          ProductIn<kInputs, kWeights, kSums>(b[j], a[i], sum[i][j]);
        else
          ProductIn<kWeights, kInputs, kSums>(a[i], b[j], sum[i][j]);
        if (j == Inputs - 1)
          load_weight(i);
      });
      load_input(j);
    });
  }
}

// own[i] = weight[channel + i * 16 ...] * input[row + part * 16 ...], both
// packed.
template<bool Transposed>
__device__ __forceinline__ void Multiply(const std::uint16_t* weight,
                                         const std::uint16_t* input,
                                         int total_rows, const Tile& tile,
                                         int channels, int inner,
                                         Sums (&own)[kTileFragments]) {
  const int steps = inner / 16;
  const int begin = steps * tile.part / kTileWaves;
  const int end = steps * (tile.part + 1) / kTileWaves;
  const int weight_stride = channels * 32, input_stride = total_rows * 32;
  TileSums sum{};
  MultiplySteps<Transposed>(
      (Bytes)weight + std::size_t(begin) * weight_stride + tile.channel * 32,
      (Bytes)input + std::size_t(begin) * input_stride + tile.row * 32,
      weight_stride, input_stride, end - begin, sum);
  Combine(tile.part, sum, own);
}

}  // namespace gufo::models::embedding_gemma2::hip
#endif
