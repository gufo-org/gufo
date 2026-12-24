#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/families/qwen/eager/tiled_gemm.hpp"

namespace gufo::qwen::eager {
namespace {

// Lambdas in these kernels hold register-resident state: a call would spill it.
#define GUFO_INLINE __attribute__((always_inline))

constexpr int kTile = 16;
constexpr int kTileBytes = 512;

using Bytes = const __attribute__((address_space(1))) char*;
// Eight BF16 values of a row or token, two per register.
using Half = __attribute__((ext_vector_type(4))) unsigned;
// Sixteen of them for each lane of a half wave: a WMMA operand.
using Fragment = __attribute__((ext_vector_type(8))) unsigned;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Half LoadHalf(Bytes base, unsigned offset) {
  using Source = const __attribute__((address_space(1))) Half*;
  return *(Source)(base + offset);
}

__device__ __forceinline__ Fragment Join(Half low, Half high) {
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}

// sum[row of a][row of b] += a * b for row `lane % 16` of b; lanes 0-15 hold
// the even rows of a and lanes 16-31 the odd ones.
__device__ __forceinline__ Accumulator Product(Fragment a, Fragment b,
                                               Accumulator sum) {
  using Matrix = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((Matrix)a, (Matrix)b, sum);
}

// Hides a value that is the same in every lane from the optimizer, which would
// otherwise fold 64-bit addresses and constants into vector registers.
template<typename T>
__device__ __forceinline__ void OpaqueScalar([[maybe_unused]] T& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+s"(value));
#endif
}

// Keeps instructions in source order.
__device__ __forceinline__ void Barrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// Tile `tile` of the column block `block`, for matrices of `tiles` row tiles.
__device__ __forceinline__ Bytes TileAt(Bytes weights, int tiles, int tile,
                                        int block) {
  Bytes address =
      weights + ((static_cast<std::size_t>(block) * tiles) + tile) * kTileBytes;
  OpaqueScalar(address);
  return address;
}

// Matrices with the same inputs, whose waves of 32 rows follow each other: one
// launch has fewer waves without work at its end than one per matrix.
struct Products {
  struct Product {
    Bytes weights;
    float* output;
    int rows;
  };

  const void* weights[kTiledGemmMaxProducts];
  float* output[kTiledGemmMaxProducts];
  int rows[kTiledGemmMaxProducts];

  // The matrix of `wave`, which becomes the wave of its rows.
  __device__ __forceinline__ Product Find(int& wave) const {
    int which = 0;
    while (wave >= rows[which] / 32)
      wave -= rows[which++] / 32;
    return {(Bytes)weights[which], output[which], rows[which]};
  }
};

__device__ __forceinline__ float Rounded(float value) {
  return static_cast<float>(hip_bfloat16(value));
}

// The BF16 product of the gate's activation with the up projection.
__device__ __forceinline__ hip_bfloat16 SwiGLU(float gate, float up) {
  gate = Rounded(gate);
  return hip_bfloat16(Rounded(gate / (1.0F + expf(-gate))) * Rounded(up));
}

// Four lanes per 32 columns of a row: each moves eight columns.
__launch_bounds__(256) __global__
    void TileRowsKernel(const uint4* __restrict__ rows,
                        uint4* __restrict__ tiled, int row_count,
                        int halves_per_row) {
  const int row = blockIdx.x;
  for (int half = threadIdx.x; half < halves_per_row; half += 256) {
    const std::size_t tile =
        (static_cast<std::size_t>(half / 2) * (row_count / kTile)) +
        (row / kTile);
    tiled[(tile * 32) + (half % 2 * 16) + (row % kTile)] =
        rows[(static_cast<std::size_t>(row) * halves_per_row) + half];
  }
}

// Row and token tiles per wave: with fewer, the waves read more through the L2
// than it delivers; with more, they run out of registers.
constexpr int kPairRowTiles = 2;

// The first token tile starts at column `128 * (tile % starts)`, its `j`-th
// neighbour in the wave `128 * j` columns later. Two blocks of 16 columns are
// in registers, and each is refilled right after its last use.
template<int kColumns, int kTokenTiles>
__launch_bounds__(32) __global__
    void PairsKernel(Products products,
                     const std::uint16_t* __restrict__ inputs, int tokens,
                     int first_tile, int starts) {
  constexpr int kBlocks = kColumns / kTile;
  constexpr int kStride = kColumns * 2;
  constexpr int kAhead = 2;
  constexpr int kStep = 8;  // blocks between the starts of neighbours
  const int slot = threadIdx.x % 16;
  const int odd = threadIdx.x / 16;
  int wave = blockIdx.y;
  const auto [base, output, rows] = products.Find(wave);
  const int row_tile = wave * kPairRowTiles;
  const int token_tile = blockIdx.x * kTokenTiles;
  const Bytes tokens_base =
      (Bytes)inputs + static_cast<std::size_t>(token_tile) * kTile * kStride;
  Accumulator sums[kPairRowTiles][kTokenTiles]{};
  Fragment a[kAhead][kPairRowTiles];
  Fragment b[kAhead][kTokenTiles];
  int next = (first_tile + token_tile) % starts * kStep;
  const auto load = [&](int d) GUFO_INLINE {
    Barrier();
#pragma unroll
    for (int i = 0; i < kPairRowTiles; ++i) {
      const Bytes tile = TileAt(base, rows / kTile, row_tile + i, next);
      a[d][i] =
          Join(LoadHalf(tile, slot * 16), LoadHalf(tile + 256, slot * 16));
    }
#pragma unroll
    for (int j = 0; j < kTokenTiles; ++j) {
      Bytes block = tokens_base +
                    static_cast<std::size_t>(j) * kTile * kStride + next * 32;
      OpaqueScalar(block);
      b[d][j] = Join(LoadHalf(block, slot * kStride),
                     LoadHalf(block + 16, slot * kStride));
    }
    Barrier();
    if (++next == kBlocks)
      next = 0;
  };
#pragma unroll
  for (int d = 0; d < kAhead; ++d)
    load(d);
  // Eight blocks for the token tiles [kFrom, kTo) of the wave.
  const auto step = [&]<int kFrom, int kTo>() GUFO_INLINE {
#pragma unroll
    for (int block = 0; block < kStep; ++block) {
      const int d = block % kAhead;
#pragma unroll
      for (int j = kFrom; j < kTo; ++j)
#pragma unroll
        for (int i = 0; i < kPairRowTiles; ++i)
          sums[i][j] = Product(a[d][i], b[d][j], sums[i][j]);
      load(d);
    }
  };
  // A token tile joins when the wave reaches its start and leaves one turn
  // later.
  if constexpr (kTokenTiles > 1)
    step.template operator()<0, 1>();
  if constexpr (kTokenTiles > 2)
    step.template operator()<0, 2>();
  if constexpr (kTokenTiles > 3)
    step.template operator()<0, 3>();
  for (int left = kBlocks / kStep - (kTokenTiles - 1); left > 0; --left)
    step.template operator()<0, kTokenTiles>();
  if constexpr (kTokenTiles > 1)
    step.template operator()<1, kTokenTiles>();
  if constexpr (kTokenTiles > 2)
    step.template operator()<2, kTokenTiles>();
  if constexpr (kTokenTiles > 3)
    step.template operator()<3, kTokenTiles>();
#pragma unroll
  for (int i = 0; i < kPairRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kTokenTiles; ++j)
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int row = ((row_tile + i) * kTile) + (2 * l) + odd;
        const int token = ((token_tile + j) * kTile) + slot;
        if (token < tokens)
          output[(static_cast<std::size_t>(token) * rows) + row] =
              sums[i][j][l];
      }
}

// PairsKernel for more tokens: a wave takes a tile of the rows by eight of the
// tokens, so half as many waves read the same weights again. Those of a
// workgroup have different rows and share their inputs. The second of
// `kMatrices` is `up`.
constexpr int kSharedWaves = 8;
constexpr int kSharedTiles = 8;
constexpr int kSharedBlocks = 4;

template<int kColumns, int kMatrices>
__launch_bounds__(kSharedWaves * 32) __global__
    void SharedPairsKernel(const std::uint16_t* __restrict__ weights,
                           const std::uint16_t* __restrict__ up,
                           const std::uint16_t* __restrict__ inputs,
                           void* __restrict__ output, int rows, int tokens,
                           int first_tile, int starts) {
  constexpr int kBlocks = kColumns / kTile;
  constexpr int kStride = kColumns * 2;
  constexpr int kAhead = 2;
  constexpr int kPairs = 2;
  constexpr int kStep = 8;  // blocks between the starts of neighbours
  // `[turn][block][token tile][half][token]`.
  __shared__ uint4 shared[2][kSharedBlocks][kSharedTiles][2][kTile];
  const int slot = threadIdx.x % 16;
  const int odd = threadIdx.x / 16 % 2;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int row_tile = (blockIdx.y * kSharedWaves) + wave;
  const int token_tile = blockIdx.x * kSharedTiles;
  const Bytes bases[2] = {(Bytes)weights, (Bytes)up};
  const Bytes tokens_base =
      (Bytes)inputs + static_cast<std::size_t>(token_tile) * kTile * kStride;
  const int tiles = (tokens + kTile - 1) / kTile - token_tile;
  Accumulator sums[kMatrices][kSharedTiles]{};
  Fragment a[kAhead][kMatrices];
  int next = (first_tile + token_tile) % starts * kStep;
  int next_step = next;
  int turn = 0;
  const auto load = [&](int d) GUFO_INLINE {
    Barrier();
#pragma unroll
    for (int i = 0; i < kMatrices; ++i) {
      const Bytes tile = TileAt(bases[i], rows / kTile, row_tile, next);
      a[d][i] =
          Join(LoadHalf(tile, slot * 16), LoadHalf(tile + 256, slot * 16));
    }
    Barrier();
    if (++next == kBlocks)
      next = 0;
  };
  // A thread moves half a token's block for each `(wave + e * kSharedWaves)`-th
  // block of the turn.
  constexpr int kEach =
      kSharedBlocks * kSharedTiles * 2 * kTile / (kSharedWaves * 32);
  const auto tile_of = [&](int e) GUFO_INLINE {
    return (wave + (e * kSharedWaves)) % kSharedTiles;
  };
  const auto block_of = [&](int e) GUFO_INLINE {
    return (wave + (e * kSharedWaves)) / kSharedTiles;
  };
  Half staged[kEach];
  const auto fetch = [&]() GUFO_INLINE {
    Barrier();
#pragma unroll
    for (int e = 0; e < kEach; ++e)
      staged[e] = LoadHalf(tokens_base + next_step * 32,
                           ((tile_of(e) * kTile + slot) * kStride) +
                               block_of(e) * 32 + odd * 16);
    Barrier();
    next_step += kSharedBlocks;
    if (next_step == kBlocks)
      next_step = 0;
  };
  const auto stage = [&](int which) GUFO_INLINE {
#pragma unroll
    for (int e = 0; e < kEach; ++e)
      reinterpret_cast<Half&>(
          shared[which][block_of(e)][tile_of(e)][odd][slot]) = staged[e];
    __syncthreads();
  };
#pragma unroll
  for (int d = 0; d < kAhead; ++d)
    load(d);
  fetch();
  stage(0);
  // Eight blocks for the token tiles [kFrom, kTo) of the workgroup.
  const auto step = [&]<int kFrom, int kTo>() GUFO_INLINE {
#pragma unroll
    for (int part = 0; part < kStep / kSharedBlocks; ++part) {
      fetch();
#pragma unroll
      for (int block = 0; block < kSharedBlocks; ++block) {
        const int d = block % kAhead;
#pragma unroll
        for (int from = kFrom / kPairs * kPairs; from < kTo; from += kPairs) {
          if (from >= tiles)
            break;
          Fragment b[kPairs];
          Barrier();
#pragma unroll
          for (int g = 0; g < kPairs; ++g)
            if (from + g >= kFrom && from + g < kTo)
              b[g] = Join(reinterpret_cast<const Half&>(
                              shared[turn][block][from + g][0][slot]),
                          reinterpret_cast<const Half&>(
                              shared[turn][block][from + g][1][slot]));
          Barrier();
#pragma unroll
          for (int g = 0; g < kPairs; ++g)
#pragma unroll
            for (int i = 0; i < kMatrices; ++i)
              if (from + g >= kFrom && from + g < kTo)
                sums[i][from + g] = Product(a[d][i], b[g], sums[i][from + g]);
        }
        load(d);
      }
      turn ^= 1;
      stage(turn);
    }
  };
  [&]<int... kTiles>(std::integer_sequence<int, kTiles...>) GUFO_INLINE {
    (step.template operator()<0, kTiles + 1>(), ...);
  }(std::make_integer_sequence<int, kSharedTiles - 1>{});
  for (int left = kBlocks / kStep - (kSharedTiles - 1); left > 0; --left)
    step.template operator()<0, kSharedTiles>();
  [&]<int... kTiles>(std::integer_sequence<int, kTiles...>) GUFO_INLINE {
    (step.template operator()<kTiles + 1, kSharedTiles>(), ...);
  }(std::make_integer_sequence<int, kSharedTiles - 1>{});
#pragma unroll
  for (int j = 0; j < kSharedTiles; ++j)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int row = (row_tile * kTile) + (2 * l) + odd;
      const int token = ((token_tile + j) * kTile) + slot;
      if (token >= tokens)
        continue;
      const std::size_t at = (static_cast<std::size_t>(token) * rows) + row;
      if constexpr (kMatrices == 2)
        static_cast<hip_bfloat16*>(output)[at] =
            SwiGLU(sums[0][j][l], sums[1][j][l]);
      else
        static_cast<float*>(output)[at] = sums[0][j][l];
    }
}

// One row per lane by `kTokens` tokens, whose inputs are in scalar registers.
// `kParts` partial sums take turns of 16 columns. Odd tokens run one column
// late, which lets the additions of a pair of tokens dual-issue. `kHalves`
// times eight weights are loaded before the first is used.
template<int kColumns, int kParts, int kTokens, int kHalves>
__launch_bounds__(32) __global__
    void SinglesKernel(Products products,
                       const std::uint32_t* __restrict__ inputs, int tokens,
                       int starts) {
  constexpr int kBody = kHalves * 8;
  constexpr int kTileRows = kParts == 3 ? 128 : 64;
  constexpr int kWhole = kColumns / kBody * kBody;
  int wave = blockIdx.y;
  const auto [weights, output, rows] = products.Find(wave);
  const int row = (wave * 32) + threadIdx.x;
  const int token = blockIdx.x * kTokens;
  const int start = 128 * kParts * (wave * 32 / kTileRows % starts);
  const unsigned lane =
      (threadIdx.x % 16 * 16) + (threadIdx.x / 16 * kTileBytes);
  const std::uint32_t* const tokens_base =
      inputs + (static_cast<std::size_t>(token) * (kColumns / 2));
  float sums[kParts][kTokens]{};
  const auto body = [&]<int kCount>(int column) GUFO_INLINE {
    Half half[kCount];
#pragma unroll
    for (int d = 0; d < kCount; d += 2) {
      const Bytes tile =
          TileAt(weights, rows / kTile, wave * 2, (column / kTile) + (d / 2));
      half[d] = LoadHalf(tile, lane);
      half[d + 1] = LoadHalf(tile + 256, lane);
    }
#pragma unroll
    for (int d = 0; d < kCount; ++d) {
      std::uint32_t pairs[kTokens][4];
      Barrier();
#pragma unroll
      for (int j = 0; j < kTokens; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          pairs[j][c] =
              tokens_base[(column / 2) + (j * (kColumns / 2)) + (d * 4) + c];
      Barrier();
      const auto widen = [](std::uint32_t pair, int c) GUFO_INLINE {
        return __uint_as_float(c % 2 ? pair & 0xFFFF0000U : pair << 16U);
      };
      float weight[8];
#pragma unroll
      for (int c = 0; c < 8; ++c)
        weight[c] = widen(half[d][c / 2], c);
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        float input[kTokens];
        Barrier();
#pragma unroll
        for (int j = 0; j < kTokens; ++j) {
          const int c = step - (j % 2);
          if (c >= 0 && c < 8) {
            input[j] = widen(pairs[j][c / 2], c);
            OpaqueScalar(input[j]);
          }
        }
        Barrier();
#pragma unroll
        for (int j = 0; j < kTokens; ++j) {
          const int c = step - (j % 2);
          float& sum = sums[d / 2 % kParts][j];
          if (c >= 0 && c < 8)
            sum = __builtin_fmaf(input[j], weight[c], sum);
        }
      }
    }
  };
  for (int column = start; column < kWhole; column += kBody)
    body.template operator()<kHalves>(column);
  if constexpr (kWhole != kColumns)
    body.template operator()<(kColumns - kWhole) / 8>(kWhole);
  for (int column = 0; column < start; column += kBody)
    body.template operator()<kHalves>(column);
#pragma unroll
  for (int j = 0; j < kTokens; ++j) {
    float sum = sums[0][j];
    if constexpr (kParts == 3)
      sum = (sum + sums[1][j]) + sums[2][j];
    if (token + j < tokens)
      output[(static_cast<std::size_t>(token + j) * rows) + row] = sum;
  }
}

#undef GUFO_INLINE

void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("tiled weights: ") + operation + ": " +
                             hipGetErrorString(status));
}

/// Calls `launch.operator()<columns>()`.
template<typename Launch>
bool ForColumns(std::size_t columns, Launch&& launch) {
  switch (columns) {
    case 1024:
      launch.template operator()<1024>();
      return true;
    case 2048:
      launch.template operator()<2048>();
      return true;
    case 4096:
      launch.template operator()<4096>();
      return true;
    case 6144:
      launch.template operator()<6144>();
      return true;
    case 7680:
      launch.template operator()<7680>();
      return true;
    default:
      return false;
  }
}

/// The start columns, 128 apart, that `columns` weights hold: a power of two.
int Starts(std::size_t columns) {
  int starts = 32;
  while (static_cast<std::size_t>(starts) * 128 > columns)
    starts /= 2;
  return starts;
}

int DivideUp(int value, int divisor) {
  return (value + divisor - 1) / divisor;
}

/// Whether SharedPairsKernel is the faster one.
template<int kColumns>
bool SharesPairs(std::size_t tokens, std::size_t rows) {
  const std::size_t least = kColumns == 2048   ? (rows >= 4096 ? 128 : 256)
                            : kColumns == 6144 ? 257
                                               : 1U << 20U;
  return tokens >= least && rows % (kTile * kSharedWaves) == 0;
}

/// FP32 products with `weights`, or the BF16 SwiGLU with those of `up`.
template<int kColumns>
void LaunchSharedPairs(const std::uint16_t* weights, const std::uint16_t* up,
                       const std::uint16_t* inputs, void* output, int tokens,
                       int rows, hipStream_t stream) {
  // The start columns of a wave's tokens must not begin again.
  constexpr int kWaveTokens = kTile * kSharedTiles;
  // The inputs of all the waves in flight must fit in the L2.
  const int range =
      DivideUp(DivideUp(tokens, DivideUp(tokens, 1024)), kWaveTokens) *
      kWaveTokens;
  for (int first = 0; first < tokens; first += range) {
    const int count = std::min(range, tokens - first);
    const auto launch = [&]<int kMatrices>() {
      SharedPairsKernel<kColumns, kMatrices>
          <<<dim3(DivideUp(count, kWaveTokens), rows / (kTile * kSharedWaves)),
             kSharedWaves * 32, 0, stream>>>(
              weights, up,
              inputs + (static_cast<std::size_t>(first) * kColumns),
              static_cast<std::byte*>(output) +
                  (static_cast<std::size_t>(first) * rows *
                   (kMatrices == 2 ? sizeof(hip_bfloat16) : sizeof(float))),
              rows, count, first / kTile, Starts(kColumns));
    };
    if (up != nullptr)
      launch.template operator()<2>();
    else
      launch.template operator()<1>();
  }
}

/// `products` from the token `first` on, and the number of waves of their rows.
std::pair<Products, int> From(Products products, int first) {
  int waves = 0;
  for (std::size_t i = 0; i < kTiledGemmMaxProducts; ++i) {
    products.output[i] += static_cast<std::size_t>(first) * products.rows[i];
    waves += products.rows[i] / 32;
  }
  return {products, waves};
}

template<int kColumns>
void LaunchPairs(const Products& products, const std::uint16_t* inputs,
                 int tokens, hipStream_t stream) {
  // The inputs of all the waves in flight must fit in the L2.
  constexpr int kRange = 320;
  const int starts = Starts(kColumns);
  const int range = static_cast<int>(
      TiledGemmTokenCapacity(DivideUp(tokens, DivideUp(tokens, kRange))));
  for (int first = 0; first < tokens; first += range) {
    const int count = std::min(range, tokens - first);
    const int tiles = DivideUp(count, kTile);
    const auto [from, waves] = From(products, first);
    const auto launch = [&]<int kTokenTiles>() {
      PairsKernel<kColumns, kTokenTiles>
          <<<dim3(DivideUp(tiles, kTokenTiles), waves), 32, 0, stream>>>(
              from, inputs + (static_cast<std::size_t>(first) * kColumns),
              count, first / kTile, starts);
    };
    // A wave cannot span the tile where the start columns begin again. Ranges
    // begin at multiples of four tiles, which only three can miss.
    const int whole = starts - (first / kTile % starts);
    const bool threes =
        whole >= tiles || whole % 3 == 0 || starts * 128 == kColumns;
    if (tiles == 1)
      launch.template operator()<1>();
    else if (tiles == 2)
      launch.template operator()<2>();
    else if (threes && DivideUp(tiles, 3) * 3 < DivideUp(tiles, 4) * 4)
      launch.template operator()<3>();
    else
      launch.template operator()<4>();
  }
}

template<int kColumns>
void LaunchSingles(const Products& products, const std::uint16_t* inputs,
                   int tokens, bool of_three, hipStream_t stream) {
  // The inputs of all the waves in flight must fit in the L2.
  constexpr int kRange = kColumns > 2048 ? 128 : 160;
  const int ranges = DivideUp(tokens, kRange);
  const int range = DivideUp(DivideUp(tokens, ranges), kTile) * kTile;
  for (int first = 0; first < tokens; first += range) {
    const int count = std::min(range, tokens - first);
    const auto [from, waves] = From(products, first);
    const auto launch = [&]<int kParts, int kTokens, int kHalves>() {
      SinglesKernel<kColumns, kParts, kTokens, kHalves>
          <<<dim3(DivideUp(count, kTokens), waves), 32, 0, stream>>>(
              from,
              reinterpret_cast<const std::uint32_t*>(
                  inputs + (static_cast<std::size_t>(first) * kColumns)),
              count, Starts(kColumns / kParts));
    };
    // More tokens per wave read less through the L2, fewer keep more weights
    // in flight.
    const bool wide =
        kColumns > 2048 ? count > 64 : of_three && products.rows[0] >= 6144;
    if (of_three && wide)
      launch.template operator()<3, 16, 6>();
    else if (of_three)
      launch.template operator()<3, 8, 12>();
    else if (wide)
      launch.template operator()<1, 16, 8>();
    else
      launch.template operator()<1, 8, 8>();
  }
}

bool Covers(std::size_t batch, std::size_t rows, std::size_t columns,
            const void* inputs) {
  return batch != 0 && batch <= 1U << 20U && SupportsTiledGemm(rows, columns) &&
         reinterpret_cast<std::uintptr_t>(inputs) % 16 == 0;
}

}  // namespace

bool SupportsTiledGemm(std::size_t rows, std::size_t columns) {
  return rows != 0 && rows % 32 == 0 && rows <= 1U << 20U &&
         ForColumns(columns, []<int>() {});
}

bool TiledWeights::Tile(std::span<const PackedSource> sources,
                        hipStream_t stream) {
  std::size_t largest = 0;
  for (const PackedSource& source : sources) {
    if (!SupportsTiledGemm(source.rows, source.columns) ||
        reinterpret_cast<std::uintptr_t>(source.weights_bfloat16) % 16 != 0)
      return false;
    largest = std::max(largest, source.rows * source.columns * 2);
  }
  void* rows = nullptr;
  if (hipMalloc(&rows, largest) != hipSuccess)
    return false;
  const std::unique_ptr<void, decltype(&hipFree)> release(rows, &hipFree);
  for (const PackedSource& source : sources) {
    RequireHip(hipMemcpyAsync(rows, source.weights_bfloat16,
                              source.rows * source.columns * 2,
                              hipMemcpyDeviceToDevice, stream),
               "copy rows");
    TileRowsKernel<<<static_cast<unsigned>(source.rows), 256, 0, stream>>>(
        static_cast<const uint4*>(rows),
        static_cast<uint4*>(const_cast<void*>(source.weights_bfloat16)),
        static_cast<int>(source.rows), static_cast<int>(source.columns / 8));
  }
  RequireHip(hipStreamSynchronize(stream), "tile");
  RequireHip(hipGetLastError(), "launch");
  for (const PackedSource& source : sources)
    matrices_.insert(source.weights_bfloat16);
  return true;
}

bool LaunchTiledGemm(std::span<const TiledProduct> products,
                     const void* inputs_bfloat16, std::size_t batch,
                     std::size_t columns, TiledGemmOrder order,
                     hipStream_t stream) {
  if (products.empty() || products.size() > kTiledGemmMaxProducts)
    return false;
  for (const TiledProduct& product : products)
    if (!Covers(batch, product.rows, columns, inputs_bfloat16))
      return false;
  // Short launches gain the most from having one end instead of three. Large
  // matrices, or many tokens that take single columns, lose more by the waves
  // of all of them reading different weights at once.
  constexpr std::size_t kMostRows = 4096;
  std::size_t all = 0;
  for (const TiledProduct& product : products)
    all += product.rows;
  if (products.size() > 1 &&
      (all > kMostRows || order == TiledGemmOrder::kSingles)) {
    for (const TiledProduct& product : products)
      (void)LaunchTiledGemm(std::span(&product, 1), inputs_bfloat16, batch,
                            columns, order, stream);
    return true;
  }
  const auto* inputs = static_cast<const std::uint16_t*>(inputs_bfloat16);
  const int tokens = static_cast<int>(batch);
  return ForColumns(columns, [&]<int kColumns>() {
    Products rest{};
    int count = 0;
    for (const TiledProduct& product : products) {
      const int rows = static_cast<int>(product.rows);
      if (order == TiledGemmOrder::kPairs &&
          SharesPairs<kColumns>(batch, product.rows)) {
        LaunchSharedPairs<kColumns>(
            static_cast<const std::uint16_t*>(product.weights), nullptr, inputs,
            product.output, tokens, rows, stream);
        continue;
      }
      rest.weights[count] = product.weights;
      rest.output[count] = product.output;
      rest.rows[count++] = rows;
    }
    if (count == 0)
      return;
    if (order == TiledGemmOrder::kPairs)
      LaunchPairs<kColumns>(rest, inputs, tokens, stream);
    else
      LaunchSingles<kColumns>(rest, inputs, tokens,
                              order == TiledGemmOrder::kSinglesOfThree, stream);
  });
}

bool LaunchTiledSwiGLU(const void* gate_tiled, const void* up_tiled,
                       const void* inputs_bfloat16, void* output_bfloat16,
                       std::size_t batch, std::size_t rows, std::size_t columns,
                       hipStream_t stream) {
  if (!Covers(batch, rows, columns, inputs_bfloat16))
    return false;
  bool launched = false;
  (void)ForColumns(columns, [&]<int kColumns>() {
    launched = batch >= 192 && SharesPairs<kColumns>(batch, rows);
    if (launched)
      LaunchSharedPairs<kColumns>(
          static_cast<const std::uint16_t*>(gate_tiled),
          static_cast<const std::uint16_t*>(up_tiled),
          static_cast<const std::uint16_t*>(inputs_bfloat16), output_bfloat16,
          static_cast<int>(batch), static_cast<int>(rows), stream);
  });
  return launched;
}

}  // namespace gufo::qwen::eager
