#include <algorithm>
#include <cmath>

#include "src/models/nemochonk_nano/vision/nemochonk_vision_kernels.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_wmma.hpp"

namespace gufo::models::nemochonk::vision::ops {
namespace {
constexpr unsigned kThreads = 256;
constexpr int kUnits = kHeadDim / 8;  // A head has 16 units of 8 channels.
constexpr float kEps = 1e-5F;

dim3 Blocks(std::size_t elements) {
  return dim3(static_cast<std::uint32_t>((elements + kThreads - 1) / kThreads));
}

// The source row of a packed channel.
__device__ __forceinline__ unsigned SourceChannel(unsigned channel,
                                                  Weights kind) {
  // The eight channels of a unit are the first halves of four rotary pairs,
  // then the second ones.
  if (kind == Weights::kQkv && channel < 2 * kHidden)
    return channel / 8 * 8 + channel % 4 * 2 + channel % 8 / 4;
  if (kind == Weights::kGated)
    return channel / 64 * 32 + channel % 32 + channel % 64 / 32 * kFfn;
  return channel;
}

__device__ __forceinline__ float ToFloat(std::uint16_t bf16) {
  return __uint_as_float(unsigned{bf16} << 16U);
}
__device__ __forceinline__ float ToFloat(float x) {
  return x;
}

template<class T>
__global__ void PackWeights(const T* weight, std::uint16_t* packed,
                            unsigned channels, unsigned inner,
                            unsigned source_inner, Weights kind) {
  const std::size_t i = std::size_t{blockIdx.x} * kThreads + threadIdx.x;
  if (i >= std::size_t{channels} * inner)
    return;
  const unsigned element = i % 8, slot = i / 8 % 16, half = i / 128 % 2;
  const unsigned tile = i / 256 % (channels / 16);
  unsigned k = i / 256 / (channels / 16) * 16 + half * 8 + element;
  // Values are the second operand of their projection.
  const bool value = kind == Weights::kQkv && tile * 16 >= 2 * kHidden;
  const unsigned channel =
      SourceChannel(tile * 16 + (value ? slot : Swizzle(slot)), kind);
  if (kind == Weights::kMerger)
    k = k % kHidden * 4 + k / kHidden;
  const float scale = kind == Weights::kDown ? 1 / kGatedScale : 1;
  reinterpret_cast<_Float16*>(packed)[i] = static_cast<_Float16>(
      k < source_inner
          ? ToFloat(weight[std::size_t{channel} * source_inner + k]) * scale
          : 0.0F);
}

__global__ void Patches(const float* pixels, const PatchPosition* patches,
                        std::uint16_t* output, Rows rows, unsigned height,
                        unsigned width) {
  constexpr unsigned kRuns = kPatchInner / 8;
  const unsigned i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= rows.count * kRuns)
    return;
  const unsigned row = i / kRuns, run = i % kRuns;
  const PatchPosition patch = patches[rows.first + row];
  Sums x;
#pragma unroll
  for (unsigned z = 0; z < 8; ++z) {
    const unsigned k = run * 8 + z, sample = k % (kPatchSize * kPatchSize);
    const unsigned y0 = patch.y * kPatchSize + sample / kPatchSize;
    const unsigned x0 = patch.x * kPatchSize + sample % kPatchSize;
    x[z] = k < kPatchDim
               ? pixels[(std::size_t{k / (kPatchSize * kPatchSize)} * height +
                         y0) *
                            width +
                        x0]
               : 0.0F;
  }
  const unsigned target = rows.first + row;
  *reinterpret_cast<Half*>(
      output + (run / 2 * std::size_t{rows.total} + target / 16 * 16) * 16 +
      run % 2 * 128 + target % 16 * 8) = Pack(x);
}

// A projection computes tiles of WR * 16 channels by WT * 16 rows. WK waves
// split the inner dimension of a tile: a wave alone would mostly wait for its
// next operands, and short waves fill the GPU evenly. The split does not depend
// on the rows, so that neither do the sums of a row. A work group holds WM
// such tiles, which share their rows; blockIdx.z continues blockIdx.x, and may
// leave work groups past the last row.
struct Tile {
  int channel, row, part;
  bool inside;
};
template<int WM, int WK, int WR, int WT>
__device__ __forceinline__ Tile WaveTile(int rows, int channels) {
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int row = (blockIdx.z * gridDim.x + blockIdx.x) * WT * 16;
  const int channel = (blockIdx.y * WM + wave / WK) * WR * 16;
  return {channel, row, wave % WK, row < rows && channel < channels};
}
// Whether this wave has the complete sums of a fragment of the tile.
template<int WK, int WR>
__device__ __forceinline__ bool Owns(int part, int i, int j) {
  return (j * WR + i) % WK == part;
}
// Adds up the parts of every fragment of the tile in the wave that owns it.
template<int WM, int WK, int WR, int WT>
__device__ __forceinline__ void Combine(int part, Sums (&sum)[WR][WT]) {
  if constexpr (WK > 1) {
    __shared__ Values shared[WM][WK][WR][2][32];
    const int tile = threadIdx.x / 32 / WK, lane = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < WR; ++i)
        if (!Owns<WK, WR>(part, i, j)) {
          shared[tile][part][i][0][lane] = sum[i][j].s0123;
          shared[tile][part][i][1][lane] = sum[i][j].s4567;
        }
      SynchronizeShared();
#pragma unroll
      for (int i = 0; i < WR; ++i)
        if (Owns<WK, WR>(part, i, j))
#pragma unroll
          for (int k = 1; k < WK; ++k) {
            const auto& other = shared[tile][(part + k) % WK][i];
            sum[i][j].s0123 += other[0][lane];
            sum[i][j].s4567 += other[1][lane];
          }
      if (j + 1 < WT)
        SynchronizeShared();
    }
  }
}

// sum[i][j] = weight[channel + i * 16 ...] * input[row + j * 16 ...]. A lane
// gets eight adjacent channels of one row, or, transposed, eight adjacent rows
// of one channel. A wave refills every operand register right after its last
// use, so that loads run ahead of the products.
template<int WM, int WK, bool Transposed, int WR, int WT, class LoadInput>
__device__ __forceinline__ void Multiply(Bytes w, const Tile& tile,
                                         int channels, int inner,
                                         const LoadInput& fragment,
                                         Sums (&sum)[WR][WT]) {
  const int slot = threadIdx.x % 16;
  const int steps = inner / 16;
  const int begin = steps * tile.part / WK, end = steps * (tile.part + 1) / WK;
  w += std::size_t(begin) * channels * 32;
  unsigned weight_offset = tile.channel * 32 + slot * 16;
  Fragment a[WR], b[WT];
  const auto load_weight = [&](int i) {
    Barrier();
    OpaqueVector(weight_offset);
    a[i] = LoadFragment(w + i * kFragmentBytes, weight_offset);
    Barrier();
  };
  const auto load_input = [&](int step, int j) {
    Barrier();
    b[j] = fragment(step, j);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < WR; ++i)
    load_weight(i);
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_input(begin, j);
  for (int step = begin; step < end; ++step) {
    // The last block reloads itself.
    const bool more = step + 1 < end;
    if (more)
      w += channels * 32;
    OpaqueScalar(w);
    Repeat<WT>([&](auto j) {
      Repeat<WR>([&](auto i) {
        // One bank each for the weights, the input and the sums.
        constexpr int kWeights = 16 + i * 8;
        constexpr int kInputs = 17 + (WR + j) * 8;
        constexpr int kSums = 18 + (WR * (j + 1) + WT + i) * 8;
        if constexpr (Transposed)
          Product<kInputs, kWeights, kSums>(b[j], a[i], sum[i][j]);
        else
          Product<kWeights, kInputs, kSums>(a[i], b[j], sum[i][j]);
        if (j == WT - 1)
          load_weight(i);
      });
      load_input(more ? step + 1 : step, j);
    });
  }
  Combine<WM, WK>(tile.part, sum);
}

// `row` counts from the first of `rows`.
template<int WM, int WK, bool Transposed, int WR, int WT>
__device__ __forceinline__ void MultiplyPacked(const std::uint16_t* weight,
                                               const std::uint16_t* input,
                                               Rows rows, const Tile& tile,
                                               int channels, int inner,
                                               Sums (&sum)[WR][WT]) {
  const unsigned slot = threadIdx.x % 16;
  const int stride = rows.total * 32;
  int at = inner / 16 * tile.part / WK;
  Bytes x =
      (Bytes)input + (rows.first + tile.row) * 32 + std::size_t(at) * stride;
  unsigned offset = (Transposed ? Swizzle(slot) : slot) * 16;
  const auto fragment = [&](int step, int j) {
    if (step != at) {
      x += stride;
      at = step;
    }
    if (j == 0)
      OpaqueScalar(x);
    OpaqueVector(offset);
    return LoadFragment(x + j * kFragmentBytes, offset);
  };
  Multiply<WM, WK, Transposed>((Bytes)weight, tile, channels, inner, fragment,
                               sum);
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
// Eight columns of a row of the residual, at the HiddenIndex of the first one.
__device__ __forceinline__ Sums LoadHidden(const float* at) {
  const Values low = *reinterpret_cast<const Values*>(at);
  const Values high = *reinterpret_cast<const Values*>(at + 64);
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
}
__device__ __forceinline__ void StoreHidden(float* at, Sums x) {
  *reinterpret_cast<Values*>(at) = x.s0123;
  *reinterpret_cast<Values*>(at + 64) = x.s4567;
}

template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK *
                             32) void Projection(const std::uint16_t* weight,
                                                 const std::uint16_t* input,
                                                 Rows rows, float* output,
                                                 int channels, int inner) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, channels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, channels, inner,
                                sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int t = tile.row + j * 16 + slot;
      if (t < static_cast<int>(rows.count) && Owns<WK, WR>(tile.part, i, j))
        Store(output + std::size_t(t) * channels + c, sum[i][j]);
    }
  }
}

// Writes a projection to the rows of the residual from `first` on, or adds it.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK *
                             32) void Residual(const std::uint16_t* weight,
                                               const std::uint16_t* input,
                                               Rows rows, float* hidden,
                                               int first, int inner, bool add) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, kHidden);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, kHidden, inner, sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      float* at = hidden + HiddenIndex(first + tile.row + j * 16 + slot, c);
      StoreHidden(at, add ? sum[i][j] + LoadHidden(at) : sum[i][j]);
    }
  }
}

// A work group normalizes sixteen rows, which its eight waves keep in
// registers: in place, or into packed activations.
template<bool InPlace>
__global__ __launch_bounds__(256) void Normalize(float* hidden,
                                                 const float* weight,
                                                 std::uint16_t* output,
                                                 Rows rows, bool merge) {
  constexpr int kRuns = kHidden / 8 / 16;
  __shared__ Values shares[16][4];
  const int row = rows.first + blockIdx.x * 16 + threadIdx.x % 16;
  const int part = threadIdx.x / 16;  // Every 16th run of 8 channels.
  Sums x[kRuns];
  Sums sum = 0.0F;
#pragma unroll
  for (int i = 0; i < kRuns; ++i)
    x[i] = LoadHidden(hidden + HiddenIndex(row, (i * 16 + part) * 8));
#pragma unroll
  for (int i = 0; i < kRuns; ++i)
    sum += x[i] * x[i];
  reinterpret_cast<float*>(shares[row % 16])[part] =
      ((sum[0] + sum[1]) + (sum[2] + sum[3])) +
      ((sum[4] + sum[5]) + (sum[6] + sum[7]));
  SynchronizeShared();
  const Values t = (shares[row % 16][0] + shares[row % 16][1]) +
                   (shares[row % 16][2] + shares[row % 16][3]);
  const float scale =
      rsqrtf(((t.x + t.y) + (t.z + t.w)) * (1.0F / kHidden) + kEps);
  const int target = merge ? row / 4 : row;
  const int first = merge ? row % 4 * (kHidden / 8) : 0;
  const std::size_t total = merge ? PaddedRows(rows.total / 4) : rows.total;
#pragma unroll
  for (int i = 0; i < kRuns; ++i) {
    const int run = i * 16 + part, unit = first + run;
    const Sums y = x[i] * scale * LoadSums(weight + run * 8);
    if constexpr (InPlace)
      StoreHidden(hidden + HiddenIndex(row, run * 8), y);
    else
      *reinterpret_cast<Half*>(output +
                               (unit / 2 * total + target / 16 * 16) * 16 +
                               unit % 2 * 128 + target % 16 * 8) = Pack(y);
  }
}

// GELU's tanh form is x / (1 + 2^(-2 log2(e) sqrt(2 / pi) (x + a x^3))).
__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kLinear = -2.30220820F, kCubic = kLinear * 0.044715F;
  const float square = x * x;
  const float exponent = x * fmaf(kCubic, square, kLinear);
  return x * __builtin_amdgcn_rcpf(1.0F + __builtin_amdgcn_exp2f(exponent));
}
__device__ __forceinline__ float Silu(float x) {
  constexpr float kLog2e = 1.4426950408889634F;
  return x * __builtin_amdgcn_rcpf(1.0F + __builtin_amdgcn_exp2f(x * -kLog2e));
}

// Where eight channels of a row go in packed activations.
__device__ __forceinline__ Half* PackedRun(std::uint16_t* output,
                                           std::size_t total, int channel,
                                           int row) {
  return reinterpret_cast<Half*>(output +
                                 (channel / 16 * total + row / 16 * 16) * 16 +
                                 channel % 16 / 8 * 128 + row % 16 * 8);
}

template<int WM, int WK, int WR, int WT, Activation Kind>
__global__ __launch_bounds__(WM * WK * 32) void Activated(
    const std::uint16_t* weight, const std::uint16_t* input, Rows rows,
    std::uint16_t* output, int channels, int inner) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, channels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, channels, inner,
                                sum);
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      Sums x = sum[i][j];
      if constexpr (Kind == Activation::kGeluTanh)
#pragma unroll
        for (int z = 0; z < 8; ++z)
          x[z] = GeluTanh(x[z]);
      *PackedRun(output, PaddedRows(rows.count),
                 tile.channel + i * 16 + half * 8, tile.row + j * 16 + slot) =
          Pack(x);
    }
}

// The upper half of a tile's channels gates nothing: it is what the lower half
// gates.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK *
                             32) void Gated(const std::uint16_t* weight,
                                            const std::uint16_t* input,
                                            Rows rows, std::uint16_t* output) {
  static_assert(WR == 4 && WK <= 2);  // Both halves belong to the same wave.
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, 2 * kFfn);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, 2 * kFfn, kHidden,
                                sum);
#pragma unroll
  for (int i = 0; i < WR / 2; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      Sums x = sum[i][j];
#pragma unroll
      for (int z = 0; z < 8; ++z)
        x[z] = Silu(x[z]) * kGatedScale;
      *PackedRun(output, PaddedRows(rows.count),
                 tile.channel / 2 + i * 16 + half * 8,
                 tile.row + j * 16 + slot) = Pack(x * sum[i + WR / 2][j]);
    }
}

// Queries, keys and values. Queries and keys are [head][row/16][8] fragments of
// [row%16][channel], values the same transposed. In channels c%16 >= 8 of the
// values, the last eight rows of a fragment come before the first eight.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK *
                             32) void Qkv(const std::uint16_t* weight,
                                          const std::uint16_t* input,
                                          const PatchPosition* patches,
                                          const float* rotary,
                                          std::uint16_t* qkv, Rows rows) {
  constexpr int kChannels = 3 * kHidden, kKeys = kHidden, kValues = 2 * kHidden;
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, kChannels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  const auto fragments = [&](int unit) {
    return qkv + unit / kUnits * std::size_t{rows.total} * kHeadDim +
           tile.row * kHeadDim + unit % kUnits / 2 * 256;
  };
  Sums sum[WR][WT]{};
  if (tile.channel >= kValues) {
    MultiplyPacked<WM, WK, true>(weight, input, rows, tile, kChannels, kHidden,
                                 sum);
#pragma unroll
    for (int i = 0; i < WR; ++i) {
      const int c = tile.channel + i * 16 + slot, upper = c % 16 / 8;
      std::uint16_t* target = fragments(c / 8) + c % 16 * 8;
#pragma unroll
      for (int j = 0; j < WT; ++j)
        if (Owns<WK, WR>(tile.part, i, j))
          *reinterpret_cast<Half*>(target + j * 16 * kHeadDim +
                                   (half ^ upper) * 128) = Pack(sum[i][j]);
    }
    return;
  }
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, kChannels, kHidden,
                                sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
    const int role = c >= kKeys, unit = c / 8 % kUnits;
    std::uint16_t* target = fragments(c / 8) + half * 128 + slot * 8;
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      // The first 32 rotary pairs of a head turn by the patch's row, the others
      // by its column.
      const PatchPosition patch = patches[tile.row + j * 16 + slot];
      const int axis = unit / (kUnits / 2);
      const int position = (role * 2 + axis) * static_cast<int>(kMaxPatchSide) +
                           (axis == 0 ? patch.y : patch.x);
      const Sums turn = LoadSums(
          rotary + (position * (kUnits / 2) + unit % (kUnits / 2)) * 8);
      const Sums v = sum[i][j];
      Sums turned;
      turned.s0123 = v.s0123 * turn.s0123 - v.s4567 * turn.s4567;
      turned.s4567 = v.s4567 * turn.s0123 + v.s0123 * turn.s4567;
      *reinterpret_cast<Half*>(target + j * 16 * kHeadDim) = Pack(turned);
    }
  }
}

// Attention of 32 queries of a head over all keys, by a pair of waves: each has
// half of the head's channels, in registers for the queries and the results, so
// that every fragment of keys or values serves two products. A wave starts the
// scores of one half of the queries and finishes those that the other wave
// started, computes their weights, and shares these.
//
// The softmax runs in one pass over the keys: weights are 2^(score - base),
// where a query's base moves up, and scales its results down, whenever a weight
// would leave FP16's range. Scores start from -base.
__global__ __launch_bounds__(64) void Attention(const std::uint16_t* qkv,
                                                std::uint16_t* output,
                                                Rows image) {
  constexpr int kColumns = kHeadDim / 16 / 2;  // Fragments of a wave's half.
  constexpr int kTileBytes = 2 * kColumns * kFragmentBytes;
  constexpr float kLargest = 32768.0F, kMoved = 7.0F;
  // Registers of the operands: fragments of keys or values, queries, results,
  // scores and weights, with the operands of a product in different banks.
  constexpr int kRing = 0, kQueries = kRing + kColumns * 8 + 1;
  constexpr int kResults = kQueries + 2 * kColumns * 8 + 1;
  constexpr int kScores = kResults + 2 * kColumns * 8;
  constexpr int kWeights = kScores + 8 + 3;
  __shared__ Values started[2][2][32];
  __shared__ Half shared_weights[2][32];
  __shared__ float shared_move[2][32];
  const int lane = threadIdx.x % 32, slot = lane % 16, half = lane / 16;
  const int part = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int other = 1 - part;
  const int rows = image.count;
  const int query = blockIdx.x * 32;
  if (query >= rows)
    return;
  const int head = blockIdx.y;
  const std::size_t head_bytes = HeadBytes(image.total);
  const Bytes heads = (Bytes)qkv + head * head_bytes +
                      std::size_t{image.first} * kHeadDim * 2 +
                      part * kColumns * kFragmentBytes;
  const Bytes queries = heads + std::size_t(query) * kHeadDim * 2;
  Bytes keys = heads + kHeads * head_bytes;
  Bytes values = keys + kHeads * head_bytes;
  unsigned offset = slot * 16, swizzled = Swizzle(slot) * 16;
  // Index 0 is for the queries whose scores this wave starts, 1 for those that
  // it finishes.
  const int group[2] = {part, other};
  Fragment ring[kColumns], q[2][kColumns];
  Sums result[2][kColumns]{};
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int d = 0; d < kColumns; ++d) {
      Barrier();
      OpaqueVector(offset);
      q[u][d] = LoadFragment(
          queries + group[u] * kTileBytes + d * kFragmentBytes, offset);
      Barrier();
    }
  const auto load = [&](Bytes tile, int d) {
    Barrier();
    if (d == 0)
      OpaqueScalar(tile);
    OpaqueVector(swizzled);
    ring[d] = LoadFragment(tile + d * kFragmentBytes, swizzled);
    Barrier();
  };
#pragma unroll
  for (int d = 0; d < kColumns; ++d)
    load(keys, d);
  const int tiles = (rows + 15) / 16;
  float base[2]{}, total = 0;
  for (int tile = 0; tile < tiles; ++tile) {
    Sums score = -base[0];
    Repeat<kColumns>([&](auto d) {
      Product<kRing + d * 8, kQueries + d * 8, kScores>(ring[d], q[0][d],
                                                        score);
    });
    started[part][0][lane] = score.s0123;
    started[part][1][lane] = score.s4567;
    SynchronizeShared();
    score.s0123 = started[other][0][lane];
    score.s4567 = started[other][1][lane];
    Repeat<kColumns>([&](auto d) {
      Product<kRing + d * 8, kQueries + (kColumns + d) * 8, kScores>(
          ring[d], q[1][d], score);
      load(values, d);
    });
    values += kTileBytes;
    // The last tile reloads itself.
    if (tile + 1 < tiles)
      keys += kTileBytes;
    const int left = rows - tile * 16 - half * 8;
    if (tile + 1 == tiles) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i >= left)
          score[i] = -INFINITY;
    }
    Half weight;
    float sum;
    const auto weigh = [&] {
      sum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        weight[i] = PackDown(__builtin_amdgcn_exp2f(score[2 * i]),
                             __builtin_amdgcn_exp2f(score[2 * i + 1]));
        sum = AddHalves(sum, weight[i]);
      }
    };
    weigh();
    float move = 0;
    if (tile == 0 || __builtin_amdgcn_ballot_w32(!(sum < kLargest)) != 0) {
      // The other half of the wave has the other keys of these queries.
      const float most = fmaxf(sum, Exchange(sum));
      float top =
          fmaxf(fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3])),
                fmaxf(fmaxf(score[4], score[5]), fmaxf(score[6], score[7])));
      top = fmaxf(top, Exchange(top));
      if (tile == 0 || !(most < kLargest))
        move = kMoved - floorf(top);
      score += move;
      weigh();
    }
    shared_weights[other][lane] = weight;
    shared_move[other][lane] = move;
    SynchronizeShared();
    Fragment weights[2];
    weights[0] =
        Join(shared_weights[part][lane], shared_weights[part][lane ^ 16]);
    weights[1] = Join(weight, shared_weights[other][lane ^ 16]);
    const float moves[2] = {shared_move[part][lane], move};
    if (__builtin_amdgcn_ballot_w32(moves[0] != 0 || moves[1] != 0) != 0) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        base[u] -= moves[u];
        // The base only grows, but for the first tile, which has no sums yet.
        const float scale = __builtin_amdgcn_exp2f(fminf(moves[u], 0.0F));
        if (u == 1)
          total *= scale;
#pragma unroll
        for (int d = 0; d < kColumns; ++d)
          result[u][d] *= scale;
      }
    }
    total += sum;
    Repeat<kColumns>([&](auto d) {
      Repeat<2>([&](auto u) {
        Product<kRing + d * 8, kWeights + u * 8,
                kResults + (u * kColumns + d) * 8>(ring[d], weights[u],
                                                   result[u][d]);
      });
      load(keys, d);
    });
  }
  SynchronizeShared();
  shared_move[other][lane] = total;
  SynchronizeShared();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const float reciprocal =
        1.0F / (shared_move[group[u]][lane] + shared_move[group[u]][lane ^ 16]);
#pragma unroll
    for (int d = 0; d < kColumns; ++d) {
      const Sums x = result[u][d];
      *PackedRun(output, image.total,
                 head * kHeadDim + (part * kColumns + d) * 16 + half * 8,
                 image.first + query + group[u] * 16 + slot) =
          Half{PackProducts(x[0], x[1], reciprocal),
               PackProducts(x[2], x[3], reciprocal),
               PackProducts(x[4], x[5], reciprocal),
               PackProducts(x[6], x[7], reciprocal)};
    }
  }
}

// Work groups start in x, y, z order: passes over a few thousand rows keep
// their input in the 32 MiB system-level cache while the channels advance.
dim3 Grid(std::uint32_t rows, std::uint32_t channels, std::uint32_t inner,
          std::uint32_t group_channels) {
  constexpr std::uint32_t kPassBytes = 16U << 20U;
  const std::uint32_t columns = PaddedRows(rows) / 64;
  const std::uint32_t limit = kPassBytes / (inner * 2U * 64U);
  const std::uint32_t passes = std::max(1U, (columns + limit / 2U) / limit);
  return dim3((columns + passes - 1U) / passes,
              (channels + group_channels - 1U) / group_channels, passes);
}
}  // namespace

void LaunchPackWeights(const std::uint16_t* bf16, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       Weights kind, hipStream_t stream) {
  PackWeights<<<Blocks(std::size_t{channels} * inner), kThreads, 0, stream>>>(
      bf16, packed, channels, inner, inner, kind);
}
void LaunchPackWeights(const float* weight, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       std::uint32_t source_inner, Weights kind,
                       hipStream_t stream) {
  PackWeights<<<Blocks(std::size_t{channels} * inner), kThreads, 0, stream>>>(
      weight, packed, channels, inner, source_inner, kind);
}

void FillRotary(float* rotary) {
  // precompute_freqs_cis_2d in FP32: the frequencies are 1 / theta^(2m / 128),
  // rows take the even m and columns the odd ones. Scores are in units of
  // log2(e) / sqrt(128), so that a key weighs 2^(query * key).
  const float scale =
      1.4426950408889634F / std::sqrt(static_cast<float>(kHeadDim));
  for (unsigned role = 0; role < 2; ++role)
    for (unsigned axis = 0; axis < 2; ++axis)
      for (unsigned position = 0; position < kMaxPatchSide; ++position)
        for (unsigned pair = 0; pair < kHeadDim / 4; ++pair) {
          const float frequency =
              1.0F /
              std::pow(10000.0F, static_cast<float>(2 * (2 * pair + axis)) /
                                     static_cast<float>(kHeadDim));
          const float angle = static_cast<float>(position) * frequency;
          float* at =
              rotary +
              ((role * 2 + axis) * kMaxPatchSide + position) * (kHeadDim / 2) +
              pair / 4 * 8 + pair % 4;
          at[0] = std::cos(angle) * (role == 0 ? 1.0F : scale);
          at[4] = std::sin(angle) * (role == 0 ? 1.0F : scale);
        }
}

void LaunchPatches(const float* pixels, const PatchPosition* patches,
                   std::uint16_t* output, Rows rows, std::uint32_t height,
                   std::uint32_t width, hipStream_t stream) {
  Patches<<<Blocks(std::size_t{rows.count} * (kPatchInner / 8)), kThreads, 0,
            stream>>>(pixels, patches, output, rows, height, width);
}

void LaunchNorm(const float* hidden, const float* weight, std::uint16_t* output,
                Rows rows, bool merge, hipStream_t stream) {
  Normalize<false><<<(rows.count + 15) / 16, 256, 0, stream>>>(
      const_cast<float*>(hidden), weight, output, rows, merge);
}
void LaunchNorm(float* hidden, const float* weight, Rows rows,
                hipStream_t stream) {
  Normalize<true><<<(rows.count + 15) / 16, 256, 0, stream>>>(
      hidden, weight, nullptr, rows, false);
}

void LaunchQkv(const std::uint16_t* weight, const std::uint16_t* input,
               const PatchPosition* patches, const float* rotary, void* qkv,
               std::uint32_t rows, hipStream_t stream) {
  Qkv<1, 4, 4, 4><<<Grid(rows, 3 * kHidden, kHidden, 64), 128, 0, stream>>>(
      weight, input, patches, rotary, static_cast<std::uint16_t*>(qkv),
      Rows{0, rows, rows});
}

void LaunchAttention(const void* qkv, std::uint16_t* output, Rows image,
                     hipStream_t stream) {
  Attention<<<dim3((image.count + 31) / 32, kHeads), 64, 0, stream>>>(
      static_cast<const std::uint16_t*>(qkv), output, image);
}

void LaunchGated(const std::uint16_t* weight, const std::uint16_t* input,
                 Rows rows, std::uint16_t* output, hipStream_t stream) {
  Gated<2, 2, 4, 4>
      <<<Grid(rows.count, 2 * kFfn, kHidden, 128), 128, 0, stream>>>(
          weight, input, rows, output);
}

void LaunchActivated(const std::uint16_t* weight, const std::uint16_t* input,
                     Rows rows, std::uint16_t* output, std::uint32_t channels,
                     std::uint32_t inner, Activation activation,
                     hipStream_t stream) {
  const dim3 grid = Grid(rows.count, channels, inner, 128);
  if (activation == Activation::kGeluTanh)
    Activated<2, 2, 4, 4, Activation::kGeluTanh><<<grid, 128, 0, stream>>>(
        weight, input, rows, output, channels, inner);
  else
    Activated<2, 2, 4, 4, Activation::kNone><<<grid, 128, 0, stream>>>(
        weight, input, rows, output, channels, inner);
}

void LaunchResidual(const std::uint16_t* weight, const std::uint16_t* input,
                    Rows rows, float* hidden, std::uint32_t first,
                    std::uint32_t inner, bool add, hipStream_t stream) {
  Residual<1, 4, 4, 4>
      <<<Grid(rows.count, kHidden, inner, 64), 128, 0, stream>>>(
          weight, input, rows, hidden, first, inner, add);
}

void LaunchProjection(const std::uint16_t* weight, const std::uint16_t* input,
                      Rows rows, float* output, std::uint32_t channels,
                      std::uint32_t inner, hipStream_t stream) {
  Projection<1, 4, 4, 4>
      <<<Grid(rows.count, channels, inner, 64), 128, 0, stream>>>(
          weight, input, rows, output, channels, inner);
}

}  // namespace gufo::models::nemochonk::vision::ops
