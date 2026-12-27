#include <algorithm>

#include "src/families/qwen/vision/kernels.hip.hpp"
#include "src/families/qwen/vision/wmma.hip.hpp"

namespace gufo::models::qwen::vision::ops {
namespace {
constexpr unsigned kThreads = 256;
constexpr int kUnits = kHeadDim / 8;  // A head has nine units of 8 channels.
// Keys take log2(e) / sqrt(72), so that a key weighs 2^(query * key).
constexpr float kKeyScale = 0.17002324F;

dim3 Blocks(std::size_t elements) {
  return dim3(static_cast<std::uint32_t>((elements + kThreads - 1) / kThreads));
}

// Where the channel of a packed query or key comes from. The eight channels of
// unit u are the first halves of the rotary pairs 4u to 4u + 3, then the
// second ones.
__device__ __forceinline__ unsigned QkvChannel(unsigned channel) {
  if (channel >= 2 * kHidden)
    return channel;
  const unsigned unit = channel % kHidden / 8, z = channel % 8;
  return channel / kHidden * kHidden + unit / kUnits * kHeadDim +
         unit % kUnits * 4 + z % 4 + z / 4 * (kHeadDim / 2);
}

__device__ __forceinline__ float ToFloat(std::uint16_t bf16) {
  return __uint_as_float(unsigned{bf16} << 16U);
}
__device__ __forceinline__ float ToFloat(float x) {
  return x;
}

template<class T>
__global__ void PackWeights(const T* weight, std::uint16_t* packed,
                            unsigned channels, unsigned inner, bool qkv) {
  const unsigned padded = PaddedChannels(channels);
  const std::size_t i = std::size_t{blockIdx.x} * kThreads + threadIdx.x;
  if (i >= std::size_t{padded} * inner)
    return;
  const unsigned element = i % 8, slot = i / 8 % 16, half = i / 128 % 2;
  const unsigned tile = i / 256 % (padded / 16);
  const unsigned k = i / 256 / (padded / 16) * 16 + half * 8 + element;
  // Values are the second operand of their projection.
  const bool value = qkv && tile * 16 >= 2 * kHidden;
  unsigned channel = tile * 16 + (value ? slot : Swizzle(slot));
  float x = 0;
  if (channel < channels) {
    if (qkv)
      channel = QkvChannel(channel);
    x = ToFloat(weight[std::size_t{channel} * inner + k]);
  }
  reinterpret_cast<_Float16*>(packed)[i] = static_cast<_Float16>(x);
}

__global__ void PackBias(const float* bias, float* packed, unsigned channels,
                         bool qkv) {
  const unsigned i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= PaddedChannels(channels))
    return;
  packed[i] = i < channels ? bias[qkv ? QkvChannel(i) : i] : 0.0F;
}

// [query, key][position][9][cosine of two frequencies, their sines].
__global__ void Rotary(float* rotary, unsigned positions) {
  const unsigned i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= RotaryFloats(positions))
    return;
  const unsigned position = i / 36 % positions;
  const unsigned frequency = i % 36 / 4 * 2 + i % 2;
  const float angle =
      position / powf(10000.0F, static_cast<float>(frequency) / 18.0F);
  rotary[i] = (i % 4 < 2 ? cosf(angle) : sinf(angle)) *
              (i / 36 < positions ? 1.0F : kKeyScale);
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
      __syncthreads();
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
        __syncthreads();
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
__global__ __launch_bounds__(WM * WK * 32) void Projection(
    const std::uint16_t* weight, const float* bias, const std::uint16_t* input,
    Rows rows, float* output, int channels, int inner) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, channels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile,
                                PaddedChannels(channels), inner, sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
    if (c >= channels)
      break;
    const Sums b = LoadSums(bias + c);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int t = tile.row + j * 16 + slot;
      if (t < static_cast<int>(rows.count) && Owns<WK, WR>(tile.part, i, j))
        Store(output + std::size_t(t) * channels + c, sum[i][j] + b);
    }
  }
}

// Adds a projection of the input to the rows of the residual from `first` on.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK * 32) void Residual(
    const std::uint16_t* weight, const float* bias, const std::uint16_t* input,
    Rows rows, float* hidden, int first, int inner) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, kHidden);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, kHidden, inner, sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
    const Sums b = LoadSums(bias + c);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      float* at = hidden + HiddenIndex(first + tile.row + j * 16 + slot, c);
      StoreHidden(at, sum[i][j] + b + LoadHidden(at));
    }
  }
}

// A work group normalizes sixteen rows, which its eight waves keep in
// registers.
__global__ __launch_bounds__(256) void Normalize(const float* hidden, Norm norm,
                                                 std::uint16_t* output,
                                                 Rows rows) {
  constexpr int kRuns = kHidden / 8 / 16;
  __shared__ Values shares[16][4];
  const int row = rows.first + blockIdx.x * 16 + threadIdx.x % 16;
  const int part = threadIdx.x / 16;  // Every 16th run of 8 channels.
  Sums x[kRuns];
#pragma unroll
  for (int i = 0; i < kRuns; ++i)
    x[i] = LoadHidden(hidden + HiddenIndex(row, (i * 16 + part) * 8));
  const auto mean = [&](Sums s) {
    __syncthreads();
    reinterpret_cast<float*>(shares[row % 16])[part] =
        ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    __syncthreads();
    const Values t = (shares[row % 16][0] + shares[row % 16][1]) +
                     (shares[row % 16][2] + shares[row % 16][3]);
    return ((t.x + t.y) + (t.z + t.w)) * (1.0F / kHidden);
  };
  Sums sum = x[0];
#pragma unroll
  for (int i = 1; i < kRuns; ++i)
    sum += x[i];
  const float center = mean(sum);
  sum = 0.0F;
#pragma unroll
  for (int i = 0; i < kRuns; ++i) {
    x[i] -= center;
    sum += x[i] * x[i];
  }
  const float scale = rsqrtf(mean(sum) + 1e-6F);
  const int target = norm.merge ? row / 4 : row;
  const int first = norm.merge ? row % 4 * (kHidden / 8) : 0;
  const std::size_t total =
      norm.merge ? PaddedRows(rows.total / 4) : rows.total;
#pragma unroll
  for (int i = 0; i < kRuns; ++i) {
    const int run = i * 16 + part, unit = first + run;
    *reinterpret_cast<Half*>(
        output + (unit / 2 * total + target / 16 * 16) * 16 + unit % 2 * 128 +
        target % 16 * 8) = Pack(x[i] * scale * LoadSums(norm.weight + run * 8) +
                                LoadSums(norm.bias + run * 8));
  }
}

// GELU's tanh form is x / (1 + 2^(-2 log2(e) sqrt(2 / pi) (x + a x^3))).
__device__ __forceinline__ float TanhGelu(float x) {
  constexpr float kLinear = -2.30220820F, kCubic = kLinear * 0.044715F;
  const float square = x * x;
  const float exponent = x * fmaf(kCubic, square, kLinear);
  return x * __builtin_amdgcn_rcpf(1.0F + __builtin_amdgcn_exp2f(exponent));
}
__device__ __forceinline__ float ErfGelu(float x) {
  return 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
}

template<int WM, int WK, int WR, int WT, Gelu Kind>
__global__ __launch_bounds__(WM * WK * 32) void Activated(
    const std::uint16_t* weight, const float* bias, const std::uint16_t* input,
    Rows rows, std::uint16_t* output, int channels, int inner) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, channels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  Sums sum[WR][WT]{};
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile,
                                PaddedChannels(channels), inner, sum);
  const std::size_t padded = PaddedRows(rows.count);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const Sums b = LoadSums(bias + tile.channel + i * 16 + half * 8);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      Sums x = sum[i][j] + b;
#pragma unroll
      for (int z = 0; z < 8; ++z)
        x[z] = Kind == Gelu::kTanh ? TanhGelu(x[z]) : ErfGelu(x[z]);
      *reinterpret_cast<Half*>(
          output + ((tile.channel / 16 + i) * padded + tile.row + j * 16) * 16 +
          half * 128 + slot * 8) = Pack(x);
    }
  }
}

// Queries, keys and values. Queries and keys are [head][row/16][5] fragments of
// [row%16][channel], values the same transposed. The last fragment of a head
// has eight channels to spare. The first of them is one for keys, where the
// attention's queries hold the softmax base, and for values, which so add up
// the weights. In channels c%16 >= 8 of the values, the last eight rows of a
// fragment come before the first eight.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK * 32) void Qkv(
    const std::uint16_t* weight, const float* bias, const std::uint16_t* input,
    const PatchPosition* patches, const float* rotary, unsigned positions,
    std::uint16_t* qkv, Rows rows) {
  constexpr int kChannels = 3 * kHidden, kKeys = kHidden, kValues = 2 * kHidden;
  const Tile tile = WaveTile<WM, WK, WR, WT>(rows.count, kChannels);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  const auto fragments = [&](int role, int unit) {
    return qkv +
           (role * kHeads + unit / kUnits) * std::size_t{rows.total} *
               kHeadColumns +
           tile.row * kHeadColumns + unit % kUnits / 2 * 256;
  };
  Sums sum[WR][WT]{};
  if (tile.channel >= kValues) {
    MultiplyPacked<WM, WK, true>(weight, input, rows, tile, kChannels, kHidden,
                                 sum);
#pragma unroll
    for (int i = 0; i < WR; ++i) {
      const int c = tile.channel - kValues + i * 16 + slot, unit = c / 8;
      const int upper = unit % kUnits % 2;
      std::uint16_t* target = fragments(2, unit) + (upper * 8 + c % 8) * 8;
      const float b = bias[kValues + c];
      const unsigned one = c % 8 == 0 ? 0x3c003c00U : 0U;
#pragma unroll
      for (int j = 0; j < WT; ++j) {
        if (!Owns<WK, WR>(tile.part, i, j))
          continue;
        std::uint16_t* at = target + j * 16 * kHeadColumns;
        *reinterpret_cast<Half*>(at + (half ^ upper) * 128) =
            Pack(sum[i][j] + b);
        if (unit % kUnits == kUnits - 1)
          *reinterpret_cast<Half*>(at + 64 + (half ^ 1) * 128) =
              Half{one, one, one, one};
      }
    }
    return;
  }
  MultiplyPacked<WM, WK, false>(weight, input, rows, tile, kChannels, kHidden,
                                sum);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = tile.channel + i * 16 + half * 8;
    const int role = c >= kKeys, unit = c % kKeys / 8;
    const Sums b = LoadSums(bias + c);
    std::uint16_t* target =
        fragments(role, unit) + unit % kUnits % 2 * 128 + slot * 8;
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      const PatchPosition patch = patches[tile.row + j * 16 + slot];
      // The rotary pairs of a head turn by its row, then by its column.
      const auto factors = [&](int two_pairs) {
        const unsigned position = two_pairs < kUnits ? patch.y : patch.x;
        return *reinterpret_cast<const Values*>(
            rotary +
            ((role * positions + position) * kUnits + two_pairs % kUnits) * 4);
      };
      const Values low = factors(unit % kUnits * 2);
      const Values high = factors(unit % kUnits * 2 + 1);
      const Values cosine{low.x, low.y, high.x, high.y};
      const Values sine{low.z, low.w, high.z, high.w};
      const Sums v = sum[i][j] + b;
      Sums turned;
      turned.s0123 = v.s0123 * cosine - v.s4567 * sine;
      turned.s4567 = v.s4567 * cosine + v.s0123 * sine;
      std::uint16_t* at = target + j * 16 * kHeadColumns;
      *reinterpret_cast<Half*>(at) = Pack(turned);
      if (role == 1 && unit % kUnits == kUnits - 1)
        *reinterpret_cast<Half*>(at + 128) = Half{0x3c00U, 0, 0, 0};
    }
  }
}

// Every wave computes 32 queries on its own. For tiles of sixteen keys it
// multiplies the keys by the queries, turns the scores into weights and
// multiplies the values by them; each fragment takes part in two products. The
// fragment that a product used last makes room for the one five fragments on,
// so that loads run ten products ahead.
//
// A key weighs 2^(score - base), rounded to FP16. The spare channel of the
// queries holds -base, which the product so adds to the scores, and that of the
// values adds up the rounded weights, by which the output is divided. The base
// is an integer. It moves, and with it what was summed so far, only when a
// weight would come near the largest FP16 value.
template<int Waves>
__global__ __launch_bounds__(Waves * 32) void Attention(
    const std::uint16_t* qkv, std::uint16_t* output, Rows image, int first) {
  constexpr int kColumns = kHeadColumns / 16;  // Fragments of a head's row.
  constexpr int kTileBytes = kColumns * kFragmentBytes;
  constexpr float kLargest = 15.0F, kMoved = 7.0F;
  // Registers of the operands: fragments of keys or values, queries, results,
  // scores and weights, with the operands of a product in different banks.
  constexpr int kRing = 0, kQueries = kRing + kColumns * 8 + 1;
  constexpr int kResults = kQueries + 2 * kColumns * 8 + 1;
  constexpr int kScores = kResults + 2 * kColumns * 8;
  constexpr int kWeights = kScores + 2 * 8 + 3;
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int rows = image.count;
  const int query = first + (blockIdx.x * Waves + wave) * 32;
  if (query >= rows)
    return;
  const int head = blockIdx.y;
  const std::size_t head_bytes = std::size_t{image.total} * kHeadColumns * 2;
  const Bytes heads = (Bytes)qkv + head * head_bytes +
                      std::size_t{image.first} * kHeadColumns * 2;
  const Bytes queries = heads + std::size_t(query) * kHeadColumns * 2;
  Bytes keys = heads + kHeads * head_bytes;
  Bytes values = keys + kHeads * head_bytes;
  unsigned offset = slot * 16, swizzled = Swizzle(slot) * 16;
  Fragment ring[kColumns], q[2][kColumns];
  Sums result[2][kColumns]{};
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int d = 0; d < kColumns; ++d) {
      Barrier();
      OpaqueVector(offset);
      const Bytes at = queries + u * kTileBytes + d * kFragmentBytes + offset;
      q[u][d] = Join(LoadHalf(at),
                     d + 1 < kColumns ? LoadHalf(at + 256) : Half{0, 0, 0, 0});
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
  float base[2]{};
  for (int tile = 0; tile < tiles; ++tile) {
    // Waves in step load a tile from memory only once.
    if (tile % 2 == 0 || Waves > 2)
      __builtin_amdgcn_s_barrier();
    Sums score[2];
    Repeat<kColumns>([&](auto d) {
      Repeat<2>([&](auto u) {
        constexpr int kKey = kRing + d * 8;
        constexpr int kQuery = kQueries + (u * kColumns + d) * 8;
        if constexpr (d == 0)
          FirstProduct<kKey, kQuery, kScores + u * 8>(ring[d], q[u][d],
                                                      score[u]);
        else
          Product<kKey, kQuery, kScores + u * 8>(ring[d], q[u][d], score[u]);
      });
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
          score[0][i] = score[1][i] = -INFINITY;
    }
    const auto largest = [](Sums x) {
      return fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                   fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])));
    };
    const float top[2] = {largest(score[0]), largest(score[1])};
    if (tile == 0 ||
        __builtin_amdgcn_ballot_w32(!(fmaxf(top[0], top[1]) < kLargest)) != 0) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        // The other half of the wave has the other keys of these queries.
        const float maximum = fmaxf(top[u], Exchange(top[u]));
        const float next = tile == 0 || !(maximum < kLargest)
                               ? static_cast<float>(static_cast<_Float16>(
                                     base[u] + floorf(maximum) - kMoved))
                               : base[u];
        const float moved = base[u] - next;
        base[u] = next;
        // The base only grows, but for the first tile, which has no sums yet.
        const float scale = __builtin_amdgcn_exp2f(fminf(moved, 0.0F));
        score[u] += moved;
#pragma unroll
        for (int d = 0; d < kColumns; ++d)
          result[u][d] *= scale;
        q[u][kColumns - 1][4] = Pack(-next, 0.0F);
      }
    }
    Fragment weights[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        score[u][i] = __builtin_amdgcn_exp2f(score[u][i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        weights[u][i] = Pack(score[u][2 * i], score[u][2 * i + 1]);
        weights[u][4 + i] = Exchange(weights[u][i]);
      }
    }
    Repeat<kColumns>([&](auto d) {
      Repeat<2>([&](auto u) {
        Product<kRing + d * 8, kWeights + u * 8,
                kResults + (u * kColumns + d) * 8>(ring[d], weights[u],
                                                   result[u][d]);
      });
      load(keys, d);
    });
  }
  // Unit 9 h + 2 d + half of the output projection's columns.
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const float sum = result[u][kColumns - 1][0], other = Exchange(sum);
    const float reciprocal = 1.0F / (half ? sum : other);
#pragma unroll
    for (int d = 0; d < kColumns; ++d) {
      const int unit = head * kUnits + 2 * d + half;
      if (2 * d + half == kUnits)
        continue;
      const Sums x = result[u][d];
      *reinterpret_cast<Half*>(
          output +
          (unit / 2 * std::size_t{image.total} + image.first + query + u * 16) *
              16 +
          unit % 2 * 128 + slot * 8) =
          Half{PackProducts(x[0], x[1], reciprocal),
               PackProducts(x[2], x[3], reciprocal),
               PackProducts(x[4], x[5], reciprocal),
               PackProducts(x[6], x[7], reciprocal)};
    }
  }
}

// Sixteen pixel bytes of a row of a patch per step, minus 128, which FP16
// represents exactly.
template<int WM, int WK, int WR, int WT>
__global__ __launch_bounds__(WM * WK * 32) void Patches(
    const std::uint8_t* pixels, const std::uint16_t* weight, const float* bias,
    const float* grid, const PatchPosition* patches, float* hidden, int height,
    int width) {
  const Tile tile = WaveTile<WM, WK, WR, WT>(height * width, kHidden);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!tile.inside)
    return;
  const int stride = width * 16 * 3;
  const std::uint8_t* source[WT];
#pragma unroll
  for (int j = 0; j < WT; ++j) {
    const PatchPosition patch = patches[tile.row + j * 16 + slot];
    source[j] = pixels + std::size_t{patch.y} * 16 * stride + patch.x * 48;
  }
  const auto fragment = [&](int step, int j) {
    using Pair = __attribute__((ext_vector_type(2))) _Float16;
    const Half run = *reinterpret_cast<const Half*>(
        source[j] + step / 3 * stride + step % 3 * 16);
    Fragment x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // The bytes of 1024 + p are 64h and p.
      const unsigned bytes = __builtin_amdgcn_perm(
          0x64646464U, run[i / 2], i % 2 ? 0x04030402U : 0x04010400U);
      const Pair pair = __builtin_bit_cast(Pair, bytes) - Pair(1152.0F);
      x[i] = __builtin_bit_cast(unsigned, pair);
    }
    return x;
  };
  Sums sum[WR][WT]{};
  Multiply<WM, WK, false>((Bytes)weight, tile, kHidden, kPatchPixels, fragment,
                          sum);
#pragma unroll
  for (int j = 0; j < WT; ++j) {
    const int t = tile.row + j * 16 + slot;
    // Bilinear between the 48x48 learned positions, whose corners are those of
    // the image.
    const PatchPosition patch = patches[t];
    constexpr int kLast = kPositionGrid - 1;
    const float y = patch.y * (float{kLast} / (height - 1));
    const float x = patch.x * (float{kLast} / (width - 1));
    const int y0 = min(static_cast<int>(y), kLast), y1 = min(y0 + 1, kLast);
    const int x0 = min(static_cast<int>(x), kLast), x1 = min(x0 + 1, kLast);
    const float wy = y - y0, wx = x - x0;
    const auto corner = [&](int y, int x, int c) {
      return LoadSums(grid + (y * (kLast + 1) + x) * int{kHidden} + c);
    };
#pragma unroll
    for (int i = 0; i < WR; ++i) {
      if (!Owns<WK, WR>(tile.part, i, j))
        continue;
      const int c = tile.channel + i * 16 + half * 8;
      StoreHidden(hidden + HiddenIndex(t, c),
                  sum[i][j] + LoadSums(bias + c) +
                      (corner(y0, x0, c) * ((1 - wy) * (1 - wx)) +
                       corner(y0, x1, c) * ((1 - wy) * wx) +
                       corner(y1, x0, c) * (wy * (1 - wx)) +
                       corner(y1, x1, c) * (wy * wx)));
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
  PackWeights<<<Blocks(std::size_t{PaddedChannels(channels)} * inner), kThreads,
                0, stream>>>(bf16, packed, channels, inner,
                             kind == Weights::kQkv);
}
void LaunchPackWeights(const float* weight, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       hipStream_t stream) {
  PackWeights<<<Blocks(std::size_t{PaddedChannels(channels)} * inner), kThreads,
                0, stream>>>(weight, packed, channels, inner, false);
}
void LaunchPackBias(const float* bias, float* packed, std::uint32_t channels,
                    Weights kind, hipStream_t stream) {
  PackBias<<<Blocks(PaddedChannels(channels)), kThreads, 0, stream>>>(
      bias, packed, channels, kind == Weights::kQkv);
}
void LaunchRotary(float* rotary, std::uint32_t positions, hipStream_t stream) {
  Rotary<<<Blocks(RotaryFloats(positions)), kThreads, 0, stream>>>(rotary,
                                                                   positions);
}

void LaunchPatches(const std::uint8_t* pixels, const std::uint16_t* weight,
                   const float* bias, const float* grid,
                   const PatchPosition* patches, float* hidden,
                   std::uint32_t height, std::uint32_t width,
                   hipStream_t stream) {
  Patches<1, 2, 4, 4>
      <<<Grid(height * width, kHidden, kPatchPixels, 64), 64, 0, stream>>>(
          pixels, weight, bias, grid, patches, hidden, height, width);
}

void LaunchNorm(const float* hidden, Norm norm, std::uint16_t* output,
                Rows rows, hipStream_t stream) {
  Normalize<<<(rows.count + 15) / 16, 256, 0, stream>>>(hidden, norm, output,
                                                        rows);
}

void LaunchQkv(const std::uint16_t* weight, const float* bias,
               const std::uint16_t* input, const PatchPosition* patches,
               const float* rotary, std::uint32_t positions, void* qkv,
               std::uint32_t rows, hipStream_t stream) {
  Qkv<2, 2, 4, 4><<<Grid(rows, 3 * kHidden, kHidden, 128), 128, 0, stream>>>(
      weight, bias, input, patches, rotary, positions,
      static_cast<std::uint16_t*>(qkv), Rows{0, rows, rows});
}

void LaunchAttention(const void* qkv, std::uint16_t* output, Rows image,
                     std::uint32_t first, std::uint32_t count,
                     hipStream_t stream) {
  count = std::min(count, image.count - first);
  const auto launch = [&]<int Waves>() {
    constexpr std::uint32_t kQueries = Waves * 32;
    Attention<Waves><<<dim3((count + kQueries - 1) / kQueries, kHeads),
                       kQueries, 0, stream>>>(
        static_cast<const std::uint16_t*>(qkv), output, image, first);
  };
  // The keys and values of a head outgrow the 2 MiB L2 cache.
  if (image.count > 12288)
    launch.operator()<8>();
  else
    launch.operator()<2>();
}

void LaunchActivated(const std::uint16_t* weight, const float* bias,
                     const std::uint16_t* input, Rows rows,
                     std::uint16_t* output, std::uint32_t channels,
                     std::uint32_t inner, Gelu gelu, hipStream_t stream) {
  const dim3 grid = Grid(rows.count, channels, inner, 128);
  if (gelu == Gelu::kTanh)
    Activated<2, 2, 4, 4, Gelu::kTanh><<<grid, 128, 0, stream>>>(
        weight, bias, input, rows, output, channels, inner);
  else
    Activated<2, 2, 4, 4, Gelu::kErf><<<grid, 128, 0, stream>>>(
        weight, bias, input, rows, output, channels, inner);
}

void LaunchResidual(const std::uint16_t* weight, const float* bias,
                    const std::uint16_t* input, Rows rows, float* hidden,
                    std::uint32_t first, std::uint32_t inner,
                    hipStream_t stream) {
  Residual<2, 4, 4, 4>
      <<<Grid(rows.count, kHidden, inner, 128), 256, 0, stream>>>(
          weight, bias, input, rows, hidden, first, inner);
}

void LaunchProjection(const std::uint16_t* weight, const float* bias,
                      const std::uint16_t* input, Rows rows, float* output,
                      std::uint32_t channels, std::uint32_t inner,
                      hipStream_t stream) {
  Projection<1, 4, 4, 4>
      <<<Grid(rows.count, channels, inner, 64), 128, 0, stream>>>(
          weight, bias, input, rows, output, channels, inner);
}
}  // namespace gufo::models::qwen::vision::ops
