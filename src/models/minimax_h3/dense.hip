#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/wmma.hip.hpp"

namespace gufo::minimax_h3::dit_ops {
namespace {
// Exact permutation between [row][K] and the fragments of wmma.hip.hpp.
// Adjacent blocks traverse columns first so source pages remain resident while
// permuting a 64-row strip. A padded LDS tile coalesces both sides.
enum class Order {
  kPack,
  kUnpack,
  kPackQkv,  // Interleaved [head][Q, K, V] rows to [head][Q, K] and [head][V].
};
template<Order kOrder>
__global__ __launch_bounds__(256) void PackDense(const std::uint16_t* input,
                                                 std::uint16_t* output,
                                                 int rows, int cols) {
  constexpr bool kUnpack = kOrder == Order::kUnpack;
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64, padded = PaddedRows(rows);
  const auto packed = [&](int row, int col) {
    return (std::size_t(col / 16) * padded + row / 16 * 16) * 16 + row % 16 * 8;
  };
  {
    const int row = first_row + tid / 4, col = first_col + tid % 4 * 16;
    int source_row = row;
    if constexpr (kOrder == Order::kPackQkv) {
      constexpr int kQueryKeyRows = kDitAttentionHeads * 256;
      const int part = row / 128;
      source_row =
          row < kQueryKeyRows
              ? (part / 2 * 3 + part % 2) * 128 + row % 128
              : ((part - kDitAttentionHeads * 2) * 3 + 2) * 128 + row % 128;
    }
    uint4 low{}, high{};
    if (row < rows && col < cols) {
      const std::uint16_t* source =
          input +
          (kUnpack ? packed(row, col) : std::size_t(source_row) * cols + col);
      low = *reinterpret_cast<const uint4*>(source);
      high = *reinterpret_cast<const uint4*>(source + (kUnpack ? 128 : 8));
    }
    *reinterpret_cast<uint4*>(&tile[tid / 4][tid % 4 * 16]) = low;
    *reinterpret_cast<uint4*>(&tile[tid / 4][tid % 4 * 16 + 8]) = high;
  }
  __syncthreads();
  const int row = first_row + tid % 64, col = first_col + tid / 64 * 16;
  if (row < rows && col < cols) {
    std::uint16_t* target =
        output + (kUnpack ? std::size_t(row) * cols + col : packed(row, col));
    const std::uint16_t* source = &tile[tid % 64][tid / 64 * 16];
    *reinterpret_cast<uint4*>(target) = *reinterpret_cast<const uint4*>(source);
    *reinterpret_cast<uint4*>(target + (kUnpack ? 8 : 128)) =
        *reinterpret_cast<const uint4*>(source + 8);
  }
}

// Preserve AdaLN arithmetic while writing its rounded result directly in
// the projection layout. LDS coalesces the permutation across 64 token rows.
template<int Shift, int Scale>
__global__ __launch_bounds__(256) void PackedAdaLn(
    const std::uint16_t* input, const std::uint16_t* weight,
    const std::uint16_t* modulation, const std::uint32_t* row_map,
    const float* inverse, std::uint16_t* output, int rows) {
  constexpr int cols = kDitHiddenSize;
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64, row = tid / 4, col = (tid % 4) * 16;
  if (first_row + row < rows) {
    const float row_inverse = inverse[first_row + row];
    const std::size_t row_base = std::size_t(first_row + row) * cols;
    const std::size_t modulation_base =
        std::size_t(row_map[first_row + row]) * kDitModulationSlots * cols;
#pragma unroll
    for (int z = 0; z < 16; ++z) {
      const int column = first_col + col + z;
      const float normalized = Bf16ToFloat(input[row_base + column]) *
                               row_inverse * Bf16ToFloat(weight[column]);
      const float scale =
          Bf16ToFloat(modulation[modulation_base + Scale * cols + column]);
      const float shift =
          Bf16ToFloat(modulation[modulation_base + Shift * cols + column]);
      tile[row][col + z] = FloatToBf16(normalized * (1.0F + scale) + shift);
    }
  }
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  if (first_row + dest_row < rows) {
    std::uint16_t* dest =
        output +
        (std::size_t(first_col / 16 + part) * PaddedRows(rows) + first_row +
         dest_row / 16 * 16) *
            16 +
        dest_row % 16 * 8;
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 128) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

// sum[g][i][j] = weights[g][channel + i * 16 ...] * input[row + j * 16 ...],
// with the pinned projection's increasing-K FP32 accumulation. A wave refills
// every operand register right after its last use, so that loads run ahead of
// the products. The waves of a group share their operands and stay in step, so
// that a fragment is still cached when the last of them loads it. Swapped
// operands transpose the products and nothing else.
template<bool Transposed, int G, int WR, int WT>
__device__ __forceinline__ void Multiply(
    const std::uint16_t* const (&weights)[G], const std::uint16_t* input,
    int channel, int row, int channels, int rows, int inner,
    Accumulator (&sum)[G][WR][WT]) {
  const int slot = threadIdx.x % 16;
  unsigned weight_offset = channel * 32 + slot * 16;
  unsigned input_offset = row * 32 + slot * 16;
  Bytes w[G], x = (Bytes)input;
#pragma unroll
  for (int g = 0; g < G; ++g)
    w[g] = (Bytes)weights[g];
  Fragment a[G][WR], b[WT];
  const auto load_weight = [&](int g, int i) {
    Barrier();
    OpaqueVector(weight_offset);
    a[g][i] = LoadFragment(w[g] + i * kFragmentBytes, weight_offset);
    Barrier();
  };
  const auto load_input = [&](int j) {
    Barrier();
    OpaqueVector(input_offset);
    b[j] = LoadFragment(x + j * kFragmentBytes, input_offset);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int g = 0; g < G; ++g)
      load_weight(g, i);
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_input(j);
  for (int left = inner / 16 - 1; left >= 0; --left) {
    if (left % 8 == 0)
      __builtin_amdgcn_s_barrier();
    // The last block reloads itself.
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (left)
        w[g] += channels * 32;
      OpaqueScalar(w[g]);
    }
    if (left)
      x += rows * 32;
    OpaqueScalar(x);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < WR; ++i)
#pragma unroll
        for (int g = 0; g < G; ++g) {
          sum[g][i][j] = Transposed ? Product(b[j], a[g][i], sum[g][i][j])
                                    : Product(a[g][i], b[j], sum[g][i][j]);
          if (j == WT - 1)
            load_weight(g, i);
        }
      load_input(j);
    }
  }
}

// A work group projects WM waves of WR * 16 channels for WN waves of WT * 16
// rows; blockIdx.z continues blockIdx.x.
struct Origin {
  int channel, row;
  bool inside;
};
template<int WM, int WN, int WR, int WT>
__device__ __forceinline__ Origin WaveOrigin(int rows) {
  const int wave = threadIdx.x / 32;
  const int row =
      ((blockIdx.z * gridDim.x + blockIdx.x) * WN + wave % WN) * WT * 16;
  return {.channel = static_cast<int>(blockIdx.y * WM + wave / WN) * WR * 16,
          .row = row,
          .inside = row < rows};
}

template<int WM, int WN, int WR, int WT>
__global__ __launch_bounds__(WM * WN * 32) void HiddenProjection(
    const std::uint16_t* weight, const std::uint16_t* input,
    std::uint16_t* output, int rows, int inner) {
  const auto [channel, row, inside] = WaveOrigin<WM, WN, WR, WT>(rows);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!inside)
    return;
  Accumulator sum[1][WR][WT]{};
  Multiply<false>({weight}, input, channel, row, kDitHiddenSize,
                  PaddedRows(rows), inner, sum);
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = PackBf16(sum[0][i][j][2 * z], sum[0][i][j][2 * z + 1]);
      const uint4 run = HalfRow(own, half);
      const int t = row + j * 16 + slot;
      if (t < rows)
        *reinterpret_cast<uint4*>(output + std::size_t(t) * kDitHiddenSize +
                                  channel + i * 16 + half * 8) = run;
    }
}

// Fuse both BF16 projections and SwiGLU into the down projection layout.
template<int WM, int WN, int WR, int WT>
__global__ __launch_bounds__(WM * WN * 32) void FfnUpProjection(
    const std::uint16_t* gate, const std::uint16_t* up,
    const std::uint16_t* input, std::uint16_t* output, const float* lookup,
    int rows) {
  const auto [channel, row, inside] = WaveOrigin<WM, WN, WR, WT>(rows);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!inside)
    return;
  Accumulator sum[2][WR][WT]{};
  Multiply<false>({gate, up}, input, channel, row, kDitFeedForwardSize,
                  PaddedRows(rows), kDitHiddenSize, sum);
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const auto activated = [&](int z) -> unsigned {
        return ApplySwiGluLookup(FloatToBf16(sum[0][i][j][z]),
                                 FloatToBf16(sum[1][i][j][z]), lookup);
      };
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = activated(2 * z) | activated(2 * z + 1) << 16U;
      const uint4 run = HalfRow(own, half);
      const int t = row + j * 16;
      if (t + slot < rows)
        *reinterpret_cast<uint4*>(
            output +
            (std::size_t(channel / 16 + i) * PaddedRows(rows) + t) * 16 +
            half * 128 + slot * 8) = run;
    }
}

// Every wave projects all 128 query or key channels of a head, so RMSNorm and
// RoPE need no other wave. They consume BF16-rounded channels and retain the
// four-FMA norm sum and the direct paired RoPE expressions.
template<int WM, int WN, int WR, int WT>
__global__ __launch_bounds__(WM * WN * 32) void QueryKeyProjection(
    const std::uint16_t* weight, const std::uint16_t* input,
    std::uint16_t* query, std::uint16_t* key, const std::uint16_t* query_weight,
    const std::uint16_t* key_weight, const std::uint16_t* cosine,
    const std::uint16_t* sine, int rows) {
  static_assert(WR * 16 == kDitHeadDimension);
  const auto [channel, row, inside] = WaveOrigin<WM, WN, WR, WT>(rows);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!inside)
    return;
  Accumulator sum[1][WR][WT]{};
  Multiply<false>({weight}, input, channel, row, kDitAttentionWidth * 3,
                  PaddedRows(rows), kDitHiddenSize, sum);
  const std::size_t head = channel / 256;
  const bool is_key = channel % 256 != 0;
  const std::uint16_t* norm = is_key ? key_weight : query_weight;
  // A lane holds the channels 2 * z + half of every fragment.
  const auto channels = [&](const std::uint16_t* values) {
    const uint4 low = reinterpret_cast<const uint4*>(values)[0];
    const uint4 high = reinterpret_cast<const uint4*>(values)[1];
    const unsigned pairs[8] = {low.x,  low.y,  low.z,  low.w,
                               high.x, high.y, high.z, high.w};
    Accumulator result;
#pragma unroll
    for (int z = 0; z < 8; ++z)
      result[z] =
          __uint_as_float(half ? pairs[z] & 0xffff0000U : pairs[z] << 16U);
    return result;
  };
#pragma unroll
  for (int j = 0; j < WT; ++j) {
    const int t = row + j * 16 + slot;
    Accumulator values[WR], partial[2]{};
#pragma unroll
    for (int i = 0; i < WR; ++i)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const float v = Bf16ToFloat(FloatToBf16(sum[0][i][j][z]));
        values[i][z] = v;
        partial[i % 2][z] = fmaf(v, v, partial[i % 2][z]);
      }
    Barrier();
    // Channels 16, 8, 4, 2 and 1 apart.
#pragma unroll
    for (int z = 0; z < 8; ++z)
      partial[0][z] += partial[1][z];
#pragma unroll
    for (int distance = 4; distance; distance /= 2)
#pragma unroll
      for (int z = 0; z < distance; ++z)
        partial[0][z] += partial[0][z + distance];
    const float total = partial[0][0] + Exchange(partial[0][0]);
    const float inverse =
        rsqrtf(total / 128.f + 1e-5f) * (is_key ? kKeyScale : 1.0F);
    if (t < rows) {
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const Accumulator n0 = channels(norm + i * 16);
        const Accumulator n1 = channels(norm + kDitRopeHalf + i * 16);
        const std::size_t position = std::size_t(t) * kDitRopeHalf + i * 16;
        const Accumulator c = channels(cosine + position);
        const Accumulator s = channels(sine + position);
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const float v = values[i][z] * inverse * n0[z];
          const float pair = values[i + 3][z] * inverse * n1[z];
          values[i][z] = fmaf(v, c[z], -__fmul_rn(pair, s[z]));
          values[i + 3][z] = fmaf(pair, c[z], __fmul_rn(v, s[z]));
        }
        Barrier();
      }
#pragma unroll
      for (int i = 6; i < 8; ++i) {
        const Accumulator n = channels(norm + i * 16);
#pragma unroll
        for (int z = 0; z < 8; ++z)
          values[i][z] = values[i][z] * inverse * n[z];
        Barrier();
      }
    }
    std::uint16_t* target =
        (is_key ? key : query) +
        (head * PaddedRows(rows) + row + j * 16) * kDitHeadDimension +
        half * 128 + slot * 8;
#pragma unroll
    for (int i = 0; i < WR; ++i) {
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = PackBf16(values[i][2 * z], values[i][2 * z + 1]);
      const uint4 run = HalfRow(own, half);
      if (t < rows)
        *reinterpret_cast<uint4*>(target + i * 256) = run;
      Barrier();
    }
  }
}

template<int WM, int WN, int WR, int WT>
__global__ __launch_bounds__(WM * WN * 32) void ValueProjection(
    const std::uint16_t* weight, const std::uint16_t* input,
    std::uint16_t* value, int rows) {
  const auto [channel, row, inside] = WaveOrigin<WM, WN, WR, WT>(rows);
  const int slot = threadIdx.x % 16, half = threadIdx.x % 32 / 16;
  if (!inside)
    return;
  Accumulator sum[1][WR][WT]{};
  Multiply<true>({weight + std::size_t(kDitAttentionWidth) * 2 * 16}, input,
                 channel, row, kDitAttentionWidth * 3, PaddedRows(rows),
                 kDitHiddenSize, sum);
  const int padded = PaddedRows(rows);
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int c = channel + i * 16;
    const auto target = [&](int t) {
      return reinterpret_cast<uint4*>(
          value +
          (std::size_t(c / kDitHeadDimension) * padded + t) *
              kDitHeadDimension +
          c % kDitHeadDimension * 16 + (half ^ (slot / 8)) * 128 + slot * 8);
    };
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int t = row + j * 16;
      const auto rounded = [&](int z) {
        return t + 2 * z + half < rows ? sum[0][i][j][z] : 0.0F;
      };
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = PackBf16(rounded(2 * z), rounded(2 * z + 1));
      const uint4 run = HalfRow(own, half);
      *target(t) = run;
    }
  }
}

// Short sequences run groups of one wave of rows: more groups share the last
// ones evenly. Longer ones run two, which read the same weights together.
constexpr std::uint32_t kShortRows = 2560;

// Work groups start in x, y, z order: passes over a few thousand rows keep
// their input in the 32 MiB system-level cache while the channels advance.
dim3 Grid(std::uint32_t rows, std::uint32_t inner, std::uint32_t tiles,
          std::uint32_t group_rows) {
  constexpr std::uint32_t kPassBytes = 16U << 20U;
  const std::uint32_t columns = (rows + group_rows - 1U) / group_rows;
  const std::uint32_t limit = kPassBytes / (inner * 2U * group_rows);
  const std::uint32_t passes = std::max(1U, (columns + limit / 2U) / limit);
  return dim3((columns + passes - 1U) / passes, tiles, passes);
}

void LaunchHiddenProjection(const std::uint16_t* weight,
                            const std::uint16_t* input, std::uint16_t* output,
                            std::uint32_t rows, int inner, hipStream_t stream) {
  constexpr std::uint32_t kTiles = kDitHiddenSize / 256;
  if (rows < kShortRows)
    HiddenProjection<4, 1, 4, 4>
        <<<Grid(rows, inner, kTiles, 64), 128, 0, stream>>>(
            weight, input, output, rows, inner);
  else
    HiddenProjection<4, 2, 4, 4>
        <<<Grid(rows, inner, kTiles, 128), 256, 0, stream>>>(
            weight, input, output, rows, inner);
}
}  // namespace

void LaunchPackDense(const std::uint16_t* input, std::uint16_t* output,
                     std::uint32_t rows, std::uint32_t columns,
                     hipStream_t stream) {
  PackDense<Order::kPack>
      <<<dim3((columns + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
          input, output, rows, columns);
}

void LaunchUnpackDense(const std::uint16_t* input, std::uint16_t* output,
                       std::uint32_t rows, std::uint32_t columns,
                       hipStream_t stream) {
  PackDense<Order::kUnpack>
      <<<dim3((columns + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
          input, output, rows, columns);
}

void LaunchPackQkvWeights(const std::uint16_t* input, std::uint16_t* output,
                          hipStream_t stream) {
  constexpr std::size_t kRows = kDitAttentionWidth * 3;
  PackDense<Order::kPackQkv>
      <<<dim3(kDitHiddenSize / 64, kRows / 64), 256, 0, stream>>>(
          input, output, kRows, kDitHiddenSize);
}

void LaunchPackFfnUpWeights(const std::uint16_t* input, std::uint16_t* output,
                            hipStream_t stream) {
  constexpr std::size_t half =
      std::size_t(kDitFeedForwardSize) * kDitHiddenSize;
  LaunchPackDense(input, output, kDitFeedForwardSize, kDitHiddenSize, stream);
  LaunchPackDense(input + half, output + half, kDitFeedForwardSize,
                  kDitHiddenSize, stream);
}

void LaunchPackedMlpAdaLn(const std::uint16_t* input,
                          const std::uint16_t* weight,
                          const std::uint16_t* modulation,
                          const std::uint32_t* row_map, const float* inverse,
                          std::uint16_t* output, std::uint32_t rows,
                          hipStream_t stream) {
  PackedAdaLn<3, 4>
      <<<dim3(kDitHiddenSize / 64, (rows + 63) / 64), 256, 0, stream>>>(
          input, weight, modulation, row_map, inverse, output, rows);
}

void LaunchPackedAttentionAdaLn(const std::uint16_t* input,
                                const std::uint16_t* weight,
                                const std::uint16_t* modulation,
                                const std::uint32_t* row_map,
                                const float* inverse, std::uint16_t* output,
                                std::uint32_t rows, hipStream_t stream) {
  PackedAdaLn<0, 1>
      <<<dim3(kDitHiddenSize / 64, (rows + 63) / 64), 256, 0, stream>>>(
          input, weight, modulation, row_map, inverse, output, rows);
}

void LaunchQkv(const std::uint16_t* packed_weight,
               const std::uint16_t* packed_input,
               const std::uint16_t* query_weight,
               const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
               const std::uint16_t* rope_sin, std::uint16_t* query,
               std::uint16_t* key, std::uint16_t* value, std::uint32_t rows,
               hipStream_t stream) {
  constexpr std::uint32_t kHeads = kDitAttentionHeads;
  if (rows < kShortRows) {
    QueryKeyProjection<4, 1, 8, 2>
        <<<Grid(rows, kDitHiddenSize, kHeads / 2, 32), 128, 0, stream>>>(
            packed_weight, packed_input, query, key, query_weight, key_weight,
            rope_cos, rope_sin, rows);
    ValueProjection<4, 1, 4, 4>
        <<<Grid(rows, kDitHiddenSize, kHeads / 2, 64), 128, 0, stream>>>(
            packed_weight, packed_input, value, rows);
  } else {
    QueryKeyProjection<2, 4, 8, 2>
        <<<Grid(rows, kDitHiddenSize, kHeads, 128), 256, 0, stream>>>(
            packed_weight, packed_input, query, key, query_weight, key_weight,
            rope_cos, rope_sin, rows);
    ValueProjection<4, 2, 4, 4>
        <<<Grid(rows, kDitHiddenSize, kHeads / 2, 128), 256, 0, stream>>>(
            packed_weight, packed_input, value, rows);
  }
}

void LaunchFfnUp(const std::uint16_t* packed_weight,
                 const std::uint16_t* packed_input, std::uint16_t* output,
                 const float* silu_lookup, std::uint32_t rows,
                 hipStream_t stream) {
  constexpr std::uint32_t kTiles = kDitFeedForwardSize / 128;
  const std::uint16_t* up =
      packed_weight + std::size_t(kDitFeedForwardSize) * kDitHiddenSize;
  if (rows < kShortRows)
    FfnUpProjection<4, 1, 2, 4>
        <<<Grid(rows, kDitHiddenSize, kTiles, 64), 128, 0, stream>>>(
            packed_weight, up, packed_input, output, silu_lookup, rows);
  else
    FfnUpProjection<4, 2, 2, 4>
        <<<Grid(rows, kDitHiddenSize, kTiles, 128), 256, 0, stream>>>(
            packed_weight, up, packed_input, output, silu_lookup, rows);
}

void LaunchFfnDown(const std::uint16_t* packed_weight,
                   const std::uint16_t* packed_input, std::uint16_t* output,
                   std::uint32_t rows, hipStream_t stream) {
  LaunchHiddenProjection(packed_weight, packed_input, output, rows,
                         kDitFeedForwardSize, stream);
}

void LaunchAttentionOutput(const std::uint16_t* packed_weight,
                           const std::uint16_t* packed_input,
                           std::uint16_t* output, std::uint32_t rows,
                           hipStream_t stream) {
  LaunchHiddenProjection(packed_weight, packed_input, output, rows,
                         kDitAttentionWidth, stream);
}
}  // namespace gufo::minimax_h3::dit_ops
