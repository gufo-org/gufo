#if defined(ENGINE_ENABLE_HIP)

#include "src/models/minimax_h3/video_vae_dense.hip.hpp"

namespace gufo::minimax_h3::video_vae_ops {
namespace {

using Float4 = __attribute__((ext_vector_type(4))) float;
using Float8 = __attribute__((ext_vector_type(8))) float;
using Global = const __attribute__((address_space(1))) char*;
using GlobalFloat4 = const __attribute__((address_space(1))) Float4*;
using ConstantFloat8 = const __attribute__((address_space(4))) Float8*;

constexpr unsigned kWaves = 8;
constexpr unsigned kRopeHalf = 24;

__device__ __forceinline__ void ScheduleBarrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// Keeps a per-lane address offset in its register across the loop.
__device__ __forceinline__ void OpaqueVector(unsigned& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+v"(value));
#endif
}

// sums[s] += scalars(i)[s] * vectors(i) over an even number of terms.
// Two terms stay in flight, so loads overlap the multiplications of the
// previous pair; the scheduling barriers keep that order.
template<typename LoadScalars, typename LoadVector>
__device__ __forceinline__ void Accumulate(Float4 (&sums)[kRowGroup],
                                           unsigned terms,
                                           LoadScalars load_scalars,
                                           LoadVector load_vector) {
  Float8 scalars[2][2];
  Float4 vectors[2];
  const auto load = [&](unsigned slot) {
    ScheduleBarrier();
    load_scalars(scalars[slot]);
    vectors[slot] = load_vector();
    ScheduleBarrier();
  };
  load(0);
  load(1);
  const auto step = [&](unsigned slot, bool refill) {
    const Float8 row[2] = {scalars[slot][0], scalars[slot][1]};
    const Float4 column = vectors[slot];
    if (refill)
      load(slot);
#pragma unroll
    for (unsigned s = 0; s < kRowGroup; ++s)
#pragma unroll
      for (unsigned c = 0; c < 4; ++c)
        sums[s][c] = fmaf(row[s / 8][s % 8], column[c], sums[s][c]);
    ScheduleBarrier();
  };
  for (unsigned left = terms / 2; left > 1; --left) {
    step(0, true);
    step(1, true);
  }
  step(0, false);
  step(1, false);
}

struct Panel {
  unsigned lane;
  unsigned first_row;
  bool active;
};

// One wave's sixteen rows of input * weight for 128 columns.
__device__ __forceinline__ Panel MultiplyPanel(const float* input,
                                               const float* weight,
                                               unsigned rows, unsigned channels,
                                               Float4 (&sums)[kRowGroup]) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const unsigned group = blockIdx.x * kWaves + wave;
  if (group * kRowGroup >= rows)
    return {lane, 0, false};
  auto rows_source = (ConstantFloat8)input + std::size_t(group) * channels * 2;
  auto columns_source = (Global)weight + std::size_t(blockIdx.y) * channels *
                                             kColumnGroup * sizeof(float);
  unsigned offset = lane * sizeof(Float4);
  OpaqueVector(offset);
  Accumulate(
      sums, channels,
      [&](Float8(&row)[2]) {
        row[0] = rows_source[0];
        row[1] = rows_source[1];
        rows_source += 2;
      },
      [&] {
        const Float4 column =
            *reinterpret_cast<GlobalFloat4>(columns_source + offset);
        columns_source += kColumnGroup * sizeof(float);
        return column;
      });
  return {lane, group * kRowGroup, true};
}

__device__ __forceinline__ Float4 Load4(const float* source) {
  return *reinterpret_cast<const Float4*>(source);
}

__device__ __forceinline__ Float4 Fma(Float4 a, Float4 b, Float4 c) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    c[i] = fmaf(a[i], b[i], c[i]);
  return c;
}

// Stores one channel of a wave's sixteen rows contiguously.
template<typename Value>
__device__ __forceinline__ void StoreRowGroup(float* output, Value value) {
#pragma unroll
  for (unsigned r = 0; r < kRowGroup; r += 4)
    *reinterpret_cast<Float4*>(output + r) =
        Float4{value(r), value(r + 1), value(r + 2), value(r + 3)};
}

// Sum over lanes 0-15 and over lanes 16-31, left in every lane of the half.
__device__ __forceinline__ float HalfWaveSum(float value) {
  const auto peer = [](float x, unsigned low, unsigned high) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_permlane16(0U, __builtin_bit_cast(unsigned, x),
                                           low, high, false, false));
  };
  value += peer(value, 0xfedcba98U, 0x76543210U);
  value += peer(value, 0x32107654U, 0xba98fedcU);
  value += peer(value, 0x54761032U, 0xdcfe98baU);
  value += peer(value, 0x67452301U, 0xefcdab89U);
  return value;
}

__device__ __forceinline__ float ExchangeHalves(float value) {
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
                                       0U, __builtin_bit_cast(unsigned, value),
                                       0x76543210U, 0xfedcba98U, false, false));
}

__global__ void PackWeightKernel(const float* weight,
                                 const std::uint32_t* order, float* packed,
                                 std::uint32_t columns,
                                 std::uint32_t channels) {
  const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned column = index / channels, channel = index % channels;
  if (column < columns)
    packed[(std::size_t(column / kColumnGroup) * channels + channel) *
               kColumnGroup +
           column % kColumnGroup] =
        weight[std::size_t(order[column]) * channels + channel];
}

__launch_bounds__(kWaves * 32) __global__
    void QueryKeyKernel(const float* input, const float* weight,
                        const float* bias, const float* cosine,
                        const float* sine, float* query, float* key,
                        std::uint32_t rows, std::uint32_t channels,
                        float epsilon) {
  Float4 sums[kRowGroup]{};
  const Panel panel = MultiplyPanel(input, weight, rows, channels, sums);
  if (!panel.active)
    return;
  const unsigned lane = panel.lane, slot = lane % 16;
  const Float4 offset = Load4(bias + blockIdx.y * kColumnGroup + lane * 4);
#pragma unroll
  for (unsigned r = 0; r < kRowGroup; ++r) {
    Float4 value = sums[r] + offset;
    const float square = value[0] * value[0] + value[1] * value[1] +
                         value[2] * value[2] + value[3] * value[3];
    value *= rsqrtf(
        HalfWaveSum(square) / static_cast<float>(kVaeHeadDimension) + epsilon);
    const unsigned row = panel.first_row + r;
    if (slot < kRopeHalf / 2 && row < rows) {
      const std::size_t angle = std::size_t(row) * kRopeHalf + slot * 2;
      const float c0 = cosine[angle], c1 = cosine[angle + 1];
      const float s0 = sine[angle], s1 = sine[angle + 1];
      value = {value[0] * c0 - value[2] * s0, value[1] * c1 - value[3] * s1,
               value[2] * c0 + value[0] * s0, value[3] * c1 + value[1] * s1};
    }
    sums[r] = value;
  }
  const std::size_t head = blockIdx.y;
  float* output;
  unsigned stride;
  if (lane < 16) {
    stride = kColumnGroup;
    output = query +
             (head * PackedQueryRows(rows) +
              panel.first_row / kColumnGroup * kColumnGroup) *
                 kVaeHeadDimension +
             panel.first_row % kColumnGroup;
  } else {
    stride = kRowGroup;
    output =
        key + (head * PackedRows(rows) + panel.first_row) * kVaeHeadDimension;
  }
#pragma unroll
  for (unsigned c = 0; c < 4; ++c) {
    const unsigned dimension = slot < kRopeHalf / 2
                                   ? slot * 2 + c % 2 + c / 2 * kRopeHalf
                                   : slot * 4 + c;
    StoreRowGroup(output + dimension * stride,
                  [&](unsigned r) { return sums[r][c]; });
  }
}

__launch_bounds__(kWaves * 32) __global__
    void ValueKernel(const float* input, const float* weight, const float* bias,
                     float* value, std::uint32_t rows, std::uint32_t channels) {
  Float4 sums[kRowGroup]{};
  const Panel panel = MultiplyPanel(input, weight, rows, channels, sums);
  if (!panel.active)
    return;
  const unsigned lane = panel.lane;
  const Float4 offset = Load4(bias + blockIdx.y * kColumnGroup + lane * 4);
  const std::size_t head = blockIdx.y * 2 + lane / 16;
  float* output =
      value + (head * PackedRows(rows) + panel.first_row) * kVaeHeadDimension +
      lane % 16 * 4;
#pragma unroll
  for (unsigned r = 0; r < kRowGroup; ++r)
    *reinterpret_cast<Float4*>(output + r * kVaeHeadDimension) =
        sums[r] + offset;
}

__launch_bounds__(kWaves * 32) __global__
    void ResidualKernel(const float* input, const float* weight,
                        const float* bias, const float* scale, float* residual,
                        std::uint32_t rows, std::uint32_t columns,
                        std::uint32_t channels) {
  Float4 sums[kRowGroup]{};
  const Panel panel = MultiplyPanel(input, weight, rows, channels, sums);
  if (!panel.active)
    return;
  const unsigned column = blockIdx.y * kColumnGroup + panel.lane * 4;
  const Float4 offset = Load4(bias + column), factor = Load4(scale + column);
#pragma unroll
  for (unsigned r = 0; r < kRowGroup; ++r)
    if (panel.first_row + r < rows) {
      auto* output = reinterpret_cast<Float4*>(
          residual + std::size_t(panel.first_row + r) * columns + column);
      *output = Fma(sums[r] + offset, factor, *output);
    }
}

__launch_bounds__(kWaves * 32) __global__
    void SwiGluKernel(const float* input, const float* weight,
                      const float* bias, float* output, std::uint32_t rows,
                      std::uint32_t width, std::uint32_t channels) {
  Float4 sums[kRowGroup]{};
  const Panel panel = MultiplyPanel(input, weight, rows, channels, sums);
  if (!panel.active)
    return;
  const unsigned lane = panel.lane, slot = lane % 16, half = lane / 16;
  const Float4 offset = Load4(bias + blockIdx.y * kColumnGroup + lane * 4);
  float* target = output + (std::size_t(panel.first_row / kRowGroup) * width +
                            blockIdx.y * kColumnGroup / 2 + slot * 4) *
                               kRowGroup;
  // Gate and up of one activation sit sixteen lanes apart; each half of the
  // wave finishes eight rows.
  Float4 results[kRowGroup / 2];
#pragma unroll
  for (unsigned r = 0; r < kRowGroup / 2; ++r) {
    const Float4 low = sums[r] + offset;
    const Float4 high = sums[r + kRowGroup / 2] + offset;
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
      // Lanes 0-15 hold gates and need the ups of rows 0-7; lanes 16-31 hold
      // ups and need the gates of rows 8-15.
      const float own = half == 0 ? low[c] : high[c];
      const float peer = ExchangeHalves(half == 0 ? high[c] : low[c]);
      const float gate = half == 0 ? own : peer, up = half == 0 ? peer : own;
      results[r][c] = gate / (1.0F + expf(-gate)) * up;
    }
  }
#pragma unroll
  for (unsigned c = 0; c < 4; ++c)
#pragma unroll
    for (unsigned r = 0; r < kRowGroup / 2; r += 4)
      *reinterpret_cast<Float4*>(target + c * kRowGroup + half * kRowGroup / 2 +
                                 r) =
          Float4{results[r][c], results[r + 1][c], results[r + 2][c],
                 results[r + 3][c]};
}

__launch_bounds__(kWaves * 32) __global__
    void OutputKernel(const float* input, const float* weight,
                      const float* bias, float* output, std::uint32_t rows,
                      std::uint32_t columns, std::uint32_t channels) {
  Float4 sums[kRowGroup]{};
  const Panel panel = MultiplyPanel(input, weight, rows, channels, sums);
  if (!panel.active)
    return;
  const unsigned column = blockIdx.y * kColumnGroup + panel.lane * 4;
  const Float4 offset = Load4(bias + column);
#pragma unroll
  for (unsigned r = 0; r < kRowGroup; ++r)
    if (panel.first_row + r < rows)
      *reinterpret_cast<Float4*>(
          output + std::size_t(panel.first_row + r) * columns + column) =
          sums[r] + offset;
}

constexpr unsigned kAttentionWaves = 4;
constexpr unsigned kKeyTile = kAttentionWaves * kRowGroup;

// Four waves share 128 queries, four per lane. For every tile of 64 keys each
// wave computes the probabilities of sixteen keys, then accumulates sixteen of
// the 64 value channels over the whole tile. Queries and keys are RMS
// normalized, so |score| <= 8 and exp needs no running maximum.
__launch_bounds__(kAttentionWaves * 32) __global__
    void AttentionKernel(const float* query, const float* key,
                         const float* value, float* output, std::uint32_t rows,
                         std::uint32_t heads) {
  __shared__ Float4 probabilities[kKeyTile][32];
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const std::size_t head = blockIdx.y;
  const unsigned packed_rows = PackedRows(rows);
  const auto queries = (Global)query + (head * PackedQueryRows(rows) +
                                        blockIdx.x * kColumnGroup) *
                                           kVaeHeadDimension * sizeof(float);
  const float* keys = key + head * packed_rows * kVaeHeadDimension;
  const float* values = value + head * packed_rows * kVaeHeadDimension;
  unsigned offset = lane * sizeof(Float4);
  OpaqueVector(offset);
  Float4 result[kRowGroup]{};
  Float4 total{};
  for (unsigned base = 0; base < rows; base += kKeyTile) {
    const unsigned first_key = base + wave * kRowGroup;
    if (first_key < rows) {
      Float4 scores[kRowGroup]{};
      auto key_source = (ConstantFloat8)(keys + first_key * kVaeHeadDimension);
      auto query_source = queries;
      Accumulate(
          scores, kVaeHeadDimension,
          [&](Float8(&row)[2]) {
            row[0] = key_source[0];
            row[1] = key_source[1];
            key_source += 2;
          },
          [&] {
            const Float4 column =
                *reinterpret_cast<GlobalFloat4>(query_source + offset);
            query_source += kColumnGroup * sizeof(float);
            return column;
          });
#pragma unroll
      for (unsigned r = 0; r < kRowGroup; ++r) {
        const float present = first_key + r < rows ? 1.0F : 0.0F;
        Float4 probability;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c)
          probability[c] = expf(scores[r][c] * 0.125F) * present;
        total += probability;
        probabilities[wave * kRowGroup + r][lane] = probability;
      }
    }
    __syncthreads();
    auto value_source =
        (ConstantFloat8)(values + base * kVaeHeadDimension + wave * kRowGroup);
    unsigned tile_key = 0;
    Accumulate(
        result, min(kKeyTile, packed_rows - base),
        [&](Float8(&row)[2]) {
          row[0] = value_source[0];
          row[1] = value_source[1];
          value_source += kVaeHeadDimension / 8;
        },
        [&] { return probabilities[tile_key++][lane]; });
    __syncthreads();
  }
  probabilities[wave][lane] = total;
  __syncthreads();
  total = probabilities[0][lane] + probabilities[1][lane] +
          (probabilities[2][lane] + probabilities[3][lane]);
  const Float4 inverse = 1.0F / total;
  const unsigned row = blockIdx.x * kColumnGroup + lane * 4;
  if (row >= packed_rows)
    return;
  float* target = output +
                  (std::size_t(row / kRowGroup) * heads * kVaeHeadDimension +
                   head * kVaeHeadDimension + wave * kRowGroup) *
                      kRowGroup +
                  row % kRowGroup;
#pragma unroll
  for (unsigned d = 0; d < kRowGroup; ++d)
    *reinterpret_cast<Float4*>(target + d * kRowGroup) = result[d] * inverse;
}

dim3 PanelGrid(std::uint32_t rows, std::uint32_t groups) {
  return dim3((rows + kWaves * kRowGroup - 1U) / (kWaves * kRowGroup), groups);
}

}  // namespace

std::uint32_t PackedQkvColumn(std::uint32_t column, std::uint32_t heads) {
  const std::uint32_t group = column / kColumnGroup;
  const std::uint32_t slot = column % kColumnGroup;
  const std::uint32_t head =
      group < heads ? group : (group - heads) * 2 + slot / 64;
  std::uint32_t source = head * kVaeHeadDimension * 3;
  if (group >= heads)
    return source + kVaeHeadDimension * 2 + slot % 64;
  source += slot / 64 * kVaeHeadDimension;
  const std::uint32_t d = slot % 64;
  return source +
         (d < kRopeHalf * 2 ? d / 4 * 2 + d % 2 + d % 4 / 2 * kRopeHalf : d);
}

std::uint32_t PackedSwiGluColumn(std::uint32_t column, std::uint32_t width) {
  const std::uint32_t slot = column % kColumnGroup;
  return column / kColumnGroup * 64 + slot % 64 + slot / 64 * width;
}

void LaunchPackWeight(const float* weight, const std::uint32_t* order,
                      float* packed, std::uint32_t columns,
                      std::uint32_t channels, hipStream_t stream) {
  hipLaunchKernelGGL(
      PackWeightKernel, dim3((std::size_t(columns) * channels + 255U) / 256U),
      dim3(256), 0, stream, weight, order, packed, columns, channels);
}

void LaunchQkvProjection(const float* input, const float* weight,
                         const float* bias, const float* cosine,
                         const float* sine, float* query, float* key,
                         float* value, std::uint32_t rows, std::uint32_t heads,
                         float epsilon, hipStream_t stream) {
  const std::size_t query_key_columns = std::size_t(heads) * kColumnGroup;
  const std::uint32_t channels = heads * kVaeHeadDimension;
  hipLaunchKernelGGL(QueryKeyKernel, PanelGrid(rows, heads), dim3(kWaves * 32),
                     0, stream, input, weight, bias, cosine, sine, query, key,
                     rows, channels, epsilon);
  hipLaunchKernelGGL(ValueKernel, PanelGrid(rows, heads / 2), dim3(kWaves * 32),
                     0, stream, input, weight + query_key_columns * channels,
                     bias + query_key_columns, value, rows, channels);
}

void LaunchVideoAttention(const float* query, const float* key,
                          const float* value, float* output, std::uint32_t rows,
                          std::uint32_t heads, hipStream_t stream) {
  hipLaunchKernelGGL(AttentionKernel,
                     dim3(PackedQueryRows(rows) / kColumnGroup, heads),
                     dim3(kAttentionWaves * 32), 0, stream, query, key, value,
                     output, rows, heads);
}

void LaunchResidualProjection(const float* input, const float* weight,
                              const float* bias, const float* scale,
                              float* residual, std::uint32_t rows,
                              std::uint32_t columns, std::uint32_t channels,
                              hipStream_t stream) {
  hipLaunchKernelGGL(ResidualKernel, PanelGrid(rows, columns / kColumnGroup),
                     dim3(kWaves * 32), 0, stream, input, weight, bias, scale,
                     residual, rows, columns, channels);
}

void LaunchSwiGluProjection(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t width,
                            std::uint32_t channels, hipStream_t stream) {
  hipLaunchKernelGGL(SwiGluKernel, PanelGrid(rows, width * 2 / kColumnGroup),
                     dim3(kWaves * 32), 0, stream, input, weight, bias, output,
                     rows, width, channels);
}

void LaunchOutputProjection(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t columns,
                            std::uint32_t channels, hipStream_t stream) {
  hipLaunchKernelGGL(OutputKernel, PanelGrid(rows, columns / kColumnGroup),
                     dim3(kWaves * 32), 0, stream, input, weight, bias, output,
                     rows, columns, channels);
}

}  // namespace gufo::minimax_h3::video_vae_ops

#endif  // ENGINE_ENABLE_HIP
