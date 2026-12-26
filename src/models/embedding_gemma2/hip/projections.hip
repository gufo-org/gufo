#include "projections.hpp"

#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {

constexpr unsigned kNormThreads = 256;

// Above this many rows the waves of Projection fill the compute units.
constexpr std::size_t kSmallRows = 256;

__global__ __launch_bounds__(kTileThreads) void Projection(
    const std::uint16_t* weight, const std::uint16_t* input, int rows,
    float* output, int channels, int inner) {
  const Tile tile = WaveTile();
  if (tile.row >= rows)
    return;
  Sums own[kTileFragments];
  Multiply<false>(weight, input, PaddedRows(rows), tile, channels, inner, own);
  const int row = tile.row + tile.part * 16 + threadIdx.x % 16;
  if (row >= rows)
    return;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i)
    Store(output + std::size_t(row) * channels + tile.channel + i * 16 +
              threadIdx.x % 32 / 16 * 8,
          own[i]);
}

// Brings the weights of 32 channels into the cache for up to 32 steps with one
// wait for memory, which the products would else have in every step.
__device__ __forceinline__ void Touch(Bytes weight, int stride, int steps) {
  constexpr int kLine = 128, kLines = 2 * kFragmentBytes / kLine;
  constexpr int kLoads = 8, kSteps = 32 / kLines;
  const int lane = threadIdx.x % 32;
  for (int first = 0; first < steps; first += kLoads * kSteps) {
    unsigned loaded = 0;
    unsigned values[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int step = min(first + i * kSteps + lane / kLines, steps - 1);
      values[i] = static_cast<unsigned char>(
          weight[std::size_t(step) * stride + lane % kLines * kLine]);
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i)
      loaded |= values[i];
    Keep(loaded);
  }
}

// Projection for few rows, with the same bits: tiles of 32 channels and rows.
// A wave alone leaves its unit's matrix cores idle between its products, so
// more waves with less work each finish sooner.
__global__ __launch_bounds__(kTileThreads) void SmallProjection(
    const std::uint16_t* weight, const std::uint16_t* input, int rows,
    float* output, int channels, int inner) {
  __shared__ Values shared[kTileWaves][kTileWaves][2][32];
  const int lane = threadIdx.x % 32;
  const int part = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int channel0 = blockIdx.y * 32, row0 = blockIdx.x * 32;
  const int steps = inner / 16;
  const int begin = steps * part / kTileWaves;
  const int end = steps * (part + 1) / kTileWaves;
  const int weight_stride = channels * 32;
  const int input_stride = PaddedRows(rows) * 32;
  const Bytes w =
      (Bytes)weight + std::size_t(begin) * weight_stride + channel0 * 32;
  Touch(w, weight_stride, end - begin);
  Sums sum[2][2]{};
  MultiplySteps<false, 2, 2>(
      w,
      (Bytes)input + std::size_t(begin) * input_stride + row0 * 32,
      weight_stride, input_stride, end - begin, sum);
  // Every wave stores one of the four fragments.
#pragma unroll
  for (int f = 0; f < kTileWaves; ++f) {
    shared[part][f][0][lane] = sum[f / 2][f % 2].s0123;
    shared[part][f][1][lane] = sum[f / 2][f % 2].s4567;
  }
  SynchronizeShared();
  const int row = row0 + part % 2 * 16 + lane % 16;
  if (row >= rows)
    return;
  Sums total;
  const auto from = [&](int p, int h) {
    return shared[p][part][h][lane];
  };
  total.s0123 = from(part, 0) + from(part ^ 1, 0) +
                (from(part ^ 2, 0) + from(part ^ 3, 0));
  total.s4567 = from(part, 1) + from(part ^ 1, 1) +
                (from(part ^ 2, 1) + from(part ^ 3, 1));
  Store(output + std::size_t(row) * channels + channel0 + part / 2 * 16 +
            lane / 16 * 8,
        total);
}

// A float32 number is the sum of three BF16 ones: the first has its upper eight
// significant bits, and the others have eight of the remaining 16 each.
constexpr int kExactParts = 3;
// Input columns of a segment, whose sums the waves add up on their own.
constexpr int kExactColumns = 128;

__global__ __launch_bounds__(256) void Split(const float* input,
                                             std::uint16_t* parts, int rows,
                                             int width, float low, float high) {
  const int row = blockIdx.x;
  for (int c = threadIdx.x; c < width; c += 256) {
    float rest = fminf(fmaxf(input[std::size_t(row) * width + c], low), high);
#pragma unroll
    for (int p = 0; p < kExactParts; ++p) {
      const unsigned upper = __float_as_uint(rest) & 0xffff0000U;
      parts[PackedIndex(PaddedRows(rows), row, p * width + c)] =
          static_cast<std::uint16_t>(upper >> 16);
      rest -= __uint_as_float(upper);
    }
  }
}

__global__ __launch_bounds__(kTileThreads) void ExactProjection(
    const std::uint16_t* weight, const std::uint16_t* parts, int rows,
    float* output, int channels, int inner, float low, float high) {
  const Tile tile = WaveTile();
  if (tile.row >= rows)
    return;
  Sums own[kTileFragments];
  // The matrix cores drop the last bits of a product that is much smaller than
  // the sum. So the small parts are added up before the large one, and every
  // wave has several short sums, which are then added as float32.
  const int steps = inner / 16;
  const int weight_stride = channels * 32, stride = PaddedRows(rows) * 32;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i)
    own[i] = Sums{};
#pragma nounroll
  for (int segment = 0; segment < steps; segment += kExactColumns / 16) {
    constexpr int kSteps = kExactColumns / 16 / kTileWaves;
    const int begin = segment + tile.part * kSteps;
    TileSums sum{};
#pragma nounroll
    for (int p = kExactParts - 1; p >= 0; --p)
      MultiplySteps<false>(
          (Bytes)weight + std::size_t(begin) * weight_stride +
              tile.channel * 32,
          (Bytes)parts + std::size_t(p * steps + begin) * stride +
              tile.row * 32,
          weight_stride, stride, kSteps, sum);
    Combine<true>(tile.part, sum, own);
    SynchronizeShared();
  }
  const int row = tile.row + tile.part * 16 + threadIdx.x % 16;
  if (row >= rows)
    return;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i) {
#pragma unroll
    for (int z = 0; z < 8; ++z)
      own[i][z] = fminf(fmaxf(own[i][z], low), high);
    Store(output + std::size_t(row) * channels + tile.channel + i * 16 +
              threadIdx.x % 32 / 16 * 8,
          own[i]);
  }
}

// The same for a single row. It leaves the matrix cores mostly idle, and is so
// little work that float64 sums, which round once at the end, take no time.
__global__ __launch_bounds__(256) void SingleRowProjection(
    const std::uint16_t* weight, const float* input, float* output,
    int channels, int inner, Range input_range, Range output_range) {
  constexpr int kWaves = 8;
  __shared__ double shared[kWaves][32];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int channel = blockIdx.x * 16 + lane % 16;
  double sum = 0.0;
  for (int k = wave * 16 + lane / 16 * 8; k < inner; k += kWaves * 16) {
    const Sums w = LoadWeights(weight + PackedIndex(channels, channel, k));
    const Sums x = LoadSums(input + k);
#pragma unroll
    for (int z = 0; z < 8; ++z)
      sum += static_cast<double>(w[z]) *
             fminf(fmaxf(x[z], input_range.low), input_range.high);
  }
  shared[wave][lane] = sum;
  __syncthreads();
  if (threadIdx.x >= 16)
    return;
  double total = 0.0;
  for (int w = 0; w < kWaves; ++w)
    total += shared[w][lane] + shared[w][lane + 16];
  output[channel] = fminf(fmaxf(static_cast<float>(total), output_range.low),
                          output_range.high);
}

// The first 32 channels of a tile gate the last 32.
__global__ __launch_bounds__(kTileThreads) void GatedProjection(
    const std::uint16_t* gate_up, const std::uint16_t* input, int rows,
    std::uint16_t* output, int width, int inner) {
  const Tile tile = WaveTile();
  if (tile.row >= rows)
    return;
  Sums own[kTileFragments];
  Multiply<false>(gate_up, input, PaddedRows(rows), tile, 2 * width, inner,
                  own);
  const int row = tile.row + tile.part * 16 + threadIdx.x % 16;
#pragma unroll
  for (int i = 0; i < kTileFragments / 2; ++i) {
    Sums x = own[i];
#pragma unroll
    for (int z = 0; z < 8; ++z)
      x[z] = GeluTanh(x[z]);
    StorePacked(output, PaddedRows(rows), row,
                tile.channel / 2 + i * 16 + threadIdx.x % 32 / 16 * 8,
                x * own[i + kTileFragments / 2]);
  }
}

// Half a wave has a row, in runs of eight adjacent columns.
template<int Runs, bool Residual>
__global__ __launch_bounds__(kNormThreads) void Norm(
    const float* update, const std::uint16_t* weight, float* state,
    const std::uint16_t* next_weight, std::uint16_t* output, unsigned rows,
    float scalar, float epsilon) {
  constexpr unsigned kWidth = Runs * 16 * 8;
  const unsigned row = blockIdx.x * (kNormThreads / 16) + threadIdx.x / 16;
  const unsigned part = threadIdx.x % 16;
  if (row >= rows)
    return;
  Sums x[Runs];
  const auto scale = [&] {
    Sums squares = 0.0F;
#pragma unroll
    for (int i = 0; i < Runs; ++i)
      squares += x[i] * x[i];
    return rsqrtf(SumHalf(squares) / static_cast<float>(kWidth) + epsilon);
  };
  float* const target = state + std::size_t{row} * kWidth + part * 8;
  if constexpr (Residual) {
#pragma unroll
    for (int i = 0; i < Runs; ++i)
      x[i] = LoadSums(update + std::size_t{row} * kWidth + (i * 16 + part) * 8);
    const float norm = scale();
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
      x[i] = (LoadSums(target + i * 128) +
              x[i] * norm * LoadWeights(weight + (i * 16 + part) * 8)) *
             scalar;
      Store(target + i * 128, x[i]);
    }
    if (output == nullptr)
      return;
    if (next_weight == nullptr) {
#pragma unroll
      for (int i = 0; i < Runs; ++i)
        StorePacked(output, PaddedRows(rows), row, (i * 16 + part) * 8, x[i]);
      return;
    }
  } else {
#pragma unroll
    for (int i = 0; i < Runs; ++i)
      x[i] = LoadSums(target + i * 128);
  }
  const float norm = scale();
#pragma unroll
  for (int i = 0; i < Runs; ++i)
    StorePacked(output, PaddedRows(rows), row, (i * 16 + part) * 8,
                x[i] * norm * LoadWeights(next_weight + (i * 16 + part) * 8));
}

template<bool Residual>
void LaunchNorm(const float* update, const void* weight, float* state,
                const void* next_weight, void* output, std::size_t rows,
                std::uint32_t width, float scalar, float epsilon,
                hipStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(rows + 15) / 16;
  const auto launch = [&](auto runs) {
    Norm<runs, Residual><<<blocks, kNormThreads, 0, stream>>>(
        update, static_cast<const std::uint16_t*>(weight), state,
        static_cast<const std::uint16_t*>(next_weight),
        static_cast<std::uint16_t*>(output), static_cast<unsigned>(rows),
        scalar, epsilon);
  };
  if (width == 512)
    launch(std::integral_constant<int, 4>{});
  else if (width == 768)
    launch(std::integral_constant<int, 6>{});
  else
    throw std::invalid_argument("EmbeddingGemma 2 norm width");
}

}  // namespace

void PackWeights(const std::uint16_t* weight, std::uint32_t channels,
                 std::uint32_t inner, bool gated, std::uint16_t* packed) {
  for (std::uint32_t channel = 0; channel < channels; ++channel) {
    const std::uint32_t row = gated ? channel / 64 * 32 + channel % 32 +
                                          channel % 64 / 32 * (channels / 2)
                                    : channel;
    for (std::uint32_t k = 0; k < inner; k += 8)
      std::memcpy(packed + PackedIndex(channels, channel, k),
                  weight + std::size_t{row} * inner + k, 16);
  }
}

void LaunchProjection(const void* weight, const void* input, std::size_t rows,
                      float* output, std::uint32_t channels,
                      std::uint32_t inner, hipStream_t stream) {
  if (rows <= kSmallRows) {
    const dim3 grid(static_cast<unsigned>(rows + 31) / 32, channels / 32);
    SmallProjection<<<grid, kTileThreads, 0, stream>>>(
        static_cast<const std::uint16_t*>(weight),
        static_cast<const std::uint16_t*>(input), static_cast<int>(rows),
        output, static_cast<int>(channels), static_cast<int>(inner));
    return;
  }
  Projection<<<ProjectionGrid(rows, channels, inner), kTileThreads, 0,
               stream>>>(static_cast<const std::uint16_t*>(weight),
                         static_cast<const std::uint16_t*>(input),
                         static_cast<int>(rows), output,
                         static_cast<int>(channels), static_cast<int>(inner));
}

void LaunchExactProjection(const void* weight, const float* input, void* parts,
                           std::size_t rows, float* output,
                           std::uint32_t channels, std::uint32_t inner,
                           Range input_range, Range output_range,
                           hipStream_t stream) {
  if (inner % kExactColumns != 0)
    throw std::invalid_argument("EmbeddingGemma 2 exact projection width");
  if (rows == 1) {
    SingleRowProjection<<<channels / 16, 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(weight), input, output,
        static_cast<int>(channels), static_cast<int>(inner), input_range,
        output_range);
    return;
  }
  const int count = static_cast<int>(rows);
  Split<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
      input, static_cast<std::uint16_t*>(parts), count, static_cast<int>(inner),
      input_range.low, input_range.high);
  ExactProjection<<<ProjectionGrid(rows, channels, inner), kTileThreads, 0,
                    stream>>>(static_cast<const std::uint16_t*>(weight),
                              static_cast<const std::uint16_t*>(parts), count,
                              output, static_cast<int>(channels),
                              static_cast<int>(inner), output_range.low,
                              output_range.high);
}

void LaunchGatedProjection(const void* gate_up, const void* input,
                           std::size_t rows, void* output, std::uint32_t width,
                           std::uint32_t inner, hipStream_t stream) {
  GatedProjection<<<ProjectionGrid(rows, 2 * width, inner), kTileThreads, 0,
                    stream>>>(static_cast<const std::uint16_t*>(gate_up),
                              static_cast<const std::uint16_t*>(input),
                              static_cast<int>(rows),
                              static_cast<std::uint16_t*>(output),
                              static_cast<int>(width), static_cast<int>(inner));
}

void LaunchPackedNorm(const float* state, const void* weight, void* output,
                      std::size_t rows, std::uint32_t width, float epsilon,
                      hipStream_t stream) {
  LaunchNorm<false>(nullptr, nullptr, const_cast<float*>(state), weight, output,
                    rows, width, 1.0F, epsilon, stream);
}

void LaunchResidualNorm(const float* update, const void* weight, float* state,
                        const void* next_weight, void* output, std::size_t rows,
                        std::uint32_t width, float epsilon, hipStream_t stream,
                        float scalar) {
  LaunchNorm<true>(update, weight, state, next_weight, output, rows, width,
                   scalar, epsilon, stream);
}

}  // namespace gufo::models::embedding_gemma2::hip
