#include "projections.hpp"

#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {

constexpr unsigned kNormThreads = 256;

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

// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), as x / (1 + 2^-e).
__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kLinear = -2.30220820F, kCubic = kLinear * 0.044715F;
  const float exponent = x * fmaf(kCubic, x * x, kLinear);
  return x / (1.0F + __builtin_amdgcn_exp2f(exponent));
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
    float epsilon) {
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
      x[i] = LoadSums(target + i * 128) +
             x[i] * norm * LoadWeights(weight + (i * 16 + part) * 8);
      Store(target + i * 128, x[i]);
    }
    if (next_weight == nullptr)
      return;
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
                std::uint32_t width, float epsilon, hipStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(rows + 15) / 16;
  const auto launch = [&](auto runs) {
    Norm<runs, Residual><<<blocks, kNormThreads, 0, stream>>>(
        update, static_cast<const std::uint16_t*>(weight), state,
        static_cast<const std::uint16_t*>(next_weight),
        static_cast<std::uint16_t*>(output), static_cast<unsigned>(rows),
        epsilon);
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
  Projection<<<ProjectionGrid(rows, channels, inner), kTileThreads, 0,
               stream>>>(static_cast<const std::uint16_t*>(weight),
                         static_cast<const std::uint16_t*>(input),
                         static_cast<int>(rows), output,
                         static_cast<int>(channels), static_cast<int>(inner));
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
                    rows, width, epsilon, stream);
}

void LaunchResidualNorm(const float* update, const void* weight, float* state,
                        const void* next_weight, void* output, std::size_t rows,
                        std::uint32_t width, float epsilon,
                        hipStream_t stream) {
  LaunchNorm<true>(update, weight, state, next_weight, output, rows, width,
                   epsilon, stream);
}

}  // namespace gufo::models::embedding_gemma2::hip
