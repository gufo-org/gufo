#include "projections.hpp"

#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "exact.hip.hpp"
#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {

constexpr unsigned kNormThreads = 256;

// Above this many rows the waves of Projection fill the compute units.
constexpr std::size_t kSmallRows = 256;

__global__ __launch_bounds__(kTileThreads) void Projection(
    const std::uint16_t* weight, const std::uint16_t* input, int rows,
    float* output, int channels, int inner) {
  Tile tile = WaveTile();
  tile.channel = blockIdx.x * 64;
  tile.row = blockIdx.y * 64;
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

// Input columns of a segment, whose sums the waves add up on their own.
constexpr int kExactColumns = 128;

__global__ __launch_bounds__(256) void Split(const float* input,
                                             std::uint16_t* parts, int rows,
                                             int width, Range range) {
  const int row = blockIdx.x;
  for (int c = threadIdx.x; c < width; c += 256)
    StoreExactLanes(
        parts, rows, row, width, c,
        fminf(fmaxf(input[std::size_t(row) * width + c], range.low),
              range.high));
}

__device__ __forceinline__ Sums Clip(Sums x, Range range) {
#pragma unroll
  for (int z = 0; z < 8; ++z)
    x[z] = fminf(fmaxf(x[z], range.low), range.high);
  return x;
}

// What becomes of a lane's sums of eight channels from `channel` on, and of the
// eight that are 32 channels further.
template<ExactUse Use>
__device__ __forceinline__ void Finish(Sums (&x)[2], int row, int channel,
                                       int rows, int channels, void* output,
                                       Range range, Range next) {
  x[0] = Clip(x[0], range);
  x[1] = Clip(x[1], range);
  if constexpr (Use == ExactUse::kGlu) {
#pragma unroll
    for (int z = 0; z < 8; ++z)
      x[0][z] = x[0][z] / (1 + expf(-x[1][z]));
    Store(static_cast<float*>(output) + std::size_t(row) * (channels / 2) +
              channel / 64 * 32 + channel % 64,
          x[0]);
    return;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if constexpr (Use == ExactUse::kStore) {
      Store(static_cast<float*>(output) + std::size_t(row) * channels +
                channel + i * 32,
            x[i]);
    } else {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        x[i][z] = x[i][z] / (1 + expf(-x[i][z]));
      StoreExact(static_cast<std::uint16_t*>(output), rows, row, channels,
                 channel + i * 32, Clip(x[i], next));
    }
  }
}

// Tiles of 64 channels by 32 rows. The four waves split the inner dimension.
template<ExactUse Use>
__global__ __launch_bounds__(kTileThreads) void ExactProjection(
    const std::uint16_t* weight, const std::uint16_t* parts, int rows,
    void* output, int channels, int inner, Range range, Range next) {
  constexpr int kSegment = kExactColumns / 16;
  constexpr int kSteps = kSegment / kTileWaves;
  constexpr int kOutputs = 4, kInputs = 2;
  __shared__ Values shared[kTileWaves][kTileWaves][2][2][32];
  const int lane = threadIdx.x % 32;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int channel0 = blockIdx.y * 64, row0 = blockIdx.x * 32;
  const int steps = inner / 16;
  const int weight_stride = channels * 32, stride = PaddedRows(rows) * 32;
  Bytes w = (Bytes)weight + std::size_t(wave * kSteps) * weight_stride +
            channel0 * 32;
  Bytes x =
      (Bytes)parts +
      std::size_t((kExactParts - 1) * steps + wave * kSteps) * stride +
      row0 * 32;
  unsigned weight_offset = Swizzle(lane % 16) * 16, offset = lane % 16 * 16;
  Fragment weights[kSteps][kOutputs], inputs[kInputs];
  const auto load_weight = [&](int step, int i) {
    Barrier();
    OpaqueVector(weight_offset);
    weights[step][i] = LoadFragment(
        w + step * weight_stride + i * kFragmentBytes, weight_offset);
    Barrier();
  };
  const auto load_input = [&](int j) {
    Barrier();
    if (j == 0)
      OpaqueScalar(x);
    OpaqueVector(offset);
    inputs[j] = LoadFragment(x + j * kFragmentBytes, offset);
    Barrier();
  };
  Repeat<kSteps>([&](auto step) {
    Repeat<kOutputs>([&](auto i) { load_weight(step, i); });
  });
  Repeat<kInputs>([&](auto j) { load_input(j); });
  Sums own[2]{};
  // The matrix cores drop the last bits of a product that is much smaller than
  // the sum. So the small parts are added up before the large one, and every
  // wave has several short sums, which are then added as float32.
#pragma nounroll
  for (int segment = 0; segment < steps; segment += kSegment) {
    const bool last = segment + kSegment >= steps;
    if (!last)
      w += kSegment * weight_stride;
    OpaqueScalar(w);
    Sums sum[kOutputs][kInputs]{};
    // The weights stay in registers for all parts. As in MultiplySteps(), every
    // register is refilled right after its last use.
    Repeat<kExactParts>([&](auto part) {
      Repeat<kSteps>([&](auto step) {
        if (step < kSteps - 1)
          x += stride;
        else if (part < kExactParts - 1)
          x -= (steps + kSteps - 1) * stride;
        else if (!last)
          x += ((kExactParts - 1) * steps + kSegment - kSteps + 1) * stride;
        Repeat<kInputs>([&](auto j) {
          Repeat<kOutputs>([&](auto i) {
            // One register bank each for the weights, the input and the sums.
            constexpr int kWeight = step * kOutputs + i;
            constexpr int kInput = kSteps * kOutputs + j;
            constexpr int kSum = kSteps * kOutputs + kInputs + j * kOutputs + i;
            ProductIn<16 + kWeight * 8, 17 + kInput * 8, 18 + kSum * 8>(
                weights[step][i], inputs[j], sum[i][j]);
            if (part == kExactParts - 1 && j == kInputs - 1)
              load_weight(step, i);
          });
          load_input(j);
        });
      });
    });
    // Every wave adds up 16 rows of two of the four fragments of channels.
#pragma unroll
    for (int to = 0; to < kTileWaves; ++to) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const Sums& value = sum[to / 2 + i * 2][to % 2];
        shared[wave][to][i][0][lane] = value.s0123;
        shared[wave][to][i][1][lane] = value.s4567;
      }
    }
    SynchronizeShared();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto from = [&](int p, int half) {
        return shared[p][wave][i][half][lane];
      };
      own[i].s0123 += from(wave, 0) + from(wave ^ 1, 0) +
                      (from(wave ^ 2, 0) + from(wave ^ 3, 0));
      own[i].s4567 += from(wave, 1) + from(wave ^ 1, 1) +
                      (from(wave ^ 2, 1) + from(wave ^ 3, 1));
    }
    SynchronizeShared();
  }
  const int row = row0 + wave % 2 * 16 + lane % 16;
  if (row < rows)
    Finish<Use>(own, row, channel0 + wave / 2 * 16 + lane / 16 * 8, rows,
                channels, output, range, next);
}

// The same for a single row. It leaves the matrix cores mostly idle, and is so
// little work that float64 sums, which round once at the end, take no time.
template<ExactUse Use>
__global__ __launch_bounds__(256) void SingleRowProjection(
    const std::uint16_t* weight, const std::uint16_t* parts, void* output,
    int channels, int inner, Range range, Range next) {
  constexpr int kWaves = 8;
  __shared__ double shared[kWaves][32];
  __shared__ float totals[64];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#pragma nounroll
  for (int fragment = 0; fragment < kTileFragments; ++fragment) {
    const int channel = blockIdx.x * 64 + fragment * 16 + lane % 16;
    double sum = 0.0;
    for (int k = wave * 16 + lane / 16 * 8; k < inner; k += kWaves * 16) {
      const Sums w = LoadWeights(weight + PackedIndex(channels, channel, k));
      Sums x = 0.0F;
#pragma unroll
      for (int p = kExactParts - 1; p >= 0; --p)
        x += LoadWeights(parts + PackedIndex(PaddedRows(1), 0, p * inner + k));
#pragma unroll
      for (int z = 0; z < 8; ++z)
        sum += static_cast<double>(w[z]) * x[z];
    }
    shared[wave][lane] = sum;
    __syncthreads();
    if (threadIdx.x < 16) {
      double total = 0.0;
#pragma unroll
      for (int w = 0; w < kWaves; ++w)
        total += shared[w][lane] + shared[w][lane + 16];
      totals[fragment * 16 + lane] = static_cast<float>(total);
    }
    __syncthreads();
  }
  // Four lanes have eight channels of each half.
  if (threadIdx.x >= 4)
    return;
  Sums own[2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int z = 0; z < 8; ++z)
      own[i][z] = totals[i * 32 + lane * 8 + z];
  Finish<Use>(own, 0, blockIdx.x * 64 + lane * 8, 1, channels, output, range,
              next);
}

template<ExactUse Use>
void LaunchExact(const void* weight, const void* parts, std::size_t rows,
                 void* output, std::uint32_t channels, std::uint32_t inner,
                 Range range, Range next, hipStream_t stream) {
  if (inner % kExactColumns != 0)
    throw std::invalid_argument("EmbeddingGemma 2 exact projection width");
  const auto* const w = static_cast<const std::uint16_t*>(weight);
  const auto* const x = static_cast<const std::uint16_t*>(parts);
  if (rows == 1)
    SingleRowProjection<Use><<<channels / 64, 256, 0, stream>>>(
        w, x, output, static_cast<int>(channels), static_cast<int>(inner),
        range, next);
  else
    ExactProjection<Use>
        <<<dim3(static_cast<unsigned>(rows + 31) / 32, channels / 64),
           kTileThreads, 0, stream>>>(w, x, static_cast<int>(rows), output,
                                      static_cast<int>(channels),
                                      static_cast<int>(inner), range, next);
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
    // Fused explicitly: the compiler only fuses within a basic block, and may
    // fuse either of the first two products, so the bits would depend on how it
    // arranges the loads.
    Sums squares = x[1] * x[1];
    squares = __builtin_elementwise_fma(x[0], x[0], squares);
#pragma unroll
    for (int i = 2; i < Runs; ++i)
      squares = __builtin_elementwise_fma(x[i], x[i], squares);
    return rsqrtf(SumHalf(squares) / static_cast<float>(kWidth) + epsilon);
  };
  float* const target = state + std::size_t{row} * kWidth + part * 8;
  // The rows of all waves begin at multiples of 4 KiB, which share a memory
  // channel. So each wave begins with another run.
  const unsigned turn = __builtin_amdgcn_readfirstlane(row / 2) % Runs;
  const auto load = [&](const float* from, Sums (&runs)[Runs]) {
    Repeat<Runs>([&](auto first) {
      if (turn != first)
        return;
#pragma unroll
      for (int i = 0; i < Runs; ++i) {
        constexpr int kFirst = first;
        const int run = (i + kFirst) % Runs;
        runs[run] = LoadSums(from + run * 128);
      }
    });
  };
  if constexpr (Residual) {
    load(update + std::size_t{row} * kWidth + part * 8, x);
    Sums old[Runs];
    load(target, old);
    const float norm = scale();
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
      x[i] = (old[i] +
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
    load(target, x);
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
  Projection<<<dim3(channels / 64, PaddedRows(rows) / 64), kTileThreads, 0,
               stream>>>(static_cast<const std::uint16_t*>(weight),
                         static_cast<const std::uint16_t*>(input),
                         static_cast<int>(rows), output,
                         static_cast<int>(channels), static_cast<int>(inner));
}

void LaunchSplit(const float* input, void* parts, std::size_t rows,
                 std::uint32_t width, Range range, hipStream_t stream) {
  Split<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
      input, static_cast<std::uint16_t*>(parts), static_cast<int>(rows),
      static_cast<int>(width), range);
}

void LaunchExactProjection(ExactUse use, const void* weight, const void* parts,
                           std::size_t rows, void* output,
                           std::uint32_t channels, std::uint32_t inner,
                           Range range, Range next, hipStream_t stream) {
  const auto launch = use == ExactUse::kStore   ? LaunchExact<ExactUse::kStore>
                      : use == ExactUse::kSwish ? LaunchExact<ExactUse::kSwish>
                                                : LaunchExact<ExactUse::kGlu>;
  launch(weight, parts, rows, output, channels, inner, range, next, stream);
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
