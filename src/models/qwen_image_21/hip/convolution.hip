#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <utility>

#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
#include "src/models/qwen_image_21/hip/wmma.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {
constexpr int PaddedChannels(int channels) {
  return (channels + 15) / 16 * 16;
}

// Eight BF16 channels.
union Chunk {
  uint4 v;
  uint2 low;
  std::uint16_t h[8];
};

__device__ __forceinline__ float Value(std::uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ float Round(float x) {
  return Value(Bf16(x).data);
}

// Trained [output][channel][tap] weights to [output][channel / 16][tap]
// [channel % 16], with zeros for padding channels.
__global__ void OrderTaps(const std::uint16_t* w, std::uint16_t* y,
                          int channels, int taps) {
  const int columns = PaddedChannels(channels) * taps;
  for (int k = threadIdx.x; k < columns; k += blockDim.x) {
    const int c = k / (16 * taps) * 16 + k % 16, tap = k / 16 % taps;
    y[std::size_t(blockIdx.x) * columns + k] =
        c < channels ? w[(std::size_t(blockIdx.x) * channels + c) * taps + tap]
                     : 0;
  }
}

// Rows of pixels to the image blocks of Convolution. Every lane owns a pixel
// of the image or of its zero border.
__global__ void ImageBlocks(const std::uint16_t* x, std::uint16_t* y,
                            int height, int width, int channels) {
  const int row = blockIdx.y;
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= width + 2)
    return;
  const bool inside =
      row >= 1 && row <= height && column >= 1 && column <= width;
  const auto* source =
      x + (std::size_t(row - 1) * width + column - 1) * channels;
  const int padded = PaddedChannels(channels);
  auto* target = y + std::size_t(row) * padded * (width + 2) + column * 8;
  for (int c = 0; c < padded; c += 8) {
    Chunk chunk{};
    if (inside && c < channels) {
      if (channels >= 8)
        chunk.v = *reinterpret_cast<const uint4*>(source + c);
      else
        chunk.low = *reinterpret_cast<const uint2*>(source);
    }
    *reinterpret_cast<uint4*>(target) = chunk.v;
    target += (width + 2) * 8;
  }
}

// The value of lane i ^ Distance.
template<int Distance>
__device__ __forceinline__ float Neighbor(float x) {
  constexpr unsigned kLanes = [] {
    unsigned lanes = 0;
    for (int i = 0; i < 8; ++i)
      lanes |= unsigned(i ^ Distance) << (3 * i);
    return lanes;
  }();
  return __uint_as_float(__builtin_amdgcn_mov_dpp8(__float_as_uint(x), kLanes));
}

// The same blocks after the RMS norm over channels and SiLU that precede a
// convolution; every operation rounds to BF16. Four lanes share a pixel, so
// that registers hold all its channels between the norm and the scaling.
// Indexed registers keep the code inside the instruction cache.
template<int Channels>
__global__ __launch_bounds__(256) void NormalizedBlocks(
    const std::uint16_t* x, const std::uint16_t* gamma, std::uint16_t* y,
    int height, int width) {
  using Group = unsigned __attribute__((ext_vector_type(32)));
  constexpr int kChunks = Channels / 8, kGroups = (kChunks + 31) / 32;
  const int row = blockIdx.y, part = threadIdx.x % 4;
  const int column = blockIdx.x * 64 + threadIdx.x / 4;
  if (column >= width + 2)
    return;
  Group groups[kGroups]{};
  float even = 0, odd = 0;
  if (row >= 1 && row <= height && column >= 1 && column <= width) {
    const auto* source = reinterpret_cast<const unsigned*>(
        x + (std::size_t(row - 1) * width + column - 1) * Channels + part * 2);
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
      for (int c = 0; c < min(32, kChunks - g * 32); ++c)
        groups[g][c] = source[(g * 32 + c) * 4];
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
#pragma unroll
      for (int c = 0; c < min(32, kChunks - g * 32); ++c) {
        const float a = __uint_as_float(groups[g][c] << 16),
                    b = __uint_as_float(groups[g][c] & 0xffff0000U);
        even += a * a;
        odd += b * b;
      }
  }
  // Channels i and i + 4 of eight, then i and i + 2, then even and odd ones.
  even += Neighbor<2>(even), odd += Neighbor<2>(odd);
  even += Neighbor<1>(even), odd += Neighbor<1>(odd);
  const float inverse = 1.0F / fmaxf(sqrtf(even + odd), 1e-12F);
  const float scale = sqrtf(static_cast<float>(Channels));
  const auto value = [&](unsigned v, unsigned w) {
    const float x = Round(Round(__uint_as_float(v) * inverse) * scale);
    return unsigned(SiluBf16(Bf16(x * __uint_as_float(w))).data);
  };
  auto* weights = reinterpret_cast<const unsigned*>(gamma) + part;
  auto* target =
      reinterpret_cast<unsigned*>(
          y + std::size_t(row) * Channels * (width + 2) + column * 8) +
      part;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
#pragma clang loop unroll(disable)
    for (int c = 0; c < min(32, kChunks - g * 32); ++c) {
      const unsigned v = groups[g][c], w = *weights;
      *target = value(v << 16, w << 16) |
                value(v & 0xffff0000U, w & 0xffff0000U) << 16;
      weights += 4;
      target += (width + 2) * 4;
    }
  }
}

// Convolution with packed weights. Image blocks are
// [y + 1][channel / 8][x + 1][8] with a zero border: the 16 pixels of a
// fragment are adjacent at every tap and need no staging. A wave computes 32
// pixels of two image rows. 1x1 kernels read plain rows, all of them as one
// image row, by 64 pixels. FP32 accumulation covers all taps of 16 channels,
// then of the next 16. The product rounds to BF16 before the bias and before
// the residual. A work group has WM, WN and WY waves along the outputs, the
// columns and the rows. They stay in step, as they read the same cache lines.
template<int WR, int WM, int WN, int WY, int Kernel, Sampling Mode>
__launch_bounds__(WM * WN * WY * 32) __global__
    void Convolution(const std::uint16_t* x, const std::uint16_t* w,
                     const std::uint16_t* bias, const std::uint16_t* residual,
                     std::uint16_t* y, int height, int width, int channels,
                     int outputs) {
  constexpr int WT = 4, TY = Kernel == 3 ? 2 : 1, TX = WT / TY;
  constexpr bool kHalf = Mode == Sampling::kHalf;
  constexpr bool kDouble = Mode == Sampling::kDouble;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int row =
      __builtin_amdgcn_readfirstlane((blockIdx.z * WY + wave / (WM * WN)) * TY);
  const int r0 = (blockIdx.x * WM + wave / WN % WM) * WR * 16;
  int t0 = (blockIdx.y * WN + wave % WN) * TX * 16;
  if (t0 >= width || row >= height)
    return;
  // Stay inside plain rows: the last tiles may overlap.
  if constexpr (Kernel == 1)
    t0 = max(0, min(t0, width - TX * 16));
  // Byte distances of the two halves of 16 channels, and of 16 pixels.
  std::size_t chunk = 16, step = channels * 32;
  std::size_t row_bytes = 0;
  int last = 0;
  unsigned offset = unsigned(t0 + slot) * channels * 2, middle = 0;
  if constexpr (Kernel == 3) {
    chunk = ((kHalf ? width * 2 : kDouble ? width / 2 : width) + 2) * 16;
    step = kHalf ? 512 : kDouble ? 128 : 256;
    row_bytes = chunk * (channels / 8);
    last = (kHalf ? height * 2 : kDouble ? height / 2 : height) + 1;
    // Pairs of upscaled pixels share a source pixel, so that the middle tap
    // addresses other pixels than its neighbors do.
    offset = (kHalf     ? (t0 + slot) * 2 + 1
              : kDouble ? (t0 + slot + 1) / 2
                        : t0 + slot) *
             16;
    middle = (t0 + slot + 2) / 2 * 16;
  }
  const auto weight_step = PaddedChannels(outputs) * 32;
  Bytes pw = (Bytes)w, image = (Bytes)x, low[TY], high[TY];
  int line = 0, column = 0;
  const auto aim = [&] {
#pragma unroll
    for (int t = 0; t < TY; ++t) {
      // The second row of the last tile may not exist.
      const int source = min(last, kHalf     ? (row + t) * 2 + line + 1
                                   : kDouble ? (row + t + line + 1) / 2
                                             : row + t + line);
      low[t] =
          image + source * row_bytes + (kDouble ? column / 2 : column) * 16;
      high[t] = low[t] + chunk;
      OpaqueScalar(low[t]);
      OpaqueScalar(high[t]);
    }
  };
  aim();
  Fragment a[WR], b[WT];
  Accumulator acc[WR][WT]{};
  unsigned w_offset = r0 * 32 + slot * 16, x_offset = offset;
  const auto load_a = [&](int i) {
    Barrier();
    OpaqueVector(w_offset);
    a[i] = Load(pw + i * 512, w_offset);
    Barrier();
  };
  const auto load_b = [&](int j) {
    Barrier();
    OpaqueVector(x_offset);
    b[j] = Load(low[j / TX] + j % TX * step, x_offset,
                high[j / TX] + j % TX * step, x_offset);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < WR; ++i)
    load_a(i);
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_b(j);
  int until = 1;
#pragma clang loop unroll(disable)
  for (int left = channels / 16 * Kernel * Kernel; left; --left) {
    if (--until == 0) {
      until = 9;
      __syncthreads();
    }
    // Refill each operand right after its last use, so that loads run ahead of
    // the products. The last ones reload valid operands.
    if (left > 1) {
      pw += weight_step;
      if (++column == Kernel) {
        column = 0;
        if (++line == Kernel) {
          line = 0;
          image += 2 * chunk;
        }
      }
      aim();
      if constexpr (kDouble)
        x_offset = column == 1 ? middle : offset;
    }
    OpaqueScalar(pw);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < WR; ++i) {
        acc[i][j] = Bf16Product(a[i], b[j], acc[i][j]);
        if (j == WT - 1)
          load_a(i);
      }
      load_b(j);
    }
  }
  // Only the final RGBA projection has fewer than eight outputs.
  const bool wide = WR > 1 || outputs >= 16;
  const auto read = [&](const std::uint16_t* source) {
    Chunk value{};
    if (wide)
      value.v = *reinterpret_cast<const uint4*>(source);
    else if (half == 0)
      value.low = *reinterpret_cast<const uint2*>(source);
    return value;
  };
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int r = r0 + i * 16 + half * 8;
    Chunk add{};
    if (bias)
      add = read(bias + r);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int t = t0 + j % TX * 16 + slot, at_row = row + j / TX;
      const std::size_t at = (std::size_t(at_row) * width + t) * outputs + r;
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = Bf16(acc[i][j][2 * z]).data |
                 unsigned(Bf16(acc[i][j][2 * z + 1]).data) << 16;
      Chunk value{.v = HalfRow(own, half)};
      if (t < width && at_row < height) {
#pragma unroll
        for (int z = 0; z < 8; ++z)
          value.h[z] = Bf16(Value(value.h[z]) + Value(add.h[z])).data;
        if (residual) {
          const Chunk other = read(residual + at);
#pragma unroll
          for (int z = 0; z < 8; ++z)
            value.h[z] = Bf16(Value(value.h[z]) + Value(other.h[z])).data;
        }
        if (wide)
          *reinterpret_cast<uint4*>(y + at) = value.v;
        else if (half == 0)
          *reinterpret_cast<uint2*>(y + at) = value.low;
      }
    }
  }
}
}  // namespace

bool ConvolutionShape(int channels, int outputs, int kernel) {
  return ((kernel == 3 && channels == 4) ||
          ((kernel == 1 || kernel == 3) && channels >= 16 &&
           channels % 16 == 0)) &&
         (outputs == 4 || (outputs >= 16 && outputs % 16 == 0));
}

int ConvolutionColumns(int channels, int kernel) {
  return PaddedChannels(channels) * kernel * kernel;
}

void OrderConvolution(const std::uint16_t* weights, std::uint16_t* output,
                      int outputs, int channels, int kernel,
                      hipStream_t stream) {
  OrderTaps<<<outputs, 256, 0, stream>>>(weights, output, channels,
                                         kernel * kernel);
}

bool PackImage(const std::uint16_t* input, const std::uint16_t* gamma,
               std::uint16_t* output, int height, int width, int channels,
               hipStream_t stream) {
  if (!gamma) {
    ImageBlocks<<<dim3((width + 2 + 255) / 256, height + 2), 256, 0, stream>>>(
        input, output, height, width, channels);
    return true;
  }
  const auto run = [&]<int... Channels>(
                       std::integer_sequence<int, Channels...>) {
    const dim3 grid((width + 2 + 63) / 64, height + 2);
    return ((channels == Channels &&
             (NormalizedBlocks<Channels>
              <<<grid, 256, 0, stream>>>(input, gamma, output, height, width),
              true)) ||
            ...);
  };
  return run(
      std::integer_sequence<int, 96, 144, 192, 288, 384, 576, 768, 1152>());
}

bool Convolve(const std::uint16_t* input, const std::uint16_t* weights,
              const std::uint16_t* bias, const std::uint16_t* residual,
              std::uint16_t* output, int height, int width, int channels,
              int outputs, int kernel, Sampling sampling, hipStream_t stream) {
  if (!ConvolutionShape(channels, outputs, kernel) || height < 1 || width < 1 ||
      (sampling != Sampling::kSame && (kernel != 3 || outputs % 96)) ||
      (sampling == Sampling::kHalf && (height % 2 || width % 2)))
    return false;
  if (sampling == Sampling::kHalf) {
    height /= 2;
    width /= 2;
  } else if (sampling == Sampling::kDouble) {
    height *= 2;
    width *= 2;
  } else if (kernel == 1) {
    width *= height;
    height = 1;
  }
  const auto launch = [&]<int WR, int WM, int WY, int Kernel, Sampling Mode>() {
    constexpr int WN = 2, TY = Kernel == 3 ? 2 : 1, TX = 4 / TY;
    Convolution<WR, WM, WN, WY, Kernel, Mode>
        <<<dim3(PaddedChannels(outputs) / (WR * WM * 16),
                (width + WN * TX * 16 - 1) / (WN * TX * 16),
                (height + WY * TY - 1) / (WY * TY)),
           WM * WN * WY * 32, 0, stream>>>(input, weights, bias, residual,
                                           output, height, width,
                                           PaddedChannels(channels), outputs);
  };
  if (sampling == Sampling::kHalf)
    launch.template operator()<3, 1, 2, 3, Sampling::kHalf>();
  else if (sampling == Sampling::kDouble)
    launch.template operator()<3, 1, 2, 3, Sampling::kDouble>();
  else if (kernel == 3 && outputs % 48 == 0)
    launch.template operator()<3, 1, 2, 3, Sampling::kSame>();
  else if (kernel == 3)
    launch.template operator()<1, 1, 2, 3, Sampling::kSame>();
  else if (outputs % 144 == 0)
    launch.template operator()<3, 3, 1, 1, Sampling::kSame>();
  else if (outputs % 96 == 0)
    launch.template operator()<3, 2, 1, 1, Sampling::kSame>();
  else
    launch.template operator()<1, 1, 1, 1, Sampling::kSame>();
  return true;
}
}  // namespace gufo::models::qwen_image_21::hip
