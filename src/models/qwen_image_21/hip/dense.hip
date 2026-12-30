#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
#include "src/models/qwen_image_21/hip/wmma.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {
// Exact byte permutation of [row][K] into the fragments of wmma.hpp:
// [K/16][row/16][K%16/8][row%16][8]. Adjacent blocks traverse columns first so
// source pages remain resident while packing a 64-row strip. A padded LDS tile
// coalesces both sides of the permutation. Padding rows are zero.
__global__ void PackDense(const std::uint16_t* input, std::uint16_t* output,
                          int rows, int cols) {
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64;
  const int row = tid / 4, col = (tid % 4) * 16;
  uint4 a{}, b{};
  if (first_row + row < rows && first_col + col < cols) {
    const auto source =
        input + std::size_t(first_row + row) * cols + first_col + col;
    a = *reinterpret_cast<const uint4*>(source);
    b = *reinterpret_cast<const uint4*>(source + 8);
  }
  *reinterpret_cast<uint4*>(&tile[row][col]) = a;
  *reinterpret_cast<uint4*>(&tile[row][col + 8]) = b;
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  const int padded = PaddedRows(rows);
  if (first_row + dest_row < padded && first_col + part * 16 < cols) {
    auto dest = output + std::size_t(first_col / 16 + part) * padded * 16 +
                (first_row + dest_row / 16 * 16) * 16 + dest_row % 16 * 8;
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 128) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

enum class Output {
  kRows,    // [row][channel]
  kSwiGlu,  // SiLU(gate) * up in PackDense layout
  kValues,  // value blocks of Attention128
};

// Packed operands feed WMMA directly. FP32 accumulation follows increasing K;
// no LDS staging, extra weight copy, probability narrowing or tensor
// conversion. SwiGLU fuses both trained projections and preserves each BF16
// boundary. A wave keeps its operands in registers and refills each one right
// after its last use, so that loads run ahead of the products. The weights of
// `Ahead` steps wait in registers. The waves of a work group stay within
// kInStep steps of each other, so that they share the cache lines they load.
template<int M, int N, int WM, int WN, int Ahead, Output Kind = Output::kRows>
__launch_bounds__(WM * WN * 32) __global__
    void DenseProjection(const std::uint16_t* w, const std::uint16_t* up,
                         const std::uint16_t* x, std::uint16_t* y, int n, int m,
                         int k, int stride) {
  constexpr int G = Kind == Output::kSwiGlu ? 2 : 1;
  constexpr int WR = M / (WM * 16), WT = N / (WN * 16), R = WR * G;
  constexpr int kInStep = 8;
  static_assert(kInStep % Ahead == 0);
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int r0 = blockIdx.y * M + wave / WN * WR * 16;
  const int t0 =
      (blockIdx.z * gridDim.x + blockIdx.x) * N + wave % WN * WT * 16;
  if (t0 >= n)
    return;
  const std::size_t padded = PaddedRows(n);
  unsigned w_offset = r0 * 32 + slot * 16, x_offset = t0 * 32 + slot * 16;
  Bytes pw[2] = {(Bytes)w, (Bytes)up}, px = (Bytes)x;
  Fragment a[Ahead][R], b[WT];
  Accumulator acc[R][WT]{};
  const auto load_a = [&](int step, int i) {
    Barrier();
    OpaqueVector(w_offset);
    a[step][i] = Load(pw[i % G] + i / G * 512, w_offset);
    Barrier();
  };
  const auto load_b = [&](int j) {
    Barrier();
    OpaqueVector(x_offset);
    b[j] = Load(px + j * 512, x_offset);
    Barrier();
  };
  const auto next_weights = [&](bool more) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (more)
        pw[g] += m * 32;
      OpaqueScalar(pw[g]);
    }
  };
#pragma unroll
  for (int step = 0; step < Ahead; ++step) {
    next_weights(step);
#pragma unroll
    for (int i = 0; i < R; ++i)
      load_a(step, i);
  }
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_b(j);
  // The number of steps is a multiple of Ahead. The last ones reload
  // themselves.
  for (int left = k / 16; left > 0; left -= Ahead) {
    if (left % kInStep == 0)
      __syncthreads();
#pragma unroll
    for (int step = 0; step < Ahead; ++step) {
      next_weights(left - step > Ahead);
#pragma unroll
      for (int j = 0; j < WT; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
          // Swapped operands transpose the product.
          if constexpr (Kind == Output::kValues)
            acc[i][j] = Bf16Product(b[j], a[step][i], acc[i][j]);
          else
            acc[i][j] = Bf16Product(a[step][i], b[j], acc[i][j]);
          if (j == WT - 1)
            load_a(step, i);
        }
        if (j == 0) {
          if (left - step > 1)
            px += padded * 32;
          OpaqueScalar(px);
        }
        load_b(j);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int r = r0 + i * 16, t = t0 + j * 16;
      if constexpr (Kind == Output::kValues) {
        // Every lane holds one channel of the even or the odd rows.
        union {
          _Float16 h[8];
          uint4 v;
        } value;
#pragma unroll
        for (int z = 0; z < 8; ++z)
          value.h[z] = t + 2 * z + half < n
                           ? static_cast<_Float16>(float(Bf16(acc[i][j][z])))
                           : _Float16(0);
        if (t < n)
          *reinterpret_cast<uint4*>(
              y +
              (std::size_t(r / 128) * stride + t / 16) * 2 * HeadBlock(128) +
              HeadBlock(128) + r % 128 * 16 + half * 128 + slot * 8) = value.v;
      } else {
        const auto channel = [&](int z) -> unsigned {
          if constexpr (Kind == Output::kSwiGlu) {
            const auto gate = Bf16(acc[2 * i][j][z]);
            const auto value = Bf16(acc[2 * i + 1][j][z]);
            return Bf16(float(SiluBf16(gate)) * float(value)).data;
          } else {
            return Bf16(acc[i][j][z]).data;
          }
        };
        unsigned own[4];
#pragma unroll
        for (int z = 0; z < 4; ++z)
          own[z] = channel(2 * z) | channel(2 * z + 1) << 16;
        const uint4 run = HalfRow(own, half);
        auto* target =
            Kind == Output::kSwiGlu
                ? y + (r / 16 * padded + t) * 16 + half * 128 + slot * 8
                : y + std::size_t(t + slot) * m + r + half * 8;
        if (t + slot < n)
          *reinterpret_cast<uint4*>(target) = run;
      }
    }
}

// Work groups run in x, y, z order. Passes over about 2048 rows leave their
// input in the 32 MiB system-level cache for the next channels, and keep the
// lines of longer outputs from evicting each other. A few more rows cost less
// than another pass over the weights.
dim3 Tiles(int rows, int tile, int channels) {
  const unsigned tiles = (rows + tile - 1) / tile;
  const unsigned passes = std::max((rows + 512) / 2048, 1);
  return {(tiles + passes - 1) / passes, static_cast<unsigned>(channels),
          passes};
}

// Longer inputs leave the L2 cache between the tiles that read them; their
// projections keep more weights waiting.
constexpr int kLongRows = 2048;

}  // namespace

bool DenseShape(int channels, int inner) {
  return (channels == 4096 &&
          (inner == 64 || inner == 4096 || inner == 12288)) ||
         ((channels == 64 || channels == 1024 || channels == 12288) &&
          inner == 4096);
}

void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream) {
  PackDense<<<dim3((cols + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
      input, output, rows, cols);
}

bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream) {
  if (rows < 1 || !DenseShape(channels, inner))
    return false;
  if (channels == 64)
    // The final image projection needs the same accumulation order across
    // BLAS database updates. Small channel tiles also expose enough parallel
    // work at low image resolutions.
    DenseProjection<16, 32, 1, 2, 1>
        <<<dim3((rows + 31) / 32, channels / 16), 64, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  else if (rows <= 64 || (rows <= 256 && channels == 4096))
    DenseProjection<128, 32, 2, 2, 1>
        <<<dim3((rows + 31) / 32, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  else if (rows <= kLongRows)
    DenseProjection<128, 128, 2, 2, 1>
        <<<Tiles(rows, 128, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  else
    DenseProjection<128, 128, 2, 2, 2>
        <<<Tiles(rows, 128, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  return true;
}

void DenseValues(const std::uint16_t* weights, const std::uint16_t* input,
                 std::uint16_t* output, int stride, int rows, int channels,
                 hipStream_t stream) {
  if (rows <= 256)
    DenseProjection<128, 32, 2, 2, 1, Output::kValues>
        <<<dim3((rows + 31) / 32, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, 4096, stride);
  else if (rows <= kLongRows)
    DenseProjection<128, 128, 2, 2, 1, Output::kValues>
        <<<Tiles(rows, 128, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, 4096, stride);
  else
    DenseProjection<128, 128, 2, 2, 2, Output::kValues>
        <<<Tiles(rows, 128, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, 4096, stride);
}

bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream) {
  if (rows < 1 || channels != 12288 || inner != 4096)
    return false;
  if (rows <= 64)
    DenseProjection<128, 32, 4, 2, 1, Output::kSwiGlu>
        <<<dim3((rows + 31) / 32, channels / 128), 256, 0, stream>>>(
            gate, up, input, output, rows, channels, inner, 0);
  else if (rows <= kLongRows)
    DenseProjection<64, 128, 2, 2, 2, Output::kSwiGlu>
        <<<Tiles(rows, 128, channels / 64), 128, 0, stream>>>(
            gate, up, input, output, rows, channels, inner, 0);
  else
    DenseProjection<128, 192, 4, 3, 2, Output::kSwiGlu>
        <<<Tiles(rows, 192, channels / 128), 384, 0, stream>>>(
            gate, up, input, output, rows, channels, inner, 0);
  return true;
}
}  // namespace gufo::models::qwen_image_21::hip
