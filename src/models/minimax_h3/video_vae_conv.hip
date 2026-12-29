#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "src/models/minimax_h3/video_vae_conv.hip.hpp"
#include "src/models/minimax_h3/video_vae_panel.hip.hpp"

namespace gufo::minimax_h3::video_vae_conv {
namespace {

using video_vae_ops::Accumulate;
using video_vae_ops::ConstantFloat8;
using video_vae_ops::Float4;
using video_vae_ops::Float8;
using video_vae_ops::Global;
using video_vae_ops::GlobalFloat4;
using video_vae_ops::kColumnGroup;
using video_vae_ops::kRowGroup;
using video_vae_ops::Load4;
using video_vae_ops::OpaqueVector;
using video_vae_ops::ScheduleBarrier;

constexpr int kFrequencies = 36;
constexpr int kBlock = 4;  // Output pixels along each side of a block.
constexpr int kProductWaves = 8;
constexpr int kRows = kRowGroup, kColumns = kColumnGroup;

constexpr int Divide(int value, int by) {
  return (value + by - 1) / by;
}

__global__ void PackWeightsKernel(const float* weight, float* packed,
                                  Shape shape) {
  const int output = blockIdx.x * 32 + threadIdx.x % 32;
  const int input = blockIdx.y * 4 + threadIdx.x / 32;
  const int tap = blockIdx.z;
  const int positions = shape.kernel * shape.kernel;
  const int groups = shape.winograd ? kFrequencies : positions;
  const int output_groups = Divide(shape.outputs, kColumns);
  const bool inside = output < shape.outputs && input < shape.inputs;
  const float* source =
      weight +
      ((static_cast<std::size_t>(output) * shape.inputs + input) * shape.taps +
       tap) *
          positions;
  for (int group = 0; group < groups; ++group) {
    double value = 0.0;
    if (inside && shape.winograd) {
      constexpr double kTransform[6][3] = {{1.0 / 4, 0.0, 0.0},
                                           {-1.0 / 6, -1.0 / 6, -1.0 / 6},
                                           {-1.0 / 6, 1.0 / 6, -1.0 / 6},
                                           {1.0 / 24, 1.0 / 12, 1.0 / 6},
                                           {1.0 / 24, -1.0 / 12, 1.0 / 6},
                                           {0.0, 0.0, 1.0}};
      for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
          value += kTransform[group / 6][y] * kTransform[group % 6][x] *
                   source[y * 3 + x];
    } else if (inside) {
      value = source[group];
    }
    const std::size_t panel =
        static_cast<std::size_t>(group) * output_groups + output / kColumns;
    packed[((panel * shape.terms() + input) * shape.taps + shape.taps - 1 -
            tap) *
               kColumns +
           output % kColumns] = static_cast<float>(value);
  }
}

__device__ __forceinline__ int Reflect(int index, int extent) {
  // Positions past the last block's edge take any value: nothing uses them.
  index = min(abs(index), 2 * extent - 2);
  return max(index >= extent ? 2 * (extent - 1) - index : index, 0);
}

// The normalization and SiLU of four channels of a frame.
struct Activation {
  Float4 scale, shift;
  bool active;

  __device__ __forceinline__ Activation(const float* factors, int frame,
                                        int channel, int channels)
      : scale{}, shift{}, active(factors != nullptr) {
    if (active) {
      factors += static_cast<std::size_t>(frame) * 2 * channels + channel;
      scale = Load4(factors);
      shift = Load4(factors + channels);
    }
  }
  __device__ __forceinline__ Float4 operator()(Float4 x) const {
    if (!active)
      return x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float value = fmaf(x[i], scale[i], shift[i]);
      x[i] = value / (1.0F + expf(-value));
    }
    return x;
  }
};

struct GatherArguments {
  const float* input;
  const float* factors;
  // [frame][frequency or kernel position][rows / 16][channel][rows % 16]
  float* packed;
  int channels, height, width;
  int kernel, stride, pad;
  int output_width;
  int first{0};
  int row_groups{0};
  // Elements of `packed` from one frequency or kernel position to the next.
  std::size_t matrix_stride{0};
};

// Sixteen output positions of a plain kernel by thirty-two channels.
__global__ __launch_bounds__(128) void GatherKernel(GatherArguments args) {
  const int lane = threadIdx.x % 32, slot = lane % kRows;
  const int channel = blockIdx.y * 32 + threadIdx.x / 32 * 8 + lane / 16 * 4;
  if (channel >= args.channels)
    return;
  const int position = args.first + blockIdx.x * kRows + slot;
  const int y = position / args.output_width * args.stride - args.pad;
  const int x = position % args.output_width * args.stride - args.pad;
  const float* frame = args.input +
                       static_cast<std::size_t>(blockIdx.z) * args.height *
                           args.width * args.channels +
                       channel;
  const Activation activation(args.factors, blockIdx.z, channel, args.channels);
  const int positions = args.kernel * args.kernel;
  for (int k = 0; k < positions; ++k) {
    const int source = Reflect(y + k / args.kernel, args.height) * args.width +
                       Reflect(x + k % args.kernel, args.width);
    const Float4 value = activation(Load4(frame + source * args.channels));
    float* target =
        args.packed +
        (static_cast<std::size_t>(blockIdx.z) * positions + k) *
            args.matrix_stride +
        (static_cast<std::size_t>(blockIdx.x) * args.channels + channel) *
            kRows +
        slot;
#pragma unroll
    for (int c = 0; c < 4; ++c)
      target[c * kRows] = value[c];
  }
}

// One dimension of the F(4, 3) input transform.
__device__ __forceinline__ void TransformInput(const Float4 (&d)[6],
                                               Float4 (&v)[6]) {
  const Float4 even = d[4] - 4.0F * d[2], odd = d[3] - 4.0F * d[1];
  const Float4 near = d[4] - d[2], far = d[3] - d[1];
  v[0] = 4.0F * d[0] - 5.0F * d[2] + d[4];
  v[1] = even + odd;
  v[2] = even - odd;
  v[3] = near + 2.0F * far;
  v[4] = near - 2.0F * far;
  v[5] = 4.0F * d[1] - 5.0F * d[3] + d[5];
}

// The input transform of sixteen 4x4 blocks by thirty-two channels.
__global__ __launch_bounds__(128) void ForwardKernel(GatherArguments args) {
  const int lane = threadIdx.x % 32, slot = lane % kRows;
  const int channel = blockIdx.y * 32 + threadIdx.x / 32 * 8 + lane / 16 * 4;
  if (channel >= args.channels)
    return;
  const int across = Divide(args.width, kBlock);
  const int block = args.first + blockIdx.x * kRows + slot;
  const int top = block / across * kBlock - 1;
  const int left = block % across * kBlock - 1;
  const float* frame = args.input +
                       static_cast<std::size_t>(blockIdx.z) * args.height *
                           args.width * args.channels +
                       channel;
  const Activation activation(args.factors, blockIdx.z, channel, args.channels);
  int columns[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    columns[i] = Reflect(left + i, args.width) * args.channels;
  // All loads go out before the first is needed.
  Float4 pixels[6][6];
#pragma unroll
  for (int y = 0; y < 6; ++y) {
    const float* row =
        frame + static_cast<std::size_t>(Reflect(top + y, args.height)) *
                    args.width * args.channels;
#pragma unroll
    for (int x = 0; x < 6; ++x)
      pixels[y][x] = Load4(row + columns[x]);
  }
  ScheduleBarrier();
  Float4 partial[6][6];
#pragma unroll
  for (int y = 0; y < 6; ++y) {
    Float4 d[6];
#pragma unroll
    for (int x = 0; x < 6; ++x)
      d[x] = activation(pixels[y][x]);
    TransformInput(d, partial[y]);
    ScheduleBarrier();
  }
  const std::size_t stride = args.matrix_stride;
  float* target =
      args.packed + blockIdx.z * kFrequencies * stride +
      (static_cast<std::size_t>(blockIdx.x) * args.channels + channel) * kRows +
      slot;
#pragma unroll
  for (int x = 0; x < 6; ++x) {
    const Float4 d[6] = {partial[0][x], partial[1][x], partial[2][x],
                         partial[3][x], partial[4][x], partial[5][x]};
    Float4 v[6];
    TransformInput(d, v);
#pragma unroll
    for (int y = 0; y < 6; ++y)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        target[(y * 6 + x) * stride + c * kRows] = v[y][c];
  }
}

struct ProductArguments {
  const float* weights;
  const float* input;
  const float* bias{nullptr};  // Null adds nothing.
  float* output{nullptr};
  float2* statistics{nullptr};
  // Elements of `input` from one matrix to the next, and of `output` from one
  // frame and one matrix to the next.
  std::size_t input_stride{0};
  std::size_t frame_stride{0};
  std::size_t matrix_stride{0};
  int terms, outputs;
  // A plain kernel adds up its positions; the Winograd form keeps the products
  // of its frequencies apart.
  int matrices, positions;
  int taps, time_stride;
  int frames;
  int rows{0}, row_groups{0};
  int statistics_chunks{0};  // Of a frame.
  bool accumulate{false};
};

// output[t][matrix][row][o] = sum over tap, k and i of weights[matrix or
// k][tap][o][i] * input[t * time_stride - (taps - 1) + tap][matrix or
// k][row][i]. The waves of a group take sixteen rows each, of the same frame or
// of later ones, and share the weights.
__global__ __launch_bounds__(kProductWaves *
                             32) void ProductKernel(ProductArguments) {
  // The multiplication needs nearly every scalar register, so the arguments are
  // read once before it and again after it.
  const auto read_arguments = [] {
    auto* source = __builtin_amdgcn_kernarg_segment_ptr();
    __asm__("" : "+s"(source));
    ProductArguments arguments;
    __builtin_memcpy(&arguments, (const void*)source, sizeof(arguments));
    return arguments;
  };
  ProductArguments args = read_arguments();
  const unsigned lane = threadIdx.x % 32;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int index = blockIdx.x * kProductWaves + wave;
  const int frame = index % args.frames, group = index / args.frames;
  if (group >= args.row_groups)
    return;
  const int newest = frame * args.time_stride;
  const int output_groups = Divide(args.outputs, kColumns);
  const int input_matrices = args.matrices * args.positions;
  unsigned offset = lane * sizeof(Float4);
  OpaqueVector(offset);
  Float4 sums[kRows]{};
  const int taps = min(args.taps, newest + 1);
  const std::ptrdiff_t frame_step =
      input_matrices * static_cast<std::ptrdiff_t>(args.input_stride) / 8;
  // Every channel takes the current frame first, then the older ones, so that
  // waves of successive frames read the same rows at about the same time.
  const std::ptrdiff_t next_channel = 2 + taps * frame_step;
  const unsigned unused_taps = (args.taps - taps) * kColumns * sizeof(float);
  for (int position = 0; position < args.positions; ++position) {
    const int matrix = blockIdx.z + position;
    auto rows_source =
        (ConstantFloat8)(args.input + newest * frame_step * 8 +
                         matrix * args.input_stride +
                         static_cast<std::size_t>(group) * args.terms * kRows);
    auto columns_source =
        (Global)(args.weights +
                 (static_cast<std::size_t>(matrix) * output_groups +
                  blockIdx.y) *
                     args.terms * args.taps * kColumns);
    int left = taps;
    Accumulate(
        sums, args.terms * taps,
        [&](Float8(&row)[2]) {
          row[0] = rows_source[0];
          row[1] = rows_source[1];
          rows_source -= frame_step;
        },
        [&] {
          const Float4 column =
              *reinterpret_cast<GlobalFloat4>(columns_source + offset);
          columns_source += kColumns * sizeof(float);
          if (--left == 0) {
            left = taps;
            rows_source += next_channel;
            columns_source += unused_taps;
          }
          return column;
        });
  }
  args = read_arguments();
  const int column = blockIdx.y * kColumns + lane * 4;
  if (column >= args.outputs)
    return;
  const Float4 bias =
      args.bias != nullptr ? Load4(args.bias + column) : Float4{};
  float* target = args.output + frame * args.frame_stride +
                  blockIdx.z * args.matrix_stride +
                  static_cast<std::size_t>(group) * kRows * args.outputs +
                  column;
  float sum = 0.0F, square = 0.0F;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (group * kRows + r >= args.rows)
      break;
    Float4 value = sums[r] + bias;
    auto* const slot = reinterpret_cast<Float4*>(
        target + static_cast<std::size_t>(r) * args.outputs);
    if (args.accumulate)
      value += *slot;
    *slot = value;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      sum += value[c];
      square = fmaf(value[c], value[c], square);
    }
  }
  if (args.statistics != nullptr)
    args.statistics[static_cast<std::size_t>(frame * args.statistics_chunks +
                                             group) *
                        (args.outputs / 4) +
                    column / 4] = {sum, square};
}

struct InverseArguments {
  const float* products;  // [frame][frequency][row][output]
  const float* bias;
  float* output;
  float2* statistics;
  int outputs, height, width;
  int first, rows;
  std::size_t matrix_stride;  // Of `products`.
  bool accumulate;
};

__device__ __forceinline__ void TransformOutput(const Float4 (&m)[6],
                                                Float4 (&y)[4]) {
  const Float4 near = m[1] + m[2], near_odd = m[1] - m[2];
  const Float4 far = m[3] + m[4], far_odd = m[3] - m[4];
  y[0] = m[0] + near + far;
  y[1] = near_odd + 2.0F * far_odd;
  y[2] = near + 4.0F * far;
  y[3] = near_odd + 8.0F * far_odd + m[5];
}

// The output transform: a wave turns 128 outputs of one block into 4x4 pixels.
__global__ __launch_bounds__(256) void InverseKernel(InverseArguments args) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  const int channel = blockIdx.y * kColumns + threadIdx.x % 32 * 4;
  if (row >= args.rows || channel >= args.outputs)
    return;
  const int across = Divide(args.width, kBlock);
  const int block = args.first + row;
  const int top = block / across * kBlock, left = block % across * kBlock;
  const std::size_t stride = args.matrix_stride;
  const float* source = args.products + blockIdx.z * kFrequencies * stride +
                        static_cast<std::size_t>(row) * args.outputs + channel;
  Float4 products[6][6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
#pragma unroll
    for (int x = 0; x < 6; ++x)
      products[i][x] = Load4(source + (i * 6 + x) * stride);
  ScheduleBarrier();
  Float4 partial[4][6];
#pragma unroll
  for (int x = 0; x < 6; ++x) {
    Float4 m[6], y[4];
#pragma unroll
    for (int i = 0; i < 6; ++i)
      m[i] = products[i][x];
    TransformOutput(m, y);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partial[i][x] = y[i];
  }
  const Float4 bias = Load4(args.bias + channel);
  float* plane = args.output +
                 static_cast<std::size_t>(blockIdx.z) * args.height *
                     args.width * args.outputs +
                 channel;
  float sum = 0.0F, square = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Float4 y[4];
    TransformOutput(partial[i], y);
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      if (top + i >= args.height || left + x >= args.width)
        continue;
      Float4 value = y[x] + bias;
      auto* const slot = reinterpret_cast<Float4*>(
          plane + (static_cast<std::size_t>(top + i) * args.width + left + x) *
                      args.outputs);
      if (args.accumulate)
        value += *slot;
      *slot = value;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        sum += value[c];
        square = fmaf(value[c], value[c], square);
      }
    }
  }
  if (args.statistics != nullptr)
    args.statistics[(static_cast<std::size_t>(blockIdx.z) * across *
                         Divide(args.height, kBlock) +
                     block) *
                        (args.outputs / 4) +
                    channel / 4] = {sum, square};
}

// A wave adds up one group of one frame.
__global__ __launch_bounds__(32) void NormalizationKernel(
    const float2* statistics, const float* weight, const float* bias,
    float* factors, int chunks, int positions, int channels, float epsilon) {
  const int lane = threadIdx.x, group = blockIdx.x;
  const int per_group = channels / kNormGroups, vectors = per_group / 4;
  const float2* source =
      statistics + (static_cast<std::size_t>(blockIdx.y) * chunks * channels +
                    group * per_group) /
                       4;
  float sum = 0.0F, square = 0.0F;
  for (int i = lane; i < chunks * vectors; i += 32) {
    const float2 part =
        source[static_cast<std::size_t>(i / vectors) * (channels / 4) +
               i % vectors];
    sum += part.x;
    square += part.y;
  }
#pragma unroll
  for (int offset = 16; offset != 0; offset >>= 1) {
    sum += __shfl_xor(sum, offset, 32);
    square += __shfl_xor(square, offset, 32);
  }
  if (lane >= per_group)
    return;
  const auto count = static_cast<float>(positions * per_group);
  const float mean = sum / count;
  const float variance = fmaxf(square / count - mean * mean, 0.0F);
  const int channel = group * per_group + lane;
  const float scale = rsqrtf(variance + epsilon) * weight[channel];
  float* target = factors + blockIdx.y * 2 * channels + channel;
  target[0] = scale;
  target[channels] = bias[channel] - mean * scale;
}

// Two chunks are in flight: the products of one run beside the output of the
// chunk before it and the input of the next.
constexpr int kInFlight = 2;
// Elements between matrices, without which all of them would compete for the
// same cache sets. A multiple of 8, the alignment of a load.
constexpr std::size_t kPadding = 64;

std::size_t PaddedStride(int rows, int channels) {
  return static_cast<std::size_t>(rows) * channels + kPadding;
}

}  // namespace

std::size_t PackedWeightBytes(const Shape& shape) {
  return static_cast<std::size_t>(
             shape.winograd ? kFrequencies : shape.kernel * shape.kernel) *
         shape.taps * shape.terms() * Divide(shape.outputs, kColumns) *
         kColumns * sizeof(float);
}

void LaunchPackWeights(const float* weight, const Shape& shape, float* packed,
                       hipStream_t stream) {
  hipLaunchKernelGGL(PackWeightsKernel,
                     dim3(Divide(shape.outputs, kColumns) * kColumns / 32,
                          shape.terms() / 4, shape.taps),
                     dim3(128), 0, stream, weight, packed, shape);
}

Plane OutputPlane(const Convolution& convolution) {
  return {.frames = Divide(convolution.plane.frames, convolution.time_stride),
          .height = convolution.plane.height / convolution.stride,
          .width = convolution.plane.width / convolution.stride};
}

namespace {
// Statistics cover sixteen positions each: a Winograd block or a wave's rows.
int StatisticsChunks(const Convolution& convolution) {
  const Plane plane = OutputPlane(convolution);
  return convolution.weights->shape.winograd
             ? Divide(plane.height, kBlock) * Divide(plane.width, kBlock)
             : Divide(plane.height * plane.width, kRows);
}

// Launches the kernels of one step after those of the last one, and in no order
// among themselves: while some wait for memory, others compute.
class Step {
public:
  explicit Step(hipStream_t stream) : stream_(stream) {}

  template<typename Arguments>
  void Launch(void (*kernel)(Arguments), dim3 grid, dim3 threads,
              Arguments arguments) {
    void* values[] = {&arguments};
    (void)hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grid,
                             threads, values, 0, stream_, nullptr, nullptr,
                             first_ ? 0 : hipExtAnyOrderLaunch);
    first_ = false;
  }

private:
  hipStream_t stream_;
  bool first_{true};
};

}  // namespace

std::size_t StatisticsElements(const Convolution& convolution) {
  return static_cast<std::size_t>(OutputPlane(convolution).frames) *
         StatisticsChunks(convolution) * convolution.weights->shape.outputs / 4;
}

void LaunchConvolution(const Convolution& convolution, float* scratch,
                       hipStream_t stream) {
  const Shape& shape = convolution.weights->shape;
  const Plane& plane = convolution.plane;
  const Plane target = OutputPlane(convolution);
  const int terms = shape.terms();
  const int positions = target.height * target.width;
  // Rows of the product: blocks, or output positions of a plain kernel.
  const int rows = shape.winograd ? Divide(plane.height, kBlock) *
                                        Divide(plane.width, kBlock)
                                  : positions;
  const int input_matrices =
      shape.winograd ? kFrequencies : shape.kernel * shape.kernel;
  const std::size_t row_elements =
      static_cast<std::size_t>(plane.frames) * terms +
      (shape.winograd ? static_cast<std::size_t>(target.frames) * shape.outputs
                      : 0U);
  const std::size_t padding = static_cast<std::size_t>(input_matrices) *
                              (plane.frames + target.frames) * kPadding;
  const int chunk =
      static_cast<int>((kScratchBytes / sizeof(float) / kInFlight - padding) /
                       (input_matrices * row_elements)) /
      kRows * kRows;
  assert(chunk > 0);
  const int chunks = Divide(rows, chunk);
  const auto count = [&](int index) {
    return std::min(chunk, rows - index * chunk);
  };
  const std::size_t packed_stride = PaddedStride(chunk, terms);
  const std::size_t packed_elements =
      packed_stride * input_matrices * plane.frames;
  const std::size_t product_stride = PaddedStride(chunk, shape.outputs);
  const std::size_t product_elements =
      product_stride * kFrequencies * target.frames;
  const auto packed = [&](int index) {
    return scratch + index % kInFlight * packed_elements;
  };
  const auto products = [&](int index) {
    return scratch + kInFlight * packed_elements +
           index % kInFlight * product_elements;
  };

  for (int index = 0; index < chunks + kInFlight; ++index) {
    Step step(stream);
    if (const int current = index - 1; current >= 0 && current < chunks) {
      ProductArguments product{.weights = convolution.weights->packed,
                               .input = packed(current),
                               .input_stride = packed_stride,
                               .terms = terms,
                               .outputs = shape.outputs,
                               .matrices = 1,
                               .positions = 1,
                               .taps = shape.taps,
                               .time_stride = convolution.time_stride,
                               .frames = target.frames,
                               .rows = count(current),
                               .row_groups = Divide(count(current), kRows)};
      if (shape.winograd) {
        product.output = products(current);
        product.matrices = kFrequencies;
        product.matrix_stride = product_stride;
        product.frame_stride = product_stride * kFrequencies;
      } else {
        const int first = current * chunk;
        product.bias = convolution.weights->bias;
        product.output = convolution.output +
                         static_cast<std::size_t>(first) * shape.outputs;
        product.positions = input_matrices;
        product.frame_stride =
            static_cast<std::size_t>(positions) * shape.outputs;
        product.accumulate = convolution.accumulate;
        if (convolution.statistics != nullptr) {
          product.statistics =
              convolution.statistics + first / kRows * (shape.outputs / 4);
          product.statistics_chunks = StatisticsChunks(convolution);
        }
      }
      step.Launch(
          ProductKernel,
          dim3(Divide(product.row_groups * product.frames, kProductWaves),
               Divide(shape.outputs, kColumns), product.matrices),
          dim3(kProductWaves * 32), product);
    }
    if (const int last = index - 2; shape.winograd && last >= 0) {
      step.Launch(InverseKernel,
                  dim3(Divide(count(last), 8), Divide(shape.outputs, kColumns),
                       target.frames),
                  dim3(256),
                  InverseArguments{.products = products(last),
                                   .bias = convolution.weights->bias,
                                   .output = convolution.output,
                                   .statistics = convolution.statistics,
                                   .outputs = shape.outputs,
                                   .height = target.height,
                                   .width = target.width,
                                   .first = last * chunk,
                                   .rows = count(last),
                                   .matrix_stride = product_stride,
                                   .accumulate = convolution.accumulate});
    }
    if (index < chunks) {
      const int groups = Divide(count(index), kRows);
      step.Launch(
          shape.winograd ? ForwardKernel : GatherKernel,
          dim3(groups, Divide(terms, 32), plane.frames), dim3(128),
          GatherArguments{.input = convolution.input,
                          .factors = convolution.factors,
                          .packed = packed(index),
                          .channels = terms,
                          .height = plane.height,
                          .width = plane.width,
                          .kernel = shape.kernel,
                          .stride = convolution.stride,
                          .pad = convolution.stride == 1 ? shape.kernel / 2 : 0,
                          .output_width = target.width,
                          .first = index * chunk,
                          .matrix_stride = packed_stride});
    }
  }
}

void LaunchNormalization(const Convolution& source, const float* weight,
                         const float* bias, float epsilon, float* factors,
                         hipStream_t stream) {
  const Plane plane = OutputPlane(source);
  hipLaunchKernelGGL(
      NormalizationKernel, dim3(kNormGroups, plane.frames), dim3(32), 0, stream,
      source.statistics, weight, bias, factors, StatisticsChunks(source),
      plane.height * plane.width, source.weights->shape.outputs, epsilon);
}

}  // namespace gufo::minimax_h3::video_vae_conv
