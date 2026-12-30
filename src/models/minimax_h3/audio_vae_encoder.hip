// Model-private AudioVAE encoder. Activations are [stereo channel][position]
// [feature]; every convolution is an F32 GEMM over the columns that its kernel
// gathers, a bounded number of positions at a time.

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/rocblas_gemm.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/audio_vae_encoder.hpp"
#include "src/models/minimax_h3/audio_vae_ops.hip.hpp"
#include "src/models/minimax_h3/weight_loader.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::uint32_t kChannels = kH3AudioVaeStereoChannels;
constexpr std::uint32_t kLatents = kH3AudioVaeLatentChannels;
constexpr std::uint32_t kFirstWidth = 64;
constexpr std::array<std::uint32_t, 5> kStrides{2, 4, 4, 5, 5};
constexpr std::array<std::uint32_t, 3> kDilations{1, 3, 9};
constexpr std::uint32_t kWidth = kFirstWidth << kStrides.size();
constexpr std::uint32_t kHeads = 8;
constexpr std::uint32_t kHeadWidth = kWidth / kHeads;
constexpr std::uint32_t kMlpWidth = 2U * kLatents;
constexpr std::uint32_t kThreads = 256;
// Bounds the gathered columns of one GEMM.
constexpr std::size_t kColumnElements = 16ULL << 20U;

__global__ void SnakeKernel(const float* input, const float* alpha,
                            float* output, std::size_t elements,
                            std::uint32_t width) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float frequency = alpha[index & (width - 1U)];
  const float wave = sinf(frequency * input[index]);
  output[index] = input[index] + 1.0F / (frequency + 1e-9F) * (wave * wave);
}

// One workgroup gathers the columns of one position, [feature][tap].
__global__ void GatherKernel(const float* input, float* columns,
                             std::size_t first, std::uint32_t input_length,
                             std::uint32_t output_length, std::uint32_t width,
                             std::uint32_t kernel, std::uint32_t stride,
                             std::uint32_t padding, std::uint32_t dilation) {
  const std::size_t row = first + blockIdx.x;
  const std::size_t channel = row / output_length;
  const std::int64_t start =
      static_cast<std::int64_t>(row % output_length) * stride - padding;
  float* column =
      columns + static_cast<std::size_t>(blockIdx.x) * width * kernel;
  for (std::uint32_t feature = threadIdx.x; feature < width;
       feature += blockDim.x) {
    for (std::uint32_t tap = 0; tap < kernel; ++tap) {
      const std::int64_t position =
          start + static_cast<std::int64_t>(tap) * dilation;
      column[feature * kernel + tap] =
          position < 0 || position >= static_cast<std::int64_t>(input_length)
              ? 0.0F
              : input[(channel * input_length +
                       static_cast<std::size_t>(position)) *
                          width +
                      feature];
    }
  }
}

__device__ inline float Sum(float (&lanes)[kThreads], float value) {
  lanes[threadIdx.x] = value;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2U; stride != 0; stride >>= 1U) {
    if (threadIdx.x < stride) {
      lanes[threadIdx.x] += lanes[threadIdx.x + stride];
    }
    __syncthreads();
  }
  return lanes[0];
}

__global__ void LayerNormKernel(const float* input, const float* weight,
                                const float* bias, float* output,
                                std::uint32_t width) {
  __shared__ float lanes[kThreads];
  const float* source = input + static_cast<std::size_t>(blockIdx.x) * width;
  float* target = output + static_cast<std::size_t>(blockIdx.x) * width;
  float local = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += kThreads) {
    local += source[i];
  }
  const float mean = Sum(lanes, local) / static_cast<float>(width);
  __syncthreads();
  local = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += kThreads) {
    const float centered = source[i] - mean;
    local = fmaf(centered, centered, local);
  }
  const float scale =
      rsqrtf(Sum(lanes, local) / static_cast<float>(width) + 1e-5F);
  for (std::uint32_t i = threadIdx.x; i < width; i += kThreads) {
    target[i] = fmaf((source[i] - mean) * scale, weight[i], bias[i]);
  }
}

// Causal attention of one position. The heads are averaged instead of
// concatenated, and their 256 features then pooled to 32.
__global__ void AttentionKernel(const float* qkv, float* output,
                                std::uint32_t length) {
  __shared__ float lanes[kThreads];
  __shared__ float scores[kH3AudioVaeEncoderMaximumLatents];
  const std::uint32_t position = blockIdx.x % length;
  const float* rows =
      qkv + static_cast<std::size_t>(blockIdx.x - position) * 3U * kWidth;
  float mixed = 0.0F;
  for (std::uint32_t head = 0; head < kHeads; ++head) {
    const std::uint32_t offset = head * kHeadWidth;
    const float* query =
        rows + static_cast<std::size_t>(position) * 3U * kWidth + offset;
    float largest = -INFINITY;
    for (std::uint32_t key = threadIdx.x; key <= position; key += kThreads) {
      const float* row =
          rows + (static_cast<std::size_t>(key) * 3U + 1U) * kWidth + offset;
      float score = 0.0F;
      for (std::uint32_t i = 0; i < kHeadWidth; ++i) {
        score = fmaf(query[i], row[i], score);
      }
      scores[key] = score / 16.0F;  // sqrt(kHeadWidth)
      largest = fmaxf(largest, scores[key]);
    }
    lanes[threadIdx.x] = largest;
    __syncthreads();
    for (std::uint32_t stride = kThreads / 2U; stride != 0; stride >>= 1U) {
      if (threadIdx.x < stride) {
        lanes[threadIdx.x] =
            fmaxf(lanes[threadIdx.x], lanes[threadIdx.x + stride]);
      }
      __syncthreads();
    }
    largest = lanes[0];
    __syncthreads();
    float local = 0.0F;
    for (std::uint32_t key = threadIdx.x; key <= position; key += kThreads) {
      scores[key] = expf(scores[key] - largest);
      local += scores[key];
    }
    const float total = Sum(lanes, local);
    float value = 0.0F;
    for (std::uint32_t key = 0; key <= position; ++key) {
      value = fmaf(scores[key],
                   rows[(static_cast<std::size_t>(key) * 3U + 2U) * kWidth +
                        offset + threadIdx.x],
                   value);
    }
    mixed += value / total;
    __syncthreads();
  }
  lanes[threadIdx.x] = mixed / static_cast<float>(kHeads);
  __syncthreads();
  if (threadIdx.x < kLatents) {
    constexpr std::uint32_t kPooled = kHeadWidth / kLatents;
    float sum = 0.0F;
    for (std::uint32_t i = 0; i < kPooled; ++i) {
      sum += lanes[threadIdx.x * kPooled + i];
    }
    output[static_cast<std::size_t>(blockIdx.x) * kLatents + threadIdx.x] =
        sum / static_cast<float>(kPooled);
  }
}
static_assert(kHeadWidth == kThreads);

// gate = gelu_tanh(gate) * value
__global__ void GatedGeluKernel(float* gate, const float* value,
                                std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index < elements) {
    const float x = gate[index];
    const float gelu =
        0.5F * x *
        (1.0F + tanhf(0.7978845608028654F * (x + 0.044715F * x * x * x)));
    gate[index] = gelu * value[index];
  }
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool Check(hipError_t status, std::string_view operation, std::string* error) {
  if (status != hipSuccess) {
    SetError(error, "MiniMax H3 AudioVAE encoder: " + std::string(operation) +
                        ": " + hipGetErrorString(status));
  }
  return status == hipSuccess;
}

struct DeviceFree {
  void operator()(float* data) const noexcept { (void)hipFree(data); }
};
using DeviceFloats = std::unique_ptr<float, DeviceFree>;

bool Allocate(std::size_t elements, DeviceFloats* buffer, std::string* error) {
  void* data = nullptr;
  if (!Check(hipMalloc(&data, elements * sizeof(float)), "allocate", error)) {
    return false;
  }
  buffer->reset(static_cast<float*>(data));
  return true;
}

struct Linear {
  DeviceFloats weight;
  DeviceFloats bias;
  std::uint32_t input{0};  // Features times kernel taps.
  std::uint32_t output{0};
};

struct Convolution {
  Linear linear;
  DeviceFloats magnitude;  // Until the weights are normalized.
  std::uint32_t kernel{1};
  std::uint32_t stride{1};
  std::uint32_t padding{0};
  std::uint32_t dilation{1};
};

struct Norm {
  DeviceFloats weight;
  DeviceFloats bias;
};

struct ResidualUnit {
  std::array<DeviceFloats, 2> alpha;
  Convolution wide;
  Convolution narrow;
};

struct Block {
  std::array<ResidualUnit, kDilations.size()> units;
  DeviceFloats alpha;
  Convolution down;
};

}  // namespace

struct AudioVaeEncoder::Impl {
  const ModelInventory* inventory{nullptr};
  hipStream_t stream{nullptr};
  rocblas_handle handle{nullptr};
  std::array<float, kH3AudioVaeLatentChannels> mean{};
  std::array<float, kH3AudioVaeLatentChannels> deviation{};

  Convolution first;
  std::array<Block, kStrides.size()> blocks;
  DeviceFloats last_alpha;
  Convolution last;
  Norm attention_norm;
  Linear qkv;
  Linear attention_projection;
  Norm skip_norm;
  Linear skip_projection;
  Norm mlp_norm;
  Norm gate_norm;
  std::array<Linear, 3> mlp;
  Linear mean_projection;

  DeviceFloats columns;
  std::array<DeviceFloats, 3> scratch;
  std::size_t scratch_elements{0};

  // Only while Create runs; after the buffers that it writes.
  std::unique_ptr<WeightLoader> loader;
  const CancellationToken* cancellation{nullptr};

  ~Impl() {
    loader.reset();
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
    }
    if (handle != nullptr) {
      (void)rocblas_destroy_handle(handle);
    }
  }

  bool Load(const std::string& name, std::vector<std::uint64_t> shape,
            float* target, std::string* error) {
    const TensorDescriptor* descriptor = inventory->FindTensor(name);
    if (descriptor == nullptr || descriptor->dtype != DType::kFloat32 ||
        descriptor->shape != shape) {
      SetError(
          error,
          "MiniMax H3 AudioVAE encoder tensor is missing or differs: " + name);
      return false;
    }
    return loader->Load(*descriptor, target, cancellation, error);
  }

  bool Load(const std::string& name, std::vector<std::uint64_t> shape,
            DeviceFloats* target, std::string* error) {
    std::size_t elements = 1;
    for (const std::uint64_t size : shape) {
      elements *= size;
    }
    return Allocate(elements, target, error) &&
           Load(name, std::move(shape), target->get(), error);
  }

  bool LoadLinear(const std::string& name, std::uint32_t input,
                  std::uint32_t output, Linear* linear, std::string* error,
                  bool convolution = false) {
    linear->input = input;
    linear->output = output;
    std::vector<std::uint64_t> shape{output, input};
    if (convolution) {
      shape.push_back(1);
    }
    return Load(name + ".weight", std::move(shape), &linear->weight, error) &&
           Load(name + ".bias", {output}, &linear->bias, error);
  }

  bool LoadConvolution(const std::string& name, std::uint32_t input,
                       std::uint32_t output, Convolution* convolution,
                       std::string* error) {
    const std::uint32_t kernel = convolution->kernel;
    convolution->linear.input = input * kernel;
    convolution->linear.output = output;
    return Load(name + ".weight_v", {output, input, kernel},
                &convolution->linear.weight, error) &&
           Load(name + ".weight_g", {output, 1, 1}, &convolution->magnitude,
                error) &&
           Load(name + ".bias", {output}, &convolution->linear.bias, error);
  }

  bool LoadNorm(const std::string& name, std::uint32_t width, Norm* norm,
                std::string* error) {
    return Load(name + ".weight", {width}, &norm->weight, error) &&
           Load(name + ".bias", {width}, &norm->bias, error);
  }

  bool LoadWeights(std::string* error) {
    loader = WeightLoader::Create(*inventory, error);
    first.kernel = 7;
    first.padding = 3;
    if (loader == nullptr ||
        !LoadConvolution("encoder.block.0", 1, kFirstWidth, &first, error)) {
      return false;
    }
    std::vector<Convolution*> normalized{&first};
    std::uint32_t width = kFirstWidth;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      Block& block = blocks[i];
      const std::string base =
          "encoder.block." + std::to_string(i + 1U) + ".block.";
      for (std::size_t j = 0; j < block.units.size(); ++j) {
        ResidualUnit& unit = block.units[j];
        const std::string name = base + std::to_string(j) + ".block.";
        unit.wide.kernel = 7;
        unit.wide.dilation = kDilations[j];
        unit.wide.padding = 3U * kDilations[j];
        if (!Load(name + "0.alpha", {1, width, 1}, &unit.alpha[0], error) ||
            !LoadConvolution(name + "1", width, width, &unit.wide, error) ||
            !Load(name + "2.alpha", {1, width, 1}, &unit.alpha[1], error) ||
            !LoadConvolution(name + "3", width, width, &unit.narrow, error)) {
          return false;
        }
        normalized.push_back(&unit.wide);
        normalized.push_back(&unit.narrow);
      }
      block.down.stride = kStrides[i];
      block.down.kernel = 2U * kStrides[i];
      block.down.padding = (kStrides[i] + 1U) / 2U;
      if (!Load(base + "3.alpha", {1, width, 1}, &block.alpha, error) ||
          !LoadConvolution(base + "4", width, 2U * width, &block.down, error)) {
        return false;
      }
      normalized.push_back(&block.down);
      width *= 2U;
    }
    last.kernel = 3;
    last.padding = 1;
    normalized.push_back(&last);
    qkv.input = kWidth;
    qkv.output = 3U * kWidth;
    if (!Load("encoder.block.6.alpha", {1, kWidth, 1}, &last_alpha, error) ||
        !LoadConvolution("encoder.block.7", kWidth, kWidth, &last, error) ||
        !LoadNorm("pre_block.norm1", kWidth, &attention_norm, error) ||
        !Load("pre_block.attn.qkv.weight", {qkv.output, kWidth}, &qkv.weight,
              error) ||
        !Allocate(qkv.output, &qkv.bias, error) ||
        !Load("pre_block.attn.q_bias", {kWidth}, qkv.bias.get(), error) ||
        !Load("pre_block.attn.zero_k_bias", {kWidth}, qkv.bias.get() + kWidth,
              error) ||
        !Load("pre_block.attn.v_bias", {kWidth}, qkv.bias.get() + 2U * kWidth,
              error) ||
        !LoadLinear("pre_block.attn.proj", kLatents, kLatents,
                    &attention_projection, error) ||
        !LoadNorm("pre_block.norm3", kWidth, &skip_norm, error) ||
        !LoadLinear("pre_block.proj", kWidth, kLatents, &skip_projection,
                    error) ||
        !LoadNorm("pre_block.norm2", kLatents, &mlp_norm, error) ||
        !LoadNorm("pre_block.mlp.norm", kLatents, &gate_norm, error) ||
        !LoadLinear("pre_block.mlp.w0", kLatents, kMlpWidth, &mlp[0], error) ||
        !LoadLinear("pre_block.mlp.w1", kLatents, kMlpWidth, &mlp[1], error) ||
        !LoadLinear("pre_block.mlp.w2", kMlpWidth, kLatents, &mlp[2], error) ||
        !LoadLinear("mean_proj", kLatents, kLatents, &mean_projection, error,
                    /*convolution=*/true) ||
        !loader->Finish(error)) {
      return false;
    }
    loader.reset();
    for (Convolution* convolution : normalized) {
      const Linear& linear = convolution->linear;
      audio_vae_ops::LaunchWeightNorm(
          linear.weight.get(), convolution->magnitude.get(),
          linear.weight.get(), linear.output, linear.input, stream);
    }
    if (!Check(hipStreamSynchronize(stream), "normalize weights", error)) {
      return false;
    }
    for (Convolution* convolution : normalized) {
      convolution->magnitude.reset();
    }
    return Allocate(kColumnElements, &columns, error);
  }

  bool Apply(const Linear& linear, const float* input, float* output,
             std::size_t rows, std::string* error) {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const auto in = static_cast<rocblas_int>(linear.input);
    const auto out = static_cast<rocblas_int>(linear.output);
    const rocblas_status status = rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none, out,
        static_cast<rocblas_int>(rows), in, &alpha, linear.weight.get(),
        rocblas_datatype_f32_r, in, input, rocblas_datatype_f32_r, in, &beta,
        gufo::hip::BetaZeroGemmC(output, linear.output, rows),
        rocblas_datatype_f32_r, out, output, rocblas_datatype_f32_r, out,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 AudioVAE encoder GEMM failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    audio_vae_ops::LaunchAddConvBias(output, linear.bias.get(), rows,
                                     linear.output, stream);
    return true;
  }

  // Returns the length of the output through `length`.
  bool Convolve(const Convolution& convolution, const float* input,
                float* output, std::uint32_t* length, std::string* error) {
    const Linear& linear = convolution.linear;
    const std::uint32_t kernel = convolution.kernel;
    const std::uint32_t input_length = *length;
    *length = (input_length + 2U * convolution.padding -
               convolution.dilation * (kernel - 1U) - 1U) /
                  convolution.stride +
              1U;
    const std::size_t rows = static_cast<std::size_t>(kChannels) * *length;
    if (kernel == 1U) {
      return Apply(linear, input, output, rows, error);
    }
    const std::size_t limit = kColumnElements / linear.input;
    const std::uint32_t width = linear.input / kernel;
    for (std::size_t row = 0; row < rows; row += limit) {
      const std::size_t count = std::min(limit, rows - row);
      hipLaunchKernelGGL(
          GatherKernel, dim3(count), dim3(std::min(width, kThreads)), 0, stream,
          input, columns.get(), row, input_length, *length, width, kernel,
          convolution.stride, convolution.padding, convolution.dilation);
      if (!Apply(linear, columns.get(), output + row * linear.output, count,
                 error)) {
        return false;
      }
    }
    return true;
  }

  void Snake(const float* input, const DeviceFloats& alpha, float* output,
             std::uint32_t length, std::uint32_t width) {
    const std::size_t elements =
        static_cast<std::size_t>(kChannels) * length * width;
    hipLaunchKernelGGL(SnakeKernel, dim3((elements + kThreads - 1U) / kThreads),
                       dim3(kThreads), 0, stream, input, alpha.get(), output,
                       elements, width);
  }

  void Normalize(const float* input, const Norm& norm, float* output,
                 std::uint32_t rows, std::uint32_t width) {
    hipLaunchKernelGGL(LayerNormKernel, dim3(rows), dim3(kThreads), 0, stream,
                       input, norm.weight.get(), norm.bias.get(), output,
                       width);
  }

  void Add(float* target, const float* addend, std::size_t elements) {
    audio_vae_ops::LaunchAddScaled(target, addend, target, elements, 1.0F, 1.0F,
                                   stream);
  }

  // [2 * length][2048] in scratch[0] to [2 * length][32] in scratch[2].
  bool Project(std::uint32_t length, std::string* error) {
    const std::uint32_t rows = kChannels * length;
    float* features = scratch[0].get();
    float* work = scratch[1].get();
    float* output = scratch[2].get();
    // The narrow rows share a buffer after the widest that use it.
    float* narrow = work + static_cast<std::size_t>(rows) * kWidth;
    Normalize(features, skip_norm, work, rows, kWidth);
    if (!Apply(skip_projection, work, narrow, rows, error)) {
      return false;
    }
    Normalize(features, attention_norm, work, rows, kWidth);
    if (!Apply(qkv, work, output, rows, error)) {
      return false;
    }
    hipLaunchKernelGGL(AttentionKernel, dim3(rows), dim3(kThreads), 0, stream,
                       output, work, length);
    if (!Apply(attention_projection, work, output, rows, error)) {
      return false;
    }
    const std::size_t elements = static_cast<std::size_t>(rows) * kLatents;
    Add(narrow, output, elements);
    Normalize(narrow, mlp_norm, work, rows, kLatents);
    Normalize(work, gate_norm, work, rows, kLatents);
    float* gate = features;
    float* value = features + static_cast<std::size_t>(rows) * kMlpWidth;
    if (!Apply(mlp[0], work, gate, rows, error) ||
        !Apply(mlp[1], work, value, rows, error)) {
      return false;
    }
    const std::size_t gated = static_cast<std::size_t>(rows) * kMlpWidth;
    hipLaunchKernelGGL(GatedGeluKernel,
                       dim3((gated + kThreads - 1U) / kThreads), dim3(kThreads),
                       0, stream, gate, value, gated);
    if (!Apply(mlp[2], gate, work, rows, error)) {
      return false;
    }
    Add(narrow, work, elements);
    return Apply(mean_projection, narrow, output, rows, error);
  }

  bool Run(std::span<const float> pcm, std::vector<float>* rows,
           std::string* error) {
    const std::size_t samples = pcm.size() / kChannels;
    const auto latents = static_cast<std::uint32_t>(AudioLatentFrames(samples));
    auto length = latents * static_cast<std::uint32_t>(kH3AudioVaeHopLength);
    const std::size_t elements =
        static_cast<std::size_t>(kChannels) *
        std::max(static_cast<std::size_t>(length) * kFirstWidth,
                 static_cast<std::size_t>(latents) * 3U * kWidth);
    if (elements > scratch_elements) {
      scratch_elements = 0;
      for (DeviceFloats& buffer : scratch) {
        buffer.reset();
        if (!Allocate(elements, &buffer, error)) {
          return false;
        }
      }
      scratch_elements = elements;
    }
    std::vector<float> padded(static_cast<std::size_t>(kChannels) * length);
    for (std::uint32_t channel = 0; channel < kChannels; ++channel) {
      std::copy_n(pcm.data() + channel * samples, samples,
                  padded.data() + static_cast<std::size_t>(channel) * length);
    }
    float* hidden = scratch[0].get();
    float* work = scratch[1].get();
    float* branch = scratch[2].get();
    if (!Check(
            hipMemcpyAsync(work, padded.data(), padded.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream),
            "copy sound", error) ||
        !Check(hipStreamSynchronize(stream), "copy sound", error) ||
        !Convolve(first, work, hidden, &length, error)) {
      return false;
    }
    std::uint32_t width = kFirstWidth;
    for (const Block& block : blocks) {
      if (cancellation != nullptr && cancellation->IsCancelled()) {
        SetError(error, "MiniMax H3 AudioVAE encoder cancelled");
        return false;
      }
      for (const ResidualUnit& unit : block.units) {
        Snake(hidden, unit.alpha[0], work, length, width);
        if (!Convolve(unit.wide, work, branch, &length, error)) {
          return false;
        }
        Snake(branch, unit.alpha[1], branch, length, width);
        if (!Convolve(unit.narrow, branch, work, &length, error)) {
          return false;
        }
        Add(hidden, work, static_cast<std::size_t>(kChannels) * length * width);
      }
      Snake(hidden, block.alpha, work, length, width);
      if (!Convolve(block.down, work, hidden, &length, error)) {
        return false;
      }
      width *= 2U;
    }
    Snake(hidden, last_alpha, work, length, width);
    if (!Convolve(last, work, hidden, &length, error)) {
      return false;
    }
    if (length != latents) {
      SetError(error, "MiniMax H3 AudioVAE encoder length differs");
      return false;
    }
    if (!Project(length, error)) {
      return false;
    }
    rows->resize(static_cast<std::size_t>(kChannels) * length * kLatents);
    if (!Check(hipGetLastError(), "launch", error) ||
        !Check(hipMemcpyAsync(rows->data(), scratch[2].get(),
                              rows->size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               "copy latents", error) ||
        !Check(hipStreamSynchronize(stream), "copy latents", error)) {
      return false;
    }
    for (std::size_t i = 0; i < rows->size(); ++i) {
      float& value = (*rows)[i];
      if (!std::isfinite(value)) {
        SetError(error,
                 "MiniMax H3 AudioVAE encoder produced a non-finite "
                 "latent");
        return false;
      }
      value = (value - mean[i % kLatents]) / deviation[i % kLatents];
    }
    return true;
  }
};

AudioVaeEncoder::AudioVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeEncoder::~AudioVaeEncoder() = default;

std::unique_ptr<AudioVaeEncoder> AudioVaeEncoder::Create(
    const ModelInventory& inventory, const CancellationToken* cancellation,
    std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->cancellation = cancellation;
  if (!Check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking),
             "create stream", error)) {
    return nullptr;
  }
  if (rocblas_create_handle(&impl->handle) != rocblas_status_success ||
      rocblas_set_stream(impl->handle, impl->stream) !=
          rocblas_status_success ||
      rocblas_set_atomics_mode(impl->handle, rocblas_atomics_not_allowed) !=
          rocblas_status_success) {
    SetError(error, "MiniMax H3 AudioVAE encoder cannot set up rocBLAS");
    return nullptr;
  }
  if (!ReadAudioLatentNormalization(inventory, &impl->mean, &impl->deviation,
                                    error) ||
      !impl->LoadWeights(error)) {
    return nullptr;
  }
  return std::unique_ptr<AudioVaeEncoder>(new AudioVaeEncoder(std::move(impl)));
}

bool AudioVaeEncoder::Encode(std::span<const float> pcm,
                             const CancellationToken* cancellation,
                             std::vector<float>* rows, std::string* error) {
  if (rows == nullptr || pcm.empty() || pcm.size() % kChannels != 0 ||
      pcm.size() / kChannels >
          static_cast<std::size_t>(kH3AudioVaeEncoderMaximumLatents) *
              kH3AudioVaeHopLength) {
    SetError(error, "invalid MiniMax H3 AudioVAE encoder request");
    return false;
  }
  impl_->cancellation = cancellation;
  return impl_->Run(pcm, rows, error);
}

}  // namespace gufo::minimax_h3
