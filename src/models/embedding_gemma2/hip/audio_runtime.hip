
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <gufo/ext/experimental/hip_utils.hpp>
#include "audio_runtime.hpp"
#include "exact.hip.hpp"
#include "projections.hpp"
#include "loader.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
constexpr std::size_t kMaxFrames = 2999;
constexpr std::size_t kMaxTokens = (kMaxFrames + 3) / 4;
constexpr std::size_t kPaddedTokens = (kMaxTokens + 63) / 64 * 64;
struct Buffer {
  float* data{nullptr};
  Buffer() = default;
  explicit Buffer(std::size_t count) {
    HIP_CHECK(hipMalloc(&data, count * sizeof(float)));
  }
  ~Buffer() {
    if (data)
      gufo::hip::LogCleanupError(hipFree(data));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : data(std::exchange(other.data, nullptr)) {}
};
__device__ float Sum(float v) {
  for (int d = 16; d; d >>= 1)
    v += __shfl_xor(v, d, 32);
  return v;
}
__device__ __forceinline__ float Swish(float x) {
  return x / (1 + expf(-x));
}
__device__ __forceinline__ float Clamp(float x, Range range) {
  return fminf(fmaxf(x, range.low), range.high);
}

// Norms of a row that a wave has in registers, Runs numbers in each lane.
template<int Runs>
__device__ __forceinline__ void Normalize(float (&x)[Runs], const float* weight,
                                          bool clipped) {
  constexpr float kLimit = 1e10F;
  float squares = 0;
#pragma unroll
  for (int i = 0; i < Runs; ++i) {
    if (clipped)
      x[i] = Clamp(x[i], {-kLimit, kLimit});
    squares = fmaf(x[i], x[i], squares);
  }
  const float scale = rsqrtf(Sum(squares) / (Runs * 32) + 1e-6F);
#pragma unroll
  for (int i = 0; i < Runs; ++i) {
    x[i] *= scale;
    if (weight)
      x[i] *= weight[threadIdx.x % 32 + i * 32];
  }
}
// The norm of the convolutions, which also has a mean, and is rectified.
template<int Runs>
__device__ __forceinline__ void NormalizeCentered(float (&x)[Runs],
                                                  const float* weight) {
  float mean = 0, squares = 0;
#pragma unroll
  for (int i = 0; i < Runs; ++i)
    mean += x[i];
  mean = Sum(mean) / (Runs * 32);
#pragma unroll
  for (int i = 0; i < Runs; ++i) {
    x[i] -= mean;
    squares = fmaf(x[i], x[i], squares);
  }
  const float scale = rsqrtf(Sum(squares) / (Runs * 32) + 1e-6F);
#pragma unroll
  for (int i = 0; i < Runs; ++i)
    x[i] = fmaxf(x[i] * scale * weight[threadIdx.x % 32 + i * 32], 0.0F);
}
template<int Runs>
__device__ __forceinline__ void LoadRow(const float* row, float (&x)[Runs]) {
#pragma unroll
  for (int i = 0; i < Runs; ++i)
    x[i] = row[threadIdx.x % 32 + i * 32];
}
template<int Runs>
__device__ __forceinline__ void StoreRowParts(const float (&x)[Runs],
                                              std::uint16_t* parts, int rows,
                                              int row, Range range) {
#pragma unroll
  for (int i = 0; i < Runs; ++i)
    StoreExactLanes(parts, rows, row, Runs * 32, threadIdx.x % 32 + i * 32,
                    Clamp(x[i], range));
}

// What happens to a row of the residual stream between two products, in this
// order. Null pointers and false leave a step out.
struct RowStep {
  const float* update;         // to add to the stream,
  const float* update_weight;  // after a norm with this weight,
  float update_scale;          // times this
  const float* state_weight;   // norm of the stream itself
  const float* next_weight;    // norm of the next product's input
  bool next_clipped;
  std::uint16_t* parts;  // the next product's input
  Range range;
};
__global__ void Row(float* state, RowStep step, int rows) {
  constexpr int kRuns = 32;
  const int row = blockIdx.x;
  float* const at = state + row * 1024;
  float x[kRuns];
  LoadRow(at, x);
  if (step.update) {
    float update[kRuns];
    LoadRow(step.update + row * 1024, update);
    if (step.update_weight)
      Normalize(update, step.update_weight, true);
#pragma unroll
    for (int i = 0; i < kRuns; ++i)
      x[i] = fmaf(update[i], step.update_scale, x[i]);
  }
  if (step.state_weight)
    Normalize(x, step.state_weight, true);
  if (step.update || step.state_weight) {
#pragma unroll
    for (int i = 0; i < kRuns; ++i)
      at[threadIdx.x + i * 32] = x[i];
  }
  if (step.next_weight)
    Normalize(x, step.next_weight, step.next_clipped);
  StoreRowParts(x, step.parts, rows, row, step.range);
}

// Subsampling convolutions of 3 x 3 with stride two over [time][bin][channel],
// with their norm. `w` is [input channel][time][bin][output channel]. Inputs
// outside, and those of the frames after the valid ones, count as zero.
constexpr int kConvolveThreads = 256;
// One input channel, 128 output channels. A wave has one bin.
__global__ __launch_bounds__(kConvolveThreads) void FirstConvolution(
    const float* x, const float* w, const float* norm, float* y, int frames,
    int valid_frames) {
  constexpr int kBins = 128, kRuns = 4;
  const int lane = threadIdx.x % 32;
  const int bin = blockIdx.x * (kConvolveThreads / 32) +
                  __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int time = blockIdx.y, limit = min(frames, valid_frames);
  float sum[kRuns]{};
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const int t = time * 2 + tap / 3 - 1, f = bin * 2 + tap % 3 - 1;
    const bool inside = t >= 0 && t < limit && f >= 0 && f < kBins;
    const float input = inside ? x[t * kBins + f] : 0.0F;
#pragma unroll
    for (int run = 0; run < kRuns; ++run)
      sum[run] = fmaf(input, w[(tap * kRuns + run) * 32 + lane], sum[run]);
  }
  NormalizeCentered(sum, norm);
#pragma unroll
  for (int run = 0; run < kRuns; ++run)
    y[(time * (kBins / 2) + bin) * 128 + run * 32 + lane] = sum[run];
}
// 128 input channels, 32 output channels, which are the lanes. A wave has eight
// bins, which share the weights and most inputs. A row of the result has all
// bins.
__global__ __launch_bounds__(128) void SecondConvolution(
    const float* x, const float* w, const float* norm, std::uint16_t* parts,
    int frames, int valid_frames, int rows) {
  constexpr int kBins = 64, kChannels = 128, kWaveBins = 8, kBlock = 8;
  constexpr int kInputBins = kWaveBins * 2 + 1;
  const int lane = threadIdx.x % 32;
  const int first_bin =
      __builtin_amdgcn_readfirstlane(threadIdx.x / 32) * kWaveBins;
  const int time = blockIdx.x, limit = min(frames, valid_frames);
  float sum[kWaveBins]{};
#pragma nounroll
  for (int block = 0; block < kChannels; block += kBlock) {
    // Every eight lanes have the same eight input channels.
    float inputs[3][kInputBins], weights[kBlock][9];
#pragma unroll
    for (int dt = 0; dt < 3; ++dt) {
      const int t = time * 2 + dt - 1;
#pragma unroll
      for (int df = 0; df < kInputBins; ++df) {
        const int f = first_bin * 2 + df - 1;
        const bool inside = t >= 0 && t < limit && f >= 0 && f < kBins;
        const float value =
            x[inside ? (t * kBins + f) * kChannels + block + lane % 8 : 0];
        inputs[dt][df] = inside ? value : 0.0F;
      }
    }
#pragma unroll
    for (int i = 0; i < kBlock; ++i)
#pragma unroll
      for (int tap = 0; tap < 9; ++tap)
        weights[i][tap] = w[((block + i) * 9 + tap) * 32 + lane];
    Repeat<kBlock>([&](auto i) {
      constexpr unsigned kFromLane = i * 0x249249U;
#pragma unroll
      for (int tap = 0; tap < 9; ++tap)
#pragma unroll
        for (int bin = 0; bin < kWaveBins; ++bin)
          sum[bin] = fmaf(
              __uint_as_float(__builtin_amdgcn_mov_dpp8(
                  __float_as_uint(inputs[tap / 3][bin * 2 + tap % 3]),
                  kFromLane)),
              weights[i][tap], sum[bin]);
    });
  }
#pragma unroll
  for (int bin = 0; bin < kWaveBins; ++bin) {
    float row[1] = {sum[bin]};
    NormalizeCentered(row, norm);
    StoreExactLanes(parts, rows, time, 1024, (first_bin + bin) * 32 + lane,
                    row[0]);
  }
}

// Causal convolution of each channel over five rows, norm and activation.
__global__ void Depthwise(const float* x, const float* w, const float* norm,
                          std::uint16_t* parts, int rows, Range range) {
  constexpr int kRuns = 32;
  const int row = blockIdx.x, lane = threadIdx.x;
  float sum[kRuns]{};
#pragma unroll
  for (int tap = 0; tap < 5; ++tap) {
    if (row + tap < 4)
      continue;
#pragma unroll
    for (int i = 0; i < kRuns; ++i)
      sum[i] = fmaf(x[(row + tap - 4) * 1024 + i * 32 + lane],
                    w[tap * 1024 + i * 32 + lane], sum[i]);
  }
  Normalize(sum, norm, true);
#pragma unroll
  for (int i = 0; i < kRuns; ++i)
    sum[i] = Swish(sum[i]);
  StoreRowParts(sum, parts, rows, row, range);
}
__global__ void Attention(const float* qkv, const float* relative, const float* dim_scale,
                          std::uint16_t* parts, int rows, int valid,
                          Range range) {
  const int t = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
  const int chunk_start = (t / 12) * 12;
  float scores[24];
  float maximum = -1e9F;
  const float qscale = (1 / sqrtf(128.0F)) / logf(2.0F);
  const float kscale = logf(1 + expf(1.0F)) / logf(2.0F);
  float query[4];
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    query[j] =
        qkv[t * 3072 + head * 128 + d] * qscale * log1pf(expf(dim_scale[d]));
  }
  for (int context = 0; context < 24; ++context) {
    const int key_t = chunk_start - 12 + context;
    float dot = 0;
    // _rel_shift flattens [12,25] then reshapes [12,24]. For
    // query position r the relative index is context-r. Only 0..12
    // survives padding; the causal 12-left mask ensures exactly that range.
    const int rel = context - t % 12;
    if (key_t >= 0 && key_t < rows) {
      for (int j = 0; j < 4; ++j) {
        const int d = head * 128 + lane + j * 32;
        dot += query[j] * qkv[key_t * 3072 + 1024 + d] * kscale;
      }
    }
    if (rel >= 0 && rel <= 12) {
      for (int j = 0; j < 4; ++j)
        dot += query[j] * relative[rel * 1024 + head * 128 + lane + j * 32];
    }
    dot = Sum(dot);
    const bool allowed =
        key_t >= 0 && key_t < valid && key_t <= t && key_t > t - 12;
    scores[context] = allowed ? 50 * tanhf(dot / 50) : -1e9F;
    maximum = fmaxf(maximum, scores[context]);
  }
  float denom = 0;
  for (int j = 0; j < 24; ++j) {
    scores[j] = expf(scores[j] - maximum);
    denom += scores[j];
  }
  for (int j = 0; j < 4; ++j) {
    float sum = 0;
    for (int context = 0; context < 24; ++context) {
      const int key_t = chunk_start - 12 + context;
      if (key_t >= 0 && key_t < rows)
        sum += scores[context] / denom *
               qkv[key_t * 3072 + 2048 + head * 128 + lane + j * 32];
    }
    StoreExactLanes(parts, rows, t, 1024, head * 128 + lane + j * 32,
                    Clamp(sum, range));
  }
}
// Bias, and the last norm for the rows that are tokens.
__global__ void Project(float* x, const float* bias, std::uint16_t* parts,
                        int rows) {
  constexpr int kRuns = 48;
  const int row = blockIdx.x;
  float* const at = x + row * (kRuns * 32);
  float values[kRuns];
  LoadRow(at, values);
#pragma unroll
  for (int i = 0; i < kRuns; ++i) {
    values[i] += bias[i * 32 + threadIdx.x];
    at[i * 32 + threadIdx.x] = values[i];
  }
  if (row >= rows)
    return;
  Normalize(values, nullptr, false);
  StoreRowParts(values, parts, rows, row, {});
}
}  // namespace

struct AudioRuntime::Impl {
  hipStream_t stream;
  std::map<std::string, Buffer> weights;
  std::map<std::string, float> scalars;
  Buffer input{kMaxFrames * 128}, conv{1500 * 64 * 128};
  // Three BF16 numbers for each input of a row, of up to 1,536 and of 4,096.
  Buffer parts{kPaddedTokens * 1536 * 3 / 2}, wide{kPaddedTokens * 4096 * 3 / 2};
  Buffer state{kMaxTokens * 1024}, update{kMaxTokens * 1024},
      qkv{kMaxTokens * 3072};
  Buffer projected{kMaxTokens * 1536}, features{kMaxTokens * 512};
  explicit Impl(hipStream_t supplied) : stream(supplied) {}
  const float* W(const std::string& name) const {
    return weights.at(name).data;
  }
  std::uint16_t* Parts(const Buffer& buffer) const {
    return reinterpret_cast<std::uint16_t*>(buffer.data);
  }
  Range Bounds(const std::string& name, const char* side) const {
    return {scalars.at(name + side + "_min"), scalars.at(name + side + "_max")};
  }
  Range Input(const std::string& name) const { return Bounds(name, ".input"); }
  Range Output(const std::string& name) const {
    return Bounds(name, ".output");
  }
  void Project(ExactUse use, const std::string& weight, const Buffer& from,
               void* to, int n, int m, int width, Range range = {},
               Range next = {}) const {
    LaunchExactProjection(use, W(weight), from.data, n, to, m, width, range,
                          next, stream);
  }
  void Rows(const RowStep& step, int n) const {
    Row<<<n, 32, 0, stream>>>(state.data, step, n);
  }
  // From the parts of its input to its update of the residual stream.
  void FeedForward(const std::string& p, int n) const {
    const std::string first = p + "ffw_layer_1", second = p + "ffw_layer_2";
    Project(ExactUse::kSwish, first + ".linear.weight", parts, wide.data, n,
            4096, 1024, Output(first), Input(second));
    Project(ExactUse::kStore, second + ".linear.weight", wide, update.data, n,
            1024, 4096, Output(second));
  }
};

AudioRuntime::AudioRuntime(const std::string& model_dir, hipStream_t stream)
    : impl_(std::make_unique<Impl>(stream)) {
  auto loaded = LoadModelDirectory(model_dir, false, true);
  if (!loaded.ok)
    throw std::runtime_error(loaded.error);
  auto& a = *impl_;
  const auto upload = [&](const std::string& name, const auto& values) {
    using Value = std::remove_cvref_t<decltype(values[0])>;
    const auto it =
        a.weights
            .try_emplace(name, (values.size() * sizeof(Value) + 3) / 4)
            .first;
    HIP_CHECK(hipMemcpy(it->second.data, values.data(),
                        values.size() * sizeof(Value), hipMemcpyHostToDevice));
  };
  // The matrices stay BF16, packed for the matrix cores.
  const auto upload_matrix = [&](const std::string& name,
                                 const std::vector<std::uint16_t>& plain,
                                 std::int64_t inner, bool gated = false) {
    std::vector<std::uint16_t> packed(plain.size());
    PackWeights(plain.data(), static_cast<std::uint32_t>(plain.size() / inner),
                static_cast<std::uint32_t>(inner), gated, packed.data());
    upload(name, packed);
  };
  for (const auto& expected : ExpectedAudioTensors()) {
    const auto* tensor = loaded.store->Find(expected.name);
    std::vector<std::uint16_t> plain(*tensor->NumElements());
    std::memcpy(plain.data(), tensor->data, plain.size() * 2);
    const auto widen = [](std::uint16_t bits) {
      return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    };
    if (expected.shape.empty()) {
      a.scalars.emplace(expected.name, widen(plain[0]));
    } else if (expected.shape.size() == 2) {
      // These come with their layer below.
      if (expected.name.find(".self_attn.") == std::string::npos ||
          expected.name.ends_with(".post.linear.weight"))
        upload_matrix(expected.name, plain, expected.shape[1],
                      expected.name.ends_with("linear_start.linear.weight"));
    } else {
      // Convolutions get their output channels last.
      const std::size_t outputs = expected.shape[0];
      const std::size_t taps = plain.size() / outputs;
      std::vector<float> values(plain.size());
      for (std::size_t i = 0; i < plain.size(); ++i)
        values[i % taps * outputs + i / taps] = widen(plain[i]);
      upload(expected.name, values);
    }
  }
  std::vector<float> positions(13 * 1024);
  for (int t = 0; t < 13; ++t) {
    for (int d = 0; d < 512; ++d) {
      // Official inv_timescales and multiplication are float32.
      const float inv = std::exp(-static_cast<float>(d) *
                                 static_cast<float>(std::log(10000.0) / 511));
      const float angle = (12 - t) * inv;
      positions[t * 1024 + d] = std::sin(angle);
      positions[t * 1024 + d + 512] = std::cos(angle);
    }
  }
  upload("positions", positions);
  LaunchSplit(a.W("positions"), a.parts.data, 13, 1024, {}, stream);
  for (int layer = 0; layer < 12; ++layer) {
    const std::string p =
        "audio_tower.layers." + std::to_string(layer) + ".self_attn.";
    // The queries, keys and values share the ranges of their input and output.
    std::vector<std::uint16_t> qkv, relative(1024 * 1024);
    for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
      const auto* tensor = loaded.store->Find(p + name + ".linear.weight");
      const auto* data = reinterpret_cast<const std::uint16_t*>(tensor->data);
      qkv.insert(qkv.end(), data, data + 1024 * 1024);
      const Range in = a.Input(p + name), out = a.Output(p + name);
      const Range first_in = a.Input(p + "q_proj"),
                  first_out = a.Output(p + "q_proj");
      if (in.low != first_in.low || in.high != first_in.high ||
          out.low != first_out.low || out.high != first_out.high)
        throw std::runtime_error("embedding_gemma2: audio attention ranges");
    }
    upload_matrix(p + "qkv", qkv, 1024);
    // The part of the scores that depends on the distance is the same for every
    // clip.
    std::memcpy(relative.data(),
                loaded.store->Find(p + "relative_k_proj.weight")->data,
                relative.size() * 2);
    upload_matrix("relative", relative, 1024);
    const auto it = a.weights.try_emplace(p + "relative", 13 * 1024).first;
    a.Project(ExactUse::kStore, "relative", a.parts, it->second.data, 13, 1024,
              1024);
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  a.weights.erase("relative");
  a.weights.erase("positions");
}
AudioRuntime::~AudioRuntime() = default;

const float* AudioRuntime::Run(const AudioFeatures& features,
                               const std::function<bool()>& is_cancelled) {
  auto& a = *impl_;
  const int frames = static_cast<int>(features.mask.size());
  const int valid_frames =
      static_cast<int>(std::ranges::count(features.mask, 1));
  const int n0 = (frames + 1) / 2, n = (n0 + 1) / 2;
  const int valid = static_cast<int>(features.soft_tokens());
  if (frames <= 0 || frames > static_cast<int>(kMaxFrames) || valid <= 0 ||
      features.values.size() != static_cast<std::size_t>(frames) * 128)
    throw std::invalid_argument(
        "embedding_gemma2: invalid audio feature shape");
  HIP_CHECK(hipMemcpyAsync(a.input.data, features.values.data(),
                           features.values.size() * sizeof(float),
                           hipMemcpyHostToDevice, a.stream));
  const std::string s = "audio_tower.subsample_conv_projection.";
  std::uint16_t* const parts = a.Parts(a.parts);
  FirstConvolution<<<dim3(64 * 32 / kConvolveThreads, n0), kConvolveThreads, 0,
                     a.stream>>>(a.input.data, a.W(s + "layer0.conv.weight"),
                                 a.W(s + "layer0.norm.weight"), a.conv.data,
                                 frames, valid_frames);
  SecondConvolution<<<n, 128, 0, a.stream>>>(a.conv.data, a.W(s + "layer1.conv.weight"),
                                  a.W(s + "layer1.norm.weight"), parts, n0,
                                  (valid_frames + 1) / 2, n);
  a.Project(ExactUse::kStore, s + "input_proj_linear.weight", a.parts,
            a.state.data, n, 1024, 1024);
  for (int layer = 0; layer < 12; ++layer) {
    const std::string p = "audio_tower.layers." + std::to_string(layer) + ".";
    const std::string ff1 = p + "feed_forward1.", ff2 = p + "feed_forward2.";
    const std::string attention = p + "self_attn.", conv = p + "lconv1d.";
    if (layer == 0)
      a.Rows({.next_weight = a.W(ff1 + "pre_layer_norm.weight"),
              .next_clipped = true,
              .parts = parts,
              .range = a.Input(ff1 + "ffw_layer_1")},
             n);
    a.FeedForward(ff1, n);
    a.Rows({.update = a.update.data,
            .update_weight = a.W(ff1 + "post_layer_norm.weight"),
            .update_scale = 0.5F,
            .next_weight = a.W(p + "norm_pre_attn.weight"),
            .next_clipped = true,
            .parts = parts,
            .range = a.Input(attention + "q_proj")},
           n);
    a.Project(ExactUse::kStore, attention + "qkv", a.parts, a.qkv.data, n, 3072,
              1024, a.Output(attention + "q_proj"));
    Attention<<<dim3(n, 8), 32, 0, a.stream>>>(
        a.qkv.data, a.W(attention + "relative"),
        a.W(attention + "per_dim_scale"), parts, n, valid,
        a.Input(attention + "post"));
    a.Project(ExactUse::kStore, attention + "post.linear.weight", a.parts,
              a.update.data, n, 1024, 1024, a.Output(attention + "post"));
    a.Rows({.update = a.update.data,
            .update_weight = a.W(p + "norm_post_attn.weight"),
            .update_scale = 1.0F,
            .next_weight = a.W(conv + "pre_layer_norm.weight"),
            .parts = parts,
            .range = a.Input(conv + "linear_start")},
           n);
    a.Project(ExactUse::kGlu, conv + "linear_start.linear.weight", a.parts,
              a.update.data, n, 2048, 1024, a.Output(conv + "linear_start"));
    Depthwise<<<n, 32, 0, a.stream>>>(
        a.update.data, a.W(conv + "depthwise_conv1d.weight"),
        a.W(conv + "conv_norm.weight"), parts, n,
        a.Input(conv + "linear_end"));
    a.Project(ExactUse::kStore, conv + "linear_end.linear.weight", a.parts,
              a.update.data, n, 1024, 1024, a.Output(conv + "linear_end"));
    a.Rows({.update = a.update.data,
            .update_scale = 1.0F,
            .next_weight = a.W(ff2 + "pre_layer_norm.weight"),
            .next_clipped = true,
            .parts = parts,
            .range = a.Input(ff2 + "ffw_layer_1")},
           n);
    a.FeedForward(ff2, n);
    RowStep last{.update = a.update.data,
                 .update_weight = a.W(ff2 + "post_layer_norm.weight"),
                 .update_scale = 0.5F,
                 .state_weight = a.W(p + "norm_out.weight"),
                 .parts = parts};
    if (layer < 11) {
      const std::string next = "audio_tower.layers." +
                               std::to_string(layer + 1) + ".feed_forward1.";
      last.next_weight = a.W(next + "pre_layer_norm.weight");
      last.next_clipped = true;
      last.range = a.Input(next + "ffw_layer_1");
    }
    a.Rows(last, n);
    // Without waiting for the layer: the launches so far still run, but a whole
    // clip takes at most some 50 ms.
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("audio encoding cancelled");
  }
  a.Project(ExactUse::kStore, "audio_tower.output_proj.weight", a.parts,
            a.projected.data, n, 1536, 1024);
  Project<<<n, 32, 0, a.stream>>>(
      a.projected.data, a.W("audio_tower.output_proj.bias"), parts, valid);
  a.Project(ExactUse::kStore, "embed_audio.embedding_projection.weight",
            a.parts, a.features.data, valid, 512, 1536);
  HIP_CHECK(hipGetLastError());
  return a.features.data;
}
const float* AudioRuntime::encoded_states() const {
  return impl_->projected.data;
}
}  // namespace gufo::models::embedding_gemma2::hip
