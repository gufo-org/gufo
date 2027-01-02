#include "src/models/qwen3_tts/hip/speech_decoder_runtime.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/arch.hpp>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/hip/speech_decoder_stages.hpp"
#include "src/models/qwen3_tts/loader.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kCodeGroups = 16;
constexpr std::size_t kCodebookSize = 2048;
constexpr int kCodebookDimension = 256;
constexpr std::size_t kTransformerLayers = 8;
constexpr std::size_t kHeadWidth = 64;
constexpr std::size_t kAttentionWidth = 1024;
constexpr std::size_t kAttentionParts = 2 * kTransformerLayers;
constexpr std::size_t kSamplesPerCode = 1920;
constexpr std::size_t kChunkFrames = 300;
constexpr std::size_t kLeftContextFrames = 25;
constexpr std::size_t kBlockPositions = kLeftContextFrames + kChunkFrames;
constexpr std::size_t kPassFrames = 16;
/// Of a pass through the transformer alone.
constexpr std::size_t kTransformerPassFrames = 64;
/// Frames before a sample that the stages after the transformer need for it.
constexpr std::size_t kSampleContextFrames = 11;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

void RequireHip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

template<typename Element>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { Reset(count); }
  ~DeviceBuffer() { Reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  /// With `counting` the request is only added up and there is no memory.
  void Reset(std::size_t count = 0, gufo::hip::BufferSink* counting = nullptr) {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
      count_ = 0;
    }
    if (count == 0) {
      return;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      throw std::overflow_error("Qwen3-TTS speech decoder buffer overflow");
    }
    if (counting != nullptr) {
      (void)counting->Loose(&data_, count * sizeof(Element), "buffer");
      count_ = count;
      return;
    }
    RequireHip(
        hipMalloc(reinterpret_cast<void**>(&data_), count * sizeof(Element)),
        "hipMalloc Qwen3-TTS speech decoder");
    count_ = count;
  }

  [[nodiscard]] Element* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }

private:
  Element* data_{nullptr};
  std::size_t count_{0};
};

const Tensor& RequireF32Tensor(const TensorStore& store, std::string_view name,
                               std::span<const std::uint64_t> shape) {
  const Tensor* tensor = store.Find(name);
  if (tensor == nullptr) {
    throw std::runtime_error("missing Qwen3-TTS speech tensor: " +
                             std::string(name));
  }
  if (tensor->dtype != DType::kF32 ||
      !std::ranges::equal(tensor->shape, shape)) {
    throw std::runtime_error("unexpected Qwen3-TTS speech tensor layout: " +
                             std::string(name));
  }
  return *tensor;
}

constexpr std::size_t AlignUp(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

/// Loads the weights a window at a time: the runtime keeps them in the order of
/// its kernels only.
class WindowedLoad {
public:
  /// Queues work on tensors that are in the window until it has run.
  using Use = std::function<void(std::span<const float* const> tensors)>;

  void Add(std::vector<const Tensor*> tensors, Use use) {
    pieces_.push_back({std::move(tensors), std::move(use)});
  }

  void Run(const LoadResult& model, std::span<float> window,
           hipStream_t stream) const {
    std::string error;
    const auto upload = gufo::hip::WeightUpload::Create(
        model.WeightUploadRegions(), &error,
        gufo::hip::WeightUpload::Staging::kSmall);
    const auto require = [&](bool done) {
      if (!done) {
        throw std::runtime_error("cannot load Qwen3-TTS speech weights: " +
                                 error);
      }
    };
    require(upload != nullptr);
    std::vector<const float*> places;
    for (auto piece = pieces_.begin(); piece != pieces_.end();) {
      places.clear();
      std::size_t used = 0;
      auto end = piece;
      for (; end != pieces_.end() && used + end->Floats() <= window.size();
           ++end) {
        for (const Tensor* const tensor : end->tensors) {
          float* const place = window.data() + used;
          require(upload->CopyMapped(tensor->data, tensor->byte_count, place,
                                     &error));
          places.push_back(place);
          used += Floats(*tensor);
        }
      }
      if (end == piece) {
        throw std::length_error("Qwen3-TTS speech weight exceeds the window");
      }
      require(upload->Finish(&error));
      for (auto place = places.data(); piece != end; ++piece) {
        piece->use({place, piece->tensors.size()});
        place += piece->tensors.size();
      }
      RequireHip(hipStreamSynchronize(stream),
                 "synchronize Qwen3-TTS speech weights");
    }
  }

private:
  static std::size_t Floats(const Tensor& tensor) {
    return AlignUp(tensor.byte_count / sizeof(float), 16);
  }

  struct Piece {
    std::vector<const Tensor*> tensors;
    Use use;

    [[nodiscard]] std::size_t Floats() const {
      std::size_t floats = 0;
      for (const Tensor* const tensor : tensors) {
        floats += WindowedLoad::Floats(*tensor);
      }
      return floats;
    }
  };

  std::vector<Piece> pieces_;
};

/// The samples of all channels at one point of the decoder, in the workspace.
struct PlaneShape {
  int channels{0};
  int rate{1};      // samples per codec frame
  int dilation{1};  // of the convolution that reads the plane
  int history{0};   // samples per phase that it needs from before the pass
  std::size_t begin{0};
  int kept{0};  // where DecoderHistory::samples has them
};

struct ProductWeights {
  std::size_t tiled{0};
  const float* bias{nullptr};
  int taps{1};
  int channels{0};
  int columns{0};
};

struct TransformerLayer {
  ProductWeights attention_inputs;  // queries, keys, values
  ProductWeights attention_output;
  ProductWeights feed_forward_inputs;  // gate, up
  ProductWeights feed_forward_output;
  const float* attention_norm{nullptr};
  const float* feed_forward_norm{nullptr};
  const float* attention_scale{nullptr};
  const float* feed_forward_scale{nullptr};
};

struct UpsampleStage {
  ProductWeights upsample;
  ProductWeights expand;
  ProductWeights project;
  const float* depthwise{nullptr};
  const float* depthwise_bias{nullptr};
  const float* norm{nullptr};
  const float* norm_bias{nullptr};
  const float* scale{nullptr};
  PlaneShape upsampled;
};

struct ResidualUnit {
  ProductWeights dilated;
  ProductWeights project;
  const float* input_activation{nullptr};
  const float* activation{nullptr};
  PlaneShape input;  // activated
};

struct DecoderBlock {
  ProductWeights upsample;  // a column per output channel and tap
  const float* upsample_bias{nullptr};
  const float* input_activation{nullptr};
  int rate{0};          // of the upsampling
  PlaneShape input;     // activated
  PlaneShape products;  // of `upsample`
  PlaneShape residual;
  PlaneShape branch;
  std::array<ResidualUnit, 3> units;
};

/// What a stream keeps of the frames before.
struct DecoderHistory {
  DeviceBuffer<float> samples;
  /// Keys, then values of every layer: `[2 * layer][positions][1024]`.
  DeviceBuffer<float> attention;
  std::size_t attention_positions{0};
  std::vector<std::uint32_t> codes;
  std::size_t position{0};

  void ResetBlock() { position = 0; }

  void Reserve(std::size_t sample_count, std::size_t positions) {
    if (samples.size() < sample_count) {
      samples.Reset(sample_count);
    }
    if (attention_positions < positions) {
      attention_positions = 0;
      attention.Reset(kAttentionParts * positions * kAttentionWidth);
      attention_positions = positions;
    }
  }

  static void Copy(float* target, const float* from, std::size_t count,
                   hipStream_t stream) {
    RequireHip(hipMemcpyAsync(target, from, count * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               "copy decoder reference state");
  }

  /// Copies the first `end` positions, which have to be reserved.
  void CopyAttention(const DecoderHistory& source, std::size_t end,
                     hipStream_t stream) {
    for (std::size_t part = 0; part < kAttentionParts; ++part) {
      Copy(attention.get() + (part * attention_positions * kAttentionWidth),
           source.attention.get() +
               (part * source.attention_positions * kAttentionWidth),
           end * kAttentionWidth, stream);
    }
    position = end;
  }

  void CopyFrom(const DecoderHistory& source, std::size_t positions,
                hipStream_t stream) {
    ResetBlock();
    Reserve(source.samples.size(), positions);
    Copy(samples.get(), source.samples.get(), source.samples.size(), stream);
    CopyAttention(source, source.position, stream);
    codes = source.codes;
  }
};

/// Collects the weights of the products, to allocate their tiles together.
class TiledLayout {
public:
  void Add(const Tensor& weights, int taps, int channels, int columns,
           bool channels_first = false) {
    products_.push_back(
        {&weights, size_, taps, channels, columns, channels_first});
    size_ += TiledWeightsSize(taps, channels, columns);
  }

  void Tile(WindowedLoad& load, DeviceBuffer<float>& tiled, hipStream_t stream,
            gufo::hip::BufferSink* counting) const {
    tiled.Reset(size_ + kTiledWeightsMargin, counting);
    if (counting != nullptr) {
      return;
    }
    for (const Product& product : products_) {
      float* const target = tiled.get() + product.begin;
      load.Add({product.weights}, [=](std::span<const float* const> weights) {
        LaunchTileWeights(weights.front(), target, product.taps,
                          product.channels, product.columns,
                          product.channels_first, stream);
      });
    }
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
  struct Product {
    const Tensor* weights;
    std::size_t begin;
    int taps;
    int channels;
    int columns;
    bool channels_first;
  };

  std::vector<Product> products_;
  std::size_t size_{0};
};

}  // namespace

struct SpeechDecoderHipRuntime::Impl {
  /// With `load_count` it goes through the load without a device and adds up
  /// what the load would take. Such an object serves nothing else.
  explicit Impl(LoadResult loaded, gufo::hip::LoadCount* load_count = nullptr)
      : count(load_count), model(std::move(loaded)) {
    WindowedLoad load;
    if (count != nullptr) {
      AddWeights(load);
      PlacePlanes();
      return;
    }
    int device = 0;
    RequireHip(hipGetDevice(&device), "hipGetDevice");
    hipDeviceProp_t properties{};
    RequireHip(hipGetDeviceProperties(&properties, device),
               "hipGetDeviceProperties");
    if (!(gufo::hip::IsRdna35(properties.gcnArchName) ||
          gufo::hip::IsRdna3(properties.gcnArchName)) ||
        properties.integrated == 0) {
      throw std::runtime_error(
          "Qwen3-TTS speech decoder supports integrated RDNA 3/3.5 APUs "
          "(gfx1151 Strix Halo, gfx1150 Strix Point, "
          "gfx1103 Phoenix/Hawk Point)");
    }
    RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "hipStreamCreateWithFlags");
    AddWeights(load);
    PlacePlanes();
    load.Run(model, {workspace.get(), workspace.size()}, stream);
    model.ReleaseHostPages();
  }

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  [[nodiscard]] gufo::hip::BufferSink* WeightCount() const noexcept {
    return count != nullptr ? &count->weights : nullptr;
  }
  [[nodiscard]] gufo::hip::BufferSink* BufferCount() const noexcept {
    return count != nullptr ? &count->buffers : nullptr;
  }

  void AddWeights(WindowedLoad& load) {
    const auto& config = model.config.speech_tokenizer;
    if (config.num_quantizers != kCodeGroups ||
        config.codebook_dim != 2 * kCodebookDimension ||
        config.codebook_size != kCodebookSize ||
        config.num_hidden_layers != kTransformerLayers ||
        config.num_attention_heads * config.head_dim != kAttentionWidth ||
        config.head_dim != kHeadWidth || config.sliding_window > 128 ||
        config.upsample_rates != std::vector<std::uint32_t>({8, 5, 4, 3}) ||
        config.upsampling_ratios != std::vector<std::uint32_t>({2, 2})) {
      throw std::runtime_error(
          "unsupported Qwen3-TTS speech decoder configuration");
    }

    using Shape = std::initializer_list<std::uint64_t>;
    const auto resolve = [&](const std::string& name,
                             Shape shape) -> const Tensor& {
      return RequireF32Tensor(*model.store, name, std::span(shape));
    };

    constexpr std::size_t kVectorFloats = std::size_t{1} << 17U;
    vectors.Reset(kVectorFloats, WeightCount());
    std::size_t used = 0;
    const auto reserve = [&](std::size_t count) {
      float* const target =
          WeightCount() != nullptr ? nullptr : vectors.get() + used;
      used += AlignUp(count, 16);
      if (used > kVectorFloats) {
        throw std::length_error("Qwen3-TTS speech decoder vectors overflow");
      }
      return target;
    };
    const auto vector = [&](const std::string& name,
                            Shape shape) -> const float* {
      const Tensor& tensor = resolve(name, shape);
      float* const target = reserve(tensor.byte_count / sizeof(float));
      load.Add({&tensor}, [=, this, size = tensor.byte_count](
                              std::span<const float* const> from) {
        RequireHip(hipMemcpyAsync(target, from.front(), size,
                                  hipMemcpyDeviceToDevice, stream),
                   "copy Qwen3-TTS speech decoder vector");
      });
      return target;
    };
    const auto snake = [&](const std::string& prefix,
                           std::uint64_t channels) -> const float* {
      float* const factors = reserve(channels * 2);
      load.Add({&resolve(prefix + "alpha", {channels}),
                &resolve(prefix + "beta", {channels})},
               [=, this](std::span<const float* const> from) {
                 LaunchSnakeFactors(from[0], from[1], factors,
                                    static_cast<int>(channels), stream);
               });
      return factors;
    };

    TiledLayout layout;
    // The columns of several matrices with the same input follow each other.
    const auto linear = [&](std::initializer_list<std::string> names,
                            std::uint64_t channels, std::uint64_t columns) {
      ProductWeights product{
          .tiled = layout.size(),
          .channels = static_cast<int>(channels),
          .columns = static_cast<int>(columns * names.size())};
      for (const std::string& name : names) {
        layout.Add(resolve(name + ".weight", {columns, channels}), 1,
                   product.channels, static_cast<int>(columns));
      }
      return product;
    };
    const auto affine = [&](const std::string& name, std::uint64_t channels,
                            std::uint64_t columns) {
      ProductWeights product = linear({name}, channels, columns);
      product.bias = vector(name + ".bias", {columns});
      return product;
    };
    const auto convolution = [&](const std::string& name,
                                 std::uint64_t channels, std::uint64_t columns,
                                 std::uint64_t taps) {
      const ProductWeights product{.tiled = layout.size(),
                                   .bias = vector(name + ".bias", {columns}),
                                   .taps = static_cast<int>(taps),
                                   .channels = static_cast<int>(channels),
                                   .columns = static_cast<int>(columns)};
      layout.Add(resolve(name + ".weight", {columns, channels, taps}),
                 product.taps, product.channels, product.columns);
      return product;
    };
    const auto transposed = [&](const std::string& name, std::uint64_t channels,
                                std::uint64_t outputs, std::uint64_t taps) {
      const ProductWeights product{.tiled = layout.size(),
                                   .channels = static_cast<int>(channels),
                                   .columns = static_cast<int>(outputs * taps)};
      layout.Add(resolve(name + ".weight", {channels, outputs, taps}), 1,
                 product.channels, product.columns, true);
      return product;
    };

    constexpr std::size_t kCodebookFloats = kCodebookSize * kCodebookDimension;
    codebooks.Reset(kCodeGroups * kCodebookFloats, WeightCount());
    for (std::size_t group = 0; group < kCodeGroups; ++group) {
      const std::string prefix =
          group == 0 ? "decoder.quantizer.rvq_first.vq.layers.0._codebook."
                     : "decoder.quantizer.rvq_rest.vq.layers." +
                           std::to_string(group - 1) + "._codebook.";
      load.Add({&resolve(prefix + "embedding_sum",
                         {kCodebookSize, kCodebookDimension}),
                &resolve(prefix + "cluster_usage", {kCodebookSize})},
               [=, this](std::span<const float* const> from) {
                 LaunchDecodeCodebook(
                     from[0], from[1],
                     codebooks.get() + (group * kCodebookFloats), stream);
               });
    }
    code_projections = {.tiled = layout.size(),
                        .channels = kCodebookDimension,
                        .columns = 1024};
    for (const char* const group : {"rvq_first", "rvq_rest"}) {
      layout.Add(resolve("decoder.quantizer." + std::string(group) +
                             ".output_proj.weight",
                         {512, kCodebookDimension, 1}),
                 1, kCodebookDimension, 512);
    }
    pre_conv = convolution("decoder.pre_conv.conv", 512, 1024, 3);

    const std::string transformer = "decoder.pre_transformer.";
    transformer_input = affine(transformer + "input_proj", 1024, 512);
    for (std::size_t index = 0; index < layers.size(); ++index) {
      const std::string prefix =
          transformer + "layers." + std::to_string(index) + ".";
      const std::string attention = prefix + "self_attn.";
      const std::string feed_forward = prefix + "mlp.";
      layers[index] = {
          .attention_inputs =
              linear({attention + "q_proj", attention + "k_proj",
                      attention + "v_proj"},
                     512, 1024),
          .attention_output = linear({attention + "o_proj"}, 1024, 512),
          .feed_forward_inputs =
              linear({feed_forward + "gate_proj", feed_forward + "up_proj"},
                     512, 1024),
          .feed_forward_output =
              linear({feed_forward + "down_proj"}, 1024, 512),
          .attention_norm = vector(prefix + "input_layernorm.weight", {512}),
          .feed_forward_norm =
              vector(prefix + "post_attention_layernorm.weight", {512}),
          .attention_scale =
              vector(prefix + "self_attn_layer_scale.scale", {512}),
          .feed_forward_scale = vector(prefix + "mlp_layer_scale.scale", {512}),
      };
    }
    transformer_norm = vector(transformer + "norm.weight", {512});
    transformer_output = affine(transformer + "output_proj", 512, 1024);
    float* const rotary = reserve(kBlockPositions * kHeadWidth);
    if (count == nullptr) {
      LaunchRotaryAngles(rotary, kBlockPositions, config.rope_theta, stream);
    }
    angles = rotary;

    for (std::size_t index = 0; index < upsample_stages.size(); ++index) {
      const std::string prefix =
          "decoder.upsample." + std::to_string(index) + ".";
      UpsampleStage& stage = upsample_stages[index];
      stage.upsample = transposed(prefix + "0.conv", 1024, 1024, 2);
      stage.upsample.bias = vector(prefix + "0.conv.bias", {1024});
      stage.expand = affine(prefix + "1.pwconv1", 1024, 4096);
      stage.project = affine(prefix + "1.pwconv2", 4096, 1024);
      stage.depthwise = vector(prefix + "1.dwconv.conv.weight", {1024, 1, 7});
      stage.depthwise_bias = vector(prefix + "1.dwconv.conv.bias", {1024});
      stage.norm = vector(prefix + "1.norm.weight", {1024});
      stage.norm_bias = vector(prefix + "1.norm.bias", {1024});
      stage.scale = vector(prefix + "1.gamma", {1024});
    }

    std::uint64_t channels = 1536;
    decoder_input = convolution("decoder.decoder.0.conv", 1024, channels, 7);
    for (std::size_t index = 0; index < blocks.size(); ++index) {
      const std::string prefix =
          "decoder.decoder." + std::to_string(index + 1) + ".block.";
      DecoderBlock& block = blocks[index];
      const std::uint64_t rate = config.upsample_rates[index];
      block.rate = static_cast<int>(rate);
      block.input_activation = snake(prefix + "0.", channels);
      block.upsample =
          transposed(prefix + "1.conv", channels, channels / 2, 2 * rate);
      channels /= 2;
      block.upsample_bias = vector(prefix + "1.conv.bias", {channels});
      for (std::size_t part = 0; part < block.units.size(); ++part) {
        const std::string name = prefix + std::to_string(part + 2) + ".";
        block.units[part] = {
            .dilated = convolution(name + "conv1.conv", channels, channels, 7),
            .project = convolution(name + "conv2.conv", channels, channels, 1),
            .input_activation = snake(name + "act1.", channels),
            .activation = snake(name + "act2.", channels),
            .input = {},
        };
      }
    }
    output_activation = snake("decoder.decoder.5.", channels);
    output_weights = vector("decoder.decoder.6.conv.weight", {1, channels, 7});
    output_bias = vector("decoder.decoder.6.conv.bias", {1});
    layout.Tile(load, tiled, stream, WeightCount());
  }

  /// Assigns the workspace of the longest pass and the places of the kept
  /// samples.
  void PlacePlanes() {
    std::size_t size = 0;
    const auto place = [&](PlaneShape shape, std::size_t frames = kPassFrames) {
      // Convolutions read whole groups of rows, also after the last channel.
      constexpr std::size_t kGroup = 64;
      const std::size_t stride = LayoutOf(shape, frames).stride;
      shape.begin = size;
      size += AlignUp((shape.channels * stride) + kGroup, kGroup);
      if (shape.history != 0) {
        shape.kept = static_cast<int>(kept_samples);
        kept_samples += AlignUp(static_cast<std::size_t>(shape.channels) *
                                    shape.history * shape.dilation,
                                1024);
        kept_planes.push_back(shape);
      }
      return shape;
    };
    code_vectors = place({.channels = 512}, kTransformerPassFrames);
    quantized = place({.channels = 512, .history = 2}, kTransformerPassFrames);
    conditioned = place({.channels = 1024}, kTransformerPassFrames);
    hidden = place({.channels = 512}, kTransformerPassFrames);
    normalized = place({.channels = 512}, kTransformerPassFrames);
    queries = place({.channels = 1024}, kTransformerPassFrames);
    mixed = place({.channels = 1024}, kTransformerPassFrames);
    transformed = place({.channels = 1024});
    int rate = 1;
    for (UpsampleStage& stage : upsample_stages) {
      rate *= 2;
      stage.upsampled = place({.channels = 1024, .rate = rate, .history = 6});
    }
    stage_normalized = place({.channels = 1024, .rate = rate});
    stage_expanded = place({.channels = 4096, .rate = rate});
    stage_output = place({.channels = 1024, .rate = rate / 2});
    upsampled = place({.channels = 1024, .rate = rate, .history = 6});
    for (DecoderBlock& block : blocks) {
      const int channels = block.upsample.channels;
      block.input = {.channels = channels, .rate = rate};
      block.products = place(
          {.channels = block.upsample.columns, .rate = rate, .history = 1});
      rate *= block.rate;
      block.residual = {.channels = channels / 2, .rate = rate};
      block.branch = block.residual;
      int dilation = 1;
      for (ResidualUnit& unit : block.units) {
        unit.input = place({.channels = channels / 2,
                            .rate = rate,
                            .dilation = dilation,
                            .history = 6});
        dilation *= 3;
      }
    }
    activated = place({.channels = blocks.back().residual.channels,
                       .rate = rate,
                       .history = 6});
    // The other planes of the blocks share the space of the largest ones.
    const std::size_t inputs = place(blocks.back().input).begin;
    const std::size_t residuals = place(blocks.back().residual).begin;
    const std::size_t branches = place(blocks.back().branch).begin;
    for (DecoderBlock& block : blocks) {
      block.input.begin = inputs;
      block.residual.begin = residuals;
      block.branch.begin = branches;
    }
    workspace.Reset(size, BufferCount());
    constexpr std::size_t kCodeBytes =
        kBlockPositions * kCodeGroups * sizeof(std::uint32_t);
    constexpr std::size_t kWaveformBytes =
        kPassFrames * kSamplesPerCode * sizeof(float);
    if (count != nullptr) {
      (void)count->buffers.Pinned(&codes.data, kCodeBytes, "codec frames");
      (void)count->buffers.Pinned(&waveform.data, kWaveformBytes, "waveform");
      return;
    }

    RequireHip(hipHostMalloc(&codes.data, kCodeBytes),
               "allocate Qwen3-TTS codec frames");
    RequireHip(hipHostMalloc(&waveform.data, kWaveformBytes),
               "allocate Qwen3-TTS waveform");
  }

  /// Dense for the frames of a pass, with aligned channels.
  static PlaneLayout LayoutOf(const PlaneShape& shape, std::size_t frames) {
    const std::size_t samples = shape.rate * frames;
    const int phase = static_cast<int>(AlignUp(
        shape.history + ((samples + shape.dilation - 1) / shape.dilation), 16));
    return {.stride = phase * shape.dilation,
            .phase = phase,
            .dilation = shape.dilation,
            .offset = shape.history};
  }

  [[nodiscard]] Plane PlaneOf(const PlaneShape& shape,
                              std::size_t frames) const {
    return {.data = workspace.get() + shape.begin,
            .layout = LayoutOf(shape, frames)};
  }

  /// Appends the samples of an undilated plane as `[time][channel]`.
  void Capture(const PlaneShape& shape, std::size_t frames,
               std::vector<float>* output) const {
    const Plane plane = PlaneOf(shape, frames);
    const std::size_t channels = shape.channels;
    const std::size_t stride = plane.layout.stride;
    std::vector<float> samples(channels * stride);
    RequireHip(hipStreamSynchronize(stream),
               "synchronize Qwen3-TTS speech decoder trace");
    RequireHip(hipMemcpy(samples.data(), plane.data,
                         samples.size() * sizeof(float), hipMemcpyDeviceToHost),
               "copy Qwen3-TTS speech decoder trace");
    for (std::size_t time = 0; time < shape.rate * frames; ++time) {
      for (std::size_t channel = 0; channel < channels; ++channel) {
        output->push_back(samples[(channel * stride) + shape.history + time]);
      }
    }
  }

  /// The samples from `row` on, a multiple of the plane's dilation.
  static Plane From(Plane plane, int row) {
    plane.data += row / plane.layout.dilation;
    return plane;
  }

  /// A product over the rows of `input` from `row` on, including the history
  /// before them.
  [[nodiscard]] ProductStage StageOf(const ProductWeights& weights,
                                     const PlaneShape& input,
                                     const PlaneShape& output, Finish finish,
                                     std::size_t frames, int row = 0) const {
    const Plane from = From(PlaneOf(input, frames), row);
    const Plane to = From(PlaneOf(output, frames),
                          finish == Finish::kUpsample ? 2 * row : row);
    return {.weights = tiled.get() + weights.tiled,
            .bias = weights.bias,
            .input = from.data,
            .output = to.data,
            .columns = weights.columns,
            .channels = weights.channels,
            .rows = static_cast<int>(input.rate * frames) - row,
            .input_stride = from.layout.stride,
            .input_phase = from.layout.phase,
            .input_dilation = from.layout.dilation,
            .finish = finish,
            .layout = to.layout};
  }

  static void SetResidual(ProductStage& stage, const Plane& plane) {
    stage.residual = plane.data + plane.layout.offset;
    stage.residual_stride = plane.layout.stride;
  }

  /// The first row that each stage after the transformer computes.
  struct PassRows {
    struct Upsampling {
      int input{0};
      int output{0};
    };
    struct Block {
      int products{0};
      int overlap{0};
      std::array<int, 3> units{};
    };
    int transformed{0};
    std::array<Upsampling, 2> upsampling;
    std::array<Block, 4> blocks;
    int audio{0};
  };

  /// Leaves out the rows that neither the audio after `silent` frames nor the
  /// history before it depends on.
  [[nodiscard]] PassRows RowsAfter(std::size_t silent) const {
    // Planes of a block share the first row, whatever their dilation.
    constexpr int kDilationCycle = 9;
    PassRows rows;
    rows.audio = static_cast<int>(silent * kSamplesPerCode);
    int row = std::max(0, rows.audio - activated.history);
    for (std::size_t index = blocks.size(); index-- != 0;) {
      const DecoderBlock& block = blocks[index];
      PassRows::Block& first = rows.blocks[index];
      for (std::size_t part = block.units.size(); part-- != 0;) {
        const PlaneShape& input = block.units[part].input;
        first.units[part] = row - (row % kDilationCycle);
        row = std::max(0, first.units[part] - (input.history * input.dilation));
      }
      first.overlap = row / block.rate;
      first.products = std::max(0, first.overlap - block.products.history);
      row = first.products;
    }
    row = std::max(0, row - upsampled.history);
    for (std::size_t index = upsample_stages.size(); index-- != 0;) {
      const PlaneShape& input = upsample_stages[index].upsampled;
      rows.upsampling[index].output = row;
      row = std::max(0, row - input.history) / 2;
      rows.upsampling[index].input = row;
    }
    rows.transformed = row;
    return rows;
  }

  /// Decodes the frames after those in `history` and appends the audio of all
  /// but the first `silent` ones to `samples`. A pass without any audio stops
  /// after the transformer, so that `kSampleContextFrames` silent frames have
  /// to follow before the next audio. `snapshot` receives the state after the
  /// silent frames.
  void DecodePass(DecoderHistory& history,
                  std::span<const std::uint32_t> pass_codes, std::size_t silent,
                  DecoderHistory* snapshot, SpeechDecoderTrace* trace,
                  std::vector<float>* samples) {
    const std::size_t frames = pass_codes.size() / kCodeGroups;
    const std::size_t audible = frames - silent;
    // The frames that go through all stages.
    const std::size_t tail = std::min(frames, kPassFrames);
    if (frames > kTransformerPassFrames ||
        history.position + frames > kBlockPositions ||
        (audible != 0 && tail < frames &&
         tail < audible + kSampleContextFrames)) {
      throw std::length_error(
          "incremental decoder attention exceeds its window");
    }
    history.Reserve(kept_samples, kBlockPositions);
    // Passes without audio may still wait for their codes.
    auto* const frame_codes = static_cast<std::uint32_t*>(codes.data) +
                              (history.position * kCodeGroups);
    std::ranges::copy(pass_codes, frame_codes);

    const auto history_after = [&](std::size_t dropped) {
      HistoryParts parts;
      for (const PlaneShape& shape : kept_planes) {
        // Only the first plane is an input of the transformer.
        const std::size_t length = parts.count == 0 ? frames : tail;
        parts.parts[parts.count++] = {
            .plane = PlaneOf(shape, length),
            .kept = shape.kept,
            .channels = shape.channels,
            .length = static_cast<int>(shape.rate * (length - dropped))};
        if (audible == 0) {
          break;
        }
      }
      return parts;
    };
    const HistoryParts parts = history_after(0);
    LaunchRestoreHistory(
        parts, history.position == 0 ? nullptr : history.samples.get(), stream);

    const Plane code_plane = PlaneOf(code_vectors, frames);
    LaunchLookUpCodes(frame_codes, codebooks.get(), code_plane,
                      static_cast<int>(frames), stream);
    ProductStage projections = StageOf(code_projections, code_vectors,
                                       quantized, Finish::kAddHalves, frames);
    projections.half_input = kCodebookDimension * code_plane.layout.stride;
    LaunchProduct(projections, 1, stream);
    LaunchProduct(
        StageOf(pre_conv, quantized, conditioned, Finish::kStore, frames),
        pre_conv.taps, stream);
    if (trace != nullptr) {
      Capture(quantized, frames, &trace->quantizer_output);
      Capture(conditioned, frames, &trace->pre_conv_output);
    }
    RunTransformer(history, frames, /*keys_only=*/audible == 0);
    if (audible == 0) {
      LaunchKeepHistory(parts, history.samples.get(), stream);
      history.position += frames;
      return;
    }
    const PassRows rows = RowsAfter(tail - audible);
    FinishTransformer(frames, tail, rows.transformed);
    if (trace != nullptr) {
      Capture(transformed, frames, &trace->transformer_output);
    }
    RunUpsampling(tail, rows, trace);
    RunBlocks(tail, rows, trace);

    auto* const output = static_cast<float*>(waveform.data);
    const std::size_t length = audible * kSamplesPerCode;
    LaunchMixdown(From(PlaneOf(activated, tail), rows.audio), output_weights,
                  output_bias, output, activated.channels,
                  static_cast<int>(length), stream);
    if (snapshot != nullptr) {
      const std::size_t end = history.position + silent;
      snapshot->Reserve(kept_samples, end);
      LaunchKeepHistory(history_after(audible), snapshot->samples.get(),
                        stream);
      snapshot->CopyAttention(history, end, stream);
    }
    LaunchKeepHistory(parts, history.samples.get(), stream);
    if (trace != nullptr) {
      Capture(activated, frames, &trace->decoder_outputs[blocks.size() + 1]);
    }
    RequireHip(hipStreamSynchronize(stream),
               "synchronize Qwen3-TTS speech decoder");
    history.position += frames;
    const std::span<const float> sums(output, length);
    if (trace != nullptr) {
      auto& waveforms = trace->decoder_outputs[blocks.size() + 2];
      waveforms.insert(waveforms.end(), sums.begin(), sums.end());
    }
    std::ranges::transform(sums, std::back_inserter(*samples), [](float value) {
      return std::min(1.0F, std::max(-1.0F, value));
    });
  }

  /// With `keys_only`, stops at the last keys and values.
  void RunTransformer(const DecoderHistory& history, std::size_t frames,
                      bool keys_only) {
    const auto& config = model.config.speech_tokenizer;
    const auto rows = static_cast<int>(frames);
    const Plane hidden_plane = PlaneOf(hidden, frames);
    const Plane normalized_plane = PlaneOf(normalized, frames);
    const Plane mixed_plane = PlaneOf(mixed, frames);
    const auto normalize = [&](const float* weight) {
      LaunchPlanarRmsNorm(hidden_plane, weight, normalized_plane, rows,
                          config.rms_norm_eps, stream);
    };
    const auto add = [&](const ProductWeights& weights, const float* scale) {
      ProductStage stage =
          StageOf(weights, mixed, hidden, Finish::kResidual, frames);
      stage.factors = scale;
      SetResidual(stage, hidden_plane);
      LaunchProduct(stage, 1, stream);
    };
    LaunchProduct(
        StageOf(transformer_input, conditioned, hidden, Finish::kStore, frames),
        1, stream);
    const std::size_t part = history.attention_positions * kAttentionWidth;
    const std::size_t past = history.position * kAttentionWidth;
    float* keys = history.attention.get();
    for (const TransformerLayer& layer : layers) {
      float* const values = keys + part;
      normalize(layer.attention_norm);
      ProductStage inputs = StageOf(layer.attention_inputs, normalized, queries,
                                    Finish::kRotary, frames);
      inputs.angles = angles + (history.position * kHeadWidth);
      inputs.keys = keys + past;
      inputs.values = values + past;
      LaunchProduct(inputs, 1, stream);
      if (keys_only && &layer == &layers.back()) {
        return;
      }
      LaunchWindowAttention(inputs.output, keys, values, mixed_plane, rows,
                            static_cast<int>(history.position),
                            static_cast<int>(config.sliding_window), stream);
      add(layer.attention_output, layer.attention_scale);
      normalize(layer.feed_forward_norm);
      LaunchProduct(StageOf(layer.feed_forward_inputs, normalized, mixed,
                            Finish::kSwiGlu, frames),
                    1, stream);
      add(layer.feed_forward_output, layer.feed_forward_scale);
      keys = values + part;
    }
  }

  /// Hands over the last `tail` frames, from `first` of them on.
  void FinishTransformer(std::size_t frames, std::size_t tail, int first) {
    const int row = static_cast<int>(frames - tail) + first;
    ProductStage stage = StageOf(transformer_output, normalized, transformed,
                                 Finish::kStore, frames, row);
    const Plane output = From(PlaneOf(transformed, tail), first);
    stage.output = output.data;
    stage.layout = output.layout;
    LaunchPlanarRmsNorm(From(PlaneOf(hidden, frames), row), transformer_norm,
                        From(PlaneOf(normalized, frames), row), stage.rows,
                        model.config.speech_tokenizer.rms_norm_eps, stream);
    LaunchProduct(stage, 1, stream);
  }

  void RunUpsampling(std::size_t frames, const PassRows& rows,
                     SpeechDecoderTrace* trace) {
    if (trace != nullptr) {
      trace->upsample_outputs.resize(2 * upsample_stages.size());
    }
    PlaneShape input = transformed;
    for (std::size_t index = 0; index < upsample_stages.size(); ++index) {
      const UpsampleStage& stage = upsample_stages[index];
      const int row = rows.upsampling[index].output;
      const bool last = index + 1 == upsample_stages.size();
      const PlaneShape& output = last ? upsampled : stage_output;
      PlaneShape normed = stage_normalized;
      PlaneShape expanded = stage_expanded;
      normed.rate = expanded.rate = stage.upsampled.rate;
      LaunchProduct(
          StageOf(stage.upsample, input, stage.upsampled, Finish::kUpsample,
                  frames, rows.upsampling[index].input),
          1, stream);
      const Plane residual = From(PlaneOf(stage.upsampled, frames), row);
      const ProductStage expand =
          StageOf(stage.expand, normed, expanded, Finish::kGelu, frames, row);
      LaunchDepthwiseNorm(residual, stage.depthwise, stage.depthwise_bias,
                          stage.norm, stage.norm_bias,
                          From(PlaneOf(normed, frames), row), expand.rows,
                          1.0e-6F, stream);
      LaunchProduct(expand, 1, stream);
      ProductStage project = StageOf(stage.project, expanded, output,
                                     Finish::kResidual, frames, row);
      project.factors = stage.scale;
      SetResidual(project, residual);
      LaunchProduct(project, 1, stream);
      if (trace != nullptr) {
        Capture(stage.upsampled, frames, &trace->upsample_outputs[2 * index]);
        Capture(output, frames, &trace->upsample_outputs[(2 * index) + 1]);
      }
      input = output;
    }
  }

  void RunBlocks(std::size_t frames, const PassRows& rows,
                 SpeechDecoderTrace* trace) {
    ProductStage entry =
        StageOf(decoder_input, upsampled, blocks.front().input, Finish::kSnake,
                frames, rows.blocks.front().products);
    entry.factors = blocks.front().input_activation;
    if (trace != nullptr) {
      trace->decoder_outputs.resize(blocks.size() + 3);
      PlaneShape sums = blocks.front().input;
      sums.begin = blocks.front().branch.begin;
      SetResidual(entry, PlaneOf(sums, frames));
      LaunchProduct(entry, decoder_input.taps, stream);
      Capture(sums, frames, &trace->decoder_outputs[0]);
    } else {
      LaunchProduct(entry, decoder_input.taps, stream);
    }
    for (std::size_t index = 0; index < blocks.size(); ++index) {
      const DecoderBlock& block = blocks[index];
      const PassRows::Block& first = rows.blocks[index];
      const bool last = index + 1 == blocks.size();
      const PlaneShape& output = last ? activated : blocks[index + 1].input;
      const float* const output_factors =
          last ? output_activation : blocks[index + 1].input_activation;
      const Plane residual = PlaneOf(block.residual, frames);
      LaunchProduct(StageOf(block.upsample, block.input, block.products,
                            Finish::kStore, frames, first.products),
                    1, stream);
      const int overlapped = first.overlap * block.rate;
      LaunchOverlapSnake(
          From(PlaneOf(block.products, frames), first.overlap),
          block.upsample_bias, block.units.front().input_activation,
          From(residual, overlapped),
          From(PlaneOf(block.units.front().input, frames), overlapped),
          block.residual.channels,
          static_cast<int>(block.input.rate * frames) - first.overlap,
          block.rate, stream);
      for (std::size_t part = 0; part < block.units.size(); ++part) {
        const ResidualUnit& unit = block.units[part];
        const ResidualUnit* const next =
            part + 1 < block.units.size() ? &block.units[part + 1] : nullptr;
        const int row = first.units[part];
        ProductStage dilated = StageOf(unit.dilated, unit.input, block.branch,
                                       Finish::kSnake, frames, row);
        dilated.factors = unit.activation;
        LaunchProduct(dilated, unit.dilated.taps, stream);
        ProductStage project = StageOf(unit.project, block.branch,
                                       next != nullptr ? next->input : output,
                                       Finish::kResidualSnake, frames, row);
        project.factors =
            next != nullptr ? next->input_activation : output_factors;
        SetResidual(project, From(residual, row));
        LaunchProduct(project, 1, stream);
      }
      if (trace != nullptr) {
        Capture(block.residual, frames, &trace->decoder_outputs[index + 1]);
      }
    }
  }

  /// Decodes the frames from `begin` on, after those before it that `history`
  /// lacks. Every 300 frames the decoder starts again, 25 frames earlier.
  /// `snapshot` receives the state at `begin`.
  void DecodeFrom(DecoderHistory& history,
                  std::span<const std::uint32_t> all_codes, std::size_t begin,
                  DecoderHistory* snapshot, SpeechDecoderTrace* trace,
                  std::vector<float>* samples) {
    // What fits into a pass after its context.
    constexpr std::size_t kLeast = kPassFrames - kSampleContextFrames;
    const std::size_t frames = all_codes.size() / kCodeGroups;
    samples->reserve(samples->size() + ((frames - begin) * kSamplesPerCode));
    for (std::size_t cursor = begin; cursor < frames;) {
      const std::size_t block = cursor / kChunkFrames * kChunkFrames;
      if (cursor == block && history.position >= kChunkFrames) {
        history.ResetBlock();
      }
      const std::size_t start = block - std::min(block, kLeftContextFrames);
      std::size_t silent = cursor - start - history.position;
      const auto pass = [&](std::size_t skipped, std::size_t audible) {
        DecodePass(history,
                   all_codes.subspan((cursor - silent) * kCodeGroups,
                                     (skipped + audible) * kCodeGroups),
                   skipped, cursor == begin ? snapshot : nullptr, trace,
                   samples);
      };
      while (silent > kTransformerPassFrames - kLeast) {
        const std::size_t skipped =
            std::min(kTransformerPassFrames, silent - kSampleContextFrames);
        pass(skipped, 0);
        silent -= skipped;
      }
      const std::size_t audible =
          std::min({kPassFrames - std::min(silent, kSampleContextFrames),
                    frames - cursor, block + kChunkFrames - cursor});
      pass(silent, audible);
      cursor += audible;
    }
  }

  /// Decodes the frames from `begin` on for a stream and keeps their codes.
  bool Continue(DecoderHistory& history, std::span<const std::uint32_t> codes,
                std::size_t begin, DecoderHistory* snapshot,
                SpeechDecoderOutput* output, std::string* error) {
    if (std::ranges::any_of(codes, [&](std::uint32_t code) {
          return code >= model.config.speech_tokenizer.codebook_size;
        })) {
      SetError(error, "incremental speech decoder code is out of range");
      return false;
    }
    const auto started = Clock::now();
    try {
      DecodeFrom(history, codes, begin, snapshot, nullptr, &output->samples);
      history.codes.assign(codes.begin(), codes.end());
      output->sample_rate = model.config.speech_tokenizer.output_sample_rate;
      output->code_frames = (codes.size() / kCodeGroups) - begin;
      output->decode_milliseconds =
          std::chrono::duration<double, std::milli>(Clock::now() - started)
              .count();
      return true;
    } catch (const std::exception& exception) {
      (void)hipStreamSynchronize(stream);
      history.codes.clear();
      history.ResetBlock();
      *output = {};
      SetError(error, exception.what());
      return false;
    }
  }

  DecoderHistory& HistoryForSlot(std::size_t slot) {
    if (slot == 0) {
      return history;
    }
    const std::size_t index = slot - 1;
    if (extra_histories.size() <= index) {
      extra_histories.resize(index + 1);
    }
    if (!extra_histories[index]) {
      extra_histories[index] = std::make_unique<DecoderHistory>();
    }
    return *extra_histories[index];
  }

  struct HostBuffer {
    HostBuffer() = default;
    ~HostBuffer() {
      if (data != nullptr) {
        (void)hipHostFree(data);
      }
    }
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    void* data{nullptr};
  };

  gufo::hip::LoadCount* count{nullptr};
  LoadResult model;
  hipStream_t stream{nullptr};
  static constexpr std::size_t kMaxCachedReferenceHistories = 4;
  DecoderHistory history;
  std::vector<std::unique_ptr<DecoderHistory>> extra_histories;
  std::vector<std::unique_ptr<DecoderHistory>> reference_histories;
  DecoderHistory offline_history;

  DeviceBuffer<float> tiled;
  DeviceBuffer<float> vectors;
  DeviceBuffer<float> codebooks;
  const float* angles{nullptr};
  ProductWeights code_projections;  // semantic, acoustic
  ProductWeights pre_conv;
  ProductWeights transformer_input;
  std::array<TransformerLayer, kTransformerLayers> layers;
  const float* transformer_norm{nullptr};
  ProductWeights transformer_output;
  std::array<UpsampleStage, 2> upsample_stages;
  ProductWeights decoder_input;
  std::array<DecoderBlock, 4> blocks;
  const float* output_activation{nullptr};
  const float* output_weights{nullptr};
  const float* output_bias{nullptr};

  DeviceBuffer<float> workspace;
  HostBuffer codes;     // of a block
  HostBuffer waveform;  // of a pass
  std::vector<PlaneShape> kept_planes;
  std::size_t kept_samples{0};
  PlaneShape code_vectors;
  PlaneShape quantized;
  PlaneShape conditioned;
  PlaneShape hidden;
  PlaneShape normalized;
  PlaneShape queries;
  PlaneShape mixed;
  PlaneShape transformed;
  PlaneShape stage_normalized;
  PlaneShape stage_expanded;
  PlaneShape stage_output;
  PlaneShape upsampled;
  PlaneShape activated;
};

SpeechDecoderHipRuntime::SpeechDecoderHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SpeechDecoderHipRuntime::~SpeechDecoderHipRuntime() = default;

std::unique_ptr<SpeechDecoderHipRuntime> SpeechDecoderHipRuntime::Create(
    const std::string& model_root, std::string* error) {
  try {
    LoadResult loaded = LoadModelDirectory(model_root);
    if (!loaded.ok) {
      SetError(error, loaded.error);
      return nullptr;
    }
    return std::unique_ptr<SpeechDecoderHipRuntime>(
        new SpeechDecoderHipRuntime(std::make_unique<Impl>(std::move(loaded))));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

bool SpeechDecoderHipRuntime::Count(const std::string& model_root,
                                    gufo::hip::LoadCount& count) {
  LoadResult loaded = LoadModelDirectory(model_root);
  if (!loaded.ok) {
    return false;
  }
  const Impl planned(std::move(loaded), &count);
  return true;
}

bool SpeechDecoderHipRuntime::DecodeIncremental(
    std::span<const std::uint32_t> codes, std::size_t frames,
    std::size_t begin_frame, SpeechDecoderOutput* output, std::string* error) {
  return DecodeIncrementalSlot(0, codes, frames, begin_frame, output, error);
}

bool SpeechDecoderHipRuntime::DecodeIncrementalSlot(
    std::size_t slot, std::span<const std::uint32_t> codes, std::size_t frames,
    std::size_t begin_frame, SpeechDecoderOutput* output, std::string* error) {
  if (output == nullptr || frames == 0 || begin_frame > frames ||
      frames > std::numeric_limits<std::size_t>::max() / kSamplesPerCode ||
      codes.size() != frames * kCodeGroups) {
    SetError(error, "invalid incremental speech decoder shape");
    return false;
  }
  *output = {};
  auto& history = impl_->HistoryForSlot(slot);
  if (begin_frame == 0) {
    history.codes.clear();
    history.ResetBlock();
  } else if (history.codes.size() != begin_frame * kCodeGroups ||
             !std::equal(history.codes.begin(), history.codes.end(),
                         codes.begin())) {
    SetError(error, "incremental speech decoder prefix does not match");
    return false;
  }
  return impl_->Continue(history, codes, begin_frame, nullptr, output, error);
}

bool SpeechDecoderHipRuntime::Decode(std::span<const std::uint32_t> codes,
                                     std::size_t frames,
                                     SpeechDecoderOutput* output,
                                     SpeechDecoderTrace* trace,
                                     std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS speech decoder output is null");
    return false;
  }
  if (frames == 0 ||
      frames > std::numeric_limits<std::size_t>::max() / kCodeGroups ||
      codes.size() != frames * kCodeGroups) {
    SetError(error, "Qwen3-TTS speech decoder expects [frames,16] codes");
    return false;
  }
  for (const std::uint32_t code : codes) {
    if (code >= impl_->model.config.speech_tokenizer.codebook_size) {
      SetError(error, "Qwen3-TTS speech decoder code is out of range");
      return false;
    }
  }
  if (trace != nullptr && frames > kChunkFrames) {
    SetError(error,
             "Qwen3-TTS speech decoder trace supports at most 300 frames");
    return false;
  }
  try {
    const auto begin = Clock::now();
    output->samples.clear();
    impl_->offline_history.ResetBlock();
    impl_->DecodeFrom(impl_->offline_history, codes, 0, nullptr, trace,
                      &output->samples);
    output->sample_rate =
        impl_->model.config.speech_tokenizer.output_sample_rate;
    output->code_frames = frames;
    output->decode_milliseconds =
        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

bool SpeechDecoderHipRuntime::DecodeAfterReference(
    std::span<const std::uint32_t> codes, std::size_t frames,
    std::size_t reference_frames, SpeechDecoderOutput* output,
    std::string* error) {
  return DecodeAfterReferenceSlot(0, codes, frames, reference_frames, output,
                                  error);
}

bool SpeechDecoderHipRuntime::DecodeAfterReferenceSlot(
    std::size_t slot, std::span<const std::uint32_t> codes, std::size_t frames,
    std::size_t reference_frames, SpeechDecoderOutput* output,
    std::string* error) {
  if (output == nullptr || reference_frames >= frames ||
      frames > std::numeric_limits<std::size_t>::max() / kSamplesPerCode ||
      codes.size() != frames * kCodeGroups) {
    SetError(error, "invalid speech decoder reference shape");
    return false;
  }
  *output = {};
  auto& slot_history = impl_->HistoryForSlot(slot);
  slot_history.codes.clear();
  slot_history.ResetBlock();
  if (reference_frames == 0) {
    return impl_->Continue(slot_history, codes, 0, nullptr, output, error);
  }
  try {
    const auto reference = codes.first(reference_frames * kCodeGroups);
    auto& saved_list = impl_->reference_histories;
    const auto found = std::ranges::find_if(saved_list, [&](const auto& entry) {
      return std::ranges::equal(entry->codes, reference);
    });
    if (found != saved_list.end()) {
      std::rotate(saved_list.begin(), found, found + 1);
      slot_history.CopyFrom(*saved_list.front(), kBlockPositions,
                            impl_->stream);
      return impl_->Continue(slot_history, codes, reference_frames, nullptr,
                             output, error);
    }
    auto snapshot = std::make_unique<DecoderHistory>();
    if (!impl_->Continue(slot_history, codes, reference_frames, snapshot.get(),
                         output, error)) {
      return false;
    }
    snapshot->codes.assign(reference.begin(), reference.end());
    saved_list.insert(saved_list.begin(), std::move(snapshot));
    if (saved_list.size() > Impl::kMaxCachedReferenceHistories) {
      saved_list.pop_back();
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    slot_history.codes.clear();
    slot_history.ResetBlock();
    *output = {};
    SetError(error, exception.what());
    return false;
  }
}

void SpeechDecoderHipRuntime::ReleaseSlot(std::size_t slot) {
  if (slot == 0) {
    impl_->history.codes.clear();
    impl_->history.ResetBlock();
    return;
  }
  const std::size_t index = slot - 1;
  if (index < impl_->extra_histories.size() && impl_->extra_histories[index]) {
    impl_->extra_histories[index]->codes.clear();
    impl_->extra_histories[index]->ResetBlock();
  }
}

void SpeechDecoderHipRuntime::ReleaseExtraSlots() {
  if (impl_->extra_histories.empty()) {
    return;
  }
  (void)hipStreamSynchronize(impl_->stream);
  impl_->extra_histories.clear();
}

}  // namespace gufo::models::qwen3_tts::hip

#else

namespace gufo::models::qwen3_tts::hip {

struct SpeechDecoderHipRuntime::Impl {};

SpeechDecoderHipRuntime::SpeechDecoderHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SpeechDecoderHipRuntime::~SpeechDecoderHipRuntime() = default;

std::unique_ptr<SpeechDecoderHipRuntime> SpeechDecoderHipRuntime::Create(
    const std::string&, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  }
  return nullptr;
}

bool SpeechDecoderHipRuntime::Decode(std::span<const std::uint32_t>,
                                     std::size_t, SpeechDecoderOutput*,
                                     SpeechDecoderTrace*, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  }
  return false;
}

bool SpeechDecoderHipRuntime::DecodeIncremental(std::span<const std::uint32_t>,
                                                std::size_t, std::size_t,
                                                SpeechDecoderOutput*,
                                                std::string* error) {
  if (error != nullptr)
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  return false;
}

bool SpeechDecoderHipRuntime::DecodeAfterReference(
    std::span<const std::uint32_t>, std::size_t, std::size_t,
    SpeechDecoderOutput*, std::string* error) {
  if (error != nullptr)
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  return false;
}

bool SpeechDecoderHipRuntime::DecodeIncrementalSlot(
    std::size_t, std::span<const std::uint32_t>, std::size_t, std::size_t,
    SpeechDecoderOutput*, std::string* error) {
  if (error != nullptr)
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  return false;
}

bool SpeechDecoderHipRuntime::DecodeAfterReferenceSlot(
    std::size_t, std::span<const std::uint32_t>, std::size_t, std::size_t,
    SpeechDecoderOutput*, std::string* error) {
  if (error != nullptr)
    *error = "Qwen3-TTS speech decoder requires a HIP-enabled build";
  return false;
}

void SpeechDecoderHipRuntime::ReleaseSlot(std::size_t) {}

void SpeechDecoderHipRuntime::ReleaseExtraSlots() {}

}  // namespace gufo::models::qwen3_tts::hip

#endif
