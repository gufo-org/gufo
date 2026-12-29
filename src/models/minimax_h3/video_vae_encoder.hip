// Model-private VisualVAE encoder device graph. The 3x3x3 convolutions of
// EncoderFCN3D are causal: conv.py's _apply_temporal_padding prepends two zero
// frames, so a still needs only the last temporal tap. GroupNorm (32 groups,
// eps 1e-6, affine) stays per-plane exactly as norm.py:get_group_norm_3d with
// use_t_isolated_gn=true; Downsample3D pre-pads right/bottom only (F.pad
// (0,1,0,1) reflect) before a stride-2 k3 conv with no conv-side spatial
// padding. Activations are [frame][position][channel] between kernels; only the
// public boundaries are planar.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/video_vae_conv.hip.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"
#include "src/models/minimax_h3/weight_loader.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace gufo::minimax_h3 {
namespace {

void EncSetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

bool EncCheckLaunch(std::string_view phase, std::string* error) {
  const hipError_t status = hipGetLastError();
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) +
                         " launch: " + hipGetErrorString(status));
  return false;
}

bool EncSync(hipStream_t stream, std::string_view phase, std::string* error) {
  const hipError_t status = hipStreamSynchronize(stream);
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) +
                         " synchronize: " + hipGetErrorString(status));
  return false;
}

class EncDeviceBuffer {
public:
  EncDeviceBuffer() = default;
  ~EncDeviceBuffer() { Reset(); }
  EncDeviceBuffer(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer& operator=(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer(EncDeviceBuffer&& other) noexcept
      : data_(other.data_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
  }
  EncDeviceBuffer& operator=(EncDeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = other.data_;
      bytes_ = other.bytes_;
      other.data_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  [[nodiscard]] bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      EncSetError(error, std::string("allocate MiniMax H3 VisualVAE encoder "
                                     "buffer: ") +
                             hipGetErrorString(status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
  }

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

constexpr int kTemporalTaps = 3;
static_assert(video_vae_conv::kNormGroups == kH3VaeEncoderGroupNormGroups);

struct ConvolutionWeights {
  EncDeviceBuffer packed;
  EncDeviceBuffer bias;
  video_vae_conv::Weights view;
};

struct NormWeights {
  EncDeviceBuffer weight;
  EncDeviceBuffer bias;
};

struct ResidualBlock {
  std::array<NormWeights, 2> norms;
  std::array<ConvolutionWeights, 2> convolutions;
  // 1x1, where the block changes the number of channels.
  std::optional<ConvolutionWeights> shortcut;
};

struct Level {
  std::array<ResidualBlock, kH3VaeEncoderResidualBlocks> blocks;
  std::optional<ConvolutionWeights> downsample;
};

// Position-major -> planar transpose of a small host block.
void TransposeToPlanar(std::span<const float> source, int channels, int height,
                       int width, std::vector<float>& destination) {
  destination.assign(source.size(), 0.0F);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t position = static_cast<std::size_t>(y) * width + x;
      for (int c = 0; c < channels; ++c) {
        destination[(static_cast<std::size_t>(c) * height + y) * width + x] =
            source[position * channels + c];
      }
    }
  }
}

}  // namespace

struct VideoVaeEncoder::Impl {
  const ModelInventory* inventory{nullptr};
  bool clips{false};
  hipStream_t stream{nullptr};

  ConvolutionWeights conv_in;
  std::array<Level, kH3VaeEncoderLevels> levels;
  NormWeights norm_out;
  ConvolutionWeights conv_out;
  ConvolutionWeights quant;
  std::uint64_t weight_bytes{0};

  // Weights as the checkpoint stores them, until they are packed.
  std::vector<std::pair<EncDeviceBuffer, ConvolutionWeights*>> unpacked;
  // Only while Load runs; after the buffers, which it writes until it is gone.
  std::unique_ptr<WeightLoader> loader;
  const CancellationToken* cancellation{nullptr};

  std::array<EncDeviceBuffer, 3> activations;
  EncDeviceBuffer input_tile;
  EncDeviceBuffer scratch;
  EncDeviceBuffer statistics;
  EncDeviceBuffer factors;

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  [[nodiscard]] std::uint64_t PersistentBytes() const {
    std::uint64_t bytes = input_tile.bytes() + scratch.bytes() +
                          statistics.bytes() + factors.bytes();
    for (const EncDeviceBuffer& buffer : activations) {
      bytes += buffer.bytes();
    }
    return bytes;
  }

  bool Load(std::string* error) {
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
      EncSetError(error, "MiniMax H3 VisualVAE encoder stream creation failed");
      return false;
    }
    loader = WeightLoader::Create(*inventory, error);
    if (loader == nullptr || !LoadConvolution("encoder.conv_in", 128, 3, 3,
                                              false, &conv_in, error)) {
      return false;
    }
    int channels = kH3VaeEncoderLevelChannels[0];
    for (int l = 0; l < kH3VaeEncoderLevels; ++l) {
      const auto index = static_cast<std::size_t>(l);
      Level& level = levels[index];
      const std::string base = "encoder.down." + std::to_string(l);
      const int outputs = kH3VaeEncoderLevelChannels[index];
      for (std::size_t b = 0; b < level.blocks.size(); ++b) {
        ResidualBlock& block = level.blocks[b];
        const std::string name = base + ".block." + std::to_string(b);
        if (!LoadNorm(name + ".norm1", channels, &block.norms[0], error) ||
            !LoadConvolution(name + ".conv1", outputs, channels, 3, true,
                             &block.convolutions[0], error) ||
            !LoadNorm(name + ".norm2", outputs, &block.norms[1], error) ||
            !LoadConvolution(name + ".conv2", outputs, outputs, 3, true,
                             &block.convolutions[1], error) ||
            (channels != outputs &&
             !LoadConvolution(name + ".nin_shortcut", outputs, channels, 1,
                              false, &block.shortcut.emplace(), error))) {
          return false;
        }
        channels = outputs;
      }
      if (kH3VaeEncoderSpatialDownsample[index] > 1) {
        if (!LoadConvolution(base + ".downsample.conv", channels, channels, 3,
                             false, &level.downsample.emplace(), error)) {
          return false;
        }
      }
    }
    if (!LoadNorm("encoder.norm_out", channels, &norm_out, error) ||
        !LoadConvolution("encoder.conv_out", kH3VaeEncoderMomentChannels,
                         channels, 3, false, &conv_out, error) ||
        !LoadConvolution("quant_conv", kH3VaeEncoderMomentChannels,
                         kH3VaeEncoderMomentChannels, 1, false, &quant,
                         error) ||
        !loader->Finish(error)) {
      return false;
    }
    loader.reset();
    for (const auto& [source, target] : unpacked) {
      video_vae_conv::LaunchPackWeights(source.As<float>(), target->view.shape,
                                        target->packed.As<float>(), stream);
    }
    if (!EncCheckLaunch("weights", error) ||
        !EncSync(stream, "weights", error)) {
      return false;
    }
    unpacked.clear();

    const std::size_t positions =
        (clips ? static_cast<std::size_t>(kH3VaeEncoderClipFrames) : 1U) *
        kH3VaeEncoderTilePixels * kH3VaeEncoderTilePixels;
    const std::size_t elements =
        positions * static_cast<std::size_t>(kH3VaeEncoderLevelChannels[0]);
    for (EncDeviceBuffer& buffer : activations) {
      if (!buffer.Allocate(elements * sizeof(float), error)) {
        return false;
      }
    }
    // Statistics cover sixteen positions of four channels.
    return input_tile.Allocate(positions * 4U * sizeof(float), error) &&
           scratch.Allocate(video_vae_conv::kScratchBytes, error) &&
           statistics.Allocate(elements / 64U * sizeof(float2), error) &&
           factors.Allocate(static_cast<std::size_t>(kH3VaeEncoderClipFrames) *
                                2U * channels * sizeof(float),
                            error);
  }

  // Loads the last `count` of the `columns` columns of an F32 tensor of `rows`
  // rows.
  bool LoadTensor(const std::string& name, std::size_t rows,
                  std::size_t columns, std::size_t count,
                  EncDeviceBuffer* target, std::string* error) {
    const TensorDescriptor* descriptor = inventory->FindTensor(name);
    if (descriptor == nullptr || descriptor->dtype != DType::kFloat32 ||
        descriptor->payload_bytes != rows * columns * sizeof(float)) {
      EncSetError(error,
                  "MiniMax H3 VisualVAE encoder tensor is missing or "
                  "differs: " +
                      name);
      return false;
    }
    if (!target->Allocate(rows * count * sizeof(float), error)) {
      return false;
    }
    if (count == columns) {
      return loader->Load(*descriptor, target->data(), cancellation, error);
    }
    return loader->LoadColumns(
        *descriptor, columns * sizeof(float), (columns - count) * sizeof(float),
        count * sizeof(float), target->data(), cancellation, error);
  }

  bool LoadConvolution(const std::string& base, int outputs, int inputs,
                       int kernel, bool winograd, ConvolutionWeights* target,
                       std::string* error) {
    const video_vae_conv::Shape shape{
        .inputs = inputs,
        .outputs = outputs,
        .kernel = kernel,
        .taps = clips && kernel != 1 ? kTemporalTaps : 1,
        .winograd = winograd};
    const auto plane = static_cast<std::size_t>(kernel) * kernel;
    EncDeviceBuffer& source =
        unpacked.emplace_back(EncDeviceBuffer{}, target).first;
    if (!LoadTensor(base + ".weight",
                    static_cast<std::size_t>(outputs) * inputs,
                    plane * (kernel == 1 ? 1 : kTemporalTaps),
                    plane * shape.taps, &source, error) ||
        !LoadTensor(base + ".bias", 1U, outputs, outputs, &target->bias,
                    error) ||
        !target->packed.Allocate(video_vae_conv::PackedWeightBytes(shape),
                                 error)) {
      return false;
    }
    weight_bytes += target->packed.bytes() + target->bias.bytes();
    target->view = {.packed = target->packed.As<float>(),
                    .bias = target->bias.As<float>(),
                    .shape = shape};
    return true;
  }

  bool LoadNorm(const std::string& base, int channels, NormWeights* target,
                std::string* error) {
    if (!LoadTensor(base + ".weight", 1U, channels, channels, &target->weight,
                    error) ||
        !LoadTensor(base + ".bias", 1U, channels, channels, &target->bias,
                    error)) {
      return false;
    }
    weight_bytes += target->weight.bytes() + target->bias.bytes();
    return true;
  }

  bool ReadHost(const float* device, std::size_t elements,
                std::vector<float>* host, std::string* error) {
    host->resize(elements);
    if (hipMemcpyAsync(host->data(), const_cast<float*>(device),
                       elements * sizeof(float), hipMemcpyDeviceToHost,
                       stream) != hipSuccess) {
      EncSetError(error, "MiniMax H3 VisualVAE encoder readback failed");
      return false;
    }
    return EncSync(stream, "readback", error);
  }

  // Appends a stage of a still. With `normalized`, applies the current
  // normalization factors, which no kernel stores the result of.
  bool Capture(VideoVaeEncoderTrace* trace, std::string name,
               const float* values, int channels,
               const video_vae_conv::Plane& plane, bool normalized,
               std::string* error) {
    if (trace == nullptr) {
      return true;
    }
    std::vector<float> host, factor;
    const auto width = static_cast<std::size_t>(channels);
    if (!ReadHost(values, width * plane.height * plane.width, &host, error) ||
        (normalized &&
         !ReadHost(factors.As<float>(), 2U * width, &factor, error))) {
      return false;
    }
    for (std::size_t i = 0; normalized && i < host.size(); ++i) {
      const float value =
          host[i] * factor[i % width] + factor[width + i % width];
      host[i] = value / (1.0F + std::exp(-value));
    }
    VideoVaeEncoderStage& stage = trace->stages.emplace_back();
    stage.name = std::move(name);
    stage.channels = channels;
    stage.height = trace->tile_height = plane.height;
    stage.width = trace->tile_width = plane.width;
    TransposeToPlanar(host, channels, plane.height, plane.width, stage.values);
    return true;
  }

  // Runs the full encoder on the uploaded frames of a tile in input_tile;
  // writes planar (48, lh, lw) moments for each latent frame.
  bool EncodeTile(video_vae_conv::Plane plane,
                  const CancellationToken* cancellation,
                  VideoVaeEncoderTrace* trace,
                  std::vector<std::vector<float>>* planar, std::string* error) {
    using video_vae_conv::Convolution;
    float* x = activations[0].As<float>();
    float* y = activations[1].As<float>();
    float* shortcut = activations[2].As<float>();
    Convolution last;
    const auto convolve = [&](Convolution convolution) {
      convolution.plane = plane;
      convolution.statistics = statistics.As<float2>();
      video_vae_conv::LaunchConvolution(convolution, scratch.As<float>(),
                                        stream);
      last = convolution;
    };
    // The factors for the output of the last convolution.
    const auto normalize = [&](const NormWeights& norm) -> const float* {
      video_vae_conv::LaunchNormalization(
          last, norm.weight.As<float>(), norm.bias.As<float>(),
          kH3VaeEncoderGroupNormEpsilon, factors.As<float>(), stream);
      return factors.As<float>();
    };

    convolve({.weights = &conv_in.view,
              .input = input_tile.As<float>(),
              .output = x});
    if (!Capture(trace, "conv_in", x, 128, plane, false, error)) {
      return false;
    }
    int channels = 0;
    for (std::size_t l = 0; l < levels.size(); ++l) {
      const Level& level = levels[l];
      channels = kH3VaeEncoderLevelChannels[l];
      if (IsCancelled(cancellation)) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder cancelled");
        return false;
      }
      for (const ResidualBlock& block : level.blocks) {
        convolve({.weights = &block.convolutions[0].view,
                  .input = x,
                  .factors = normalize(block.norms[0]),
                  .output = y});
        const float* normalization = normalize(block.norms[1]);
        if (block.shortcut) {
          video_vae_conv::LaunchConvolution({.weights = &block.shortcut->view,
                                             .plane = plane,
                                             .input = x,
                                             .output = shortcut},
                                            scratch.As<float>(), stream);
          std::swap(x, shortcut);
        }
        convolve({.weights = &block.convolutions[1].view,
                  .input = y,
                  .factors = normalization,
                  .output = x,
                  .accumulate = true});
      }
      if (level.downsample) {
        convolve({.weights = &level.downsample->view,
                  .time_stride = kH3VaeEncoderTemporalDownsample[l],
                  .stride = kH3VaeEncoderSpatialDownsample[l],
                  .input = x,
                  .output = y});
        plane = video_vae_conv::OutputPlane(last);
        std::swap(x, y);
      }
      if (!Capture(trace, "down." + std::to_string(l), x, channels, plane,
                   false, error)) {
        return false;
      }
    }
    const float* normalization = normalize(norm_out);
    if (!Capture(trace, "norm_out", x, channels, plane, true, error)) {
      return false;
    }
    convolve({.weights = &conv_out.view,
              .input = x,
              .factors = normalization,
              .output = y});
    if (!Capture(trace, "pre_quant", y, 48, plane, false, error)) {
      return false;
    }
    convolve({.weights = &quant.view, .input = y, .output = x});
    if (!EncCheckLaunch("tile", error) ||
        !Capture(trace, "moments", x, 48, plane, false, error)) {
      return false;
    }
    const std::size_t elements =
        static_cast<std::size_t>(plane.height) * plane.width * 48U;
    std::vector<float> host;
    if (!ReadHost(x, plane.frames * elements, &host, error)) {
      return false;
    }
    planar->resize(static_cast<std::size_t>(plane.frames));
    for (std::size_t frame = 0; frame < planar->size(); ++frame) {
      TransposeToPlanar(
          std::span<const float>(host).subspan(frame * elements, elements), 48,
          plane.height, plane.width, (*planar)[frame]);
    }
    return true;
  }

  // Encodes up to 17 frames, `gather(frame, y, x, rgb)` giving their pixels.
  // moments[latent frame] is (48, height/16, width/16).
  template<typename Gather>
  bool EncodeClip(const Gather& gather, int frames, int height, int width,
                  const CancellationToken* cancellation,
                  std::vector<std::vector<float>>* moments,
                  VideoVaeEncoderTrace* trace, VideoVaeProgress progress,
                  void* progress_opaque, VideoVaeTelemetry* telemetry,
                  std::string* error) {
    const auto plan = ResolveVideoVaeEncoderTilePlan(height, width, error);
    if (!plan) {
      return false;
    }
    const std::size_t rows = plan->vertical.starts.size();
    const std::size_t columns_count = plan->horizontal.starts.size();
    std::vector<std::vector<std::vector<float>>> tiles;  // [latent][tile]
    std::vector<float> gathered;
    int completed = 0;
    for (std::size_t tile = 0; tile < rows * columns_count; ++tile) {
      const auto begin = std::chrono::steady_clock::now();
      if (IsCancelled(cancellation)) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder cancelled");
        return false;
      }
      const int top = plan->vertical.starts[tile / columns_count];
      const int left = plan->horizontal.starts[tile % columns_count];
      const int tile_height = plan->vertical.length;
      const int tile_width = plan->horizontal.length;
      gathered.resize(static_cast<std::size_t>(frames) * tile_height *
                      tile_width * 4U);
      float* pixel = gathered.data();
      for (int frame = 0; frame < frames; ++frame) {
        for (int y = 0; y < tile_height; ++y) {
          for (int x = 0; x < tile_width; ++x, pixel += 4) {
            gather(frame, top + y, left + x, pixel);
          }
        }
      }
      const hipError_t status = hipMemcpyAsync(
          input_tile.data(), gathered.data(), gathered.size() * sizeof(float),
          hipMemcpyHostToDevice, stream);
      if (status != hipSuccess) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder tile upload failed");
        return false;
      }
      std::vector<std::vector<float>> planar;
      if (!EncSync(stream, "tile upload", error) ||
          !EncodeTile({frames, tile_height, tile_width}, cancellation,
                      tile == 0 ? trace : nullptr, &planar, error)) {
        return false;
      }
      tiles.resize(planar.size());
      for (std::size_t frame = 0; frame < planar.size(); ++frame) {
        tiles[frame].push_back(std::move(planar[frame]));
      }
      ++completed;
      if (telemetry != nullptr) {
        telemetry->tile_ms.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin)
                .count());
      }
      if (progress != nullptr) {
        progress(completed, plan->tiles, progress_opaque);
      }
    }
    for (const auto& frame : tiles) {
      if (!StitchVideoVaeEncoderTiles(*plan, frame, &moments->emplace_back(),
                                      error)) {
        return false;
      }
      if (!std::ranges::all_of(moments->back(), [](float value) {
            return std::isfinite(value);
          })) {
        if (telemetry != nullptr && telemetry->first_non_finite.empty()) {
          telemetry->first_non_finite = "moments";
        }
        EncSetError(error,
                    "MiniMax H3 VisualVAE encoder produced non-finite moments");
        return false;
      }
    }
    return true;
  }
};

VideoVaeEncoder::VideoVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoVaeEncoder::~VideoVaeEncoder() = default;
VideoVaeEncoder::VideoVaeEncoder(VideoVaeEncoder&&) noexcept = default;
VideoVaeEncoder& VideoVaeEncoder::operator=(VideoVaeEncoder&&) noexcept =
    default;

std::unique_ptr<VideoVaeEncoder> VideoVaeEncoder::Create(
    const ModelInventory& inventory, bool clips,
    const CancellationToken* cancellation, VideoVaeTelemetry* telemetry,
    std::string* error) {
  const auto begin = std::chrono::steady_clock::now();
  if (IsCancelled(cancellation)) {
    EncSetError(error, "MiniMax H3 VisualVAE encoder creation cancelled");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->clips = clips;
  impl->cancellation = cancellation;
  if (!impl->Load(error)) {
    return nullptr;
  }
  if (telemetry != nullptr) {
    telemetry->load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    telemetry->weight_bytes = impl->weight_bytes;
    telemetry->persistent_bytes = impl->PersistentBytes();
  }
  return std::unique_ptr<VideoVaeEncoder>(new VideoVaeEncoder(std::move(impl)));
}

bool VideoVaeEncoder::EncodeMoments(const VisualPixels& pixels,
                                    const CancellationToken* cancellation,
                                    std::vector<float>* moments,
                                    std::string* error) {
  const auto [rgb24, frames, height, width] = pixels;
  const int latent_frames = VisualLatentFrames(frames);
  if (moments == nullptr || impl_ == nullptr || latent_frames == 0 ||
      (frames != 1 && !impl_->clips) || height <= 0 || width <= 0 ||
      rgb24.size() != static_cast<std::size_t>(frames) * height * width * 3U) {
    EncSetError(error, "invalid MiniMax H3 VisualVAE encoder request");
    return false;
  }
  std::array<std::array<float, 256>, 3> normalized;
  for (std::size_t channel = 0; channel < normalized.size(); ++channel) {
    for (std::size_t value = 0; value < 256U; ++value) {
      normalized[channel][value] =
          (static_cast<float>(value) / 255.0F - kH3VaePixelMean[channel]) /
          kH3VaePixelStd[channel];
    }
  }
  std::vector<std::vector<float>> planes;
  for (int start = 0; start < frames; start += kH3VaeEncoderClipFrames) {
    // The last frame repeats to fill its clip.
    const auto gather = [&](int frame, int y, int x, float* out) {
      const std::size_t source =
          ((static_cast<std::size_t>(std::min(start + frame, frames - 1)) *
                height +
            y) *
               width +
           x) *
          3U;
      out[0] = normalized[0][rgb24[source]];
      out[1] = normalized[1][rgb24[source + 1U]];
      out[2] = normalized[2][rgb24[source + 2U]];
    };
    if (!impl_->EncodeClip(gather, frames == 1 ? 1 : kH3VaeEncoderClipFrames,
                           height, width, cancellation, &planes, nullptr,
                           nullptr, nullptr, nullptr, error)) {
      return false;
    }
  }
  planes.resize(static_cast<std::size_t>(latent_frames));
  const std::size_t plane = planes.front().size() / kH3VaeEncoderMomentChannels;
  moments->resize(planes.size() * planes.front().size());
  for (std::size_t frame = 0; frame < planes.size(); ++frame) {
    for (std::size_t channel = 0; channel < kH3VaeEncoderMomentChannels;
         ++channel) {
      std::copy_n(planes[frame].data() + channel * plane, plane,
                  moments->data() + (channel * planes.size() + frame) * plane);
    }
  }
  return true;
}

bool VideoVaeEncoder::EncodeKeyframeMoments(
    const float* rgb_imagenet_f32, int height, int width,
    const CancellationToken* cancellation, std::vector<float>* moments,
    VideoVaeEncoderTrace* trace, VideoVaeProgress progress,
    void* progress_opaque, VideoVaeTelemetry* telemetry, std::string* error) {
  if (moments == nullptr || impl_ == nullptr || rgb_imagenet_f32 == nullptr) {
    EncSetError(error, "invalid MiniMax H3 VisualVAE encoder request");
    return false;
  }
  if (trace != nullptr) {
    trace->stages.clear();
  }
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  const auto gather = [&](int, int y, int x, float* out) {
    const float* source =
        rgb_imagenet_f32 + static_cast<std::size_t>(y) * width + x;
    out[0] = source[0];
    out[1] = source[plane];
    out[2] = source[2U * plane];
  };
  std::vector<std::vector<float>> planes;
  if (!impl_->EncodeClip(gather, 1, height, width, cancellation, &planes, trace,
                         progress, progress_opaque, telemetry, error)) {
    return false;
  }
  *moments = std::move(planes.front());
  return true;
}

std::uint64_t VideoVaeEncoder::weight_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->weight_bytes;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
