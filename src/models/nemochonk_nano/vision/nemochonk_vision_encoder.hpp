// NemoChonk Nano's Pixtral vision encoder and projector on the GPU, from the
// BF16 mmproj (clip.projector_type pixtral; its tensors are the official
// checkpoint's vision_encoder, pre_mm_projector_norm, patch_merger and
// vision_language_adapter, bit for bit).
//
// The graph is Mistral's vLLM fork (MistralLarge5ForConditionalGeneration,
// pixtral.py): patch_conv (14x14, no bias) and ln_pre, 30 blocks of RMSNorm,
// attention with 2D RoPE (16 heads of 128), RMSNorm and a SiLU-gated MLP, then
// pre_mm_projector_norm, the 2x2 patch merger (unfold order) and the adapter
// w_out(gelu_tanh(w_in(x))). The residual and the sums of products are FP32,
// weights and activations FP16.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk::vision {

/// Width of an output row: the text model's embedding width.
inline constexpr int kOutputWidth = 3072;

class VisionEncoder {
public:
  /// Validates the mmproj's metadata and tensors (no device work).
  static std::unique_ptr<VisionEncoder> Open(const std::string& path,
                                             std::string* error);
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// Copies the weights to the device (once; the first Encode does it too).
  void Upload();
  /// The mmproj's Gufo GGUF identity (core::GgufIdentityHex), computed once.
  [[nodiscard]] const std::string& identity() const;
  /// Device bytes of the weights.
  [[nodiscard]] std::size_t weight_bytes() const;
  /// The device memory Upload() takes, with the GPU runtime's rounding.
  [[nodiscard]] std::size_t HeapBytes() const;
  /// Bytes one Encode of `grid` allocates beside the weights and the output.
  [[nodiscard]] static std::size_t ScratchBytes(const ImageGrid& grid);

  /// Samples of an image's pixels: planar [3][h][w], as Preprocess's.
  [[nodiscard]] static std::size_t PixelFloats(const ImageGrid& grid) {
    return std::size_t{3} * static_cast<std::size_t>(grid.width()) *
           static_cast<std::size_t>(grid.height());
  }
  struct Input {
    ImageGrid grid;
    /// Device memory for grid.embeddings() rows of kOutputWidth float32, in
    /// reading order.
    float* out;
    /// Writes the pixels where the GPU reads them.
    std::function<void(std::span<float>)> fill;
  };
  /// Largest number of patches worth encoding together: larger images take as
  /// long on their own.
  static constexpr std::size_t kBatchPatches = 8192;
  /// Called about every tenth of a second of work. If one throws, so does
  /// Encode.
  struct Hooks {
    std::function<void()> check;
    /// For other work on the device, which is idle meanwhile.
    std::function<void()> yield;
  };
  /// Encodes images together, each exactly as on its own, and synchronizes
  /// `stream`.
  void Encode(std::span<const Input> images, hipStream_t stream,
              const Hooks& hooks);
  void Encode(std::span<const Input> images, hipStream_t stream) {
    Encode(images, stream, {});
  }

  struct Impl;

private:
  explicit VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk::vision
