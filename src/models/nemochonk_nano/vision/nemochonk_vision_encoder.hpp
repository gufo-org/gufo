// NemoChonk Nano's Pixtral vision encoder and projector on the GPU, from the
// BF16 mmproj (clip.projector_type pixtral; its tensors are the official
// checkpoint's vision_encoder, pre_mm_projector_norm, patch_merger and
// vision_language_adapter, bit for bit).
//
// The graph is Mistral's vLLM fork (MistralLarge5ForConditionalGeneration,
// pixtral.py) in BF16: patch_conv (14x14, no bias) and ln_pre, 30 blocks of
// RMSNorm, attention with 2D RoPE (16 heads of 128), RMSNorm and a SiLU-gated
// MLP, then pre_mm_projector_norm, the 2x2 patch merger (unfold order) and the
// adapter w_out(gelu_tanh(w_in(x))). Every tensor the reference holds in BF16
// is rounded to BF16 here as well; products accumulate in FP32.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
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
  /// Device bytes one Encode of `grid` allocates beside the weights.
  [[nodiscard]] static std::size_t ScratchBytes(const ImageGrid& grid);

  /// Encodes `pixels` (Preprocess's planar [3][h][w] float32 for `grid`) on
  /// `stream` into `out` (device, grid.embeddings() rows of kOutputWidth
  /// float32 holding BF16 values), in reading order. Synchronizes `stream`.
  void Encode(std::span<const float> pixels, const ImageGrid& grid, float* out,
              hipStream_t stream);

  struct Impl;

private:
  explicit VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk::vision
