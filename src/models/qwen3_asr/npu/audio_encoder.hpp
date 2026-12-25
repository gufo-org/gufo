#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "gufo/ext/experimental/npu.hpp"

namespace gufo::models::qwen3_asr::npu {

// The audio encoder's transformer layers and output projections on the NPU, in
// one dispatch (families/qwen/npu/kernels/qwen3aud).
class AudioEncoderLayers {
public:
  static constexpr int kLayers = 24, kHidden = 1024, kFfn = 4096,
                       kOutput = 2048;

  // BF16 weights as stored, [outputs][inputs] row-major.
  struct Norm {
    const std::uint16_t *weight, *bias;
  };
  struct Linear {
    const std::uint16_t *weight, *bias;
  };
  struct Layer {
    Norm attention_norm, ffn_norm;
    Linear q, k, v, out, fc1, fc2;
  };

  AudioEncoderLayers();
  ~AudioEncoderLayers();
  AudioEncoderLayers(AudioEncoderLayers&&) noexcept;
  AudioEncoderLayers& operator=(AudioEncoderLayers&&) noexcept;

  static AudioEncoderLayers Open(gufo::npu::Device& device,
                                 const std::filesystem::path& dir);
  int max_rows() const noexcept;
  void SetLayer(int layer, const Layer& weights);
  void SetProjections(const Norm& norm, const Linear& first,
                      const Linear& second);

  // Row r of the input, a sum of two addends of kHidden BF16 values that the
  // caller writes before Run.
  std::uint16_t* Addend(int row, int which);
  // Encodes the first `rows` rows; `out` gets [rows][kOutput].
  void Run(int rows, float* out);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::npu
