#ifndef GUFO_MODELS_QWEN3_TTS_NPU_ENCODERS_CPU_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_ENCODERS_CPU_HPP_

// What the Base model reads from a reference recording, on CPU threads with
// AVX-512 BF16: its codec codes (2.5 G multiply-accumulates per second of
// audio) and its speaker embedding (0.5 G). They come before the first token
// of a request with a new voice, so they take half of the CPUs for that long.
// Weights and the products' inputs are BF16, and results are rounded to BF16
// where the GPU path rounds them.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::qwen3_tts::npu {

/// Whether the CPU has AVX-512 BF16.
[[nodiscard]] bool CpuEncodersSupported();

/// The values of a checkpoint tensor, by its name after `encoder.` or
/// `speaker_encoder.`, rounded to BF16.
using EncoderTensors =
    std::function<std::vector<float>(const std::string& tensor)>;

class CpuSpeechEncoder {
public:
  static constexpr int kGroups = 16, kHeads = 8, kHeadDim = 64;
  struct Transformer {
    int window;
    float norm_eps, rope_theta;
  };
  /// `codebooks`: per group [256][2048].
  CpuSpeechEncoder(const EncoderTensors& tensor, const Transformer& transformer,
                   std::vector<std::vector<float>> codebooks);
  ~CpuSpeechEncoder();
  /// The codes [frames][16] of mono samples at 24 kHz.
  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::span<const float> samples);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

class CpuSpeakerEncoder {
public:
  static constexpr int kMels = 128;
  explicit CpuSpeakerEncoder(const EncoderTensors& tensor);
  ~CpuSpeakerEncoder();
  /// The embedding of log-mel frames [frames][kMels].
  [[nodiscard]] std::vector<float> Encode(std::span<const float> mel);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_ENCODERS_CPU_HPP_
