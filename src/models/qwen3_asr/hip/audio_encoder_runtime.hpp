#ifndef GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_ENCODER_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_ENCODER_RUNTIME_HPP_

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/runtime.hpp"

namespace gufo::hip {
struct LoadCount;
}

namespace gufo::models::qwen3_asr::hip {

struct AudioEncoderOutput {
  // Float32 view of BF16 activations, row-major [tokens, 1024].
  std::vector<float> values;
  std::size_t tokens{0};
};

struct AudioEncoderTrace {
  AudioEncoderOutput frontend;
  AudioEncoderOutput layer0;
  // Row-major [tokens, 2048].
  AudioEncoderOutput final;
};

class AudioEncoderHipRuntime final : public AudioEncoder {
public:
  ~AudioEncoderHipRuntime() override;

  AudioEncoderHipRuntime(const AudioEncoderHipRuntime&) = delete;
  AudioEncoderHipRuntime& operator=(const AudioEncoderHipRuntime&) = delete;
  AudioEncoderHipRuntime(AudioEncoderHipRuntime&&) = delete;
  AudioEncoderHipRuntime& operator=(AudioEncoderHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<AudioEncoderHipRuntime> Create(
      const std::string& model_root, std::string* error = nullptr);
  /// Adds what Create() would allocate to `count`, without a device. False
  /// when the files cannot be read.
  [[nodiscard]] static bool Count(const std::string& model_root,
                                  gufo::hip::LoadCount& count);

  /// Runs chunking, the three convolutional downsamplers, conv_out, and
  /// sinusoidal position addition. This is the first captured parity boundary.
  [[nodiscard]] bool EncodeFrontend(std::span<const float> log_mel,
                                    std::size_t frames,
                                    AudioEncoderOutput* output,
                                    std::string* error = nullptr);

  /// Runs the complete 24-layer audio transformer and final 2048-wide
  /// projection, retaining the two official intermediate parity boundaries.
  [[nodiscard]] bool Encode(std::span<const float> log_mel, std::size_t frames,
                            AudioEncoderTrace* output,
                            std::string* error = nullptr);

  /// Production path. Runs the same encoder without intermediate host captures
  /// and retains the final embeddings on the GPU.
  [[nodiscard]] bool EncodeDevice(
      const LogMelFeatures& features, AudioEncoderDeviceOutput* output,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

private:
  struct Impl;
  explicit AudioEncoderHipRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_ENCODER_RUNTIME_HPP_
