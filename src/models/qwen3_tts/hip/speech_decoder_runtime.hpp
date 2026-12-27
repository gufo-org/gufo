#ifndef GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::hip {
struct LoadCount;
}

namespace gufo::models::qwen3_tts::hip {

struct SpeechDecoderTrace {
  // Convolutional tensors use row-major [time, channels] layout. Transformer
  // output uses the same [time, channels] layout as the official
  // implementation.
  std::vector<float> quantizer_output;
  std::vector<float> pre_conv_output;
  std::vector<float> transformer_output;
  std::vector<std::vector<float>> upsample_outputs;
  std::vector<std::vector<float>> decoder_outputs;
};

struct SpeechDecoderOutput {
  std::vector<float> samples;
  std::uint32_t sample_rate{24000};
  std::size_t code_frames{0};
  double decode_milliseconds{0.0};
};

/// The Qwen3-TTS 12 Hz speech-tokenizer decoder as synthesis uses it, on the
/// GPU (SpeechDecoderHipRuntime) or for `--npu` (npu::SpeechDecoderNpuRuntime).
///
/// Codec codes are frame-major `[frames, 16]`. Each code frame produces 1,920
/// mono samples at 24 kHz.
class SpeechDecoderBackend {
public:
  virtual ~SpeechDecoderBackend() = default;
  [[nodiscard]] virtual bool Decode(std::span<const std::uint32_t> codes,
                                    std::size_t frames,
                                    SpeechDecoderOutput* output,
                                    SpeechDecoderTrace* trace = nullptr,
                                    std::string* error = nullptr) = 0;
  /// Decodes only the new suffix of a slot's growing codec sequence.
  /// begin_frame=0 starts a request; later calls must extend the identical
  /// prefix. Returns suffix audio only, as one Decode of it all would give.
  [[nodiscard]] virtual bool DecodeIncrementalSlot(
      std::size_t slot, std::span<const std::uint32_t> codes,
      std::size_t frames, std::size_t begin_frame, SpeechDecoderOutput* output,
      std::string* error = nullptr) = 0;
  /// Starts a voice-clone request and emits only audio after
  /// reference_frames. Later calls go on with DecodeIncrementalSlot and the
  /// full reference-plus-generated frame count.
  [[nodiscard]] virtual bool DecodeAfterReferenceSlot(
      std::size_t slot, std::span<const std::uint32_t> codes,
      std::size_t frames, std::size_t reference_frames,
      SpeechDecoderOutput* output, std::string* error = nullptr) = 0;
  /// With overlaps_talker(), does ahead what DecodeAfterReferenceSlot does for
  /// a reference it does not know, beside the talker's work on the prompt.
  virtual void PrepareReference(std::span<const std::uint32_t> /*codes*/) {}
  /// Ends a slot's request.
  virtual void ReleaseSlot(std::size_t slot) = 0;
  /// Frees what slots other than the first hold, once the worker goes idle.
  virtual void ReleaseExtraSlots() = 0;
  /// Whether it decodes on other hardware than the talker: every frame may as
  /// well be decoded at once, while the talker computes the next.
  [[nodiscard]] virtual bool overlaps_talker() const { return false; }
};

/// Float32 HIP implementation.
class SpeechDecoderHipRuntime : public SpeechDecoderBackend {
public:
  ~SpeechDecoderHipRuntime();

  SpeechDecoderHipRuntime(const SpeechDecoderHipRuntime&) = delete;
  SpeechDecoderHipRuntime& operator=(const SpeechDecoderHipRuntime&) = delete;
  SpeechDecoderHipRuntime(SpeechDecoderHipRuntime&&) = delete;
  SpeechDecoderHipRuntime& operator=(SpeechDecoderHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<SpeechDecoderHipRuntime> Create(
      const std::string& model_root, std::string* error = nullptr);
  /// Adds what Create() would allocate to `count`, without a device. False
  /// when the files cannot be read.
  [[nodiscard]] static bool Count(const std::string& model_root,
                                  gufo::hip::LoadCount& count);

  [[nodiscard]] bool Decode(std::span<const std::uint32_t> codes,
                            std::size_t frames, SpeechDecoderOutput* output,
                            SpeechDecoderTrace* trace = nullptr,
                            std::string* error = nullptr) override;

  /// Decode only the new suffix of a growing codec sequence, retaining causal
  /// convolution histories and attention KV. begin_frame=0 starts a request;
  /// later calls must extend the identical prefix. Returns suffix audio only.
  /// Preserves the offline decoder's 300-frame/25-frame context boundaries.
  [[nodiscard]] bool DecodeIncremental(std::span<const std::uint32_t> codes,
                                       std::size_t frames,
                                       std::size_t begin_frame,
                                       SpeechDecoderOutput* output,
                                       std::string* error = nullptr);

  /// Start a voice-clone request and emit only audio after reference_frames.
  /// Retains one exact, model-owned reference-prefix state for subsequent
  /// requests. Later streaming calls use DecodeIncremental with the full
  /// reference-plus-generated frame count.
  [[nodiscard]] bool DecodeAfterReference(std::span<const std::uint32_t> codes,
                                          std::size_t frames,
                                          std::size_t reference_frames,
                                          SpeechDecoderOutput* output,
                                          std::string* error = nullptr);

  /// Per-slot incremental decode for concurrent streaming synthesis. Slot 0
  /// aliases the primary stream history; higher slots allocate lazily.
  [[nodiscard]] bool DecodeIncrementalSlot(
      std::size_t slot, std::span<const std::uint32_t> codes,
      std::size_t frames, std::size_t begin_frame, SpeechDecoderOutput* output,
      std::string* error = nullptr) override;

  [[nodiscard]] bool DecodeAfterReferenceSlot(
      std::size_t slot, std::span<const std::uint32_t> codes,
      std::size_t frames, std::size_t reference_frames,
      SpeechDecoderOutput* output, std::string* error = nullptr) override;

  void ReleaseSlot(std::size_t slot) override;

  /// Frees lazy decoder history allocated for extra slots (slot >= 1) when
  /// the worker goes idle so steady-state device memory matches C == 1.
  void ReleaseExtraSlots() override;

private:
  struct Impl;
  explicit SpeechDecoderHipRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::hip

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_RUNTIME_HPP_
