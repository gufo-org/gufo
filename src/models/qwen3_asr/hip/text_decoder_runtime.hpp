#ifndef GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/hip/draft_decoder.hpp"
#include "src/models/qwen3_asr/runtime.hpp"
#include "src/models/qwen3_asr/transcription.hpp"

namespace gufo::hip {
struct LoadCount;
}

namespace gufo::models::qwen3_asr::hip {

struct TextDecoderTrace {
  // Decoder output after layer 0, row-major [prompt_tokens, 2048].
  std::vector<float> layer0;
  // BF16-rounded full-vocabulary logits for the final prompt position.
  std::vector<float> logits;
};

class TextDecoderHipRuntime final : public TextDecoder {
public:
  ~TextDecoderHipRuntime() override;

  TextDecoderHipRuntime(const TextDecoderHipRuntime&) = delete;
  TextDecoderHipRuntime& operator=(const TextDecoderHipRuntime&) = delete;
  TextDecoderHipRuntime(TextDecoderHipRuntime&&) = delete;
  TextDecoderHipRuntime& operator=(TextDecoderHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<TextDecoderHipRuntime> Create(
      const std::string& model_root, std::size_t maximum_tokens = 1024,
      std::string* error = nullptr);
  /// Adds what Create() would allocate to `count`, without a device. False
  /// when the files cannot be read.
  [[nodiscard]] static bool Count(const std::string& model_root,
                                  std::size_t maximum_tokens,
                                  gufo::hip::LoadCount& count);

  /// Embeds the prompt, replaces every audio-pad row with the supplied audio
  /// embeddings, and fills the causal KV cache.
  [[nodiscard]] bool Prefill(std::span<const std::uint32_t> prompt_ids,
                             std::span<const float> audio_embeddings,
                             std::size_t audio_tokens, TextDecoderTrace* output,
                             std::string* error = nullptr);

  /// Greedy generation. The output includes a terminal EOS token when one is
  /// produced, matching Transformers' returned generated-id suffix.
  [[nodiscard]] bool Generate(std::span<const std::uint32_t> prompt_ids,
                              std::span<const float> audio_embeddings,
                              std::size_t audio_tokens,
                              std::size_t maximum_new_tokens,
                              std::vector<std::uint32_t>* generated_ids,
                              std::string* error = nullptr);

  /// Greedy generation from device-resident float32 audio embeddings.
  [[nodiscard]] bool GenerateDevice(
      std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings_device, std::size_t audio_tokens,
      std::size_t maximum_new_tokens, std::vector<std::uint32_t>* generated_ids,
      std::string* error = nullptr,
      const std::function<bool(std::span<const std::uint32_t>)>& on_tokens = {},
      const CancellationCheck& is_cancelled = {});

  /// Prefills `slot` (`0 <= slot < kMaxBatchSlots`) from device-resident
  /// float32 audio embeddings and returns its first greedy token. Extra slots
  /// (`slot >= 1`) allocate compact KV caches lazily from the prompt length and
  /// grow on demand during decode up to `maximum_tokens`.
  [[nodiscard]] bool PrefillSlotDevice(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings_device, std::size_t audio_tokens,
      std::uint32_t* first_token, std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {});

  [[nodiscard]] bool PrefillAndVerifyPrefixDevice(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings_device, std::size_t audio_tokens,
      std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

  [[nodiscard]] bool DecodeStepBatch(
      std::span<const std::size_t> slots,
      std::span<const std::uint32_t> input_tokens,
      std::span<std::uint32_t> next_tokens, std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

  [[nodiscard]] bool ReserveDecodeSlot(std::size_t slot, std::size_t tokens,
                                       std::string* error = nullptr) override;

  [[nodiscard]] bool CanDraft() const noexcept override;

  [[nodiscard]] bool Draft(std::span<const std::size_t> slots,
                           std::span<const std::uint32_t> input_tokens,
                           std::size_t count, std::span<std::uint32_t> drafts,
                           std::span<std::size_t> lengths,
                           std::string* error = nullptr) override;

  [[nodiscard]] std::uint32_t DraftStops() const noexcept override;

  /// How the following `Draft` calls run, for tests.
  void SetDraftDispatch(const DraftDispatch& dispatch) noexcept;

  void RewindSlot(std::size_t slot, std::size_t tokens) override;

  void ReleaseExtraSlots(bool release_batched_logits = true) override;

  [[nodiscard]] std::size_t VocabSize() const noexcept override;

private:
  struct Impl;
  explicit TextDecoderHipRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_
