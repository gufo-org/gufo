#ifndef GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/transcription.hpp"

namespace gufo::models::qwen3_asr::hip {

/// On-the-fly GPU weight quantization mode for the Qwen3-ASR text decoder.
enum class TextDecodeQuantMode : std::uint8_t {
  kBf16 = 0,  ///< Exact BF16 safetensors weights (default).
  kQ8_0 = 1,  ///< Split-scale Q8_0 across all decoder layers and lm_head.
  kQ4Q8 = 2,  ///< Split-scale Q4_1 decoder layers with Q8_0 lm_head.
  kQ4_1 = 3,  ///< Split-scale Q4_1 across all decoder layers and lm_head.
};

struct TextDecoderTrace {
  // Decoder output after layer 0, row-major [prompt_tokens, 2048].
  std::vector<float> layer0;
  // BF16-rounded full-vocabulary logits for the final prompt position.
  std::vector<float> logits;
};

class TextDecoderHipRuntime {
public:
  static constexpr std::size_t kMaxBatchSlots = 8;

  struct PrefixVerifyResult {
    /// Leading draft tokens verified as bit-exact greedy matches on the new
    /// audio embeddings.
    std::size_t accepted{0U};
    /// Exact greedy token immediately following the verified prefix (may be a
    /// stop token).
    std::uint32_t next_token{0U};
  };

  ~TextDecoderHipRuntime();

  TextDecoderHipRuntime(const TextDecoderHipRuntime&) = delete;
  TextDecoderHipRuntime& operator=(const TextDecoderHipRuntime&) = delete;
  TextDecoderHipRuntime(TextDecoderHipRuntime&&) = delete;
  TextDecoderHipRuntime& operator=(TextDecoderHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<TextDecoderHipRuntime> Create(
      const std::string& model_root, std::size_t maximum_tokens = 1024,
      std::string* error = nullptr,
      TextDecodeQuantMode quant_mode = TextDecodeQuantMode::kBf16);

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

  /// Single-pass exact greedy verification of `draft_ids` after `prompt_ids`
  /// into `slot`. Rewinds `slot`'s KV position to `prompt_ids.size() +
  /// result->accepted` so subsequent `DecodeStepBatch` calls continue from
  /// `result->next_token`.
  [[nodiscard]] bool PrefillAndVerifyPrefixDevice(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings_device, std::size_t audio_tokens,
      std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
      std::string* error = nullptr, const CancellationCheck& is_cancelled = {});

  /// Advances `slots.size()` active decode slots (`1..kMaxBatchSlots`) by one
  /// greedy token in a single shared pass over the decoder and lm_head weights.
  /// Single-slot decode on slot 0 executes the captured HIP decode graph.
  [[nodiscard]] bool DecodeStepBatch(
      std::span<const std::size_t> slots,
      std::span<const std::uint32_t> input_tokens,
      std::span<std::uint32_t> next_tokens, std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {});

  /// Grows `slot`'s KV cache, when needed, to hold its next decode token.
  /// `DecodeStepBatch` would grow it too, but there a failed allocation fails
  /// every slot of the step; calling this first fails only `slot`.
  [[nodiscard]] bool ReserveDecodeSlot(std::size_t slot,
                                       std::string* error = nullptr);

  /// Frees the KV caches of extra batch slots (`slot >= 1`), and optionally the
  /// batched logits buffer once the worker goes idle, so steady-state device
  /// memory matches C == 1. Passing `release_batched_logits = false` keeps the
  /// small batched logits scratch across live-session pushes to avoid per-step
  /// reallocations while a live stream is active.
  void ReleaseExtraSlots(bool release_batched_logits = true);

  [[nodiscard]] std::size_t VocabSize() const noexcept;

private:
  struct Impl;
  explicit TextDecoderHipRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_TEXT_DECODER_RUNTIME_HPP_
