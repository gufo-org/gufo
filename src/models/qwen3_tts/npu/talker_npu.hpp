#ifndef GUFO_MODELS_QWEN3_TTS_NPU_TALKER_NPU_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_TALKER_NPU_HPP_

// The Qwen3-TTS talker and code predictor for `serve tts --npu`, with the
// GPU off. The talker's layers run on the XDNA NPU, one dispatch for the
// prompts of several requests (gufo::npu::Qwen3Prefill) and one for the next
// frame of all of them (Qwen3Decoder); the predictor and what comes before and
// after the layers run on the CPU. A request's codes do not depend on the
// others it runs with.

#include <cstddef>
#include <memory>
#include <string>

#include "src/models/qwen3_tts/hip/talker_runtime.hpp"

namespace gufo::models::qwen3_tts::npu {

class TalkerNpuRuntime : public hip::TalkerBackend {
public:
  ~TalkerNpuRuntime() override;
  TalkerNpuRuntime(const TalkerNpuRuntime&) = delete;
  TalkerNpuRuntime& operator=(const TalkerNpuRuntime&) = delete;

  /// Loads and quantizes the talker of `model_root` onto the NPU, with KV
  /// capacity for `maximum_tokens` positions. Null with `error` set when the
  /// NPU, its designs or the weights are unavailable.
  [[nodiscard]] static std::unique_ptr<TalkerNpuRuntime> Create(
      const std::string& model_root, std::size_t maximum_tokens,
      std::string* error = nullptr);

  [[nodiscard]] bool BuildCustomVoicePrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
      std::string_view language, hip::CustomVoicePromptOutput* output,
      std::string* error = nullptr, bool dual_track = false,
      bool end_of_text = true) override;
  [[nodiscard]] bool BuildVoiceDesignPrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view language,
      hip::TalkerPromptOutput* output, std::string* error = nullptr,
      bool dual_track = false, bool end_of_text = true) override;
  [[nodiscard]] bool BuildVoiceClonePrompt(
      const hip::VoiceClonePromptInput& input, hip::TalkerPromptOutput* output,
      std::string* error = nullptr) override;
  [[nodiscard]] bool ProjectTextTokens(std::span<const std::uint32_t> token_ids,
                                       std::vector<float>* embeddings,
                                       std::string* error = nullptr) override;
  [[nodiscard]] std::size_t MaxSlots() const noexcept override;
  void Expect() override;
  [[nodiscard]] std::size_t TalkerVocabSize() const noexcept override;
  [[nodiscard]] std::size_t TalkerHiddenSize() const noexcept override;
  [[nodiscard]] std::size_t TalkerCodeGroups() const noexcept override;
  [[nodiscard]] std::uint32_t TalkerEosTokenId() const noexcept override;
  std::size_t PrefillSlots(
      std::span<hip::TalkerPrefillRequest> requests,
      const std::function<bool(std::size_t)>& may_run) override;
  void ReleaseExtraSlots() override;
  [[nodiscard]] std::uint32_t SelectMainToken(
      std::span<const float> logits,
      std::span<const std::uint8_t> generated_first_codes, std::size_t step,
      const SamplingOptions& sampling, std::mt19937* rng) override;
  /// `talker_hiddens` are the outputs' last_hidden, here already projected
  /// into the predictor.
  [[nodiscard]] bool PredictCodeFramesBatch(
      std::span<const std::size_t> slots,
      std::span<const std::span<const float>> talker_hiddens,
      std::span<const std::uint32_t> first_codes,
      std::span<const SamplingOptions> samplings,
      std::span<std::mt19937* const> rngs,
      std::vector<std::vector<std::uint32_t>>* frames_out,
      std::string* error = nullptr) override;
  [[nodiscard]] bool DecodeCodeFramesBatch(
      std::span<const std::size_t> slots,
      std::span<const std::span<const std::uint32_t>> frames,
      std::span<const std::span<const float>> text_embeddings,
      std::vector<hip::TalkerPrefillOutput>* outputs,
      std::string* error = nullptr,
      const std::function<void()>& meanwhile = {}) override;

  struct Impl;

private:
  explicit TalkerNpuRuntime(std::unique_ptr<Impl> impl);
  bool BuildConditionedPrompt(std::span<const std::uint32_t> input_ids,
                              std::span<const std::uint32_t> instruction_ids,
                              std::string_view speaker,
                              std::string_view language, bool include_speaker,
                              bool dual_track, bool end_of_text,
                              hip::TalkerPromptOutput* output,
                              std::string* error);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_TALKER_NPU_HPP_
