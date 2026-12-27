#ifndef GUFO_MODELS_QWEN3_ASR_NPU_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_NPU_RUNTIME_HPP_

// Qwen3-ASR on the XDNA NPU (`--npu`), with the GPU off. The audio encoder's
// convolutions run on the CPU (AudioFront), its layers on the NPU
// (AudioEncoderLayers), as do prompts, several at a time
// (gufo::npu::Qwen3Prefill), and tokens (gufo::npu::Qwen3Decoder). The CPU
// drafts the tokens beside these (Drafts).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "src/models/qwen3_asr/runtime.hpp"

namespace gufo::models::qwen3_asr::npu {

class Runtime final : public AudioEncoder, public TextDecoder {
public:
  ~Runtime() override;
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  /// Loads the checkpoint's weights onto the NPU. Throws on failure.
  [[nodiscard]] static std::unique_ptr<Runtime> Create(
      const std::string& model_root, std::size_t maximum_context_tokens);

  void Expect() override;
  void Prepare(LogMelFeatures* features, bool ahead) override;
  [[nodiscard]] bool EncodeDevice(
      const LogMelFeatures& features, AudioEncoderDeviceOutput* output,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

  [[nodiscard]] std::size_t SlotCount() const noexcept override;
  [[nodiscard]] std::size_t RowsPerStep() const noexcept override;

  [[nodiscard]] bool PrefillAndVerifyPrefixDevice(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings, std::size_t audio_tokens,
      std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

  [[nodiscard]] std::size_t PrefillsTogether(
      std::span<const std::size_t> tokens) const noexcept override;
  void PrefillTogether(std::span<PrefillRequest> requests,
                       const CancellationCheck& is_cancelled) override;

  [[nodiscard]] bool DecodeStepBatch(
      std::span<const std::size_t> slots,
      std::span<const std::uint32_t> input_tokens,
      std::span<std::uint32_t> next_tokens, std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) override;

  [[nodiscard]] bool ReserveDecodeSlot(std::size_t slot, std::size_t tokens,
                                       std::string* error = nullptr) override;

  [[nodiscard]] bool CanDraft() const noexcept override { return true; }

  [[nodiscard]] bool Draft(std::span<const std::size_t> slots,
                           std::span<const std::uint32_t> input_tokens,
                           std::size_t count, std::span<std::uint32_t> drafts,
                           std::span<std::size_t> lengths,
                           std::string* error = nullptr) override;

  void RewindSlot(std::size_t slot, std::size_t tokens) override;

  [[nodiscard]] std::size_t VocabSize() const noexcept override;

  /// The longest prompt that needs one dispatch.
  [[nodiscard]] std::size_t PromptRows() const noexcept;

  struct Impl;

private:
  Runtime();
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::npu

#endif  // GUFO_MODELS_QWEN3_ASR_NPU_RUNTIME_HPP_
