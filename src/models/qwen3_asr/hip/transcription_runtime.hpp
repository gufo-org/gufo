#ifndef GUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/models/qwen3_asr/hip/draft_decoder.hpp"
#include "src/models/qwen3_asr/transcription.hpp"

namespace gufo::models::qwen3_asr::hip {

/// End-to-end native HIP transcription for Qwen3-ASR-1.7B.
class TranscriptionHipRuntime {
public:
  static constexpr std::size_t kMaxLiveSessions = 16U;

  ~TranscriptionHipRuntime();

  TranscriptionHipRuntime(const TranscriptionHipRuntime&) = delete;
  TranscriptionHipRuntime& operator=(const TranscriptionHipRuntime&) = delete;
  TranscriptionHipRuntime(TranscriptionHipRuntime&&) = delete;
  TranscriptionHipRuntime& operator=(TranscriptionHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<TranscriptionHipRuntime> Create(
      const std::string& model_root, std::size_t maximum_context_tokens = 1024,
      std::string* error = nullptr, bool use_npu = false);

  [[nodiscard]] bool Transcribe(const TranscriptionRequest& request,
                                const CancellationCheck& is_cancelled,
                                TranscriptionResult* result,
                                std::string* error = nullptr);

  [[nodiscard]] bool SupportsLiveTranscription() const noexcept;

  [[nodiscard]] std::unique_ptr<ext::LiveTranscription> CreateLiveTranscription(
      const ext::LiveTranscriptionOptions& options,
      std::string* error = nullptr);

  /// Largest decode batch size executed by the GPU worker on this runtime.
  [[nodiscard]] std::size_t PeakDecodeBatchSize() const noexcept;

  /// How often drafting stopped because the GPU held back workgroups, and how
  /// often it gave up, on this runtime.
  [[nodiscard]] std::size_t DraftStops() const noexcept;
  [[nodiscard]] std::size_t DraftFailures() const noexcept;

  /// How the following requests draft, for tests. Only while none runs.
  void SetDraftDispatch(const DraftDispatch& dispatch) noexcept;

private:
  struct Impl;
  explicit TranscriptionHipRuntime(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_
