#ifndef GUFO_MODELS_QWEN3_ASR_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_ASR_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/transcription.hpp"

namespace gufo::models::qwen3_asr {

struct AudioEncoderDeviceOutput {
  // Float32 [tokens, 2048] where the text decoder of the same backend reads
  // it. The pointer remains valid until the next call on this runtime, unless
  // it is into `host`.
  const float* values{nullptr};
  std::size_t tokens{0};
  std::vector<float> host{};
};

/// The audio encoder as TranscriptionHipRuntime's worker runs it, on the GPU
/// (hip::AudioEncoderHipRuntime) or the NPU (npu::Runtime).
class AudioEncoder {
public:
  virtual ~AudioEncoder() = default;

  /// Tells that something to encode comes soon, from any thread. Optional.
  virtual void Expect() {}
  /// Does the part of the encoding that needs no device, on any thread, while
  /// the worker is busy with others. `ahead`: these are not urgent and should
  /// not slow down what runs. Optional.
  virtual void Prepare(LogMelFeatures* /*features*/, bool /*ahead*/) {}
  /// Encodes the log-mel features.
  [[nodiscard]] virtual bool EncodeDevice(
      const LogMelFeatures& features, AudioEncoderDeviceOutput* output,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) = 0;
};

/// The text decoder as TranscriptionHipRuntime's worker runs it: greedy
/// decoding of several sequences, each in a slot with a KV cache.
class TextDecoder {
public:
  static constexpr std::size_t kMaxBatchSlots = 8, kMaxRows = 16;

  struct PrefixVerifyResult {
    /// Leading draft tokens verified as bit-exact greedy matches on the new
    /// audio embeddings.
    std::size_t accepted{0U};
    /// Exact greedy token immediately following the verified prefix (may be a
    /// stop token).
    std::uint32_t next_token{0U};
    /// The smallest lead among these tokens over the logit of the runner-up.
    float lead{0.0F};
    /// Whether these tokens stand; else the rows of a decode step, which round
    /// otherwise, check them.
    bool settled{false};
  };

  virtual ~TextDecoder() = default;

  /// How many slots there are, up to kMaxBatchSlots.
  [[nodiscard]] virtual std::size_t SlotCount() const noexcept {
    return kMaxBatchSlots;
  }

  /// How many rows a decode step takes, up to kMaxRows: one for each slot, and
  /// drafts.
  [[nodiscard]] virtual std::size_t RowsPerStep() const noexcept {
    return kMaxBatchSlots;
  }

  /// Single-pass exact greedy verification of `draft_ids` after `prompt_ids`
  /// into `slot`. Rewinds `slot`'s KV position to `prompt_ids.size() +
  /// result->accepted` so subsequent `DecodeStepBatch` calls continue from
  /// `result->next_token`.
  [[nodiscard]] virtual bool PrefillAndVerifyPrefixDevice(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings_device, std::size_t audio_tokens,
      std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
      std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) = 0;

  /// The arguments of one PrefillAndVerifyPrefixDevice.
  struct PrefillRequest {
    std::size_t slot{0U};
    std::span<const std::uint32_t> prompt_ids;
    const float* audio_embeddings_device{nullptr};
    std::size_t audio_tokens{0U};
    std::span<const std::uint32_t> draft_ids;
    PrefixVerifyResult result{};
    std::string error{};
    bool ok{false};
  };

  /// How many of the first requests PrefillTogether should take at once, given
  /// their prompt and draft tokens.
  [[nodiscard]] virtual std::size_t PrefillsTogether(
      std::span<const std::size_t> /*tokens*/) const noexcept {
    return 1U;
  }

  /// PrefillAndVerifyPrefixDevice for requests of different slots, each with
  /// the results it has alone.
  virtual void PrefillTogether(std::span<PrefillRequest> requests,
                               const CancellationCheck& is_cancelled) {
    for (PrefillRequest& request : requests) {
      request.ok = PrefillAndVerifyPrefixDevice(
          request.slot, request.prompt_ids, request.audio_embeddings_device,
          request.audio_tokens, request.draft_ids, &request.result,
          &request.error, is_cancelled);
    }
  }

  /// Runs `slots.size()` rows (`1..RowsPerStep()`), one token each, in a
  /// single shared pass over the decoder and lm_head weights and returns the
  /// greedy token after each. Adjacent rows of one slot are its next tokens in
  /// order, so drafts can follow a slot's token: every row gets the bits it
  /// would get in a step of its own.
  [[nodiscard]] virtual bool DecodeStepBatch(
      std::span<const std::size_t> slots,
      std::span<const std::uint32_t> input_tokens,
      std::span<std::uint32_t> next_tokens, std::string* error = nullptr,
      const CancellationCheck& is_cancelled = {}) = 0;

  /// Grows `slot`'s KV cache, when needed, to hold its next `tokens` decode
  /// tokens. `DecodeStepBatch` would grow it too, but there a failed allocation
  /// fails every slot of the step; calling this first fails only `slot`.
  [[nodiscard]] virtual bool ReserveDecodeSlot(
      std::size_t slot, std::size_t tokens, std::string* error = nullptr) = 0;

  /// Whether `Draft` has weights to draft with.
  [[nodiscard]] virtual bool CanDraft() const noexcept = 0;

  /// Guesses up to `count` tokens after `input_tokens`, the next token of each
  /// of `slots`, for `DecodeStepBatch` to check; `drafts` receives those of
  /// `slots[i]` from `i * count` on, `lengths` how many are worth checking. The
  /// slots keep their positions and need room for `count` tokens.
  [[nodiscard]] virtual bool Draft(std::span<const std::size_t> slots,
                                   std::span<const std::uint32_t> input_tokens,
                                   std::size_t count,
                                   std::span<std::uint32_t> drafts,
                                   std::span<std::size_t> lengths,
                                   std::string* error = nullptr) = 0;

  /// How often the last `Draft` stopped because the device held back work.
  [[nodiscard]] virtual std::uint32_t DraftStops() const noexcept { return 0U; }

  /// Forgets the last `tokens` tokens of `slot`: the drafts that did not hold.
  virtual void RewindSlot(std::size_t slot, std::size_t tokens) = 0;

  /// Frees the KV caches of extra batch slots (`slot >= 1`), and optionally the
  /// batched logits buffer once the worker goes idle, so steady-state device
  /// memory matches C == 1. Passing `release_batched_logits = false` keeps the
  /// small batched logits scratch across live-session pushes to avoid per-step
  /// reallocations while a live stream is active.
  virtual void ReleaseExtraSlots(bool /*release_batched_logits*/ = true) {}

  [[nodiscard]] virtual std::size_t VocabSize() const noexcept = 0;
};

}  // namespace gufo::models::qwen3_asr

#endif  // GUFO_MODELS_QWEN3_ASR_RUNTIME_HPP_
