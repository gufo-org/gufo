#ifndef GUFO_MODELS_QWEN3_TTS_HIP_TALKER_RUNTIME_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_TALKER_RUNTIME_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_tts/prompt.hpp"
#include "src/models/qwen3_tts/synthesis.hpp"

namespace gufo::hip {
struct LoadCount;
}

namespace gufo::models::qwen3_tts::hip {

struct TalkerPrefillOutput {
  std::vector<float> logits;
  std::vector<float> last_hidden;
  std::vector<float> layer0_output;
};

struct TalkerPrefillRequest {
  /// An independent KV slot (0..kMaxBatchSlots-1).
  std::size_t slot{0};
  std::span<const float> input_embeddings;
  std::size_t tokens{0};
  TalkerPrefillOutput* output{nullptr};
  /// Leading tokens that earlier calls put in the slot.
  std::size_t prefilled{0};
  bool ok{false};
  std::string error{};
};

using TalkerPromptOutput = ::gufo::models::qwen3_tts::PromptOutput;
using CustomVoicePromptOutput = TalkerPromptOutput;

struct VoiceClonePromptInput {
  std::span<const std::uint32_t> input_ids;
  std::span<const std::uint32_t> reference_ids;
  // Frame-major [reference_frames, 16].
  std::span<const std::uint32_t> reference_codes;
  std::span<const float> speaker_embedding;
  std::size_t reference_frames{0};
  std::string_view language{"auto"};
  bool icl_mode{true};
  bool dual_track{false};
  bool end_of_text{true};
};

struct TalkerGenerationOutput {
  std::vector<std::uint32_t> codes;
  std::size_t frames{0};
  std::size_t code_groups{0};
};

struct CodePredictorOutput {
  std::vector<std::uint32_t> codes;
  std::vector<float> logits;
  // Trace only: projected [talker hidden, first-code embedding] rows.
  std::vector<float> projected_input;
};

/// Native gfx1151 talker prefill used as the first exact HIP parity boundary.
/// Input embeddings must use row-major [tokens, hidden_size] layout.
/// The talker operations synthesis uses, on the GPU (TalkerHipRuntime) or
/// the NPU (npu::TalkerNpuRuntime).
class TalkerBackend {
public:
  virtual ~TalkerBackend() = default;
  [[nodiscard]] virtual bool BuildCustomVoicePrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
      std::string_view language, CustomVoicePromptOutput* output,
      std::string* error = nullptr, bool dual_track = false,
      bool end_of_text = true) = 0;
  [[nodiscard]] virtual bool BuildVoiceDesignPrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view language,
      TalkerPromptOutput* output, std::string* error = nullptr,
      bool dual_track = false, bool end_of_text = true) = 0;
  [[nodiscard]] virtual bool BuildVoiceClonePrompt(
      const VoiceClonePromptInput& input, TalkerPromptOutput* output,
      std::string* error = nullptr) = 0;
  /// Projects text token IDs into `[token_ids.size(), hidden_size]`
  /// BF16-rounded talker text embeddings for live dual-track streaming.
  [[nodiscard]] virtual bool ProjectTextTokens(
      std::span<const std::uint32_t> token_ids, std::vector<float>* embeddings,
      std::string* error = nullptr) = 0;

  static constexpr std::size_t kMaxBatchSlots = 8;

  /// How many requests it runs at a time.
  [[nodiscard]] virtual std::size_t MaxSlots() const noexcept {
    return kMaxBatchSlots;
  }
  /// Tells that a prompt comes soon, from any thread. Optional.
  virtual void Expect() {}
  [[nodiscard]] virtual std::size_t TalkerVocabSize() const noexcept = 0;
  [[nodiscard]] virtual std::size_t TalkerHiddenSize() const noexcept = 0;
  [[nodiscard]] virtual std::size_t TalkerCodeGroups() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t TalkerEosTokenId() const noexcept = 0;

  /// Prefills requests for different slots, sharing one weight pass per layer.
  /// Each gets the bits it would get alone, and `ok` or its own `error`, or
  /// neither when more of it is left: a call runs all short prompts or, when
  /// there is none, a part of a long one, and `prefilled` tells where the next
  /// call goes on. It asks `may_run` first, with the tokens of the pass; the
  /// NPU's talker counts what its programs compute instead. The slots allocate
  /// lazily from the prompt length and grow on demand during decode up to
  /// `maximum_tokens`. Returns the tokens it has run, counted so.
  virtual std::size_t PrefillSlots(
      std::span<TalkerPrefillRequest> requests,
      const std::function<bool(std::size_t)>& may_run) = 0;

  /// Frees lazy KV caches allocated for extra batch slots (1..kMaxBatchSlots-1)
  /// once the worker goes idle so steady-state device memory matches C == 1.
  virtual void ReleaseExtraSlots() = 0;

  /// Selects the next first-codebook token for one slot using its own history,
  /// sampling parameters, and RNG state.
  [[nodiscard]] virtual std::uint32_t SelectMainToken(
      std::span<const float> logits,
      std::span<const std::uint8_t> generated_first_codes, std::size_t step,
      const SamplingOptions& sampling, std::mt19937* rng) = 0;

  /// Runs the 15-step code predictor in lockstep across all active slots,
  /// sharing one weight pass per layer while keeping each slot's KV, sampling
  /// parameters, and RNG strictly independent and bit-identical to B == 1.
  [[nodiscard]] virtual bool PredictCodeFramesBatch(
      std::span<const std::size_t> slots,
      std::span<const std::span<const float>> talker_hiddens,
      std::span<const std::uint32_t> first_codes,
      std::span<const SamplingOptions> samplings,
      std::span<std::mt19937* const> rngs,
      std::vector<std::vector<std::uint32_t>>* frames_out,
      std::string* error = nullptr) = 0;

  /// Advances the 28-layer talker by one codec frame across all active slots,
  /// sharing one weight pass per layer while keeping each slot's KV cache and
  /// floating-point reduction order bit-identical to B == 1. `meanwhile`, which
  /// must not throw, runs once, beside the pass where the talker leaves the CPU
  /// free.
  [[nodiscard]] virtual bool DecodeCodeFramesBatch(
      std::span<const std::size_t> slots,
      std::span<const std::span<const std::uint32_t>> frames,
      std::span<const std::span<const float>> text_embeddings,
      std::vector<TalkerPrefillOutput>* outputs, std::string* error = nullptr,
      const std::function<void()>& meanwhile = {}) = 0;
};

class TalkerHipRuntime : public TalkerBackend {
public:
  ~TalkerHipRuntime();

  TalkerHipRuntime(const TalkerHipRuntime&) = delete;
  TalkerHipRuntime& operator=(const TalkerHipRuntime&) = delete;
  TalkerHipRuntime(TalkerHipRuntime&&) = delete;
  TalkerHipRuntime& operator=(TalkerHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<TalkerHipRuntime> Create(
      const std::string& model_root, std::size_t maximum_tokens,
      std::string* error = nullptr);
  /// Adds what Create() would allocate to `count`, without a device. False
  /// when the files cannot be read.
  [[nodiscard]] static bool Count(const std::string& model_root,
                                  std::size_t maximum_tokens,
                                  gufo::hip::LoadCount& count);

  [[nodiscard]] bool Prefill(std::span<const float> input_embeddings,
                             std::size_t tokens, TalkerPrefillOutput* output,
                             std::string* error = nullptr);

  /// Builds the official non-streaming or dual-track CustomVoice prompt
  /// embeddings.
  [[nodiscard]] bool BuildCustomVoicePrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
      std::string_view language, CustomVoicePromptOutput* output,
      std::string* error = nullptr, bool dual_track = false,
      bool end_of_text = true) override;

  /// Builds the official VoiceDesign prompt. A non-empty instruction is
  /// required by the service even though the low-level builder accepts an
  /// empty row set for exact upstream compatibility.
  [[nodiscard]] bool BuildVoiceDesignPrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view language,
      TalkerPromptOutput* output, std::string* error = nullptr,
      bool dual_track = false, bool end_of_text = true) override;

  /// Builds the Base model voice-clone prompt in full ICL or
  /// speaker-embedding-only mode.
  [[nodiscard]] bool BuildVoiceClonePrompt(
      const VoiceClonePromptInput& input, TalkerPromptOutput* output,
      std::string* error = nullptr) override;

  [[nodiscard]] bool ProjectTextTokens(std::span<const std::uint32_t> token_ids,
                                       std::vector<float>* embeddings,
                                       std::string* error = nullptr) override;

  /// Greedily expands one first-codebook token into all codec groups.
  [[nodiscard]] bool PredictCodeFrame(std::span<const float> talker_hidden,
                                      std::uint32_t first_code,
                                      std::vector<std::uint32_t>* codes,
                                      std::string* error = nullptr);

  /// Expands a frame and retains one [vocab] logit row for each sub-codebook.
  /// Optional reference codes feed the predictor a fixed history for
  /// independent parity checks; returned codes are still the predictor's own
  /// choices.
  [[nodiscard]] bool PredictCodeFrameTrace(
      std::span<const float> talker_hidden, std::uint32_t first_code,
      CodePredictorOutput* output, std::string* error = nullptr,
      std::span<const std::uint32_t> reference_codes = {});

  /// Feeds one complete codec frame back into the cached talker.
  [[nodiscard]] bool DecodeCodeFrame(std::span<const std::uint32_t> codes,
                                     std::span<const float> text_embedding,
                                     TalkerPrefillOutput* output,
                                     std::string* error = nullptr);

  [[nodiscard]] bool BuildCodeFrameEmbedding(
      std::span<const std::uint32_t> codes,
      std::span<const float> text_embedding, std::vector<float>* embedding,
      std::string* error = nullptr);

  [[nodiscard]] bool GenerateGreedy(const TalkerPromptOutput& prompt,
                                    std::size_t maximum_new_tokens,
                                    TalkerGenerationOutput* output,
                                    std::string* error = nullptr);

  /// Generates with the checkpoint's native top-k sampling policy by default.
  [[nodiscard]] bool Generate(const TalkerPromptOutput& prompt,
                              std::size_t maximum_new_tokens,
                              const SamplingOptions& sampling,
                              TalkerGenerationOutput* output,
                              std::string* error = nullptr);

  /// Generates while checking for cancellation before prefill and every codec
  /// frame. A cancelled generation fails without returning partial codes.
  [[nodiscard]] bool Generate(
      const TalkerPromptOutput& prompt, std::size_t maximum_new_tokens,
      const SamplingOptions& sampling, const CancellationCheck& is_cancelled,
      TalkerGenerationOutput* output, std::string* error = nullptr,
      const std::function<bool(const TalkerGenerationOutput&)>& on_codes = {});

  [[nodiscard]] std::size_t TalkerVocabSize() const noexcept override;
  [[nodiscard]] std::size_t TalkerHiddenSize() const noexcept override;
  [[nodiscard]] std::size_t TalkerCodeGroups() const noexcept override;
  [[nodiscard]] std::uint32_t TalkerEosTokenId() const noexcept override;

  std::size_t PrefillSlots(
      std::span<TalkerPrefillRequest> requests,
      const std::function<bool(std::size_t)>& may_run) override;
  void ReleaseExtraSlots() override;
  [[nodiscard]] std::uint32_t SelectMainToken(
      std::span<const float> logits,
      std::span<const std::uint8_t> generated_first_codes, std::size_t step,
      const SamplingOptions& sampling, std::mt19937* rng) override;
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
      std::vector<TalkerPrefillOutput>* outputs, std::string* error = nullptr,
      const std::function<void()>& meanwhile = {}) override;

private:
  struct Impl;
  explicit TalkerHipRuntime(std::unique_ptr<Impl> impl);

  /// Shared body of the two frame predictors. `collect_logits` retains the
  /// per-sub-codebook logit rows, which only the trace entry point needs.
  [[nodiscard]] bool PredictFrame(
      std::span<const float> talker_hidden, std::uint32_t first_code,
      CodePredictorOutput* output, bool collect_logits, std::string* error,
      std::span<const std::uint32_t> reference_codes = {});

  std::size_t PrefillRequests(std::span<TalkerPrefillRequest> requests,
                              bool capture_layer0, bool reuse_prompts,
                              std::size_t part_rows,
                              const std::function<bool(std::size_t)>& may_run);
  [[nodiscard]] bool PrefillOne(TalkerPrefillRequest request,
                                bool capture_layer0, bool reuse_prompts,
                                std::string* error);

  [[nodiscard]] bool BuildConditionedPrompt(
      std::span<const std::uint32_t> input_ids,
      std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
      std::string_view language, bool include_speaker, bool dual_track,
      bool end_of_text, TalkerPromptOutput* output, std::string* error);

  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::hip

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_TALKER_RUNTIME_HPP_
