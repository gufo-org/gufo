#ifndef GUFO_SERVER_INFERENCE_BACKEND_HPP_
#define GUFO_SERVER_INFERENCE_BACKEND_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"

namespace gufo::server {

struct TpServePair;

using TextSpeculativeBackend = ext::TextSpeculativeBackend;
using TextDFlashDraftPolicy = ext::TextDFlashDraftPolicy;
using TextSpeculativeConfig = ext::TextSpeculativeConfig;
using TextDiskCacheConfig = ext::TextDiskCacheConfig;

namespace speculative {
using ext::ParseTextDFlashDraftPolicy;
using ext::TextDFlashDraftPolicyName;
[[nodiscard]] inline ext::TextDFlashDraftPolicy ParseDFlashDraftPolicy(
    std::string_view value) {
  return ext::ParseTextDFlashDraftPolicy(value);
}
[[nodiscard]] inline std::string_view DFlashDraftPolicyName(
    ext::TextDFlashDraftPolicy policy) {
  return ext::TextDFlashDraftPolicyName(policy);
}
}  // namespace speculative

/// Generated tokens with reasoning text, excluding the delimiters. Text output
/// has none. Reasoning the prompt opened ends at `close`, after any repeated
/// `open`; an automatic output counts only a block it opens itself, after blank
/// text. An unclosed block counts to the end.
[[nodiscard]] std::size_t CountReasoningTokens(
    std::string_view text, std::span<const std::size_t> ends,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning);
[[nodiscard]] std::size_t CountReasoningTokens(
    std::span<const tokenization::TokenId> tokens,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning,
    const std::function<std::string(tokenization::TokenId)>& decode);

/// Whether a request that names no drafter decodes with DFlash2, when the
/// runner offers it: it samples, or its prompt opens reasoning. Greedy text
/// output keeps the server's drafter. The choice reads only the request, so
/// a seeded request still reproduces, and greedy output never depends on it.
[[nodiscard]] bool DefaultsToDflash2(
    bool samples, TextGenerationBackend::InitialOutputState initial) noexcept;

/// Thread-safe HTTP inference facade over shared immutable GPU model resources
/// and a bounded pool of request-owned executor sessions.
class InferenceBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  using TextGenerationBackend::start_chat;

  InferenceBackend();
  ~InferenceBackend() override;

  InferenceBackend(const InferenceBackend&) = delete;
  InferenceBackend& operator=(const InferenceBackend&) = delete;
  InferenceBackend(InferenceBackend&&) = delete;
  InferenceBackend& operator=(InferenceBackend&&) = delete;

  /// Completes `options` for the selected text provider before its runner is
  /// created (command-line settings that depend on the provider); false, with
  /// `error` set, rejects the load.
  /// `reader` is null for a model directory.
  using PrepareRunnerOptions = std::function<bool(
      const ext::TextProvider& provider, const core::GgufReader* reader,
      ext::TextRunnerOptions* options, std::string* error)>;

  /// Receives each load stage as it starts: the fraction of the load that
  /// precedes the stage (0 to 1) and a short description. Called on the
  /// loading thread.
  using LoadProgress =
      std::function<void(double progress, std::string_view message)>;

  /// Loads weights from a GGUF file, or a model directory a provider's `probe`
  /// claims. Returns false and sets *error on failure.
  /// `enable_yarn` opts Flash-Next into YaRN, required for (and only accepted
  /// with) a `max_context` above its native context; each session scales only
  /// past the native context. `prepare_runner_options` runs after the
  /// provider is selected. `on_progress`, when set, receives the stages.
  bool load(const std::string& model_path, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            const std::string& vision_model_path = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            bool enable_yarn = false,
            const PrepareRunnerOptions& prepare_runner_options = {},
            const LoadProgress& on_progress = {});

  /// Installs a previously prepared runner with request-owned sessions.
  bool load(std::shared_ptr<ext::TextModelRunner> runner, std::string* error,
            std::size_t session_count = 1,
            TextSchedulerPolicy scheduler_policy = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const ext::TextLoraOptions& lora = {});

  /// Makes this backend a rank of a paired TP=2 pair (`PairTpRanks`). Call
  /// before `load`: the model loads its share of the weights through the
  /// provider's TP runner factory, and `load` then finishes the pairing
  /// (handshake, cache components and budget). Rank 0 serves; rank 1 runs
  /// `run_tp_worker` instead.
  void set_tp_pair(std::shared_ptr<TpServePair> pair);
  /// Rank 1: executes rank 0's model calls until rank 0 says goodbye (true)
  /// or the control channel closes or fails (false, with `error` set).
  [[nodiscard]] bool run_tp_worker(std::string* error);
  /// Rank 0, stopping gracefully once it served its last request: releases
  /// the model and its cache (which finishes the cache's disk writes), sends
  /// rank 1 the bulk notices still queued and closes that connection, then
  /// tells rank 1, which exits cleanly instead of as for a lost peer. The
  /// backend serves nothing afterwards.
  void end_tp_pair() noexcept;
  /// Rank 1: makes `run_tp_worker` return, from any thread (not a signal
  /// handler): it closes the control channel and aborts the collectives of a
  /// model call that may be waiting in an exchange.
  void stop_tp_worker() noexcept;
  /// Rank 1, stopping: finishes its peer store's disk writes that rank 0's
  /// disk entries refer to, which a restart restores, within the pair's
  /// timeout. True if none are pending. `peer_ended`: rank 0 said goodbye,
  /// so its last bulk notices are read first.
  bool finish_tp_store(bool peer_ended = false);
  /// Rank 0: why the pair broke (rank 1 or the link was lost), or empty. Once
  /// it did, every later request fails and the server is not ready.
  [[nodiscard]] std::string tp_failure() const;

  std::vector<LoraListing> lora_adapters() const override;
  void replace_lora(std::span<const ext::TextLoraScale>) override;

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const override;
  [[nodiscard]] std::vector<std::string> model_ids() const override;
  [[nodiscard]] bool ready() const override;
  [[nodiscard]] bool device_lost() const override;
  [[nodiscard]] RequestCapabilities request_capabilities() const override;
  [[nodiscard]] std::string model_path() const override;
  [[nodiscard]] std::string build_info() const override;
  [[nodiscard]] SamplingDefaults sampling_defaults() const override;
  [[nodiscard]] std::uint32_t max_context() const override;
  [[nodiscard]] std::vector<SessionState> session_states() const override;
  [[nodiscard]] std::optional<SharedState> shared_state() const override;
  [[nodiscard]] std::optional<PromptAdmissionBudget> prompt_admission_budget()
      const override;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override;
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override;
  /// The first name is primary; the rest are additional served names.
  void set_model_ids(std::vector<std::string> model_ids);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  void set_reasoning_defaults(const ReasoningOptions& reasoning);

  /// Plain text completion (no chat framing).
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling,
                  const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true, bool cache_persist = true,
                  bool cache_capture = true) override;

  /// Framed chat conversation; returns the assistant reply.
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) override;

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      bool stream_output = false) override;

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true,
      bool cache_persist = true, bool cache_capture = true,
      std::span<const ext::TextLoraScale> lora = {}) override;

  Result chat(const std::vector<tokenization::ChatMessage>& messages,
              std::size_t max_tokens, const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {});

  /// Token count of raw text (no generation).
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override;

  /// Prompt tokens of a chat request as generation would prepare them.
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override;

  /// Prompt text of a chat request as generation would render it.
  [[nodiscard]] std::optional<std::string> render_chat_prompt(
      const ChatRequest& request) const override;

  /// Token ids of raw text, as complete() tokenizes a prompt.
  [[nodiscard]] std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_INFERENCE_BACKEND_HPP_
