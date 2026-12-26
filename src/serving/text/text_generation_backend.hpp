#ifndef GUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_
#define GUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/runtime/model/reasoning.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/runtime/sampling/text_sampling_defaults.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/logprobs.hpp"
#include "src/serving/text/model_record/cpp/model_record.hpp"
#include "src/serving/text/text_lora.hpp"

namespace gufo::server {

enum class TextGenerationErrorCode : std::uint8_t {
  kQueueFull,
  kClientQueueFull,
  kDeadlineExceeded,
  kOutputLimit,
  kOutputBackpressure,
  kSchedulerStopping,
  kToolChoiceUnsatisfied,
  kInsufficientMemory,
  kDeviceLost,
  /// The request can never fit in the shared session state (#715).
  kInsufficientMemoryPermanent,
  /// A running request was stopped to let others continue when the shared
  /// session state ran out (#715).
  kMemoryPressure,
};

/// Client-facing message for a GPU context that can no longer execute work.
inline constexpr const char* kDeviceLostMessage =
    "GPU context lost; restart required";

class TextGenerationError final : public std::runtime_error {
public:
  TextGenerationError(TextGenerationErrorCode code, const std::string& message,
                      std::optional<std::size_t> required_bytes = std::nullopt,
                      std::optional<std::size_t> remaining_bytes = std::nullopt)
      : std::runtime_error(message),
        code_(code),
        required_bytes_(required_bytes),
        remaining_bytes_(remaining_bytes) {}

  [[nodiscard]] TextGenerationErrorCode code() const noexcept { return code_; }
  [[nodiscard]] std::optional<std::size_t> required_bytes() const noexcept {
    return required_bytes_;
  }
  [[nodiscard]] std::optional<std::size_t> remaining_bytes() const noexcept {
    return remaining_bytes_;
  }
  [[nodiscard]] int http_status() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
      case TextGenerationErrorCode::kClientQueueFull:
        return 429;
      case TextGenerationErrorCode::kDeadlineExceeded:
        return 408;
      case TextGenerationErrorCode::kOutputLimit:
      case TextGenerationErrorCode::kOutputBackpressure:
      case TextGenerationErrorCode::kSchedulerStopping:
      case TextGenerationErrorCode::kInsufficientMemory:
      case TextGenerationErrorCode::kDeviceLost:
      case TextGenerationErrorCode::kMemoryPressure:
        return 503;
      case TextGenerationErrorCode::kInsufficientMemoryPermanent:
        return 507;
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return 502;
    }
    return 500;
  }
  [[nodiscard]] const char* stable_code() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
        return "queue_full";
      case TextGenerationErrorCode::kClientQueueFull:
        return "client_queue_full";
      case TextGenerationErrorCode::kDeadlineExceeded:
        return "deadline_exceeded";
      case TextGenerationErrorCode::kOutputLimit:
        return "output_limit";
      case TextGenerationErrorCode::kOutputBackpressure:
        return "output_backpressure";
      case TextGenerationErrorCode::kSchedulerStopping:
        return "scheduler_stopping";
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return "tool_choice_unsatisfied";
      case TextGenerationErrorCode::kInsufficientMemory:
        return "insufficient_memory";
      case TextGenerationErrorCode::kDeviceLost:
        return "device_lost";
      case TextGenerationErrorCode::kInsufficientMemoryPermanent:
        return "insufficient_memory_permanent";
      case TextGenerationErrorCode::kMemoryPressure:
        return "memory_pressure";
    }
    return "generation_error";
  }
  [[nodiscard]] bool retryable() const noexcept {
    return code_ != TextGenerationErrorCode::kOutputLimit &&
           code_ != TextGenerationErrorCode::kToolChoiceUnsatisfied &&
           code_ != TextGenerationErrorCode::kDeviceLost &&
           code_ != TextGenerationErrorCode::kInsufficientMemoryPermanent;
  }

private:
  TextGenerationErrorCode code_;
  std::optional<std::size_t> required_bytes_;
  std::optional<std::size_t> remaining_bytes_;
};

using ChatRequest = ext::ChatRequest;

/// Model-agnostic text generation boundary used by the HTTP transport.
///
/// Implementations retain ownership of tokenization, templates, complete
/// continuation state, and execution resources. The transport observes only
/// generated text pieces, optional token probabilities and aggregate metrics.
class TextGenerationBackend {
public:
  using CancellationCheck = std::function<bool()>;
  using TokenCallback = std::function<bool(const TokenPiece&)>;

  /// llama-server `prompt_progress`; `processed` includes cached tokens.
  struct PromptProgress {
    std::size_t total{0};
    std::size_t cache{0};
    std::size_t processed{0};
    std::int64_t time_ms{0};
  };
  using ProgressCallback = std::function<bool(const PromptProgress&)>;
  /// Called at most once, before progress or output, when a streaming request
  /// starts work or has waited in the queue for a bounded time.
  using StartCallback = std::function<bool()>;

  /// One execution session for llama-server `/slots`. Idle sessions report
  /// zero counts rather than the previous request's.
  struct SessionState {
    bool processing{false};
    bool speculative{false};
    std::uint64_t request_id{0};
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    /// Prompt tokens prefilled so far, excluding cached tokens.
    std::size_t processed_prompt_tokens{0};
    std::size_t generated_tokens{0};
    std::size_t remaining_tokens{0};
    /// Timed prefill and decode work of the current request so far, as
    /// counted by the session's `/metrics` series.
    double prefill_ms{0.0};
    double decode_ms{0.0};
    /// Speculative verification rounds and proposed and accepted draft
    /// tokens of the current request so far, as its log line reports them.
    std::size_t draft_rounds{0};
    std::size_t draft_tokens{0};
    std::size_t draft_accepted_tokens{0};
  };

  enum class FinishReason : std::uint8_t {
    kStop,
    kStopSequence,
    kLength,
    kCancelled,
  };

  using InitialOutputState = gufo::ext::InitialOutputState;
  using ReasoningMarkup = gufo::ext::ReasoningMarkup;

  /// Output that starts as content, after a reasoning block the prompt closed
  /// or with no reasoning at all.
  [[nodiscard]] static constexpr bool IsContent(InitialOutputState initial) {
    return initial == InitialOutputState::kContent ||
           initial == InitialOutputState::kContentAfterReasoning;
  }

  struct SamplingDefaults {
    /// Zero means generate until EOS or the remaining context is exhausted.
    std::size_t max_tokens{0};
    sampling::SamplingConfig sampling;
    /// Provider defaults; unset leaves unsupplied controls at `sampling`.
    std::optional<sampling::TextSamplingDefaults> provider;
    sampling::SamplingOverrides supplied{sampling::SamplingOverrides::All()};

    [[nodiscard]] sampling::SamplingConfig Resolve(
        std::optional<bool> thinking) const {
      return sampling::ResolveTextSampling(provider, thinking, sampling,
                                           supplied);
    }
  };

  struct Result {
    std::optional<ComponentCacheMetrics> component_cache;
    std::string text;
    std::vector<DecodedLogprobs> logprobs;
    std::vector<tokenization::TokenId> tokens;
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    std::size_t cache_restore_bytes{0};
    std::size_t cache_snapshot_bytes{0};
    /// Bytes admitted to background persistence; completion is logged by cache.
    std::size_t cache_disk_queued_bytes{0};
    std::size_t completion_tokens{0};
    /// Generated reasoning tokens, excluding the closing template delimiter.
    std::size_t reasoning_tokens{0};
    /// With exact incremental text: the end offset in `text` of each
    /// generated token's piece.
    std::vector<std::size_t> piece_ends;
    /// Number of speculative verification rounds actually executed.
    std::size_t draft_rounds{0};
    std::size_t draft_tokens{0};
    std::size_t draft_accepted_tokens{0};
    std::size_t lookup_tokens{0};
    std::size_t lookup_accepted_tokens{0};
    /// Hashed n-gram embedding rows gathered for this request, split by how
    /// each was served.
    std::size_t ngram_rows{0};
    std::size_t ngram_dedup_rows{0};
    std::size_t ngram_cache_hits{0};
    std::size_t ngram_disk_reads{0};
    std::size_t prefill_tokens{0};
    std::size_t prefill_chunks{0};
    std::size_t active_decode_prefill_chunks{0};
    std::size_t max_prefill_chunk_tokens{0};
    std::size_t max_consecutive_active_prefill_chunks{0};
    /// Most layer groups the host asked one of this request's passes to be
    /// split into; a runner may add a boundary where a pass would stall.
    std::size_t max_prefill_layer_groups{1};
    /// Decode rounds other sessions ran between those groups.
    std::size_t prefill_yield_rounds{0};
    std::size_t queue_depth_at_submit{0};
    std::size_t client_queue_depth_at_submit{0};
    std::size_t resident_requests_at_admission{0};
    std::size_t requested_logical_concurrency{1};
    std::size_t physical_execution_width{1};
    std::size_t max_buffered_output_bytes{0};
    double queue_ms{0.0};
    /// Part of queue_ms spent waiting for a concurrent request to publish
    /// the prompt prefix both share.
    double shared_prefix_wait_ms{0.0};
    double cache_restore_ms{0.0};
    double cache_snapshot_ms{0.0};
    double cache_disk_enqueue_ms{0.0};
    double ttft_ms{0.0};
    double mean_inter_token_ms{0.0};
    double max_inter_token_ms{0.0};
    double prefill_ms{0.0};
    double decode_ms{0.0};
    std::string client_id{"anonymous"};
    std::string execution_plan{"serial-c1"};
    std::string prefill_fallback_reason;
    std::string cache_miss_reason;
    std::size_t cache_common_prefix_tokens{0};
    std::size_t cache_checkpoint_tokens{0};
    FinishReason finish_reason{FinishReason::kStop};
    std::string stop_sequence;
    /// The token that ended a kStop response, when the runner names it.
    std::optional<tokenization::TokenId> stop_token;
    bool incremental_prefill_supported{false};
    bool cache_hit{false};
    bool cache_disk_hit{false};
    bool cancelled{false};
    /// Internal: the scheduler recorded this request's `/metrics` counters.
    bool token_metrics_recorded{false};
  };

  class GenerationRequest {
  public:
    GenerationRequest() = default;
    virtual ~GenerationRequest() = default;

    GenerationRequest(const GenerationRequest&) = delete;
    GenerationRequest& operator=(const GenerationRequest&) = delete;
    GenerationRequest(GenerationRequest&&) = delete;
    GenerationRequest& operator=(GenerationRequest&&) = delete;

    /// Streaming requests may report their start and prompt progress before
    /// any token. Backends without a queue may never report the start.
    virtual Result Wait(const TokenCallback& on_token = {},
                        const ProgressCallback& on_progress = {},
                        const StartCallback& on_start = {}) = 0;
    virtual void Cancel() noexcept = 0;
    /// Effective constrained tool format, including any schema fallback.
    /// Available before Wait and stable for this admitted request. Backends
    /// without this metadata retain the adapter's legacy format detection.
    [[nodiscard]] virtual std::optional<sampling::JsonConstraint::ToolFormat>
    ToolFormat() const {
      return std::nullopt;
    }
    /// Tool dialect identity the response parsers select markers, closers
    /// and the call parser by; stable for this admitted request. The default
    /// is the built-in identity of ToolFormat(), and none keeps the legacy
    /// detection. An identity that is neither built in nor registered
    /// recognizes no calls.
    [[nodiscard]] virtual std::optional<std::string> ToolDialectId() const {
      const auto format = ToolFormat();
      if (!format)
        return std::nullopt;
      return std::string(ext::BuiltinToolDialectId(*format));
    }
    /// The model writes Qwen tool values without framing newlines (its
    /// runner's ToolGrammarSyntax spells `<parameter=K>V</parameter>`), so
    /// the response parsers keep every byte of a value.
    [[nodiscard]] virtual bool QwenVerbatimValues() const { return false; }
    /// The model's grammar ends reasoning at the compact Qwen call header
    /// (QwenCompactCallHeader in text_model_runner.hpp).
    [[nodiscard]] virtual bool QwenCompactCallHeader() const { return false; }
    /// The grammar holds this request's tool arguments to their schemas
    /// (TextModelRunner::EnforcesToolArguments). Without one the response
    /// parsers keep a value that fits none of its declared types.
    [[nodiscard]] virtual bool EnforcesToolArguments() const { return true; }
    /// Reasoning delimiters the response parsers use for this admitted
    /// request. Backends without this metadata retain `<think>`/`</think>`.
    [[nodiscard]] virtual ReasoningMarkup ReasoningDelimiters() const {
      return {"<think>", "</think>"};
    }
  };

  TextGenerationBackend() = default;
  virtual ~TextGenerationBackend() = default;

  TextGenerationBackend(const TextGenerationBackend&) = delete;
  TextGenerationBackend& operator=(const TextGenerationBackend&) = delete;
  TextGenerationBackend(TextGenerationBackend&&) = delete;
  TextGenerationBackend& operator=(TextGenerationBackend&&) = delete;

  [[nodiscard]] virtual std::string model_id() const = 0;
  /// Every name requests may select this model by, model_id() first.
  [[nodiscard]] virtual std::vector<std::string> model_ids() const {
    return {model_id()};
  }
  [[nodiscard]] virtual bool ready() const = 0;
  /// True once a failed generation showed that the execution device can no
  /// longer run work, for example after a GPU reset. The loss is permanent.
  [[nodiscard]] virtual bool device_lost() const { return false; }
  /// Maximum tokens accepted by the loaded model under the configured context.
  /// Zero when no text model is loaded.
  [[nodiscard]] virtual std::uint32_t max_context() const { return 0; }
  /// Live execution sessions; empty when the backend has no session pool.
  [[nodiscard]] virtual std::vector<SessionState> session_states() const {
    return {};
  }

  /// Host prompt-state admission budget, when the backend accounts for it.
  struct PromptAdmissionBudget {
    std::size_t budget_bytes{0};
    std::size_t used_bytes{0};
    std::size_t available_bytes{0};
  };
  [[nodiscard]] virtual std::optional<PromptAdmissionBudget>
  prompt_admission_budget() const {
    return std::nullopt;
  }
  /// Sessions sharing their demand-mapped state (#715), when they do.
  struct SharedState {
    /// The longest prompt the shared state holds with one generated token.
    std::size_t max_prompt_tokens{0};
    std::size_t shared_bytes{0};
    /// Charged to sessions: their needs and mapped pages.
    std::size_t charged_bytes{0};
    /// Charged bytes reclaimable from idle sessions and mapped tails.
    std::size_t reclaimable_bytes{0};
    std::uint64_t waits{0};
    std::uint64_t pauses{0};
    std::uint64_t preemptions{0};
  };
  [[nodiscard]] virtual std::optional<SharedState> shared_state() const {
    return std::nullopt;
  }
  struct RequestCapabilities {
    bool images{};
    std::size_t lora_count{};
  };
  [[nodiscard]] virtual RequestCapabilities request_capabilities() const {
    return {};
  }
  /// The served model file and build revision, as llama-server's /props
  /// reports them. Empty when unknown.
  [[nodiscard]] virtual std::string model_path() const { return {}; }
  [[nodiscard]] virtual std::string build_info() const { return {}; }
  [[nodiscard]] virtual SamplingDefaults sampling_defaults() const {
    return {};
  }
  [[nodiscard]] virtual ReasoningOptions reasoning_defaults() const {
    return {};
  }
  /// The record of the served model, which the Rust routes read. This makes one
  /// from the getters above; a backend whose settings change keeps one with
  /// each version of them.
  [[nodiscard]] virtual ModelRecord served() const;
  /// The loaded tokenizer's control tokens, or null when it owns none. The
  /// parser treats a pipe-wrapped spelling as call framing only when this trie
  /// knows it; every other lookalike stays literal argument data (#383).
  [[nodiscard]] virtual InitialOutputState initial_output_state(
      const ChatRequest&) const {
    return InitialOutputState::kAuto;
  }

  virtual Result complete(std::string_view prompt, std::size_t max_tokens,
                          const sampling::SamplingConfig& sampling,
                          const CancellationCheck& is_cancelled = {},
                          const TokenCallback& on_token = {},
                          std::string_view client_id = "anonymous",
                          const std::vector<std::string>& stop_sequences = {},
                          bool cache_prompt = true, bool cache_persist = true,
                          bool cache_capture = true) = 0;

  virtual Result chat(const ChatRequest& request, std::size_t max_tokens,
                      const sampling::SamplingConfig& sampling,
                      const CancellationCheck& is_cancelled = {},
                      const TokenCallback& on_token = {}) = 0;

  Result complete(std::string_view prompt, std::size_t max_tokens,
                  float temperature, const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  const std::vector<std::string>& stop_sequences = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return complete(prompt, max_tokens, config, is_cancelled, on_token,
                    "anonymous", stop_sequences);
  }

  Result chat(const ChatRequest& request, std::size_t max_tokens,
              float temperature, const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return chat(request, max_tokens, config, is_cancelled, on_token);
  }

  /// Reserves admission before a streaming response commits successful headers.
  ///
  /// Backends with an asynchronous scheduler override this. The default
  /// request defers the existing blocking chat call until Wait().
  virtual std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false);

  virtual std::vector<LoraListing> lora_adapters() const { return {}; }
  virtual void replace_lora(std::span<const ext::TextLoraScale> entries) {
    if (!entries.empty())
      throw std::invalid_argument("lora entry 0: no registered adapters");
  }

  /// Raw prompt generation with admission reserved before SSE headers.
  virtual std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true,
      bool cache_persist = true, bool cache_capture = true,
      std::span<const ext::TextLoraScale> lora = {});

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens, float temperature,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return start_chat(request, max_tokens, config, is_cancelled, stream_output);
  }

  [[nodiscard]] virtual std::size_t count_tokens(
      std::string_view text) const = 0;

  /// Prompt tokens a chat request would use after template rendering, without
  /// generating. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::size_t> count_chat_tokens(
      const ChatRequest&) const {
    return std::nullopt;
  }

  /// The prompt text a chat request renders to through the model's chat
  /// template, before tokenization. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::string> render_chat_prompt(
      const ChatRequest&) const {
    return std::nullopt;
  }

  /// Token ids of raw text as a raw prompt tokenizes: control-token spellings
  /// become their special tokens and nothing is prepended. Empty when the
  /// backend cannot tell.
  [[nodiscard]] virtual std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view) const {
    return std::nullopt;
  }
};

inline ModelRecord TextGenerationBackend::served() const {
  const auto capabilities = request_capabilities();
  const auto defaults = sampling_defaults();
  return ModelRecord({
      .names = model_ids(),
      .path = model_path(),
      .version = build_info(),
      .context = max_context(),
      .images = capabilities.images,
      .lora_count = capabilities.lora_count,
      .max_tokens = defaults.max_tokens,
      .reasoning = reasoning_defaults(),
      .sampling = {defaults.Resolve({}), defaults.Resolve(false),
                   defaults.Resolve(true)},
  });
}

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_persist,
    bool cache_capture, std::span<const ext::TextLoraScale> lora) {
  if (!lora.empty())
    throw std::invalid_argument("lora entry 0: no registered adapters");
  (void)stream_output;
  (void)return_progress;
  if (ignore_eos)
    throw std::invalid_argument("backend does not support ignore_eos");
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              std::string prompt, std::size_t max_tokens,
                              sampling::SamplingConfig sampling,
                              CancellationCheck cancellation,
                              std::string client_id,
                              std::vector<std::string> stop_sequences,
                              bool cache_prompt, bool cache_persist,
                              bool cache_capture)
        : backend_(backend),
          prompt_(std::move(prompt)),
          max_tokens_(max_tokens),
          sampling_(sampling),
          cancellation_(std::move(cancellation)),
          client_id_(std::move(client_id)),
          stop_sequences_(std::move(stop_sequences)),
          cache_prompt_(cache_prompt),
          cache_persist_(cache_persist),
          cache_capture_(cache_capture) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel))
        throw std::logic_error("generation request was already consumed");
      return backend_.complete(
          prompt_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (cancellation_ && cancellation_());
          },
          on_token, client_id_, stop_sequences_, cache_prompt_, cache_persist_,
          cache_capture_);
    }
    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    std::string prompt_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck cancellation_;
    std::string client_id_;
    std::vector<std::string> stop_sequences_;
    bool cache_prompt_;
    bool cache_persist_;
    bool cache_capture_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };
  return std::make_shared<DeferredGenerationRequest>(
      *this, std::string(prompt), max_tokens, sampling, is_cancelled,
      std::string(client_id), stop_sequences, cache_prompt, cache_persist,
      cache_capture);
}

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_chat(const ChatRequest& request,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  const CancellationCheck& is_cancelled,
                                  bool stream_output) {
  if (!request.lora.empty())
    throw std::invalid_argument("lora entry 0: no registered adapters");
  (void)stream_output;
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              ChatRequest chat_request, std::size_t token_limit,
                              sampling::SamplingConfig sampling_config,
                              CancellationCheck external_cancellation)
        : backend_(backend),
          request_(std::move(chat_request)),
          max_tokens_(token_limit),
          sampling_(sampling_config),
          external_cancellation_(std::move(external_cancellation)) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel)) {
        throw std::logic_error("generation request was already consumed");
      }
      return backend_.chat(
          request_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (external_cancellation_ && external_cancellation_());
          },
          on_token);
    }

    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    ChatRequest request_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck external_cancellation_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };

  return std::make_shared<DeferredGenerationRequest>(*this, request, max_tokens,
                                                     sampling, is_cancelled);
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_
