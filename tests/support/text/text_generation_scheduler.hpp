#ifndef GUFO_TESTS_SUPPORT_TEXT_TEXT_GENERATION_SCHEDULER_HPP_
#define GUFO_TESTS_SUPPORT_TEXT_TEXT_GENERATION_SCHEDULER_HPP_

// TEST-ONLY, never linked into the product: the C++ interface that the
// scheduler's cases were written on. Requests take the product's way
// (src/serving/text/backend); this class only builds their lanes from tokens
// and turns their ends into C++ results. Do not call it from product code.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/text/model/cpp/scheduler_policy.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "tests/support/text/text_generation_backend.hpp"

namespace gufo::server {

enum class TextRequestPhase : std::uint8_t {
  kQueued,
  kAdmitted,
  kPrefilling,
  kDecodeReady,
  kDecoding,
  kTerminal,
};

/// Single-owner scheduler for opaque text-model runner states.
///
/// Submitters never execute model code. One scheduler thread owns admission,
/// runner leases, prefill/decode work units, cancellation, and reclamation.
class TextGenerationScheduler {
public:
  using Clock = std::chrono::steady_clock;
  using Result = TextGenerationBackend::Result;
  using CancellationCheck = TextGenerationBackend::CancellationCheck;
  using TokenCallback = TextGenerationBackend::TokenCallback;
  using ProgressCallback = TextGenerationBackend::ProgressCallback;
  using StartCallback = TextGenerationBackend::StartCallback;
  using SessionState = TextGenerationBackend::SessionState;

  struct RequestMetadata {
    std::string client_id{"anonymous"};
    std::optional<Clock::time_point> deadline;
    Clock::time_point request_start{Clock::now()};
    std::shared_ptr<const TextPromptContext> prompt_context;
    LoraSnapshot lora{};
    bool cache_prompt{true};
    /// False keeps this request's checkpoints out of the disk cache.
    bool cache_persist{true};
    /// False reuses existing prefixes without capturing checkpoints or
    /// retaining a live frontier.
    bool cache_capture{true};
    std::size_t cache_prefix_tokens{0};
    /// Ends the prefix new prompts are expected to repeat
    /// (TextPreparedPrompt::shared_prefix_tokens), or 0.
    std::size_t shared_prefix_tokens{0};
    bool stop_at_eos{true};
    std::vector<std::string> stop_sequences;
    bool return_progress{false};
    /// A chat template rendered the prompt, trimming whitespace from the
    /// edges of message content.
    bool chat_template{false};
    /// What the rendered chat left open, which `--trace` records for the
    /// output parser; absent for raw completions.
    std::optional<TextGenerationBackend::InitialOutputState>
        initial_output_state;
  };

  class Request {
  public:
    Request();
    ~Request();

    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) noexcept;
    Request& operator=(Request&&) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] std::uint64_t id() const noexcept;
    [[nodiscard]] TextRequestPhase phase() const noexcept;

    /// Consumes queued output pieces on the calling thread and waits for the
    /// scheduler-owned request to become terminal. Streaming requests report
    /// only the latest prompt progress, always before their first piece.
    /// Their start is reported once at admission, or after
    /// `stream_start_delay` in the queue, before progress and pieces.
    Result Wait(const TokenCallback& on_token = {},
                const ProgressCallback& on_progress = {},
                const StartCallback& on_start = {});
    void Cancel() noexcept;

  private:
    friend class TextGenerationScheduler;
#ifdef GUFO_CACHE_TESTING
    // The fixture pauses the scheduler before observing its capture future.
    friend bool SnapshotPendingForTesting(const Request& request);
#endif
    struct Impl;

    explicit Request(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  explicit TextGenerationScheduler(std::shared_ptr<TextRunnerPool> runner_pool,
                                   TextSchedulerPolicy scheduler_policy = {});
  ~TextGenerationScheduler();

  TextGenerationScheduler(const TextGenerationScheduler&) = delete;
  TextGenerationScheduler& operator=(const TextGenerationScheduler&) = delete;
  TextGenerationScheduler(TextGenerationScheduler&&) = delete;
  TextGenerationScheduler& operator=(TextGenerationScheduler&&) = delete;

  [[nodiscard]] const TextModelRunner& runner() const noexcept;
  [[nodiscard]] std::size_t capacity() const noexcept;
  /// Set once a failed work unit finds the runner's device unusable; later
  /// submissions and failures report TextGenerationErrorCode::kDeviceLost.
  [[nodiscard]] bool device_lost() const noexcept;
  /// One entry per session; admitted requests hold one until terminal.
  [[nodiscard]] std::vector<SessionState> SessionStates() const;
  [[nodiscard]] std::size_t buffered_output_bytes() const noexcept;
  [[nodiscard]] std::size_t max_buffered_output_bytes() const noexcept;

  struct PromptAdmissionBudget {
    std::size_t budget_bytes{0};
    std::size_t used_bytes{0};
    std::size_t available_bytes{0};
  };
  /// Null when the runner does not publish prompt-state admission inputs.
  [[nodiscard]] std::optional<PromptAdmissionBudget>
  PromptAdmissionBudgetSnapshot() const;
  /// Null unless sessions share their demand-mapped state (#715).
  [[nodiscard]] std::optional<TextGenerationBackend::SharedState>
  SharedStateSnapshot() const;

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens,
                               const sampling::SamplingConfig& sampling,
                               const CancellationCheck& is_cancelled = {},
                               bool publish_token_pieces = false);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens,
                               const sampling::SamplingConfig& sampling,
                               const CancellationCheck& is_cancelled,
                               bool publish_token_pieces,
                               RequestMetadata metadata);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens, float temperature,
                               const CancellationCheck& is_cancelled = {},
                               bool publish_token_pieces = false);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens, float temperature,
                               const CancellationCheck& is_cancelled,
                               bool publish_token_pieces,
                               RequestMetadata metadata);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

using TextRequestMetadata = TextGenerationScheduler::RequestMetadata;

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_TEXT_TEXT_GENERATION_SCHEDULER_HPP_
