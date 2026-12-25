#ifndef GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_
#define GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/platform/os/pages.hpp"
#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server {

enum class TextRequestPhase : std::uint8_t {
  kQueued,
  kAdmitted,
  kPrefilling,
  kDecodeReady,
  kDecoding,
  kTerminal,
};

inline constexpr std::size_t kDefaultMaxOutputBytes =
    static_cast<std::size_t>(1024) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytes =
    static_cast<std::size_t>(64) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytesTotal =
    static_cast<std::size_t>(256) * 1024;

struct TextSchedulerPolicy {
  /// Internal cadence; idle monitoring performs no work during inference.
  std::chrono::milliseconds device_probe_interval{std::chrono::seconds(5)};
  /// For `awake_time` after its last work, an idle scheduler probes a device
  /// that sleeps deeply this often instead, so that a follow-up finds it
  /// awake. Zero does not.
  std::chrono::milliseconds awake_interval{platform::DeviceSleepsDeeply() ? 150
                                                                          : 0};
  std::chrono::milliseconds awake_time{std::chrono::minutes(10)};
  /// Internal bound after which a still-queued stream reports its start, so
  /// transports can keep the connection alive while it waits.
  std::chrono::milliseconds stream_start_delay{std::chrono::seconds(5)};
  std::size_t max_pending_requests{16};
  std::size_t max_pending_requests_per_client{4};
  std::size_t max_output_bytes_per_request{kDefaultMaxOutputBytes};
  std::size_t max_buffered_output_bytes_per_request{
      kDefaultMaxBufferedOutputBytes};
  std::size_t max_buffered_output_bytes_total{
      kDefaultMaxBufferedOutputBytesTotal};
  std::chrono::milliseconds request_timeout{0};
  /// A scheduler that has work but starts no work unit and completes no
  /// pending capture for this long is reported as a lost device. Zero
  /// disables it.
  std::chrono::milliseconds stall_timeout{0};
  bool log_progress{false};
  /// Internal prompt granularity of the scheduling policy
  /// (sched::kPrefillUnitTokens); tests shrink it to keep prompts small.
  std::size_t prefill_unit_tokens{sched::kPrefillUnitTokens};
  /// How often an idle scheduler lets the pool return memory only running
  /// work holds (TextRunnerPool::Idle): a /proc/meminfo read when nothing is
  /// held.
  std::chrono::milliseconds idle_interval{std::chrono::seconds(1)};
  /// A restore that would stop running decoders longer than this, and longer
  /// than `restore_beside_rounds` of their decode rounds, copies beside them
  /// instead (RunBesideDecoders). Shorter ones run inline: a worker hands them
  /// back only after the current decode round, so a restore shorter than a
  /// round would wait longer for it than it stops the decoders. A 224 MB
  /// DeepSeek restore beside its decode rounds raised that request's TTFT
  /// from 0.10 to 0.15 s and shortened no pause.
  std::chrono::microseconds restore_beside_decoders_after{
      std::chrono::milliseconds(10)};
  double restore_beside_rounds{1.0};
  /// How long after requests last ran side by side another arrival counts as
  /// likely (sched::WorkQueues::arrival_likely). Until then a lone prompt
  /// takes the runner's widest passes, as with one session: on Inkling 2 and
  /// NemoChonk Nano, bounding them costs up to 9% of a long prompt's speed.
  std::chrono::milliseconds overlap_memory{std::chrono::minutes(1)};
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

#endif  // GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_
