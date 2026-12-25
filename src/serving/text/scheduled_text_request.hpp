#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>

#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/stop_sequences.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"

namespace gufo::server::detail {

inline constexpr std::size_t kNoSession =
    std::numeric_limits<std::size_t>::max();

struct OutputBudget {
  explicit OutputBudget(std::size_t byte_limit) : limit(byte_limit) {}

  [[nodiscard]] bool TryReserve(std::size_t bytes) noexcept {
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= limit && bytes <= limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        std::size_t high_water =
            max_buffered_bytes.load(std::memory_order_relaxed);
        while (high_water < updated &&
               !max_buffered_bytes.compare_exchange_weak(
                   high_water, updated, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
        return true;
      }
    }
    return false;
  }

  void Release(std::size_t bytes) noexcept {
    if (bytes > 0) {
      buffered_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    }
  }

  const std::size_t limit;
  std::atomic<std::size_t> buffered_bytes{0};
  std::atomic<std::size_t> max_buffered_bytes{0};
};

struct ScheduledRequest;

/// Prompt KV bytes reserved by requests that have not finished. The budget is
/// sampled from the runner's host claim, so queued work cannot overcommit it
/// before the prefill that actually commits those pages runs.
struct PromptBudget {
  void Release(std::size_t bytes) noexcept {
    if (bytes > 0)
      reserved_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
  }

  [[nodiscard]] bool TryReserve(std::size_t bytes, std::size_t budget,
                                std::size_t& remaining,
                                std::size_t minimum_reserved = 0) noexcept {
    std::size_t current = reserved_bytes.load(std::memory_order_relaxed);
    while (true) {
      const auto charged = std::max(current, minimum_reserved);
      remaining = charged < budget ? budget - charged : 0;
      if (bytes > remaining)
        return false;
      const std::size_t updated = current + bytes;
      if (reserved_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed))
        return true;
    }
  }

  std::atomic<std::size_t> reserved_bytes{0};
};

/// Requests holding each execution session, for `/slots`. No other mutex is
/// acquired while this table's mutex is held.
struct SessionTable {
  explicit SessionTable(std::size_t count) : requests(count) {}

  std::mutex mutex;
  std::vector<std::shared_ptr<const ScheduledRequest>> requests;
};

struct OutputPiece {
  std::string text;
  std::optional<DecodedLogprobs> logprobs;
};

struct ScheduledRequest {
  std::uint64_t id{0};
  std::string client_id{"anonymous"};
  std::vector<TextRunnerToken> prompt;
  std::shared_ptr<const TextPromptContext> prompt_context;
  RequestLora lora;
  // No images or other inputs beside the tokens.
  bool text_only{true};
  // A row with input positions stays outside its mixed group. The scheduler
  // compares every peer with the first row, so a text row must never bridge
  // an image and a different scale.
  bool separate_decode{false};
  // Set `prompt_context` first.
  void SetLora(LoraSnapshot selection) {
    text_only = !prompt_context || prompt_context->TokenizationIndependent();
    separate_decode = selection && selection->decode_group && !text_only;
    lora = RequestLora(std::move(selection), prompt_context.get());
  }
  bool DecodeCompatible(const ScheduledRequest& other) const {
    if (separate_decode || other.separate_decode)
      return separate_decode && other.separate_decode &&
             lora.Compatible(other.lora);
    return lora.DecodeCompatible(other.lora);
  }
  const TextPromptContext* CacheInputs() const {
    return lora.Inputs(prompt_context.get());
  }
  bool cache_prompt{true};
  bool cache_persist{true};
  bool cache_capture{true};
  std::size_t cache_prefix_tokens{0};
  // Tokens of the shared instructions (the leading system turns) the
  // runner may checkpoint for other conversations (#1672).
  std::size_t shared_prefix_tokens{0};
  // Align the prompt to a live frontier when admitted (#1154); the value
  // says whether a chat template trimmed reply whitespace.
  std::optional<bool> align_frontier;
  bool stop_at_eos{true};
  std::size_t requested_max_tokens{0};
  std::size_t token_limit{1};
  std::size_t prompt_state_bytes{0};
  std::shared_ptr<PromptBudget> prompt_budget;
  sampling::SamplingConfig sampling;
  TextGenerationScheduler::CancellationCheck external_cancellation;
  bool publish_token_pieces{false};
  bool publish_prompt_progress{false};
  TextGenerationScheduler::Clock::time_point request_start;
  TextGenerationScheduler::Clock::time_point stream_start_deadline;
  std::optional<TextGenerationScheduler::Clock::time_point> deadline;
  std::size_t max_output_bytes{0};
  std::size_t max_buffered_output_bytes{0};
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;

  std::atomic<bool> cancellation_requested{false};
  std::atomic<TextRequestPhase> phase{TextRequestPhase::kQueued};

  TextRunnerPool::Request runner_request;
  TextGenerationScheduler::Result result;
  std::optional<TextGenerationScheduler::Clock::time_point> previous_token;
  std::chrono::duration<double, std::milli> inter_token_total{0};
  std::size_t inter_token_samples{0};
  std::size_t last_decode_progress_tokens{0};
  double last_decode_progress_ms{0.0};
  std::optional<TextGenerationScheduler::Clock::time_point> prefill_start;
  // The scheduler's prefilled token count when it was admitted (aging).
  std::size_t prefill_mark{0};
  bool decode_due{false};
  bool decode_waits_for_capture{false};
  // When it last left the queues for its capture (AwaitCapture).
  std::chrono::steady_clock::time_point capture_start;
  bool counted_active_lora{false};
  std::optional<TextRunnerToken> preview_token;
  bool advance_pending{false};
  bool preview_stops{false};
  std::size_t generated_output_bytes{0};
  StopSequenceFilter stop_filter;
  LogprobDecoder logprob_decoder;

  std::mutex output_mutex;
  std::condition_variable output_condition;
  std::deque<OutputPiece> output_pieces;
  std::optional<TextGenerationBackend::PromptProgress> pending_progress;
  // Set at admission for streams; the consumer reports its start at most once.
  bool admitted{false};
  std::size_t buffered_output_bytes{0};
  // A stalled consumer trips backpressure on every token, so the debug line is
  // written once per request. Only the scheduler thread touches this.
  bool backpressure_logged{false};
  // Only the scheduler worker changes this, from admission through cleanup.
  bool counted_processing{false};
  // Admission waits at most once for a resident request to publish the
  // prompt prefix both share. Only the scheduler thread touches these.
  std::shared_ptr<ScheduledRequest> prefix_leader;
  std::size_t prefix_position{0};
  bool prefix_considered{false};
  std::optional<TextGenerationScheduler::Clock::time_point> prefix_wait_start;
  // Admission also waits, once and bounded, for a disk job writing a much
  // deeper prefix of the prompt (a conversation larger than the RAM budget).
  std::optional<TextGenerationScheduler::Clock::time_point>
      publication_wait_start;
  bool publication_waiting{false};
  // The publication wait ran out (`cost_bound` or `cap`): its write is not
  // worth waiting for longer, so admission does not wait for it again.
  bool publication_wait_exhausted{false};
  // A disk restore runs on the scheduler thread and stops every resident
  // request while it reads. While others run, a request whose checkpoint is
  // only on disk waits, once, until a worker has read it into the page cache.
  std::shared_ptr<const std::atomic<bool>> disk_warm;
  std::optional<TextGenerationScheduler::Clock::time_point> disk_warm_start;
  bool disk_warming{false};
  // Shared session state (#715): the reservation admission holds for this
  // request's tokens until its session claims them, and its wait for them.
  // Only the scheduler thread touches these.
  std::optional<TextRunnerPool::StateTicket> state_ticket;
  bool memory_waiting{false};
  std::optional<TextGenerationScheduler::Clock::time_point> memory_wait_start;
  // Arrived during another prompt's pass and cannot run inside it: it takes
  // images or an adapter, or a prefix that pass computes.
  bool pass_waiting{false};
  /// Set once the prompt-state charge is returned, either when the request
  /// reaches terminal or by the destructor if it never did.
  bool prompt_released{false};
  TextPendingPublication publication;
  detail::PublicationWaitEstimate::Milliseconds publication_wait_limit{};
  // The held `/slots` session while counted_processing is set. Only the
  // scheduler worker changes it.
  std::size_t session{kNoSession};
  // Copies of result counters for `/slots`, which reads them from another
  // thread while the scheduler worker updates `result`.
  std::atomic<std::size_t> live_cached_prompt_tokens{0};
  std::atomic<std::size_t> live_prefill_tokens{0};
  std::atomic<std::size_t> live_generated_tokens{0};
  std::atomic<std::size_t> live_draft_rounds{0};
  std::atomic<std::size_t> live_draft_tokens{0};
  std::atomic<std::size_t> live_draft_accepted_tokens{0};
  // Timed prefill and decode work already added to the session's counters;
  // `/slots` reads them too. Only the scheduler worker writes them.
  std::atomic<double> live_prefill_ms{0.0};
  std::atomic<double> live_decode_ms{0.0};
  // The held session's `/metrics` series, set with `session`.
  std::optional<SlotMetrics> slot_metrics;
  std::exception_ptr failure;
  bool terminal{false};

  ~ScheduledRequest() {
    // A completed stream may be discarded without ever consuming its output.
    // Return any remaining charge when the last request owner releases it.
    if (output_budget != nullptr)
      output_budget->Release(buffered_output_bytes);
    // Terminal normally returns the prompt-state charge; this covers a request
    // discarded before it ran.
    if (prompt_budget != nullptr && !prompt_released)
      prompt_budget->Release(prompt_state_bytes);
  }
};

// Which rows may share a decode pass. While every row in `queues` runs
// `first`'s selection no pass is mixed, so image and text rows share one, as
// without `mixed_decode`.
class DecodeGroups {
public:
  template<class... Queues>
  explicit DecodeGroups(const ScheduledRequest& first, const Queues&... queues)
      : one_selection_((std::ranges::all_of(queues,
                                            [&](const auto& row) {
                                              return first.lora.Compatible(
                                                  row->lora);
                                            }) &&
                        ...)) {}
  bool operator()(const auto& a, const auto& b) const {
    return one_selection_ || a->DecodeCompatible(*b);
  }
  bool SameSelection(const auto& a, const auto& b) const {
    return (*this)(a, b) && a->lora.Compatible(b->lora);
  }

private:
  bool one_selection_;
};

/// Adds one decode step's speculative counts to the request's result, to the
/// copies `/slots` reads, and to the aggregate and session counters, so all of
/// them advance while the request runs.
inline void RecordDecodeStepDrafts(ScheduledRequest& request,
                                   const TextDecodeStep& step) noexcept {
  auto& result = request.result;
  result.draft_rounds += step.draft_rounds;
  result.draft_tokens += step.draft_tokens;
  result.draft_accepted_tokens += step.draft_accepted_tokens;
  result.lookup_tokens += step.lookup_tokens;
  result.lookup_accepted_tokens += step.lookup_accepted_tokens;
  request.live_draft_rounds.store(result.draft_rounds,
                                  std::memory_order_relaxed);
  request.live_draft_tokens.store(result.draft_tokens,
                                  std::memory_order_relaxed);
  request.live_draft_accepted_tokens.store(result.draft_accepted_tokens,
                                           std::memory_order_relaxed);
  RecordDraftMetrics(step.draft_rounds, step.draft_tokens,
                     step.draft_accepted_tokens, step.lookup_tokens,
                     step.lookup_accepted_tokens);
  if (request.slot_metrics) {
    request.slot_metrics->draft_tokens.Add(step.draft_tokens);
    request.slot_metrics->draft_accepted_tokens.Add(step.draft_accepted_tokens);
  }
}

}  // namespace gufo::server::detail
