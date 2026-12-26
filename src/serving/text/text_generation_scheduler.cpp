#include "src/serving/text/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/text_scheduler.h"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"
#include "src/serving/text/stop_sequences.hpp"

namespace gufo::server {
namespace {

using detail::SchedulerHost;
using detail::SchedulerLane;
using Clock = TextGenerationScheduler::Clock;
using Result = TextGenerationScheduler::Result;

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it. Captured on the
/// submitting thread before the scheduler takes the prompt over.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
  /// The end offset of each piece delivered to the consumer, which the
  /// output parser read one at a time.
  std::vector<std::size_t> piece_ends;
};

const char* InitialOutputStateName(
    TextGenerationBackend::InitialOutputState state) {
  using State = TextGenerationBackend::InitialOutputState;
  switch (state) {
    case State::kAuto:
      return "auto";
    case State::kReasoning:
      return "reasoning";
    case State::kContent:
      return "content";
    case State::kContentAfterReasoning:
      return "content_after_reasoning";
  }
  return "auto";
}

// The shortest decimal that round-trips the float, so a configured 0.7 reads
// 0.7 rather than its widened 0.699999988.
double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

GenerationTrace StartGenerationTrace(
    const SchedulerLane& request, std::uint64_t id, std::size_t token_limit,
    const TextModelRunner& runner,
    std::optional<TextGenerationBackend::InitialOutputState> initial) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = id;
  trace.record["max_tokens"] = token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(request.sampling.temperature);
  sampling["top_k"] = request.sampling.top_k;
  sampling["top_p"] = TraceFloat(request.sampling.top_p);
  sampling["min_p"] = TraceFloat(request.sampling.min_p);
  sampling["seed"] = request.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(request.sampling.repeat_penalty);
  sampling["repeat_last_n"] = request.sampling.repeat_last_n;
  sampling["frequency_penalty"] =
      TraceFloat(request.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(request.sampling.presence_penalty);
  sampling["constrained"] = request.sampling.constraint != nullptr;
  trace.record["sampling"] = std::move(sampling);
  // What the output parser reads the generated text with.
  trace.record["tool_dialect"] = runner.ToolDialectId();
  const auto reasoning = runner.ReasoningDelimiters();
  json::Value markup = json::Value::object();
  markup["open"] = Trace::Text(reasoning.open);
  markup["close"] = Trace::Text(reasoning.close);
  trace.record["reasoning"] = std::move(markup);
  if (initial)
    trace.record["initial_output_state"] = InitialOutputStateName(*initial);
  return trace;
}

const char* FinishName(const TextGenerationScheduler::Result& result) {
  if (result.cancelled) {
    return "cancelled";
  }
  switch (result.finish_reason) {
    case TextGenerationBackend::FinishReason::kStop:
      return "stop";
    case TextGenerationBackend::FinishReason::kStopSequence:
      return "stop_sequence";
    case TextGenerationBackend::FinishReason::kLength:
      return "length";
    case TextGenerationBackend::FinishReason::kCancelled:
      return "cancelled";
  }
  return "stop";
}

void WriteGenerationTrace(GenerationTrace trace,
                          const TextGenerationScheduler::Result& result,
                          const std::exception_ptr& failure) {
  auto& record = trace.record;
  if (result.component_cache)
    record["component_cache"] = ComponentCacheJson(*result.component_cache);
  record["prompt_tokens"] = result.prompt_tokens;
  record["cache"] = result.cache_disk_hit ? "disk"
                    : result.cache_hit    ? "memory"
                                          : "miss";
  record["cached_tokens"] = result.cached_prompt_tokens;
  if (!result.cache_hit && !result.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = result.cache_miss_reason;
    record["common_prefix_tokens"] = result.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = result.tokens.size();
  record["finish"] = FinishName(result);
  if (result.stop_token)
    record["stop_token"] = static_cast<std::uint64_t>(*result.stop_token);
  if (!result.stop_sequence.empty()) {
    record["stop_sequence"] = Trace::Text(result.stop_sequence);
  }
  if (failure != nullptr) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Trace::Text(result.text);
  // Piece boundaries as delivered, else as generated (byte offsets into the
  // raw output, before malformed UTF-8 is replaced).
  json::Value pieces = json::Value::array();
  for (const auto end :
       trace.piece_ends.empty() ? result.piece_ends : trace.piece_ends)
    pieces.push_back(end);
  record["pieces"] = std::move(pieces);
  Trace::Write(record);
}

std::size_t ResidentKiB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream value(line.substr(6));
      std::size_t kib = 0;
      if (value >> kib)
        return kib;
    }
  }
  return 0;
}

// The first constrained request would otherwise build the vocabulary inside
// its queue time (about 30 ms for Flash-Next's 248,320 tokens).
void PrepareStructuredOutput(const TextModelRunner& runner) {
  const auto resident = ResidentKiB();
  const auto started = std::chrono::steady_clock::now();
  const auto tokens = runner.PrepareConstraintVocabulary();
  if (tokens == 0)
    return;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - started;
  std::ostringstream line;
  line << "event=structured_output_prepared vocabulary_tokens=" << tokens
       << " prepare_ms=" << std::fixed << std::setprecision(1)
       << elapsed.count() << " rss_delta_kib="
       << static_cast<long long>(ResidentKiB()) -
              static_cast<long long>(resident)
       << ' ' << Logger::MemoryStatus();
  Logger::Info("loader", line.str());
}

/// The runner's scheduling profile, which every text runner declares.
GufoSchedulerProfile SchedulingProfile(
    const std::shared_ptr<TextRunnerPool>& pool,
    const TextSchedulerPolicy& scheduler_policy) {
  if (pool == nullptr) {
    throw std::invalid_argument(
        "text generation scheduler runner pool must not be null");
  }
  const auto profile = pool->runner().Descriptor().scheduling;
  if (scheduler_policy.prefill_unit_tokens == 0)
    throw std::invalid_argument("prefill unit must be at least one token");
  if (profile.pass_tokens == 0)
    throw std::invalid_argument(
        "text runner declares no scheduling profile "
        "(TextRunnerDescriptor::scheduling)");
  if (profile.max_layer_groups == 0 || profile.max_yield_decode_width == 0)
    throw std::invalid_argument("invalid text scheduling profile");
  return {.unit_tokens = scheduler_policy.prefill_unit_tokens,
          .pass_tokens = profile.pass_tokens,
          .max_layer_groups = profile.max_layer_groups,
          .max_yield_decode_width = profile.max_yield_decode_width,
          .shared_pass_tokens = profile.shared_pass_tokens};
}

GufoSchedulerMetrics SchedulerMetrics() {
  const auto& metrics = Metrics();
  return {
      .device_lost = metrics.device_lost.cell(),
      .prompt_tokens = metrics.prompt_tokens.cell(),
      .generated_tokens = metrics.gen_tokens.cell(),
      .draft_rounds = metrics.draft_rounds.cell(),
      .draft_tokens = metrics.draft_tokens.cell(),
      .draft_accepted_tokens = metrics.draft_accepted_tokens.cell(),
      .lookup_tokens = metrics.lookup_tokens.cell(),
      .lookup_accepted_tokens = metrics.lookup_accepted_tokens.cell(),
      .requests_processing = metrics.requests_processing.cell(),
      .requests_deferred = metrics.requests_deferred.cell(),
      .queue_seconds = metrics.queue_seconds.cell(),
      .first_token_seconds = metrics.first_token_seconds.cell(),
      .inter_token_seconds = metrics.inter_token_seconds.cell(),
      .logical_prompt_tokens = metrics.logical_prompt_tokens.cell(),
      .prefix_cache_queries = metrics.prefix_cache_queries.cell(),
      .prefix_cache_hits = metrics.prefix_cache_hits.cell(),
      .request_preemptions = metrics.request_preemptions.cell(),
  };
}

template<class Duration>
std::uint64_t Milliseconds(Duration duration) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(duration).count());
}

/// Nanoseconds from `now` until `time`; no limit without one.
std::int64_t Until(Clock::time_point now,
                   std::optional<Clock::time_point> time) {
  return time ? std::chrono::nanoseconds(*time - now).count()
              : GUFO_SCHEDULER_NEVER;
}

GufoSchedulerBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string String(GufoSchedulerBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

/// The result of an ended request, whose lane is the consumer's now.
Result ToResult(const GufoSchedulerEvent& event, SchedulerLane& lane,
                std::size_t capacity) {
  const auto& numbers = event.numbers;
  Result result;
  result.component_cache = std::move(lane.component_cache);
  result.text = String(event.text);
  result.logprobs.assign(std::make_move_iterator(lane.logprobs.begin()),
                         std::make_move_iterator(lane.logprobs.end()));
  result.tokens.assign(event.tokens, event.tokens + event.token_count);
  result.piece_ends.assign(event.piece_ends,
                           event.piece_ends + event.piece_end_count);
  result.prompt_tokens = numbers.prompt_tokens;
  result.cached_prompt_tokens = numbers.cached_prompt_tokens;
  result.cache_restore_bytes = numbers.cache_restore_bytes;
  result.cache_snapshot_bytes = numbers.cache_snapshot_bytes;
  result.cache_disk_queued_bytes = numbers.cache_disk_queued_bytes;
  result.completion_tokens = numbers.completion_tokens;
  result.draft_rounds = numbers.draft_rounds;
  result.draft_tokens = numbers.draft_tokens;
  result.draft_accepted_tokens = numbers.draft_accepted_tokens;
  result.lookup_tokens = numbers.lookup_tokens;
  result.lookup_accepted_tokens = numbers.lookup_accepted_tokens;
  result.ngram_rows = numbers.ngram_rows;
  result.ngram_dedup_rows = numbers.ngram_dedup_rows;
  result.ngram_cache_hits = numbers.ngram_cache_hits;
  result.ngram_disk_reads = numbers.ngram_disk_reads;
  result.prefill_tokens = numbers.prefill_tokens;
  result.prefill_chunks = numbers.prefill_chunks;
  result.active_decode_prefill_chunks = numbers.active_decode_prefill_chunks;
  result.max_prefill_chunk_tokens = numbers.max_prefill_chunk_tokens;
  result.max_consecutive_active_prefill_chunks =
      numbers.max_consecutive_active_prefill_chunks;
  result.max_prefill_layer_groups = numbers.max_prefill_layer_groups;
  result.prefill_yield_rounds = numbers.prefill_yield_rounds;
  result.queue_depth_at_submit = numbers.queue_depth_at_submit;
  result.client_queue_depth_at_submit = numbers.client_queue_depth_at_submit;
  result.resident_requests_at_admission =
      numbers.resident_requests_at_admission;
  result.requested_logical_concurrency = capacity;
  result.physical_execution_width = numbers.physical_execution_width;
  result.max_buffered_output_bytes = numbers.max_buffered_output_bytes;
  result.queue_ms = numbers.queue_ms;
  result.shared_prefix_wait_ms = numbers.shared_prefix_wait_ms;
  result.cache_restore_ms = numbers.cache_restore_ms;
  result.cache_snapshot_ms = numbers.cache_snapshot_ms;
  result.cache_disk_enqueue_ms = numbers.cache_disk_enqueue_ms;
  result.ttft_ms = numbers.ttft_ms;
  result.mean_inter_token_ms = numbers.mean_inter_token_ms;
  result.max_inter_token_ms = numbers.max_inter_token_ms;
  result.prefill_ms = numbers.prefill_ms;
  result.decode_ms = numbers.decode_ms;
  result.client_id = std::move(lane.client_id);
  if (numbers.batched_width != 0)
    result.execution_plan = "batched-w" + std::to_string(numbers.batched_width);
  else
    result.execution_plan = capacity == 1 ? "serial-c1" : "serial-fallback";
  if (numbers.prefill_unsplit)
    result.prefill_fallback_reason = "incremental_prefill_unavailable";
  result.cache_miss_reason = std::move(lane.cache_miss_reason);
  result.cache_common_prefix_tokens = numbers.cache_common_prefix_tokens;
  result.cache_checkpoint_tokens = numbers.cache_checkpoint_tokens;
  result.finish_reason =
      static_cast<TextGenerationBackend::FinishReason>(numbers.finish_reason);
  result.stop_sequence = String(event.stop_sequence);
  if (numbers.has_stop_token)
    result.stop_token = numbers.stop_token;
  result.incremental_prefill_supported = lane.incremental_prefill;
  result.cache_hit = numbers.cache_hit;
  result.cache_disk_hit = numbers.cache_disk_hit;
  result.cancelled = numbers.cancelled;
  result.token_metrics_recorded = true;
  return result;
}

[[noreturn]] void ThrowRefusal(const GufoSchedulerRefusal& refusal,
                               const GufoSchedulerSubmit& submit) {
  using Code = TextGenerationErrorCode;
  switch (refusal.kind) {
    case GUFO_SCHEDULER_REFUSED_STOPPING:
      throw TextGenerationError(Code::kSchedulerStopping,
                                "text generation scheduler is stopping");
    case GUFO_SCHEDULER_REFUSED_DEVICE_LOST:
      throw TextGenerationError(Code::kDeviceLost, kDeviceLostMessage);
    case GUFO_SCHEDULER_REFUSED_QUEUE_FULL:
      throw TextGenerationError(Code::kQueueFull,
                                "text generation pending queue is full");
    case GUFO_SCHEDULER_REFUSED_CLIENT_QUEUE_FULL:
      throw TextGenerationError(Code::kClientQueueFull,
                                "text generation client pending queue is full");
    case GUFO_SCHEDULER_REFUSED_HOST_MEMORY:
      throw TextGenerationError(
          Code::kInsufficientMemory,
          "the host is " + std::to_string(submit.host_shortfall_bytes) +
              " bytes short of its memory reserve; retry once "
              "other processes free memory",
          submit.host_shortfall_bytes, 0);
    case GUFO_SCHEDULER_REFUSED_PROMPT_MEMORY:
      throw TextGenerationError(
          Code::kInsufficientMemory,
          "prompt state requires " + std::to_string(submit.prompt_state_bytes) +
              " host bytes but only " +
              std::to_string(refusal.remaining_bytes) + " remain",
          submit.prompt_state_bytes, refusal.remaining_bytes);
    case GUFO_SCHEDULER_REFUSED_INTERNAL:
      break;
  }
  throw std::runtime_error("text generation scheduler failed internally");
}

}  // namespace

struct TextGenerationScheduler::Request::Impl {
  struct Free {
    void operator()(GufoSchedulerRequest* request) const noexcept {
      gufo_scheduler_request_free(request);
    }
  };

  std::uint64_t id{0};
  // The pool's; a request may outlive it.
  std::size_t capacity{0};
  // Freed with `request`.
  SchedulerLane* lane{nullptr};
  std::unique_ptr<GufoSchedulerRequest, Free> request;
  bool publish_token_pieces{false};
  bool waited{false};
  /// Present only while `--trace` is armed; touched only by the consumer.
  std::optional<GenerationTrace> trace;
};

struct TextGenerationScheduler::Impl {
  Impl(std::shared_ptr<TextRunnerPool> model_runner_pool,
       TextSchedulerPolicy model_scheduler_policy)
      : runner_pool(std::move(model_runner_pool)),
        scheduler_policy(model_scheduler_policy),
        profile(SchedulingProfile(runner_pool, scheduler_policy)),
        host(runner_pool) {
    if (scheduler_policy.max_pending_requests_per_client >
            scheduler_policy.max_pending_requests ||
        scheduler_policy.max_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_total == 0 ||
        scheduler_policy.request_timeout.count() < 0 ||
        scheduler_policy.stall_timeout.count() < 0) {
      throw std::invalid_argument("invalid text scheduler limits");
    }
    PrepareStructuredOutput(runner_pool->runner());
    Start();
  }

  void Start() {
    const std::size_t capacity = runner_pool->capacity();
    const auto capabilities = runner_pool->runner().Descriptor().capabilities;
    incremental_text_is_exact = capabilities.incremental_text_is_exact;
    multi_token_decode = capabilities.multi_token_decode;
    const auto table = host.Table();
    const auto metrics = SchedulerMetrics();
    std::vector<GufoSchedulerSlotMetrics> slots;
    std::vector<GufoSchedulerPlan> plans;
    for (const auto& slot : Metrics().Slots(capacity)) {
      slots.push_back({
          .prompt_tokens = slot.prompt_tokens.cell(),
          .prefill_seconds = slot.prefill_seconds.cell(),
          .generated_tokens = slot.generated_tokens.cell(),
          .decode_seconds = slot.decode_seconds.cell(),
          .draft_tokens = slot.draft_tokens.cell(),
          .draft_accepted_tokens = slot.draft_accepted_tokens.cell(),
      });
      const auto plan = runner_pool->SelectDecodePlan(slots.size());
      plans.push_back(
          {.width = plan.physical_width,
           .batched = plan.kind == TextExecutionPlanKind::kBatched});
    }
    const GufoSchedulerOptions options{
        .host = &table,
        .metrics = &metrics,
        .slots = slots.data(),
        .plans = plans.data(),
        .profile = profile,
        .capacity = capacity,
        .max_pending_requests = scheduler_policy.max_pending_requests,
        .max_pending_requests_per_client =
            scheduler_policy.max_pending_requests_per_client,
        .max_output_bytes_per_request =
            scheduler_policy.max_output_bytes_per_request,
        .max_buffered_output_bytes_per_request =
            scheduler_policy.max_buffered_output_bytes_per_request,
        .max_buffered_output_bytes_total =
            scheduler_policy.max_buffered_output_bytes_total,
        .device_probe_interval_ms =
            Milliseconds(scheduler_policy.device_probe_interval),
        .idle_interval_ms = Milliseconds(scheduler_policy.idle_interval),
        .stall_timeout_ms = Milliseconds(scheduler_policy.stall_timeout),
        .restore_beside_decoders_after_us = static_cast<std::uint64_t>(
            scheduler_policy.restore_beside_decoders_after.count()),
        .restore_beside_rounds = scheduler_policy.restore_beside_rounds,
        .batched_multi_token_decode_max_width =
            capabilities.batched_multi_token_decode_max_width,
        .shared_prefix_min_tokens =
            TextRunnerPool::Request::kSharedPrefixMinTokens,
        .log_progress = scheduler_policy.log_progress,
        .shared_state = runner_pool->shared_state(),
        .restores_beside_decode = runner_pool->restores_beside_decode(),
        .incremental_prefill = capabilities.incremental_prefill,
        // Leaving the final selected token unexecuted saves a decode step only
        // when no state outlives the request. A retained frontier covers every
        // generated token, as after EOS or a multi-token step, so the next
        // turn continues the same history whether or not this one ran
        // speculatively.
        .skip_final_advance = !capabilities.final_token_advance_required &&
                              !capabilities.prefix_reuse,
        .incremental_text_is_exact = incremental_text_is_exact,
        .multi_token_decode = multi_token_decode,
        .constrained_multi_token_decode =
            capabilities.constrained_multi_token_decode,
        .batched_multi_token_decode = capabilities.batched_multi_token_decode,
    };
    scheduler.reset(gufo_scheduler_new(&options));
    if (!scheduler)
      throw std::runtime_error("text generation scheduler did not start");
  }

  [[nodiscard]] GufoSchedulerStats Stats() const {
    GufoSchedulerStats stats{};
    gufo_scheduler_stats(scheduler.get(), &stats);
    return stats;
  }

  struct Free {
    void operator()(GufoScheduler* scheduler) const noexcept {
      gufo_scheduler_free(scheduler);
    }
  };

  std::shared_ptr<TextRunnerPool> runner_pool;
  TextSchedulerPolicy scheduler_policy;
  const GufoSchedulerProfile profile;
  SchedulerHost host;
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  // Last: it stops before anything it uses goes away.
  std::unique_ptr<GufoScheduler, Free> scheduler;
};

TextGenerationScheduler::Request::Request() = default;

TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextGenerationScheduler::Request::~Request() = default;

TextGenerationScheduler::Request::Request(Request&&) noexcept = default;

TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&& other) noexcept = default;

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->id : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? static_cast<TextRequestPhase>(
                     gufo_scheduler_request_phase(impl_->request.get()))
               : TextRequestPhase::kTerminal;
}

#ifdef GUFO_CACHE_TESTING
bool SnapshotPendingForTesting(
    const TextGenerationScheduler::Request& request) {
  return request && request.impl_->lane->runner_request.SnapshotPending();
}
#endif

TextGenerationScheduler::Result TextGenerationScheduler::Request::Wait(
    const TokenCallback& on_token, const ProgressCallback& on_progress,
    const StartCallback& on_start) {
  if (!*this) {
    throw std::logic_error("text scheduler request is empty");
  }
  if (impl_->waited) {
    throw std::logic_error("text scheduler request was already consumed");
  }
  impl_->waited = true;

  // Only streams with a start consumer use the queue deadline.
  bool started = !on_start || !impl_->publish_token_pieces;
  bool deliver_pieces = true;
  bool consumer_cancelled = false;
  std::exception_ptr callback_failure;
  const auto deliver = [&](const auto& callback) {
    try {
      if (!callback()) {
        consumer_cancelled = true;
        deliver_pieces = false;
        Cancel();
      }
    } catch (...) {
      callback_failure = std::current_exception();
      deliver_pieces = false;
      Cancel();
    }
  };

  GufoSchedulerEvent event;
  while (true) {
    gufo_scheduler_request_next(impl_->request.get(), !started, &event);
    switch (event.kind) {
      case GUFO_SCHEDULER_EVENT_START:
        started = true;
        if (deliver_pieces)
          deliver(on_start);
        continue;
      case GUFO_SCHEDULER_EVENT_PROGRESS:
        if (deliver_pieces && on_progress)
          deliver([&] {
            return on_progress({.total = event.total,
                                .cache = event.cached,
                                .processed = event.processed,
                                .time_ms = event.time_ms});
          });
        continue;
      case GUFO_SCHEDULER_EVENT_PIECE:
        if (deliver_pieces && on_token) {
          if (impl_->trace.has_value()) {
            auto& ends = impl_->trace->piece_ends;
            ends.push_back((ends.empty() ? 0 : ends.back()) + event.text.len);
          }
          deliver([&] {
            return on_token(TokenPiece(
                {reinterpret_cast<const char*>(event.text.data),
                 event.text.len},
                static_cast<const DecodedLogprobs*>(event.logprobs)));
          });
        }
        continue;
      case GUFO_SCHEDULER_EVENT_END:
        break;
      case GUFO_SCHEDULER_EVENT_INTERNAL:
        throw std::runtime_error("text generation scheduler failed internally");
    }
    break;
  }

  auto result = ToResult(event, *impl_->lane, impl_->capacity);
  const auto scheduler_failure =
      event.failed ? impl_->lane->failure : std::exception_ptr{};
  if (consumer_cancelled) {
    result.cancelled = true;
    result.finish_reason = TextGenerationBackend::FinishReason::kCancelled;
  }
  if (impl_->trace.has_value()) {
    WriteGenerationTrace(
        *std::exchange(impl_->trace, std::nullopt), result,
        callback_failure != nullptr ? callback_failure : scheduler_failure);
  }
  if (callback_failure != nullptr) {
    std::rethrow_exception(callback_failure);
  }
  if (scheduler_failure != nullptr) {
    std::rethrow_exception(scheduler_failure);
  }
  return result;
}

void TextGenerationScheduler::Request::Cancel() noexcept {
  if (*this)
    gufo_scheduler_request_cancel(impl_->request.get());
}

TextGenerationScheduler::TextGenerationScheduler(
    std::shared_ptr<TextRunnerPool> runner_pool,
    TextSchedulerPolicy scheduler_policy)
    : impl_(std::make_unique<Impl>(std::move(runner_pool), scheduler_policy)) {}

TextGenerationScheduler::~TextGenerationScheduler() = default;

const TextModelRunner& TextGenerationScheduler::runner() const noexcept {
  return impl_->runner_pool->runner();
}

std::size_t TextGenerationScheduler::capacity() const noexcept {
  return impl_->runner_pool->capacity();
}

bool TextGenerationScheduler::device_lost() const noexcept {
  return impl_->Stats().device_lost;
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  std::vector<GufoSchedulerSession> sessions(capacity());
  gufo_scheduler_sessions(impl_->scheduler.get(), sessions.data(),
                          sessions.size());
  std::vector<SessionState> states;
  states.reserve(sessions.size());
  for (const auto& session : sessions)
    states.push_back({
        .processing = session.processing,
        .speculative = impl_->multi_token_decode,
        .request_id = session.request_id,
        .prompt_tokens = session.prompt_tokens,
        .cached_prompt_tokens = session.cached_prompt_tokens,
        .processed_prompt_tokens = session.processed_prompt_tokens,
        .generated_tokens = session.generated_tokens,
        .remaining_tokens = session.remaining_tokens,
        .prefill_ms = session.prefill_ms,
        .decode_ms = session.decode_ms,
        .draft_rounds = session.draft_rounds,
        .draft_tokens = session.draft_tokens,
        .draft_accepted_tokens = session.draft_accepted_tokens,
    });
  return states;
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->Stats().buffered_output_bytes;
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->Stats().max_buffered_output_bytes;
}

std::optional<TextGenerationScheduler::PromptAdmissionBudget>
TextGenerationScheduler::PromptAdmissionBudgetSnapshot() const {
  const auto& claim = impl_->runner_pool->resource_claim();
  if (!claim.prompt_admission_budget_bytes.has_value() ||
      !claim.prompt_state_bytes_per_token.has_value() ||
      *claim.prompt_state_bytes_per_token == 0)
    return std::nullopt;
  const auto budget = claim.prompt_admission_available_bytes
                          ? std::min(*claim.prompt_admission_budget_bytes,
                                     claim.prompt_admission_available_bytes())
                          : *claim.prompt_admission_budget_bytes;
  const auto used = impl_->Stats().prompt_reserved_bytes;
  return PromptAdmissionBudget{
      .budget_bytes = budget,
      .used_bytes = used,
      .available_bytes = used < budget ? budget - used : 0,
  };
}

std::optional<TextGenerationBackend::SharedState>
TextGenerationScheduler::SharedStateSnapshot() const {
  const auto& pool = *impl_->runner_pool;
  if (!pool.shared_state())
    return std::nullopt;
  const auto& ledger = mem::StateLedger::Process();
  const auto stats = impl_->Stats();
  return TextGenerationBackend::SharedState{
      .max_prompt_tokens = pool.MaxPromptTokens(),
      .shared_bytes = ledger.PromiseCap(),
      .charged_bytes = ledger.ChargedBytes(),
      .reclaimable_bytes = pool.ReclaimableStateBytes(),
      .waits = stats.state_waits,
      .pauses = stats.state_pauses,
      .preemptions = stats.state_preemptions,
  };
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, sampling, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces,
    RequestMetadata metadata) {
  if (prompt.empty()) {
    throw std::invalid_argument("text scheduler prompt must not be empty");
  }
  const auto context = impl_->runner_pool->runner().Descriptor().max_context;
  if (prompt.size() >= context) {
    // Generation needs one free position, so the longest accepted prompt is
    // one token shorter than the context.
    throw core::PromptTooLong(
        prompt.size(), context == 0 ? 0 : context - 1,
        "prompt has " + std::to_string(prompt.size()) +
            " tokens but the context is " + std::to_string(context) +
            "; increase --context or shorten the conversation");
  }
  const std::size_t available = context - prompt.size();
  const std::size_t prompt_tokens = prompt.size();
  const auto& admission_claim = impl_->runner_pool->resource_claim();
  std::optional<std::size_t> prompt_state_bytes;
  std::optional<std::size_t> prompt_budget_bytes;
  if (admission_claim.prompt_state_bytes_per_token.has_value() &&
      admission_claim.prompt_admission_budget_bytes.has_value()) {
    const auto per_token = *admission_claim.prompt_state_bytes_per_token;
    if (per_token != 0) {
      if (prompt_tokens > std::numeric_limits<std::size_t>::max() / per_token)
        throw std::length_error("prompt state byte claim overflows");
      prompt_state_bytes = prompt_tokens * per_token;
      prompt_budget_bytes = *admission_claim.prompt_admission_budget_bytes;
    }
  }
  sampling.Validate();
  ValidateStopSequences(metadata.stop_sequences);
  if (!metadata.stop_sequences.empty() && !impl_->incremental_text_is_exact)
    throw std::invalid_argument(
        "stop sequences require exact incremental token decoding");

  auto lane = std::make_unique<SchedulerLane>();
  lane->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  lane->prompt = std::move(prompt);
  lane->prompt_context = std::move(metadata.prompt_context);
  lane->SetLora(std::move(metadata.lora));
  lane->cache_prompt = metadata.cache_prompt;
  lane->cache_persist = metadata.cache_persist;
  lane->cache_capture = metadata.cache_capture;
  lane->cache_prefix_tokens = metadata.cache_prefix_tokens;
  lane->shared_prefix_tokens = metadata.shared_prefix_tokens;
  lane->chat_template = metadata.chat_template;
  lane->stop_at_eos = metadata.stop_at_eos;
  lane->requested_max_tokens = max_tokens;
  lane->sampling = sampling;
  lane->external_cancellation = is_cancelled;

  std::size_t token_limit =
      max_tokens > 0 ? std::min(max_tokens, available) : available;
  // Shared session state (#715): a request ends where the shared state ends,
  // as at the context; one that cannot hold its prompt is refused for good.
  if (impl_->runner_pool->shared_state()) {
    const std::size_t max_prompt = impl_->runner_pool->MaxPromptTokens();
    if (prompt_tokens > max_prompt)
      throw TextGenerationError(
          TextGenerationErrorCode::kInsufficientMemoryPermanent,
          "prompt has " + std::to_string(prompt_tokens) +
              " tokens but the shared session state holds at most " +
              std::to_string(max_prompt));
    token_limit = std::min(token_limit, max_prompt + 1 - prompt_tokens);
  }
  auto deadline = metadata.deadline;
  if (!deadline.has_value() &&
      impl_->scheduler_policy.request_timeout.count() > 0) {
    const auto timeout = impl_->scheduler_policy.request_timeout;
    const auto remaining = Clock::time_point::max() - metadata.request_start;
    deadline = timeout > std::chrono::duration_cast<std::chrono::milliseconds>(
                             remaining)
                   ? Clock::time_point::max()
                   : metadata.request_start + timeout;
  }

  auto handle = std::make_unique<Request::Impl>();
  handle->id = gufo_scheduler_next_id(impl_->scheduler.get());
  handle->capacity = impl_->runner_pool->capacity();
  handle->lane = lane.get();
  handle->publish_token_pieces = publish_token_pieces;
  // Decoded before the scheduler thread takes the prompt.
  if (Trace::Enabled()) {
    handle->trace = StartGenerationTrace(*lane, handle->id, token_limit,
                                         impl_->runner_pool->runner(),
                                         metadata.initial_output_state);
  }

  std::vector<GufoSchedulerBytes> stops;
  stops.reserve(metadata.stop_sequences.size());
  for (const auto& sequence : metadata.stop_sequences)
    stops.push_back(Bytes(sequence));
  // Sampled before the scheduler locks its queue: it reads /proc/meminfo.
  const auto host_shortfall = impl_->runner_pool->AdmissionShortfall();
  const auto now = Clock::now();
  const GufoSchedulerSubmit submit{
      .lane = lane.get(),
      .id = handle->id,
      .client_id = Bytes(lane->client_id),
      .stop_sequences = stops.data(),
      .stop_sequence_count = stops.size(),
      .prompt_tokens = prompt_tokens,
      .token_limit = token_limit,
      .prompt_state_bytes = prompt_state_bytes.value_or(0),
      .prompt_budget_bytes = prompt_budget_bytes.value_or(0),
      .host_shortfall_bytes = host_shortfall.value_or(0),
      .age_ns = std::chrono::nanoseconds(now - metadata.request_start).count(),
      .deadline_ns = Until(now, deadline),
      .stream_start_ns =
          Until(now, metadata.request_start +
                         impl_->scheduler_policy.stream_start_delay),
      .host_short = host_shortfall.has_value(),
      .cache_prompt = lane->cache_prompt,
      .cache_capture = lane->cache_capture,
      // A client replays the previous answer as text, and the next prompt's
      // tokenization of it need not match the sampled tokens (#1154).
      // Comparing that text needs exact per-token decoding. A prompt context
      // with image positions decides at admission whether it can move them
      // (#1539).
      .align_prompt = lane->cache_prompt && impl_->incremental_text_is_exact,
      .adapted = lane->lora.active(),
      .external_cancellation = lane->external_cancellation != nullptr,
      .publish_pieces = publish_token_pieces,
      .publish_progress = publish_token_pieces && metadata.return_progress,
  };
  GufoSchedulerRefusal refusal{};
  // The scheduler owns the lane from here, also when it refuses.
  (void)lane.release();
  handle->request.reset(
      gufo_scheduler_submit(impl_->scheduler.get(), &submit, &refusal));
  if (!handle->request)
    ThrowRefusal(refusal, submit);
  return Request(std::move(handle));
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces, RequestMetadata metadata) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces, std::move(metadata));
}

}  // namespace gufo::server
