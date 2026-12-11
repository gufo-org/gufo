#include "src/serving/text/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/runtime/cache/streaming.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/decode_round.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/scheduled_text_request.hpp"
#include "src/serving/text/stop_sequences.hpp"

namespace gufo::server {
namespace {

constexpr std::size_t kDecodeProgressInterval = 50;
using detail::kNoSession;
using detail::OutputBudget;
using detail::OutputPiece;
using detail::PromptBudget;
using detail::ScheduledRequest;
using detail::SessionTable;

struct PendingClient {
  std::string client_id;
  std::deque<std::shared_ptr<ScheduledRequest>> requests;
};

void LogPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view stage, std::string_view release = {}) {
  if (!Logger::Enabled(LogLevel::kInfo))
    return;
  std::ostringstream line;
  line << "event=publication_wait request=" << request->id << " stage=" << stage
       << " checkpoint_id=" << request->publication.checkpoint_id
       << " pending_tokens=" << request->publication.pending_tokens
       << " available_tokens=" << request->publication.available_tokens
       << " limit_ms=" << request->publication_wait_limit.count();
  if (request->publication_wait_start)
    line << " wait_ms="
         << std::chrono::duration<double, std::milli>(
                TextGenerationScheduler::Clock::now() -
                *request->publication_wait_start)
                .count();
  if (!release.empty())
    line << " release=" << release;
  Logger::Info("cache", line.str());
}

void EndPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view reason) noexcept {
  if (!std::exchange(request->publication_waiting, false))
    return;
  try {
    LogPublicationWait(request, "release", reason);
  } catch (...) {
    // Observability cannot prevent cancellation or failure completion.
  }
}

bool IsTerminal(const std::shared_ptr<ScheduledRequest>& request) noexcept {
  return request->phase.load(std::memory_order_acquire) ==
         TextRequestPhase::kTerminal;
}

void ReleaseBufferedOutputLocked(
    const std::shared_ptr<ScheduledRequest>& request) noexcept {
  request->output_pieces.clear();
  request->output_budget->Release(request->buffered_output_bytes);
  request->buffered_output_bytes = 0;
}

void PublishTerminal(const std::shared_ptr<ScheduledRequest>& request,
                     std::exception_ptr failure = {},
                     bool discard_pending_output = false) noexcept {
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (discard_pending_output) {
      ReleaseBufferedOutputLocked(request);
    }
    request->failure = std::move(failure);
    request->terminal = true;
    // Return the in-flight promise even if a streaming client keeps its handle.
    // Retained session pages remain visible to live host-headroom samples.
    if (request->prompt_budget != nullptr &&
        !std::exchange(request->prompt_released, true))
      request->prompt_budget->Release(request->prompt_state_bytes);
    if (std::exchange(request->counted_processing, false)) {
      if (request->session != kNoSession) {
        const std::lock_guard<std::mutex> sessions_lock(
            request->sessions->mutex);
        request->sessions->requests[std::exchange(request->session, kNoSession)]
            .reset();
      }
      Metrics().requests_processing.Add(-1);
    }
    request->phase.store(TextRequestPhase::kTerminal,
                         std::memory_order_release);
  }
  request->output_condition.notify_all();
}

/// Queue cost of one streamed piece. A token whose decoded text is empty still
/// occupies a queue slot, so it is charged one byte: a zero cost would let an
/// unbounded number of them accumulate behind a slow consumer.
[[nodiscard]] std::size_t QueuedPieceCost(const OutputPiece& piece) noexcept {
  return std::max<std::size_t>(piece.text.size(), 1) +
         (piece.logprobs ? piece.logprobs->StorageBytes() : 0);
}

// Debug-only backpressure line, extracted from the publish path: the fast
// path needs the `reason.empty()` branch, not fifteen lines of formatting.
// The once-per-request flag lives on the request; the budgets read here are
// only ever loaded, never taken, so this runs unlocked after PublishPiece
// releases output_mutex.
void LogBackpressure(const std::shared_ptr<ScheduledRequest>& request,
                     std::string_view reason, std::size_t buffered_bytes,
                     std::size_t piece_bytes) {
  if (!Logger::Enabled(LogLevel::kDebug) || request->backpressure_logged) {
    return;
  }
  request->backpressure_logged = true;
  Logger::Debug("scheduler",
                "event=backpressure request=" + std::to_string(request->id) +
                    " reason=" + std::string(reason) +
                    " buffered_bytes=" + std::to_string(buffered_bytes) +
                    " piece_bytes=" + std::to_string(piece_bytes) +
                    " request_limit_bytes=" +
                    std::to_string(request->max_buffered_output_bytes) +
                    " total_bytes=" +
                    std::to_string(request->output_budget->buffered_bytes.load(
                        std::memory_order_relaxed)) +
                    " total_limit_bytes=" +
                    std::to_string(request->output_budget->limit));
}

[[nodiscard]] bool PublishPiece(
    const std::shared_ptr<ScheduledRequest>& request, std::string text,
    const DecodedLogprobs* logprobs = nullptr) {
  if (!request->publish_token_pieces) {
    return true;
  }
  OutputPiece piece{std::move(text),
                    logprobs ? std::optional(*logprobs) : std::nullopt};
  const std::size_t piece_bytes = QueuedPieceCost(piece);
  std::string_view reason;
  std::size_t buffered = 0;
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (request->buffered_output_bytes > request->max_buffered_output_bytes ||
        piece_bytes > request->max_buffered_output_bytes -
                          request->buffered_output_bytes) {
      reason = "request_buffer";
      buffered = request->buffered_output_bytes;
    } else if (!request->output_budget->TryReserve(piece_bytes)) {
      reason = "total_buffer";
      buffered = request->buffered_output_bytes;
    } else {
      try {
        request->buffered_output_bytes += piece_bytes;
        request->result.max_buffered_output_bytes =
            std::max(request->result.max_buffered_output_bytes,
                     request->buffered_output_bytes);
        request->output_pieces.push_back(std::move(piece));
      } catch (...) {
        request->output_budget->Release(piece_bytes);
        request->buffered_output_bytes -= piece_bytes;
        throw;
      }
    }
  }
  if (reason.empty()) {
    request->output_condition.notify_one();
    return true;
  }
  // Reported after releasing output_mutex: the line names which budget refused
  // the piece, which is the question an operator asks when a stream stalls.
  LogBackpressure(request, reason, buffered, piece_bytes);
  return false;
}

/// Lets a streaming consumer commit its response before prompt processing.
void PublishAdmission(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_token_pieces) {
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->admitted = true;
  }
  request->output_condition.notify_one();
}

/// Replaces unread progress, so a slow consumer holds at most one update.
void PublishPromptProgress(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_prompt_progress) {
    return;
  }
  const auto now = TextGenerationScheduler::Clock::now();
  if (!request->prefill_start.has_value()) {
    request->prefill_start = now;
  }
  const std::size_t total = request->result.prompt_tokens;
  const std::size_t cache =
      std::min(request->result.cached_prompt_tokens, total);
  const TextGenerationBackend::PromptProgress progress{
      .total = total,
      .cache = cache,
      .processed = std::min(cache + request->result.prefill_tokens, total),
      .time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     now - *request->prefill_start)
                     .count(),
  };
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->pending_progress = progress;
  }
  request->output_condition.notify_one();
}

bool CancellationRequested(const std::shared_ptr<ScheduledRequest>& request) {
  if (request->cancellation_requested.load(std::memory_order_acquire)) {
    return true;
  }
  return request->external_cancellation && request->external_cancellation();
}

bool DeadlineExceeded(const std::shared_ptr<ScheduledRequest>& request) {
  return request->deadline.has_value() &&
         TextGenerationScheduler::Clock::now() >= *request->deadline;
}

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
    const ScheduledRequest& request, const TextModelRunner& runner,
    std::optional<TextGenerationBackend::InitialOutputState> initial) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = request.id;
  trace.record["max_tokens"] = request.token_limit;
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

// Every text runner declares a scheduling profile; the policy rejects one
// that does not.
sched::Policy SchedulingPolicy(const std::shared_ptr<TextRunnerPool>& pool,
                               const TextSchedulerPolicy& scheduler_policy) {
  if (pool == nullptr) {
    throw std::invalid_argument(
        "text generation scheduler runner pool must not be null");
  }
  const auto descriptor = pool->runner().Descriptor();
  return sched::Policy(
      {.profile = descriptor.scheduling,
       .incremental_prefill = descriptor.capabilities.incremental_prefill,
       .unit_tokens = scheduler_policy.prefill_unit_tokens});
}

}  // namespace

struct TextGenerationScheduler::Request::Impl {
  explicit Impl(std::shared_ptr<ScheduledRequest> scheduled_request)
      : request(std::move(scheduled_request)) {}

  std::shared_ptr<ScheduledRequest> request;
  bool waited{false};
  /// Present only while `--trace` is armed; touched only by the consumer.
  std::optional<GenerationTrace> trace;
};

struct TextGenerationScheduler::Impl {
  Impl(std::shared_ptr<TextRunnerPool> model_runner_pool,
       TextSchedulerPolicy model_scheduler_policy)
      : runner_pool(std::move(model_runner_pool)),
        scheduler_policy(model_scheduler_policy),
        policy(SchedulingPolicy(runner_pool, model_scheduler_policy)),
        output_budget(std::make_shared<OutputBudget>(
            model_scheduler_policy.max_buffered_output_bytes_total)) {
    if (runner_pool == nullptr) {
      throw std::invalid_argument(
          "text generation scheduler runner pool must not be null");
    }
    sessions = std::make_shared<SessionTable>(runner_pool->capacity());
    if (scheduler_policy.max_pending_requests_per_client >
            scheduler_policy.max_pending_requests ||
        scheduler_policy.max_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_total == 0 ||
        scheduler_policy.request_timeout.count() < 0 ||
        scheduler_policy.stall_timeout.count() < 0) {
      throw std::invalid_argument("invalid text scheduler limits");
    }
    const auto capabilities = runner_pool->runner().Descriptor().capabilities;
    incremental_prefill_supported = capabilities.incremental_prefill;
    // Leaving the final selected token unexecuted saves a decode step only
    // when no state outlives the request. A retained frontier covers every
    // generated token, as after EOS or a multi-token step, so the next turn
    // continues the same history whether or not this one ran speculatively.
    skip_final_advance = !capabilities.final_token_advance_required &&
                         !capabilities.prefix_reuse;
    incremental_text_is_exact = capabilities.incremental_text_is_exact;
    multi_token_decode = capabilities.multi_token_decode;
    constrained_multi_token_decode =
        capabilities.constrained_multi_token_decode;
    batched_multi_token_decode = capabilities.batched_multi_token_decode;
    batched_multi_token_decode_max_width =
        capabilities.batched_multi_token_decode_max_width;
    device_lost_requests.reserve(runner_pool->capacity());
    PrepareStructuredOutput(runner_pool->runner());
    worker = std::jthread(
        [this](const std::stop_token& stop_token) { Run(stop_token); });
    if (scheduler_policy.stall_timeout.count() > 0) {
      stall_monitor = std::jthread([this](const std::stop_token& stop_token) {
        MonitorStalls(stop_token);
      });
    }
  }

  ~Impl() {
    stall_monitor.request_stop();
    if (stall_monitor.joinable()) {
      stall_monitor.join();
    }
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      stopping = true;
    }
    worker.request_stop();
    queue_condition.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  static double TokensPerSecond(std::size_t tokens, double elapsed_ms) {
    return elapsed_ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / elapsed_ms
                            : 0.0;
  }

  void LogPrefillProgress(const std::shared_ptr<ScheduledRequest>& request,
                          std::size_t chunk_tokens,
                          double chunk_ms) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    try {
      const std::size_t cached = std::min(request->result.cached_prompt_tokens,
                                          request->result.prompt_tokens);
      const std::size_t total = request->result.prompt_tokens - cached;
      const std::size_t processed =
          std::min(request->result.prefill_tokens, total);
      const double percentage =
          total > 0 ? static_cast<double>(processed) * 100.0 / total : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=prefill tokens=" << processed << '/' << total
              << " percentage=" << std::fixed << std::setprecision(1)
              << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(request->result.prefill_tokens,
                                 request->result.prefill_ms);
      Logger::Info("progress", message.str());
    } catch (...) {
    }
  }

  void LogDecodeProgress(const std::shared_ptr<ScheduledRequest>& request,
                         bool final = false) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    const std::size_t generated = request->result.tokens.size();
    if (generated == 0 || generated == request->last_decode_progress_tokens ||
        (!final &&
         generated / kDecodeProgressInterval ==
             request->last_decode_progress_tokens / kDecodeProgressInterval)) {
      return;
    }
    try {
      const std::size_t chunk_tokens =
          generated - request->last_decode_progress_tokens;
      const double chunk_ms =
          request->result.decode_ms - request->last_decode_progress_ms;
      const double percentage =
          request->token_limit > 0
              ? static_cast<double>(generated) * 100.0 / request->token_limit
              : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=decode tokens=" << generated << '/'
              << request->token_limit << " percentage=" << std::fixed
              << std::setprecision(1) << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(generated, request->result.decode_ms);
      if (request->result.draft_tokens > 0) {
        message << " draft_accepted=" << request->result.draft_accepted_tokens
                << " draft_proposed=" << request->result.draft_tokens
                << " acceptance_percentage="
                << static_cast<double>(request->result.draft_accepted_tokens) *
                       100.0 / request->result.draft_tokens;
      }
      Logger::Info("progress", message.str());
      request->last_decode_progress_tokens = generated;
      request->last_decode_progress_ms = request->result.decode_ms;
    } catch (...) {
    }
  }

  /// Keeps the process-wide deferred gauge in step. Requires queue_mutex.
  void SetQueuedCountLocked(std::size_t count) {
    Metrics().requests_deferred.Add(static_cast<std::int64_t>(count) -
                                    static_cast<std::int64_t>(queued_count));
    queued_count = count;
  }

  /// Sessions no admitted request holds. Lock order: queue_mutex, then
  /// sessions->mutex, as in PopQueued.
  [[nodiscard]] std::size_t FreeSessions() const {
    const std::lock_guard<std::mutex> lock(sessions->mutex);
    return static_cast<std::size_t>(std::count(
        sessions->requests.begin(), sessions->requests.end(), nullptr));
  }

  [[nodiscard]] std::shared_ptr<ScheduledRequest> PopQueued() {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    if (queued_clients.empty()) {
      return {};
    }
    auto client = std::move(queued_clients.front());
    queued_clients.pop_front();
    auto request = std::move(client.requests.front());
    client.requests.pop_front();
    // Admission reserves a session before potentially slow cache preparation.
    // Publish the transfer before removing it from the deferred count. Admit
    // holds fewer than capacity requests here, so a session is always free.
    {
      const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
      const auto free = std::find(sessions->requests.begin(),
                                  sessions->requests.end(), nullptr);
      if (free != sessions->requests.end()) {
        request->session =
            static_cast<std::size_t>(free - sessions->requests.begin());
        *free = request;
      }
    }
    request->counted_processing = true;
    Metrics().requests_processing.Add(1);
    SetQueuedCountLocked(queued_count - 1);
    if (!client.requests.empty()) {
      queued_clients.push_back(std::move(client));
    }
    return request;
  }

  [[nodiscard]] bool RemoveQueued(
      const std::shared_ptr<ScheduledRequest>& request) {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    for (auto client = queued_clients.begin(); client != queued_clients.end();
         ++client) {
      const auto queued =
          std::find(client->requests.begin(), client->requests.end(), request);
      if (queued == client->requests.end()) {
        continue;
      }
      client->requests.erase(queued);
      SetQueuedCountLocked(queued_count - 1);
      if (client->requests.empty()) {
        queued_clients.erase(client);
      }
      return true;
    }
    return false;
  }

  [[nodiscard]] std::vector<TextGenerationBackend::SessionState>
  SessionSnapshot() const {
    std::vector<TextGenerationBackend::SessionState> states(
        runner_pool->capacity());
    const std::lock_guard<std::mutex> lock(sessions->mutex);
    for (std::size_t index = 0; index < states.size(); ++index) {
      auto& state = states[index];
      state.speculative = multi_token_decode;
      const auto& request = sessions->requests[index];
      if (request == nullptr) {
        continue;
      }
      // Identity, prompt size and limit are fixed before admission.
      const std::size_t generated =
          request->live_generated_tokens.load(std::memory_order_relaxed);
      state.processing = true;
      state.request_id = request->id;
      state.prompt_tokens = request->result.prompt_tokens;
      state.cached_prompt_tokens =
          request->live_cached_prompt_tokens.load(std::memory_order_relaxed);
      state.processed_prompt_tokens =
          request->live_prefill_tokens.load(std::memory_order_relaxed);
      state.generated_tokens = generated;
      state.remaining_tokens =
          request->token_limit - std::min(generated, request->token_limit);
    }
    return states;
  }

  [[nodiscard]] std::vector<std::shared_ptr<ScheduledRequest>> QueuedSnapshot()
      const {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    std::vector<std::shared_ptr<ScheduledRequest>> snapshot;
    snapshot.reserve(queued_count);
    for (const auto& client : queued_clients) {
      snapshot.insert(snapshot.end(), client.requests.begin(),
                      client.requests.end());
    }
    return snapshot;
  }

  void FinalizeResult(const std::shared_ptr<ScheduledRequest>& request,
                      TextGenerationBackend::FinishReason finish_reason) {
    request->result.completion_tokens = request->result.tokens.size();
    request->result.finish_reason = finish_reason;
    if (request->inter_token_samples > 0) {
      request->result.mean_inter_token_ms =
          request->inter_token_total.count() /
          static_cast<double>(request->inter_token_samples);
    }
    if (!incremental_text_is_exact) {
      request->result.text =
          runner_pool->runner().Decode(request->result.tokens);
    }
  }

  void EnterRunnable(ScheduledRequest& request) {
    if (request.lora.active()) {
      request.counted_active_lora = true;
      ++active_lora_residents;
    }
  }

  void LeaveRunnable(ScheduledRequest& request) {
    if (!std::exchange(request.counted_active_lora, false))
      return;
    if (--active_lora_residents == 0)
      ordinary_remaining = 0;
  }

  void CompleteCancelled(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    LeaveRunnable(*request);
    EndPublicationWait(request, "cancelled");
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return;
    }
    try {
      if (request->runner_request) {
        const auto retained = request->runner_request.Cancel();
        request->result.component_cache = retained.component_cache;
        request->result.cache_snapshot_bytes = retained.snapshot_bytes;
        request->result.cache_snapshot_ms = retained.snapshot_ms;
        request->result.cache_disk_queued_bytes = retained.disk_queued_bytes;
        request->result.cache_disk_enqueue_ms = retained.disk_enqueue_ms;
      }
      request->result.cancelled = true;
      FinalizeResult(request, TextGenerationBackend::FinishReason::kCancelled);
      LogDecodeProgress(request, true);
      RecordRequestMetrics(request->result);
      PublishTerminal(request, {}, true);
    } catch (...) {
      PublishTerminal(request, std::current_exception(), true);
    }
  }

  void CompleteFailure(const std::shared_ptr<ScheduledRequest>& request,
                       std::exception_ptr failure,
                       bool classified = false) noexcept {
    LeaveRunnable(*request);
    EndPublicationWait(request, "failed");
    if (IsTerminal(request))
      return;
    if (!classified)
      failure = ClassifyFailure(std::move(failure));
    if (request->runner_request) {
      if (device_lost.load(std::memory_order_acquire)) {
        // Retain the lease, snapshots and their workers until process exit.
        // Resetting state, freeing snapshots or joining transfers on the dead
        // context can block or crash before the supervisor can restart us.
        device_lost_requests.push_back(request);
      } else {
        request->runner_request.Invalidate();
      }
    }
    request->result.completion_tokens = request->result.tokens.size();
    LogDecodeProgress(request, true);
    PublishTerminal(request, std::move(failure), true);
  }

  void MarkDeviceLost(std::string_view reason) noexcept {
    if (device_lost.exchange(true, std::memory_order_acq_rel))
      return;
    Metrics().device_lost.Add(1);
    try {
      Logger::Error("scheduler", "event=device_lost remedy=restart reason=" +
                                     std::string(reason));
    } catch (...) {
      // Loss remains observable even if logging fails.
    }
  }

  // A device call that never returns blocks its thread, so nothing on that
  // thread can report it. This thread only reads atomics; it never touches
  // the device or the scheduler's queues.
  void MonitorStalls(const std::stop_token& stop_token) noexcept {
    const auto timeout = scheduler_policy.stall_timeout;
    const auto interval = std::clamp<std::chrono::milliseconds>(
        timeout / 4, std::chrono::milliseconds(1), std::chrono::minutes(1));
    std::mutex mutex;
    std::condition_variable_any condition;
    std::unique_lock<std::mutex> lock(mutex);
    std::uint64_t seen = progress.load(std::memory_order_relaxed);
    // Stalled time is counted in wake-ups, not read from the clock, so a
    // process paused as a whole (SIGSTOP, a cgroup freeze) is credited one
    // interval for the pause however long it lasted.
    std::chrono::milliseconds stalled{0};
    while (!stop_token.stop_requested()) {
      condition.wait_for(lock, stop_token, interval, [] { return false; });
      if (stop_token.stop_requested() ||
          device_lost.load(std::memory_order_acquire))
        return;
      const std::uint64_t now = progress.load(std::memory_order_relaxed);
      if (now != seen || !loop_working.load(std::memory_order_relaxed)) {
        seen = now;
        stalled = std::chrono::milliseconds(0);
        continue;
      }
      stalled += interval;
      if (stalled < timeout)
        continue;
      try {
        MarkDeviceLost("scheduler made no progress for " +
                       std::to_string(timeout.count()) + " ms");
      } catch (...) {
        MarkDeviceLost("scheduler made no progress");
      }
      return;
    }
  }

  // A GPU reset leaves this process's device context permanently unusable,
  // and every later work unit then fails with a raw driver message. Probe the
  // device only after a model failure, on this thread between work units, so
  // the probe never overlaps this scheduler's own GPU work.
  [[nodiscard]] std::exception_ptr ClassifyFailure(
      std::exception_ptr failure) noexcept {
    if (failure == nullptr)
      return failure;
    if (device_lost.load(std::memory_order_acquire))
      return device_lost_failure;
    try {
      std::string reason = "unknown failure";
      try {
        std::rethrow_exception(failure);
      } catch (const TextGenerationError&) {
        return failure;
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        // A non-standard exception keeps the generic reason.
      }
      if (!device_lost.load(std::memory_order_acquire)) {
        if (runner_pool->runner().DeviceUsable())
          return failure;
        MarkDeviceLost(reason);
      }
      return device_lost_failure;
    } catch (...) {
      return failure;
    }
  }

  void CompleteDeadline(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "deadline");
    CompleteFailure(request, std::make_exception_ptr(TextGenerationError(
                                 TextGenerationErrorCode::kDeadlineExceeded,
                                 "text generation request deadline exceeded")));
  }

  [[nodiscard]] bool CompleteIfStopped(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    if (IsTerminal(request))
      return true;
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return true;
    }
    try {
      if (DeadlineExceeded(request)) {
        CompleteDeadline(request);
        return true;
      }
      if (CancellationRequested(request)) {
        CompleteCancelled(request);
        return true;
      }
      return false;
    } catch (...) {
      CompleteFailure(request, std::current_exception());
      return true;
    }
  }

  /// Generation ended before a token showed what the runner's held-back text
  /// is (TextModelRunner::HeldText): it is the reply's last text, after the
  /// last token's piece.
  void PublishHeldText(const std::shared_ptr<ScheduledRequest>& request,
                       TextGenerationBackend::FinishReason& finish_reason) {
    auto held = request->runner_request.HeldText();
    if (held.empty())
      return;
    if (held.size() >
        request->max_output_bytes - request->generated_output_bytes)
      throw TextGenerationError(TextGenerationErrorCode::kOutputLimit,
                                "text generation output byte limit exceeded");
    request->generated_output_bytes += held.size();
    if (incremental_text_is_exact && !request->result.piece_ends.empty())
      request->result.piece_ends.back() += held.size();
    auto piece = request->stop_filter.enabled()
                     ? request->stop_filter.Push(held)
                     : std::move(held);
    if (incremental_text_is_exact)
      request->result.text += piece;
    if (!piece.empty() && !PublishPiece(request, std::move(piece)))
      throw TextGenerationError(
          TextGenerationErrorCode::kOutputBackpressure,
          "text generation buffered output limit exceeded");
    if (request->stop_filter.stopped()) {
      request->result.stop_sequence = request->stop_filter.matched_sequence();
      finish_reason = TextGenerationBackend::FinishReason::kStopSequence;
    }
  }

  void CompleteSuccess(const std::shared_ptr<ScheduledRequest>& request,
                       TextGenerationBackend::FinishReason finish_reason) {
    if (finish_reason == TextGenerationBackend::FinishReason::kStop ||
        finish_reason == TextGenerationBackend::FinishReason::kLength)
      PublishHeldText(request, finish_reason);
    if (request->stop_filter.enabled()) {
      auto tail = request->stop_filter.Finish();
      request->result.text += tail;
      if (!tail.empty() && !PublishPiece(request, std::move(tail)))
        throw TextGenerationError(
            TextGenerationErrorCode::kOutputBackpressure,
            "text generation buffered output limit exceeded");
    }
    // A stop may land on a preview, an unadvanced AR token, or inside an
    // accepted speculative block. Retain only correctly labelled executed
    // state, using the same cache reconciliation as an interrupted request.
    // Read before the commit returns the leased state.
    const auto ngram = request->runner_request.ngram_rows();
    request->result.ngram_rows = ngram.rows;
    request->result.ngram_dedup_rows = ngram.dedup_rows;
    request->result.ngram_cache_hits = ngram.cache_hits;
    request->result.ngram_disk_reads = ngram.disk_reads;
    const auto cache_commit =
        finish_reason == TextGenerationBackend::FinishReason::kStopSequence
            ? request->runner_request.Cancel()
            : request->runner_request.Commit();
    request->result.component_cache = cache_commit.component_cache;
    request->result.cache_snapshot_bytes = cache_commit.snapshot_bytes;
    request->result.cache_snapshot_ms = cache_commit.snapshot_ms;
    request->result.cache_disk_queued_bytes = cache_commit.disk_queued_bytes;
    request->result.cache_disk_enqueue_ms = cache_commit.disk_enqueue_ms;
    FinalizeResult(request, finish_reason);
    const auto finished_at = Clock::now();
    LogDecodeProgress(request, true);
    // Recorded here rather than by the HTTP adapter, so a client that leaves
    // before reading the result still counts.
    RecordRequestMetrics(request->result);
    auto& metrics = Metrics();
    metrics.e2e_request_seconds.Observe(
        std::chrono::duration<double>(finished_at - request->request_start)
            .count());
    metrics.request_prefill_seconds.Observe(request->result.prefill_ms / 1e3);
    metrics.request_decode_seconds.Observe(request->result.decode_ms / 1e3);
    metrics.request_prompt_tokens.Observe(
        static_cast<double>(request->result.prompt_tokens));
    metrics.request_generation_tokens.Observe(
        static_cast<double>(request->result.completion_tokens));
    // The text API supports exactly one completion per request.
    metrics.request_params_n.Observe(1);
    if (request->requested_max_tokens > 0)
      metrics.request_params_max_tokens.Observe(
          static_cast<double>(request->requested_max_tokens));
    if (finish_reason == TextGenerationBackend::FinishReason::kLength)
      metrics.requests_finished_length.Add(1);
    else
      metrics.requests_finished_stop.Add(1);
    if (request->inter_token_samples > 0)
      metrics.time_per_output_token_seconds.Observe(
          request->result.mean_inter_token_ms / 1e3);
    LeaveRunnable(*request);
    PublishTerminal(request);
  }

  void ProcessQueuedCancellations() {
    for (const auto& request : QueuedSnapshot()) {
      try {
        const bool deadline_exceeded = DeadlineExceeded(request);
        const bool cancelled =
            !deadline_exceeded && CancellationRequested(request);
        if (!(deadline_exceeded || cancelled) || !RemoveQueued(request)) {
          continue;
        }
        if (deadline_exceeded) {
          CompleteDeadline(request);
        } else {
          CompleteCancelled(request);
        }
      } catch (...) {
        if (RemoveQueued(request)) {
          CompleteFailure(request, std::current_exception());
        }
      }
    }
  }

  /// Parks a cold request behind a resident one that is still prefilling the
  /// longest prefix both prompts share. That request publishes a checkpoint
  /// there, so this one restores it instead of prefilling the same tokens in
  /// lockstep. Prefill runs one request at a time, so waiting costs nothing.
  [[nodiscard]] bool WaitForSharedPrefix(
      const std::shared_ptr<ScheduledRequest>& request,
      std::span<const std::deque<std::shared_ptr<ScheduledRequest>>* const>
          residents,
      std::size_t waiting) {
    if (std::exchange(request->prefix_considered, true) ||
        !request->cache_prompt ||
        // Parked requests hold no runner lease; bound their reservations like
        // admitted ones.
        waiting + 1 >= runner_pool->capacity())
      return false;
    std::shared_ptr<ScheduledRequest> leader;
    std::size_t common = 0;
    const std::span<const TextRunnerToken> prompt(request->prompt);
    for (const auto* list : residents) {
      for (const auto& resident : *list) {
        // Another selection's checkpoint is no prefix of this prompt's.
        if (IsTerminal(resident) || !resident->cache_capture ||
            !resident->runner_request ||
            resident->runner_request.prefill_complete() ||
            resident->lora.Selection() != request->lora.Selection())
          continue;
        const auto other = resident->runner_request.prompt();
        const auto shared = static_cast<std::size_t>(
            std::ranges::mismatch(prompt, other).in1 - prompt.begin());
        if (shared <= common ||
            shared <= resident->runner_request.prefill_position())
          continue;
        const auto identity =
            request->CacheInputs()
                ? request->CacheInputs()->CacheIdentity(shared)
                : std::span<const std::uint8_t>{};
        if (!std::ranges::equal(
                identity, resident->runner_request.input_identity(shared)))
          continue;
        leader = resident;
        common = shared;
      }
    }
    if (leader == nullptr)
      return false;
    // A longer retained prefix, such as this conversation's previous turn,
    // already beats waiting for a peer.
    const auto cached =
        runner_pool->CachedPrefixTokens(prompt, request->CacheInputs());
    // A leader may have leased a deeper native frontier than a sibling can
    // restore. Share its next planned checkpoint even for a short suffix:
    // replaying generated tokens through prefill can change recurrent state.
    // Ordinary cold-prefix sharing retains its minimum-work threshold.
    const auto minimum_gain =
        leader->runner_request.cached_prompt_tokens() > cached
            ? std::size_t{1}
            : TextRunnerPool::Request::kSharedPrefixMinTokens;
    if (common < cached + minimum_gain)
      return false;
    const auto position = leader->runner_request.ShareCheckpoint(common);
    if (position < cached + minimum_gain)
      return false;
    request->prefix_leader = std::move(leader);
    request->prefix_position = position;
    request->prefix_wait_start = Clock::now();
    if (Logger::Enabled(LogLevel::kDebug)) {
      std::ostringstream line;
      line << "event=shared_prefix_wait id=" << request->id
           << " leader=" << request->prefix_leader->id << " tokens=" << position
           << " cached=" << cached << " prompt_tokens=" << prompt.size();
      Logger::Debug("cache", line.str());
    }
    return true;
  }

  /// Aligns a replayed answer to the frontier that sampled it. Admission runs
  /// after earlier requests on this scheduler committed their frontiers, so
  /// an immediate retry after a cancelled stream sees the cancelled frontier
  /// regardless of when its HTTP request arrived.
  void AlignToLiveFrontier(ScheduledRequest& request) const {
    const auto chat_template = std::exchange(request.align_frontier, {});
    if (!chat_template ||
        !runner_pool->AlignToLiveFrontier(
            request.prompt, request.prompt_context, request.lora.Selection(),
            request.cache_prefix_tokens, *chat_template))
      return;
    // The aligned prompt stays below the context; keep its output room.
    const auto context = runner_pool->runner().Descriptor().max_context;
    request.result.prompt_tokens = request.prompt.size();
    request.token_limit =
        std::min(request.token_limit, context - request.prompt.size());
  }

  /// A parked request resumes once its leader's checkpoint is retained, or
  /// once the leader can no longer publish it.
  [[nodiscard]] bool SharedPrefixSettled(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const auto& leader = request->prefix_leader;
    if (IsTerminal(leader) || !leader->runner_request ||
        leader->runner_request.prefill_complete() ||
        leader->runner_request.prefill_position() > request->prefix_position)
      return true;
    return leader->runner_request.prefill_position() ==
               request->prefix_position &&
           runner_pool->CachedPrefixTokens(request->prompt,
                                           request->CacheInputs()) >=
               request->prefix_position;
  }

  /// Drops stopped parked requests and releases settled ones in arrival
  /// order. Released requests are admitted before newer queued ones.
  void UpdateWaiting(std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
                     bool busy) {
    for (auto it = waiting.begin(); it != waiting.end();) {
      const auto& request = *it;
      if (CompleteIfStopped(request)) {
        it = waiting.erase(it);
        continue;
      }
      if (request->prefix_leader && SharedPrefixSettled(request)) {
        const double wait_ms = std::chrono::duration<double, std::milli>(
                                   Clock::now() - *request->prefix_wait_start)
                                   .count();
        request->result.shared_prefix_wait_ms = wait_ms;
        if (Logger::Enabled(LogLevel::kDebug)) {
          std::ostringstream line;
          line << "event=shared_prefix_ready id=" << request->id
               << " leader=" << request->prefix_leader->id
               << " tokens=" << request->prefix_position
               << " wait_ms=" << wait_ms;
          Logger::Debug("cache", line.str());
        }
        request->prefix_leader.reset();
      }
      // Read, or nothing left to wait for: restoring now stops no one.
      if (request->disk_warming &&
          (!busy || request->disk_warm->load(std::memory_order_acquire))) {
        request->disk_warming = false;
        if (Logger::Enabled(LogLevel::kInfo)) {
          std::ostringstream line;
          line << "event=disk_warm_wait request=" << request->id
               << " read=" << request->disk_warm->load() << " wait_ms="
               << std::chrono::duration<double, std::milli>(
                      Clock::now() - *request->disk_warm_start)
                      .count();
          Logger::Info("cache", line.str());
        }
        request->disk_warm.reset();
      }
      if (request->publication_waiting) {
        const auto pending = runner_pool->PendingPublication(
            request->prompt, request->CacheInputs(),
            request->publication.checkpoint_id);
        if (!pending) {
          // Published, failed or superseded: the matching job is no longer
          // pending. Its completion log carries this same checkpoint ID.
          EndPublicationWait(request, "not_pending");
        } else {
          request->publication = *pending;
          if (pending->Gain() <= TextPendingPublication::kMinimumGainTokens) {
            EndPublicationWait(request, "available");
          } else if (const auto limit =
                         publication_prefill.Limit(pending->Gain())) {
            // Better usable cache or faster recent prefill may shorten the
            // original deadline. Neither slower samples nor a new disk job
            // may extend it or restart this request's one publication wait.
            request->publication_wait_limit =
                std::min(request->publication_wait_limit, *limit);
            if (Clock::now() - *request->publication_wait_start >=
                request->publication_wait_limit) {
              request->publication_wait_exhausted = true;
              EndPublicationWait(
                  request, request->publication_wait_limit ==
                                   detail::PublicationWaitEstimate::kMaximumWait
                               ? "cap"
                               : "cost_bound");
            }
          } else {
            EndPublicationWait(request, "no_estimate");
          }
        }
      }
      ++it;
    }
  }

  [[nodiscard]] std::size_t QueuedCount() {
    const std::lock_guard lock(queue_mutex);
    return queued_count;
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopReleased(
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    const auto released =
        std::ranges::find_if(waiting, [](const auto& request) {
          return request->prefix_leader == nullptr &&
                 !request->publication_waiting && !request->memory_waiting &&
                 !request->disk_warming;
        });
    if (released == waiting.end())
      return {};
    auto request = std::move(*released);
    waiting.erase(released);
    return request;
  }

  // Shared session state (#715). A decoding request claims more tokens when
  // fewer than this many remain of its claim: more than a few decode rounds
  // between two checks.
  static constexpr std::size_t kStateLeadTokens = 1024;

  /// Reserves the tokens `request` claims at admission, reclaiming idle state
  /// when short; throws when `request` can never fit.
  [[nodiscard]] bool ReserveState(
      const std::shared_ptr<ScheduledRequest>& request) {
    if (request->state_ticket)
      return true;
    const auto tokens = runner_pool->StateClaimTokens(request->prompt.size(),
                                                      request->token_limit);
    if (!tokens)
      throw TextGenerationError(
          TextGenerationErrorCode::kInsufficientMemoryPermanent,
          "prompt has " + std::to_string(request->prompt.size()) +
              " tokens but the shared session state holds at most " +
              std::to_string(runner_pool->MaxPromptTokens()));
    auto ticket = runner_pool->ReserveState(
        *tokens, request->prompt, request->CacheInputs(), request->cache_prompt,
        request->cache_prefix_tokens, request->cache_capture);
    if (!ticket)
      return false;
    request->state_ticket = std::move(*ticket);
    return true;
  }

  static void LogStateWait(const ScheduledRequest& request,
                           std::string_view event) {
    std::ostringstream line;
    line << "event=" << event << " request=" << request.id << " prompt_tokens="
         << (request.runner_request ? request.runner_request.prompt_tokens()
                                    : request.prompt.size())
         << " generated_tokens=" << request.result.tokens.size()
         << " chargeable_bytes="
         << mem::StateLedger::Process().ChargeableBytes();
    if (request.memory_wait_start)
      line << " wait_ms="
           << std::chrono::duration<double, std::milli>(
                  Clock::now() - *request.memory_wait_start)
                  .count();
    Logger::Info("memory", line.str());
  }

  /// Gives memory waiters their state in arrival order: a later one never
  /// passes the oldest, so a long prompt is not starved by short ones. They
  /// wait as requests wait for a session, until their deadline: state frees
  /// as running requests end, and a waiter fits once nothing else runs
  /// (Submit refuses one that never would).
  void UpdateMemoryWaiters(
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    for (auto it = waiting.begin(); it != waiting.end();) {
      const auto request = *it;
      if (!request->memory_waiting || IsTerminal(request)) {
        ++it;
        continue;
      }
      try {
        if (ReserveState(request)) {
          LogStateWait(*request, "state_wait_end");
          request->memory_waiting = false;
          ++it;
          continue;
        }
        return;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        it = waiting.erase(it);
      }
    }
  }

  /// Keeps each decoding request's claim ahead of its position. A request
  /// whose claim cannot grow, even after reclaiming idle sessions' state,
  /// pauses in `paused` until state frees; paused requests resume first.
  void ExtendDecodeState(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& paused) {
    const std::size_t context = runner_pool->runner().Descriptor().max_context;
    const auto extend = [&](const std::shared_ptr<ScheduledRequest>& request) {
      const auto account = request->runner_request.state_account();
      if (!account)
        return true;
      const std::size_t prompt = request->runner_request.prompt_tokens();
      const std::size_t position = prompt + request->result.tokens.size();
      // Where this request ends: its token limit, or the context.
      const std::size_t end = std::min(context, prompt + request->token_limit);
      const std::size_t need = account->need_tokens();
      if (need >= end || need >= position + kStateLeadTokens)
        return true;
      return runner_pool->ExtendState(
          request->runner_request,
          std::min(end, position + TextRunnerPool::kStateDecodeTokens));
    };
    for (auto it = paused.begin(); it != paused.end();) {
      if (CompleteIfStopped(*it)) {
        it = paused.erase(it);
        continue;
      }
      if (extend(*it)) {
        LogStateWait(**it, "state_resumed");
        (*it)->memory_wait_start.reset();
        EnterRunnable(**it);
        (*it)->decode_due = true;
        decoding.push_back(std::move(*it));
        it = paused.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = decoding.begin(); it != decoding.end();) {
      if (extend(*it)) {
        ++it;
        continue;
      }
      (*it)->memory_wait_start = Clock::now();
      state_pauses.fetch_add(1, std::memory_order_relaxed);
      LogStateWait(**it, "state_paused");
      if (static_cast<std::size_t>(it - decoding.begin()) < ordinary_remaining)
        --ordinary_remaining;
      LeaveRunnable(**it);
      paused.push_back(std::move(*it));
      it = decoding.erase(it);
    }
  }

  /// When every running request is paused for state, none can free any:
  /// stop the most recently admitted one, retryably, so the others continue.
  void PreemptForState(std::deque<std::shared_ptr<ScheduledRequest>>& paused) {
    const auto youngest = std::ranges::max_element(
        paused, {}, [](const auto& request) { return request->id; });
    auto request = std::move(*youngest);
    paused.erase(youngest);
    state_preemptions.fetch_add(1, std::memory_order_relaxed);
    Metrics().request_preemptions.Add(1);
    LogStateWait(*request, "state_preempted");
    CompleteFailure(request,
                    std::make_exception_ptr(TextGenerationError(
                        TextGenerationErrorCode::kMemoryPressure,
                        "stopped to free shared session state for older "
                        "requests")));
  }

  void Admit(std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
             std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
             std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
             std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
             const std::stop_token& stop_token) {
    UpdateWaiting(waiting, !prefilling.empty() || !decoding.empty() ||
                               !capturing.empty());
    const bool shared_state = runner_pool->shared_state();
    if (shared_state)
      UpdateMemoryWaiters(waiting);
    const std::array<const std::deque<std::shared_ptr<ScheduledRequest>>*, 2>
        residents{&prefilling, &capturing};
    // Captures retain their runner lease until decoding resumes.
    while (!stop_token.stop_requested() &&
           prefilling.size() + decoding.size() + capturing.size() <
               runner_pool->capacity()) {
      auto request = PopReleased(waiting);
      if (request == nullptr) {
        // Parked followers already reserve a visible admission session. They
        // may resume in place, but new arrivals must respect those
        // reservations.
        if (prefilling.size() + decoding.size() + capturing.size() +
                waiting.size() >=
            runner_pool->capacity())
          return;
        request = PopQueued();
      }
      if (request == nullptr) {
        return;
      }
      try {
        if (CompleteIfStopped(request)) {
          continue;
        }
        AlignToLiveFrontier(*request);
        if (WaitForSharedPrefix(request, residents, waiting.size())) {
          waiting.push_back(std::move(request));
          continue;
        }
        if (request->cache_prompt && !request->publication_wait_start) {
          if (const auto pending = runner_pool->PendingPublication(
                  request->prompt, request->CacheInputs())) {
            request->publication = *pending;
            if (const auto limit = publication_prefill.Limit(pending->Gain())) {
              request->publication_wait_limit = *limit;
              request->publication_wait_start = Clock::now();
              request->publication_waiting = true;
              LogPublicationWait(request, "start");
              waiting.push_back(std::move(request));
              continue;
            }
            LogPublicationWait(request, "skip", "no_estimate");
          }
        }
        // A restore runs beside decoders and captures (RunBesideDecoders)
        // where its copies run on a copy engine and it would take
        // `beside_after` or longer, but holds up other prompts' prefill and
        // admission: when any wait or prefill, or the restore would stop
        // running work, read its files first so they proceed meanwhile.
        const bool running = !decoding.empty() || !capturing.empty();
        // Work that would stop running decoders this long or longer runs
        // beside them. The pool runs a restore's copies beside them only
        // with a copy engine, but its wait for a disk write always.
        const auto beside_after =
            running ? std::max(
                          scheduler_policy.restore_beside_decoders_after,
                          std::chrono::duration_cast<std::chrono::microseconds>(
                              DecodeRoundEstimate(decoding.size() +
                                                  capturing.size()) *
                              scheduler_policy.restore_beside_rounds))
                    : std::chrono::microseconds::max();
        const auto restore_beside_after =
            runner_pool->restores_beside_decode()
                ? beside_after
                : std::chrono::microseconds::max();
        if (request->cache_prompt && !request->disk_warm_start &&
            (!prefilling.empty() || running)) {
          const bool alone =
              prefilling.empty() && waiting.empty() && QueuedCount() == 0;
          request->disk_warm_start = Clock::now();
          if (auto warm = runner_pool->WarmDisk(
                  request->prompt, request->CacheInputs(),
                  request->cache_prefix_tokens,
                  alone ? restore_beside_after
                        : std::chrono::microseconds::max());
              warm && !warm->load(std::memory_order_acquire)) {
            request->disk_warm = std::move(warm);
            request->disk_warming = true;
            waiting.push_back(std::move(request));
            continue;
          }
        }

        // Shared session state: reserve the tokens this request may write,
        // or wait behind earlier waiters until they fit.
        if (shared_state && !request->state_ticket) {
          const bool behind = std::ranges::any_of(
              waiting,
              [](const auto& waiter) { return waiter->memory_waiting; });
          if (behind || !ReserveState(request)) {
            request->memory_waiting = true;
            request->memory_wait_start = Clock::now();
            state_waits.fetch_add(1, std::memory_order_relaxed);
            LogStateWait(*request, "state_wait");
            waiting.push_back(std::move(request));
            continue;
          }
        }

        const std::weak_ptr<ScheduledRequest> weak_request = request;
        // A restore's copies use restore streams only, and a wait for a disk
        // write uses none, so running decoders keep stepping while they run.
        TextRunnerPool::RestoreCopyRunner beside_decoders;
        if (beside_after != std::chrono::microseconds::max())
          beside_decoders = [&](std::chrono::microseconds estimate,
                                const std::function<void()>& copies) {
            if (estimate < beside_after)
              copies();
            else
              RunBesideDecoders(copies, decoding, capturing);
          };
        request->runner_request = runner_pool->Acquire(
            std::move(request->prompt), request->sampling,
            [weak_request, stop_token] {
              const auto request = weak_request.lock();
              return stop_token.stop_requested() || request == nullptr ||
                     CancellationRequested(request) ||
                     DeadlineExceeded(request);
            },
            std::move(request->prompt_context), request->cache_prompt,
            request->cache_prefix_tokens, request->stop_at_eos,
            request->cache_persist,
            request->state_ticket ? &*request->state_ticket : nullptr,
            beside_decoders,
            // A publication wait that ran out already decided how long its
            // write is worth: admission does not wait for it again. One
            // released for a small remaining gain (`available`) or without an
            // estimate leaves the decision to the cache's own cost bound.
            request->publication_wait_exhausted
                ? request->publication.checkpoint_id
                : 0,
            request->cache_capture, request->lora);
        // What the session did not claim returns to the budget.
        request->state_ticket.reset();
        // Each admission may restore or capture a checkpoint of its own.
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!request->runner_request) {
          CompleteCancelled(request);
          continue;
        }

        request->result.component_cache =
            request->runner_request.component_cache_metrics();
        request->result.cache_hit = request->runner_request.cache_hit();
        const auto lookup = request->runner_request.cache_lookup();
        request->result.cache_miss_reason = lookup.miss_reason;
        request->result.cache_common_prefix_tokens =
            lookup.common_prefix_tokens;
        request->result.cache_checkpoint_tokens = lookup.checkpoint_tokens;
        request->result.cached_prompt_tokens =
            request->runner_request.cached_prompt_tokens();
        auto& metrics = Metrics();
        metrics.logical_prompt_tokens.Add(request->result.prompt_tokens);
        if (request->cache_prompt) {
          metrics.prefix_cache_queries.Add(request->result.prompt_tokens);
          metrics.prefix_cache_hits.Add(
              std::min(request->result.cached_prompt_tokens,
                       request->result.prompt_tokens));
        }
        request->live_cached_prompt_tokens.store(
            request->result.cached_prompt_tokens, std::memory_order_relaxed);
        request->result.cache_restore_bytes =
            request->runner_request.cache_restore_bytes();
        request->result.cache_restore_ms =
            request->runner_request.cache_restore_ms();
        request->result.cache_disk_hit =
            request->runner_request.cache_disk_hit();
        request->result.incremental_prefill_supported =
            incremental_prefill_supported;
        request->result.queue_ms = std::chrono::duration<double, std::milli>(
                                       Clock::now() - request->request_start)
                                       .count();
        metrics.queue_seconds.Observe(request->result.queue_ms / 1e3);
        request->result.resident_requests_at_admission =
            prefilling.size() + decoding.size() + capturing.size() + 1;
        EnterRunnable(*request);
        PublishAdmission(request);
        PublishPromptProgress(request);
        request->phase.store(TextRequestPhase::kAdmitted,
                             std::memory_order_release);
        request->phase.store(request->runner_request.prefill_complete()
                                 ? TextRequestPhase::kDecodeReady
                                 : TextRequestPhase::kPrefilling,
                             std::memory_order_release);
        if (request->runner_request.prefill_complete()) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          // The policy picks the order; it ages from here.
          request->prefill_mark = prefilled_tokens;
          prefilling.push_back(std::move(request));
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
  }

  void AccountPrefillStep(const std::shared_ptr<ScheduledRequest>& request,
                          const TextPrefillStep& step, double step_ms) {
    request->result.prefill_ms += step_ms;
    request->result.prefill_tokens += step.consumed_tokens;
    request->live_prefill_tokens.store(request->result.prefill_tokens,
                                       std::memory_order_relaxed);
    Metrics().prompt_tokens.Add(step.consumed_tokens);
    prefilled_tokens += step.consumed_tokens;
    ++request->result.prefill_chunks;
    request->result.max_prefill_chunk_tokens = std::max(
        request->result.max_prefill_chunk_tokens, step.consumed_tokens);
    LogPrefillProgress(request, step.consumed_tokens, step_ms);
    PublishPromptProgress(request);
  }

  void StepPrefill(const std::shared_ptr<ScheduledRequest>& request,
                   const sched::PrefillWork& work,
                   const PrefillYield& yield = {}) {
    const bool decoder_runnable = work.beside_decoders;
    const bool peer_waiting = work.peer_waiting;
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kPrefilling,
                           std::memory_order_release);
      const std::size_t budget =
          work.max_tokens.value_or(request->runner_request.prompt_tokens());
      if ((decoder_runnable || runner_pool->capacity() > 1) &&
          !incremental_prefill_supported) {
        request->result.prefill_fallback_reason =
            "incremental_prefill_unavailable";
      }
      const auto start = Clock::now();
      const std::size_t rounds_before = yield_rounds;
      const double yield_ms_before = yield_ms;
      const std::size_t depth = request->runner_request.prefill_position();
      const auto step =
          request->runner_request.Prefill(budget, work.layer_groups, yield);
      request->result.prefill_yield_rounds += yield_rounds - rounds_before;
      if (yield_rounds != rounds_before)
        request->result.max_prefill_layer_groups = std::max(
            request->result.max_prefill_layer_groups, work.layer_groups);
      // Decode rounds between layer groups count as the decoders' time, not
      // this prompt's.
      const double step_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count() -
          (yield_ms - yield_ms_before);
      AccountPrefillStep(request, step, step_ms);
      if (!decoder_runnable && !peer_waiting)
        publication_prefill.Observe(step.consumed_tokens, step_ms);
      // A pass costs the same beside decoders, whose rounds between its
      // groups are not counted in it.
      publication_prefill.ObserveContext(step.consumed_tokens, depth, step_ms);

      if (decoder_runnable) {
        ++request->result.active_decode_prefill_chunks;
        ++consecutive_active_prefill_chunks;
        request->result.max_consecutive_active_prefill_chunks =
            std::max(request->result.max_consecutive_active_prefill_chunks,
                     consecutive_active_prefill_chunks);
      } else {
        consecutive_active_prefill_chunks = 0;
      }

      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(step.decode_ready ? TextRequestPhase::kDecodeReady
                                             : TextRequestPhase::kPrefilling,
                           std::memory_order_release);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  /// The chosen request and the peers that share one pass with it, in queue
  /// order, or empty when the unit must stay unsplit for decoders (it runs
  /// with layer groups) or fewer than two requests fit. A shared pass cannot
  /// yield between layer groups, so it never widens one that does. Beside
  /// decoders, the policy sized the unit for the chosen request alone, so a
  /// peer joins only while the serial rate puts the whole pass within the
  /// decoders' wait target; it overestimates a shared pass whose shares are
  /// wide, and a short share deep in a long context pays attention for the
  /// pace of a few tokens, which the per-token rate does not price.
  std::vector<std::shared_ptr<ScheduledRequest>> BatchPrefillMembers(
      const std::deque<std::shared_ptr<ScheduledRequest>>& queue,
      std::size_t first, std::size_t budget, bool beside_decoders) {
    std::vector<std::shared_ptr<ScheduledRequest>> members;
    if (budget == 0 || first >= queue.size())
      return members;
    const std::size_t cap = runner_pool->BatchPrefillRows();
    std::size_t rows = 0;
    for (std::size_t index = first; index < queue.size() && members.size() < 8;
         ++index) {
      const auto& request = queue[index];
      // A pass reads one set of weights: a peer with a different adapter
      // selection must run on its own.
      if (!members.empty() && !members.front()->lora.Compatible(request->lora))
        continue;
      const std::size_t chunk =
          request->runner_request.BatchPrefillChunk(budget);
      // The policy chose the first request: when it cannot join, it runs
      // alone. Peers that ran instead would requeue behind it and leave it
      // at the front, skipped again every round.
      if (chunk == 0 && index == first)
        return {};
      if (chunk == 0)
        continue;
      // The first share sizes the pass: if it alone does not fit, this unit
      // runs alone, as it would have without a batch.
      if (members.empty() && chunk > cap)
        return {};
      if (rows + chunk > cap)
        continue;
      if (beside_decoders && !members.empty()) {
        // A short remainder attends over its whole context for a few tokens,
        // which the per-token rate does not price. The policy splits the
        // chosen request for it, and a shared pass cannot split: a peer the
        // policy would have split must not widen this one.
        const auto& peer = request->runner_request;
        const std::size_t position = peer.prefill_position();
        if (!sched::SharedPassFitsDecoderWait(
                publication_prefill, rows + chunk, position,
                peer.prompt_tokens() - position, policy.options().unit_tokens))
          continue;
      }
      rows += chunk;
      members.push_back(request);
    }
    if (members.size() < 2)
      members.clear();
    return members;
  }

  void StepPrefillBatch(
      std::span<const std::shared_ptr<ScheduledRequest>> members,
      const sched::PrefillWork& work, std::size_t budget) {
    std::vector<std::shared_ptr<ScheduledRequest>> live;
    for (const auto& member : members) {
      if (!CompleteIfStopped(member))
        live.push_back(member);
    }
    if (live.size() < 2) {
      if (!live.empty())
        StepPrefill(live.front(), work);
      return;
    }
    std::vector<TextRunnerPool::Request*> requests;
    requests.reserve(live.size());
    for (const auto& member : live) {
      if ((work.beside_decoders || runner_pool->capacity() > 1) &&
          !incremental_prefill_supported) {
        member->result.prefill_fallback_reason =
            "incremental_prefill_unavailable";
      }
      member->phase.store(TextRequestPhase::kPrefilling,
                          std::memory_order_release);
      requests.push_back(&member->runner_request);
    }
    const auto start = Clock::now();
    std::vector<TextPrefillStep> steps;
    try {
      steps = runner_pool->PrefillBatch(requests, budget);
    } catch (const std::invalid_argument&) {
      // The group no longer fits one pass (nothing was fed): run the front
      // request alone and let the rest keep their queue places.
      for (const auto& member : live)
        if (member->result.prefill_fallback_reason.empty())
          member->result.prefill_fallback_reason = "shared_prefill_unavailable";
      StepPrefill(live.front(), work);
      return;
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& member : live) {
        if (!CompleteIfStopped(member))
          CompleteFailure(member, failure);
      }
      return;
    }
    const double step_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    // A shared pass reads the weights once for several prompts, so its rows
    // arrive together and no single request's progress line shows it.
    if (Logger::Enabled(LogLevel::kInfo)) {
      try {
        std::size_t rows = 0;
        for (const auto& step : steps)
          rows += step.consumed_tokens;
        std::ostringstream line;
        line << "pass=shared requests=" << live.size() << " rows=" << rows
             << " pass_tps=" << TokensPerSecond(rows, step_ms);
        Logger::Info("prefill_plan", line.str());
      } catch (...) {
      }
    }
    // The rate sizes serial passes (layer groups, publication waits); a
    // shared pass reads its weights once for several prompts and would make
    // a serial pass look cheaper than it is.
    for (std::size_t index = 0; index < live.size(); ++index) {
      const auto& member = live[index];
      AccountPrefillStep(member, steps[index], step_ms);
    }
    if (work.beside_decoders) {
      ++consecutive_active_prefill_chunks;
    } else {
      consecutive_active_prefill_chunks = 0;
    }
    for (std::size_t index = 0; index < live.size(); ++index) {
      const auto& member = live[index];
      if (work.beside_decoders) {
        ++member->result.active_decode_prefill_chunks;
        member->result.max_consecutive_active_prefill_chunks =
            std::max(member->result.max_consecutive_active_prefill_chunks,
                     consecutive_active_prefill_chunks);
      }
      if (CompleteIfStopped(member))
        continue;
      member->phase.store(steps[index].decode_ready
                              ? TextRequestPhase::kDecodeReady
                              : TextRequestPhase::kPrefilling,
                          std::memory_order_release);
    }
  }

  [[nodiscard]] std::optional<Clock::time_point> PrepareDecode(
      const std::shared_ptr<ScheduledRequest>& request) {
    if (CompleteIfStopped(request)) {
      return std::nullopt;
    }

    if (request->advance_pending) {
      if (!request->runner_request.PreparePromptSnapshot()) {
        request->decode_waits_for_capture = true;
        return std::nullopt;
      }
      request->advance_pending = false;
      if (skip_final_advance &&
          request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
        return std::nullopt;
      }
      // Snapshot capture and work for other requests are outside this step.
      return Clock::now();
    }
    // A multi-token step that then waited for its prompt snapshot may have
    // published a previewed token or stop already (PrepareFirstSnapshot).
    if (request->preview_stops && !PrepareFirstSnapshot(request))
      return std::nullopt;
    request->phase.store(TextRequestPhase::kDecoding,
                         std::memory_order_release);
    const auto decode_start = Clock::now();
    const auto selection = request->runner_request.SelectNext();
    if (request->preview_token && request->preview_token != selection.token)
      throw std::runtime_error("first-token preview disagrees with decoding");
    if (selection.stop) {
      PublishTerminalLogprobs(request, selection.logprobs);
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return std::nullopt;
    }

    if (!PublishDecodedSelection(request, selection)) {
      return std::nullopt;
    }
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return std::nullopt;
    }
    request->advance_pending = true;
    return PrepareDecode(request);
  }

  const DecodedLogprobs* RetainLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (!values)
      return nullptr;
    auto decoded =
        request->logprob_decoder.DecodeToken(*values, [&](auto token) {
          return runner_pool->runner().Decode(std::span(&token, 1));
        });
    // Metadata is bounded by the token budget, not the text byte limit: at
    // top_logprobs 20 that limit would end a default request near 600 tokens.
    request->result.logprobs.push_back(std::move(decoded));
    return &request->result.logprobs.back();
  }

  void PublishTerminalLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (const auto* decoded = RetainLogprobs(request, values))
      if (!PublishPiece(request, {}, decoded))
        throw TextGenerationError(TextGenerationErrorCode::kOutputBackpressure,
                                  "logprobs exceed buffered output limit");
  }

  [[nodiscard]] bool PublishSelection(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeSelection& selection) {
    if (selection.piece.size() >
        request->max_output_bytes - request->generated_output_bytes) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputLimit,
                          "text generation output byte limit exceeded")));
      return false;
    }
    const auto now = Clock::now();
    if (!request->previous_token.has_value()) {
      request->result.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - request->request_start)
                                    .count();
      Metrics().first_token_seconds.Observe(request->result.ttft_ms / 1e3);
    } else {
      const auto inter_token = now - *request->previous_token;
      Metrics().inter_token_seconds.Observe(
          std::chrono::duration<double>(inter_token).count());
      request->inter_token_total += inter_token;
      request->result.max_inter_token_ms = std::max(
          request->result.max_inter_token_ms,
          std::chrono::duration<double, std::milli>(inter_token).count());
      ++request->inter_token_samples;
    }
    request->previous_token = now;
    request->generated_output_bytes += selection.piece.size();
    const auto* logprobs = RetainLogprobs(request, selection.logprobs);
    request->result.tokens.push_back(selection.token);
    if (incremental_text_is_exact) {
      auto& ends = request->result.piece_ends;
      ends.push_back((ends.empty() ? 0 : ends.back()) + selection.piece.size());
    }
    request->live_generated_tokens.store(request->result.tokens.size(),
                                         std::memory_order_relaxed);
    Metrics().gen_tokens.Add(1);
    const auto piece = request->stop_filter.enabled()
                           ? request->stop_filter.Push(selection.piece)
                           : selection.piece;
    if ((!piece.empty() || !request->stop_filter.enabled() || logprobs) &&
        !PublishPiece(request, piece, logprobs)) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputBackpressure,
                          "text generation buffered output limit exceeded")));
      return false;
    }
    if (incremental_text_is_exact) {
      request->result.text += piece;
    }
    if (request->stop_filter.stopped())
      request->result.stop_sequence = request->stop_filter.matched_sequence();
    if (CompleteIfStopped(request)) {
      return false;
    }
    return true;
  }

  void FinishAdvanced(const std::shared_ptr<ScheduledRequest>& request,
                      Clock::time_point decode_start) {
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    LogDecodeProgress(request);
    if (CompleteIfStopped(request)) {
      return;
    }
    if (request->result.tokens.size() >= request->token_limit) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
    }
  }

  /// Advances a token that PrepareDecode published and then deferred.
  /// Returns whether the request can keep decoding.
  [[nodiscard]] bool AdvancePending(
      const std::shared_ptr<ScheduledRequest>& request) {
    try {
      const auto decode_start = PrepareDecode(request);
      if (!decode_start.has_value())
        return false;
      request->runner_request.Advance();
      FinishAdvanced(request, *decode_start);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request))
        CompleteFailure(request, failure);
      return false;
    }
    return !IsTerminal(request);
  }

  void StepDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    if (multi_token_decode || (constrained_multi_token_decode &&
                               request->runner_request.greedy_constrained())) {
      // A batched plain advance can defer a published token for snapshot
      // capture. The multi-token step rejects a pending token, so advance it
      // first, as the plain path below does through PrepareDecode.
      if (request->advance_pending && !AdvancePending(request))
        return;
      StepMultiTokenDecode(request);
      return;
    }
    try {
      const auto decode_start = PrepareDecode(request);
      if (!decode_start.has_value()) {
        return;
      }
      request->runner_request.Advance();
      FinishAdvanced(request, *decode_start);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  void StepMultiTokenDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      if (!PrepareFirstSnapshot(request))
        return;
      const auto decode_start = Clock::now();
      const std::size_t remaining =
          request->token_limit - request->result.tokens.size() +
          (request->preview_token.has_value() ? 1 : 0);
      const auto step = request->runner_request.DecodeStep(remaining);
      request->result.draft_rounds += step.draft_rounds;
      request->result.draft_tokens += step.draft_tokens;
      request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      request->result.lookup_tokens += step.lookup_tokens;
      request->result.lookup_accepted_tokens += step.lookup_accepted_tokens;

      CheckPreviewResult(request, step);
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(request, selection)) {
          return;
        }
        if (request->stop_filter.stopped())
          break;
      }

      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      LogDecodeProgress(request);
      if (request->stop_filter.stopped()) {
        CompleteSuccess(request,
                        TextGenerationBackend::FinishReason::kStopSequence);
        return;
      }
      if (step.stop) {
        PublishTerminalLogprobs(request, step.terminal_logprobs);
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
        return;
      }
      if (request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
      }
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  bool PrepareFirstSnapshot(const std::shared_ptr<ScheduledRequest>& request) {
    if (request->result.tokens.empty() && !request->preview_stops) {
      const auto preview_start = Clock::now();
      const auto preview = request->runner_request.PreviewFirstToken();
      if (preview && !preview->stop) {
        if (!PublishSelection(request, *preview))
          return false;
        request->preview_token = preview->token;
      }
      if (preview && preview->stop)
        PublishTerminalLogprobs(request, preview->logprobs);
      request->preview_stops = preview && preview->stop;
      request->result.decode_ms += std::chrono::duration<double, std::milli>(
                                       Clock::now() - preview_start)
                                       .count();
      LogDecodeProgress(request);
    }
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return false;
    }
    if (!request->runner_request.PreparePromptSnapshot()) {
      request->decode_waits_for_capture = true;
      return false;
    }
    if (request->preview_stops) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return false;
    }
    return !CompleteIfStopped(request);
  }

  static void CheckPreviewResult(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeStep& step) {
    if (request->preview_token &&
        (step.selections.empty() ||
         step.selections.front().token != *request->preview_token)) {
      throw std::runtime_error("first-token preview disagrees with decoding");
    }
  }

  bool PublishDecodedSelection(const std::shared_ptr<ScheduledRequest>& request,
                               const TextDecodeSelection& selection) {
    if (request->preview_token) {
      request->preview_token.reset();
      return true;
    }
    return PublishSelection(request, selection);
  }

  void StepDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    const auto selected_plan = runner_pool->SelectDecodePlan(requests.size());
    if (batched_multi_token_decode &&
        (batched_multi_token_decode_max_width == 0 ||
         selected_plan.physical_width <=
             batched_multi_token_decode_max_width)) {
      StepMultiTokenDecodeBatch(requests);
      return;
    }
    if (requests.size() == 1) {
      StepDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      try {
        const auto decode_start = PrepareDecode(request);
        if (decode_start.has_value()) {
          prepared.push_back({
              .request = request,
              .decode_start = *decode_start,
          });
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      try {
        prepared.front().request->runner_request.Advance();
        FinishAdvanced(prepared.front().request, prepared.front().decode_start);
      } catch (...) {
        CompleteFailure(prepared.front().request, std::current_exception());
      }
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        if (CompleteIfStopped(item.request))
          continue;
        try {
          item.request->runner_request.Advance();
          FinishAdvanced(item.request, item.decode_start);
        } catch (...) {
          CompleteFailure(item.request, std::current_exception());
        }
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    runner_requests.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
    }
    std::vector<std::exception_ptr> failures;
    try {
      failures = runner_pool->AdvanceBatch(runner_requests, plan);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      return;
    }

    // Classify every failed lane before committing a successful peer: its
    // snapshot/commit may also touch the context that just failed.
    for (auto& failure : failures) {
      if (failure)
        failure = ClassifyFailure(std::move(failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    const std::string execution_plan =
        "batched-w" + std::to_string(plan.physical_width);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      const auto& item = prepared[i];
      if (failures[i]) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failures[i], true);
        continue;
      }
      try {
        item.request->result.physical_execution_width = std::max(
            item.request->result.physical_execution_width, plan.physical_width);
        item.request->result.execution_plan = execution_plan;
        FinishAdvanced(item.request, item.decode_start);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
  }

  void StepMultiTokenDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    if (requests.size() == 1) {
      StepMultiTokenDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
      std::size_t remaining;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      if (CompleteIfStopped(request)) {
        continue;
      }
      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      try {
        if (!PrepareFirstSnapshot(request))
          continue;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      prepared.push_back({
          .request = request,
          .decode_start = Clock::now(),
          .remaining = request->token_limit - request->result.tokens.size() +
                       (request->preview_token.has_value() ? 1 : 0),
      });
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      StepMultiTokenDecode(prepared.front().request);
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        StepMultiTokenDecode(item.request);
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    std::vector<std::size_t> max_tokens;
    runner_requests.reserve(prepared.size());
    max_tokens.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
      max_tokens.push_back(item.remaining);
    }

    std::vector<TextDecodeStep> steps;
    try {
      steps = runner_pool->DecodeBatch(runner_requests, max_tokens, plan);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      return;
    }

    for (auto& step : steps) {
      if (step.failure)
        step.failure = ClassifyFailure(std::move(step.failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      const auto& item = prepared[index];
      if (CompleteIfStopped(item.request))
        continue;
      const auto& step = steps[index];
      if (step.failure) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, step.failure, true);
        continue;
      }
      if (step.execution_plan.physical_width >=
          item.request->result.physical_execution_width) {
        item.request->result.physical_execution_width =
            step.execution_plan.physical_width;
        item.request->result.execution_plan =
            step.execution_plan.kind == TextExecutionPlanKind::kBatched
                ? "batched-w" +
                      std::to_string(step.execution_plan.physical_width)
                : (runner_pool->capacity() == 1 ? "serial-c1"
                                                : "serial-fallback");
      }
      item.request->result.draft_rounds += step.draft_rounds;
      item.request->result.draft_tokens += step.draft_tokens;
      item.request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      item.request->result.lookup_tokens += step.lookup_tokens;
      item.request->result.lookup_accepted_tokens +=
          step.lookup_accepted_tokens;

      bool published = true;
      try {
        CheckPreviewResult(item.request, step);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
        continue;
      }
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(item.request, selection)) {
          published = false;
          break;
        }
        if (item.request->stop_filter.stopped())
          break;
      }
      item.request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    item.decode_start)
              .count();
      LogDecodeProgress(item.request);
      if (!published || IsTerminal(item.request)) {
        continue;
      }
      try {
        if (item.request->stop_filter.stopped()) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStopSequence);
        } else if (step.stop) {
          PublishTerminalLogprobs(item.request, step.terminal_logprobs);
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStop);
        } else if (item.request->result.tokens.size() >=
                   item.request->token_limit) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLength);
        }
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
  }

  static void MarkAllDecodersDue(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    for (const auto& request : decoding) {
      request->decode_due = true;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopDecoder(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      bool require_due) {
    const std::size_t candidates = decoding.size();
    for (std::size_t index = 0; index < candidates; ++index) {
      auto request = std::move(decoding.front());
      decoding.pop_front();
      if (!require_due || request->decode_due) {
        return request;
      }
      decoding.push_back(std::move(request));
    }
    auto request = std::move(decoding.front());
    decoding.pop_front();
    return request;
  }

  /// One decode work unit: a batch from the front of `decoding`, in turn.
  template<bool Grouped>
  void RunDecodeUnit(const sched::DecodeWork& decode,
                     std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
                     std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
                     std::size_t* yield_remaining = nullptr) {
    std::vector<std::shared_ptr<ScheduledRequest>> batch;
    if constexpr (Grouped) {
      auto& round = yield_remaining ? *yield_remaining : ordinary_remaining;
      detail::TakeCompatibleDecoders(
          decoding, round, decode.candidates, batch,
          [&](const auto& r) { return !decode.due_only || r->decode_due; },
          [](const auto& a, const auto& b) {
            return a->lora.Compatible(b->lora);
          },
          [&](std::size_t n) {
            return runner_pool->SelectDecodePlan(n).physical_width;
          });
      for (const auto& row : batch) {
        row->decode_due = false;
        row->decode_waits_for_capture = false;
      }
    } else {
      const auto plan = runner_pool->SelectDecodePlan(decode.candidates);
      const auto batch_size =
          plan.kind == TextExecutionPlanKind::kBatched
              ? std::min(decode.candidates, plan.physical_width)
              : 1;
      batch.reserve(batch_size);
      for (std::size_t index = 0; index < batch_size; ++index) {
        auto request = PopDecoder(decoding, decode.due_only);
        request->decode_due = false;
        request->decode_waits_for_capture = false;
        batch.push_back(std::move(request));
      }
      if (yield_remaining)
        *yield_remaining -= batch_size;
    }
    const auto batch_size = batch.size();
    const auto start = Clock::now();
    try {
      StepDecodeBatch(batch);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& request : batch)
        CompleteFailure(request, failure);
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        Clock::now() - start);
    std::size_t attempted = batch_size;
    for (auto& request : batch) {
      if (request->decode_waits_for_capture)
        --attempted;
      if (!IsTerminal(request)) {
        // Even if the capture became ready after the skipped step, put the
        // request through ResumeCaptured, which restores its due flag.
        if (request->decode_waits_for_capture ||
            request->runner_request.SnapshotPending()) {
          LeaveRunnable(*request);
          capturing.push_back(std::move(request));
        } else {
          decoding.push_back(std::move(request));
        }
      }
    }
    if (attempted != 0)
      last_decode_unit = {elapsed, attempted};
  }

  /// Moves requests whose capture has finished back to their queue. Without
  /// `prefilling` (inside a pass), a prompt's capture stays in `capturing`.
  void ResumeCaptured(
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>* prefilling) {
    for (std::size_t count = capturing.size(); count != 0; --count) {
      auto request = std::move(capturing.front());
      capturing.pop_front();
      if (request->runner_request.SnapshotPending() ||
          (prefilling == nullptr &&
           !request->runner_request.prefill_complete())) {
        capturing.push_back(std::move(request));
        continue;
      }
      progress.fetch_add(1, std::memory_order_relaxed);
      if (!CompleteIfStopped(request)) {
        EnterRunnable(*request);
        if (request->runner_request.prefill_complete()) {
          // Its capture already waited through peer prefill. Resume it
          // before another bounded chunk, as for any due decoder.
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          prefilling->push_back(std::move(request));
        }
      }
    }
  }

  /// How long `decoders` take to step once, from the last decode unit: a
  /// restore beside them waits for the round in progress when it finishes.
  [[nodiscard]] std::chrono::microseconds DecodeRoundEstimate(
      std::size_t decoders) const {
    const auto& [time, batch] = last_decode_unit;
    if (batch == 0)
      return {};
    return time * static_cast<long>((decoders + batch - 1) / batch);
  }

  /// Runs `work` on its own thread while this thread steps decoders, until
  /// it returns; rethrows what it threw. Only an admission's restore copies
  /// and its wait for disk writes come here: they touch no executor stream
  /// (cache::RestoreCopyRunner, ComponentTextCache::Acquire).
  void RunBesideDecoders(
      const std::function<void()>& work,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) {
    std::mutex mutex;
    std::condition_variable finished;
    bool done = false;
    std::exception_ptr error;
    std::thread worker([&] {
      try {
        // Also held around a wait for disk writes, which copies nothing: on
        // this thread, which leases no stream, it only makes
        // CopyingBesideDecode() true.
        const cache::BesideDecodeScope beside;
        work();
      } catch (...) {
        error = std::current_exception();
      }
      const std::lock_guard lock(mutex);
      done = true;
      finished.notify_one();
    });
    const auto is_done = [&] {
      const std::lock_guard lock(mutex);
      return done;
    };
    while (!is_done()) {
      const auto rounds = yield_rounds;
      RunYieldRound(decoding, capturing);
      if (yield_rounds != rounds)
        continue;
      // Nothing to decode: wait, but look again soon in case a capture
      // finished and its request can decode.
      std::unique_lock lock(mutex);
      finished.wait_for(lock, std::chrono::milliseconds(1),
                        [&] { return done; });
    }
    worker.join();
    if (error)
      std::rethrow_exception(error);
  }

  template<bool Grouped>
  bool StepYieldUnit(std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
                     std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
                     std::size_t& remaining) {
    if constexpr (Grouped) {
      detail::RetireStoppedDecoders(
          decoding, remaining, remaining,
          [&](const auto& r) { return CompleteIfStopped(r); });
      if (!remaining)
        return false;
      if (!active_lora_residents)
        return StepYieldUnit<false>(decoding, capturing, remaining);
    }
    decoding_view.clear();
    for (std::size_t index = 0; index < remaining; ++index)
      decoding_view.push_back(
          {.due = decoding[index]->decode_due,
           .started = !decoding[index]->result.tokens.empty()});
    const auto unit = policy.BetweenGroups(decoding_view);
    if (!unit)
      return false;
    RunDecodeUnit<Grouped>(*unit, decoding, capturing, &remaining);
    return true;
  }

  /// Between two layer groups of a prompt pass, the prompt's request is in no
  /// queue: this round only decodes. Every decoder steps once, in batches of
  /// at most the profile's width, as every due decoder does between ordinary
  /// prefill chunks. Nothing is admitted or prefilled. A decoder whose
  /// capture has finished rejoins the round; a prompt's capture waits until
  /// the pass ends.
  void RunYieldRound(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) noexcept {
    try {
      ResumeCaptured(capturing, decoding, nullptr);
      if (decoding.empty())
        return;
      progress.fetch_add(1, std::memory_order_relaxed);
      ordinary_remaining = 0;
      ++yield_rounds;
      const auto start = Clock::now();
      struct AddTime {
        Clock::time_point start;
        double& total;
        ~AddTime() {
          total +=
              std::chrono::duration<double, std::milli>(Clock::now() - start)
                  .count();
        }
      } add_time{start, yield_ms};
      // Stepped requests move to the back. Blocked captures leave this
      // round and rejoin as due when the next round resumes captures.
      std::size_t remaining = decoding.size();
      if (active_lora_residents) {
        while (remaining && !decoding.empty() && active_lora_residents)
          if (!StepYieldUnit<true>(decoding, capturing, remaining))
            return;
      }
      while (remaining && !decoding.empty())
        if (!StepYieldUnit<false>(decoding, capturing, remaining))
          break;
    } catch (...) {
      // Decode failures complete their own requests; nothing reaches the
      // prompt's pass.
    }
  }

  void CancelRemaining(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) noexcept {
    std::vector<std::shared_ptr<ScheduledRequest>> remaining_queued;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      remaining_queued.reserve(queued_count);
      for (auto& client : queued_clients) {
        std::move(client.requests.begin(), client.requests.end(),
                  std::back_inserter(remaining_queued));
      }
      queued_clients.clear();
      SetQueuedCountLocked(0);
    }
    for (const auto& request : remaining_queued) {
      CompleteCancelled(request);
    }
    for (const auto& request : prefilling) {
      CompleteCancelled(request);
    }
    for (const auto& request : decoding) {
      CompleteCancelled(request);
    }
    for (const auto& request : waiting) {
      CompleteCancelled(request);
    }
    prefilling.clear();
    decoding.clear();
    waiting.clear();
  }

  // `next` is the prefilling row the policy picks (Policy::NextPrefill).
  template<bool Grouped>
  bool PrepareDecodeBatch(
      const std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      const std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::size_t next) {
    const auto residents = prefilling.size() + decoding.size();
    if (!multi_token_decode || residents < 2 || prefilling.empty())
      return false;
    if constexpr (!Grouped) {
      if (runner_pool->SelectDecodePlan(residents).kind !=
          TextExecutionPlanKind::kBatched)
        return false;
      for (const auto& row : prefilling)
        row->runner_request.PrepareBatchExecution();
      for (const auto& row : decoding)
        row->runner_request.PrepareBatchExecution();
      return true;
    }

    const auto prepare = [&](const auto& row) {
      const auto compatible = [&](const auto& other) {
        return row->lora.Compatible(other->lora);
      };
      const auto peers = std::ranges::count_if(prefilling, compatible) +
                         std::ranges::count_if(decoding, compatible);
      if (peers < 2 || runner_pool->SelectDecodePlan(peers).kind !=
                           TextExecutionPlanKind::kBatched)
        return false;
      row->runner_request.PrepareBatchExecution();
      return true;
    };
    const auto& chosen = prefilling[next];
    bool chosen_prepared = false;
    for (const auto& row : prefilling)
      if (prepare(row) && row == chosen)
        chosen_prepared = true;
    for (const auto& row : decoding)
      prepare(row);
    // A future batch of prefills cannot use the due decoder's current turn.
    return chosen_prepared &&
           std::ranges::any_of(decoding, [&](const auto& ready) {
             return ready->decode_due && chosen->lora.Compatible(ready->lora);
           });
  }

  template<bool Grouped>
  void StepReadyQueues(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
      std::size_t waiting) {
    progress.fetch_add(1, std::memory_order_relaxed);
    prefilling_view.clear();
    for (const auto& request : prefilling)
      prefilling_view.push_back(
          {.remaining_tokens = request->runner_request.prompt_tokens() -
                               request->runner_request.prefill_position(),
           .position = request->runner_request.prefill_position(),
           .waited_tokens = prefilled_tokens - request->prefill_mark -
                            request->result.prefill_tokens,
           .arrival = request->id});
    const bool forming_batch = PrepareDecodeBatch<Grouped>(
        prefilling, decoding,
        prefilling.empty() ? 0 : policy.NextPrefill(prefilling_view));
    decoding_view.clear();
    for (const auto& request : decoding)
      decoding_view.push_back({.due = request->decode_due,
                               .started = !request->result.tokens.empty()});
    const auto work =
        policy.Next({.prefilling = prefilling_view,
                     .decoding = decoding_view,
                     .capturing = !capturing.empty(),
                     .forming_batch = forming_batch,
                     .after_decode = consecutive_active_prefill_chunks == 0,
                     .admission_open = prefilling.size() + decoding.size() +
                                           capturing.size() + waiting <
                                       runner_pool->capacity()},
                    publication_prefill);

    if (const auto* decode = std::get_if<sched::DecodeWork>(&work)) {
      RunDecodeUnit<Grouped>(*decode, decoding, capturing);
      return;
    }

    const auto& prefill = std::get<sched::PrefillWork>(work);
    const auto requeue = [&](std::shared_ptr<ScheduledRequest> request) {
      if (IsTerminal(request))
        return;
      if (request->runner_request.SnapshotPending()) {
        LeaveRunnable(*request);
        capturing.push_back(std::move(request));
      } else if (request->runner_request.prefill_complete()) {
        request->decode_due = true;
        decoding.push_back(std::move(request));
      } else {
        prefilling.push_back(std::move(request));
      }
    };
    const std::size_t budget =
        prefill.max_tokens.value_or(policy.options().profile.pass_tokens);
    auto members = !Grouped && prefill.layer_groups == 1
                       ? BatchPrefillMembers(prefilling, prefill.request,
                                             budget, prefill.beside_decoders)
                       : std::vector<std::shared_ptr<ScheduledRequest>>{};
    if (members.size() >= 2) {
      for (const auto& member : members) {
        const auto it = std::find(prefilling.begin(), prefilling.end(), member);
        prefilling.erase(it);
      }
      StepPrefillBatch(members, prefill, budget);
      for (auto& member : members)
        requeue(std::move(member));
      if (prefill.beside_decoders)
        MarkAllDecodersDue(decoding);
      return;
    }
    const auto chosen =
        prefilling.begin() + static_cast<std::ptrdiff_t>(prefill.request);
    auto request = std::move(*chosen);
    prefilling.erase(chosen);
    StepPrefill(request, prefill,
                prefill.layer_groups > 1
                    ? PrefillYield([&] { RunYieldRound(decoding, capturing); })
                    : PrefillYield());
    requeue(std::move(request));
    if (prefill.beside_decoders)
      MarkAllDecodersDue(decoding);
  }

  void Run(const std::stop_token& stop_token) noexcept {
    std::deque<std::shared_ptr<ScheduledRequest>> prefilling;
    std::deque<std::shared_ptr<ScheduledRequest>> decoding;
    std::deque<std::shared_ptr<ScheduledRequest>> capturing;
    // Cold requests waiting for a resident prefill of their shared prefix,
    // and requests waiting for shared session state (#715).
    std::deque<std::shared_ptr<ScheduledRequest>> waiting;
    // Decoding requests whose shared state cannot grow yet (#715).
    std::deque<std::shared_ptr<ScheduledRequest>> paused;
    const bool shared_state = runner_pool->shared_state();
    while (!stop_token.stop_requested()) {
      if (device_lost.load(std::memory_order_acquire))
        break;
      loop_working.store(true, std::memory_order_relaxed);
      ProcessQueuedCancellations();

      ResumeCaptured(capturing, decoding, &prefilling);
      // Running requests keep their state before new ones take any.
      if (shared_state)
        ExtendDecodeState(decoding, paused);
      Admit(prefilling, decoding, capturing, waiting, stop_token);
      // One prompt alone with free sessions and nothing to decode waits a
      // moment for simultaneous arrivals: a shared prefill pass reads the
      // weights once for every prompt in it, and an arrival that misses this
      // window pays a pass of its own. Only before its first chunk, and only
      // when that chunk could be shared: later chunks of a long prompt, and
      // a prompt that cannot join, gain nothing from waiting.
      if (prefilling.size() == 1 && decoding.empty() && capturing.empty() &&
          runner_pool->BatchPrefillRows() != 0 &&
          prefilling.size() + waiting.size() < runner_pool->capacity() &&
          prefilling.front()->result.prefill_chunks == 0 &&
          prefilling.front()->runner_request.BatchPrefillChunk(
              policy.options().profile.pass_tokens) != 0) {
        std::unique_lock<std::mutex> lock(queue_mutex);
        const auto deadline = std::chrono::steady_clock::now() + kPrefillGather;
        // Keep waiting for further arrivals until the window closes or the
        // free sessions are spoken for.
        while (queued_count + prefilling.size() < runner_pool->capacity() &&
               !stop_token.stop_requested()) {
          if (queue_condition.wait_until(lock, deadline) ==
              std::cv_status::timeout)
            break;
        }
        lock.unlock();
        Admit(prefilling, decoding, capturing, waiting, stop_token);
      }
      if (device_lost.load(std::memory_order_acquire))
        break;
      if (active_lora_residents) {
        auto stopped = [&](const auto& r) { return CompleteIfStopped(r); };
        std::erase_if(prefilling, stopped);
        detail::RetireStoppedDecoders(decoding, ordinary_remaining,
                                      decoding.size(), stopped);
        if (active_lora_residents) {
          StepReadyQueues<true>(prefilling, decoding, capturing,
                                waiting.size());
          continue;
        }
      }
      if (!paused.empty() && prefilling.empty() && decoding.empty() &&
          capturing.empty()) {
        PreemptForState(paused);
        progress.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      if (prefilling.empty() && decoding.empty()) {
        std::unique_lock<std::mutex> lock(queue_mutex);
        const auto wake = [&] {
          return stop_token.stop_requested() || stopping ||
                 (queued_count != 0 &&
                  capturing.size() + waiting.size() < runner_pool->capacity());
        };
        if (capturing.empty() && waiting.empty()) {
          // Idle: the pool returns memory only running work holds, on going
          // idle and about once a second while idle, since another process
          // may need memory at any time. The device is probed every
          // device_probe_interval.
          const auto idle = [&] {
            lock.unlock();
            try {
              runner_pool->Idle();
            } catch (...) {
              // Keeping that memory until the next request is still correct.
            }
            lock.lock();
          };
          const auto tick = std::min<std::chrono::milliseconds>(
              scheduler_policy.device_probe_interval,
              scheduler_policy.idle_interval);
          auto next_probe = std::chrono::steady_clock::now() +
                            scheduler_policy.device_probe_interval;
          if (!wake())
            idle();
          // Only the idle wait has a timer. Arrival interrupts it immediately;
          // no clock checks or device polling are added to active work units.
          while (!wake()) {
            loop_working.store(false, std::memory_order_relaxed);
            const bool woken = queue_condition.wait_for(lock, tick, wake);
            progress.fetch_add(1, std::memory_order_relaxed);
            loop_working.store(true, std::memory_order_relaxed);
            if (woken)
              break;
            if (std::chrono::steady_clock::now() >= next_probe) {
              lock.unlock();
              try {
                if (runner_pool->runner().PollDevice() ==
                    TextModelRunner::DeviceProbeStatus::kLost)
                  MarkDeviceLost("idle device probe failed");
              } catch (...) {
                // An inconclusive probe must not kill a usable model.
              }
              lock.lock();
              next_probe = std::chrono::steady_clock::now() +
                           scheduler_policy.device_probe_interval;
              if (device_lost.load(std::memory_order_acquire))
                break;
            }
            if (!wake())
              idle();
          }
        } else
          queue_condition.wait_for(lock, std::chrono::milliseconds(1), wake);
        continue;
      }

      StepReadyQueues<false>(prefilling, decoding, capturing, waiting.size());
    }
    for (auto& request : capturing)
      decoding.push_back(std::move(request));
    for (auto& request : paused)
      decoding.push_back(std::move(request));
    CancelRemaining(prefilling, decoding, waiting);
  }

  std::shared_ptr<TextRunnerPool> runner_pool;
  /// How long a lone prompt waits for simultaneous arrivals before its
  /// pass. Shorter than a pass by three orders of magnitude; a request that
  /// misses it costs one pass of weight reads.
  static constexpr std::chrono::milliseconds kPrefillGather{1};
  // Only runnable rows affect decode grouping. Captures and paused rows
  // rejoin when their executor can take another turn.
  std::size_t active_lora_residents{};
  std::size_t ordinary_remaining{};
  TextSchedulerPolicy scheduler_policy;
  sched::Policy policy;
  // Reused by every work-unit decision.
  std::vector<sched::PrefillingRequest> prefilling_view;
  std::vector<sched::DecodingRequest> decoding_view;
  // Decode rounds run between layer groups, or beside restore copies, since
  // startup.
  std::size_t yield_rounds{0};
  // Time those rounds took, which their prompt's pass excludes.
  double yield_ms{0};
  // The last decode unit's time and batch size.
  std::pair<std::chrono::microseconds, std::size_t> last_decode_unit{};
  detail::PublicationWaitEstimate publication_prefill;
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<PromptBudget> prompt_budget =
      std::make_shared<PromptBudget>();
  std::shared_ptr<SessionTable> sessions;
  bool incremental_prefill_supported{false};
  bool skip_final_advance{false};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  bool constrained_multi_token_decode{false};
  bool batched_multi_token_decode{false};
  std::size_t batched_multi_token_decode_max_width{0};
  mutable std::mutex queue_mutex;
  std::condition_variable queue_condition;
  std::deque<PendingClient> queued_clients;
  std::size_t queued_count{0};
  bool stopping{false};
  std::atomic<bool> device_lost{false};
  const std::exception_ptr device_lost_failure =
      std::make_exception_ptr(TextGenerationError(
          TextGenerationErrorCode::kDeviceLost, kDeviceLostMessage));
  std::vector<std::shared_ptr<ScheduledRequest>> device_lost_requests;
  std::size_t consecutive_active_prefill_chunks{0};
  // Prompt tokens prefilled since startup; prompts age by others' share.
  std::size_t prefilled_tokens{0};
  std::atomic<std::uint64_t> next_request_id{1};
  // Written by the scheduler thread and read by the stall monitor. `progress`
  // advances when a request is admitted, a work unit starts, a pending
  // capture completes or an idle wait returns; `loop_working` is false only
  // inside that idle wait. A loop that only polls a capture which never
  // completes makes no progress.
  std::atomic<std::uint64_t> progress{0};
  std::atomic<bool> loop_working{false};
  // Shared session state events (#715), for /metrics.
  std::atomic<std::uint64_t> state_waits{0};
  std::atomic<std::uint64_t> state_pauses{0};
  std::atomic<std::uint64_t> state_preemptions{0};
  std::jthread worker;
  std::jthread stall_monitor;
};

TextGenerationScheduler::Request::Request() = default;

TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextGenerationScheduler::Request::~Request() {
  Cancel();
}

TextGenerationScheduler::Request::Request(Request&&) noexcept = default;

TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&& other) noexcept {
  if (this != &other) {
    Cancel();
    impl_ = std::move(other.impl_);
  }
  return *this;
}

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr && impl_->request != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->request->id : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? impl_->request->phase.load(std::memory_order_acquire)
               : TextRequestPhase::kTerminal;
}

#ifdef GUFO_CACHE_TESTING
bool SnapshotPendingForTesting(
    const TextGenerationScheduler::Request& request) {
  return request && request.impl_->request->runner_request.SnapshotPending();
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

  bool deliver_pieces = true;
  // Only streams with a start consumer use the queue deadline.
  bool started = !on_start || !impl_->request->publish_token_pieces;
  bool consumer_cancelled = false;
  std::exception_ptr callback_failure;
  Result result;
  std::exception_ptr scheduler_failure;

  while (true) {
    OutputPiece piece;
    std::optional<TextGenerationBackend::PromptProgress> progress;
    bool start = false;
    bool has_piece = false;
    bool terminal = false;
    {
      std::unique_lock<std::mutex> lock(impl_->request->output_mutex);
      const auto ready = [&] {
        return impl_->request->terminal ||
               (!started && impl_->request->admitted) ||
               impl_->request->pending_progress.has_value() ||
               !impl_->request->output_pieces.empty();
      };
      if (started) {
        impl_->request->output_condition.wait(lock, ready);
      } else {
        // A request still queued at the deadline also starts, so transport
        // keepalives can run while it waits.
        const bool woke = impl_->request->output_condition.wait_until(
            lock, impl_->request->stream_start_deadline, ready);
        // Admission precedes this request's progress and output, even when
        // it also failed before the consumer woke.
        start = !woke || impl_->request->admitted;
      }
      if (start) {
        // Delivered below, before any progress or output.
      } else if (impl_->request->pending_progress.has_value()) {
        progress = std::exchange(impl_->request->pending_progress, {});
      } else if (!impl_->request->output_pieces.empty()) {
        has_piece = true;
        const std::size_t piece_bytes =
            QueuedPieceCost(impl_->request->output_pieces.front());
        piece = std::move(impl_->request->output_pieces.front());
        impl_->request->output_pieces.pop_front();
        impl_->request->buffered_output_bytes -= piece_bytes;
        impl_->request->output_budget->Release(piece_bytes);
      } else if (impl_->request->terminal) {
        result = impl_->request->result;
        scheduler_failure = impl_->request->failure;
        terminal = true;
      }
    }

    const auto deliver = [&](const auto& callback, const auto& value) {
      try {
        if (!callback(value)) {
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
    if (start) {
      started = true;
      if (deliver_pieces)
        deliver([&](bool) { return on_start(); }, true);
      continue;
    }
    if (progress.has_value() && deliver_pieces && on_progress) {
      deliver(on_progress, *progress);
    }
    if (has_piece && deliver_pieces && on_token) {
      if (impl_->trace.has_value())
        impl_->trace->piece_ends.push_back(
            (impl_->trace->piece_ends.empty()
                 ? 0
                 : impl_->trace->piece_ends.back()) +
            piece.text.size());
      deliver(on_token, TokenPiece(piece.text, piece.logprobs ? &*piece.logprobs
                                                              : nullptr));
    }
    if (terminal) {
      break;
    }
  }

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
  if (*this && !IsTerminal(impl_->request)) {
    impl_->request->cancellation_requested.store(true,
                                                 std::memory_order_release);
  }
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
  return impl_->device_lost.load(std::memory_order_acquire);
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  return impl_->SessionSnapshot();
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->output_budget->buffered_bytes.load(std::memory_order_relaxed);
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->output_budget->max_buffered_bytes.load(
      std::memory_order_relaxed);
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
  const auto used =
      impl_->prompt_budget->reserved_bytes.load(std::memory_order_relaxed);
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
  return TextGenerationBackend::SharedState{
      .max_prompt_tokens = pool.MaxPromptTokens(),
      .shared_bytes = ledger.PromiseCap(),
      .charged_bytes = ledger.ChargedBytes(),
      .reclaimable_bytes = pool.ReclaimableStateBytes(),
      .waits = impl_->state_waits.load(std::memory_order_relaxed),
      .pauses = impl_->state_pauses.load(std::memory_order_relaxed),
      .preemptions = impl_->state_preemptions.load(std::memory_order_relaxed),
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

  auto request = std::make_shared<ScheduledRequest>();
  request->stop_filter = StopSequenceFilter(std::move(metadata.stop_sequences));
  request->id = impl_->next_request_id.fetch_add(1, std::memory_order_relaxed);
  request->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  request->result.prompt_tokens = prompt.size();
  request->result.token_metrics_recorded = true;
  request->result.client_id = request->client_id;
  request->result.requested_logical_concurrency =
      impl_->runner_pool->capacity();
  request->result.execution_plan =
      impl_->runner_pool->capacity() == 1 ? "serial-c1" : "serial-fallback";
  request->prompt = std::move(prompt);
  request->prompt_context = std::move(metadata.prompt_context);
  request->lora =
      RequestLora(std::move(metadata.lora), request->prompt_context.get());
  request->cache_prompt = metadata.cache_prompt;
  request->cache_persist = metadata.cache_persist;
  request->cache_capture = metadata.cache_capture;
  request->cache_prefix_tokens = metadata.cache_prefix_tokens;
  // A client replays the previous answer as text, and the next prompt's
  // tokenization of it need not match the sampled tokens (#1154). Comparing
  // that text needs exact per-token decoding. A prompt context with image
  // positions decides at admission whether it can move them (#1539).
  if (metadata.cache_prompt && impl_->incremental_text_is_exact)
    request->align_frontier = metadata.chat_template;
  request->stop_at_eos = metadata.stop_at_eos;
  request->requested_max_tokens = max_tokens;
  request->token_limit =
      max_tokens > 0 ? std::min(max_tokens, available) : available;
  // Shared session state (#715): a request ends where the shared state ends,
  // as at the context; one that cannot hold its prompt is refused for good.
  if (impl_->runner_pool->shared_state()) {
    const std::size_t max_prompt = impl_->runner_pool->MaxPromptTokens();
    if (request->prompt.size() > max_prompt)
      throw TextGenerationError(
          TextGenerationErrorCode::kInsufficientMemoryPermanent,
          "prompt has " + std::to_string(request->prompt.size()) +
              " tokens but the shared session state holds at most " +
              std::to_string(max_prompt));
    request->token_limit =
        std::min(request->token_limit, max_prompt + 1 - request->prompt.size());
  }
  request->sampling = sampling;
  request->external_cancellation = is_cancelled;
  request->publish_token_pieces = publish_token_pieces;
  request->publish_prompt_progress =
      publish_token_pieces && metadata.return_progress;
  request->request_start = metadata.request_start;
  request->stream_start_deadline =
      request->request_start + impl_->scheduler_policy.stream_start_delay;
  request->deadline = metadata.deadline;
  if (!request->deadline.has_value() &&
      impl_->scheduler_policy.request_timeout.count() > 0) {
    const auto timeout = impl_->scheduler_policy.request_timeout;
    const auto remaining = Clock::time_point::max() - request->request_start;
    request->deadline =
        timeout >
                std::chrono::duration_cast<std::chrono::milliseconds>(remaining)
            ? Clock::time_point::max()
            : request->request_start + timeout;
  }
  request->max_output_bytes =
      impl_->scheduler_policy.max_output_bytes_per_request;
  request->max_buffered_output_bytes =
      impl_->scheduler_policy.max_buffered_output_bytes_per_request;
  request->output_budget = impl_->output_budget;
  request->sessions = impl_->sessions;

  // Decoded before the enqueue below hands the prompt to the scheduler thread.
  std::optional<GenerationTrace> trace;
  if (Trace::Enabled()) {
    trace = StartGenerationTrace(*request, impl_->runner_pool->runner(),
                                 metadata.initial_output_state);
  }

  // A refusal is reported and thrown after the lock below is released.
  // Admission-line inputs are snapshotted under the queue mutex and the
  // messages are assembled after the unlock: the timestamp and stderr write
  // behind Logger::Debug must not serialize every other Submit() behind this
  // one. The counters are the only mutable state read; `client_id`, the
  // limits and the submit depths written below are never rewritten by the
  // worker thread, and the refused request was never enqueued, so nothing
  // else can observe them in between.
  bool refused = false;
  TextGenerationErrorCode refusal_code = TextGenerationErrorCode::kQueueFull;
  std::string refusal_message;
  std::string_view refusal_reason;  // empty when the request was admitted
  std::optional<std::size_t> refusal_required_bytes;
  std::optional<std::size_t> refusal_remaining_bytes;
  std::size_t decision_queued = 0;
  std::size_t decision_client_queued = 0;
  // Snapshot for the admission log: once the block below unlocks, the
  // scheduler thread owns the request and moves `prompt` out of it, so any
  // later read of the vector would race even though the shared_ptr survives.
  std::size_t admitted_prompt_tokens = 0;
  const auto reserve_prompt = [&] {
    // Sample outstanding promises before host headroom: a request can commit
    // its rows and release its charge during the sample without freeing them.
    const auto outstanding =
        impl_->prompt_budget->reserved_bytes.load(std::memory_order_acquire);
    const auto budget =
        admission_claim.prompt_admission_available_bytes
            ? std::min(*prompt_budget_bytes,
                       admission_claim.prompt_admission_available_bytes())
            : *prompt_budget_bytes;
    std::size_t remaining = 0;
    if (!impl_->prompt_budget->TryReserve(
            *prompt_state_bytes, budget, remaining,
            admission_claim.prompt_admission_available_bytes ? outstanding
                                                             : 0)) {
      refusal_remaining_bytes = remaining;
      return false;
    }
    // Own the reservation before queue creation or any other allocation can
    // throw. The request destructor rolls back every failed enqueue.
    request->prompt_state_bytes = *prompt_state_bytes;
    request->prompt_budget = impl_->prompt_budget;
    return true;
  };
  // Sampled before the queue lock: it reads /proc/meminfo.
  const auto host_shortfall = impl_->runner_pool->AdmissionShortfall();
  {
    const std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    if (impl_->stopping) {
      throw TextGenerationError(TextGenerationErrorCode::kSchedulerStopping,
                                "text generation scheduler is stopping");
    }
    if (impl_->device_lost.load(std::memory_order_acquire)) {
      throw TextGenerationError(TextGenerationErrorCode::kDeviceLost,
                                kDeviceLostMessage);
    }
    // Queued requests take free sessions first. A zero limit still allows
    // a free session and refuses work that would have to wait (#1206).
    const std::size_t free_sessions = impl_->FreeSessions();
    if (impl_->queued_count >= free_sessions &&
        impl_->queued_count - free_sessions >=
            impl_->scheduler_policy.max_pending_requests) {
      refused = true;
      refusal_code = TextGenerationErrorCode::kQueueFull;
      refusal_message = "text generation pending queue is full";
      refusal_reason = "queue_full";
      decision_queued = impl_->queued_count;
    } else {
      auto client = std::find_if(
          impl_->queued_clients.begin(), impl_->queued_clients.end(),
          [&](const PendingClient& pending) {
            return pending.client_id == request->client_id;
          });
      const std::size_t client_queued =
          client != impl_->queued_clients.end() ? client->requests.size() : 0;
      if (client_queued >= free_sessions &&
          client_queued - free_sessions >=
              impl_->scheduler_policy.max_pending_requests_per_client) {
        refused = true;
        refusal_code = TextGenerationErrorCode::kClientQueueFull;
        refusal_message = "text generation client pending queue is full";
        refusal_reason = "client_quota";
        decision_queued = impl_->queued_count;
        decision_client_queued = client_queued;
      } else if (host_shortfall) {
        // Other processes left the host short of its reserve. New work would
        // only deepen it; once running work finishes, the idle scheduler
        // gives RAM-cache memory back (#932).
        refused = true;
        refusal_code = TextGenerationErrorCode::kInsufficientMemory;
        refusal_message = "the host is " + std::to_string(*host_shortfall) +
                          " bytes short of its memory reserve; retry once "
                          "other processes free memory";
        refusal_reason = "insufficient_memory";
        refusal_required_bytes = *host_shortfall;
        refusal_remaining_bytes = 0;
        decision_queued = impl_->queued_count;
      } else if (prompt_state_bytes.has_value() && !reserve_prompt()) {
        refused = true;
        refusal_code = TextGenerationErrorCode::kInsufficientMemory;
        refusal_message = "prompt state requires " +
                          std::to_string(*prompt_state_bytes) +
                          " host bytes but only " +
                          std::to_string(*refusal_remaining_bytes) + " remain";
        refusal_reason = "insufficient_memory";
        refusal_required_bytes = *prompt_state_bytes;
        decision_queued = impl_->queued_count;
      } else {
        const bool new_client = client == impl_->queued_clients.end();
        if (new_client) {
          impl_->queued_clients.push_back({
              .client_id = request->client_id,
              .requests = {},
          });
          client = std::prev(impl_->queued_clients.end());
        }
        decision_queued = impl_->queued_count + 1;
        decision_client_queued = client->requests.size() + 1;
        request->result.queue_depth_at_submit = decision_queued;
        request->result.client_queue_depth_at_submit = decision_client_queued;
        admitted_prompt_tokens = request->prompt.size();
        try {
          client->requests.push_back(request);
        } catch (...) {
          if (new_client)
            impl_->queued_clients.erase(client);
          throw;
        }
        impl_->SetQueuedCountLocked(impl_->queued_count + 1);
      }
    }
  }
  if (refused) {
    if (Logger::Enabled(LogLevel::kDebug)) {
      const bool quota = refusal_reason == "client_quota";
      std::string detail =
          "event=admission_refused reason=" + std::string(refusal_reason) +
          " queued=" + std::to_string(decision_queued);
      if (quota) {
        detail += " client_queued=" + std::to_string(decision_client_queued);
      }
      if (refusal_reason == "insufficient_memory") {
        detail += " required_bytes=" +
                  std::to_string(refusal_required_bytes.value_or(0)) +
                  " remaining_bytes=" +
                  std::to_string(refusal_remaining_bytes.value_or(0));
      } else {
        detail +=
            " limit=" +
            std::to_string(
                quota ? impl_->scheduler_policy.max_pending_requests_per_client
                      : impl_->scheduler_policy.max_pending_requests);
      }
      detail += " client_id=" + request->client_id;
      Logger::Debug("scheduler", detail);
    }
    throw TextGenerationError(refusal_code, refusal_message,
                              refusal_required_bytes, refusal_remaining_bytes);
  }
  impl_->queue_condition.notify_one();
  // Emitted after the notification, not between the enqueue and it: these
  // lines allocate, and a failure there would throw out of Submit for a
  // request the scheduler is already running. The counters are the locals
  // snapshotted above; every other value read here is immutable after Submit
  // set it up, so the worker thread cannot interleave with this line's reads.
  if (Logger::Enabled(LogLevel::kDebug)) {
    Logger::Debug(
        "scheduler",
        "event=admitted request=" + std::to_string(request->id) +
            " client_id=" + request->client_id +
            " queued=" + std::to_string(decision_queued) +
            " client_queued=" + std::to_string(decision_client_queued) +
            " prompt_tokens=" + std::to_string(admitted_prompt_tokens) +
            " max_tokens=" + std::to_string(request->token_limit));
  }
  auto handle = std::make_unique<Request::Impl>(std::move(request));
  handle->trace = std::move(trace);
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
