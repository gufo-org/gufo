#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#include "src/runtime/cache/streaming.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/generation_metrics.hpp"

namespace gufo::server::detail {
namespace {

using std::chrono::microseconds;

// Shared session state (#715). A decoding request claims more tokens when
// fewer than this many remain of its claim: more than a few decode rounds
// between two checks.
constexpr std::size_t kStateLeadTokens = 1024;

// What a client's cancellation check threw on a cache or runner thread, until
// the runner's check rethrows it there.
thread_local std::exception_ptr watch_failure;

SchedulerHost& Host(void* context) {
  return *static_cast<SchedulerHost*>(context);
}

SchedulerLane& Lane(void* lane) {
  return *static_cast<SchedulerLane*>(lane);
}

GufoSchedulerBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string_view View(GufoSchedulerBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

/// The status of `call`, which returns nothing or whether it did its work. An
/// exception goes to `failure`.
template<class F>
std::int32_t Status(std::exception_ptr& failure, F&& call) noexcept {
  try {
    if constexpr (std::is_void_v<std::invoke_result_t<F>>)
      std::forward<F>(call)();
    else if (!std::forward<F>(call)())
      return GUFO_SCHEDULER_NO;
    return GUFO_SCHEDULER_YES;
  } catch (...) {
    failure = std::current_exception();
    return GUFO_SCHEDULER_FAILED;
  }
}

void Release(void* lane) noexcept {
  delete static_cast<SchedulerLane*>(lane);
}

std::int32_t Cancelled(void* lane, bool watching) noexcept {
  auto& self = Lane(lane);
  return Status(watching ? watch_failure : self.failure, [&] {
    return self.external_cancellation && self.external_cancellation();
  });
}

std::exception_ptr Error(GufoSchedulerReason reason) {
  const auto error = [](TextGenerationErrorCode code, const char* message) {
    return std::make_exception_ptr(TextGenerationError(code, message));
  };
  switch (reason) {
    case GUFO_SCHEDULER_REASON_DEADLINE:
      return error(TextGenerationErrorCode::kDeadlineExceeded,
                   "text generation request deadline exceeded");
    case GUFO_SCHEDULER_REASON_OUTPUT_LIMIT:
      return error(TextGenerationErrorCode::kOutputLimit,
                   "text generation output byte limit exceeded");
    case GUFO_SCHEDULER_REASON_BACKPRESSURE:
      return error(TextGenerationErrorCode::kOutputBackpressure,
                   "text generation buffered output limit exceeded");
    case GUFO_SCHEDULER_REASON_LOGPROBS_BACKPRESSURE:
      return error(TextGenerationErrorCode::kOutputBackpressure,
                   "logprobs exceed buffered output limit");
    case GUFO_SCHEDULER_REASON_DEVICE_LOST:
      return error(TextGenerationErrorCode::kDeviceLost, kDeviceLostMessage);
    case GUFO_SCHEDULER_REASON_MEMORY_PRESSURE:
      return error(TextGenerationErrorCode::kMemoryPressure,
                   "stopped to free shared session state for older requests");
    case GUFO_SCHEDULER_REASON_PREVIEW_MISMATCH:
      return std::make_exception_ptr(
          std::runtime_error("first-token preview disagrees with decoding"));
    case GUFO_SCHEDULER_REASON_INTERNAL:
      break;
  }
  return std::make_exception_ptr(
      std::runtime_error("text generation scheduler failed internally"));
}

void Fail(void* lane, GufoSchedulerReason reason) noexcept {
  Lane(lane).failure = Error(reason);
}

// A GPU reset leaves this process's device context permanently unusable, and
// every later work unit then fails with a raw driver message. The scheduler
// asks only after a model failure and between work units, so the probe never
// overlaps its own GPU work.
bool DeviceUsable(void* context, void* lane,
                  GufoSchedulerBytes* reason) noexcept {
  auto& self = Lane(lane);
  try {
    self.text = "unknown failure";
    try {
      if (!self.failure)
        return true;
      std::rethrow_exception(self.failure);
    } catch (const TextGenerationError&) {
      return true;
    } catch (const std::exception& error) {
      self.text = error.what();
    } catch (...) {
      // A non-standard exception keeps the generic reason.
    }
    if (Host(context).pool->runner().DeviceUsable())
      return true;
    *reason = Bytes(self.text);
    return false;
  } catch (...) {
    return true;
  }
}

std::int32_t AlignPrompt(void* context, void* lane, std::size_t* prompt_tokens,
                         std::size_t* max_prompt_tokens) noexcept {
  auto& self = Lane(lane);
  auto& pool = *Host(context).pool;
  return Status(self.failure, [&] {
    if (!pool.AlignToLiveFrontier(self.prompt, self.prompt_context,
                                  self.lora.Selection(),
                                  self.cache_prefix_tokens, self.chat_template))
      return false;
    *prompt_tokens = self.prompt.size();
    *max_prompt_tokens = pool.MaxPromptTokens();
    return true;
  });
}

std::int32_t SharedTokens(void* lane, void* resident,
                          std::size_t* tokens) noexcept {
  auto& self = Lane(lane);
  const auto& other = Lane(resident);
  *tokens = 0;
  return Status(self.failure, [&] {
    // Another selection's checkpoint is no prefix of this prompt's.
    if (!other.cache_capture || !other.runner_request ||
        other.runner_request.prefill_complete() ||
        other.lora.Selection() != self.lora.Selection())
      return;
    const std::span<const TextRunnerToken> prompt(self.prompt);
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(prompt, other.runner_request.prompt()).in1 -
        prompt.begin());
    if (shared <= other.runner_request.prefill_position())
      return;
    const auto identity = self.CacheInputs()
                              ? self.CacheInputs()->CacheIdentity(shared)
                              : std::span<const std::uint8_t>{};
    if (std::ranges::equal(identity,
                           other.runner_request.input_identity(shared)))
      *tokens = shared;
  });
}

std::int32_t CachedTokens(void* context, void* lane,
                          std::size_t* tokens) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    *tokens =
        Host(context).pool->CachedPrefixTokens(self.prompt, self.CacheInputs());
  });
}

std::int32_t ShareCheckpoint(void* lane, std::size_t tokens,
                             std::size_t* position) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    *position = self.runner_request.ShareCheckpoint(tokens);
  });
}

std::int32_t PendingPublication(
    void* context, void* lane, std::uint64_t checkpoint_id,
    GufoSchedulerPublication* publication) noexcept {
  auto& self = Lane(lane);
  auto& host = Host(context);
  return Status(self.failure, [&] {
    const auto pending = host.pool->PendingPublication(
        self.prompt, self.CacheInputs(), checkpoint_id);
    if (!pending)
      return false;
    const auto limit = host.prefill_rate.Limit(pending->Gain());
    *publication = {
        .checkpoint_id = pending->checkpoint_id,
        .available_tokens = pending->available_tokens,
        .pending_tokens = pending->pending_tokens,
        .limit_ms = limit ? limit->count() : -1.0,
        .worthwhile =
            pending->Gain() > TextPendingPublication::kMinimumGainTokens,
        .capped = limit && *limit == PublicationWaitEstimate::kMaximumWait,
    };
    return true;
  });
}

std::int32_t WarmDisk(void* context, void* lane,
                      std::int64_t beside_after_us) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    self.disk_warm = Host(context).pool->WarmDisk(
        self.prompt, self.CacheInputs(), self.cache_prefix_tokens,
        microseconds(beside_after_us));
    return self.disk_warm && !self.disk_warm->load(std::memory_order_acquire);
  });
}

bool DiskWarm(void* lane) noexcept {
  const auto& warm = Lane(lane).disk_warm;
  return !warm || warm->load(std::memory_order_acquire);
}

std::int32_t ReserveState(void* context, void* lane,
                          std::size_t token_limit) noexcept {
  auto& self = Lane(lane);
  auto& pool = *Host(context).pool;
  return Status(self.failure, [&] {
    if (self.state_ticket)
      return true;
    const auto tokens = pool.StateClaimTokens(self.prompt.size(), token_limit);
    if (!tokens)
      throw TextGenerationError(
          TextGenerationErrorCode::kInsufficientMemoryPermanent,
          "prompt has " + std::to_string(self.prompt.size()) +
              " tokens but the shared session state holds at most " +
              std::to_string(pool.MaxPromptTokens()));
    self.state_ticket = pool.ReserveState(
        *tokens, self.prompt, self.CacheInputs(), self.cache_prompt,
        self.cache_prefix_tokens, self.cache_capture);
    return self.state_ticket.has_value();
  });
}

std::int32_t ExtendState(void* context, void* lane, std::size_t generated,
                         std::size_t token_limit) noexcept {
  auto& self = Lane(lane);
  auto& pool = *Host(context).pool;
  return Status(self.failure, [&] {
    const auto account = self.runner_request.state_account();
    if (!account)
      return true;
    const std::size_t prompt = self.runner_request.prompt_tokens();
    const std::size_t position = prompt + generated;
    // Where this request ends: its token limit, or the context.
    const std::size_t end = std::min<std::size_t>(
        pool.runner().Descriptor().max_context, prompt + token_limit);
    const std::size_t need = account->need_tokens();
    if (need >= end || need >= position + kStateLeadTokens)
      return true;
    return pool.ExtendState(
        self.runner_request,
        std::min(end, position + TextRunnerPool::kStateDecodeTokens));
  });
}

std::uint64_t StateBytes(void* /*context*/) noexcept {
  return mem::StateLedger::Process().ChargeableBytes();
}

/// Runs `work` on its own thread while this thread steps decoders, until it
/// returns; rethrows what it threw. Only an admission's restore copies and its
/// wait for disk writes come here: they touch no executor stream
/// (cache::RestoreCopyRunner, ComponentTextCache::Acquire).
void RunBesideDecoders(const std::function<void()>& work,
                       const GufoSchedulerRound& round) {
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
    if (round.run(round.context))
      continue;
    // Nothing to decode: wait, but look again soon in case a capture
    // finished and its request can decode.
    std::unique_lock lock(mutex);
    finished.wait_for(lock, std::chrono::milliseconds(1), [&] { return done; });
  }
  worker.join();
  if (error)
    std::rethrow_exception(error);
}

std::int32_t Admit(void* context, void* lane, const GufoSchedulerAdmit* admit,
                   GufoSchedulerAdmission* admission) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    const std::shared_ptr<GufoSchedulerWatch> watch(admit->watch,
                                                    gufo_scheduler_watch_free);
    // A restore's copies use restore streams only, and a wait for a disk
    // write uses none, so running decoders keep stepping while they run.
    TextRunnerPool::RestoreCopyRunner beside_decoders;
    if (admit->round.run)
      beside_decoders = [admit](microseconds estimate,
                                const std::function<void()>& copies) {
        if (estimate < microseconds(admit->beside_after_us))
          copies();
        else
          RunBesideDecoders(copies, admit->round);
      };
    // What the session does not claim returns to the budget.
    auto ticket = std::exchange(self.state_ticket, std::nullopt);
    self.runner_request = Host(context).pool->Acquire(
        std::move(self.prompt), self.sampling,
        [watch] {
          const auto stopped = gufo_scheduler_watch_stopped(watch.get());
          if (stopped == GUFO_SCHEDULER_FAILED && watch_failure)
            std::rethrow_exception(std::exchange(watch_failure, nullptr));
          return stopped != GUFO_SCHEDULER_NO;
        },
        std::move(self.prompt_context), self.cache_prompt,
        self.cache_prefix_tokens, self.stop_at_eos, self.cache_persist,
        ticket ? &*ticket : nullptr, beside_decoders, admit->waited_checkpoint,
        self.cache_capture, self.lora, self.shared_prefix_tokens);
    const auto& leased = self.runner_request;
    if (!leased)
      return false;
    self.incremental_prefill = Host(context)
                                   .pool->runner()
                                   .Descriptor()
                                   .capabilities.incremental_prefill;
    self.component_cache = leased.component_cache_metrics();
    const auto lookup = leased.cache_lookup();
    self.cache_miss_reason = lookup.miss_reason;
    *admission = {
        .prompt_tokens = leased.prompt_tokens(),
        .position = leased.prefill_position(),
        .cached_prompt_tokens = leased.cached_prompt_tokens(),
        .common_prefix_tokens = lookup.common_prefix_tokens,
        .checkpoint_tokens = lookup.checkpoint_tokens,
        .restore_bytes = leased.cache_restore_bytes(),
        .restore_ms = leased.cache_restore_ms(),
        .prefill_complete = leased.prefill_complete(),
        .cache_hit = leased.cache_hit(),
        .disk_hit = leased.cache_disk_hit(),
        .constrained = leased.constrained(),
    };
    return true;
  });
}

std::int32_t PrepareBatch(void* lane) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure,
                [&] { self.runner_request.PrepareBatchExecution(); });
}

std::int32_t Prefill(void* lane, std::size_t max_tokens,
                     std::size_t layer_groups, GufoSchedulerRound round,
                     GufoSchedulerPrefill* prefill) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    PrefillYield yield;
    if (round.run)
      yield = [round] { round.run(round.context); };
    const auto step =
        self.runner_request.Prefill(max_tokens, layer_groups, yield);
    *prefill = {
        .consumed_tokens = step.consumed_tokens,
        .position = self.runner_request.prefill_position(),
        .decode_ready = step.decode_ready,
        .prefill_complete = self.runner_request.prefill_complete(),
    };
  });
}

void ObservePrefill(void* context, std::size_t tokens, std::size_t depth,
                    double milliseconds, bool alone) noexcept {
  auto& rate = Host(context).prefill_rate;
  if (alone)
    rate.Observe(tokens, milliseconds);
  // A pass costs the same beside decoders, whose rounds between its groups are
  // not counted in it.
  rate.ObserveContext(tokens, depth, milliseconds);
}

GufoSchedulerWork ToWork(const sched::DecodeWork& decode) {
  GufoSchedulerWork work{};
  work.decode = true;
  work.candidates = decode.candidates;
  work.due_only = decode.due_only;
  return work;
}

void Decide(void* context, GufoSchedulerDecision decision,
            const GufoSchedulerQueues* queues,
            GufoSchedulerWork* work) noexcept {
  auto& host = Host(context);
  *work = {};
  host.prefilling.clear();
  for (const auto& prompt :
       std::span(queues->prefilling, queues->prefilling_count))
    host.prefilling.push_back({.remaining_tokens = prompt.remaining_tokens,
                               .position = prompt.position,
                               .waited_tokens = prompt.waited_tokens,
                               .arrival = prompt.arrival});
  if (decision == GUFO_SCHEDULER_DECIDE_PROMPT) {
    work->request = host.policy.NextPrefill(host.prefilling);
    return;
  }
  host.decoding.clear();
  for (const auto& decoder :
       std::span(queues->decoding, queues->decoding_count))
    host.decoding.push_back({.due = decoder.due, .started = decoder.started});
  if (decision == GUFO_SCHEDULER_DECIDE_BETWEEN_GROUPS) {
    if (const auto unit = host.policy.BetweenGroups(host.decoding))
      *work = ToWork(*unit);
    return;
  }
  const auto next = host.policy.Next({.prefilling = host.prefilling,
                                      .decoding = host.decoding,
                                      .capturing = queues->capturing,
                                      .forming_batch = queues->forming_batch,
                                      .after_decode = queues->after_decode,
                                      .admission_open = queues->admission_open},
                                     host.prefill_rate);
  if (const auto* decode = std::get_if<sched::DecodeWork>(&next)) {
    *work = ToWork(*decode);
    return;
  }
  const auto& prefill = std::get<sched::PrefillWork>(next);
  work->request = prefill.request;
  work->beside_decoders = prefill.beside_decoders;
  work->peer_waiting = prefill.peer_waiting;
  work->whole_prompt = !prefill.max_tokens;
  work->max_tokens = prefill.max_tokens.value_or(0);
  work->layer_groups = prefill.layer_groups;
}

const void* Borrow(const std::optional<sampling::TokenLogprobs>& logprobs) {
  return logprobs ? &*logprobs : nullptr;
}

/// Lends the lane's last step to `row`.
void Describe(SchedulerLane& lane, GufoSchedulerRow& row) {
  const auto& step = lane.step;
  lane.tokens.clear();
  for (const auto& selection : step.selections)
    lane.tokens.push_back({.piece = Bytes(selection.piece),
                           .logprobs = Borrow(selection.logprobs),
                           .token = selection.token});
  row.tokens = lane.tokens.data();
  row.token_count = lane.tokens.size();
  row.draft_rounds = step.draft_rounds;
  row.draft_tokens = step.draft_tokens;
  row.draft_accepted_tokens = step.draft_accepted_tokens;
  row.lookup_tokens = step.lookup_tokens;
  row.lookup_accepted_tokens = step.lookup_accepted_tokens;
  row.width = step.execution_plan.physical_width;
  row.batched = step.execution_plan.kind == TextExecutionPlanKind::kBatched;
  row.stop = step.stop;
  row.has_stop_token = step.stop_token.has_value();
  row.stop_token = step.stop_token.value_or(0);
  row.stop_logprobs = Borrow(step.terminal_logprobs);
}

/// Lends one selected token, or the stop it is.
void Describe(SchedulerLane& lane, GufoSchedulerRow& row,
              TextDecodeSelection selection) {
  auto& step = lane.step;
  step.selections.clear();
  step.stop = selection.stop;
  step.stop_token.reset();
  step.terminal_logprobs.reset();
  if (selection.stop) {
    step.stop_token = selection.token;
    step.terminal_logprobs = std::move(selection.logprobs);
  } else {
    step.selections.push_back(std::move(selection));
  }
  Describe(lane, row);
}

void DecodeOne(GufoSchedulerStep step, GufoSchedulerRow& row) {
  auto& lane = Lane(row.lane);
  auto& request = lane.runner_request;
  switch (step) {
    case GUFO_SCHEDULER_STEP_PREVIEW:
      if (auto preview = request.PreviewFirstToken())
        Describe(lane, row, *std::move(preview));
      return;
    case GUFO_SCHEDULER_STEP_SELECT:
      Describe(lane, row, request.SelectNext());
      return;
    case GUFO_SCHEDULER_STEP_ADVANCE:
      request.Advance();
      return;
    case GUFO_SCHEDULER_STEP_TOKENS:
      lane.step = request.DecodeStep(row.max_tokens);
      Describe(lane, row);
      return;
  }
}

void DecodeTogether(TextRunnerPool& pool, GufoSchedulerStep step,
                    std::span<GufoSchedulerRow> rows, std::size_t width) {
  const TextExecutionPlan plan{.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = width};
  std::vector<TextRunnerPool::Request*> requests;
  requests.reserve(rows.size());
  for (const auto& row : rows)
    requests.push_back(&Lane(row.lane).runner_request);
  const auto fail = [](GufoSchedulerRow& row, std::exception_ptr failure) {
    row.failed = failure != nullptr;
    if (failure)
      Lane(row.lane).failure = std::move(failure);
  };
  if (step == GUFO_SCHEDULER_STEP_ADVANCE) {
    auto failures = pool.AdvanceBatch(requests, plan);
    for (std::size_t i = 0; i < rows.size(); ++i)
      fail(rows[i], std::move(failures[i]));
    return;
  }
  std::vector<std::size_t> max_tokens;
  max_tokens.reserve(rows.size());
  for (const auto& row : rows)
    max_tokens.push_back(row.max_tokens);
  auto steps = pool.DecodeBatch(requests, max_tokens, plan);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& lane = Lane(rows[i].lane);
    lane.step = std::move(steps[i]);
    Describe(lane, rows[i]);
    fail(rows[i], std::move(lane.step.failure));
  }
}

std::int32_t Decode(void* context, GufoSchedulerStep step,
                    GufoSchedulerRow* rows, std::size_t count,
                    std::size_t width) noexcept {
  std::exception_ptr failure;
  const auto status = Status(failure, [&] {
    if (count == 1)
      DecodeOne(step, *rows);
    else
      DecodeTogether(*Host(context).pool, step, std::span(rows, count), width);
  });
  if (failure)
    for (auto& row : std::span(rows, count))
      Lane(row.lane).failure = failure;
  return status;
}

std::int32_t KeepLogprobs(void* context, void* lane, const void* logprobs,
                          const void** kept, std::size_t* bytes) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    const auto& runner = Host(context).pool->runner();
    self.logprobs.push_back(self.logprob_decoder.DecodeToken(
        *static_cast<const sampling::TokenLogprobs*>(logprobs),
        [&](auto token) { return runner.Decode(std::span(&token, 1)); }));
    *kept = &self.logprobs.back();
    *bytes = self.logprobs.back().StorageBytes();
  });
}

std::int32_t Snapshot(void* lane, bool start) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    return start ? self.runner_request.PreparePromptSnapshot()
                 : !self.runner_request.SnapshotPending();
  });
}

std::int32_t HeldText(void* lane, GufoSchedulerBytes* text) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    self.text = self.runner_request.HeldText();
    *text = Bytes(self.text);
  });
}

std::int32_t DecodeText(void* context, void* lane, const std::uint32_t* tokens,
                        std::size_t count, GufoSchedulerBytes* text) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    self.text = Host(context).pool->runner().Decode(std::span(tokens, count));
    *text = Bytes(self.text);
  });
}

std::int32_t Finish(void* lane, GufoSchedulerFinish finish,
                    GufoSchedulerNumbers* numbers) noexcept {
  auto& self = Lane(lane);
  return Status(self.failure, [&] {
    auto& request = self.runner_request;
    if (!request)
      return;
    if (finish == GUFO_SCHEDULER_INVALIDATE) {
      request.Invalidate();
      return;
    }
    if (finish != GUFO_SCHEDULER_CANCEL) {
      // Read before the commit returns the leased state.
      const auto ngram = request.ngram_rows();
      numbers->ngram_rows = ngram.rows;
      numbers->ngram_dedup_rows = ngram.dedup_rows;
      numbers->ngram_cache_hits = ngram.cache_hits;
      numbers->ngram_disk_reads = ngram.disk_reads;
    }
    // A stop sequence may land on a preview, an unadvanced AR token, or inside
    // an accepted speculative block. Retain only correctly labelled executed
    // state, as for an interrupted request.
    auto retained =
        finish == GUFO_SCHEDULER_COMMIT ? request.Commit() : request.Cancel();
    self.component_cache = std::move(retained.component_cache);
    numbers->cache_snapshot_bytes = retained.snapshot_bytes;
    numbers->cache_snapshot_ms = retained.snapshot_ms;
    numbers->cache_disk_queued_bytes = retained.disk_queued_bytes;
    numbers->cache_disk_enqueue_ms = retained.disk_enqueue_ms;
  });
}

void Record(void* /*context*/, void* lane, const GufoSchedulerNumbers* numbers,
            double seconds) noexcept {
  TextGenerationBackend::Result result;
  result.prompt_tokens = numbers->prompt_tokens;
  result.cached_prompt_tokens = numbers->cached_prompt_tokens;
  result.completion_tokens = numbers->completion_tokens;
  result.prefill_tokens = numbers->prefill_tokens;
  result.prefill_ms = numbers->prefill_ms;
  result.decode_ms = numbers->decode_ms;
  RecordRequestMetrics(result);
  if (seconds < 0)
    return;
  const auto& metrics = Metrics();
  metrics.e2e_request_seconds.Observe(seconds);
  metrics.request_prefill_seconds.Observe(numbers->prefill_ms / 1e3);
  metrics.request_decode_seconds.Observe(numbers->decode_ms / 1e3);
  metrics.request_prompt_tokens.Observe(
      static_cast<double>(numbers->prompt_tokens));
  metrics.request_generation_tokens.Observe(
      static_cast<double>(numbers->completion_tokens));
  // The text API supports exactly one completion per request.
  metrics.request_params_n.Observe(1);
  if (const auto limit = Lane(lane).requested_max_tokens; limit > 0)
    metrics.request_params_max_tokens.Observe(static_cast<double>(limit));
  if (numbers->finish_reason == GUFO_SCHEDULER_FINISH_LENGTH)
    metrics.requests_finished_length.Add(1);
  else
    metrics.requests_finished_stop.Add(1);
  if (numbers->completion_tokens > 1)
    metrics.time_per_output_token_seconds.Observe(numbers->mean_inter_token_ms /
                                                  1e3);
}

bool SameAdapters(void* lane, void* other) noexcept {
  return Lane(lane).lora.Compatible(Lane(other).lora);
}

bool SameDecodeGroup(void* lane, void* other) noexcept {
  const auto& self = Lane(lane);
  const auto& peer = Lane(other);
  if (self.separate_decode || peer.separate_decode)
    return self.separate_decode && peer.separate_decode &&
           self.lora.Compatible(peer.lora);
  return self.lora.DecodeCompatible(peer.lora);
}

void Idle(void* context) noexcept {
  try {
    Host(context).pool->Idle();
  } catch (...) {
    // Keeping that memory until the next request is still correct.
  }
}

bool PollDeviceLost(void* context) noexcept {
  try {
    return Host(context).pool->runner().PollDevice() ==
           TextModelRunner::DeviceProbeStatus::kLost;
  } catch (...) {
    // An inconclusive probe must not kill a usable model.
    return false;
  }
}

bool PromptBytesAvailable(void* context, std::size_t* bytes) noexcept {
  try {
    const auto& available =
        Host(context).pool->resource_claim().prompt_admission_available_bytes;
    if (!available)
      return false;
    *bytes = available();
  } catch (...) {
    // Nothing is known to be free.
    *bytes = 0;
  }
  return true;
}

bool LogEnabled(std::uint32_t level) noexcept {
  return Logger::Enabled(static_cast<LogLevel>(level));
}

void Log(std::uint32_t level, GufoSchedulerBytes component,
         GufoSchedulerBytes message) noexcept {
  try {
    const std::string line(View(message));
    switch (static_cast<LogLevel>(level)) {
      case LogLevel::kDebug:
        return Logger::Debug(View(component), line);
      case LogLevel::kInfo:
        return Logger::Info(View(component), line);
      case LogLevel::kWarn:
        return Logger::Warn(View(component), line);
      case LogLevel::kError:
        return Logger::Error(View(component), line);
    }
  } catch (...) {
    // A lost line must not end a request.
  }
}

}  // namespace

GufoSchedulerHost SchedulerHost::Table() {
  return {
      .context = this,
      .release = Release,
      .cancelled = Cancelled,
      .fail = Fail,
      .device_usable = DeviceUsable,
      .align_prompt = AlignPrompt,
      .shared_tokens = SharedTokens,
      .cached_tokens = CachedTokens,
      .share_checkpoint = ShareCheckpoint,
      .pending_publication = PendingPublication,
      .warm_disk = WarmDisk,
      .disk_warm = DiskWarm,
      .reserve_state = ReserveState,
      .extend_state = ExtendState,
      .state_bytes = StateBytes,
      .admit = Admit,
      .prepare_batch = PrepareBatch,
      .prefill = Prefill,
      .observe_prefill = ObservePrefill,
      .decide = Decide,
      .decode = Decode,
      .keep_logprobs = KeepLogprobs,
      .snapshot = Snapshot,
      .held_text = HeldText,
      .decode_text = DecodeText,
      .finish = Finish,
      .record = Record,
      .same_adapters = SameAdapters,
      .same_decode_group = SameDecodeGroup,
      .idle = Idle,
      .poll_device_lost = PollDeviceLost,
      .prompt_bytes_available = PromptBytesAvailable,
      .log_enabled = LogEnabled,
      .log = Log,
  };
}

}  // namespace gufo::server::detail
