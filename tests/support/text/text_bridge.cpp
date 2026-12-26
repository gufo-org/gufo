// TEST-ONLY, never linked into the product.
#include "tests/support/text/text_bridge.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/component_cache_metrics.hpp"

namespace gufo::server::testing {
namespace {

using Result = TextGenerationBackend::Result;

struct Cancel {
  TextGenerationBackend::CancellationCheck check;
  mutable std::atomic<std::size_t> references{1};
};

const void* Retain(const void* context) {
  static_cast<const Cancel*>(context)->references.fetch_add(1);
  return context;
}
void Release(const void* context) {
  const auto* cancel = static_cast<const Cancel*>(context);
  if (cancel->references.fetch_sub(1) == 1)
    delete cancel;
}

/// What was thrown was no std::exception, nor is this.
struct UnknownFailure {};

std::exception_ptr ExceptionOf(const GufoTextModelFailure& failure) {
  const std::string message(View(failure.message));
  switch (failure.kind) {
    case GUFO_TEXT_MODEL_TOO_LONG:
      if (failure.has_sizes)
        return std::make_exception_ptr(core::PromptTooLong(
            failure.prompt_tokens, failure.max_prompt_tokens, message));
      return std::make_exception_ptr(std::length_error(message));
    case GUFO_TEXT_MODEL_REJECTED:
    case GUFO_TEXT_MODEL_INVALID:
      return std::make_exception_ptr(std::invalid_argument(message));
    case GUFO_TEXT_MODEL_GENERATION:
      return std::make_exception_ptr(TextGenerationError(
          static_cast<TextGenerationErrorCode>(failure.error), message,
          failure.has_required_bytes ? std::optional(failure.required_bytes)
                                     : std::nullopt,
          failure.has_remaining_bytes ? std::optional(failure.remaining_bytes)
                                      : std::nullopt));
    case GUFO_TEXT_MODEL_MISSING:
      return std::make_exception_ptr(
          std::runtime_error("the model cannot do this"));
    case GUFO_TEXT_MODEL_THREW:
      return std::make_exception_ptr(std::runtime_error(message));
    case GUFO_TEXT_MODEL_UNKNOWN:
      break;
  }
  return std::make_exception_ptr(UnknownFailure{});
}

bool Fail(const GufoTextModelOut* out, GufoTextModelFailureKind kind,
          std::string_view message = {}) {
  GufoTextModelFailure failure{};
  failure.kind = kind;
  failure.message = Bytes(message);
  out->failed(out->out, &failure);
  return false;
}

GufoSchedulerNumbers NumbersOf(const Result& result) {
  return {
      .prompt_tokens = result.prompt_tokens,
      .cached_prompt_tokens = result.cached_prompt_tokens,
      .cache_restore_bytes = result.cache_restore_bytes,
      .cache_snapshot_bytes = result.cache_snapshot_bytes,
      .cache_disk_queued_bytes = result.cache_disk_queued_bytes,
      .cache_common_prefix_tokens = result.cache_common_prefix_tokens,
      .cache_checkpoint_tokens = result.cache_checkpoint_tokens,
      .completion_tokens = result.completion_tokens,
      .draft_rounds = result.draft_rounds,
      .draft_tokens = result.draft_tokens,
      .draft_accepted_tokens = result.draft_accepted_tokens,
      .lookup_tokens = result.lookup_tokens,
      .lookup_accepted_tokens = result.lookup_accepted_tokens,
      .ngram_rows = result.ngram_rows,
      .ngram_dedup_rows = result.ngram_dedup_rows,
      .ngram_cache_hits = result.ngram_cache_hits,
      .ngram_disk_reads = result.ngram_disk_reads,
      .prefill_tokens = result.prefill_tokens,
      .prefill_chunks = result.prefill_chunks,
      .active_decode_prefill_chunks = result.active_decode_prefill_chunks,
      .max_prefill_chunk_tokens = result.max_prefill_chunk_tokens,
      .max_consecutive_active_prefill_chunks =
          result.max_consecutive_active_prefill_chunks,
      .max_prefill_layer_groups = result.max_prefill_layer_groups,
      .prefill_yield_rounds = result.prefill_yield_rounds,
      .queue_depth_at_submit = result.queue_depth_at_submit,
      .client_queue_depth_at_submit = result.client_queue_depth_at_submit,
      .resident_requests_at_admission = result.resident_requests_at_admission,
      .physical_execution_width = result.physical_execution_width,
      // `execution_plan` says it.
      .batched_width = 0,
      .max_buffered_output_bytes = result.max_buffered_output_bytes,
      .queue_ms = result.queue_ms,
      .shared_prefix_wait_ms = result.shared_prefix_wait_ms,
      .cache_restore_ms = result.cache_restore_ms,
      .cache_snapshot_ms = result.cache_snapshot_ms,
      .cache_disk_enqueue_ms = result.cache_disk_enqueue_ms,
      .ttft_ms = result.ttft_ms,
      .mean_inter_token_ms = result.mean_inter_token_ms,
      .max_inter_token_ms = result.max_inter_token_ms,
      .prefill_ms = result.prefill_ms,
      .decode_ms = result.decode_ms,
      .finish_reason =
          static_cast<GufoSchedulerFinishReason>(result.finish_reason),
      .stop_token = result.stop_token.value_or(0),
      .has_stop_token = result.stop_token.has_value(),
      .prefill_unsplit = !result.prefill_fallback_reason.empty(),
      .cache_hit = result.cache_hit,
      .cache_disk_hit = result.cache_disk_hit,
      .cancelled = result.cancelled,
  };
}

/// A caller's callbacks during one run. An exception ends it and is kept.
struct Callbacks {
  const TextGenerationBackend::TokenCallback& on_token;
  const TextGenerationBackend::ProgressCallback& on_progress;
  const TextGenerationBackend::StartCallback& on_start;
  std::exception_ptr failure;

  template<class F>
  bool Deliver(const F& callback) noexcept {
    try {
      return callback();
    } catch (...) {
      failure = std::current_exception();
      return false;
    }
  }
  static Callbacks& Of(void* context) {
    return *static_cast<Callbacks*>(context);
  }
};

}  // namespace

bool FailCurrent(const GufoTextModelOut* out) noexcept {
  try {
    throw;
  } catch (const TextGenerationError& error) {
    GufoTextModelFailure failure{};
    failure.kind = GUFO_TEXT_MODEL_GENERATION;
    failure.message = Bytes(error.what());
    failure.error = static_cast<GufoTextModelError>(error.code());
    failure.has_required_bytes = error.required_bytes().has_value();
    failure.has_remaining_bytes = error.remaining_bytes().has_value();
    failure.required_bytes = error.required_bytes().value_or(0);
    failure.remaining_bytes = error.remaining_bytes().value_or(0);
    out->failed(out->out, &failure);
  } catch (const core::PromptTooLong& error) {
    GufoTextModelFailure failure{};
    failure.kind = GUFO_TEXT_MODEL_TOO_LONG;
    failure.message = Bytes(error.what());
    failure.has_sizes = true;
    failure.prompt_tokens = error.tokens();
    failure.max_prompt_tokens = error.maximum();
    out->failed(out->out, &failure);
  } catch (const std::length_error& error) {
    Fail(out, GUFO_TEXT_MODEL_TOO_LONG, error.what());
  } catch (const std::invalid_argument& error) {
    Fail(out, GUFO_TEXT_MODEL_INVALID, error.what());
  } catch (const std::exception& error) {
    Fail(out, GUFO_TEXT_MODEL_THREW, error.what());
  } catch (...) {
    Fail(out, GUFO_TEXT_MODEL_UNKNOWN);
  }
  return false;
}

bool FailMissing(const GufoTextModelOut* out) noexcept {
  return Fail(out, GUFO_TEXT_MODEL_MISSING);
}

Received::Received()
    : out_{.out = this,
           .failed =
               [](void* out, const GufoTextModelFailure* failure) {
                 auto& self = *static_cast<Received*>(out);
                 self.missing_ = failure->kind == GUFO_TEXT_MODEL_MISSING;
                 self.failure_ = ExceptionOf(*failure);
               },
           .text =
               [](void* out, GufoTextModelBytes text) {
                 static_cast<Received*>(out)->text = View(text);
               },
           .tokens =
               [](void* out, const std::uint32_t* tokens, std::size_t count) {
                 static_cast<Received*>(out)->tokens.assign(tokens,
                                                            tokens + count);
               }} {}

void Received::Check() const {
  if (failure_)
    std::rethrow_exception(failure_);
}

SharedCancel::SharedCancel(TextGenerationBackend::CancellationCheck check) {
  if (!check)
    return;
  cancel_ = {
      .check =
          [](const void* context) {
            return static_cast<const Cancel*>(context)->check() ? 1 : 0;
          },
      .context = new Cancel{.check = std::move(check)},
      .retain = Retain,
      .release = Release,
  };
}

SharedCancel::~SharedCancel() {
  if (cancel_.context != nullptr)
    Release(cancel_.context);
}

TextGenerationBackend::CancellationCheck CancellationOf(
    const GufoTextModelCancel& cancel) {
  if (cancel.check == nullptr)
    return {};
  const std::shared_ptr<const void> kept(
      cancel.retain == nullptr ? cancel.context : cancel.retain(cancel.context),
      [release = cancel.release](const void* context) {
        if (release != nullptr)
          release(context);
      });
  return [check = cancel.check, kept] { return check(kept.get()) != 0; };
}

GufoTextModelLogprobs LogprobsView(const DecodedLogprobs& token,
                                   std::vector<GufoTextModelLogprob>* row) {
  row->clear();
  row->reserve(token.entries.size());
  for (const auto& entry : token.entries)
    row->push_back({.token = Bytes(entry.token),
                    .logprob = entry.logprob,
                    .id = entry.id});
  return {.entries = row->data(), .count = row->size()};
}

DecodedLogprobs LogprobsOf(const GufoTextModelLogprobs& logprobs) {
  DecodedLogprobs token;
  token.entries.reserve(logprobs.count);
  for (const auto& entry : std::span(logprobs.entries, logprobs.count))
    token.entries.push_back({.id = entry.id,
                             .token = std::string(View(entry.token)),
                             .logprob = entry.logprob});
  return token;
}

GeneratedView::GeneratedView(const Result& result)
    : rows_(result.logprobs.size()) {
  logprobs_.reserve(result.logprobs.size());
  for (std::size_t i = 0; i < result.logprobs.size(); ++i)
    logprobs_.push_back(LogprobsView(result.logprobs[i], &rows_[i]));
  view_ = {
      .text = Bytes(result.text),
      .stop_sequence = Bytes(result.stop_sequence),
      .client_id = Bytes(result.client_id),
      .execution_plan = Bytes(result.execution_plan),
      .cache_miss_reason = Bytes(result.cache_miss_reason),
      .numbers = NumbersOf(result),
      .reasoning_tokens = result.reasoning_tokens,
      .capacity = result.requested_logical_concurrency,
      .tokens = result.tokens.data(),
      .token_count = result.tokens.size(),
      .piece_ends = result.piece_ends.data(),
      .piece_end_count = result.piece_ends.size(),
      .logprobs = logprobs_.data(),
      .logprobs_count = logprobs_.size(),
      .incremental_prefill = result.incremental_prefill_supported,
      .recorded = result.token_metrics_recorded,
  };
  if (const auto& cache = result.component_cache) {
    component_json_ = ComponentCacheJson(*cache).dump();
    view_.has_component_cache = true;
    view_.component_reuse = Bytes(cache->reuse);
    view_.component_captures = cache->captures;
    view_.component_captured_bytes = cache->captured_bytes;
    view_.component_ledger_bytes = cache->ledger.total_bytes;
    view_.component_cache_json = Bytes(component_json_);
  }
}

Result ResultOf(const GufoTestTextGenerated& generated) {
  const auto& numbers = generated.numbers;
  Result result;
  result.text = View(generated.text);
  for (const auto& token :
       std::span(generated.logprobs, generated.logprobs_count))
    result.logprobs.push_back(LogprobsOf(token));
  result.tokens.assign(generated.tokens,
                       generated.tokens + generated.token_count);
  result.piece_ends.assign(generated.piece_ends,
                           generated.piece_ends + generated.piece_end_count);
  result.prompt_tokens = numbers.prompt_tokens;
  result.cached_prompt_tokens = numbers.cached_prompt_tokens;
  result.cache_restore_bytes = numbers.cache_restore_bytes;
  result.cache_snapshot_bytes = numbers.cache_snapshot_bytes;
  result.cache_disk_queued_bytes = numbers.cache_disk_queued_bytes;
  result.completion_tokens = numbers.completion_tokens;
  result.reasoning_tokens = generated.reasoning_tokens;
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
  result.requested_logical_concurrency = generated.capacity;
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
  result.client_id = View(generated.client_id);
  result.execution_plan = View(generated.execution_plan);
  if (numbers.prefill_unsplit)
    result.prefill_fallback_reason = "incremental_prefill_unavailable";
  result.cache_miss_reason = View(generated.cache_miss_reason);
  result.cache_common_prefix_tokens = numbers.cache_common_prefix_tokens;
  result.cache_checkpoint_tokens = numbers.cache_checkpoint_tokens;
  result.finish_reason =
      static_cast<TextGenerationBackend::FinishReason>(numbers.finish_reason);
  result.stop_sequence = View(generated.stop_sequence);
  if (numbers.has_stop_token)
    result.stop_token = numbers.stop_token;
  result.incremental_prefill_supported = generated.incremental_prefill;
  result.cache_hit = numbers.cache_hit;
  result.cache_disk_hit = numbers.cache_disk_hit;
  result.cancelled = numbers.cancelled;
  result.token_metrics_recorded = generated.recorded;
  return result;
}

Result RustRequest::Wait(
    const TextGenerationBackend::TokenCallback& on_token,
    const TextGenerationBackend::ProgressCallback& on_progress,
    const TextGenerationBackend::StartCallback& on_start) {
  Callbacks callbacks{on_token, on_progress, on_start, {}};
  const GufoTestTextEvents events{
      .context = &callbacks,
      .start =
          [](void* context) {
            auto& self = Callbacks::Of(context);
            return !self.on_start ||
                   self.Deliver([&] { return self.on_start(); });
          },
      .piece =
          [](void* context, GufoTextModelBytes text,
             const GufoTextModelLogprobs* logprobs) {
            auto& self = Callbacks::Of(context);
            return !self.on_token || self.Deliver([&] {
              if (logprobs == nullptr)
                return self.on_token(TokenPiece(View(text)));
              const auto token = LogprobsOf(*logprobs);
              return self.on_token(TokenPiece(View(text), &token));
            });
          },
      .progress =
          [](void* context, std::size_t total, std::size_t cached,
             std::size_t processed, std::int64_t time_ms) {
            auto& self = Callbacks::Of(context);
            return !self.on_progress || self.Deliver([&] {
              return self.on_progress({.total = total,
                                       .cache = cached,
                                       .processed = processed,
                                       .time_ms = time_ms});
            });
          },
  };
  const bool observed = on_token || on_progress || on_start;
  Received received;
  Result result;
  gufo_test_text_run(request_, observed ? &events : nullptr, KeepResult,
                     &result, received.out());
  if (callbacks.failure)
    std::rethrow_exception(callbacks.failure);
  received.Check();
  return result;
}

void KeepResult(void* result, const GufoTestTextGenerated* generated) {
  *static_cast<Result*>(result) = ResultOf(*generated);
}

std::optional<TextGenerationBackend::SharedState> SharedStateOf(
    const GufoTextModel& model, const GufoTextBackend* backend) {
  GufoTextModelSharedState state{};
  if (!model.shared_state(model.context, &state))
    return std::nullopt;
  GufoSchedulerStats stats{};
  gufo_test_text_stats(backend, &stats);
  return TextGenerationBackend::SharedState{
      .max_prompt_tokens = state.max_prompt_tokens,
      .shared_bytes = state.shared_bytes,
      .charged_bytes = state.charged_bytes,
      .reclaimable_bytes = state.reclaimable_bytes,
      .waits = stats.state_waits,
      .pauses = stats.state_pauses,
      .preemptions = stats.state_preemptions,
  };
}

std::vector<GufoSchedulerSession> SessionsOf(const GufoTextBackend* backend) {
  std::vector<GufoSchedulerSession> sessions;
  gufo_test_text_sessions(
      backend,
      [](void* out, const GufoSchedulerSession* session) {
        static_cast<std::vector<GufoSchedulerSession>*>(out)->push_back(
            *session);
      },
      &sessions);
  return sessions;
}

TextGenerationBackend::SessionState SessionStateOf(
    const GufoSchedulerSession& session, bool speculative) {
  return {
      .processing = session.processing,
      .speculative = speculative,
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
  };
}

}  // namespace gufo::server::testing
