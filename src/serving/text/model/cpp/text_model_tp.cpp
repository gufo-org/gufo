#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/model/cpp/text_error.hpp"
#include "src/serving/text/model/cpp/text_model_calls.hpp"
#include "src/serving/text/model/cpp/text_model_impl.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/serving/text/tp_executor.hpp"
#include "src/serving/text/tp_serve.hpp"
#endif

namespace gufo::server {
namespace detail {

#if defined(GUFO_HAS_TP2)
namespace {

/// What rank 1 rebuilds a constrained chat's constraint from: its tools and
/// the response format's JSON text. None for a response format without that
/// text (one an extension built); rank 0 then decodes the request one token
/// at a time.
std::optional<TpConstraintSource> ConstraintSourceOf(
    const ChatRequest& request, const sampling::SamplingConfig& sampling,
    ext::InitialOutputState initial) {
  if (sampling.constraint == nullptr ||
      (request.response_format != nullptr &&
       request.response_format_json.empty())) {
    return std::nullopt;
  }
  TpConstraintSource source;
  if (request.response_format != nullptr) {
    source.response_format_json = request.response_format_json;
    source.response_format_responses = request.response_format_responses;
  }
  for (const auto& tool : request.tools) {
    source.tools.push_back({.name = tool.name,
                            .description = tool.description,
                            .parameters_json = tool.parameters_json,
                            .definition_json = tool.definition_json});
  }
  source.tool_choice = static_cast<std::uint8_t>(request.tool_choice);
  source.parallel_tool_calls = request.parallel_tool_calls;
  source.initial_output_state = initial;
  source.history_tool_calls = std::ranges::any_of(
      request.messages,
      [](const auto& message) { return !message.tool_calls.empty(); });
  return source;
}

/// One TP2 request on rank 0, from the command that opens it on rank 1 to
/// rank 1's verdict. Requests run concurrently: each model call names its
/// request, so rank 1 keeps every open request apart.
class TpRequest {
public:
  TpRequest(std::shared_ptr<const TextModelState> state, std::uint64_t sequence)
      : state_(std::move(state)), sequence_(sequence) {}
  TpRequest(const TpRequest&) = delete;
  TpRequest& operator=(const TpRequest&) = delete;

  [[nodiscard]] bool finished() const noexcept { return finished_; }

  /// Ends the request on rank 1 (`kEnd` with rank 0's instruction count and
  /// digest) and collects rank 1's verdict, and the verdicts on any state
  /// the request reused before they arrived. Call once rank 0 makes no
  /// further model calls for the request. Returns the first problem, or an
  /// empty string when both ranks agree.
  [[nodiscard]] std::string Finish() noexcept {
    if (finished_) {
      return {};
    }
    finished_ = true;
    std::string problem;
    bool settled = false;
    try {
      const auto note = [&](std::string message) {
        if (problem.empty()) {
          problem = std::move(message);
        }
      };
      std::string error;
      if (!state_->tp_runner->EndRequest(sequence_, &error)) {
        note(error);
        state_->response_broker->FailAll("TP request end failed: " + error);
      } else {
        TpControlResponse response;
        if (!state_->response_broker->WaitForResponse(sequence_, &response,
                                                      &error)) {
          note("TP worker response failed: " + error);
        } else if (!response.error.empty()) {
          note("TP worker failed: " + response.error);
        }
      }
      if (!state_->tp_runner->AwaitDependencies(sequence_)) {
        note("TP request reused a state rank 1 rejected");
      }
      // A request the ranks disagree about leaves a state that may differ
      // between them; it is never reused, and the cache replaces it in
      // time. Other requests keep theirs.
      state_->tp_runner->Settle(sequence_, problem.empty());
      settled = true;
    } catch (...) {
      if (problem.empty()) {
        problem = "TP request end failed";
      }
    }
    if (!settled) {
      // Requests that reused this one's state wait for its verdict.
      try {
        state_->tp_runner->Settle(sequence_, false);
      } catch (...) {
      }
    }
    state_->tp_requests->open.fetch_sub(1);
    return problem;
  }

private:
  std::shared_ptr<const TextModelState> state_;
  std::uint64_t sequence_{0};
  bool finished_{false};
};

/// Tells rank 1 about the request: the mirrored runner sends rank 1 each model
/// call the scheduler then makes, and the scheduler decides everything else
/// (sampling, stop sequences, cancellation between model calls, streaming) as
/// on one host. `token_limit` is the resolved one, so both ranks use the same.
std::unique_ptr<TpRequest> BeginTp(SchedulerLane& lane,
                                   std::size_t token_limit) {
  const auto& state = lane.tp_model;
  if (token_limit > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("TP2 token budget exceeds the protocol range");
  }
  if (lane.cache_prefix_tokens > lane.prompt.size()) {
    throw std::invalid_argument("TP cache prefix exceeds request prompt");
  }
  TpControlCommand begin{
      .max_tokens = static_cast<std::uint32_t>(token_limit),
      .cache_prompt = lane.cache_prompt,
      .cache_prefix_tokens =
          static_cast<std::uint32_t>(lane.cache_prefix_tokens),
      .client_id = lane.client_id,
      .sampling = lane.sampling,
      .constraint_source = lane.constraint_source
                               ? std::optional(*lane.constraint_source)
                               : std::nullopt,
      .stop_at_eos = lane.stop_at_eos,
  };
  if (lane.sampling.reasoning_budget != nullptr) {
    begin.reasoning_budget = lane.sampling.reasoning_budget->tokens;
    begin.reasoning_initial = lane.initial;
  }
  if (lane.prompt_context != nullptr) {
    begin.prompt_context =
        state->tp_runner->EncodePromptContext(*lane.prompt_context);
  }
  const auto lora_scales = lane.lora.Scales();
  begin.lora.assign(lora_scales.begin(), lora_scales.end());
  begin.prompt_tokens.reserve(lane.prompt.size());
  for (const auto token : lane.prompt) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "TP2 prompt token exceeds the protocol range");
    }
    begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
  }
  // Bounded like the scheduler's queue plus its running requests, so the
  // response broker always has room for the verdict.
  auto& requests = *state->tp_requests;
  if (requests.open.fetch_add(1) >= state->tp_max_requests) {
    requests.open.fetch_sub(1);
    throw TextGenerationError(TextGenerationErrorCode::kQueueFull,
                              "text generation pending queue is full");
  }
  begin.sequence = requests.next.fetch_add(1);
  // Until the command reached rank 1, a failure releases the open count,
  // rank 0's runner's request and the broker's registration here;
  // afterwards `tp` owns them and its `Finish` ends the request on rank 1.
  std::unique_ptr<TpRequest> tp;
  bool began = false;
  bool registered = false;
  try {
    tp = std::make_unique<TpRequest>(state, begin.sequence);
    // Rank 0's runner first: a request it cannot open never reaches rank
    // 1, which would otherwise hold a request rank 0 cannot end.
    state->tp_runner->BeginRequest(begin.sequence,
                                   begin.constraint_source.has_value(),
                                   !begin.lora.empty());
    began = true;
    std::string error;
    if (!state->response_broker->RegisterPendingResponse(begin.sequence,
                                                         &error)) {
      throw std::runtime_error("TP response registration failed: " + error);
    }
    registered = true;
    // Rank 1 must know the request before its first model call, and rank
    // 0's runner before the scheduler can lease it a state. The channel
    // keeps order, so the command reaches rank 1 before any call for the
    // request.
    if (!state->control->SendCommand(begin, &error)) {
      throw std::runtime_error("TP worker command failed: " + error);
    }
  } catch (...) {
    if (registered) {
      std::string cancel_error;
      (void)state->response_broker->CancelUnsentResponse(begin.sequence,
                                                         &cancel_error);
    }
    if (began) {
      state->tp_runner->CancelRequest(begin.sequence);
    }
    requests.open.fetch_sub(1);
    throw;
  }
  try {
    lane.prompt_context = std::make_shared<TpRequestContext>(
        begin.sequence, std::move(lane.prompt_context));
    if (lane.invalid)
      std::rethrow_exception(lane.invalid);
  } catch (...) {
    // Rank 0 made no model call for the request, so it ends on rank 1 with
    // none either.
    (void)tp->Finish();
    throw;
  }
  return tp;
}

bool TpBegin(void* /*context*/, void* lane, std::size_t token_limit,
             void** request, const GufoTextModelOut* out) noexcept {
  return Guard(out, [&] {
    *request = BeginTp(LaneOf(lane), token_limit).release();
    return true;
  });
}

bool TpFinish(void* request, const GufoTextModelOut* out) noexcept {
  return Guard(out, [&] {
    const std::unique_ptr<TpRequest> ended(static_cast<TpRequest*>(request));
    const auto problem = ended->Finish();
    return problem.empty() || Fail(out, GUFO_TEXT_MODEL_THREW, problem);
  });
}

}  // namespace

void AddTpCalls(GufoTextModel& calls) {
  calls.tp_begin = TpBegin;
  calls.tp_finish = TpFinish;
}

std::shared_ptr<const TpConstraintSource> TpConstraintOf(
    const TextModelState& state, const ChatRequest& request,
    const sampling::SamplingConfig& sampling, InitialOutputState initial) {
  if (state.control == nullptr)
    return nullptr;
  auto source = ConstraintSourceOf(request, sampling, initial);
  return source ? std::make_shared<const TpConstraintSource>(*std::move(source))
                : nullptr;
}
#else
void AddTpCalls(GufoTextModel& /*calls*/) {}

std::shared_ptr<const TpConstraintSource> TpConstraintOf(
    const TextModelState& /*state*/, const ChatRequest& /*request*/,
    const sampling::SamplingConfig& /*sampling*/,
    InitialOutputState /*initial*/) {
  return nullptr;
}
#endif

}  // namespace detail

namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

void TextModel::set_tp_pair(std::shared_ptr<TpServePair> pair) {
#if defined(GUFO_HAS_TP2)
  impl_->tp_pair = std::move(pair);
#else
  (void)pair;
#endif
}

bool TextModel::run_tp_worker(std::string* error) {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->control == nullptr ||
      state->tp_executor == nullptr) {
    SetError(error, "the TP worker needs a loaded rank-1 model");
    return false;
  }
  const auto respond = [control = state->control](
                           const TpControlResponse& response,
                           std::string* respond_error) {
    return control->SendResponse(response, respond_error);
  };
  for (;;) {
    TpControlCommand command;
    std::string control_error;
    if (!state->control->ReceiveCommand(&command, &control_error)) {
      SetError(error, "TP worker command receive failed: " + control_error);
      return false;
    }
    if (command.kind == TpControlCommandKind::kGoodbye) {
      Logger::Info("tp", "event=tp_peer_goodbye");
      return true;
    }
    if (!state->tp_executor->Execute(command, respond, &control_error)) {
      SetError(error, "TP worker: " + control_error);
      return false;
    }
  }
#else
  SetError(error, "this build has no TP=2 support");
  return false;
#endif
}

void TextModel::end_tp_pair() noexcept {
#if defined(GUFO_HAS_TP2)
  try {
    std::shared_ptr<const detail::TextModelState> state;
    std::shared_ptr<GufoTextBackend> backend;
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      if (impl_->state == nullptr || impl_->state->control == nullptr ||
          impl_->state->tp_runner == nullptr) {
        return;
      }
      state = std::move(impl_->state);
      // The routes still reach it, and learn that no model is ready.
      backend = impl_->backend;
    }
    const auto control = state->control;
    const auto runner = state->tp_runner;
    const std::weak_ptr<TextRunnerPool> pool = state->pool;
    // Rank 1's disk halves follow rank 0's disk entries: the cache goes
    // first, after the scheduler that uses it, and finishes its disk writes
    // and posts their notices while the pair still serves cache calls. The
    // release runs on its own thread so that the bound covers it too: a
    // scheduler or cache that is still closing then is left to the process
    // exit.
    const auto deadline =
        std::chrono::steady_clock::now() + kTpPeerStoreFlushBound;
    auto released = std::make_shared<std::promise<void>>();
    auto finished = released->get_future();
    std::thread release([state = std::move(state), backend = std::move(backend),
                         released]() mutable {
      gufo_text_backend_stop(backend.get());
      backend.reset();
      state.reset();
      released->set_value();
    });
    bool held = finished.wait_until(deadline) != std::future_status::ready;
    if (held) {
      release.detach();
    } else {
      release.join();
    }
    while (!held && !pool.expired()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        held = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (held) {
      Logger::Warn("tp", "event=tp_goodbye_cache_still_held");
    }
    // Then the notices still queued, before the goodbye.
    runner->EndBulk();
    std::string error;
    if (!control->SendCommand(
            {.sequence = 0, .kind = TpControlCommandKind::kGoodbye}, &error)) {
      Logger::Info("tp", "event=tp_goodbye_failed reason=" + error);
    }
  } catch (...) {
  }
#endif
}

void TextModel::stop_tp_worker() noexcept {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  if (state != nullptr && state->control != nullptr) {
    state->control->Interrupt();
  }
  // A model call blocked in an exchange would otherwise wait out the
  // exchange timeout before the worker sees the closed channel.
  if (state != nullptr && state->tp_scope != nullptr) {
    state->tp_scope->Abort("rank 1 is stopping");
  }
#endif
}

bool TextModel::finish_tp_store(bool peer_ended) {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  return state == nullptr || state->tp_executor == nullptr ||
         state->tp_executor->FinishPeerStore(state->tp_flush_bound, peer_ended);
#else
  (void)peer_ended;
  return true;
#endif
}

std::string TextModel::tp_failure() const {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  return state == nullptr ? std::string{} : state->TpFailure();
#else
  return {};
#endif
}

}  // namespace gufo::server
