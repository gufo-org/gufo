#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/model/cpp/generation_markup.hpp"
#include "src/serving/text/model/cpp/reasoning_tokens.hpp"
#include "src/serving/text/model/cpp/text_model_calls.hpp"
#include "src/serving/text/stop_sequences.hpp"

namespace gufo::server::detail {
namespace {

/// The client's check, which the lane and its copies hold.
std::function<bool()> HeldCheck(GufoTextModelCancel cancel) {
  if (cancel.check == nullptr)
    return {};
  if (cancel.retain != nullptr)
    cancel.context = cancel.retain(cancel.context);
  struct Held {
    GufoTextModelCancel cancel;
    explicit Held(const GufoTextModelCancel& check) : cancel(check) {}
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    ~Held() {
      if (cancel.release != nullptr)
        cancel.release(cancel.context);
    }
  };
  std::unique_ptr<Held> held;
  try {
    held = std::make_unique<Held>(cancel);
  } catch (...) {
    if (cancel.release != nullptr)
      cancel.release(cancel.context);
    throw;
  }
  return [held = std::shared_ptr<Held>(std::move(held))] {
    return held->cancel.check(held->cancel.context) != 0;
  };
}

/// Checks the lane's options and hands it over.
void Finish(const std::shared_ptr<const TextModelState>& state,
            std::unique_ptr<SchedulerLane> lane,
            const std::vector<std::string>& stops,
            const GufoTextModelCaller& caller,
            const GufoTextModelCancel& cancel, GufoTextModelLane* made) {
  if (const auto client = Text(caller.client); client.empty())
    lane->client_id = "anonymous";
  else
    lane->client_id = client;
  lane->pool = state->pool;
#if defined(GUFO_HAS_TP2)
  if (state->control != nullptr) {
    lane->tp_model = state;
    lane->cache_prompt =
        lane->cache_prompt &&
        state->tp_runner->Descriptor().capabilities.prefix_reuse;
  }
#endif
  // A prompt that does not fit the context is refused for that alone, when it
  // is submitted.
  if (lane->prompt.size() < state->max_context) {
    try {
      lane->sampling.Validate();
      ValidateStopSequences(stops);
    } catch (...) {
      // Refused when it is submitted, which a request that was cancelled
      // before never is; on a pair only once rank 1 knows it.
      if (lane->tp_model == nullptr)
        lane->failure = std::current_exception();
      else
        lane->invalid = std::current_exception();
    }
  }
  lane->external_cancellation = HeldCheck(cancel);
  *made = {
      .lane = lane.get(),
      .prompt_tokens = lane->prompt.size(),
      .cache_prompt = lane->cache_prompt,
      .cache_capture = lane->cache_capture,
      .adapted = lane->lora.active(),
      .external_cancellation = lane->external_cancellation != nullptr,
      .invalid = lane->failure != nullptr,
  };
  // `made` has it now.
  (void)lane.release();
}

void SetParse(GufoTextModelChat& chat, InitialOutputState initial,
              const AdmittedTools& tools, bool observe) {
  const auto& request = chat.decoded.chat;
  chat.parse.emplace(GenerationSetup{
      .initial = initial,
      .reasoning = chat.reasoning,
      .markup = RequestMarkup(tools),
      .response_format = request.response_format != nullptr,
      .constrained_tools = request.constrained_tools,
      .tool_choice = request.tool_choice,
      .tools = request.tools,
      .track_spans = chat.places_logprobs,
      .buffered = !observe && !chat.decoded.stream && !chat.places_logprobs,
  });
}

bool PrepareChat(void* /*context*/, const GufoTextModelCaller* caller,
                 GufoTextModelChat* chat, bool observe,
                 GufoTextModelCancel cancel, GufoTextModelLane* made,
                 const GufoTextModelOut* out) noexcept {
  *made = {};
  return Guard(out, [&] {
    const CallerScope scope(caller);
    const auto& state = chat->model;
    const auto& runner = state->runner();
    const auto& request = chat->decoded.chat;
    const bool again = chat->admitted;
    // The parser starts where the request as sent does.
    const auto parsed = runner.InitialOutputState(request);
    if (!again) {
      chat->selection = state->Admit(request.lora);
      chat->admitted = true;
    }
    state->RequireSupported(request, chat->decoded.sampling,
                            request.reasoning.enabled);
    auto sampling = chat->decoded.sampling;
    std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
    std::string tool_dialect;
    const auto constrained = ConstrainChatRequest(request, runner, &sampling,
                                                  &tool_format, &tool_dialect);
    const auto& effective = constrained ? *constrained : request;
    auto prompt = runner.PreparePrompt(effective);
    if (!prompt.has_value() || prompt->tokens.empty()) {
      // The caller may prepare it again; its reply is parsed without knowing
      // the dialect.
      if (!chat->parse) {
        chat->reasoning = {"<think>", "</think>"};
        SetParse(*chat, parsed, {}, observe);
      }
      return true;
    }
    const auto initial = runner.InitialOutputState(effective);
    if (request.reasoning.budget_tokens && !IsContent(initial))
      sampling.reasoning_budget = runner.BuildReasoningBudget(
          *request.reasoning.budget_tokens, prompt->tokens, initial);
    if (!chat->parse) {
      chat->reasoning = runner.ReasoningDelimiters();
      SetParse(
          *chat, parsed,
          {.dialect = std::move(tool_dialect),
           .qwen_verbatim_values = QwenVerbatimValues(runner, effective),
           .qwen_compact_call_header = QwenCompactCallHeader(runner, effective),
           .enforces_arguments = runner.EnforcesToolArguments(effective)},
          observe);
    }
    auto lane = std::make_unique<SchedulerLane>();
    lane->constraint_source =
        TpConstraintOf(*state, effective, sampling, initial);
    lane->prompt = std::move(prompt->tokens);
    lane->prompt_context = std::move(prompt->context);
    lane->SetLora(chat->selection);
    lane->cache_prompt = request.cache_prompt;
    lane->cache_persist = request.cache_persist;
    lane->cache_capture = request.cache_capture;
    lane->cache_prefix_tokens = prompt->cache_prefix_tokens;
    lane->shared_prefix_tokens = prompt->shared_prefix_tokens;
    lane->chat_template = true;
    lane->sampling = std::move(sampling);
    lane->initial = initial;
    if (!again)
      lane->traced_initial = initial;
    Finish(state, std::move(lane), request.stop_sequences, *caller, cancel,
           made);
    return true;
  });
}

sampling::SamplingConfig SamplingOf(const TextModelState& state,
                                    const GufoTextModelCompletion& request) {
  if (request.own_sampling != nullptr)
    return *static_cast<const sampling::SamplingConfig*>(request.own_sampling);
  sampling::SamplingConfig config;
  if (const auto error = ReadSampling(state, *request.sampling, &config))
    throw std::runtime_error(error->message);
  // The request alone decides, not the server's sampling defaults.
  config.logprobs =
      request.has_logprobs ? std::optional(request.top_logprobs) : std::nullopt;
  return config;
}

bool PrepareCompletion(void* context, const GufoTextModelCaller* caller,
                       const GufoTextModelCompletion* completion,
                       GufoTextModelCancel cancel, GufoTextModelLane* made,
                       const GufoTextModelOut* out) noexcept {
  *made = {};
  return WithModel(context, out, [&](const auto& state) {
    const CallerScope scope(caller);
    auto sampling = SamplingOf(*state, *completion);
    std::vector<std::string> stops;
    stops.reserve(completion->stop_count);
    for (const auto stop : std::span(completion->stops, completion->stop_count))
      stops.emplace_back(Text(stop));
    auto selection =
        state->Admit(AdaptersOf(completion->lora, completion->lora_count));
    state->RequireSupported({}, sampling, state->reasoning_defaults.enabled);
    auto tokens = state->runner().Tokenize(Text(completion->prompt));
    if (tokens.empty())
      return true;
    auto lane = std::make_unique<SchedulerLane>();
    lane->prompt = std::move(tokens);
    lane->SetLora(std::move(selection));
    lane->cache_prompt = completion->cache_prompt;
    lane->cache_persist = completion->cache_persist;
    lane->cache_capture = completion->cache_capture;
    lane->stop_at_eos = !completion->ignore_eos;
    lane->sampling = std::move(sampling);
    Finish(state, std::move(lane), stops, *caller, cancel, made);
    return true;
  });
}

void TraceStart(void* /*context*/, const GufoTextModelCaller* caller,
                void* lane, std::uint64_t id, std::size_t /*max_tokens*/,
                std::size_t token_limit) noexcept {
  if (!Trace::Enabled())
    return;
  try {
    const CallerScope scope(caller);
    StartTrace(LaneOf(lane), id, token_limit);
  } catch (...) {
    // A lost record must not end a request.
  }
}

void TraceEnd(void* lane, const GufoSchedulerEvent* end, bool cancelled,
              const std::size_t* piece_ends,
              std::size_t piece_end_count) noexcept {
  try {
    EndTrace(LaneOf(lane), *end, cancelled,
             std::span(piece_ends, piece_end_count));
  } catch (...) {
    // As above.
  }
}

std::size_t ReasoningTokens(const SchedulerLane& lane,
                            const GufoSchedulerEvent& end) {
  const auto& runner = lane.pool->runner();
  const auto reasoning = runner.ReasoningDelimiters();
  // A runner may publish markup its raw tokens never spell, so count in the
  // emitted text when the scheduler recorded it.
  if (end.piece_end_count != 0)
    return CountReasoningTokens(Text(end.text),
                                std::span(end.piece_ends, end.piece_end_count),
                                lane.initial, reasoning);
  const std::vector<tokenization::TokenId> tokens(end.tokens,
                                                  end.tokens + end.token_count);
  return CountReasoningTokens(tokens, lane.initial, reasoning,
                              [&runner](tokenization::TokenId token) {
                                return runner.Decode(std::span(&token, 1));
                              });
}

bool LaneEnd(void* /*context*/, void* lane, const GufoSchedulerEvent* end,
             GufoTextModelLaneEnd* facts,
             const GufoTextModelOut* out) noexcept {
  return Guard(out, [&] {
    auto& self = LaneOf(lane);
    self.ended_logprobs.assign(self.logprobs.begin(), self.logprobs.end());
    *facts = {
        .reasoning_tokens = ReasoningTokens(self, *end),
        .incremental_prefill = self.incremental_prefill,
        .cache_miss_reason = Slice(self.cache_miss_reason),
        .logprobs = self.ended_logprobs.data(),
        .logprobs_count = self.ended_logprobs.size(),
    };
    if (const auto& cache = self.component_cache) {
      self.component_cache_json = ComponentCacheJson(*cache).dump();
      facts->has_component_cache = true;
      facts->component_reuse = Slice(cache->reuse);
      facts->component_captures = cache->captures;
      facts->component_captured_bytes = cache->captured_bytes;
      facts->component_ledger_bytes = cache->ledger.total_bytes;
      facts->component_cache_json = Slice(self.component_cache_json);
    }
    return true;
  });
}

void LaneFailure(void* lane, const GufoTextModelOut* out) noexcept {
  if (const auto& failure = LaneOf(lane).failure)
    (void)Fail(out, failure);
  else
    (void)Fail(out, GUFO_TEXT_MODEL_THREW,
               "text generation scheduler failed internally");
}

}  // namespace

void AddLaneCalls(GufoTextModel& calls) {
  calls.prepare_chat = PrepareChat;
  calls.prepare_completion = PrepareCompletion;
  calls.trace_start = TraceStart;
  calls.trace_end = TraceEnd;
  calls.lane_end = LaneEnd;
  calls.lane_failure = LaneFailure;
}

}  // namespace gufo::server::detail
