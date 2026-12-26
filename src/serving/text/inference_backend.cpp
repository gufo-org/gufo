#include "src/serving/text/inference_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/ext/host_budget.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"
#include "src/serving/text/text_model_runner.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/ext/text_tp.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/serving/text/tp_executor.hpp"
#include "src/serving/text/tp_serve.hpp"
#endif

namespace gufo::server {

namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) {
  return !config.directory.empty() && config.capacity_bytes > 0;
}

#if defined(GUFO_HAS_TP2)
/// Binds the runner's collective scope to the instruction index of the model
/// call running on this rank, so a call's exchanges pair only with the same
/// call's exchanges on the peer, whichever requests are open.
class RunnerCallScope final : public TpCallScope {
public:
  explicit RunnerCallScope(std::shared_ptr<const ext::TextModelRunner> runner)
      : runner_(std::move(runner)),
        hooks_(ext::experimental::TpHooks(*runner_)) {}
  [[nodiscard]] bool Begin(std::uint64_t index, std::string* error) override {
    return hooks_ == nullptr || hooks_->BeginTpOperation(index, error);
  }
  [[nodiscard]] bool End(std::uint64_t index, std::string* error) override {
    return hooks_ == nullptr || hooks_->EndTpOperation(index, error);
  }
  void Abort(std::string reason) noexcept override {
    if (hooks_ != nullptr) {
      hooks_->AbortTpOperation(reason);
    }
  }

private:
  std::shared_ptr<const ext::TextModelRunner> runner_;
  const ext::experimental::TpTextRunner* hooks_;
};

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
#endif

/// How a request reaches the scheduler, beside its prompt and sampling.
struct TextSubmission {
  ext::InitialOutputState initial{ext::InitialOutputState::kContent};
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  std::string tool_dialect;
  bool qwen_verbatim_values{false};
  bool qwen_compact_call_header{false};
  bool enforces_tool_arguments{true};
#if defined(GUFO_HAS_TP2)
  std::optional<TpConstraintSource> constraint_source;
#endif
};

}  // namespace

std::size_t CountReasoningTokens(
    std::string_view text, std::span<const std::size_t> ends,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning) {
  using State = TextGenerationBackend::InitialOutputState;
  if (TextGenerationBackend::IsContent(initial) || reasoning.close.empty() ||
      (initial == State::kAuto && reasoning.open.empty()))
    return 0;
  std::size_t begin = 0;
  if (initial == State::kAuto) {
    const auto leading = text.find_first_not_of(" \t\r\n");
    if (leading == std::string_view::npos ||
        !text.substr(leading).starts_with(reasoning.open))
      return 0;
    begin = leading + reasoning.open.size();
  } else if (text.starts_with(reasoning.open)) {
    begin = reasoning.open.size();
  }
  const auto end = std::min(text.find(reasoning.close, begin), text.size());
  if (begin >= end)
    return 0;
  const auto first = std::ranges::upper_bound(ends, begin);
  const auto last = std::lower_bound(first, ends.end(), end);
  return static_cast<std::size_t>(last - first) + 1;
}

std::size_t CountReasoningTokens(
    std::span<const tokenization::TokenId> tokens,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning,
    const std::function<std::string(tokenization::TokenId)>& decode) {
  // The parsers match delimiters in text, and tokens at their edges can merge
  // with neighbouring output, so match in text too and map back to tokens.
  std::string text;
  std::vector<std::size_t> ends;
  ends.reserve(tokens.size());
  for (const auto token : tokens) {
    text += decode(token);
    ends.push_back(text.size());
  }
  return CountReasoningTokens(text, ends, initial, reasoning);
}

struct InferenceBackend::Impl {
  struct State {
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::shared_ptr<TextLoraRegistry> registry;
    LoraSnapshot Admit(std::span<const ext::TextLoraScale> entries) const {
      if (registry)
        return registry->Admit(entries);
      if (!entries.empty())
        throw std::invalid_argument("lora entry 0: no registered adapters");
      return {};
    }
    /// Refuses a request the runner cannot honor, before any of its work. The
    /// server's own defaults never refuse one: its reasoning budget, and its
    /// sampling, which depends on the thinking mode.
    void RequireSupported(const ChatRequest& request,
                          sampling::SamplingConfig sampling,
                          std::optional<bool> thinking) const {
      const auto defaults = sampling_defaults.Resolve(thinking);
      const sampling::SamplingConfig neutral;
      const auto keep_own = [&](auto field) {
        if (sampling.*field == defaults.*field)
          sampling.*field = neutral.*field;
      };
      keep_own(&sampling::SamplingConfig::min_p);
      keep_own(&sampling::SamplingConfig::repeat_penalty);
      keep_own(&sampling::SamplingConfig::frequency_penalty);
      keep_own(&sampling::SamplingConfig::presence_penalty);
      std::optional<ChatRequest> own;
      if (request.reasoning.budget_tokens &&
          request.reasoning.budget_tokens == reasoning_defaults.budget_tokens) {
        own = request;
        own->reasoning.budget_tokens.reset();
      }
      if (const auto reason = scheduler->runner().UnsupportedReason(
              own ? *own : request, sampling);
          !reason.empty())
        throw std::invalid_argument(reason);
    }
    std::string model_id;
    std::vector<std::string> extra_model_ids;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    std::optional<std::uint32_t> draft_limit;
    bool supports_images{false};
    ReasoningOptions reasoning_defaults;
    std::string model_path;
    std::string build_info;
    /// What the members above say, for the routes.
    std::optional<ModelRecord> record;
    [[nodiscard]] ModelRecord MakeRecord() const {
      std::vector<std::string> names{model_id};
      names.insert(names.end(), extra_model_ids.begin(), extra_model_ids.end());
      return ModelRecord({
          .names = std::move(names),
          .path = model_path,
          .version = build_info,
          .context = max_context,
          .images = supports_images,
          .lora_count = registry ? registry->size() : 0,
          .max_tokens = sampling_defaults.max_tokens,
          .reasoning = reasoning_defaults,
          .sampling = {sampling_defaults.Resolve({}),
                       sampling_defaults.Resolve(false),
                       sampling_defaults.Resolve(true)},
      });
    }
#if defined(GUFO_HAS_TP2)
    /// Rank 0 of a TP2 pair: the runner that sends rank 1 each model call,
    /// the control channel and the broker of rank 1's responses.
    std::shared_ptr<TpMirroredRunner> tp_runner;
    std::shared_ptr<TpControlChannel> control;
    std::shared_ptr<TpResponseBroker> response_broker;
    /// Rank 1: executes rank 0's model calls. It serves no requests of its
    /// own, so it has no scheduler.
    std::shared_ptr<TpExecutor> tp_executor;
    /// Rank 1: how long it finishes its store's writes when it stops.
    std::chrono::milliseconds tp_flush_bound{0};
    /// Rank 1: its model calls' collective scope, which a stop aborts.
    std::shared_ptr<TpCallScope> tp_scope;
    /// TP2 requests between their command to rank 1 and its verdict, at most
    /// `tp_max_requests`, and the next request's sequence (zero means "no
    /// single request" to the instruction protocol).
    struct TpRequests {
      std::atomic<std::size_t> open{0};
      std::atomic<std::uint64_t> next{1};
    };
    std::shared_ptr<TpRequests> tp_requests;
    std::size_t tp_max_requests{0};
#endif
  };

#if defined(GUFO_HAS_TP2)
  /// One TP2 request on rank 0, from the command that opens it on rank 1 to
  /// rank 1's verdict. Requests run concurrently: each model call names its
  /// request, so rank 1 keeps every open request apart.
  class TpRequest {
  public:
    TpRequest(std::shared_ptr<const State> state, std::uint64_t sequence)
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
    std::shared_ptr<const State> state_;
    std::uint64_t sequence_{0};
    bool finished_{false};
  };
#else
  class TpRequest {
  public:
    [[nodiscard]] bool finished() const noexcept { return true; }
    [[nodiscard]] std::string Finish() noexcept { return {}; }
  };
#endif

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        InitialOutputState initial = InitialOutputState::kContent,
        std::optional<sampling::JsonConstraint::ToolFormat> tool_format = {},
        std::string tool_dialect = {}, bool qwen_verbatim_values = false,
        bool qwen_compact_call_header = false,
        bool enforces_tool_arguments = true)
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          tool_format_(tool_format),
          tool_dialect_(std::move(tool_dialect)),
          qwen_verbatim_values_(qwen_verbatim_values),
          qwen_compact_call_header_(qwen_compact_call_header),
          enforces_tool_arguments_(enforces_tool_arguments),
          initial_(initial),
          reasoning_(state_->scheduler->runner().ReasoningDelimiters()) {}

    /// Hands the request its TP2 half, which it then ends.
    void AttachTp(std::unique_ptr<TpRequest> tp) noexcept {
      tp_ = std::move(tp);
    }

    ~ScheduledGenerationRequest() override {
      // A TP2 request whose result was never collected must still end on
      // rank 1, which otherwise keeps it open, and settle the requests that
      // reused its state.
      if (tp_ != nullptr && !tp_->finished()) {
        request_.Cancel();
        try {
          (void)request_.Wait({}, {}, {});
        } catch (...) {
        }
        (void)tp_->Finish();
      }
    }

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      std::exception_ptr local_error;
      Result result;
      try {
        result = request_.Wait(on_token, on_progress, on_start);
      } catch (...) {
        local_error = std::current_exception();
      }
      if (tp_ != nullptr) {
        // Rank 0 makes no further model calls for the request once its own
        // wait returns, so the request can end on rank 1 too.
        const auto problem = tp_->Finish();
        if (local_error == nullptr && !problem.empty()) {
          throw std::runtime_error(problem);
        }
      }
      if (local_error != nullptr) {
        std::rethrow_exception(local_error);
      }
      const auto& runner = state_->scheduler->runner();
      // A runner may publish markup its raw tokens never spell, so count in
      // the emitted text when the scheduler recorded it.
      result.reasoning_tokens =
          !result.piece_ends.empty()
              ? CountReasoningTokens(result.text, result.piece_ends, initial_,
                                     reasoning_)
              : CountReasoningTokens(
                    result.tokens, initial_, reasoning_,
                    [&runner](tokenization::TokenId token) {
                      return runner.Decode(std::span(&token, 1));
                    });
      return result;
    }

    /// Never blocks: it may run inside `Wait`'s token callback. The scheduler
    /// stops the request between model calls, and `Wait` then ends it.
    void Cancel() noexcept override { request_.Cancel(); }

    ext::ReasoningMarkup ReasoningDelimiters() const override {
      return reasoning_;
    }

    std::optional<sampling::JsonConstraint::ToolFormat> ToolFormat()
        const override {
      return tool_format_;
    }

    std::optional<std::string> ToolDialectId() const override {
      return tool_dialect_;
    }

    bool QwenVerbatimValues() const override { return qwen_verbatim_values_; }

    bool QwenCompactCallHeader() const override {
      return qwen_compact_call_header_;
    }

    bool EnforcesToolArguments() const override {
      return enforces_tool_arguments_;
    }

  private:
    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    const std::optional<sampling::JsonConstraint::ToolFormat> tool_format_;
    const std::string tool_dialect_;
    const bool qwen_verbatim_values_;
    const bool qwen_compact_call_header_;
    const bool enforces_tool_arguments_;
    const InitialOutputState initial_;
    const ext::ReasoningMarkup reasoning_;
    std::unique_ptr<TpRequest> tp_;
  };

  using Submission = TextSubmission;

  /// Submits a request to the scheduler. On rank 0 of a TP2 pair it first
  /// tells rank 1 about it: the mirrored runner sends rank 1 each model call
  /// the scheduler then makes, and the scheduler decides everything else
  /// (sampling, stop sequences, cancellation between model calls, streaming)
  /// as on one host.
  static std::shared_ptr<ScheduledGenerationRequest> Submit(
      const std::shared_ptr<const State>& state,
      std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output,
      TextRequestMetadata metadata, Submission submission) {
#if defined(GUFO_HAS_TP2)
    if (state->control != nullptr) {
      return SubmitTp(state, std::move(prompt), max_tokens, sampling,
                      is_cancelled, stream_output, std::move(metadata),
                      std::move(submission));
    }
#endif
    auto scheduled = state->scheduler->Submit(
        std::move(prompt), max_tokens, sampling, is_cancelled, stream_output,
        std::move(metadata));
    return std::make_shared<ScheduledGenerationRequest>(
        state, std::move(scheduled), submission.initial, submission.tool_format,
        std::move(submission.tool_dialect), submission.qwen_verbatim_values,
        submission.qwen_compact_call_header,
        submission.enforces_tool_arguments);
  }

#if defined(GUFO_HAS_TP2)
  static std::shared_ptr<ScheduledGenerationRequest> SubmitTp(
      const std::shared_ptr<const State>& state,
      std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output,
      TextRequestMetadata metadata, Submission submission) {
    // The scheduler would refuse these too, but only after rank 1 was told
    // about the request, and a refused command is a failed request rather
    // than a client error.
    if (prompt.size() >= state->max_context) {
      // As the scheduler reports it, so the API names the sizes alike.
      throw core::PromptTooLong(
          prompt.size(), state->max_context == 0 ? 0 : state->max_context - 1,
          "prompt has " + std::to_string(prompt.size()) +
              " tokens but the context is " +
              std::to_string(state->max_context) +
              "; increase --context or shorten the conversation");
    }
    // Resolve the budget as the scheduler does, so rank 1 is told the one
    // rank 0 uses: zero, a request without `max_tokens`, means "until the
    // context is full".
    const std::size_t available = state->max_context - prompt.size();
    if (max_tokens == 0 || max_tokens > available) {
      max_tokens = available;
    }
    if (max_tokens > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument(
          "TP2 token budget exceeds the protocol range");
    }
    if (metadata.cache_prefix_tokens > prompt.size()) {
      throw std::invalid_argument("TP cache prefix exceeds request prompt");
    }
    metadata.cache_prompt =
        metadata.cache_prompt &&
        state->tp_runner->Descriptor().capabilities.prefix_reuse;
    TpControlCommand begin{
        .max_tokens = static_cast<std::uint32_t>(max_tokens),
        .cache_prompt = metadata.cache_prompt,
        .cache_prefix_tokens =
            static_cast<std::uint32_t>(metadata.cache_prefix_tokens),
        .client_id = metadata.client_id,
        .sampling = sampling,
        .constraint_source = std::move(submission.constraint_source),
        .stop_at_eos = metadata.stop_at_eos,
    };
    if (sampling.reasoning_budget != nullptr) {
      begin.reasoning_budget = sampling.reasoning_budget->tokens;
      begin.reasoning_initial = submission.initial;
    }
    if (metadata.prompt_context != nullptr) {
      begin.prompt_context =
          state->tp_runner->EncodePromptContext(*metadata.prompt_context);
    }
    begin.prompt_tokens.reserve(prompt.size());
    for (const auto token : prompt) {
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
                                     begin.constraint_source.has_value());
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
      metadata.prompt_context = std::make_shared<TpRequestContext>(
          begin.sequence, std::move(metadata.prompt_context));
      auto scheduled = state->scheduler->Submit(
          std::move(prompt), max_tokens, sampling, is_cancelled, stream_output,
          std::move(metadata));
      auto request = std::make_shared<ScheduledGenerationRequest>(
          state, std::move(scheduled), submission.initial,
          submission.tool_format, std::move(submission.tool_dialect),
          submission.qwen_verbatim_values, submission.qwen_compact_call_header,
          submission.enforces_tool_arguments);
      // Only once nothing else can throw, so the catch below still owns it.
      request->AttachTp(std::move(tp));
      return request;
    } catch (...) {
      // Rank 0 made no model call for the request, so it ends on rank 1 with
      // none either.
      (void)tp->Finish();
      throw;
    }
  }
#endif

  // Prepares and runs a chat when waited, with the selection admitted at
  // its start.
  class DeferredChat final : public GenerationRequest {
  public:
    using Run =
        std::function<Result(const TokenCallback&, const CancellationCheck&)>;
    DeferredChat(Run run, CancellationCheck external)
        : run_(std::move(run)), external_(std::move(external)) {}
    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel))
        throw std::logic_error("generation request was already consumed");
      return run_(on_token, [this] {
        return cancelled_.load(std::memory_order_acquire) ||
               (external_ && external_());
      });
    }
    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    Run run_;
    CancellationCheck external_;
    std::atomic<bool> waited_{false}, cancelled_{false};
  };

  // Uses only `state`, so a deferred request may outlive the backend.
  static Result Chat(const std::shared_ptr<const State>& state,
                     const ChatRequest& request, LoraSnapshot selection,
                     std::size_t max_tokens,
                     const sampling::SamplingConfig& sampling_config,
                     const CancellationCheck& is_cancelled,
                     const TokenCallback& on_token);

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  /// Makes `next` the state that readers get from now on. The caller holds
  /// `state_mutex`.
  void Publish(std::shared_ptr<State> next) {
    next->record = next->MakeRecord();
    state = std::move(next);
  }

  static Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      InitialOutputState initial = InitialOutputState::kContent,
      bool cache_persist = true, bool chat_template = false,
      bool cache_capture = true, LoraSnapshot lora = {},
      std::size_t shared_prefix_tokens = 0, Submission submission = {}) {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    submission.initial = initial;
    const auto generation =
        Submit(current, std::move(prompt_tokens), max_tokens, sampling,
               is_cancelled, static_cast<bool>(on_token),
               TextRequestMetadata{
                   .client_id = std::move(client_id),
                   .deadline = std::nullopt,
                   .request_start = request_start,
                   .prompt_context = std::move(context),
                   .lora = std::move(lora),
                   .cache_prompt = cache_prompt,
                   .cache_persist = cache_persist,
                   .cache_capture = cache_capture,
                   .cache_prefix_tokens = cache_prefix_tokens,
                   .shared_prefix_tokens = shared_prefix_tokens,
                   .stop_sequences = stop_sequences,
                   .chat_template = chat_template,
                   .initial_output_state = {},
               },
               std::move(submission));
    return generation->Wait(on_token, {}, {});
  }

  mutable std::mutex state_mutex;
  std::shared_ptr<const State> state;
#if defined(GUFO_HAS_TP2)
  /// This rank's pair, from `set_tp_pair`, and the settings its handshake
  /// compares that the runner does not report.
  std::shared_ptr<TpServePair> tp_pair;
  std::uint32_t tp_max_draft_tokens{0};
  bool tp_yarn{false};
  std::string tp_provider_id;
#endif
};

InferenceBackend::InferenceBackend() : impl_(std::make_unique<Impl>()) {}

InferenceBackend::~InferenceBackend() = default;

bool InferenceBackend::load(std::shared_ptr<ext::TextModelRunner> runner,
                            std::string* error, std::size_t session_count,
                            TextSchedulerPolicy scheduler_policy,
                            const TextDiskCacheConfig& disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const ext::TextLoraOptions& lora) {
  if (runner == nullptr) {
    if (error && error->empty()) {
      SetError(error, "Runner must not be null");
    }
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  try {
    const auto desc = runner->Descriptor();
    if (desc.sampling_defaults.has_value()) {
      sampling::ValidateTextSamplingDefaults(*desc.sampling_defaults);
    }
    auto new_state = std::make_unique<Impl::State>();
    if (!lora.files.empty()) {
      new_state->registry = std::make_shared<TextLoraRegistry>(*runner, lora);
      runner->TextLora()->FinalizeRegistration(session_count);
    }
    new_state->model_path = desc.model_id;
    new_state->sampling_defaults.max_tokens = 0;
    new_state->sampling_defaults.provider =
        desc.sampling_defaults.has_value()
            ? desc.sampling_defaults
            : sampling::PresetDefaults(desc.sampling_preset);
    new_state->sampling_defaults.sampling = sampling::SamplingConfig{};
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = desc.capabilities.supports_vision;
    new_state->model_id = desc.model_id;
    new_state->max_context = desc.max_context;
    new_state->draft_limit = desc.draft_limit;
#if defined(GUFO_HAS_TP2)
    std::shared_ptr<TpMirroredRunner> tp_runner;
    if (const auto pair = impl_->tp_pair) {
      if (desc.scheduling.pass_tokens >
          std::numeric_limits<std::uint32_t>::max()) {
        SetError(error, "the prefill pass exceeds the TP control range");
        return false;
      }
      // Both ranks must run the same model the same way: the handshake
      // compares what decides the shape of every call, and the files the
      // ranks loaded.
      const auto* hooks = ext::experimental::TpHooks(*runner);
      const auto files = hooks != nullptr ? hooks->TpModelIdentity() : "";
      if (files.empty()) {
        SetError(error, "the TP runner cannot identify its model files");
        return false;
      }
      crypto::Sha256Hasher identity;
      for (const std::string_view part :
           {std::string_view(impl_->tp_provider_id), std::string_view(files)}) {
        identity.Update(
            {reinterpret_cast<const std::uint8_t*>(part.data()), part.size()});
        identity.Update({reinterpret_cast<const std::uint8_t*>("\n"), 1});
      }
      TpControlConfig control_config{
          .rank = pair->rank,
          .world_size = pair->world_size,
          .max_context = desc.max_context,
          .max_draft_tokens = impl_->tp_max_draft_tokens,
          // "use_mtp" here means a speculative backend is active, not the
          // model's (session-)batching capability. Deriving it from the
          // capability made the TP=2 control handshake impossible for
          // batch-capable engines (e.g. inkling2) when no speculative
          // backend is configured: the capability flag is true whenever the
          // engine batch-decodes sessions, while tp_max_draft_tokens is
          // zero without --speculative, so the validator always rejected
          // the pair. Derive it from the configured draft width instead —
          // non-zero exactly when a speculative backend is active.
          .use_mtp = impl_->tp_max_draft_tokens != 0,
          .prefill_chunk_tokens =
              static_cast<std::uint32_t>(desc.scheduling.pass_tokens),
          .sessions = static_cast<std::uint32_t>(session_count),
          .vision = desc.capabilities.supports_vision,
          .yarn = impl_->tp_yarn,
          .model_identity = identity.Finish(),
          .disk_cache_bytes = DiskCacheEnabled(disk_cache_config)
                                  ? disk_cache_config.capacity_bytes
                                  : 0,
          .decode_rows = hooks->TpDecodeRows(),
      };
      std::string control_error;
      if (!pair->control->Handshake(control_config, &control_error,
                                    pair->link.load_timeout)) {
        SetError(error, "TP handshake failed: " + control_error);
        return false;
      }
      if (const auto rows = pair->control->decode_rows(); rows != 0)
        hooks->LimitTpDecodeRows(rows);
      new_state->control = pair->control;
      new_state->tp_requests = std::make_shared<Impl::State::TpRequests>();
      new_state->tp_max_requests =
          session_count + scheduler_policy.max_pending_requests;
      auto scope = std::make_shared<RunnerCallScope>(runner);
      if (pair->rank != 0) {
        // Rank 1 serves nothing itself: it executes rank 0's model calls on
        // as many states as rank 0's cache creates, and stores its half of
        // the checkpoints that cache retains, in RAM as large as rank 0's
        // backing and on a disk tier of the capacity rank 0's has (the
        // handshake refused a pair whose capacities differ).
        Logger::Info("loader", "event=load_phase phase=sessions " +
                                   Logger::MemoryStatus());
        cache::TpPeerStoreOptions store;
        if (DiskCacheEnabled(disk_cache_config)) {
          store.disk_directory = disk_cache_config.directory;
          store.disk_bytes = disk_cache_config.capacity_bytes;
          // Taken before the pairing; a pair made without one (tests) waits
          // here for a previous rank 1 still finishing its writes.
          store.lock = pair->peer_store_lock;
          store.lock_wait = kTpPeerStoreLockWait;
        }
        new_state->tp_flush_bound = kTpPeerStoreFlushBound;
        new_state->tp_scope = scope;
        new_state->tp_executor = std::make_shared<TpExecutor>(
            std::move(runner), session_count, pair->bulk, std::move(scope),
            std::move(store), std::nullopt, /*peer_budget=*/true,
            pair->link.load_timeout);
        const std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->Publish(std::move(new_state));
        return true;
      }
      new_state->response_broker = std::make_shared<TpResponseBroker>(
          pair->control, new_state->tp_max_requests);
      tp_runner = std::make_shared<TpMirroredRunner>(
          std::move(runner),
          std::make_shared<TpControlInstructionSink>(
              pair->control, new_state->response_broker),
          pair->bulk, pair->link, std::move(scope));
      new_state->tp_runner = tp_runner;
      runner = tp_runner;
    }
#endif
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = disk_cache_config.directory,
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
          .max_age = disk_cache_config.max_age,
      };
    }
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    // Functional checks accept drafts in a drafterless mode only from a
    // runner that verifies grammar forced tokens (tests/functional/run.py).
    if (desc.capabilities.constrained_multi_token_decode)
      Logger::Info("loader",
                   "event=runner_capability "
                   "constrained_multi_token_decode=on");
    // Rank 1 keeps half of every checkpoint rank 0's cache retains: an
    // automatic size stays within what rank 1's store can hold.
    std::function<std::size_t()> automatic_ram_limit;
#if defined(GUFO_HAS_TP2)
    if (tp_runner != nullptr) {
      automatic_ram_limit = [tp_runner,
                             timeout = impl_->tp_pair->link.load_timeout] {
        const auto ceiling = tp_runner->PeerCacheCeiling(timeout);
        if (ceiling == 0)
          throw std::runtime_error(
              "rank 1 has no free host memory for its half of the prompt "
              "cache: free memory on rank 1, or run both ranks with "
              "--cache-ram-bytes off");
        Logger::Info("tp", "event=tp_peer_cache_ceiling bytes=" +
                               std::to_string(ceiling));
        return ceiling;
      };
    }
#endif
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config, std::move(automatic_ram_limit));
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), scheduler_policy);
#if defined(GUFO_HAS_TP2)
    // Rank 1 sizes its half of the checkpoints from what this cache
    // committed; it waits for this before it serves.
    if (tp_runner != nullptr) {
      tp_runner->SendCacheBudget();
    }
#endif
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->Publish(std::move(new_state));
    }
    return true;
  } catch (const std::bad_alloc&) {
    SetError(error, "out of host memory while preparing " +
                        std::to_string(session_count) + " sessions");
    return false;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

#if defined(ENGINE_ENABLE_HIP)
bool InferenceBackend::load(const std::string& model_path, std::string* error,
                            std::uint32_t max_context,
                            std::size_t session_count,
                            TextSchedulerPolicy scheduler_policy,
                            const TextSpeculativeConfig& speculative_config,
                            const TextDiskCacheConfig& disk_cache_config,
                            const std::string& vision_model_path,
                            TextRunnerRamCacheOptions ram_cache_config,
                            bool enable_yarn,
                            const PrepareRunnerOptions& prepare_runner_options,
                            const LoadProgress& on_progress) {
  // Stage boundaries, as rough shares of a typical load: the runner loads the
  // weights, then the sessions are prepared and the disk tier is walked.
  const auto report = [&](double progress, std::string_view message) {
    if (on_progress)
      on_progress(progress, message);
  };
  report(0.0, "Opening model");
  // Under a cgroup limit, the first sample is the baseline from which the
  // host budget tells whether this kernel charges GTT to the cgroup; take it
  // before weights and session state allocate. Serve, the CLI and tensor
  // parallel ranks all load here.
  (void)ext::SampleHostMemory();
  std::shared_ptr<const core::GgufReader> reader;
  const ext::TextProvider* provider = nullptr;
  if (std::error_code ec; std::filesystem::is_directory(model_path, ec)) {
    provider = ext::ProbeTextProvider(std::string_view(model_path));
  } else {
    std::string load_error;
    auto reader_owner = core::GgufReader::OpenFile(
        model_path, &load_error, {.allow_unsized_tensors = true});
    if (reader_owner == nullptr) {
      SetError(error, "Failed to open GGUF: " + load_error);
      return false;
    }
    reader = std::move(reader_owner);
    provider = ext::ProbeTextProvider(*reader);
    if (provider == nullptr && reader->FirstUnsizedTensor() != nullptr) {
      // No provider owns this layout: keep the reader's own diagnostic.
      SetError(error, "Failed to open GGUF: " + reader->UnsizedTensorError());
      return false;
    }
  }
  if (provider == nullptr || provider->create == nullptr) {
    SetError(error, "No text provider found for model architecture");
    return false;
  }
  ext::TextRunnerOptions options{
      .model_path = model_path,
      .reader = reader,
      .max_context = max_context,
      .session_count = session_count,
      .speculative = speculative_config,
      .vision_model_path = vision_model_path,
      .disk_cache = disk_cache_config,
      .ram_cache = ram_cache_config,
      .enable_yarn = enable_yarn,
  };
  if (prepare_runner_options &&
      !prepare_runner_options(*provider, reader.get(), &options, error)) {
    return false;
  }
  report(0.05, "Loading weights");
  std::shared_ptr<ext::TextModelRunner> runner;
#if defined(GUFO_HAS_TP2)
  if (impl_->tp_pair != nullptr) {
    const auto factory =
        ext::experimental::FindTpTextRunnerFactory(provider->id);
    if (factory == nullptr) {
      SetError(error, "provider " + provider->id +
                          " cannot run with --tp-world-size 2");
      return false;
    }
    if (!options.lora.files.empty()) {
      SetError(error, "TP=2 does not serve LoRA adapters yet");
      return false;
    }
    // Either drafter (MTP, or a draft model such as DSpark) bounds the
    // pair's cycles; both ranks must agree on it.
    impl_->tp_max_draft_tokens =
        options.speculative.backend != ext::TextSpeculativeBackend::kDisabled
            ? options.speculative.max_draft_tokens
            : 0;
    impl_->tp_yarn = enable_yarn;
    impl_->tp_provider_id = provider->id;
    runner = factory(options, impl_->tp_pair->runner, error);
  } else {
    runner = provider->create(options, error);
  }
#else
  runner = provider->create(options, error);
#endif
  if (runner == nullptr) {
    return false;
  }
  report(0.9, "Preparing sessions and cache");
  return load(std::move(runner), error, session_count, scheduler_policy,
              disk_cache_config, ram_cache_config, options.lora);
}

#else
bool InferenceBackend::load(const std::string&, std::string* error,
                            std::uint32_t, std::size_t, TextSchedulerPolicy,
                            const TextSpeculativeConfig&,
                            const TextDiskCacheConfig&, const std::string&,
                            TextRunnerRamCacheOptions, bool,
                            const PrepareRunnerOptions&, const LoadProgress&) {
  SetError(error, "HIP engine is disabled");
  return false;
}
#endif

void InferenceBackend::set_tp_pair(std::shared_ptr<TpServePair> pair) {
#if defined(GUFO_HAS_TP2)
  impl_->tp_pair = std::move(pair);
#else
  (void)pair;
#endif
}

bool InferenceBackend::run_tp_worker(std::string* error) {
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

void InferenceBackend::end_tp_pair() noexcept {
#if defined(GUFO_HAS_TP2)
  try {
    std::shared_ptr<const Impl::State> state;
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      if (impl_->state == nullptr || impl_->state->control == nullptr ||
          impl_->state->tp_runner == nullptr) {
        return;
      }
      state = std::move(impl_->state);
    }
    const auto control = state->control;
    const auto runner = state->tp_runner;
    const std::weak_ptr<TextGenerationScheduler> scheduler = state->scheduler;
    // Rank 1's disk halves follow rank 0's disk entries: the cache goes
    // first, with the scheduler that owns it, which finishes its disk writes
    // and posts their notices while the pair still serves cache calls. The
    // release runs on its own thread so that the bound covers it too: a
    // scheduler or cache that is still closing then is left to the process
    // exit.
    const auto deadline =
        std::chrono::steady_clock::now() + kTpPeerStoreFlushBound;
    auto released = std::make_shared<std::promise<void>>();
    auto finished = released->get_future();
    std::thread release([state = std::move(state), released]() mutable {
      state.reset();
      released->set_value();
    });
    bool held = finished.wait_until(deadline) != std::future_status::ready;
    if (held) {
      release.detach();
    } else {
      release.join();
    }
    while (!held && !scheduler.expired()) {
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

void InferenceBackend::stop_tp_worker() noexcept {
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

bool InferenceBackend::finish_tp_store(bool peer_ended) {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  return state == nullptr || state->tp_executor == nullptr ||
         state->tp_executor->FinishPeerStore(state->tp_flush_bound, peer_ended);
#else
  (void)peer_ended;
  return true;
#endif
}

std::string InferenceBackend::tp_failure() const {
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->tp_runner == nullptr) {
    return {};
  }
  auto failure = state->tp_runner->Failure();
  if (failure.empty() && state->response_broker != nullptr) {
    failure = state->response_broker->Failure();
  }
  return failure;
#else
  return {};
#endif
}

std::vector<LoraListing> InferenceBackend::lora_adapters() const {
  auto state = impl_->Snapshot();
  return state && state->registry ? state->registry->List()
                                  : std::vector<LoraListing>{};
}
void InferenceBackend::replace_lora(
    std::span<const ext::TextLoraScale> entries) {
  auto state = impl_->Snapshot();
  if (state && state->registry)
    state->registry->Replace(entries);
  else
    TextGenerationBackend::replace_lora(entries);
}
std::string InferenceBackend::model_id() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
}

std::vector<std::string> InferenceBackend::model_ids() const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {"unknown"};
  std::vector<std::string> ids{state->model_id};
  ids.insert(ids.end(), state->extra_model_ids.begin(),
             state->extra_model_ids.end());
  return ids;
}

bool InferenceBackend::ready() const {
  // A TP2 rank 0 whose pair broke fails every request.
  return impl_->Snapshot() != nullptr && tp_failure().empty();
}

bool InferenceBackend::device_lost() const {
  const auto state = impl_->Snapshot();
  // A TP2 rank 1 runs no scheduler of its own.
  return state != nullptr && state->scheduler != nullptr &&
         state->scheduler->device_lost();
}

InferenceBackend::RequestCapabilities InferenceBackend::request_capabilities()
    const {
  const auto state = impl_->Snapshot();
  return {state && state->supports_images,
          state && state->registry ? state->registry->size() : 0};
}

std::uint32_t InferenceBackend::max_context() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
}

std::optional<std::uint32_t> InferenceBackend::draft_limit() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->draft_limit : std::nullopt;
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler != nullptr
             ? state->scheduler->SessionStates()
             : std::vector<SessionState>{};
}

std::optional<InferenceBackend::SharedState> InferenceBackend::shared_state()
    const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return std::nullopt;
  return state->scheduler->SharedStateSnapshot();
}

std::optional<InferenceBackend::PromptAdmissionBudget>
InferenceBackend::prompt_admission_budget() const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return std::nullopt;
  auto budget = state->scheduler->PromptAdmissionBudgetSnapshot();
  if (!budget.has_value())
    return std::nullopt;
  return PromptAdmissionBudget{
      .budget_bytes = budget->budget_bytes,
      .used_bytes = budget->used_bytes,
      .available_bytes = budget->available_bytes,
  };
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
}

ModelRecord InferenceBackend::served() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? *state->record : TextGenerationBackend::served();
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  return state != nullptr
             ? state->scheduler->runner().InitialOutputState(request)
             : InitialOutputState::kAuto;
}

std::string InferenceBackend::model_path() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
}

std::string InferenceBackend::build_info() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->Publish(std::move(updated));
}

void InferenceBackend::set_model_ids(std::vector<std::string> model_ids) {
  if (model_ids.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = std::move(model_ids.front());
  updated->extra_model_ids.assign(
      std::make_move_iterator(model_ids.begin() + 1),
      std::make_move_iterator(model_ids.end()));
  impl_->Publish(std::move(updated));
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->Publish(std::move(updated));
}

void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->Publish(std::move(updated));
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt, bool cache_persist, bool cache_capture) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto selection = state->Admit({});
  state->RequireSupported({}, sampling_config,
                          state->reasoning_defaults.enabled);
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, 0, stop_sequences, InitialOutputState::kContent,
      cache_persist, false, cache_capture, std::move(selection));
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  return impl_->Chat(state, request, state->Admit(request.lora), max_tokens,
                     sampling_config, is_cancelled, on_token);
}

InferenceBackend::Result InferenceBackend::Impl::Chat(
    const std::shared_ptr<const State>& state, const ChatRequest& request,
    LoraSnapshot selection, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
  const auto request_start = Clock::now();
  state->RequireSupported(request, sampling_config, request.reasoning.enabled);
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      !TextGenerationBackend::IsContent(initial))
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens, initial);
  Submission submission;
#if defined(GUFO_HAS_TP2)
  if (state->control != nullptr) {
    submission.constraint_source =
        ConstraintSourceOf(effective_request, effective_sampling, initial);
  }
#endif
  return GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      prompt->cache_prefix_tokens, request.stop_sequences, initial,
      request.cache_persist, true, request.cache_capture, std::move(selection),
      prompt->shared_prefix_tokens, std::move(submission));
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_persist,
    bool cache_capture, std::span<const ext::TextLoraScale> lora) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling_config, is_cancelled, stream_output,
        ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
        cache_persist, cache_capture, lora);
  }
  auto selection = state->Admit(lora);
  state->RequireSupported({}, sampling_config,
                          state->reasoning_defaults.enabled);
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return Impl::Submit(
      state, std::move(prompt_tokens), max_tokens, sampling_config,
      is_cancelled, stream_output,
      TextRequestMetadata{
          .client_id = client_id.empty() ? "anonymous" : std::string(client_id),
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = {},
          .lora = std::move(selection),
          .cache_prompt = cache_prompt,
          .cache_persist = cache_persist,
          .cache_capture = cache_capture,
          .cache_prefix_tokens = 0,
          .stop_at_eos = !ignore_eos,
          .stop_sequences = stop_sequences,
          .return_progress = return_progress,
          .initial_output_state = {},
      },
      {});
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  auto selection = state->Admit(request.lora);
  state->RequireSupported(request, sampling_config, request.reasoning.enabled);
  auto effective_sampling = sampling_config;
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  std::string tool_dialect;
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(),
                           &effective_sampling, &tool_format, &tool_dialect);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    // As the generic fallback, prepare again when waited, keeping the
    // selection admitted now.
    return std::make_shared<Impl::DeferredChat>(
        [state, request, max_tokens, sampling_config,
         selection = std::move(selection)](const TokenCallback& on_token,
                                           const CancellationCheck& cancelled) {
          return Impl::Chat(state, request, selection, max_tokens,
                            sampling_config, cancelled, on_token);
        },
        is_cancelled);
  }

  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      !TextGenerationBackend::IsContent(initial))
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens, initial);
  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  Impl::Submission submission{
      .initial = initial,
      .tool_format = tool_format,
      .tool_dialect = std::move(tool_dialect),
      .qwen_verbatim_values =
          QwenVerbatimValues(state->scheduler->runner(), effective_request),
      .qwen_compact_call_header =
          QwenCompactCallHeader(state->scheduler->runner(), effective_request),
      .enforces_tool_arguments =
          state->scheduler->runner().EnforcesToolArguments(effective_request),
  };
#if defined(GUFO_HAS_TP2)
  if (state->control != nullptr) {
    submission.constraint_source =
        ConstraintSourceOf(effective_request, effective_sampling, initial);
  }
#endif
  return Impl::Submit(state, std::move(prompt->tokens), max_tokens,
                      effective_sampling, is_cancelled, stream_output,
                      TextRequestMetadata{
                          .client_id = client_id,
                          .deadline = std::nullopt,
                          .request_start = request_start,
                          .prompt_context = std::move(prompt->context),
                          .lora = std::move(selection),
                          .cache_prompt = request.cache_prompt,
                          .cache_persist = request.cache_persist,
                          .cache_capture = request.cache_capture,
                          .cache_prefix_tokens = prompt->cache_prefix_tokens,
                          .shared_prefix_tokens = prompt->shared_prefix_tokens,
                          .stop_sequences = request.stop_sequences,
                          .return_progress = request.return_progress,
                          .chat_template = true,
                          .initial_output_state = initial,
                      },
                      std::move(submission));
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return 0;
  }
  return state->scheduler->runner().Tokenize(text).size();
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same validation and preparation as chat(): an adapter selection or
  // output format chat() would refuse is refused here, and constrained tool or
  // format requests add prompt text before the template is rendered.
  (void)state->Admit(request.lora);
  state->RequireSupported(request, {}, request.reasoning.enabled);
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same validation and preparation as count_chat_tokens(), so the text
  // is what chat() would tokenize.
  (void)state->Admit(request.lora);
  state->RequireSupported(request, {}, request.reasoning.enabled);
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().RenderPrompt(effective_request);
}

std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  return state->scheduler->runner().Tokenize(text);
}

}  // namespace gufo::server
