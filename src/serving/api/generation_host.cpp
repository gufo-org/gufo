#include "src/serving/api/generation_host.hpp"

#include <gufo/generation_parse.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/api/text_call_end.hpp"
#include "src/serving/api/text_runner_host.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"
#include "src/serving/text/logprobs.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {
namespace {

constexpr std::array<std::string_view, 1> kToolMarkers{
    tokenization::QwenToolSyntax::kCallOpen,
};
using ToolMarkerSet = std::span<const std::string_view>;
using ToolCloserSet = std::span<const std::string_view>;

// Closers eligible for removal immediately after an accepted call. Standalone
// closers and XML remain literal; the declared-tool envelope rule is separate.
constexpr std::array<std::string_view, 4> kQwenClosers{
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // The client's envelope, whose block rules already strip it whole.
    "</invoke>",
};
constexpr std::array<std::string_view, 6> kToolClosers{
    // Qwen family.
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // Envelope dialects the clients and harness prompts render; Qwen models
    // echo these back verbatim, so they are framing here too.
    "</invoke>",
    "</function_results>",
    "</tool_calls>",
};

// The call markup of one admitted request's tool dialect.

}  // namespace

GenerationMarkup SelectGenerationMarkup(const std::optional<std::string>& id) {
  using Format = sampling::JsonConstraint::ToolFormat;
  // The JSON fallback has no native counterpart in llama.cpp. Its grammar
  // leaves text before <tool_call> unconstrained, where Qwen models still
  // write their native call syntax; keep recognizing it there.
  if (!id || *id == ext::BuiltinToolDialectId(Format::kJson))
    return {
        .markers = kToolMarkers,
        // Mirror the markers: stripping follows the dialect the request
        // admitted, the client's envelope excepted, which no dialect admits
        // and every one of them parses.
        .closers =
            id ? ToolCloserSet(kQwenClosers) : ToolCloserSet(kToolClosers),
        .qwen_calls = true,
    };
  if (*id == ext::BuiltinToolDialectId(Format::kQwen)) {
    static constexpr std::array<std::string_view, 1> qwen{
        tokenization::QwenToolSyntax::kCallOpen};
    // A native function header, rather than a bare marker mentioned in prose,
    // permits the implicit reasoning boundary used by llama.cpp's native
    // parsers.
    static constexpr std::array<std::string_view, 1> header{
        tokenization::QwenToolSyntax::kNativeCallOpen};
    return {
        .markers = qwen,
        .reasoning_markers = header,
        .closers = kQwenClosers,
        .qwen_calls = true,
        .native = true,
        // Qwen's llama.cpp PEG uses `reasoning << content`: `<<` consumes
        // space().
        .reasoning_separator = " \t\r\n\f\v",
    };
  }
  const auto* dialect = ext::FindToolDialect(*id);
  if (dialect == nullptr)
    return {};
  return {
      .markers = dialect->markers,
      .reasoning_markers = dialect->reasoning_markers,
      .closers = dialect->closers,
      .dialect = dialect,
      .native = true,
  };
}

namespace {

// The markup of the dialect `generation` was admitted with.
GenerationMarkup RequestMarkup(
    const TextGenerationBackend::GenerationRequest& generation) {
  auto markup = SelectGenerationMarkup(generation.ToolDialectId());
  markup.qwen_verbatim_values = generation.QwenVerbatimValues();
  markup.unenforced_values = !generation.EnforcesToolArguments();
  // The runner's grammar ends reasoning only at its compact header, so the
  // parser must end it there, or the call stays in the reasoning.
  static constexpr std::array<std::string_view, 1> compact_header{
      tokenization::QwenToolSyntax::kCompactCallOpen};
  if (markup.qwen_calls && markup.native && generation.QwenCompactCallHeader())
    markup.reasoning_markers = compact_header;
  return markup;
}

std::uint32_t Choice(ChatRequest::ToolChoice choice) {
  switch (choice) {
    case ChatRequest::ToolChoice::kNone:
      return GUFO_GENERATION_TOOL_CHOICE_NONE;
    case ChatRequest::ToolChoice::kRequired:
      return GUFO_GENERATION_TOOL_CHOICE_REQUIRED;
    case ChatRequest::ToolChoice::kAuto:
      break;
  }
  return GUFO_GENERATION_TOOL_CHOICE_AUTO;
}

GufoChatBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

GufoChatFinishReason Finish(TextGenerationBackend::FinishReason reason) {
  switch (reason) {
    case TextGenerationBackend::FinishReason::kLength:
      return GUFO_CHAT_FINISH_LENGTH;
    case TextGenerationBackend::FinishReason::kStopSequence:
      return GUFO_CHAT_FINISH_STOP_SEQUENCE;
    default:
      return GUFO_CHAT_FINISH_STOP;
  }
}

/// Token probabilities as the C interface names them.
class Logprobs {
public:
  void Add(const DecodedLogprobs& token) {
    auto& row = rows_.emplace_back();
    row.reserve(token.entries.size());
    for (const auto& entry : token.entries)
      row.push_back({.token = Slice(entry.token), .logprob = entry.logprob});
    // Each row keeps its own storage when `rows_` grows.
    tokens_.push_back({.entries = row.data(), .len = row.size()});
  }
  void Clear() {
    rows_.clear();
    tokens_.clear();
  }
  [[nodiscard]] const std::vector<GufoApiTokenLogprobs>& tokens() const {
    return tokens_;
  }

private:
  std::vector<std::vector<GufoApiLogprob>> rows_;
  std::vector<GufoApiTokenLogprobs> tokens_;
};

}  // namespace
}  // namespace gufo::server

/// A started request with everything its views point at.
struct GufoApiGeneration {
  std::string request_id;
  std::uint32_t api{GUFO_API_BODY_CHAT};
  bool completion{false};
  std::string usage;
  gufo::server::DecodedChatRequest decoded;
  std::string model;
  std::vector<GufoHttpSliceView> tools;
  std::vector<GufoApiToolNamespace> namespaces;
  std::shared_ptr<gufo::server::TextGenerationBackend::GenerationRequest>
      request;
  std::optional<gufo::server::GenerationParse> parse;
  gufo::server::TextGenerationBackend::Result result;
  gufo::server::Logprobs logprobs;
  std::string component_cache;
  std::string timings;
  std::string log_details;
  GufoChatMetrics metrics{};
};

namespace gufo::server {
namespace {

/// Anthropic's wording, which Claude Code answers by compacting the
/// conversation instead of failing the turn.
template<class F>
void WithMessagesWording(bool messages, const F& call) {
  try {
    call();
  } catch (const core::PromptTooLong& error) {
    if (!messages)
      throw;
    throw std::length_error(
        "prompt is too long: " + std::to_string(error.tokens()) + " tokens > " +
        std::to_string(error.maximum()) + " maximum");
  }
}

void StartChat(const TextHostContext& context, const GufoApiCaller& caller,
               std::uint32_t api, std::string_view body, GufoApiCancel cancel,
               GufoApiStarted* started, const End& end) {
  const Trace::RequestScope scope{std::string(Text(caller.request_id))};
  DecodedChatRequest decoded;
  const ChatApi reads = api == GUFO_API_BODY_RESPONSES  ? ChatApi::kResponses
                        : api == GUFO_API_BODY_MESSAGES ? ChatApi::kMessages
                                                        : ChatApi::kChat;
  if (const auto rejection = DecodeServerChat(
          reads, body, context.image_budget_bytes, *context.backend, &decoded))
    return end.Reject(*rejection);
  *started = StartGeneration(*context.backend, caller, api, std::move(decoded),
                             cancel);
  end(GUFO_API_END_OK);
}

void StartCompletion(const TextHostContext& context,
                     const GufoApiCaller& caller,
                     const GufoApiCompletion& request, GufoApiCancel cancel,
                     GufoApiStarted* started, const End& end) {
  auto& backend = *context.backend;
  auto generation = std::make_unique<GufoApiGeneration>();
  generation->request_id = Text(caller.request_id);
  generation->completion = true;
  const Trace::RequestScope scope{std::string(generation->request_id)};
  auto read = ReadCompletion(backend, request);
  // The request alone decides, not the server's sampling defaults.
  read.sampling.logprobs = request.has_logprobs
                               ? std::optional(request.top_logprobs)
                               : std::nullopt;
  generation->model = backend.model_id();
  generation->request = backend.start_complete(
      Text(request.prompt), read.max_tokens, read.sampling,
      Cancellation(cancel), request.stream, request.ignore_eos,
      Text(caller.client), read.stops, request.return_progress,
      request.cache_prompt, request.cache_persist, request.cache_capture,
      read.lora);
  *started = {};
  started->generation = generation.get();
  started->model = Slice(generation->model);
  started->stream = request.stream;
  started->return_progress = request.return_progress;
  started->cache_persist = request.cache_persist;
  started->has_logprobs = request.has_logprobs;
  started->top_logprobs = request.top_logprobs;
  end(GUFO_API_END_OK);
  // `started` has it now.
  (void)generation.release();
}

void Run(GufoApiGeneration& generation, const GufoApiGenerationEvents* events,
         GufoApiGenerated* generated, const End& end) {
  const Trace::RequestScope scope{std::string(generation.request_id)};
  auto& result = generation.result;
  if (events == nullptr) {
    WithMessagesWording(generation.api == GUFO_API_BODY_MESSAGES,
                        [&] { result = generation.request->Wait(); });
  } else {
    TextGenerationBackend::ProgressCallback on_progress;
    if (events->progress != nullptr)
      on_progress = [&](const TextGenerationBackend::PromptProgress& progress) {
        return events->progress(events->call, progress.total, progress.cache,
                                progress.processed, progress.time_ms);
      };
    Logprobs logprobs;
    result = generation.request->Wait(
        [&](const TokenPiece& piece) {
          if (piece.logprobs == nullptr)
            return events->piece(events->call, Slice(piece.text), nullptr);
          logprobs.Clear();
          logprobs.Add(*piece.logprobs);
          return events->piece(events->call, Slice(piece.text),
                               logprobs.tokens().data());
        },
        on_progress, [&] { return events->start(events->call); });
  }
  for (const auto& token : result.logprobs)
    generation.logprobs.Add(token);
  if (result.component_cache)
    generation.component_cache =
        ComponentCacheJson(*result.component_cache).dump();
  generation.timings = GenerationTimings(result).dump();
  generation.log_details = GenerationLogDetails(result);
  generation.metrics = GufoChatMetrics{
      .prompt_tokens = result.prompt_tokens,
      .completion_tokens = result.completion_tokens,
      .cached_prompt_tokens = result.cached_prompt_tokens,
      .reasoning_tokens = result.reasoning_tokens,
      .draft_tokens = result.draft_tokens,
      .draft_accepted_tokens = result.draft_accepted_tokens,
      .draft_rounds = result.draft_rounds,
      .prompt_tokens_per_second = PrefillTokensPerSecond(result),
      .decode_ms = result.decode_ms,
      .cache_hit = result.cache_hit,
      .cache_miss_reason = Bytes(result.cache_miss_reason),
      .cache_common_prefix_tokens = result.cache_common_prefix_tokens,
      .cache_checkpoint_tokens = result.cache_checkpoint_tokens,
      .cache_restore_bytes = result.cache_restore_bytes,
      .cache_snapshot_bytes = result.cache_snapshot_bytes,
      .cache_disk_queued_bytes = result.cache_disk_queued_bytes,
      .cache_restore_ms = result.cache_restore_ms,
      .cache_snapshot_ms = result.cache_snapshot_ms,
      .cache_disk_enqueue_ms = result.cache_disk_enqueue_ms,
      .cache_disk_hit = result.cache_disk_hit,
      .prefill_tokens = result.prefill_tokens,
      .prefill_chunks = result.prefill_chunks,
      .active_decode_prefill_chunks = result.active_decode_prefill_chunks,
      .max_prefill_chunk_tokens = result.max_prefill_chunk_tokens,
      .max_prefill_layer_groups = result.max_prefill_layer_groups,
      .prefill_yield_rounds = result.prefill_yield_rounds,
      .queue_depth_at_submit = result.queue_depth_at_submit,
      .client_queue_depth_at_submit = result.client_queue_depth_at_submit,
      .resident_requests_at_admission = result.resident_requests_at_admission,
      .requested_logical_concurrency = result.requested_logical_concurrency,
      .physical_execution_width = result.physical_execution_width,
      .queue_ms = result.queue_ms,
      .shared_prefix_wait_ms = result.shared_prefix_wait_ms,
      .prefill_ms = result.prefill_ms,
      .ttft_ms = result.ttft_ms,
      .mean_inter_token_ms = result.mean_inter_token_ms,
      .max_inter_token_ms = result.max_inter_token_ms,
      .execution_plan = Bytes(result.execution_plan),
      .component_cache_json = Bytes(generation.component_cache),
      .timings_json = Bytes(generation.timings),
  };
  if (generation.completion)
    generation.usage = UsageJson(result).dump();
  *generated = {
      .text = Slice(result.text),
      .stop_sequence = Slice(result.stop_sequence),
      .finish_reason = Finish(result.finish_reason),
      .cancelled = result.cancelled,
      .logprobs = generation.logprobs.tokens().data(),
      .logprobs_len = generation.logprobs.tokens().size(),
      .metrics = &generation.metrics,
      .log_details = Slice(generation.log_details),
      .usage = Slice(generation.usage),
  };
  end(GUFO_API_END_OK);
}

}  // namespace

GufoApiStarted StartGeneration(TextGenerationBackend& backend,
                               const GufoApiCaller& caller, std::uint32_t api,
                               DecodedChatRequest request,
                               GufoApiCancel cancel) {
  auto generation = std::make_unique<GufoApiGeneration>();
  generation->request_id = Text(caller.request_id);
  generation->api = api;
  generation->decoded = std::move(request);
  auto& decoded = generation->decoded;
  auto& chat = decoded.chat;
  chat.client_id = Text(caller.client);
  std::size_t max_tokens = decoded.max_tokens.value_or(0);
  if (api == GUFO_API_BODY_CHAT) {
    generation->model = decoded.model.value_or(std::string());
    if (!decoded.max_tokens)
      max_tokens = backend.sampling_defaults().max_tokens;
  } else {
    if (decoded.model)
      generation->model = *decoded.model;
    if (generation->model.empty())
      generation->model = backend.model_id();
  }
  auto initial = TextGenerationBackend::InitialOutputState::kAuto;
  // Only Responses places probabilities by the pieces of a whole reply.
  const bool observe =
      api == GUFO_API_BODY_RESPONSES && decoded.sampling.logprobs.has_value();
  WithMessagesWording(api == GUFO_API_BODY_MESSAGES, [&] {
    initial = backend.initial_output_state(chat);
    generation->request =
        backend.start_chat(chat, max_tokens, decoded.sampling,
                           Cancellation(cancel), decoded.stream || observe);
  });
  const auto& running = *generation->request;
  generation->parse.emplace(GenerationSetup{
      .initial = initial,
      .reasoning = running.ReasoningDelimiters(),
      .markup = RequestMarkup(running),
      .response_format = chat.response_format != nullptr,
      .constrained_tools = chat.constrained_tools,
      .tool_choice = chat.tool_choice,
      .tools = chat.tools,
      .track_spans = observe,
      .buffered = !decoded.stream && !observe,
  });
  generation->tools.reserve(chat.tools.size());
  for (const auto& tool : chat.tools)
    generation->tools.push_back(Slice(tool.definition_json));
  generation->namespaces.reserve(chat.tool_namespaces.size());
  for (const auto& [tool, name] : chat.tool_namespaces)
    generation->namespaces.push_back(
        {.tool = Slice(tool), .name = Slice(name)});
  const GufoApiStarted started{
      .generation = generation.get(),
      .model = Slice(generation->model),
      .stream = decoded.stream,
      .include_usage = decoded.include_usage,
      .return_progress = chat.return_progress,
      .cache_persist = chat.cache_persist,
      .parallel_tool_calls = chat.parallel_tool_calls,
      .has_logprobs = decoded.sampling.logprobs.has_value(),
      .top_logprobs = decoded.sampling.logprobs.value_or(0),
      .tool_choice = Choice(chat.tool_choice),
      .forced_tool = Slice(chat.forced_tool_name),
      .tools = generation->tools.data(),
      .tools_len = generation->tools.size(),
      .namespaces = generation->namespaces.data(),
      .namespaces_len = generation->namespaces.size(),
      .parse = &generation->parse->config(),
  };
  // `started` has it now.
  (void)generation.release();
  return started;
}

void AddGenerationCalls(GufoApiTextRunner& runner) {
  runner.start_chat = [](void* context, const GufoApiCaller* caller,
                         std::uint32_t api, GufoHttpSliceView body,
                         GufoApiCancel cancel, GufoApiStarted* started,
                         GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      StartChat(*static_cast<const TextHostContext*>(context), *caller, api,
                Text(body), cancel, started, end);
    });
  };
  runner.start_completion = [](void* context, const GufoApiCaller* caller,
                               const GufoApiCompletion* request,
                               GufoApiCancel cancel, GufoApiStarted* started,
                               GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      StartCompletion(*static_cast<const TextHostContext*>(context), *caller,
                      *request, cancel, started, end);
    });
  };
  runner.run = [](GufoApiGeneration* generation,
                  const GufoApiGenerationEvents* events,
                  GufoApiGenerated* generated, GufoApiTextEndedFn ended,
                  void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] { Run(*generation, events, generated, end); });
  };
  runner.record = [](const GufoApiGeneration* generation) noexcept {
    RecordServerMetrics(generation->result);
  };
  runner.parse_failure = [](GufoApiGeneration* generation,
                            GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      generation->parse->Rethrow();
      end(GUFO_API_END_THREW, "generation parser failed");
    });
  };
  runner.cancel = [](GufoApiGeneration* generation) noexcept {
    generation->request->Cancel();
  };
  runner.release = [](GufoApiGeneration* generation) noexcept {
    delete generation;
  };
}

}  // namespace gufo::server
