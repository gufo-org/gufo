// TEST-ONLY, never linked into the product.
#include "tests/support/text/scripted_text.hpp"

#include <gufo/generation_parse.h>
#include <gufo/text_backend_testing.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"
#include "src/serving/text/model/cpp/generation_markup.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "tests/support/text/text_bridge.hpp"

namespace gufo::server {
namespace {

using testing::Bytes;
using testing::FailMissing;
using testing::Guarded;
using testing::View;
using Request = TextGenerationBackend::GenerationRequest;

/// The conversation of a fake, whose GufoTextModelChat is only its address.
struct Chat {
  GufoChatApi api{GUFO_CHAT_API_CHAT};
  DecodedChatRequest decoded;
  std::vector<GufoTextModelBytes> tools;
  std::vector<GufoTextModelNamespace> namespaces;
  ext::ReasoningMarkup reasoning{"<think>", "</think>"};
  std::optional<GenerationParse> parse;

  static Chat& Of(GufoTextModelChat* chat) {
    return *reinterpret_cast<Chat*>(chat);
  }
  static const Chat& Of(const GufoTextModelChat* chat) {
    return *reinterpret_cast<const Chat*>(chat);
  }
};

/// A request of a fake, from its preparation to its end.
struct Run {
  std::string request_id;
  std::function<void(Run&, const GufoTestTextStart&, bool whole)> start;
  std::function<TextGenerationBackend::Result(
      const TextGenerationBackend::TokenCallback&,
      const TextGenerationBackend::ProgressCallback&,
      const TextGenerationBackend::StartCallback&)>
      wait;
  std::function<void()> cancel;
  /// Kept for the next start when nobody ran it.
  std::function<void()> unread;
  bool ran{false};
};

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

std::string_view Steering(ext::TextAdapterKind kind) {
  switch (kind) {
    case ext::TextAdapterKind::kLora:
      return {};
    case ext::TextAdapterKind::kSteeringAblation:
      return "ablation";
    default:
      return "addition";
  }
}

std::vector<ext::TextLoraScale> Adapters(const GufoTextModelLora* lora,
                                         std::size_t count) {
  std::vector<ext::TextLoraScale> entries;
  for (const auto& [id, scale] : std::span(lora, count))
    entries.push_back({.id = id, .scale = scale});
  return entries;
}

bool Refuse(const GufoTextModelOut* out, int status, std::string_view message,
            std::string_view code) {
  GufoTextModelFailure failure{};
  failure.kind = GUFO_TEXT_MODEL_REJECTED;
  failure.message = Bytes(message);
  failure.status = status;
  failure.code = Bytes(code);
  out->failed(out->out, &failure);
  return false;
}

}  // namespace

struct ScriptedText::Impl {
  Impl(TextGenerationBackend& fake, Options script_options)
      : backend(fake), options(std::move(script_options)) {
    const auto model = Model();
    const auto script = Script();
    rust = gufo_test_text_scripted(&model, &script);
    if (rust == nullptr)
      throw std::runtime_error("the scripted text backend did not start");
  }
  ~Impl() { gufo_text_backend_free(rust); }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  static Impl& Of(void* context) { return *static_cast<Impl*>(context); }

  std::optional<SamplingRequestError> ReadSampling(
      const GufoChatSampling& requested,
      sampling::SamplingConfig* output) const {
    *output = backend.sampling_defaults().Resolve(
        backend.reasoning_defaults().enabled);
    return ApplySampling(requested, output);
  }

  [[nodiscard]] ChatDecodeEnvironment Environment(
      std::size_t image_budget_bytes) const {
    const auto served = backend.served();
    return {
        .model_id = std::string(served.name()),
        .accepts_images = served.settings().images,
        .image_budget_bytes = image_budget_bytes,
        .lora_count = served.settings().lora_count,
        .reasoning_defaults = backend.reasoning_defaults(),
        .sampling_defaults = backend.sampling_defaults(),
        .serves_model =
            [served](std::string_view name) { return served.Serves(name); },
        .read_image =
            [](std::string_view url, core::ImageReadBudget& budget) {
              return core::ReadImageUrl(url, budget);
            },
        .compile_schema =
            [work = sampling::JsonConstraint::RequestWork()](
                const json::Value& schema) mutable {
              (void)sampling::JsonConstraint::Compile(schema, true, false,
                                                      &work);
            },
    };
  }

  bool Decode(GufoChatApi api, std::string_view body,
              std::size_t image_budget_bytes, GufoTextModelChat** output,
              GufoTextModelChatFacts* facts,
              const GufoTextModelOut* out) const {
    auto chat = std::make_unique<Chat>();
    chat->api = api;
    if (options.decoded) {
      chat->decoded = *options.decoded;
    } else {
      const ChatApi reads = api == GUFO_CHAT_API_RESPONSES ? ChatApi::kResponses
                            : api == GUFO_CHAT_API_MESSAGES ? ChatApi::kMessages
                                                            : ChatApi::kChat;
      if (const auto rejection = DecodeChatRequest(
              reads, body, Environment(image_budget_bytes), &chat->decoded)) {
        const auto reply = json::parse(rejection->body);
        const auto* error = reply.find("error");
        return Refuse(
            out, rejection->status, rejection->body,
            error == nullptr ? std::string() : error->member_str("code"));
      }
    }
    *output = Give(std::move(chat), facts);
    return true;
  }

  /// Gives the conversation and its facts away.
  static GufoTextModelChat* Give(std::unique_ptr<Chat> chat,
                                 GufoTextModelChatFacts* facts) {
    const auto& decoded = chat->decoded;
    const auto& request = decoded.chat;
    for (const auto& tool : request.tools)
      chat->tools.push_back(Bytes(tool.definition_json));
    for (const auto& [tool, name] : request.tool_namespaces)
      chat->namespaces.push_back({.tool = Bytes(tool), .name = Bytes(name)});
    *facts = {
        .model = Bytes(decoded.model ? std::string_view(*decoded.model)
                                     : std::string_view()),
        .has_model = decoded.model.has_value(),
        .has_max_tokens = decoded.max_tokens.has_value(),
        .max_tokens = decoded.max_tokens.value_or(0),
        .stream = decoded.stream,
        .include_usage = decoded.include_usage,
        .return_progress = request.return_progress,
        .cache_persist = request.cache_persist,
        .parallel_tool_calls = request.parallel_tool_calls,
        .has_logprobs = decoded.sampling.logprobs.has_value(),
        .top_logprobs = decoded.sampling.logprobs.value_or(0),
        .tool_choice = Choice(request.tool_choice),
        .forced_tool = Bytes(request.forced_tool_name),
        .tools = chat->tools.data(),
        .tool_count = chat->tools.size(),
        .namespaces = chat->namespaces.data(),
        .namespace_count = chat->namespaces.size(),
        // A fake never sees them: only the scheduler takes stop sequences.
        .stops = nullptr,
        .stop_count = 0,
    };
    return reinterpret_cast<GufoTextModelChat*>(chat.release());
  }

  /// The chat as its caller sends it.
  static ChatRequest Named(const Chat& chat,
                           const GufoTextModelCaller& caller) {
    auto request = chat.decoded.chat;
    if (chat.api != GUFO_CHAT_API_MESSAGES)
      request.client_id = View(caller.client);
    return request;
  }

  /// The kept request or a new one of the fake.
  std::shared_ptr<Request> Admit(
      const Chat& chat, const TextGenerationBackend::CancellationCheck& cancel,
      const GufoTestTextStart& start) {
    if (options.keep_unread) {
      const std::scoped_lock lock(mutex);
      if (auto kept = std::exchange(unread, nullptr))
        return kept;
    }
    return backend.start_chat(chat.decoded.chat, start.max_tokens,
                              chat.decoded.sampling, cancel, start.observe);
  }

  std::unique_ptr<Run> PrepareChat(const GufoTextModelCaller& caller,
                                   Chat& chat,
                                   const GufoTextModelCancel& cancel) {
    chat.decoded.chat.client_id = View(caller.client);
    auto prepared = std::make_unique<Run>();
    prepared->request_id = View(caller.request_id);
    // `chat` lives until its request has started.
    prepared->start = [this, &chat, cancel = testing::CancellationOf(cancel)](
                          Run& run, const GufoTestTextStart& start, bool) {
      const auto initial = backend.initial_output_state(chat.decoded.chat);
      const auto request = Admit(chat, cancel, start);
      chat.reasoning = request->ReasoningDelimiters();
      const auto& decoded = chat.decoded;
      // Only Responses places probabilities by the pieces of a whole reply.
      const bool spans = chat.api == GUFO_CHAT_API_RESPONSES &&
                         decoded.sampling.logprobs.has_value();
      chat.parse.emplace(GenerationSetup{
          .initial = initial,
          .reasoning = chat.reasoning,
          .markup = RequestMarkup({
              .dialect = request->ToolDialectId(),
              .qwen_verbatim_values = request->QwenVerbatimValues(),
              .qwen_compact_call_header = request->QwenCompactCallHeader(),
              .enforces_arguments = request->EnforcesToolArguments(),
          }),
          .response_format = decoded.chat.response_format != nullptr,
          .constrained_tools = decoded.chat.constrained_tools,
          .tool_choice = decoded.chat.tool_choice,
          .tools = decoded.chat.tools,
          .track_spans = spans,
          .buffered = !decoded.stream && !spans,
      });
      Follow(run, request);
      if (options.keep_unread && decoded.stream)
        run.unread = [this, request] {
          const std::scoped_lock lock(mutex);
          unread = request;
        };
    };
    return prepared;
  }

  std::unique_ptr<Run> PrepareCompletion(
      const GufoTextModelCaller& caller,
      const GufoTextModelCompletion& completion,
      const GufoTextModelCancel& cancel) {
    struct Prompt {
      std::string text;
      std::string client;
      sampling::SamplingConfig config;
      std::vector<std::string> stops;
      std::vector<ext::TextLoraScale> lora;
      std::optional<std::uint32_t> logprobs;
      bool cache_prompt, cache_persist, cache_capture, ignore_eos;
      TextGenerationBackend::CancellationCheck cancelled;
    } prompt{
        .text = std::string(View(completion.prompt)),
        .client = std::string(View(caller.client)),
        .config = {},
        .stops = {},
        .lora = Adapters(completion.lora, completion.lora_count),
        .logprobs = completion.has_logprobs
                        ? std::optional(completion.top_logprobs)
                        : std::nullopt,
        .cache_prompt = completion.cache_prompt,
        .cache_persist = completion.cache_persist,
        .cache_capture = completion.cache_capture,
        .ignore_eos = completion.ignore_eos,
        .cancelled = testing::CancellationOf(cancel),
    };
    if (completion.own_sampling != nullptr) {
      prompt.config = *static_cast<const sampling::SamplingConfig*>(
          completion.own_sampling);
    } else if (const auto error =
                   ReadSampling(*completion.sampling, &prompt.config)) {
      throw std::runtime_error(error->message);
    }
    for (const auto stop : std::span(completion.stops, completion.stop_count))
      prompt.stops.emplace_back(View(stop));
    auto prepared = std::make_unique<Run>();
    prepared->request_id = View(caller.request_id);
    prepared->start = [this, prompt = std::move(prompt)](
                          Run& run, const GufoTestTextStart& start,
                          bool whole) mutable {
      if (!whole)
        prompt.config.logprobs = prompt.logprobs;
      if (!whole || !prompt.lora.empty())
        return Follow(
            run,
            backend.start_complete(
                prompt.text, start.max_tokens, prompt.config, prompt.cancelled,
                start.observe, prompt.ignore_eos, prompt.client, prompt.stops,
                start.return_progress, prompt.cache_prompt,
                prompt.cache_persist, prompt.cache_capture, prompt.lora));
      // One blocking call of the fake.
      run.cancel = [] {};
      run.wait = [this, prompt, max_tokens = start.max_tokens](
                     const auto&, const auto&, const auto&) {
        return backend.complete(prompt.text, max_tokens, prompt.config,
                                prompt.cancelled, {}, prompt.client,
                                prompt.stops, prompt.cache_prompt,
                                prompt.cache_persist, prompt.cache_capture);
      };
    };
    return prepared;
  }

  static void Follow(Run& run, const std::shared_ptr<Request>& request) {
    run.wait = [request](const auto& on_token, const auto& on_progress,
                         const auto& on_start) {
      return request->Wait(on_token, on_progress, on_start);
    };
    run.cancel = [request] { request->Cancel(); };
  }

  static void Wait(Run& run, const GufoTestTextEvents* events,
                   GufoTestTextGeneratedFn generated, void* generated_out) {
    const Trace::RequestScope scope{std::string(run.request_id)};
    run.ran = true;
    TextGenerationBackend::TokenCallback on_token;
    TextGenerationBackend::ProgressCallback on_progress;
    TextGenerationBackend::StartCallback on_start;
    if (events != nullptr) {
      on_token = [events](const TokenPiece& piece) {
        if (piece.logprobs == nullptr)
          return events->piece(events->context, Bytes(piece.text), nullptr);
        std::vector<GufoTextModelLogprob> row;
        const auto logprobs = testing::LogprobsView(*piece.logprobs, &row);
        return events->piece(events->context, Bytes(piece.text), &logprobs);
      };
      if (events->progress != nullptr)
        on_progress = [events](const auto& progress) {
          return events->progress(events->context, progress.total,
                                  progress.cache, progress.processed,
                                  progress.time_ms);
        };
      on_start = [events] { return events->start(events->context); };
    }
    const auto result = run.wait(on_token, on_progress, on_start);
    const testing::GeneratedView view(result);
    generated(generated_out, view.get());
  }

  GufoTextModel Model() {
    GufoTextModel model{};
    model.context = this;
    model.served = [](void* context, const GufoModelRecord** record,
                      const GufoTextModelOut* out) {
      return Guarded(out,
                     [&] { *record = Of(context).backend.served().Share(); });
    };
    model.ready = [](void* context) { return Of(context).backend.ready(); };
    model.shared_state = [](void* context, GufoTextModelSharedState* state) {
      const auto shared = Of(context).backend.shared_state();
      if (!shared)
        return false;
      *state = {.max_prompt_tokens = shared->max_prompt_tokens,
                .shared_bytes = shared->shared_bytes,
                .charged_bytes = shared->charged_bytes,
                .reclaimable_bytes = shared->reclaimable_bytes};
      return true;
    };
    model.host_shortfall = [](void*, std::size_t*) { return false; };
    model.list_lora = [](void* context,
                         void (*adapter)(void*, const GufoTextModelAdapter*),
                         const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        for (const auto& entry : Of(context).backend.lora_adapters()) {
          const GufoTextModelAdapter value{
              .id = entry.id,
              .path = Bytes(entry.path),
              .scale = entry.scale,
              .task_name = Bytes(entry.task_name),
              .prompt_prefix = Bytes(entry.prompt_prefix),
              .steering = Bytes(Steering(entry.kind))};
          adapter(out->out, &value);
        }
      });
    };
    model.replace_lora = [](void* context, const GufoTextModelLora* lora,
                            std::size_t count, const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        Of(context).backend.replace_lora(Adapters(lora, count));
      });
    };
    model.check_sampling = [](void* context, const GufoChatSampling* requested,
                              const GufoTextModelOut* out) {
      bool accepted = true;
      return Guarded(out,
                     [&] {
                       sampling::SamplingConfig config;
                       if (const auto error =
                               Of(context).ReadSampling(*requested, &config))
                         accepted =
                             Refuse(out, 400, error->message, error->code);
                     }) &&
             accepted;
    };
    model.tokenize = [](void* context, const GufoTextModelCaller* caller,
                        GufoTextModelBytes text, const GufoTextModelOut* out) {
      bool found = true;
      return Guarded(out,
                     [&] {
                       const Trace::RequestScope scope{
                           std::string(View(caller->request_id))};
                       const auto tokens =
                           Of(context).backend.tokenize(View(text));
                       if (!tokens)
                         found = FailMissing(out);
                       else
                         out->tokens(out->out, tokens->data(), tokens->size());
                     }) &&
             found;
    };
    model.decode_chat =
        [](void* context, const GufoTextModelCaller* caller, GufoChatApi api,
           GufoTextModelBytes body, std::size_t image_budget_bytes,
           GufoTextModelChat** chat, GufoTextModelChatFacts* facts,
           const GufoTextModelOut* out) {
          bool decoded = false;
          return Guarded(out,
                         [&] {
                           const Trace::RequestScope scope{
                               std::string(View(caller->request_id))};
                           decoded = Of(context).Decode(api, View(body),
                                                        image_budget_bytes,
                                                        chat, facts, out);
                         }) &&
                 decoded;
        };
    model.release_chat = [](GufoTextModelChat* chat) {
      delete reinterpret_cast<Chat*>(chat);
    };
    model.count_chat = [](void* context, const GufoTextModelCaller* caller,
                          const GufoTextModelChat* chat, std::size_t* tokens,
                          const GufoTextModelOut* out) {
      bool counted = true;
      return Guarded(out,
                     [&] {
                       const Trace::RequestScope scope{
                           std::string(View(caller->request_id))};
                       const auto count = Of(context).backend.count_chat_tokens(
                           Named(Chat::Of(chat), *caller));
                       if (count)
                         *tokens = *count;
                       else
                         counted = FailMissing(out);
                     }) &&
             counted;
    };
    model.render_chat = [](void* context, const GufoTextModelCaller* caller,
                           const GufoTextModelChat* chat,
                           const GufoTextModelOut* out) {
      bool rendered = true;
      return Guarded(out,
                     [&] {
                       const Trace::RequestScope scope{
                           std::string(View(caller->request_id))};
                       const auto prompt =
                           Of(context).backend.render_chat_prompt(
                               Named(Chat::Of(chat), *caller));
                       if (prompt)
                         out->text(out->out, Bytes(*prompt));
                       else
                         rendered = FailMissing(out);
                     }) &&
             rendered;
    };
    model.chat_parse = [](const GufoTextModelChat* chat) {
      const auto& parse = Chat::Of(chat).parse;
      return parse ? &parse->config() : nullptr;
    };
    model.chat_reasoning = [](const GufoTextModelChat* chat,
                              GufoTextModelBytes* open,
                              GufoTextModelBytes* close) {
      const auto& reasoning = Chat::Of(chat).reasoning;
      *open = Bytes(reasoning.open);
      *close = Bytes(reasoning.close);
    };
    model.parse_failure = [](const GufoTextModelChat* chat,
                             const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        if (const auto& parse = Chat::Of(chat).parse)
          parse->Rethrow();
      });
    };
    // The lanes are the script's runs, which no scheduler sees.
    model.prepare_chat = [](void* context, const GufoTextModelCaller* caller,
                            GufoTextModelChat* chat, bool,
                            GufoTextModelCancel cancel, GufoTextModelLane* lane,
                            const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        *lane = {};
        lane->lane =
            Of(context).PrepareChat(*caller, Chat::Of(chat), cancel).release();
      });
    };
    model.prepare_completion =
        [](void* context, const GufoTextModelCaller* caller,
           const GufoTextModelCompletion* completion,
           GufoTextModelCancel cancel, GufoTextModelLane* lane,
           const GufoTextModelOut* out) {
          return Guarded(out, [&] {
            *lane = {};
            lane->lane = Of(context)
                             .PrepareCompletion(*caller, *completion, cancel)
                             .release();
          });
        };
    model.trace_start = [](void*, const GufoTextModelCaller*, void*,
                           std::uint64_t, std::size_t, std::size_t) {};
    model.trace_end = [](void*, const GufoSchedulerEvent*, bool,
                         const std::size_t*, std::size_t) {};
    model.lane_end = [](void*, void*, const GufoSchedulerEvent*,
                        GufoTextModelLaneEnd*, const GufoTextModelOut* out) {
      return FailMissing(out);
    };
    model.lane_failure = [](void*, const GufoTextModelOut* out) {
      (void)FailMissing(out);
    };
    return model;
  }

  GufoTestTextScript Script() {
    GufoTestTextScript script{};
    script.context = this;
    script.start = [](void* raw, const GufoTestTextStart* start, bool whole,
                      const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        auto& run = *static_cast<Run*>(raw);
        const Trace::RequestScope scope{std::string(run.request_id)};
        // It refers to the chat, which may go before the run.
        std::exchange(run.start, nullptr)(run, *start, whole);
      });
    };
    script.run = [](void* run, const GufoTestTextEvents* events,
                    GufoTestTextGeneratedFn generated, void* generated_out,
                    const GufoTextModelOut* out) {
      return Guarded(out, [&] {
        Wait(*static_cast<Run*>(run), events, generated, generated_out);
      });
    };
    script.cancel = [](void* run) { static_cast<Run*>(run)->cancel(); };
    script.release = [](void* raw) {
      const std::unique_ptr<Run> run(static_cast<Run*>(raw));
      if (!run->ran && run->unread)
        run->unread();
    };
    script.sessions = [](void* context,
                         void (*session)(void*, const GufoSchedulerSession*),
                         void* out) {
      for (const auto& state : Of(context).backend.session_states()) {
        const GufoSchedulerSession value{
            .request_id = state.request_id,
            .prompt_tokens = state.prompt_tokens,
            .cached_prompt_tokens = state.cached_prompt_tokens,
            .processed_prompt_tokens = state.processed_prompt_tokens,
            .generated_tokens = state.generated_tokens,
            .remaining_tokens = state.remaining_tokens,
            .draft_rounds = state.draft_rounds,
            .draft_tokens = state.draft_tokens,
            .draft_accepted_tokens = state.draft_accepted_tokens,
            .prefill_ms = state.prefill_ms,
            .decode_ms = state.decode_ms,
            .processing = state.processing};
        session(out, &value);
      }
    };
    script.speculative = [](void* context) {
      for (const auto& state : Of(context).backend.session_states())
        if (state.speculative)
          return true;
      return false;
    };
    script.stats = [](void* context, GufoSchedulerStats* stats) {
      *stats = {};
      const auto& backend = Of(context).backend;
      stats->device_lost = backend.device_lost();
      if (const auto shared = backend.shared_state()) {
        stats->state_waits = shared->waits;
        stats->state_pauses = shared->pauses;
        stats->state_preemptions = shared->preemptions;
      }
      if (const auto budget = backend.prompt_admission_budget())
        stats->prompt_reserved_bytes = budget->used_bytes;
    };
    script.prompt_budget = [](void* context, GufoTestTextBudget* budget) {
      const auto value = Of(context).backend.prompt_admission_budget();
      if (!value)
        return false;
      *budget = {.budget_bytes = value->budget_bytes,
                 .used_bytes = value->used_bytes,
                 .available_bytes = value->available_bytes};
      return true;
    };
    script.device_lost = [](void* context) {
      return Of(context).backend.device_lost();
    };
    return script;
  }

  TextGenerationBackend& backend;
  const Options options;
  std::mutex mutex;
  std::shared_ptr<Request> unread;
  GufoTextBackend* rust{nullptr};
};

ScriptedText::ScriptedText(std::shared_ptr<TextGenerationBackend> backend,
                           Options options)
    : backend_(std::move(backend)) {
  if (backend_ != nullptr && backend_->rust() == nullptr)
    impl_ = std::make_unique<Impl>(*backend_, std::move(options));
}

ScriptedText::~ScriptedText() = default;

GufoTextModelChat* ScriptedText::NewChat(DecodedChatRequest request,
                                         GufoTextModelChatFacts* facts) {
  auto chat = std::make_unique<Chat>();
  chat->decoded = std::move(request);
  return Impl::Give(std::move(chat), facts);
}

const GufoTextBackend* ScriptedText::get() const {
  if (impl_)
    return impl_->rust;
  return backend_ ? backend_->rust() : nullptr;
}

}  // namespace gufo::server
