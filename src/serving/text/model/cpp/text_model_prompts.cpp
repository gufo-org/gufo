#include <gufo/chat_request.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/text/model/cpp/text_model_calls.hpp"

namespace gufo::server::detail {
namespace {

bool CheckSampling(void* context, const GufoChatSampling* options,
                   const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    sampling::SamplingConfig config;
    const auto error = ReadSampling(*state, *options, &config);
    return !error || Reject(out, 400, error->message, error->code);
  });
}

bool Tokenize(void* context, const GufoTextModelCaller* caller,
              GufoTextModelBytes text, const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    const CallerScope scope(caller);
    const std::vector<std::uint32_t> tokens =
        state->runner().Tokenize(Text(text));
    out->tokens(out->out, tokens.data(), tokens.size());
    return true;
  });
}

ChatApi ApiOf(GufoChatApi api) {
  switch (api) {
    case GUFO_CHAT_API_RESPONSES:
      return ChatApi::kResponses;
    case GUFO_CHAT_API_MESSAGES:
      return ChatApi::kMessages;
    default:
      return ChatApi::kChat;
  }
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

// Chat bodies decode in Rust (src/protocol/chat_request) from the server's
// defaults.
bool DecodeChat(void* context, const GufoTextModelCaller* caller,
                GufoChatApi api, GufoTextModelBytes body,
                std::size_t image_budget_bytes, GufoTextModelChat** chat,
                GufoTextModelChatFacts* facts,
                const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    const CallerScope scope(caller);
    auto environment = ChatEnvironment(
        *state->record, state->reasoning_defaults, state->sampling_defaults);
    environment.image_budget_bytes = image_budget_bytes;
    DecodedChatRequest decoded;
    if (const auto refused =
            DecodeChatRequest(ApiOf(api), Text(body), environment, &decoded)) {
      const auto reply = json::parse(refused->body);
      const auto* error = reply.find("error");
      const std::string code =
          error == nullptr ? std::string() : error->member_str("code");
      return Reject(out, refused->status, refused->body, code);
    }
    const bool places_logprobs =
        api == GUFO_CHAT_API_RESPONSES && decoded.sampling.logprobs.has_value();
    *chat =
        MakeChat(state, std::move(decoded), places_logprobs, facts).release();
    return true;
  });
}

/// The chat as `prepare_chat` would submit it: an adapter selection or output
/// format that refuses is refused here, and constrained tool or format requests
/// add prompt text before the template is rendered.
template<class F>
bool WithEffectiveChat(const GufoTextModelCaller* caller,
                       const GufoTextModelChat* chat,
                       const GufoTextModelOut* out, const F& call) noexcept {
  return Guard(out, [&] {
    const CallerScope scope(caller);
    const auto& state = *chat->model;
    const auto& request = chat->decoded.chat;
    (void)state.Admit(request.lora);
    state.RequireSupported(request, {}, request.reasoning.enabled);
    sampling::SamplingConfig sampling;
    const auto constrained =
        ConstrainChatRequest(request, state.runner(), &sampling);
    return call(state.runner(), constrained ? *constrained : request);
  });
}

bool CountChat(void* /*context*/, const GufoTextModelCaller* caller,
               const GufoTextModelChat* chat, std::size_t* tokens,
               const GufoTextModelOut* out) noexcept {
  return WithEffectiveChat(
      caller, chat, out, [&](const auto& runner, const ChatRequest& request) {
        const auto count = runner.CountPromptTokens(request);
        if (!count)
          return Fail(out, GUFO_TEXT_MODEL_MISSING);
        *tokens = *count;
        return true;
      });
}

bool RenderChat(void* /*context*/, const GufoTextModelCaller* caller,
                const GufoTextModelChat* chat,
                const GufoTextModelOut* out) noexcept {
  return WithEffectiveChat(caller, chat, out,
                           [&](const auto& runner, const ChatRequest& request) {
                             const auto prompt = runner.RenderPrompt(request);
                             if (!prompt)
                               return Fail(out, GUFO_TEXT_MODEL_MISSING);
                             out->text(out->out, Slice(*prompt));
                             return true;
                           });
}

const GufoGenerationConfig* ChatParse(const GufoTextModelChat* chat) noexcept {
  return chat->parse ? &chat->parse->config() : nullptr;
}

void ChatReasoning(const GufoTextModelChat* chat, GufoTextModelBytes* open,
                   GufoTextModelBytes* close) noexcept {
  *open = Slice(chat->reasoning.open);
  *close = Slice(chat->reasoning.close);
}

bool ParseFailure(const GufoTextModelChat* chat,
                  const GufoTextModelOut* out) noexcept {
  return Guard(out, [&] {
    if (chat->parse)
      chat->parse->Rethrow();
    return Fail(out, GUFO_TEXT_MODEL_THREW, "generation parser failed");
  });
}

}  // namespace

std::optional<SamplingRequestError> ReadSampling(
    const TextModelState& state, const GufoChatSampling& options,
    sampling::SamplingConfig* output) {
  *output = state.sampling_defaults.Resolve(state.reasoning_defaults.enabled);
  return ApplySampling(options, output);
}

std::unique_ptr<GufoTextModelChat> MakeChat(
    std::shared_ptr<const TextModelState> model, DecodedChatRequest request,
    bool places_logprobs, GufoTextModelChatFacts* facts) {
  auto chat = std::make_unique<GufoTextModelChat>();
  chat->model = std::move(model);
  chat->decoded = std::move(request);
  chat->places_logprobs = places_logprobs;
  const auto& decoded = chat->decoded;
  const auto& body = decoded.chat;
  chat->tools.reserve(body.tools.size());
  for (const auto& tool : body.tools)
    chat->tools.push_back(Slice(tool.definition_json));
  chat->namespaces.reserve(body.tool_namespaces.size());
  for (const auto& [tool, name] : body.tool_namespaces)
    chat->namespaces.push_back({.tool = Slice(tool), .name = Slice(name)});
  chat->stops.reserve(body.stop_sequences.size());
  for (const auto& stop : body.stop_sequences)
    chat->stops.push_back(Slice(stop));
  *facts = {
      .model = decoded.model ? Slice(*decoded.model) : GufoTextModelBytes{},
      .has_model = decoded.model.has_value(),
      .has_max_tokens = decoded.max_tokens.has_value(),
      .max_tokens = decoded.max_tokens.value_or(0),
      .stream = decoded.stream,
      .include_usage = decoded.include_usage,
      .return_progress = body.return_progress,
      .cache_persist = body.cache_persist,
      .parallel_tool_calls = body.parallel_tool_calls,
      .has_logprobs = decoded.sampling.logprobs.has_value(),
      .top_logprobs = decoded.sampling.logprobs.value_or(0),
      .tool_choice = Choice(body.tool_choice),
      .forced_tool = Slice(body.forced_tool_name),
      .tools = chat->tools.data(),
      .tool_count = chat->tools.size(),
      .namespaces = chat->namespaces.data(),
      .namespace_count = chat->namespaces.size(),
      .stops = chat->stops.data(),
      .stop_count = chat->stops.size(),
  };
  return chat;
}

void AddPromptCalls(GufoTextModel& calls) {
  calls.check_sampling = CheckSampling;
  calls.tokenize = Tokenize;
  calls.decode_chat = DecodeChat;
  calls.release_chat = [](GufoTextModelChat* chat) noexcept { delete chat; };
  calls.count_chat = CountChat;
  calls.render_chat = RenderChat;
  calls.chat_parse = ChatParse;
  calls.chat_reasoning = ChatReasoning;
  calls.parse_failure = ParseFailure;
}

}  // namespace gufo::server::detail
