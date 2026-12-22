#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

TEST_CASE("TestToolChoiceEnforcement") {
  CheckToolChoiceEnforcement("<tool_call><function=f></function></tool_call>",
                             std::nullopt);
  FakeBackend backend;
  backend.pieces = {"ordinary text"};
  auto body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})");
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             502,
         "ordinary text cannot fulfill required tool choice");
}

// A Qwen pair of newlines is content, not a held call opener.
TEST_CASE("TestStructuredRequiredHoldsCallSeparator") {
  CheckHeldCallOpener({Dialect::kQwen, {"\n\n"}, "required", "\n\n"});
}

TEST_CASE("TestBackendSamplingDefaults") {
  FakeBackend backend;
  backend.defaults = {
      .max_tokens = 37,
      .sampling = {.temperature = 0.25F},
  };

  const auto default_response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                               backend);
  Expect(default_response.status == 200, "Defaulted request is accepted");
  Expect(backend.last_max_tokens == 37,
         "Backend max-token default reaches generation");
  Expect(backend.last_temperature > 0.24F && backend.last_temperature < 0.26F,
         "Backend temperature default reaches generation");

  const auto override_response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":11,
        "temperature":0
      })"),
                                                                backend);
  Expect(override_response.status == 200, "Sampling override is accepted");
  Expect(backend.last_max_tokens == 11,
         "Explicit max tokens override the backend default");
  Expect(backend.last_temperature == 0.0F,
         "Explicit temperature overrides the backend default");
}

TEST_CASE("TestModelSamplingDefaults") {
  using gufo::sampling::TextModelPreset;
  FakeBackend backend;
  backend.defaults.provider =
      gufo::sampling::PresetDefaults(TextModelPreset::kQwen38);
  backend.defaults.supplied = {};
  ConstrainDefaultOutput(backend);
  auto send = [&](std::string fields) {
    return SendWithModelDefaults(backend, std::move(fields));
  };
  auto config = send("");
  Expect(config.temperature == 1.0F && config.top_p == 0.95F &&
             config.top_k == 20 && config.presence_penalty == 0.0F,
         "Qwen defaults follow thinking-on template");
  config = send(R"(,"chat_template_kwargs":{"enable_thinking":false})");
  Expect(config.temperature == 0.7F && config.top_p == 0.8F &&
             config.presence_penalty == 1.5F,
         "Request thinking-off selects its model preset");
  backend.reasoning_defaults_value.enabled = false;
  config = send(R"(,"temperature":null,"top_p":null,"presence_penalty":null)");
  Expect(config.temperature == 0.7F && config.presence_penalty == 1.5F,
         "Nulls inherit effective server thinking preset");
  config = send(R"(,"reasoning_effort":"high")");
  Expect(config.temperature == 1.0F && config.presence_penalty == 0.0F,
         "Effort enables thinking before sampling resolves");
  backend.defaults.sampling.temperature = 0.2F;
  backend.defaults.sampling.top_k = 0;
  backend.defaults.supplied.temperature = true;
  backend.defaults.supplied.top_k = true;
  config = send("");
  Expect(config.temperature == 0.2F && config.top_k == 0 &&
             config.top_p == 0.8F && config.presence_penalty == 1.5F,
         "Partial server override preserves other model defaults");
  config = send(R"(,"temperature":0,"presence_penalty":0,"top_k":40)");
  Expect(config.temperature == 0.0F && config.presence_penalty == 0.0F &&
             config.top_k == 40,
         "Explicit request zero overrides server and model presets");
  backend.defaults.supplied = gufo::sampling::SamplingOverrides::All();
  config = send("");
  Expect(config.constraint == backend.defaults.sampling.constraint,
         "Explicit public-API configuration preserves its output constraint");
}

// A provider-defined policy absent from core: different values per thinking
// mode, including controls no preset sets and an explicit zero.
TEST_CASE("TestProviderSamplingDefaults") {
  using gufo::sampling::TextSamplingDefaults;
  using gufo::sampling::TextSamplingValues;
  FakeBackend backend;
  TextSamplingDefaults provider;
  provider.thinking_enabled = {.temperature = 0.6F,
                               .top_k = 64,
                               .top_p = 0.9F,
                               .min_p = 0.05F,
                               .min_keep = 2,
                               .repeat_penalty = 1.1F,
                               .repeat_last_n = 32,
                               .frequency_penalty = 0.3F};
  provider.thinking_disabled = {
      .temperature = 0.0F, .top_p = 0.5F, .presence_penalty = 0.25F};
  provider.thinking_unspecified = {.temperature = 0.45F, .top_k = 7};
  backend.defaults.provider = provider;
  backend.defaults.supplied = {};
  auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
  constraint->grammar = gufo::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<gufo::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
  auto send = [&](const std::string& fields) {
    const auto response = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}]" +
                fields + "}"),
        backend);
    Expect(response.status == 200, "Provider default request accepted");
    Expect(backend.last_sampling.constraint == constraint,
           "Provider defaults preserve the caller's output constraint");
    return backend.last_sampling;
  };
  backend.reasoning_defaults_value.enabled = true;
  auto config = send("");
  Expect(config.temperature == 0.6F && config.top_k == 64 &&
             config.top_p == 0.9F && config.min_p == 0.05F &&
             config.min_keep == 2 && config.repeat_penalty == 1.1F &&
             config.repeat_last_n == 32 && config.frequency_penalty == 0.3F &&
             config.presence_penalty == 0.0F && config.seed == -1,
         "Provider thinking-on defaults apply; unset controls stay neutral");
  config = send(R"(,"chat_template_kwargs":{"enable_thinking":false})");
  Expect(config.temperature == 0.0F && config.top_p == 0.5F &&
             config.presence_penalty == 0.25F && config.top_k == 0 &&
             config.min_p == 0.0F && config.repeat_penalty == 1.0F &&
             config.repeat_last_n == 64,
         "Request thinking-off selects the provider's disabled defaults, "
         "including a zero temperature");
  backend.reasoning_defaults_value.enabled = std::nullopt;
  config = send("");
  Expect(
      config.temperature == 0.45F && config.top_k == 7 && config.top_p == 1.0F,
      "Unspecified thinking selects the provider's unspecified defaults");
  backend.reasoning_defaults_value.enabled = true;
  backend.defaults.sampling.temperature = 0.0F;
  backend.defaults.sampling.top_k = 0;
  backend.defaults.sampling.seed = 0;
  backend.defaults.supplied.temperature = true;
  backend.defaults.supplied.top_k = true;
  backend.defaults.supplied.seed = true;
  config = send("");
  Expect(config.temperature == 0.0F && config.top_k == 0 && config.seed == 0 &&
             config.top_p == 0.9F && config.min_p == 0.05F,
         "Explicit server zeros beat provider defaults; the rest remain");
  config = send(R"(,"temperature":0.8,"top_k":3,"top_p":0,"min_p":0)");
  Expect(config.temperature == 0.8F && config.top_k == 3 &&
             config.top_p == 0.0F && config.min_p == 0.0F && config.seed == 0,
         "Request values, including zero, beat server and provider values");
  config = send(R"(,"temperature":null,"top_p":null)");
  Expect(config.temperature == 0.0F && config.top_p == 0.9F,
         "Null request values inherit the resolved defaults");
}

TEST_CASE("TestCompleteToolDefinitionsReachTemplate") {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"Emit a value."}],
    "tools":[{"type":"function","function":{"parameters":{
      "type":"object","additionalProperties":false},"strict":true,
      "description":"","name":"emit"},
      "vendor":{"version":2}}]
  })"),
                                                       backend);
  Expect(response.status == 200 && backend.last_request.tools.size() == 1,
         "complete function definition reaches the backend");
  const auto& tool = backend.last_request.tools.front();
  Expect(
      tool.definition_json ==
          R"({"type":"function","function":{"parameters":{"type":"object","additionalProperties":false},"strict":true,"description":"","name":"emit"},"vendor":{"version":2}})",
      "Valid nested definitions retain every field and its original order");
  gufo::tokenization::ChatTemplateOptions options;
  options.enable_thinking = false;
  const auto rendered = gufo::tokenization::QwenChatTemplate::Render(
      backend.last_request.messages, backend.last_request.tools, options);
  Expect(
      rendered.has_value() &&
          rendered->find(
              R"({"type": "function", "function": {"parameters": {"type": "object", "additionalProperties": false}, "strict": true, "description": "", "name": "emit"}, "vendor": {"version": 2}})") !=
              std::string::npos,
      "Existing valid tool JSON is unchanged in the Qwen prompt");
}

TEST_CASE("TestFlatToolFieldsReachTemplate") {
  for (const char* strict : {"true", "false", "null"}) {
    FakeBackend backend;
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use f"}],
      "tools":[]
    })");
    auto function = gufo::json::parse(R"({
      "name":"f","description":"","parameters":{"type":"object","additionalProperties":false},
      "strict":null,"vendor":{"version":2}
    })");
    function["strict"] = gufo::json::parse(strict);
    auto flat = function;
    flat["type"] = "function";
    body["tools"].push_back(flat);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.tools.size() == 1,
           "Flat function with additional fields is accepted");
    const auto flat_tools = backend.last_request.tools;
    const auto definition = gufo::json::parse(flat_tools[0].definition_json);
    const auto* nested = definition.find("function");
    Expect(nested && nested->dump() == function.dump() &&
               !definition.contains("strict") && !definition.contains("vendor"),
           "All flat function fields survive nested function extraction");
    gufo::tokenization::ChatTemplateOptions options;
    options.enable_thinking = false;
    const auto flat_prompt = gufo::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, flat_tools, options);
    auto canonical = gufo::json::Value::object();
    canonical["type"] = "function";
    canonical["function"] = function;
    body["tools"] = gufo::json::Value::array();
    body["tools"].push_back(canonical);
    const auto nested_response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(nested_response.status == 200, "Nested equivalent is accepted");
    const auto nested_prompt = gufo::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, backend.last_request.tools, options);
    Expect(flat_prompt.has_value() && nested_prompt == flat_prompt,
           "Flat and nested tools produce identical Qwen prompts");
  }
}

// Each dialect's renderer and parser describe one wire format. Render a
// historical call through the model's own chat template, hand exactly those
// bytes back as generated text, and require every string argument to return
// unchanged (#290).
TEST_CASE("TestToolCallRenderParseRoundTrip") {
  const auto& values = RoundTripValues();
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto& value = values[index];
    std::string text;
    gufo::tokenization::ChatMessage call;
    call.role = gufo::tokenization::ChatRole::kAssistant;
    call.tool_calls.push_back({.id = "call_0",
                               .name = "record",
                               .arguments = {{.name = "text", .value = value},
                                             {.name = "other", .value = "x"}}});
    std::vector<gufo::tokenization::ChatMessage> history = {
        {gufo::tokenization::ChatRole::kUser, "go"}, call};
    gufo::tokenization::ChatTemplateOptions options;
    options.enable_thinking = false;
    const auto rendered =
        gufo::tokenization::QwenChatTemplate::Render(history, {}, options);
    Expect(rendered.has_value(), "Qwen renders a historical call");
    const auto begin = rendered->find("<tool_call>");
    const auto end_tag = std::string_view("</tool_call>");
    const auto end = rendered->find(end_tag);
    Expect(begin != std::string::npos && end != std::string::npos,
           "Qwen renders a historical call envelope");
    text = rendered->substr(begin, end + end_tag.size() - begin);
    CheckRenderedCallParsesBack(text, index, std::nullopt, "Qwen");
  }
}

}  // namespace
