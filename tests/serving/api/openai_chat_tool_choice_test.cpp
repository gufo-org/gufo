#include "tests/serving/api/openai_chat_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestToolChoiceEnforcement") {
  for (bool stream : {false, true}) {
    for (const auto* text :
         {"<tool_call><function=f></function></tool_call>",
          "<｜DSML｜ calls><｜DSML｜ invoke "
          "name=\"f\"></｜DSML｜ invoke></｜DSML｜ calls>"}) {
      for (const auto* choice : {"auto", "none", "required"}) {
        for (const auto* declared : {"", "f", "other"}) {
          auto body = gufo::json::parse(
              R"({"model":"test-model","messages":[{"role":"user","content":"use a tool"}]})");
          body["stream"] = stream;
          body["tool_choice"] = choice;
          if (*declared) {
            auto tool = gufo::json::parse(
                R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})");
            tool["function"]["name"] = declared;
            body["tools"] = gufo::json::Value::array();
            body["tools"].push_back(std::move(tool));
          }
          FakeBackend backend;
          if (std::string_view(text).starts_with("<｜DSML｜"))
            backend.Use(Dialect::kDeepSeek);
          backend.pieces = {text};
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          const bool required = std::string_view(choice) == "required";
          if (required && !*declared) {
            Expect(response.status == 400, "required needs declared tools");
            continue;
          }
          std::string output = response.body;
          if (response.streaming_body)
            response.streaming_body([&](std::string_view part) {
              output += part;
              return true;
            });
          const bool allowed = std::string_view(declared) == "f" &&
                               std::string_view(choice) != "none";
          Expect(
              (output.find("\"tool_calls\":") != std::string::npos) == allowed,
              "only declared, enabled tool calls can enter API output");
          if (required && !allowed)
            Expect(
                output.find("tool_choice_unsatisfied") != std::string::npos &&
                    (stream || response.status == 502),
                "required cannot silently return text");
        }
      }
    }
  }
  FakeBackend backend;
  backend.pieces = {"ordinary text"};
  auto body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})");
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             502,
         "ordinary text cannot fulfill required tool choice");
}

TEST_CASE("TestStructuredRequiredHoldsCallSeparator") {
  using Format = Dialect;
  struct Case {
    Format format;
    std::vector<std::string> pieces;
    const char* choice;
    std::string content;
  };
  const std::vector<Case> cases{
      {Format::kDeepSeek, {"\n\n"}, "required", ""},
      {Format::kDeepSeek, {"\n", "\n"}, "required", ""},
      {Format::kDeepSeek, {"\n\n"}, "auto", "\n\n"},
      {Format::kDeepSeek, {"Plain."}, "required", "Plain."},
      {Format::kQwen, {"\n\n"}, "required", "\n\n"},
  };
  for (const auto& item : cases)
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({"model":"test-model",
        "reasoning_effort":"none","max_completion_tokens":1,
        "messages":[{"role":"user","content":"Return the object."}],
        "response_format":{"type":"json_schema","json_schema":{"name":"o",
          "strict":true,"schema":{"type":"object","properties":{
            "text":{"type":"string"}},"required":["text"],
            "additionalProperties":false}}},
        "tools":[{"type":"function","function":{"name":"echo","strict":true,
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"}},"required":["text"],
            "additionalProperties":false}}}]})");
      body["tool_choice"] = item.choice;
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(item.format);
      backend.finish_reason = FakeBackend::FinishReason::kLength;
      backend.pieces = item.pieces;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "limited structured tool request runs");
      std::string output = response.body;
      std::string content;
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          output += chunk;
          return true;
        });
        for (std::size_t cursor = 0;
             (cursor = output.find("data: ", cursor)) != std::string::npos;) {
          const auto begin = cursor + 6;
          cursor = output.find('\n', begin);
          const auto payload = output.substr(begin, cursor - begin);
          if (payload == "[DONE]")
            break;
          const auto event = gufo::json::parse(payload);
          for (const auto& choice : event.find("choices")->items())
            if (const auto* delta = choice.find("delta"))
              content += delta->member_str("content");
        }
      } else {
        content = gufo::json::parse(response.body)
                      .find("choices")
                      ->items()[0]
                      .find("message")
                      ->member_str("content");
      }
      Expect(content == item.content,
             "only a held call opener is withheld from limited content");
      Expect(
          output.find("\"tool_calls\":") == std::string::npos &&
              output.find(R"("finish_reason":"length")") != std::string::npos,
          "a held call opener is not a call");
    }
}

TEST_CASE("TestDeepSeekToolCallsAreStructured") {
  FakeBackend backend;
  backend.Use(Dialect::kDeepSeek);
  backend.pieces = {
      "<｜DSML｜ calls>\n"
      "<｜DS｜ invoke name=\"read\">\n"
      "<｜DS｜ parameter name=\"path\" string=\"true\">"
      "/etc/hostname</｜DS｜ parameter>\n"
      "</｜DS｜ invoke>\n"
      "</｜DSML｜ calls>",
  };

  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"read the hostname"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"read",
            "description":"Read a file",
            "parameters":{
              "type":"object",
              "properties":{"path":{"type":"string"}},
              "required":["path"]
            }
          }
        }],
        "stream":false
      })"),
                                                       backend);

  Expect(response.status == 200, "DeepSeek tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Hybrid DeepSeek syntax reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"read")") != std::string::npos,
         "Hybrid DeepSeek tool name is translated");
  Expect(
      response.body.find(R"(\"path\":\"/etc/hostname\")") != std::string::npos,
      "Hybrid DeepSeek tool arguments are translated");
}

TEST_CASE("TestDeepSeekRepeatedToolParameters") {
  const auto call = [](std::string_view repeat) {
    return "<｜DSML｜ calls><｜DSML｜ invoke name=\"read\">"
           "<｜DSML｜ parameter name=\"path\" string=\"true\">/a"
           "</｜DSML｜ parameter><｜DSML｜ parameter name=\"path\" "
           "string=\"true\">" +
           std::string(repeat) +
           "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
  };
  for (const auto& [repeat, accepted] :
       {std::pair{"/a", true}, std::pair{"\n/a\n", false},
        std::pair{"/b", false}}) {
    FakeBackend backend;
    backend.Use(Dialect::kDeepSeek);
    backend.pieces = {call(repeat)};
    const auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"read"}],)"
            R"("tools":[{"type":"function","function":{"name":"read",)"
            R"("parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek repeated parameter request");
    Expect((response.body.find(R"("arguments":"{\"path\":\"/a\"}")") !=
            std::string::npos) == accepted,
           "identical DeepSeek repeats are dropped, conflicts rejected");
    Expect((response.body.find(R"("finish_reason":"tool_calls")") !=
            std::string::npos) == accepted,
           "a conflicting DeepSeek repeat is not a tool call");
  }
}

// #290: a non-string DSML parameter that does not parse as its declared type
// rejects the call, as for Qwen arguments. Strings and unknown parameters stay
// as the dialect wrote them.
TEST_CASE("TestDeepSeekSchemaCheckedArguments") {
  const auto call = [](std::string_view name, std::string_view string_attr,
                       std::string_view value) {
    return "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">"
           "<｜DSML｜ parameter name=\"" +
           std::string(name) + "\" string=\"" + std::string(string_attr) +
           "\">" + std::string(value) +
           "</｜DSML｜ parameter>"
           "</｜DSML｜ invoke></｜DSML｜ calls>";
  };
  struct Case {
    std::string text;
    bool accepted;
    std::string arguments;
  };
  for (const auto& item :
       {Case{call("tags", "false", "[1,2]"), true, R"({"tags":[1,2]})"},
        Case{call("tags", "false", "oops"), false, ""},
        Case{call("tags", "false", R"({"a":1})"), false, ""},
        Case{call("tags", "true", "oops"), true, R"({"tags":"oops"})"},
        // The dialect's string attribute is authoritative; a declared string is
        // not retyped from the schema.
        Case{call("tags", "true", "[1]"), true, R"({"tags":"[1]"})"},
        // An undeclared parameter still has to satisfy the dialect's JSON
        // claim.
        Case{call("unknown", "false", "oops"), false, ""},
        Case{call("unknown", "false", "[1]"), true, R"({"unknown":[1]})"},
        Case{call("unknown", "true", "oops"), true, R"({"unknown":"oops"})"}}) {
    FakeBackend backend;
    backend.Use(Dialect::kDeepSeek);
    backend.pieces = {item.text};
    const auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"run"}],)"
            R"("tools":[{"type":"function","function":{"name":"run",)"
            R"("parameters":{"type":"object","properties":{"tags":{"type":"array"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek schema request is accepted");
    const auto output = gufo::json::parse(response.body);
    const auto* choices = output.find("choices");
    const auto* message = choices != nullptr && !choices->items().empty()
                              ? choices->items()[0].find("message")
                              : nullptr;
    const auto* calls =
        message != nullptr ? message->find("tool_calls") : nullptr;
    const bool accepted = calls != nullptr && calls->items().size() == 1;
    Expect(accepted == item.accepted,
           "declared DSML parameter types are enforced: " + item.text);
    if (accepted) {
      const auto arguments = gufo::json::parse(
          calls->items()[0].find("function")->member_str("arguments"));
      Expect(arguments.dump() == item.arguments,
             "declared DSML arguments keep their JSON form: " + item.text);
    }
  }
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
  auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
  constraint->grammar = gufo::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<gufo::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
  auto send = [&](std::string fields) {
    const auto response = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}]" +
                fields + "}"),
        backend);
    Expect(response.status == 200, "Model default request accepted");
    Expect(backend.last_sampling.constraint ==
               backend.defaults.sampling.constraint,
           "Model presets preserve output constraints");
    return backend.last_sampling;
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
  backend.defaults.provider =
      gufo::models::deepseek_v41_flash::SamplingDefaults();
  backend.defaults.supplied = {};
  for (const bool thinking : {false, true}) {
    backend.reasoning_defaults_value.enabled = thinking;
    config = send("");
    Expect(config.temperature == 1.0F && config.top_p == 1.0F &&
               config.top_k == 0 && config.min_p == 0.0F &&
               config.presence_penalty == 0.0F &&
               config.frequency_penalty == 0.0F &&
               config.repeat_penalty == 1.0F,
           "DeepSeek agentic defaults do not depend on reasoning");
  }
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
  const std::vector<std::string> values = {
      "plain",
      "ends with a newline\n",
      "  indented first line\n    and a second\n",
      "",
      "\nstarts with a newline",
      "blank\n\nlines\n\n",
      "tab\tand trailing space ",
      "quoted <b>markup</b> and \"quotes\"",
  };
  for (const bool deepseek : {false, true}) {
    for (std::size_t index = 0; index < values.size(); ++index) {
      const auto& value = values[index];
      std::string text;
      if (deepseek) {
        gufo::models::deepseek_v41_flash::ChatMessage call;
        call.role = "assistant";
        call.tool_calls.push_back(
            {.name = "record",
             .arguments = {{.name = "text", .value = value},
                           {.name = "other", .value = "x"}},
             .id = "call_0"});
        const auto rendered = gufo::models::deepseek_v41_flash::RenderChat(
            std::vector<gufo::models::deepseek_v41_flash::ChatMessage>{
                {.role = "user", .content = "go"}, call});
        const auto begin = rendered.find("<｜DSML｜ calls>");
        const auto end_tag = std::string_view("</｜DSML｜ calls>");
        const auto end = rendered.find(end_tag);
        Expect(begin != std::string::npos && end != std::string::npos,
               "DeepSeek renders a historical call");
        text = rendered.substr(begin, end + end_tag.size() - begin);
      } else {
        gufo::tokenization::ChatMessage call;
        call.role = gufo::tokenization::ChatRole::kAssistant;
        call.tool_calls.push_back(
            {.id = "call_0",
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
      }

      FakeBackend backend;
      if (deepseek)
        backend.Use(Dialect::kDeepSeek);
      backend.pieces = {text};
      const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"record"}],
        "tools":[{"type":"function","function":{"name":"record",
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"},"other":{"type":"string"}}}}}],
        "stream":false
      })"),
                                                           backend);
      const std::string label = std::string(deepseek ? "DeepSeek" : "Qwen") +
                                " case " + std::to_string(index);
      Expect(response.status == 200, label + ": request is accepted");
      const auto body = gufo::json::parse(response.body);
      const auto* choices = body.find("choices");
      const auto* message = choices != nullptr && !choices->items().empty()
                                ? choices->items()[0].find("message")
                                : nullptr;
      const auto* calls =
          message != nullptr ? message->find("tool_calls") : nullptr;
      Expect(calls != nullptr && calls->items().size() == 1,
             label + ": the rendered call parses back as one call");
      const auto* function = calls->items()[0].find("function");
      Expect(function != nullptr, label + ": the call has a function");
      const auto arguments =
          gufo::json::parse(function->member_str("arguments"));
      const auto* text_argument = arguments.find("text");
      Expect(text_argument != nullptr && text_argument->is_string() &&
                 text_argument->get_str() == value &&
                 arguments.member_str("other") == "x",
             label +
                 ": string arguments survive the round trip byte for "
                 "byte");
    }
  }
}

}  // namespace
