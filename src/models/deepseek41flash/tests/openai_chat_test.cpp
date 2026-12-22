// The OpenAI chat API with DeepSeek V4.1's registered tool dialect (DSML):
// the DeepSeek cases of tests/serving/api/openai_chat_test, run against the
// same fakes (tests/support/openai_chat_test_support.hpp).

#include "src/models/deepseek41flash/chat_template.hpp"
#include "src/models/deepseek41flash/text_contract.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

constexpr Dialect kDeepSeek = Dialect::kExtension;

void RegisterDeepSeekDialect() {
  gufo::ext::RegisterToolDialect(
      gufo::models::deepseek_v41_flash::ToolDialect());
  gufo::test::RegisteredExtensionDialect() = gufo::test::ExtensionDialect{
      .id = std::string(gufo::models::deepseek_v41_flash::kToolDialectId),
      .syntax = gufo::models::deepseek_v41_flash::ToolGrammarSyntax(),
  };
}
const gufo::test::Setup kDeepSeekDialect(RegisterDeepSeekDialect);

TEST_CASE("TestToolChoiceEnforcement") {
  CheckToolChoiceEnforcement(
      "<｜DSML｜ calls><｜DSML｜ invoke "
      "name=\"f\"></｜DSML｜ invoke></｜DSML｜ calls>",
      kDeepSeek);
}

TEST_CASE("TestStructuredRequiredHoldsCallSeparator") {
  for (const auto& item : std::vector<HeldCallCase>{
           {kDeepSeek, {"\n\n"}, "required", ""},
           {kDeepSeek, {"\n", "\n"}, "required", ""},
           {kDeepSeek, {"\n\n"}, "auto", "\n\n"},
           {kDeepSeek, {"Plain."}, "required", "Plain."},
       })
    CheckHeldCallOpener(item);
}

TEST_CASE("TestDeepSeekToolCallsAreStructured") {
  FakeBackend backend;
  backend.Use(kDeepSeek);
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
    backend.Use(kDeepSeek);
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
    backend.Use(kDeepSeek);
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

TEST_CASE("TestModelSamplingDefaults") {
  FakeBackend backend;
  backend.defaults.supplied = {};
  ConstrainDefaultOutput(backend);
  auto send = [&](std::string fields) {
    return SendWithModelDefaults(backend, std::move(fields));
  };
  backend.defaults.provider =
      gufo::models::deepseek_v41_flash::SamplingDefaults();
  backend.defaults.supplied = {};
  for (const bool thinking : {false, true}) {
    backend.reasoning_defaults_value.enabled = thinking;
    const auto config = send("");
    Expect(config.temperature == 1.0F && config.top_p == 1.0F &&
               config.top_k == 0 && config.min_p == 0.0F &&
               config.presence_penalty == 0.0F &&
               config.frequency_penalty == 0.0F &&
               config.repeat_penalty == 1.0F,
           "DeepSeek agentic defaults do not depend on reasoning");
  }
}

TEST_CASE("TestToolCallRenderParseRoundTrip") {
  const auto& values = RoundTripValues();
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto& value = values[index];
    std::string text;
    gufo::models::deepseek_v41_flash::ChatMessage call;
    call.role = "assistant";
    call.tool_calls.push_back({.name = "record",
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
    CheckRenderedCallParsesBack(text, index, kDeepSeek, "DeepSeek");
  }
}

TEST_CASE("TestStopInsideToolArguments") {
  // A native dialect streams partial arguments as they arrive
  // (TestIncrementalToolArguments); this covers what a stop withholds from
  // buffered native output.
  for (const bool thinking : {false, true})
    for (const bool earlier_call : {false, true}) {
      // DeepSeek calls share one block: an earlier call is a complete
      // invocation before the unfinished one.
      const std::string earlier =
          "<｜DSML｜ invoke name=\"f\"></｜DSML｜ invoke>";
      CheckStopInsideToolArguments(kDeepSeek, false, thinking, earlier_call,
                                   "<｜DSML｜ calls>" +
                                       (earlier_call ? earlier : "") +
                                       "<｜DSML｜ invoke name=\"f\">"
                                       "<｜DSML｜ parameter name=\"text\" "
                                       "string=\"true\">partial-",
                                   "DSML");
    }
}

// llama.cpp treats the two newlines before a DeepSeek call as TC_SEPARATOR,
// including when the model omitted </think>.
TEST_CASE("TestNativeToolImplicitReasoningEnd") {
  CheckNativeToolImplicitReasoningEnd(
      kDeepSeek,
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
      "<｜DSML｜ parameter name=\"path\" string=\"true\">file.txt"
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      true);
}

TEST_CASE("TestNativeToolTransports") {
  const std::string call =
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">" +
      NativeTransportsLiteral() +
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>";
  CheckNativeToolTransport(call, kDeepSeek);
  CheckNativeToolTruncations(call, kDeepSeek);
}

TEST_CASE("TestNativeToolDialectSelection") {
  using gufo::json::Value;
  using gufo::sampling::JsonConstraint;
  using Format = Dialect;
  const auto native_call = [](Format format, std::string_view path) {
    if (format == kDeepSeek)
      return "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
             "<｜DSML｜ parameter name=\"path\" string=\"true\">" +
             std::string(path) +
             "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
             "</｜DSML｜ calls>";
    return "<tool_call>\n<function=read>\n<parameter=path>\n" +
           std::string(path) + "\n</parameter>\n</function>\n</tool_call>";
  };
  // The JSON fallback leaves text before <tool_call> unconstrained, and
  // parses only Qwen calls there: a DeepSeek call is visible text.
  {
    auto schema = gufo::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string","pattern":"^[a-z.]+$"}},
    "required":["path"],"additionalProperties":false})");
    // A native runner keeps DSML for this schema; the JSON-envelope runner
    // below is the remaining fallback syntax.
    Expect(ToolParameters(schema, false, kDeepSeek) != nullptr,
           "patterned string keeps native tool framing");
    auto body = gufo::json::parse(R"({
    "model":"test-model","reasoning_effort":"none",
    "messages":[{"role":"user","content":"Read fixture.xml."}],
    "tool_choice":"auto","tools":[{"type":"function","function":{
      "name":"read","strict":false}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"] = schema;
    body["tools"] = Value::array();
    body["tools"].push_back(std::move(tool));
    for (const bool stream : {false, true}) {
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Format::kJson);
      backend.pieces = {native_call(kDeepSeek, "fixture.xml")};
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "JSON fallback request succeeds");
      std::string content;
      std::vector<std::string> arguments;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* calls = message->find("tool_calls"))
            for (const auto& item : calls->items())
              arguments.push_back(
                  item.find("function")->member_str("arguments"));
        }
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]"))
            collect(gufo::json::parse(payload));
          return true;
        });
      } else {
        collect(gufo::json::parse(response.body));
      }
      Expect(arguments.empty(),
             "a DeepSeek call under the JSON fallback is not a call");
      Expect(content == native_call(kDeepSeek, "fixture.xml"),
             "a DeepSeek call under the JSON fallback stays visible content");
    }
  }
  CheckNativeToolDialectSelection(
      kDeepSeek, native_call(kDeepSeek, "fixture.xml"), "<tool_call>",
      native_call(Format::kQwen, "example.xml"));
  // The core suite runs the Qwen side without DeepSeek's dialect; with it
  // registered, DSML in a Qwen request must stay literal content too.
  CheckNativeToolDialectSelection(
      Format::kQwen, native_call(Format::kQwen, "fixture.xml"),
      "<｜DSML｜ calls>", native_call(kDeepSeek, "example.xml"));
  // DeepSeek's template writes "\n\n" before its call block. That separator
  // is framing, as in llama.cpp's parser; returned as content, the replayed
  // history would carry it twice and miss the generated continuation.
  for (const std::string prose : {"", "Reading the fixture."}) {
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({
      "model":"test-model","reasoning_effort":"none",
      "messages":[{"role":"user","content":"Read fixture.xml."}],
      "tool_choice":"auto","tools":[{"type":"function","function":{
        "name":"read","parameters":{"type":"object",
        "properties":{"path":{"type":"string"}},"required":["path"]}}}]})");
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(kDeepSeek);
      for (const char byte :
           prose + "\n\n" + native_call(kDeepSeek, "fixture.xml"))
        backend.pieces.emplace_back(1, byte);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::string content;
      std::size_t calls = 0;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* found = message->find("tool_calls"))
            for (const auto& call : found->items())
              calls += !stream || !call.member_str("id").empty();
        }
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]"))
            collect(gufo::json::parse(payload));
          return true;
        });
      } else {
        collect(gufo::json::parse(response.body));
      }
      Expect(response.status == 200 && calls == 1 && content == prose,
             "the separator before a DeepSeek call block is not content");
    }
  }
}

TEST_CASE("TestNativeToolTextOutsideEnvelopes") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  // A native runner keeps DSML for finite objects too; the JSON fixture in
  // the core suite covers runners whose only call syntax is the JSON
  // envelope.
  auto finite_schema = ReadPathSchema();
  finite_schema["enum"] = FiniteReadEnum();
  Expect(ToolParameters(finite_schema, false, kDeepSeek) != nullptr,
         "finite object parameters keep native tool framing");
  const auto invoke = [](std::string_view path) {
    return "\n<｜DSML｜ invoke name=\"read\">\n"
           "<｜DSML｜ parameter name=\"path\" string=\"true\">" +
           std::string(path) + "</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
  };
  const auto envelope = [](const std::string& calls) {
    return "<｜DSML｜ calls>" + calls + "\n</｜DSML｜ calls>";
  };
  const std::string suffix = "\nNo edits are requested.";
  const auto first = envelope(invoke("fixture.txt"));
  const auto legacy =
      "<tool_calls>" + invoke("example.txt") + "\n</tool_calls>";
  const std::string literal = "Keep </｜DSML｜ calls> as argument data.";
  CheckToolTextOutsideEnvelopes(
      {
          {kDeepSeek, first + suffix, suffix, {"fixture.txt"}},
          // Native framing may be part of the admitted opener, not its tag
          // name.
          {.format = kDeepSeek,
           .raw = "\n\n" + first + suffix,
           .text = suffix,
           .paths = {"fixture.txt"},
           .admitted_format = kDeepSeek},
          {kDeepSeek,
           "Before.\n" +
               envelope(invoke("fixture.txt") + invoke("second.txt")) + suffix,
           "Before.\n" + suffix,
           {"fixture.txt", "second.txt"}},
          {kDeepSeek,
           first + "\nBetween.\n" + envelope(invoke("second.txt")) + suffix,
           "\nBetween.\n" + suffix,
           {"fixture.txt", "second.txt"}},
          {kDeepSeek, envelope(invoke(literal)) + suffix, suffix, {literal}},
          // Interrupted output may keep a complete invocation even before its
          // outer list closes, but must not expose any unfinished markup.
          {kDeepSeek,
           first + "\nBetween.\n<｜DSML｜ calls>" + invoke("second.txt"),
           "\nBetween.\n",
           {"fixture.txt", "second.txt"},
           false},
          {kDeepSeek,
           first + "\nBetween.\n<｜DSML｜ calls>\n"
                   "<｜DSML｜ invoke name=\"read\">\n"
                   "<｜DSML｜ parameter name=\"path\" string=\"true\">partial",
           "\nBetween.\n",
           {"fixture.txt"},
           false},
          // A partial marker is legal ordinary text in auto mode. Required
          // tools instead hold it back when a length limit or explicit stop
          // interrupts.
          {.format = kDeepSeek,
           .raw = first + "\nBetween.\n<｜DSML｜ calls",
           .text = "\nBetween.\n<｜DSML｜ calls",
           .paths = {"fixture.txt"},
           .finish = Finish::kLength},
          {.format = kDeepSeek,
           .raw = first + "\nBetween.\n<｜DSML｜ calls",
           .text = "\nBetween.\n",
           .paths = {"fixture.txt"},
           .finish = Finish::kLength,
           .required = true},
          {.format = kDeepSeek,
           .raw = first + "\nBetween.\n<｜DSML｜ calls",
           .text = "\nBetween.\n",
           .paths = {"fixture.txt"},
           .finish = Finish::kStopSequence,
           .required = true},
          // Only an outer envelope starts DSML calls. Bare invocation examples
          // outside it are ordinary text, even before another real envelope.
          {kDeepSeek,
           first + invoke("example.txt") + suffix,
           invoke("example.txt") + suffix,
           {"fixture.txt"}},
          {kDeepSeek,
           first + invoke("example.txt") + envelope(invoke("second.txt")) +
               suffix,
           invoke("example.txt") + suffix,
           {"fixture.txt", "second.txt"}},
          {.format = kDeepSeek,
           .raw = first + suffix,
           .text = suffix,
           .paths = {"fixture.txt"},
           .admitted_format = kDeepSeek},
          // A known native grammar owns only its canonical envelope. Foreign
          // wrapper examples remain prose, including native-looking
          // invocations.
          {.format = kDeepSeek,
           .raw = first + "\n<tool_calls></tool_calls>" + suffix,
           .text = "\n<tool_calls></tool_calls>" + suffix,
           .paths = {"fixture.txt"},
           .admitted_format = kDeepSeek},
          {.format = kDeepSeek,
           .raw = first + legacy + suffix,
           .text = legacy + suffix,
           .paths = {"fixture.txt"},
           .admitted_format = kDeepSeek},
      },
      "\n</｜DSML｜ calls>");
}

// DeepSeek's type flag keeps typed wildcards, which Qwen tags cannot carry.
TEST_CASE("TestWildcardToolTypes") {
  const auto arguments = WildcardArguments();
  const auto grammar = WildcardGrammar(kDeepSeek);
  std::string call;
  call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n";
  for (const auto& [name, value] : arguments.members())
    call += "<｜DSML｜ parameter name=\"" + name + "\" string=\"" +
            (value.is_string() ? "true" : "false") + "\">" +
            (value.is_string() ? value.str() : value.dump()) +
            "</｜DSML｜ parameter>\n";
  call += "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  CheckWildcardCall(kDeepSeek, grammar, call, arguments);
}

TEST_CASE("TestPiNativeDeepSeekThinkingObject") {
  FakeBackend backend;
  backend.pieces = {"Check.", "</think>", "Done."};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check this."}],
        "thinking":{"type":"enabled"},
        "reasoning_effort":"high"
      })"),
                                                       backend);
  Expect(response.status == 200,
         "Pi native DeepSeek thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi DeepSeek thinking.type enables reasoning");
  Expect(backend.last_request.reasoning.effort == gufo::ReasoningEffort::kHigh,
         "Pi DeepSeek reasoning effort reaches the backend");

  const auto disabled = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Answer directly."}],
        "thinking":{"type":"disabled"}
      })"),
                                                       backend);
  Expect(disabled.status == 200,
         "Pi native DeepSeek disabled thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == false,
         "Pi DeepSeek thinking.type disables reasoning");
}

TEST_CASE("TestResponsesLogprobs") {
  using Initial = gufo::server::TextGenerationBackend::InitialOutputState;
  CheckResponsesLogprobs({
      {{"repeat", "<｜DSML｜ calls><｜DSML｜ invoke name=\"record\">",
        "<｜DSML｜ parameter name=\"value\" "
        "string=\"true\">repeat</｜DSML｜ parameter>",
        "</｜DSML｜ invoke></｜DSML｜ calls>", "repeat"},
       {0, 4},
       Initial::kContent,
       true,
       false,
       kDeepSeek},
  });
}

// As in llama.cpp, DeepSeek output is content outside its native block,
// which ends the output: client envelopes and closers are never removed.
TEST_CASE("TestToolClosingFraming") {
  const std::string& call = ClosingFramingCall();
  const std::string& envelope = ClosingFramingEnvelope();
  const std::string dsml =
      "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">42"
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  CheckToolClosingFraming(
      kDeepSeek,
      {
          {envelope, 0, "", envelope},
          {"Planning.\n" + envelope, 0, "", "Planning.\n" + envelope},
          {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "",
           "<invoke name=\"f\"><parameter name=\"text\">x"},
          {"</invoke>\n</parameter>", 0, "", "</invoke>\n</parameter>"},
          {call, 0, "", call},
          {"</invoke>" + dsml, 1, R"({"text":"42"})", "</invoke>"},
          {"Planning.\n" + envelope + dsml, 1, R"({"text":"42"})",
           "Planning.\n" + envelope},
      });
}

TEST_CASE("TestToolTagBoundaries") {
  CheckToolTagBoundaries(
      kDeepSeek,
      {{"<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
        "<｜DSML｜ parameter name=\"text\" string=\"true\">",
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</"
        "｜DSML｜ calls>"}},
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"noop\">\n"
      "</｜DSML｜ invoke>\n</｜DSML｜ calls>");
}

TEST_CASE("TestStreamingQuotedAndMalformedTools") {
  CheckQuotedAndMalformedTools(
      kDeepSeek, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n",
      [](const std::string& value) {
        return "<｜DSML｜ parameter name=\"text\" string=\"true\">" + value +
               "</｜DSML｜ parameter>\n";
      },
      [](const std::string& data) {
        return "<｜DSML｜ parameter name=\"data\" string=\"false\">" + data +
               "</｜DSML｜ parameter>\n";
      },
      "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
      R"({"literal":"</parameter></｜DSML｜ parameter>","phase":"<think></think>","nested":"<tool_call><function=noop>"})");
}

TEST_CASE("TestStreamingStopsAtRejectedParameter") {
  CheckStreamingStopsAtRejectedParameter(
      kDeepSeek,
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
      "<｜DSML｜ parameter name=\"data\" string=\"false\">[]"
      "</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">later value"
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>");
}

TEST_CASE("TestIncrementalToolArguments") {
  CheckIncrementalToolArguments(
      kDeepSeek,
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">",
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>");
}

}  // namespace
