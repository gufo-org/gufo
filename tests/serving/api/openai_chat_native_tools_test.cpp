#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

TEST_CASE("TestStopInsideToolArguments") {
  for (const bool stream : {false, true})
    for (const bool thinking : {false, true})
      for (const bool earlier_call : {false, true}) {
        const std::string earlier =
            "<tool_call><function=f></function></tool_call>";
        CheckStopInsideToolArguments(
            Dialect::kJson, stream, thinking, earlier_call,
            (earlier_call ? earlier : "") +
                "<tool_call><function=f><parameter=text>partial-",
            "<tool_call>");
      }
}

TEST_CASE("TestNativeToolImplicitReasoningEnd") {
  CheckNativeToolImplicitReasoningEnd(
      Dialect::kQwen,
      "<tool_call>\n<function=read>\n<parameter=path>\nfile.txt\n"
      "</parameter>\n</function>\n</tool_call>",
      false);
}

// MiMo's grammar ends reasoning at its compact header <tool_call><function=,
// and the model calls tools from inside the thought without </think>, as
// vLLM's and SGLang's Qwen3 reasoning parsers allow. The response parsers end
// reasoning at the same header; Qwen's own grammar never ends it there, so a
// compact call in a Qwen thought stays reasoning.
TEST_CASE("TestQwenCompactCallHeaderEndsReasoning") {
  const std::string thought = "Let me look at both files.\n";
  const std::string call =
      "<tool_call><function=read><parameter=path>a.txt</parameter>"
      "</function></tool_call>";
  for (const bool compact : {false, true})
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"read a"}],
        "reasoning_effort":"high",
        "tools":[{"type":"function","function":{"name":"read","parameters":{
          "type":"object","properties":{"path":{"type":"string"}},
          "required":["path"]}}}]})");
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Dialect::kQwen);
      backend.qwen_verbatim_values = compact;
      backend.qwen_compact_call_header = compact;
      // MiMo opens its own thought.
      backend.initial_output_state_override =
          FakeBackend::InitialOutputState::kAuto;
      for (const char byte : "<think>" + thought + call)
        backend.pieces.emplace_back(1, byte);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "compact header request succeeds");
      std::string reasoning, arguments, finish;
      if (!stream) {
        const auto result = gufo::json::parse(response.body);
        const auto& choice = result.find("choices")->items()[0];
        finish = choice.member_str("finish_reason");
        const auto& message = *choice.find("message");
        reasoning = message.member_str("reasoning_content");
        if (const auto* tools = message.find("tool_calls"))
          for (const auto& tool : tools->items())
            arguments += tool.find("function")->member_str("arguments");
      } else {
        response.streaming_body([&](std::string_view piece) {
          if (piece == "data: [DONE]\n\n")
            return true;
          const auto event =
              gufo::json::parse(piece.substr(piece.find("data: ") + 6));
          if (const auto* choices = event.find("choices"))
            for (const auto& choice : choices->items()) {
              if (!choice.member_str("finish_reason").empty())
                finish = choice.member_str("finish_reason");
              if (const auto* delta = choice.find("delta")) {
                reasoning += delta->member_str("reasoning_content");
                if (const auto* tools = delta->find("tool_calls"))
                  for (const auto& tool : tools->items())
                    arguments += tool.find("function")->member_str("arguments");
              }
            }
          return true;
        });
      }
      if (compact) {
        Expect(finish == "tool_calls" &&
                   gufo::json::parse(arguments).member_str("path") == "a.txt",
               "a compact call header ends a compact runner's reasoning");
        Expect(reasoning == thought,
               "the compact call is not left in the reasoning");
      } else {
        Expect(finish == "stop" && arguments.empty() &&
                   reasoning == thought + call,
               "a compact header in a Qwen thought stays reasoning");
      }
    }
}

TEST_CASE("TestToolMarkersInsideConstrainedReasoning") {
  using gufo::json::Value;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const std::string reasoning =
      "Confirmed garbage on the docstring line. The broken line is:\n"
      "`    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{`\n"
      "A quoted <tool_call> is file data, not the end of reasoning.\n"
      "Also <｜DSML｜ calls> is quoted data. Preserve oldText exactly.";
  auto arguments = Value::object();
  arguments["path"] = "tests/unit/shared/test_vpc_block_public_access.py";
  arguments["edits"] = Value::array();
  auto replacement = Value::object();
  replacement["oldText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{";
  replacement["newText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"";
  arguments["edits"].push_back(std::move(replacement));
  const std::string call =
      "<tool_call>\n<function=edit>\n<parameter=path>\n" +
      arguments.member_str("path") + "\n</parameter>\n<parameter=edits>\n" +
      arguments["edits"].dump() + "\n</parameter>\n</function>\n</tool_call>";
  const std::string prose = "\nVerify the file, then run mypy and tests.";
  // The reasoning separator is framing; newlines inside the edit and the
  // prose following its call remain data in both APIs and transports.
  const std::string complete = "</think>\n\n" + call + prose;
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true})
        for (const bool strict : {false, true})
          for (const std::string& tail :
               {complete, std::string{}, std::string{"</thi"}}) {
            const bool truncated = tail != complete;
            const std::string expected_reasoning =
                reasoning + (truncated ? tail : "");
            const std::string expected_content = truncated ? "" : prose;
            auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"fix the docstring"}],
            "chat_template_kwargs":{"enable_thinking":true},
            "parallel_tool_calls":false,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"edit",
              "parameters":{"type":"object","properties":{
                "path":{"type":"string"},"edits":{"type":"array","items":{
                  "type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},
                  "required":["oldText","newText"],"additionalProperties":false}}},
                "required":["path","edits"],"additionalProperties":false}}}]
          })");
            body["stream"] = stream;
            auto tool = body["tools"].items()[0];
            tool["function"]["strict"] = strict;
            body["tools"] = Value::array();
            body["tools"].push_back(std::move(tool));
            FakeBackend backend;
            backend.finish_reason = truncated ? Finish::kLength : Finish::kStop;
            const std::string raw = reasoning + tail;
            if (bytewise)
              for (char byte : raw)
                backend.pieces.emplace_back(1, byte);
            else
              backend.pieces = {raw};
            gufo::server::HttpResponse response;
            if (responses) {
              auto flat = *body["tools"].items()[0].find("function");
              flat["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(flat));
              gufo::server::ChatRequest chat;
              chat.reasoning.enabled = true;
              Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                     "reasoning marker fixture has valid Responses controls");
              response = gufo::server::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 4096, {}, stream);
            } else {
              response =
                  gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
            }
            Expect(response.status == 200, "reasoning marker fixture succeeds");
            std::vector<Value> events;
            if (stream)
              response.streaming_body([&](std::string_view chunk) {
                const auto pos = chunk.find("data: ");
                if (pos != std::string_view::npos &&
                    !chunk.substr(pos + 6).starts_with("[DONE]"))
                  events.push_back(gufo::json::parse(chunk.substr(pos + 6)));
                return true;
              });
            else
              events.push_back(gufo::json::parse(response.body));
            std::string content, thought, emitted_arguments;
            std::string streamed_content, streamed_thought;
            std::size_t calls = 0;
            bool terminal = false;
            for (const auto& event : events) {
              if (responses) {
                if (event.member_str("type") == "response.output_text.delta")
                  streamed_content += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  streamed_thought += event.member_str("delta");
                // Terminal Responses items are authoritative in both modes.
                const auto* result = stream ? event.find("response") : &event;
                if (result && result->member_str("status") ==
                                  (truncated ? "incomplete" : "completed")) {
                  terminal = true;
                  for (const auto& item : result->find("output")->items()) {
                    if (item.member_str("type") == "function_call") {
                      ++calls;
                      emitted_arguments = item.member_str("arguments");
                    } else if (item.member_str("type") == "reasoning") {
                      for (const auto& part : item.find("summary")->items())
                        thought += part.member_str("text");
                    } else if (item.member_str("type") == "message") {
                      for (const auto& part : item.find("content")->items())
                        content += part.member_str("text");
                    }
                  }
                }
              } else if (const auto* choices = event.find("choices")) {
                for (const auto& choice : choices->items()) {
                  if (!choice.member_str("finish_reason").empty()) {
                    terminal = true;
                    Expect(choice.member_str("finish_reason") ==
                               (truncated ? "length" : "tool_calls"),
                           "reasoning limits retain the correct finish reason");
                  }
                  const auto* message =
                      choice.find(stream ? "delta" : "message");
                  if (!message)
                    continue;
                  thought += message->member_str("reasoning_content");
                  content += message->member_str("content");
                  if (const auto* tools = message->find("tool_calls"))
                    for (const auto& tool : tools->items()) {
                      calls += !stream || !tool.member_str("id").empty();
                      emitted_arguments +=
                          tool.find("function")->member_str("arguments");
                    }
                }
              }
            }
            Expect(terminal, "reasoning marker fixture has a terminal result");
            Expect(
                thought == expected_reasoning,
                "literal tool openers cannot terminate constrained reasoning");
            Expect(
                content == expected_content,
                "reasoning text and closing think tags never leak as content");
            Expect(truncated
                       ? calls == 0 && emitted_arguments.empty()
                       : calls == 1 && emitted_arguments == arguments.dump(),
                   "the edit preserves exact file data without protocol "
                   "pollution");
            if (responses && stream)
              Expect(
                  streamed_content == expected_content &&
                      streamed_thought == expected_reasoning,
                  "Responses deltas agree with the buffered phase boundaries");
          }
}

TEST_CASE("TestToolMarkersWhenToolsDisabled") {
  using gufo::json::Value;
  const std::string thought =
      "Quoted <tool_call> and <｜DSML｜ calls> are reasoning data.";
  const std::string answer =
      "Literal <tool_call><function=f></function></tool_call> end.";
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool declared : {false, true})
        for (const int phase : {0, 1, 2}) {
          auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"Explain syntax"}],
            "tool_choice":"none"})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = phase != 0;
          if (declared)
            body["tools"] =
                gufo::json::parse(R"([{"type":"function","function":{
              "name":"f","parameters":{"type":"object","properties":{},"additionalProperties":false}}}])");
          const bool incomplete = phase == 2;
          const auto expected_thought = phase ? thought : std::string{};
          const auto expected_answer = incomplete ? std::string{} : answer;
          const auto raw = expected_thought + (phase == 1 ? "</think>" : "") +
                           expected_answer;
          FakeBackend backend;
          backend.finish_reason =
              incomplete
                  ? gufo::server::TextGenerationBackend::FinishReason::kLength
                  : gufo::server::TextGenerationBackend::FinishReason::kStop;
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          gufo::server::HttpResponse response;
          if (responses) {
            if (declared) {
              auto tool = *body["tools"].items()[0].find("function");
              tool["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(tool));
            }
            gufo::server::ChatRequest chat;
            chat.reasoning.enabled = phase != 0;
            Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                   "disabled tools have valid Responses controls");
            response = gufo::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 4096, {}, stream);
          } else
            response =
                gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          std::string text, reasoning;
          const auto inspect = [&](const Value& event) {
            if (responses) {
              if (stream) {
                if (event.member_str("type") == "response.output_text.delta")
                  text += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  reasoning += event.member_str("delta");
              } else
                for (const auto& item : event.find("output")->items()) {
                  Expect(item.member_str("type") != "function_call",
                         "disabled tools never become API calls");
                  for (const auto* field : {"content", "summary"})
                    if (const auto* parts = item.find(field))
                      for (const auto& part : parts->items())
                        (std::string_view(field) == "content" ? text
                                                              : reasoning) +=
                            part.member_str("text");
                }
            } else
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                Expect(!message->contains("tool_calls"),
                       "disabled tools never become API calls");
                text += message->member_str("content");
                reasoning += message->member_str("reasoning_content");
              }
          };
          Expect(response.status == 200,
                 "disabled tool marker request succeeds");
          if (stream)
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(gufo::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          else
            inspect(gufo::json::parse(response.body));
          Expect(text == expected_answer && reasoning == expected_thought,
                 "disabled tool markers preserve content and reasoning phases");
        }
}

TEST_CASE("TestNativeToolTransports") {
  const auto& literal = NativeTransportsLiteral();
  const auto args = NativeTransportsArguments();
  for (const auto& call :
       {"<tool_call>\n<function=f>\n<parameter=text>\n" + literal +
            "\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>{\"name\":\"f\",\"arguments\":" + args.dump() +
            "}</tool_call>"}) {
    CheckNativeToolTransport(call, std::nullopt);
    CheckNativeToolTruncations(call, std::nullopt);
  }
}

TEST_CASE("TestJsonToolStringOwnership") {
  using gufo::json::Value;
  using Constraint = gufo::sampling::JsonConstraint;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const auto schema = gufo::json::parse(R"({
    "type":"object","properties":{"content":{"type":"string","pattern":".*"}},
    "required":["content"],"additionalProperties":false
  })");
  // Native runners keep raw text for a pattern, as llama.cpp; the JSON
  // envelope below is the syntax of runners without a native format.
  Expect(Constraint::ToolParameters(schema, false,
                                    Constraint::ToolFormat::kQwen) != nullptr,
         "string patterns keep native tool framing");
  const auto grammar = Constraint::WithTools(
      nullptr, {{"write", Constraint::Compile(schema, false)}}, false, true);
  auto request = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"write"}],
    "tools":[]
  })");
  auto tool = Value::object();
  tool["type"] = "function";
  tool["function"]["name"] = "write";
  tool["function"]["parameters"] = schema;
  request["tools"].push_back(std::move(tool));
  // Complete @aarononeal's write example from #383 as JSON string data.
  std::string literal =
      "<tool_call>\n<function=write>\n<parameter=content>\nAAAA\n"
      "</parameter>\n</function>\n</tool_call>";
  std::erase(literal, '\n');
  for (const auto* prefix : {"", "quoted \"text\" and \\ "}) {
    Value arguments = Value::object();
    arguments["content"] = std::string(prefix) + literal;
    const std::string complete =
        "<tool_call>{\"name\":\"write\",\"arguments\":" + arguments.dump() +
        "}</tool_call>";
    const auto truncated =
        complete.substr(0, complete.find(literal) + literal.size());
    for (const bool partial : {false, true}) {
      const auto& raw = partial ? truncated : complete;
      auto state = grammar->Start();
      for (const unsigned char byte : raw)
        state = grammar->Advance(state, byte);
      Expect(!state.empty() && grammar->Complete(state) == !partial,
             "literal XML is an admitted JSON call or an unfinished prefix");
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        for (const bool stream : {false, true}) {
          auto body = request;
          body["stream"] = stream;
          FakeBackend backend;
          backend.finish_reason = finish;
          if (finish == Finish::kStopSequence)
            backend.stop_sequence = "STOP";
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200,
                 "JSON tool ownership request succeeds");
          std::vector<Value> calls;
          std::string content;
          const auto inspect = [&](const Value& event) {
            if (const auto* choices = event.find("choices"))
              for (const auto& choice : choices->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                content += message->member_str("content");
                if (const auto* found = message->find("tool_calls"))
                  AppendToolDeltas(calls, *found, stream);
              }
          };
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(gufo::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          } else {
            inspect(gufo::json::parse(response.body));
          }
          if (partial && !calls.empty())
            std::cerr << "Truncated JSON produced: " << calls.front().dump()
                      << '\n';
          Expect(calls.size() == (partial ? 0 : 1),
                 "an unfinished JSON string cannot invoke its literal XML");
          Expect(content.empty(), "JSON tool framing stays out of content");
          if (!partial)
            Expect(calls.front().find("function")->member_str("arguments") ==
                       arguments.dump(),
                   "a complete JSON call preserves its literal XML argument");
        }
      }
    }
    for (const int rejected_shape : {0, 1, 2}) {
      auto rejected = Value::object();
      rejected["name"] = rejected_shape == 0 ? "undeclared" : "write";
      rejected["arguments"] = arguments;
      if (rejected_shape == 1)
        rejected["name"] = "";
      if (rejected_shape == 2) {
        rejected["arguments"] = Value::array();
        rejected["arguments"].push_back(std::string(prefix) + literal);
      }
      FakeBackend backend;
      backend.pieces = {"<tool_call>" + rejected.dump() + "</tool_call>" +
                        complete};
      const auto response =
          gufo::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(response.status == 200,
             "rejected JSON calls permit later recovery");
      const auto output = gufo::json::parse(response.body);
      const auto* calls =
          output.find("choices")->items()[0].find("message")->find(
              "tool_calls");
      Expect(
          calls && calls->size() == 1 &&
              calls->items()[0].find("function")->member_str("arguments") ==
                  arguments.dump(),
          "rejected JSON envelopes cannot invoke quoted XML during recovery");
    }
  }
}

TEST_CASE("TestNativeToolDialectSelection") {
  const auto qwen_call = [](std::string_view path) {
    return "<tool_call>\n<function=read>\n<parameter=path>\n" +
           std::string(path) + "\n</parameter>\n</function>\n</tool_call>";
  };
  // A foreign dialect's text, which a Qwen request shows as it is.
  const auto foreign_call = [](std::string_view path) {
    return "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
           "<｜DSML｜ parameter name=\"path\" string=\"true\">" +
           std::string(path) +
           "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
           "</｜DSML｜ calls>";
  };
  CheckNativeToolDialectSelection(Dialect::kQwen, qwen_call("fixture.xml"),
                                  "<｜DSML｜ calls>",
                                  foreign_call("example.xml"));
}

TEST_CASE("TestNativeToolTextOutsideEnvelopes") {
  using Format = Dialect;
  const std::string suffix = "\nNo edits are requested.";
  CheckToolTextOutsideEnvelopes(
      {
          {Format::kQwen,
           "<tool_call>\n<function=read>\n<parameter=path>\nfixture.txt\n"
           "</parameter>\n</function>\n</tool_call>" +
               suffix,
           suffix,
           {"fixture.txt"}},
          {Format::kJson,
           R"(<tool_call>{"name":"read","arguments":{"path":"fixture.txt"}}</tool_call>)" +
               suffix,
           suffix,
           {"fixture.txt"}},
      },
      {});
}

TEST_CASE("TestNativeReferencedArgumentTypes") {
  using gufo::json::Value;
  const auto arguments = gufo::json::parse(
      R"({"n":42,"b":true,"a":[1],"o":{"x":2},"s":"42","z":null})");
  const auto schema = gufo::json::parse(R"({
    "type":"object","properties":{
      "n":{"$ref":"#/$defs/number~1type~0"},
      "b":{"$ref":"#/$defs/boolean"},"a":{"$ref":"#/$defs/array"},
      "o":{"$ref":"#/$defs/object"},"s":{"$ref":"#/$defs/string"},
      "z":{"$ref":"#/$defs/null"}},
    "required":["n","b","a","o","s","z"],"additionalProperties":false,
    "$defs":{"number/type~":{"type":"integer"},"boolean":{"type":"boolean"},
      "array":{"type":"array","items":{"type":"integer"}},
      "object":{"type":"object","properties":{"x":{"type":"integer"}},
                "required":["x"],"additionalProperties":false},
      "string":{"type":"string"},"null":{"type":"null"}}})");
  for (const bool root_reference : {false, true})
    for (const bool responses : {false, true}) {
      auto parameters = schema;
      if (root_reference) {
        parameters = Value::object();
        parameters["$ref"] = "#/$defs/Arguments";
        parameters["$defs"] = *schema.find("$defs");
        auto object = Value::object();
        for (const auto& [key, value] : schema.members())
          if (key != "$defs")
            object[key] = value;
        parameters["$defs"]["Arguments"] = std::move(object);
      }
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "tools":[{"type":"function","function":{"name":"f","strict":true}}],
        "tool_choice":"required"})");
      auto tool = body["tools"].items()[0];
      tool["function"]["parameters"] = parameters;
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(tool));
      FakeBackend backend;
      std::string call = "<tool_call>\n<function=f>\n";
      for (const auto& [name, value] : arguments.members())
        call += "<parameter=" + name + ">\n" +
                (value.is_string() ? value.str() : value.dump()) +
                "\n</parameter>\n";
      backend.pieces = {call + "</function>\n</tool_call>"};
      gufo::server::HttpResponse response;
      if (responses) {
        gufo::server::ChatRequest chat;
        Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
               "referenced Responses tool schema is accepted");
        response = gufo::server::CreateOpenAiResponse(
            Request(body.dump()), backend, chat, 256, {}, false);
      } else {
        response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      }
      Expect(response.status == 200, "referenced native tool succeeds");
      const auto output = gufo::json::parse(response.body);
      const auto encoded =
          responses
              ? output.find("output")->items().back().member_str("arguments")
              : output.find("choices")
                    ->items()[0]
                    .find("message")
                    ->find("tool_calls")
                    ->items()[0]
                    .find("function")
                    ->member_str("arguments");
      Expect(encoded == arguments.dump(),
             "native argument types follow property and root references");
    }
}

// Schemas that used to force a JSON envelope now stay native (#438). Their raw
// values are typed as llama.cpp's qwen3-coder parser types them: a schema that
// admits other JSON types tries them first, an exact string stays text.
TEST_CASE("TestNativeArgumentTypingMatrix") {
  struct Case {
    const char* schema;
    const char* raw;
    const char* expected;
  };
  const std::vector<Case> cases{
      {R"({"type":"string","pattern":"^[0-9]+$"})", "42", R"("42")"},
      {R"({"type":"string","format":"uri"})", "https://a.b",
       R"("https://a.b")"},
      {R"({"type":"string","default":"x","examples":["y"]})", "true",
       R"("true")"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "42", "42"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "forty",
       R"("forty")"},
      {R"({"allOf":[{"type":"string"},{"minLength":1}]})", "42", R"("42")"},
      {R"({"allOf":[{"type":"integer"},{"minimum":1}]})", "42", "42"},
      {R"({"const":"42"})", "42", R"("42")"},
      {R"({"enum":["true","false"]})", "true", R"("true")"},
      {R"({"enum":["null","42"]})", "null", R"("null")"},
      {R"({"anyOf":[{"const":"42"},{"type":"null"}]})", "42", R"("42")"},
      {R"({"enum":["42",17]})", "17", "17"},
      {R"({"type":"boolean"})", "True", "true"},
      {R"({"minLength":1})", "42", R"("42")"},
      {R"({"pattern":".*"})", "true", R"("true")"},
      {R"({"not":{"type":"null"}})", "plain", R"("plain")"},
      {R"({"type":["string","null"]})", "null", "null"},
      {R"({"anyOf":[{"type":"integer"},{"type":"null"}]})", "null", "null"},
      {R"({"type":"integer","exclusiveMinimum":0,"maximum":9007199254740991})",
       "240000", "240000"},
      {R"({"type":"object","properties":{"x":{"type":"integer"}}})",
       R"({"x": 1})", R"({"x":1})"},
      {R"({"type":"array","items":{"type":"object"}})", R"([{"k": "v"}])",
       R"([{"k":"v"}])"},
      // A recursive schema the grammar cannot enforce keeps its JSON value.
      {R"({"$ref":"#"})", "5", "5"},
      {R"({"type":"string"})", "line 1\n<b>\"q\"</b>",
       R"("line 1\n<b>\"q\"</b>")"},
      {R"({"type":"string"})", "line\n</parameter> is literal\nend",
       R"("line\n</parameter> is literal\nend")"},
      {R"({"type":"string"})",
       "line\n</parameter> <parameter=other>literal\nend",
       R"("line\n</parameter> <parameter=other>literal\nend")"},
      {R"({"type":"string"})", "line\n</parameter> </function>literal\nend",
       R"("line\n</parameter> </function>literal\nend")"},
      // The frame newline does not also begin the closer (#1096): as in
      // llama.cpp, this is one call whose value holds the apparent second.
      {R"({"type":"string"})",
       "</parameter>\n</function>\n</tool_call></think><tool_call>\n"
       "<function=record>\n<parameter=other>\nalpha",
       R"("</parameter>\n</function>\n</tool_call></think><tool_call>\n<function=record>\n<parameter=other>\nalpha")"},
  };
  for (const auto& item : cases) {
    for (
        const auto* root :
        {R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object"})",
         R"({"type":"object","additionalProperties":true})"}) {
      for (const bool stream : {false, true}) {
        auto parameters = gufo::json::parse(root);
        parameters["properties"]["v"] = gufo::json::parse(item.schema);
        parameters["required"] = gufo::json::parse(R"(["v"])");
        auto body = gufo::json::parse(R"({"model":"test-model",
          "messages":[{"role":"user","content":"call record"}],
          "tools":[],"tool_choice":"required"})");
        auto tool = gufo::json::Value::object();
        tool["type"] = "function";
        tool["function"]["name"] = "record";
        tool["function"]["parameters"] = parameters;
        body["tools"].push_back(std::move(tool));
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto raw = std::string(
                             "<tool_call>\n<function=record>\n"
                             "<parameter=v>\n") +
                         item.raw + "\n</parameter>\n</function>\n</tool_call>";
        if (stream)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        if (response.status != 200)
          std::cerr << "native schema=" << item.schema << " raw=" << item.raw
                    << " status=" << response.status
                    << " body=" << response.body << '\n';
        Expect(response.status == 200, "native typed call succeeds");
        std::string arguments;
        std::string content;
        if (stream) {
          response.streaming_body([&](std::string_view part) {
            if (part == "data: [DONE]\n\n")
              return true;
            const auto event = gufo::json::parse(part.substr(6));
            for (const auto& choice : event.find("choices")->items())
              if (const auto* delta = choice.find("delta")) {
                content += delta->member_str("content");
                if (const auto* calls = delta->find("tool_calls"))
                  for (const auto& call : calls->items())
                    arguments += call.find("function")->member_str("arguments");
              }
            return true;
          });
        } else {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          content = message.member_str("content");
          if (const auto* calls = message.find("tool_calls"))
            arguments =
                calls->items()[0].find("function")->member_str("arguments");
        }
        const auto expected = std::string(R"({"v":)") + item.expected + "}";
        if (arguments.empty() || gufo::json::parse(arguments).dump() !=
                                     gufo::json::parse(expected).dump())
          std::cerr << "typing schema=" << item.schema << " raw=" << item.raw
                    << " stream=" << stream << " got=" << arguments << '\n';
        Expect(!arguments.empty() && gufo::json::parse(arguments).dump() ==
                                         gufo::json::parse(expected).dump(),
               "native arguments are typed as llama.cpp types them");
        Expect(content.empty(), "a native call leaves no visible framing");
      }
    }
  }
  // Parseable JSON and Python-literal recovery must both respect a known
  // argument type. A malformed call must not invoke a tool with another type.
  for (const auto& [type, raw] :
       std::vector<std::pair<std::string, std::string>>{{"integer", "true"},
                                                        {"integer", "True"},
                                                        {"boolean", "1"},
                                                        {"array", "{}"},
                                                        {"object", "null"}}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record",
        "parameters":{"type":"object","properties":{"v":{"type":"integer"}},
        "required":["v"],"additionalProperties":false}}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"]["properties"]["v"]["type"] = type;
    body["tools"] = gufo::json::Value::array();
    body["tools"].push_back(std::move(tool));
    FakeBackend backend;
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {"<tool_call>\n<function=record>\n<parameter=v>\n" + raw +
                      "\n</parameter>\n</function>\n</tool_call>"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "invalid native output is handled safely");
    const auto output = gufo::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    Expect(!message.find("tool_calls"),
           "a value with the wrong declared type is not invoked");
  }
  // A declared name with surrounding spaces remains exact. llama.cpp's
  // JSON mapper trims it despite matching the exact key in its PEG grammar.
  for (const bool stream : {false, true}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record","strict":true,
        "parameters":{"type":"object","properties":{" value ":{"type":"string"}},
        "required":[" value "],"additionalProperties":false}}}],
      "tool_choice":"required"})");
    body["stream"] = stream;
    FakeBackend backend;
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {
        "<tool_call>\n<function=record>\n<parameter= value >\nx\n</parameter>\n"
        "</function>\n</tool_call>"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "spaced parameter call succeeds");
    std::string arguments;
    if (stream) {
      response.streaming_body([&](std::string_view part) {
        if (part == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(part.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            if (const auto* calls = delta->find("tool_calls"))
              for (const auto& call : calls->items())
                arguments += call.find("function")->member_str("arguments");
        return true;
      });
    } else {
      const auto output = gufo::json::parse(response.body);
      arguments = output.find("choices")
                      ->items()[0]
                      .find("message")
                      ->find("tool_calls")
                      ->items()[0]
                      .find("function")
                      ->member_str("arguments");
    }
    Expect(arguments == R"({" value ":"x"})",
           "a declared spaced name keeps its exact spelling");
  }
}

TEST_CASE("TestNativeUnionToolTypes") {
  // Non-strict unions stay in Qwen's native syntax (#383). The parser tries
  // their typed alternatives first, as llama.cpp's qwen3-coder parser does,
  // while plain strings keep quotes and literal JSON text.
  auto body = gufo::json::parse(R"({"model":"test-model",
    "messages":[{"role":"user","content":"call record"}],
    "tools":[{"type":"function","function":{"name":"record","parameters":{
      "type":"object","properties":{
        "content":{"type":"string"},
        "provider":{"anyOf":[{"type":"string","const":"brave"},
                             {"type":"string","const":"exa"}]},
        "args":{"anyOf":[{"type":"string"},
                         {"type":"object","additionalProperties":true}]},
        "label":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "note":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
      "required":["content"]}}}],
    "tool_choice":"auto"})");
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=record>\n"
      "<parameter=content>\n#include \"a.h\"\n42\n</parameter>\n"
      "<parameter=provider>\nexa\n</parameter>\n"
      "<parameter=args>\n{\"key\": 1}\n</parameter>\n"
      "<parameter=label>\nnull\n</parameter>\n"
      "<parameter=note>\nplain text\n</parameter>\n"
      "<parameter=limit>\n3\n</parameter>\n"
      "</function>\n</tool_call>"};
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "native union call succeeds");
  const auto output = gufo::json::parse(response.body);
  const auto arguments = gufo::json::parse(output.find("choices")
                                               ->items()[0]
                                               .find("message")
                                               ->find("tool_calls")
                                               ->items()[0]
                                               .find("function")
                                               ->member_str("arguments"));
  Expect(arguments.dump() ==
             gufo::json::parse(R"({"content":"#include \"a.h\"\n42",
               "provider":"exa","args":{"key":1},"label":null,
               "note":"plain text","limit":3})")
                 .dump(),
         "native union arguments try typed alternatives before text");
}

TEST_CASE("TestWildcardToolTypes") {
  const auto arguments = WildcardArguments();
  const auto grammar = WildcardGrammar(Dialect::kQwen);
  // Qwen tags carry no type flag, so as in llama.cpp only declared
  // parameters are generated.
  const auto expected = gufo::json::parse(R"({"value":"alpha"})");
  std::string extras;
  for (const auto& [name, value] : arguments.members())
    if (name != "value")
      extras += "<parameter=" + name + ">\n" +
                (value.is_string() ? value.str() : value.dump()) +
                "\n</parameter>\n";
  const std::string head =
      "<tool_call>\n<function=record>\n<parameter=value>\nalpha\n"
      "</parameter>\n";
  const std::string tail = "</function>\n</tool_call>";
  auto rejected = grammar->Start();
  for (unsigned char byte : head + extras + tail)
    rejected = grammar->Advance(rejected, byte);
  Expect(rejected.empty() || !grammar->Complete(rejected),
         "undeclared Qwen wildcards are not generated");
  CheckWildcardCall(Dialect::kQwen, grammar, head + tail, expected);
}

TEST_CASE("TestToolMetadataAndFraming") {
  using gufo::json::Value;
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}],
    "tool_choice":{"type":"function","name":"f"},
    "parallel_tool_calls":null})");
  for (const bool stream : {false, true}) {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts nullable parallel_tool_calls");
    Expect(chat.forced_tool_name == "f" && !chat.parallel_tool_calls,
           "named tools retain their identity and single-call semantics");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>\n<function=f>\n<parameter=text>\r\nliteral\r\r\n"
        "</parameter>\n</function>\n</tool_call>"};
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    const auto inspect = [&](const Value& result) {
      const auto* choice = result.find("tool_choice");
      Expect(choice && choice->member_str("type") == "function" &&
                 choice->member_str("name") == "f",
             "Responses echoes named function choices, including lifecycle "
             "events");
      if (result.member_str("status") == "completed") {
        const auto arguments = gufo::json::parse(
            result.find("output")->items().back().member_str("arguments"));
        Expect(arguments.member_str("text") == "literal\r",
               "CRLF framing retains a literal trailing carriage return");
      }
    };
    if (stream)
      response.streaming_body([&](std::string_view chunk) {
        const auto event =
            gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
        if (const auto* result = event.find("response"))
          inspect(*result);
        return true;
      });
    else
      inspect(gufo::json::parse(response.body));
  }
  body["tool_choice"] = "auto";
  gufo::server::ChatRequest chat;
  Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat) &&
             chat.parallel_tool_calls && chat.forced_tool_name.empty(),
         "null Responses parallel control retains default");
  chat.forced_tool_name = "f";
  Expect(!gufo::server::ParseOpenAiResponseControls(
             gufo::json::parse(R"({"tool_choice":"none"})"), &chat) &&
             chat.forced_tool_name.empty() &&
             chat.tool_choice == gufo::server::ChatRequest::ToolChoice::kNone,
         "an explicit choice clears inherited named-tool metadata");
  FakeBackend backend;
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             400,
         "Chat Completions parallel control still requires a boolean");
}

}  // namespace
