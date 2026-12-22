#include "tests/serving/api/openai_chat_test_support.hpp"
#include "tests/support/doctest.hpp"

/// A bracket-dense line, in units that never split across pieces.
std::string AngleUnits(std::size_t units) {
  std::string text;
  text.reserve(units * 3);
  for (std::size_t i = 0; i < units; ++i)
    text += "<a>";
  return text;
}

/// Bracket-dense content is ordinary text: every '<' in it is one probe for the
/// parser, and a held or dropped run shows up as text that lost its brackets.
///
/// This is the deterministic form of the live case. Asked to repeat such a
/// line, a model runs away into a repetition loop and never stops, so the live
/// case reports a model runaway rather than a framing failure.
TEST_CASE("TestBracketDenseContent") {
  constexpr std::size_t kUnits = 2000;
  constexpr std::size_t kUnitsPerPiece = 30;
  const std::string dense = AngleUnits(kUnits);
  // The tail is what the framing rules act on: a pipe-shaped spelling the
  // vocabulary does not own is prose, whether it is complete or still arriving.
  const std::vector<std::string> tails{"", "<|not_a_vocab|>",
                                       "<|not_a_vocab_entry"};
  for (const std::string& tail : tails) {
    FakeBackend backend;
    for (std::size_t offset = 0; offset < dense.size();
         offset += kUnitsPerPiece * 3)
      backend.pieces.push_back(dense.substr(offset, kUnitsPerPiece * 3));
    if (!tail.empty())
      backend.pieces.push_back(tail);

    auto body = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"echo it"}],)"
        R"("reasoning_effort":"none"})");
    const auto buffered =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto parsed = gufo::json::parse(buffered.body);
    const auto* message = parsed.find("choices")->items()[0].find("message");
    Expect(message->member_str("content") == dense + tail,
           "bracket-dense prose and its tail survive verbatim");

    body["stream"] = true;
    const auto streamed =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    streamed.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      const auto event = gufo::json::parse(chunk.substr(6));
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          content += delta->member_str("content");
      }
      return true;
    });
    Expect(content == dense + tail,
           "the streaming path retains bracket-dense prose and its tail");
  }
}

struct ToolBoundaryOutput {
  std::string content, reasoning, finish;
  std::vector<std::string> arguments, names;
  bool failed{false};
};

// Exercise public serializers with independent fixtures. Validate event
// ownership too: a delta cannot precede its header or follow its block's close.
// A provider dialect request: its identity, tools and reasoning markup.
struct DialectRequest {
  std::string id;
  std::string tool_choice{"auto"};
  std::string tools;
  gufo::ext::ReasoningMarkup reasoning{"<think>", "</think>"};
  // Responses and Messages only: parse without the tool grammar's framing.
  bool unconstrained{false};
};

ToolBoundaryOutput ToolBoundaryRequest(
    const std::vector<std::string>& pieces, Dialect format, int api,
    bool stream,
    FakeBackend::InitialOutputState initial =
        FakeBackend::InitialOutputState::kContent,
    FakeBackend::FinishReason finish = FakeBackend::FinishReason::kStop,
    const DialectRequest* dialect = nullptr) {
  using gufo::json::Value;
  FakeBackend backend;
  backend.pieces = pieces;
  backend.Use(format);
  backend.initial_output_state_override = initial;
  backend.finish_reason = finish;
  backend.stop_sequence = "HALT";
  if (dialect) {
    backend.tool_dialect = dialect->id;
    backend.reasoning = dialect->reasoning;
  }
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"test framing"}],
    "tool_choice":"auto","tools":[
      {"type":"function","function":{"name":"record","parameters":{
        "type":"object","properties":{"text":{"type":"string"},
          "data":{"type":"object"}},"additionalProperties":false}}},
      {"type":"function","function":{"name":"noop","parameters":{
        "type":"object","properties":{},"additionalProperties":false}}}
    ]})");
  body["stream"] = stream;
  body["reasoning_effort"] =
      initial == FakeBackend::InitialOutputState::kContent ? "none" : "low";
  if (dialect) {
    body["tool_choice"] = dialect->tool_choice;
    if (!dialect->tools.empty())
      body["tools"] = gufo::json::parse(dialect->tools);
  }
  gufo::server::HttpResponse response;
  if (api == 0)
    response = gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  else {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "tag boundary controls parse");
    if (dialect && dialect->unconstrained)
      chat.constrained_tools = false;
    response = api == 1 ? gufo::server::CreateOpenAiResponse(
                              Request("{}"), backend, chat, 4096, {}, stream)
                        : gufo::server::CreateAnthropicMessage(
                              Request("{}"), backend, chat, 4096, {}, stream);
  }
  Expect(response.status == 200, "tag boundary request is accepted");
  ToolBoundaryOutput out;
  std::vector<Value> chat_calls;
  std::map<std::size_t, bool> open;
  std::map<std::size_t, std::size_t> tools;
  bool terminal = false;
  const auto header = [&](std::size_t index, const Value& item) {
    Expect(!tools.contains(index), "tool header occurs once");
    Expect(!item.member_str("call_id", item.member_str("id")).empty(),
           "tool header has an ID");
    tools[index] = out.arguments.size();
    out.arguments.emplace_back();
    out.names.push_back(item.member_str("name"));
  };
  const auto item = [&](const Value& value) {
    const auto type = value.member_str("type");
    if (type == "function_call" || type == "tool_use") {
      out.names.push_back(value.member_str("name"));
      out.arguments.push_back(type == "function_call"
                                  ? value.member_str("arguments")
                                  : value.find("input")->dump());
    } else if (type == "thinking")
      out.reasoning += value.member_str("thinking");
    else if (type == "text")
      out.content += value.member_str("text");
    else
      for (const auto* key : {"summary", "content"})
        if (const auto* parts = value.find(key))
          for (const auto& part : parts->items())
            (std::string_view(key) == "summary" ? out.reasoning
                                                : out.content) +=
                part.member_str("text");
  };
  const auto collect = [&](const Value& event) {
    const auto type = event.member_str("type");
    const auto* error = event.find("error");
    if ((error && !error->is_null()) || type == "response.failed") {
      out.failed = true;
      return;
    }
    if (api == 0) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        out.content += message->member_str("content");
        out.reasoning += message->member_str("reasoning_content");
        if (const auto* calls = message->find("tool_calls")) {
          Expect(!terminal, "tool deltas precede the terminal event");
          AppendToolDeltas(chat_calls, *calls, stream);
        }
        if (!choice.member_str("finish_reason").empty()) {
          Expect(!terminal, "one terminal choice");
          terminal = true;
          out.finish = choice.member_str("finish_reason");
        }
      }
    } else if (!stream) {
      for (const auto& value :
           event.find(api == 1 ? "output" : "content")->items())
        item(value);
      out.finish = event.member_str(api == 1 ? "status" : "stop_reason");
      terminal = true;
    } else {
      const auto index = event.member_size(api == 1 ? "output_index" : "index");
      if (type == "response.output_item.added" ||
          type == "content_block_start") {
        if (terminal || open.contains(index)) {
          std::cerr << "duplicate block api=" << api
                    << " event=" << event.dump() << "\nraw=";
          for (const auto& piece : pieces)
            std::cerr << piece;
          std::cerr << '\n';
        }
        Expect(!terminal && !open.contains(index),
               "each output block starts exactly once");
        open[index] = true;
        const auto& value = *event.find(api == 1 ? "item" : "content_block");
        if (value.member_str("type") == "function_call" ||
            value.member_str("type") == "tool_use")
          header(index, value);
      } else if (type == "response.output_item.done" ||
                 type == "content_block_stop") {
        Expect(open.contains(index) && open[index],
               "each output block closes exactly once");
        if (api == 1 && tools.contains(index))
          Expect(event.find("item")->member_str("arguments") ==
                     out.arguments[tools.at(index)],
                 "done tool item equals its accumulated deltas");
        open[index] = false;
      } else if (type == "response.function_call_arguments.delta" ||
                 type == "content_block_delta") {
        Expect(!terminal && open.contains(index) && open[index],
               "deltas belong to an open block");
        const auto* delta = event.find("delta");
        if (api == 1 || delta->member_str("type") == "input_json_delta") {
          Expect(tools.contains(index), "arguments follow their tool header");
          out.arguments[tools.at(index)] +=
              api == 1 ? event.member_str("delta")
                       : delta->member_str("partial_json");
        } else if (delta->member_str("type") == "thinking_delta")
          out.reasoning += delta->member_str("thinking");
        else if (delta->member_str("type") == "text_delta")
          out.content += delta->member_str("text");
      } else if (type == "response.function_call_arguments.done") {
        Expect(
            open.contains(index) && open[index] && tools.contains(index) &&
                event.member_str("arguments") == out.arguments[tools.at(index)],
            "argument done event matches its live tool");
      } else if (type == "response.output_text.delta")
        out.content += event.member_str("delta");
      else if (type == "response.reasoning_summary_text.delta")
        out.reasoning += event.member_str("delta");
      else if (type == "response.completed" || type == "response.incomplete" ||
               type == "message_delta") {
        Expect(!terminal, "one terminal event");
        terminal = true;
        for (const auto& [_, active] : open)
          Expect(!active, "all blocks close before the terminal event");
        out.finish = api == 1 ? event.find("response")->member_str("status")
                              : event.find("delta")->member_str("stop_reason");
      }
    }
  };
  if (stream)
    response.streaming_body([&](std::string_view chunk) {
      if (chunk != "data: [DONE]\n\n")
        collect(gufo::json::parse(chunk.substr(chunk.find("data: ") + 6)));
      return true;
    });
  else
    collect(gufo::json::parse(response.body));
  for (const auto& call : chat_calls) {
    Expect(!call.member_str("id").empty(), "Chat tools have stable identities");
    out.names.push_back(call.find("function")->member_str("name"));
    out.arguments.push_back(call.find("function")->member_str("arguments"));
  }
  Expect(terminal || out.failed, "stream terminates or reports its error");
  return out;
}

TEST_CASE("TestToolTagBoundaries") {
  using Format = Dialect;
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const auto bytewise = [](const std::string& raw) {
    std::vector<std::string> pieces;
    for (const char byte : raw)
      pieces.emplace_back(1, byte);
    return pieces;
  };
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    for (const auto initial : {Initial::kReasoning, Initial::kAuto})
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        const std::string phase = "<think>Check.</think>\n";
        for (const int api : {0, 1, 2})
          for (std::size_t cut = 0; cut <= phase.size(); ++cut) {
            const auto raw = phase.substr(0, cut);
            const auto buffered =
                ToolBoundaryRequest({raw}, format, api, false, initial, finish);
            const auto streamed = ToolBoundaryRequest(
                bytewise(raw), format, api, true, initial, finish);
            Expect(
                !streamed.failed && !buffered.failed &&
                    streamed.arguments.empty() &&
                    streamed.content == buffered.content &&
                    streamed.reasoning == buffered.reasoning &&
                    streamed.reasoning.find("<think>") == std::string::npos &&
                    streamed.reasoning.find("</think>") == std::string::npos,
                "interruption within a thinking tag preserves the admitted "
                "phase without opening a tool");
          }
      }
    for (const std::string frame : {"\n", "\r\n"}) {
      if (!qwen && frame == "\r\n")
        continue;
      const std::string opening =
          qwen ? "<tool_call>\n<function=record>\n<parameter=text>" + frame
               : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
                 "<｜DSML｜ parameter name=\"text\" string=\"true\">";
      const std::string closing =
          qwen ? frame + "</parameter>" + frame + "</function>\n</tool_call>"
               : "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</"
                 "｜DSML｜ calls>";
      for (const std::string value :
           {"", "\r", "\n", " \t\r\n", "café 🍵 \"quoted\" \\",
            "literal <think></think> <tool_call></tool_call> <|im_end|>",
            "line\n</parameter> is data\n</parameter>\rX\nlast"}) {
        const auto raw = opening + value + closing;
        auto expected = gufo::json::Value::object();
        expected["text"] = value;
        for (const int api : {0, 1, 2}) {
          const auto buffered = ToolBoundaryRequest({raw}, format, api, false);
          if (buffered.failed ||
              buffered.arguments != std::vector<std::string>{expected.dump()} ||
              !buffered.content.empty() || !buffered.reasoning.empty()) {
            std::cerr << "buffered boundary api=" << api << " raw=" << raw
                      << " content=" << buffered.content
                      << " reasoning=" << buffered.reasoning << '\n';
            for (const auto& argument : buffered.arguments)
              std::cerr << "arguments=" << argument << '\n';
          }
          Expect(!buffered.failed &&
                     buffered.arguments ==
                         std::vector<std::string>{expected.dump()} &&
                     buffered.content.empty() && buffered.reasoning.empty(),
                 "buffered fixture retains the independent literal value");
          // Every two-piece split, plus a stream that splits every byte.
          for (std::size_t cut = 0; cut <= raw.size() + 1; ++cut) {
            const auto streamed = ToolBoundaryRequest(
                cut > raw.size() ? bytewise(raw)
                                 : std::vector<std::string>{raw.substr(0, cut),
                                                            raw.substr(cut)},
                format, api, true);
            if (streamed.failed || streamed.arguments != buffered.arguments)
              std::cerr << "tag split format=" << qwen << " api=" << api
                        << " cut=" << cut << " raw=" << raw << '\n';
            Expect(!streamed.failed &&
                       streamed.arguments == buffered.arguments &&
                       streamed.names == buffered.names &&
                       streamed.content.empty() && streamed.reasoning.empty(),
                   "all tag splits preserve values and hide native framing");
          }
        }
      }
      const std::string call = opening + "value" + closing;
      const std::string noop =
          qwen ? "<tool_call>\n<function=noop>\n</function>\n</tool_call>"
               : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"noop\">\n"
                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
      for (const auto initial :
           {Initial::kContent, Initial::kReasoning, Initial::kAuto})
        for (const bool implicit : {false, true}) {
          if (implicit && initial != Initial::kReasoning)
            continue;
          const auto prefix =
              initial == Initial::kContent ? std::string{}
              : implicit                   ? std::string("Check tags.\n\n")
                         : (initial == Initial::kAuto ? "<think>" : "") +
                               std::string("Check tags.</think>\n");
          const auto raw = prefix + call + "\n" + noop;
          for (const int api : {0, 1, 2}) {
            const auto buffered =
                ToolBoundaryRequest({raw}, format, api, false, initial);
            for (std::size_t cut = 0; cut <= raw.size(); ++cut) {
              const auto streamed =
                  ToolBoundaryRequest({raw.substr(0, cut), raw.substr(cut)},
                                      format, api, true, initial);
              if (streamed.failed || streamed.arguments != buffered.arguments ||
                  Trimmed(streamed.reasoning) != Trimmed(buffered.reasoning))
                std::cerr << "phase split api=" << api << " cut=" << cut
                          << " initial=" << static_cast<int>(initial)
                          << " implicit=" << implicit << " raw=" << raw
                          << "\nstreamed reasoning=" << streamed.reasoning
                          << "\nbuffered reasoning=" << buffered.reasoning
                          << '\n';
              Expect(
                  !streamed.failed && !buffered.failed &&
                      streamed.arguments == buffered.arguments &&
                      streamed.names ==
                          std::vector<std::string>{"record", "noop"} &&
                      Trimmed(streamed.reasoning) ==
                          Trimmed(buffered.reasoning) &&
                      Trimmed(streamed.reasoning) ==
                          (initial == Initial::kContent ? "" : "Check tags.") &&
                      streamed.content == buffered.content &&
                      Trimmed(streamed.content).empty(),
                  "reasoning boundaries and successive calls agree across "
                  "transports");
            }
          }
        }
      for (const int api : {0, 1, 2})
        for (const bool enabled : {false, true}) {
          const auto raw = "<think>Check tags.</think>\n" + call;
          const auto initial =
              enabled ? Initial::kReasoning : Initial::kContent;
          for (const bool stream : {false, true}) {
            const auto output = ToolBoundaryRequest(bytewise(raw), format, api,
                                                    stream, initial);
            Expect(!output.failed &&
                       Trimmed(output.reasoning) ==
                           (enabled ? "Check tags." : "") &&
                       output.content ==
                           (enabled ? "" : "<think>Check tags.</think>\n") &&
                       output.arguments ==
                           std::vector<std::string>{R"({"text":"value"})"},
                   "an opening think tag follows the admitted initial phase");
          }
        }
      // Stop/length at every byte of both calls, including their opening and
      // closing tags. A partial JSON prefix must never be repaired into a call.
      for (const auto finish : {Finish::kLength, Finish::kStopSequence})
        for (const int api : {0, 1, 2})
          for (std::size_t cut = 0; cut <= call.size(); ++cut) {
            const auto raw =
                "Check.</think>\n" + noop + "\n" + call.substr(0, cut);
            const auto buffered = ToolBoundaryRequest(
                {raw}, format, api, false, Initial::kReasoning, finish);
            const auto streamed = ToolBoundaryRequest(
                bytewise(raw), format, api, true, Initial::kReasoning, finish);
            Expect(!streamed.failed && !buffered.failed &&
                       streamed.arguments.size() >= buffered.arguments.size() &&
                       streamed.arguments.size() <=
                           buffered.arguments.size() + 1 &&
                       streamed.content == buffered.content &&
                       Trimmed(streamed.reasoning) == "Check.",
                   "interrupted tags retain preceding calls and reasoning");
            for (std::size_t i = 0; i < buffered.arguments.size(); ++i)
              Expect(streamed.arguments[i] == buffered.arguments[i],
                     "calls completed before interruption remain unchanged");
            if (streamed.arguments.size() > buffered.arguments.size()) {
              bool invalid = false;
              try {
                (void)gufo::json::parse(streamed.arguments.back());
              } catch (const std::exception&) {
                invalid = true;
              }
              Expect(invalid, "an interrupted prefix is not executable JSON");
            }
          }
    }
  }
}

TEST_CASE("TestStreamingQuotedAndMalformedTools") {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    const std::string opening =
        qwen ? "<tool_call>\n<function=record>\n"
             : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n";
    const auto parameter = [&](const std::string& value) {
      return qwen ? "<parameter=text>\n" + value + "\n</parameter>\n"
                  : "<｜DSML｜ parameter name=\"text\" string=\"true\">" +
                        value + "</｜DSML｜ parameter>\n";
    };
    const std::string closing = qwen ? "</function>\n</tool_call>"
                                     : "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const auto call = opening + parameter("value") + closing;
    for (const int api : {0, 1, 2}) {
      {
        const std::string data =
            R"({"literal":"</parameter></｜DSML｜ parameter>","phase":"<think></think>","nested":"<tool_call><function=noop>"})";
        const auto raw =
            opening +
            (qwen ? "<parameter=data>\n" + data + "\n</parameter>\n"
                  : "<｜DSML｜ parameter name=\"data\" string=\"false\">" +
                        data + "</｜DSML｜ parameter>\n") +
            closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        const auto output = ToolBoundaryRequest(pieces, format, api, true);
        auto expected = gufo::json::Value::object();
        expected["data"] = gufo::json::parse(data);
        Expect(
            !output.failed &&
                output.arguments == std::vector<std::string>{expected.dump()} &&
                output.content.empty() && output.reasoning.empty(),
            "JSON string delimiters inside typed parameters remain argument "
            "data");
      }
      {
        const auto raw = opening + parameter("unmatched ` in data") + closing +
                         "\n" + opening + parameter("later ` in data") +
                         closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        for (const bool stream : {false, true}) {
          const auto output = ToolBoundaryRequest(pieces, format, api, stream);
          Expect(
              !output.failed && Trimmed(output.content).empty() &&
                  output.reasoning.empty() &&
                  output.arguments ==
                      std::vector<std::string>{
                          R"({"text":"unmatched ` in data"})",
                          R"({"text":"later ` in data"})"},
              "backticks inside arguments cannot quote a subsequent tool call");
        }
      }
      for (const auto& quote : {std::string("`"), std::string("```\n")}) {
        const auto example = "Example: " + quote + call + quote + "\n";
        for (const bool reasoning : {false, true}) {
          const auto raw = example + (reasoning ? "</think>\n" : "") + call;
          std::vector<std::string> pieces;
          for (const char byte : raw)
            pieces.emplace_back(1, byte);
          const auto initial = reasoning
                                   ? FakeBackend::InitialOutputState::kReasoning
                                   : FakeBackend::InitialOutputState::kContent;
          const auto buffered =
              ToolBoundaryRequest({raw}, format, api, false, initial);
          const auto streamed =
              ToolBoundaryRequest(pieces, format, api, true, initial);
          Expect(!streamed.failed && !buffered.failed &&
                     streamed.names == std::vector<std::string>{"record"} &&
                     streamed.arguments ==
                         std::vector<std::string>{R"({"text":"value"})"} &&
                     streamed.content == buffered.content &&
                     Trimmed(streamed.reasoning) == Trimmed(buffered.reasoning),
                 "closing quotes never turn a streamed example into a phantom "
                 "call");
        }
      }
      // Keep existing duplicate-parameter semantics. Once conflicting bytes
      // have been streamed, report failure instead of completing an unsafe
      // call.
      for (const bool conflicting : {false, true}) {
        const auto raw = opening + parameter("value") +
                         parameter(conflicting ? "changed" : "value") + closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        const auto streamed = ToolBoundaryRequest(pieces, format, api, true);
        if (!conflicting) {
          Expect(!streamed.failed &&
                     streamed.arguments ==
                         std::vector<std::string>{R"({"text":"value"})"},
                 "identical duplicate parameters do not duplicate argument "
                 "deltas");
        } else {
          Expect(streamed.failed && streamed.finish.empty() &&
                     !streamed.arguments.empty(),
                 "conflicting parameters fail without a successful terminal "
                 "event");
          bool invalid = false;
          try {
            (void)gufo::json::parse(streamed.arguments.back());
          } catch (const std::exception&) {
            invalid = true;
          }
          Expect(
              invalid,
              "conflicting tool data is never completed into executable JSON");
        }
      }
    }
  }
}

// A parameter the schema rejects ends a streamed call's arguments; neither the
// rejected parameter nor a later unfinished value is published.
TEST_CASE("TestStreamingStopsAtRejectedParameter") {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const std::string raw =
        format == Format::kQwen
            ? "<tool_call>\n<function=record>\n<parameter=data>\nnot json\n"
              "</parameter>\n<parameter=text>\nlater value\n</parameter>\n"
              "</function>\n</tool_call>"
            : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
              "<｜DSML｜ parameter name=\"data\" string=\"false\">[]"
              "</｜DSML｜ parameter>\n"
              "<｜DSML｜ parameter name=\"text\" string=\"true\">later value"
              "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
              "</｜DSML｜ calls>";
    std::vector<std::string> bytewise;
    for (const char byte : raw)
      bytewise.emplace_back(1, byte);
    for (const auto& pieces : {std::vector<std::string>{raw}, bytewise}) {
      for (const int api : {0, 1, 2}) {
        const auto output = ToolBoundaryRequest(pieces, format, api, true);
        Expect(output.failed, "a rejected streamed call fails safely");
        for (const auto& arguments : output.arguments) {
          Expect(arguments.find("data") == std::string::npos,
                 "a schema-rejected parameter is not streamed");
          Expect(arguments.find("later") == std::string::npos,
                 "arguments after a rejected parameter are not streamed");
        }
      }
    }
  }
}

TEST_CASE("TestIncrementalToolArguments") {
  using gufo::json::Value;
  using Format = Dialect;
  const std::string value =
      "first line\nliteral </parameter> is data\n"
      "<tool_call> and <|im_end|> stay literal; \"quoted\" \\ café";
  for (const auto format : {Format::kQwen, Format::kDeepSeek})
    for (const int api : {0, 1, 2})
      for (const bool reasoning : {false, true}) {
        FakeBackend backend;
        backend.Use(format);
        backend.block_after_first_piece = true;
        const bool qwen = format == Format::kQwen;
        const std::string opening =
            qwen ? "<tool_call>\n<function=record>\n<parameter=text>\n"
                 : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
                   "<｜DSML｜ parameter name=\"text\" string=\"true\">";
        const std::string closing =
            qwen ? "\n</parameter>\n</function>\n</tool_call>"
                 : "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
                   "</｜DSML｜ calls>";
        backend.pieces = {(reasoning ? "Check briefly.</think>\n" : "") +
                          opening + value.substr(0, 10)};
        // Exercise every byte boundary, including UTF-8 and escaped JSON.
        for (const char byte : value.substr(10) + closing)
          backend.pieces.emplace_back(1, byte);
        auto body = gufo::json::parse(R"({
          "model":"test-model","stream":true,
          "messages":[{"role":"user","content":"record the literal text"}],
          "tools":[{"type":"function","function":{"name":"record",
            "parameters":{"type":"object","properties":{"text":{"type":"string"}},
              "required":["text"],"additionalProperties":false}}}],
          "tool_choice":"required"})");
        if (reasoning)
          body["reasoning_effort"] = "low";
        gufo::server::HttpResponse response;
        if (api == 0) {
          response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        } else {
          gufo::server::ChatRequest chat;
          Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                 "stream fixture controls parse");
          chat.reasoning.enabled = reasoning;
          response = api == 1
                         ? gufo::server::CreateOpenAiResponse(
                               Request("{}"), backend, chat, 512, {}, true)
                         : gufo::server::CreateAnthropicMessage(
                               Request("{}"), backend, chat, 512, {}, true);
        }
        std::mutex mutex;
        std::condition_variable condition;
        std::string arguments, name, id, content;
        std::size_t fragments = 0, headers = 0;
        bool failed = false;
        std::jthread writer([&] {
          response.streaming_body([&](std::string_view chunk) {
            if (chunk == "data: [DONE]\n\n")
              return true;
            const auto event =
                gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
            const std::lock_guard lock(mutex);
            failed |= event.contains("error") ||
                      event.member_str("type") == "response.failed";
            const auto append = [&](std::string piece) {
              if (!piece.empty()) {
                arguments += piece;
                ++fragments;
              }
            };
            const auto header = [&](const Value& item) {
              name = item.member_str("name");
              id = item.member_str("call_id", item.member_str("id"));
              ++headers;
            };
            if (api == 0) {
              if (const auto* choices = event.find("choices"))
                for (const auto& choice : choices->items()) {
                  const auto* delta = choice.find("delta");
                  content += delta->member_str("content");
                  if (const auto* calls = delta->find("tool_calls"))
                    for (const auto& call : calls->items()) {
                      Expect(call.member_size("index") == 0,
                             "argument deltas keep their tool index");
                      if (!call.member_str("id").empty()) {
                        id = call.member_str("id");
                        name = call.find("function")->member_str("name");
                        ++headers;
                      }
                      append(call.find("function")->member_str("arguments"));
                    }
                }
            } else if (api == 1) {
              if (event.member_str("type") == "response.output_item.added" &&
                  event.find("item")->member_str("type") == "function_call")
                header(*event.find("item"));
              if (event.member_str("type") ==
                  "response.function_call_arguments.delta")
                append(event.member_str("delta"));
              if (event.member_str("type") == "response.output_text.delta")
                content += event.member_str("delta");
            } else {
              if (event.member_str("type") == "content_block_start" &&
                  event.find("content_block")->member_str("type") == "tool_use")
                header(*event.find("content_block"));
              if (const auto* delta = event.find("delta")) {
                if (delta->member_str("type") == "input_json_delta")
                  append(delta->member_str("partial_json"));
                if (delta->member_str("type") == "text_delta")
                  content += delta->member_str("text");
              }
            }
            condition.notify_all();
            return true;
          });
        });
        Expect(backend.WaitForFirstPiece(), "model reaches the partial call");
        bool live = false;
        {
          std::unique_lock lock(mutex);
          live = condition.wait_for(lock, 2s, [&] {
            return arguments.find("first line") != std::string::npos;
          });
          Expect(!backend.completed, "generation is still blocked");
        }
        backend.Release();
        writer.join();
        Expect(live, "tool argument bytes arrive before generation completes");
        Expect(!failed, "fragmented tool stream completes without an error");
        Expect(headers == 1 && !id.empty() && name == "record",
               "one stable tool header is emitted");
        Expect(fragments > 2, "arguments arrive incrementally");
        Expect(gufo::json::parse(arguments).member_str("text") == value,
               "fragment assembly preserves literal argument bytes");
        Expect(content.empty(), "tool markup does not leak into content");
        // Disconnect while the same backend is still producing arguments.
        // The compatibility serializers must propagate a failed writer too.
        backend.completed = false;
        backend.block_after_first_piece = false;
        gufo::server::ChatRequest cancelled_chat;
        Expect(
            !gufo::server::ParseOpenAiResponseControls(body, &cancelled_chat),
            "cancelled tool controls parse");
        cancelled_chat.reasoning.enabled = reasoning;
        auto cancelled_response =
            api == 0
                ? gufo::server::HandleOpenAiChat(Request(body.dump()), backend)
            : api == 1
                ? gufo::server::CreateOpenAiResponse(
                      Request("{}"), backend, cancelled_chat, 512, {}, true)
                : gufo::server::CreateAnthropicMessage(
                      Request("{}"), backend, cancelled_chat, 512, {}, true);
        bool disconnected = false;
        cancelled_response.streaming_body([&](std::string_view chunk) {
          if (chunk == "data: [DONE]\n\n")
            return true;
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
          if (const auto* choices = event.find("choices"))
            for (const auto& choice : choices->items())
              disconnected |= choice.find("delta")->contains("tool_calls");
          disconnected |= event.member_str("type") ==
                          "response.function_call_arguments.delta";
          if (const auto* delta = event.find("delta");
              delta && delta->is_object())
            disconnected |= delta->member_str("type") == "input_json_delta";
          return !disconnected;
        });
        Expect(disconnected && !backend.completed,
               "disconnecting a partial tool cancels backend generation");
      }
}

TEST_CASE("TestParallelCallSeparatorIsNotContent") {
  // Qwen writes a newline between parallel calls and may end with one. That
  // layout is not a reply: the turn has null content, as with one call (#673).
  const std::string alpha =
      "<tool_call>\n<function=get_alpha>\n</function>\n</tool_call>";
  const std::string beta =
      "<tool_call>\n<function=get_beta>\n</function>\n</tool_call>";
  for (const bool thinking : {false, true})
    for (const bool stream : {false, true})
      for (const bool constrained : {false, true})
        for (const std::string separator : {"\n", "\n\n", " \n"}) {
          auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"both"}],
            "parallel_tool_calls":true,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"get_alpha",
              "parameters":{"type":"object","properties":{}}}},
             {"type":"function","function":{"name":"get_beta",
              "parameters":{"type":"object","properties":{}}}}]})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = thinking;
          FakeBackend backend;
          if (constrained)
            backend.tool_format =
                gufo::sampling::JsonConstraint::ToolFormat::kQwen;
          const std::string raw = (thinking ? "Plan.</think>\n\n" : "") +
                                  alpha + separator + beta + "\n";
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          std::string content;
          std::set<std::string> names;
          bool null_content = false;
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              if (chunk == "data: [DONE]\n\n")
                return true;
              const auto event = gufo::json::parse(chunk.substr(6));
              for (const auto& choice : event.find("choices")->items())
                if (const auto* delta = choice.find("delta")) {
                  content += delta->member_str("content");
                  if (const auto* calls = delta->find("tool_calls"))
                    for (const auto& call : calls->items())
                      if (const auto* function = call.find("function"))
                        if (!function->member_str("name").empty())
                          names.insert(function->member_str("name"));
                }
              return true;
            });
          } else {
            const auto parsed = gufo::json::parse(response.body);
            const auto& message =
                *parsed.find("choices")->items()[0].find("message");
            null_content = message.find("content")->is_null();
            for (const auto& call : message.find("tool_calls")->items())
              names.insert(call.find("function")->member_str("name"));
          }
          Expect(names == std::set<std::string>{"get_alpha", "get_beta"},
                 "both parallel calls are returned");
          Expect(stream ? content.empty() : null_content,
                 "whitespace between parallel calls is not content");
        }
  // Responses and Messages share the parser; neither reports a text item.
  const std::string noop =
      "<tool_call>\n<function=noop>\n</function>\n</tool_call>";
  std::vector<std::string> pieces;
  for (char byte : noop + "\n" + noop + "\n")
    pieces.emplace_back(1, byte);
  for (const int api : {1, 2})
    for (const bool stream : {false, true}) {
      const auto out = ToolBoundaryRequest(pieces, Dialect::kQwen, api, stream);
      Expect(!out.failed && out.names.size() == 2 && out.content.empty(),
             "Responses and Messages omit whitespace between parallel calls");
    }
}

TEST_CASE("TestLogprobs") {
  using gufo::json::Value;
  for (const bool stream : {false, true}) {
    for (const unsigned count : {0U, 1U, 2U, 20U}) {
      FakeBackend backend;
      backend.pieces = {"A", "é"};
      // Independent vLLM v0.32.0 fixture: selected token is outside top two.
      backend.logprob_pieces = {
          {{{3, "A", -3.0}, {1, "B", -0.5}, {2, "C", -1.5}}},
          {{{4, "é", -0.25}, {1, "B", -10000.0}}}};
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}],"logprobs":true})");
      body["stream"] = stream;
      body["top_logprobs"] = static_cast<int>(count);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "logprobs request accepted");
      std::vector<Value> entries;
      const auto collect = [&](const Value& payload) {
        for (const auto& choice : payload.find("choices")->items())
          if (const auto* probabilities = choice.find("logprobs");
              probabilities && !probabilities->is_null())
            for (const auto& entry : probabilities->find("content")->items())
              entries.push_back(entry);
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          if (chunk != "data: [DONE]\n\n")
            collect(gufo::json::parse(chunk.substr(6)));
          return true;
        });
      } else {
        collect(gufo::json::parse(response.body));
      }
      Expect(backend.last_sampling.logprobs == count, "count reaches backend");
      Expect(entries.size() == 2 && entries[0].member_str("token") == "A" &&
                 entries[0].find("logprob")->as_double() == -3.0,
             "selected probability remains independent of alternatives");
      Expect(entries[1].find("bytes")->dump() == "[195,169]",
             "UTF-8 byte arrays");
      const auto& top = entries[0].find("top_logprobs")->items();
      Expect(top.size() == std::min<std::size_t>(count, 3),
             "chat candidate limit");
      if (count)
        Expect(top[0].member_str("token") == "A",
               "vLLM sampled-first ordering");
    }
  }
  for (const bool tools : {false, true}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.pieces =
          tools
              ? std::vector<
                    std::
                        string>{"<tool_call>",
                                R"({"name":"get_weather","arguments":{"city":"Rome"}})",
                                "</tool_call>"}
              : std::vector<std::string>{"consider", "</think>", "answer"};
      for (std::size_t i = 0; i < backend.pieces.size(); ++i)
        backend.logprob_pieces.push_back(
            {{{static_cast<unsigned>(i), backend.pieces[i], -1.0}}});
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}],"logprobs":true})");
      body["stream"] = stream;
      body["chat_template_kwargs"]["enable_thinking"] = !tools;
      if (tools)
        body["tools"] = gufo::json::parse(
            R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "parsed logprob request accepted");
      std::vector<std::string> tokens;
      std::string wire;
      const auto collect = [&](const Value& payload) {
        for (const auto& choice : payload.find("choices")->items())
          if (const auto* probabilities = choice.find("logprobs");
              probabilities && !probabilities->is_null())
            for (const auto& entry : probabilities->find("content")->items())
              tokens.push_back(entry.member_str("token"));
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          wire += chunk;
          if (chunk != "data: [DONE]\n\n")
            collect(gufo::json::parse(chunk.substr(6)));
          return true;
        });
        Expect(wire.ends_with("data: [DONE]\n\n"), "logprob stream terminates");
      } else {
        wire = response.body;
        collect(gufo::json::parse(wire));
      }
      Expect(tokens == backend.pieces,
             "reasoning and tool markers retain their token metadata");
      Expect(wire.find(tools ? "tool_calls" : "reasoning_content") !=
                 std::string::npos,
             "logprobs preserve parser output");
    }
  }
  for (const auto* fields :
       {R"({"logprobs":"true"})", R"({"logprobs":true,"top_logprobs":-1})",
        R"({"logprobs":true,"top_logprobs":21})",
        R"({"logprobs":true,"top_logprobs":1.5})",
        R"({"logprobs":true,"top_logprobs":true})",
        R"({"logprobs":false,"top_logprobs":1})"}) {
    FakeBackend backend;
    auto body = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    const auto parsed_fields = gufo::json::parse(fields);
    for (const auto& [key, value] : parsed_fields.members())
      body[key] = value;
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
                400 &&
            backend.chat_calls == 0,
        "invalid logprobs rejected before generation");
  }
}

TEST_CASE("TestChatUsageReportsReasoningTokens") {
  for (const std::size_t reasoning : {std::size_t{0}, std::size_t{3}}) {
    FakeBackend backend;
    backend.pieces = {"Answer"};
    backend.reasoning_tokens = reasoning;
    auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
        backend);
    Expect(response.status == 200, "Chat completion succeeds");
    const auto body = gufo::json::parse(response.body);
    const auto* usage = body.find("usage");
    const auto* details =
        usage ? usage->find("completion_tokens_details") : nullptr;
    Expect(details && details->member_size("reasoning_tokens") == reasoning,
           "Chat usage reports the reasoning split");
  }
}

// An invented provider dialect, absent from ToolFormat and distinct from the
// Qwen, DeepSeek and Gemma framings, with non-JSON value framing:
// `<<invoke:NAME>>{key:«text»,n:1,o:{k:true},a:[1]}<</invoke>>`.
constexpr std::string_view kLedgerOpen = "<<invoke:";
constexpr std::string_view kLedgerClose = "<</invoke>>";

// Reads ledger values into JSON. kShort: the text ends inside the value.
class LedgerReader {
public:
  enum class Read { kOk, kBad, kShort };
  explicit LedgerReader(std::string_view text, std::size_t pos)
      : text_(text), pos_(pos) {}
  [[nodiscard]] std::size_t pos() const { return pos_; }
  [[nodiscard]] bool AtEnd() const { return pos_ >= text_.size(); }
  [[nodiscard]] char Peek() const { return text_[pos_]; }
  void Skip() { ++pos_; }
  [[nodiscard]] std::string_view Rest() const { return text_.substr(pos_); }

  // A string's text, or its prefix so far when it is still open.
  Read String(std::string* out) {
    constexpr std::string_view open = "«", close = "»";
    if (!Rest().starts_with(open))
      return Read::kBad;
    const auto end = text_.find(close, pos_ + open.size());
    *out = std::string(
        text_.substr(pos_ + open.size(), end == std::string_view::npos
                                             ? std::string_view::npos
                                             : end - pos_ - open.size()));
    if (end == std::string_view::npos)
      return Read::kShort;
    pos_ = end + close.size();
    return Read::kOk;
  }
  Read Key(std::string* out) {
    if (AtEnd())
      return Read::kShort;
    if (Rest().starts_with("«"))
      return String(out);
    const auto end = text_.find(':', pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    *out = std::string(text_.substr(pos_, end - pos_));
    if (out->empty() || out->find_first_of("{}[],") != std::string::npos)
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }
  Read Value(gufo::json::Value* out, int depth = 0) {
    if (AtEnd())
      return Read::kShort;
    if (depth > 16)
      return Read::kBad;
    if (Rest().starts_with("«")) {
      std::string text;
      const auto read = String(&text);
      *out = gufo::json::Value(std::move(text));
      return read;
    }
    if (Peek() == '{' || Peek() == '[') {
      const bool object = Peek() == '{';
      const char end = object ? '}' : ']';
      *out = object ? gufo::json::Value::object() : gufo::json::Value::array();
      Skip();
      if (AtEnd())
        return Read::kShort;
      if (Peek() == end) {
        Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (object) {
          if (const auto read = Key(&key); read != Read::kOk)
            return read;
          if (AtEnd())
            return Read::kShort;
          if (Peek() != ':')
            return Read::kBad;
          Skip();
        }
        gufo::json::Value item;
        if (const auto read = Value(&item, depth + 1); read != Read::kOk)
          return read;
        if (object)
          (*out)[key] = std::move(item);
        else
          out->push_back(std::move(item));
        if (AtEnd())
          return Read::kShort;
        if (Peek() == end) {
          Skip();
          return Read::kOk;
        }
        if (Peek() != ',')
          return Read::kBad;
        Skip();
      }
    }
    // A scalar ends at the next structural byte.
    const auto end = text_.find_first_of(",}]", pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    try {
      *out = gufo::json::parse(text_.substr(pos_, end - pos_));
    } catch (...) {
      return Read::kBad;
    }
    if (out->is_string() || out->is_object() || out->is_array())
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }

private:
  std::string_view text_;
  std::size_t pos_;
};

void ScanLedgerToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  Expect(markers.size() == 1 && markers.front() == kLedgerOpen,
         "the scanner receives its own markers");
  using Read = LedgerReader::Read;
  std::size_t cursor = 0;
  while ((cursor = text.find(kLedgerOpen, cursor)) != std::string_view::npos) {
    const auto begin = cursor;
    gufo::ext::ScannedToolCall call;
    const auto name_end = text.find(">>", begin + kLedgerOpen.size());
    if (name_end == std::string_view::npos)
      return;  // Nothing is known until the name ends.
    call.name = std::string(text.substr(begin + kLedgerOpen.size(),
                                        name_end - begin - kLedgerOpen.size()));
    LedgerReader reader(text, name_end + 2);
    // Top-level members are read one at a time so a partial call reports the
    // members already closed and a string still open.
    const auto members = [&]() -> Read {
      if (reader.AtEnd())
        return Read::kShort;
      if (reader.Peek() != '{')
        return Read::kBad;
      reader.Skip();
      if (!reader.AtEnd() && reader.Peek() == '}') {
        reader.Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (const auto read = reader.Key(&key); read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ':')
          return Read::kBad;
        reader.Skip();
        gufo::json::Value value;
        const auto read = reader.Value(&value);
        if (read == Read::kShort && value.is_string() && partial)
          call.unfinished = gufo::ext::ScannedToolArgument{
              .name = key, .value = value.get_str(), .is_string = true};
        if (read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ',' && reader.Peek() != '}')
          return Read::kBad;
        call.arguments.push_back(
            {.name = key,
             .value = value.is_string() ? value.get_str() : value.dump(),
             .is_string = value.is_string()});
        reader.Skip();
        if (text[reader.pos() - 1] == '}')
          return Read::kOk;
      }
    };
    auto read = members();
    if (read == Read::kOk) {
      const auto rest = reader.Rest();
      if (rest.starts_with(kLedgerClose)) {
        call.valid = call.complete = true;
        cursor = reader.pos() + kLedgerClose.size();
        if (spans)
          spans->emplace_back(begin, cursor);
        calls->push_back(std::move(call));
        continue;
      }
      read = kLedgerClose.starts_with(rest) ? Read::kShort : Read::kBad;
    }
    // Only a call later text could still complete is reported unfinished; a
    // malformed one is rejected outright.
    if (read == Read::kShort && partial)
      calls->push_back(std::move(call));
    return;
  }
}

gufo::sampling::JsonConstraint::ToolSyntax LedgerSyntax() {
  return {
      .open = std::string(kLedgerOpen),
      .name_suffix = ">>",
      .close = std::string(kLedgerClose),
      .name_delimiters = ">",
      .values = {.string_open = "«",
                 .string_close = "»",
                 .bare_keys = true,
                 .whitespace = false,
                 .sorted_keys = true},
      .reasoning_header = true,
  };
}

void RegisterLedgerToolDialect() {
  gufo::ext::RegisterToolDialect({
      .markers = {kLedgerOpen},
      .reasoning_markers = {kLedgerOpen},
      .closers = {kLedgerClose},
      .scan_tool_calls = &ScanLedgerToolCalls,
      .id = "ledger",
      .syntax = LedgerSyntax(),
  });
}

TEST_CASE("TestProviderToolDialect") {
  using Format = gufo::sampling::JsonConstraint::ToolFormat;
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const std::string tools = R"([
    {"type":"function","function":{"name":"weather","parameters":{
      "type":"object","properties":{"city":{"type":"string"},
        "days":{"type":"integer"},"options":{"type":"object","properties":{
          "metric":{"type":"boolean"}},"additionalProperties":false}},
      "required":["city"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"clock","parameters":{
      "type":"object","properties":{},"additionalProperties":false}}}])";
  const std::string weather =
      "<<invoke:weather>>{city:«Paris, \"FR\"»,days:3,"
      "options:{metric:true}}<</invoke>>";
  const std::string weather_arguments =
      R"({"city":"Paris, \"FR\"","days":3,"options":{"metric":true}})";
  const std::string clock = "<<invoke:clock>>{}<</invoke>>";
  // Other dialects' markup, which this dialect treats as ordinary text.
  const std::string foreign =
      "Compare <tool_call>\n<function=weather>\n</function>\n</tool_call>, "
      "<｜DSML｜ calls>, <|tool_call>call:clock{}<tool_call|> and "
      "</invoke>.";
  // The dialect's own marker, quoted as an example.
  const std::string quoted = "Write `<<invoke:clock>>{}` to call it.";
  struct Case {
    std::string name;
    std::string raw;
    std::string choice;
    std::vector<std::string> names;
    std::vector<std::string> arguments;
    std::string content;
    std::string reasoning{};
    Initial initial{Initial::kContent};
    Finish finish{Finish::kStop};
  };
  const std::vector<Case> cases{
      {"auto call after text",
       "Checking. " + weather,
       "auto",
       {"weather"},
       {weather_arguments},
       "Checking."},
      {"required call",
       weather,
       "required",
       {"weather"},
       {weather_arguments},
       ""},
      {"multiple calls",
       weather + "\n" + clock,
       "auto",
       {"weather", "clock"},
       {weather_arguments, "{}"},
       ""},
      {"echoed closer",
       clock + kLedgerClose.data(),
       "auto",
       {"clock"},
       {"{}"},
       ""},
      {"foreign markers are prose", foreign, "auto", {}, {}, foreign},
      {"foreign markers before a call",
       foreign + "\n" + clock,
       "auto",
       {"clock"},
       {"{}"},
       foreign},
      {"quoted marker", quoted, "auto", {}, {}, quoted},
      {"quoted marker before a call",
       quoted + "\n" + clock,
       "auto",
       {"clock"},
       {"{}"},
       quoted},
      {"tool choice none", weather, "none", {}, {}, weather},
      {"malformed arguments",
       "<<invoke:weather>>{city:«Paris»,days:}" + std::string(kLedgerClose),
       "auto",
       {},
       {},
       "<<invoke:weather>>{city:«Paris»,days:}" + std::string(kLedgerClose)},
      {"undeclared tool",
       "<<invoke:other>>{}" + std::string(kLedgerClose),
       "auto",
       {},
       {},
       "<<invoke:other>>{}" + std::string(kLedgerClose)},
      {"reasoning ends at a call",
       "Need data, not <tool_call>." + clock,
       "auto",
       {"clock"},
       {"{}"},
       "",
       "Need data, not <tool_call>.",
       Initial::kReasoning},
      {"reasoning then call",
       "Plan.<<ponder]]Calling. " + clock,
       "auto",
       {"clock"},
       {"{}"},
       "Calling.",
       "Plan.",
       Initial::kReasoning},
      {"reasoning opened by the model",
       "[[ponder>>\nPlan.<<ponder]]" + weather,
       "auto",
       {"weather"},
       {weather_arguments},
       "",
       "Plan.",
       Initial::kAuto},
  };
  for (const auto& item : cases)
    for (const bool unconstrained : {false, true})
      for (int api = 0; api < 3; ++api) {
        // Unconstrained streaming stops at a marker whose quotation is still
        // open; only constrained output is covered here.
        if (unconstrained &&
            (api == 0 || item.name == "quoted marker before a call"))
          continue;
        for (const bool stream : {false, true})
          for (const bool bytewise : {false, true}) {
            if (bytewise && !stream)
              continue;
            std::vector<std::string> pieces;
            if (bytewise)
              for (const char byte : item.raw)
                pieces.emplace_back(1, byte);
            else
              pieces.push_back(item.raw);
            const DialectRequest dialect{
                .id = "ledger",
                .tool_choice = item.choice,
                .tools = tools,
                .reasoning = {"[[ponder>>\n", "<<ponder]]"},
                .unconstrained = unconstrained,
            };
            const auto out =
                ToolBoundaryRequest(pieces, Dialect::kJson, api, stream,
                                    item.initial, item.finish, &dialect);
            if (bytewise && item.name == "malformed arguments") {
              // The call was streamed while it could still complete; its
              // rejection then ends the stream with an error, never a call.
              Expect(out.failed, "a streamed call that fails is an error");
              continue;
            }
            if (out.failed || out.names != item.names ||
                out.arguments != item.arguments ||
                Trimmed(out.content) != item.content ||
                Trimmed(out.reasoning) != item.reasoning)
              std::cerr << "Ledger case: " << item.name << " api=" << api
                        << " stream=" << stream << " bytewise=" << bytewise
                        << " unconstrained=" << unconstrained
                        << "\ncontent: " << out.content
                        << "\nreasoning: " << out.reasoning
                        << "\ncalls: " << out.names.size() << '\n';
            Expect(!out.failed && out.names == item.names &&
                       out.arguments == item.arguments,
                   "the provider dialect parses exactly its own calls");
            Expect(Trimmed(out.content) == item.content &&
                       Trimmed(out.reasoning) == item.reasoning,
                   "content and reasoning exclude only provider markup");
          }
      }

  // A truncated call streams the arguments it has closed, and its open string,
  // but never becomes a final call.
  const std::string truncated = "<<invoke:weather>>{days:3,city:«Par";
  std::vector<std::string> bytes;
  for (const char byte : truncated)
    bytes.emplace_back(1, byte);
  const DialectRequest dialect{.id = "ledger", .tools = tools};
  const auto streamed =
      ToolBoundaryRequest(bytes, Dialect::kJson, 0, true, Initial::kContent,
                          Finish::kLength, &dialect);
  Expect(!streamed.failed &&
             streamed.names == std::vector<std::string>{"weather"} &&
             streamed.arguments ==
                 std::vector<std::string>{R"({"days":3,"city":"Par)"},
         "partial provider calls stream closed members and open strings");
  Expect(Trimmed(streamed.content).empty(),
         "partial provider markup is not content");
  for (int api = 0; api < 3; ++api) {
    const auto buffered =
        ToolBoundaryRequest({truncated}, Dialect::kJson, api, false,
                            Initial::kContent, Finish::kLength, &dialect);
    Expect(!buffered.failed && buffered.names.empty() &&
               Trimmed(buffered.content).empty(),
           "a truncated provider call is neither a call nor content");
  }

  // A required call that the model did not make is an error.
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.tool_dialect = "ledger";
    backend.pieces = {"No call."};
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"go"}],"tool_choice":"required"})");
    body["tools"] = gufo::json::parse(tools);
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string events;
    if (stream)
      response.streaming_body([&](std::string_view part) {
        events += part;
        return true;
      });
    Expect(stream ? events.find("\"error\"") != std::string::npos
                  : response.status != 200,
           "an unsatisfied required provider call is an error");
  }

  // Without the identity the same text is no call; an unknown identity
  // recognizes none.
  for (const std::optional<std::string>& id :
       {std::optional<std::string>{}, std::optional<std::string>{"absent"}}) {
    FakeBackend backend;
    backend.tool_dialect = id;
    backend.pieces = {clock};
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"go"}],"tool_choice":"auto"})");
    body["tools"] = gufo::json::parse(tools);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto output = gufo::json::parse(response.body);
    const auto* message = output.find("choices")->items()[0].find("message");
    Expect(response.status == 200 && !message->contains("tool_calls") &&
               message->member_str("content") == clock,
           "only the selected dialect's markers start calls");
  }
}

namespace {

void RegisterToolDialects() {
  gufo::ext::RegisterToolDialect(
      gufo::models::deepseek_v41_flash::ToolDialect());
  RegisterLedgerToolDialect();
}
const gufo::test::Setup kToolDialects(RegisterToolDialects);

}  // namespace
