#include "tests/support/doctest.hpp"
#include "tests/support/ledger_tool_dialect.hpp"
#include "tests/support/openai_chat_test_support.hpp"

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

TEST_CASE("TestToolTagBoundaries") {
  std::vector<std::pair<std::string, std::string>> framings;
  for (const std::string frame : {"\n", "\r\n"})
    framings.emplace_back(
        "<tool_call>\n<function=record>\n<parameter=text>" + frame,
        frame + "</parameter>" + frame + "</function>\n</tool_call>");
  CheckToolTagBoundaries(
      Dialect::kQwen, framings,
      "<tool_call>\n<function=noop>\n</function>\n</tool_call>");
}

TEST_CASE("TestStreamingQuotedAndMalformedTools") {
  CheckQuotedAndMalformedTools(
      Dialect::kQwen, "<tool_call>\n<function=record>\n",
      [](const std::string& value) {
        return "<parameter=text>\n" + value + "\n</parameter>\n";
      },
      [](const std::string& data) {
        return "<parameter=data>\n" + data + "\n</parameter>\n";
      },
      "</function>\n</tool_call>",
      R"({"literal":"</parameter></｜DSML｜ parameter>","phase":"<think></think>","nested":"<tool_call><function=noop>"})");
}

// A parameter the schema rejects ends a streamed call's arguments; neither the
// rejected parameter nor a later unfinished value is published.
TEST_CASE("TestStreamingStopsAtRejectedParameter") {
  CheckStreamingStopsAtRejectedParameter(
      Dialect::kQwen,
      "<tool_call>\n<function=record>\n<parameter=data>\nnot json\n"
      "</parameter>\n<parameter=text>\nlater value\n</parameter>\n"
      "</function>\n</tool_call>");
}

TEST_CASE("TestIncrementalToolArguments") {
  CheckIncrementalToolArguments(
      Dialect::kQwen, "<tool_call>\n<function=record>\n<parameter=text>\n",
      "\n</parameter>\n</function>\n</tool_call>");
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

using gufo::test::kLedgerClose;
using gufo::test::kLedgerOpen;
using gufo::test::LedgerSyntax;
using gufo::test::RegisterLedgerToolDialect;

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

const gufo::test::Setup kToolDialects(RegisterLedgerToolDialect);

}  // namespace
