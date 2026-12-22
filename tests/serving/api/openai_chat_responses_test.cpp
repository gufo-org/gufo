#include "tests/serving/api/openai_chat_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestResponsesOutput") {
  using Backend = gufo::server::TextGenerationBackend;
  for (const bool reasoning : {false, true}) {
    for (const bool limited : {false, true}) {
      FakeBackend backend;
      backend.pieces =
          reasoning ? std::vector<std::string>{"Check ", "\xE2\x94",
                                               "\x8C</think>", "\nAnswer"}
                    : std::vector<std::string>{"Answer ", "\xE2\x94", "\x8C"};
      backend.finish_reason = limited ? Backend::FinishReason::kLength
                                      : Backend::FinishReason::kStop;
      backend.reasoning_tokens = reasoning ? 3 : 0;
      gufo::server::ChatRequest chat;
      chat.reasoning.enabled = reasoning;
      const auto buffered = gufo::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, false);
      const auto body = gufo::json::parse(buffered.body);
      const auto stream = gufo::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, true);
      std::vector<gufo::json::Value> events;
      std::string text, thought;
      stream.streaming_body([&](std::string_view chunk) {
        const auto begin = chunk.find("\ndata: ");
        Expect(begin != std::string::npos, "Responses SSE has event and data");
        auto event = gufo::json::parse(chunk.substr(begin + 7));
        const auto type = event.member_str("type");
        Expect(chunk.starts_with("event: " + type + "\n"),
               "SSE name matches the semantic event type");
        Expect(event.member_size("sequence_number") == events.size(),
               "Responses events have consecutive sequence numbers");
        if (type == "response.output_text.delta")
          text += event.member_str("delta");
        if (type == "response.reasoning_summary_text.delta")
          thought += event.member_str("delta");
        if (const auto* response = event.find("response")) {
          Expect(response->find("parallel_tool_calls") &&
                     !response->find("parallel_tool_calls")->as_bool() &&
                     response->member_str("tool_choice") == "none" &&
                     response->find("tools")->items().empty(),
                 "Lifecycle events declare the supported tool policy");
        }
        events.push_back(std::move(event));
        return true;
      });
      Expect(events.front().member_str("type") == "response.created" &&
                 events[1].member_str("type") == "response.in_progress",
             "Responses starts with the lifecycle events");
      Expect(events.back().member_str("type") ==
                 (limited ? "response.incomplete" : "response.completed"),
             "Responses reports its terminal status");
      const auto& terminal = *events.back().find("response");
      Expect(text == (reasoning ? "Answer" : "Answer ┌") &&
                 thought == (reasoning ? "Check ┌" : ""),
             "Responses preserves UTF-8 and separates reasoning from text");
      const auto& items = terminal.find("output")->items();
      const auto& buffered_items = body.find("output")->items();
      Expect(items.size() == buffered_items.size(),
             "Buffered and streamed Responses have the same output items");
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto field =
            items[i].member_str("type") == "reasoning" ? "summary" : "content";
        Expect(items[i].find(field)->dump() ==
                   buffered_items[i].find(field)->dump(),
               "Buffered and streamed text/reasoning agree");
      }
      Expect(terminal.find("usage")
                     ->find("input_tokens_details")
                     ->member_size("cached_tokens") == 5,
             "Responses retains prompt-cache usage");
      for (const auto* response : {&body, &terminal}) {
        Expect(response->find("parallel_tool_calls") &&
                   !response->find("parallel_tool_calls")->as_bool() &&
                   response->member_str("tool_choice") == "none" &&
                   response->find("tools")->items().empty(),
               "Responses includes SDK-required tool fields");
        const auto& usage = *response->find("usage");
        Expect(usage.find("input_tokens_details")
                           ->member_size("cache_write_tokens") == 2 &&
                   usage.find("output_tokens_details")
                           ->member_size("reasoning_tokens") ==
                       backend.reasoning_tokens &&
                   usage.member_size("output_tokens") == backend.pieces.size(),
               "Responses includes new-cache and actual reasoning usage");
      }
    }
  }
}

TEST_CASE("TestResponsesLogprobs") {
  using Backend = gufo::server::TextGenerationBackend;
  using Value = gufo::json::Value;
  using Initial = Backend::InitialOutputState;
  const std::string call =
      "<tool_call>\n<function=record>\n<parameter=value>repeat\n"
      "</parameter>\n</function>\n</tool_call>";
  struct Fixture {
    std::vector<std::string> pieces;
    std::vector<std::size_t> visible;
    Initial initial = Initial::kContent;
    bool tools = false;
    bool structured = false;
    bool deepseek = false;
  };
  const std::vector<Fixture> fixtures{
      {{"Hel", "lo", ""}, {0, 1}},
      // Separator-only tokens are hidden; a token spanning the boundary still
      // supplies the score for its visible answer text.
      {{"\r", "\n", "answer"}, {2}, Initial::kContentAfterReasoning},
      {{"\nanswer"}, {0}, Initial::kContentAfterReasoning},
      {{"\n", call, "\n", "repeat"},
       {2, 3},
       Initial::kContentAfterReasoning,
       true},
      {{"\r", "\n", "{\"answer\":9}"},
       {2},
       Initial::kContentAfterReasoning,
       false,
       true},
      {{"only thought", ""}, {}, Initial::kReasoning},
      {{call, "\n"}, {}, Initial::kContent, true},
      {{"repeat" + call + "repeat"}, {0}, Initial::kContent, true},
      {{"repeat", "<｜DSML｜ calls><｜DSML｜ invoke name=\"record\">",
        "<｜DSML｜ parameter name=\"value\" "
        "string=\"true\">repeat</｜DSML｜ parameter>",
        "</｜DSML｜ invoke></｜DSML｜ calls>", "repeat"},
       {0, 4},
       Initial::kContent,
       true,
       false,
       true},
      {{"<think>", "repeat", "</thi", "nk>", "\n", "repeat", "!"},
       {5, 6},
       Initial::kReasoning},
      {{" \n", "<thi", "nk>", "secret", "</think>", "\n", "answer"},
       {6},
       Initial::kAuto},
      {{"secret</think>answer"}, {0}, Initial::kReasoning},
      {{"A", "\xc3", "\xa9", "Z"}, {0, 1, 2, 3}},
      {{"\xe2", "A", "\xe2"}, {0, 1, 2}},
      {{"literal <", "tool_call>", "text"}, {0, 1, 2}},
      {{"repeat", " <", "not-a-call>"}, {0, 1, 2}, Initial::kContent, true},
      {{"repeat", " ", "<tool", "_call>\n<function=record>\n",
        "<parameter=value>repeat\n</parameter>\n</function>\n</tool_call>",
        "\n", "repeat"},
       {0, 1, 5, 6},
       Initial::kContent,
       true},
      {{call, "\n", "repeat"}, {1, 2}, Initial::kContent, true},
      {{"repeat", "</think>\n", call, "\n", "repeat"},
       {3, 4},
       Initial::kReasoning,
       true},
      {{"{\"tag\":\"", "<think>", "<tool_call>", "\"}"},
       {0, 1, 2, 3},
       Initial::kContent,
       false,
       true},
  };
  for (std::size_t fixture_index = 0; fixture_index < fixtures.size();
       ++fixture_index) {
    const auto& fixture = fixtures[fixture_index];
    for (const unsigned count : {0U, 2U, 20U}) {
      for (const bool limited : {false, true}) {
        FakeBackend backend;
        backend.initial_output_state_override = fixture.initial;
        backend.pieces = fixture.pieces;
        backend.finish_reason = limited ? Backend::FinishReason::kLength
                                        : Backend::FinishReason::kStop;
        gufo::server::ChatRequest chat;
        if (fixture.tools) {
          const auto body = gufo::json::parse(R"({"tools":[{"type":"function",
            "name":"record","parameters":{"type":"object","properties":{
            "value":{"type":"string"}},"required":["value"]}}]})");
          Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                 "Responses logprobs tool fixture parses");
          backend.Use(fixture.deepseek ? Dialect::kDeepSeek : Dialect::kQwen);
        }
        if (fixture.structured) {
          Expect(!gufo::server::ParseOpenAiResponseControls(
                     gufo::json::parse(
                         R"({"text":{"format":{"type":"json_object"}}})"),
                     &chat),
                 "Responses logprobs structured fixture parses");
        }
        // Independent scores identify the source token even when its spelling
        // is repeated in thought, a tool argument and visible text.
        gufo::server::LogprobDecoder decoder;
        for (std::size_t i = 0; i < backend.pieces.size(); ++i) {
          const auto id = static_cast<gufo::sampling::TokenId>(i);
          auto values = decoder.DecodeToken(
              {{id, -1.0 - i}, {}},
              [&](auto token) { return backend.pieces.at(token); });
          for (unsigned top = 1; top < 20; ++top)
            values.entries.push_back({1000 + top, "alternative", -100.0 - top});
          backend.logprob_pieces.push_back(std::move(values));
        }
        const auto baseline =
            gufo::json::parse(gufo::server::CreateOpenAiResponse(
                                  Request("{}"), backend, chat, 128, {}, false)
                                  .body);
        const auto visible_text = [](const Value& response) {
          std::string text;
          for (const auto& item : response.find("output")->items())
            if (item.member_str("type") == "message")
              for (const auto& part : item.find("content")->items())
                text += part.member_str("text");
          return text;
        };
        gufo::sampling::SamplingConfig sampling;
        sampling.logprobs = count;
        const auto buffered = gufo::server::CreateOpenAiResponse(
            Request("{}"), backend, chat, 128, sampling, false);
        const auto body = gufo::json::parse(buffered.body);
        Expect(visible_text(body) == visible_text(baseline),
               "enabling Responses logprobs preserves visible text");
        Expect(body.find("usage")->dump() == baseline.find("usage")->dump(),
               "enabling Responses logprobs preserves usage");
        std::vector<std::size_t> actual;
        const auto check_entries = [&](const Value& entries, bool bytes) {
          std::vector<std::size_t> indices;
          for (const auto& entry : entries.items()) {
            const auto value = entry.find("logprob")->as_double();
            Expect(
                value <= -1 &&
                    value >= -static_cast<double>(fixture.pieces.size()),
                "Responses preserves independently assigned selected scores");
            indices.push_back(static_cast<std::size_t>(-value - 1));
            Expect(entry.find("top_logprobs")->size() == count,
                   "Responses retains the requested candidate count");
            Expect(entry.contains("bytes") == bytes,
                   "Responses uses the part/event byte schemas");
          }
          return indices;
        };
        const auto check_output = [&](const Value& output) {
          auto parts = Value::array();
          for (const auto& item : output.items()) {
            if (item.member_str("type") != "message")
              continue;
            for (const auto& part : item.find("content")->items()) {
              const auto indices = check_entries(*part.find("logprobs"), true);
              actual.insert(actual.end(), indices.begin(), indices.end());
              parts.push_back(part);
            }
          }
          return parts;
        };
        const auto buffered_parts = check_output(*body.find("output"));
        if (actual != fixture.visible)
          std::cerr << "Responses logprobs fixture " << fixture_index << " got "
                    << body.dump() << '\n';
        Expect(actual == fixture.visible,
               "only visible source tokens have Responses scores");
        auto streamed_indices = std::vector<std::size_t>{};
        std::vector<std::size_t> item_indices;
        Value terminal;
        std::size_t sequence = 0;
        const auto stream = gufo::server::CreateOpenAiResponse(
            Request("{}"), backend, chat, 128, sampling, true);
        stream.streaming_body([&](std::string_view chunk) {
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("\ndata: ") + 7));
          Expect(event.member_size("sequence_number") == sequence++,
                 "logprob events keep contiguous sequence numbers");
          const auto type = event.member_str("type");
          if (type == "response.output_text.delta") {
            const auto indices = check_entries(*event.find("logprobs"), false);
            streamed_indices.insert(streamed_indices.end(), indices.begin(),
                                    indices.end());
            item_indices.insert(item_indices.end(), indices.begin(),
                                indices.end());
          } else if (type == "response.output_text.done") {
            Expect(
                check_entries(*event.find("logprobs"), false) == item_indices,
                "done events contain exactly the accumulated delta scores");
            item_indices.clear();
          } else if (type == "response.content_part.done") {
            (void)check_entries(*event.find("part")->find("logprobs"), true);
          } else if (type.starts_with("response.reasoning") ||
                     type.starts_with("response.function_call_arguments")) {
            Expect(!event.contains("logprobs"),
                   "reasoning and tool events do not acquire text scores");
          }
          if (type == "response.completed" || type == "response.incomplete")
            terminal = *event.find("response");
          return true;
        });
        Expect(streamed_indices == fixture.visible,
               "streaming preserves token order without duplicates");
        actual.clear();
        Expect(
            check_output(*terminal.find("output")).dump() ==
                buffered_parts.dump(),
            "buffered and streamed Responses have identical text and logprobs");
        Expect(terminal.find("usage")->dump() == body.find("usage")->dump(),
               "logprob transport leaves usage unchanged");
      }
    }
  }
}

TEST_CASE("TestResponsesLiveAndCancellation") {
  FakeBackend backend;
  gufo::sampling::SamplingConfig sampling;
  sampling.logprobs = 1;
  backend.logprob_pieces = {{{{1, "<tool_call>first", -1}}},
                            {{{2, "second", -2}}}};
  backend.pieces = {"<tool_call>first", "second"};
  backend.block_after_first_piece = true;
  auto response = gufo::server::CreateOpenAiResponse(Request("{}"), backend, {},
                                                     0, sampling, true);
  std::atomic<bool> first{false};
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      if (chunk.find("event: response.output_text.delta") !=
          std::string::npos) {
        if (!first)
          Expect(chunk.find(R"("logprob":-1)") != std::string::npos,
                 "Responses streams logprobs before generation finishes");
        first = true;
      }
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece() && first && !backend.completed,
         "Responses sends text before generation completes");
  backend.Release();
  writer.join();

  backend.block_after_first_piece = false;
  backend.completed = false;
  auto cancelled = gufo::server::CreateOpenAiResponse(Request("{}"), backend,
                                                      {}, 0, sampling, true);
  bool terminal = false;
  cancelled.streaming_body([&](std::string_view chunk) {
    terminal |= chunk.find("event: response.completed") != std::string::npos;
    return chunk.find("event: response.output_text.delta") == std::string::npos;
  });
  Expect(!terminal && !backend.completed,
         "Responses disconnect cancels generation without a completed event");
}
}  // namespace

TEST_CASE("TestStreamingPromptProgress") {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  const auto stream = [&](std::string_view options) {
    auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
            R"("stream":true)" +
            std::string(options) + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "progress request streams");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output.append(chunk);
      return true;
    });
    return output;
  };

  const auto output = stream(R"(,"return_progress":true)");
  const auto first = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":5,"time_ms":0}})");
  const auto last = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":7,"time_ms":3}})");
  const auto content = output.find(R"("content":"Hel")");
  Expect(first != std::string::npos && last != std::string::npos &&
             first < last && last < content,
         "empty-delta prompt progress chunks precede streamed content");

  for (const auto* options :
       {"", R"(,"return_progress":false)", R"(,"return_progress":null)"}) {
    Expect(stream(options).find("prompt_progress") == std::string::npos,
           "prompt progress is opt-in");
  }

  const auto invalid = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
          R"("stream":true,"return_progress":"yes"})"),
      backend);
  Expect(invalid.status == 400 &&
             invalid.body.find("invalid_return_progress") != std::string::npos,
         "return_progress must be a boolean");
}

TEST_CASE("TestResponsesPromptProgress") {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  for (const auto* setting : {"true", "false", "null"}) {
    gufo::server::ChatRequest chat;
    const auto body = gufo::json::parse(std::string(R"({"return_progress":)") +
                                        setting + "}");
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts boolean and null progress settings");
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 8, {}, true);
    std::size_t sequence = 0, progress_count = 0;
    bool content_seen = false;
    response.streaming_body([&](std::string_view chunk) {
      const auto offset = chunk.find("data: ");
      Expect(offset != std::string_view::npos, "Responses SSE contains data");
      const auto event = gufo::json::parse(chunk.substr(offset + 6));
      Expect(event.member_size("sequence_number") == sequence++,
             "progress preserves contiguous Responses sequence numbers");
      if (const auto* progress = event.find("prompt_progress")) {
        Expect(
            !content_seen &&
                event.member_str("type") == "response.in_progress" &&
                event.find("response")->member_str("status") == "in_progress",
            "Responses progress precedes content in an in_progress event");
        Expect(
            progress->member_size("processed") == (progress_count == 0 ? 5 : 7),
            "Responses progress preserves cached and processed counts");
        ++progress_count;
      }
      content_seen |= event.member_str("type") == "response.output_text.delta";
      return true;
    });
    Expect(content_seen && progress_count == (chat.return_progress ? 2 : 0),
           "Responses progress is opt-in and preserves content");
  }
  gufo::server::ChatRequest chat;
  Expect(gufo::server::ParseOpenAiResponseControls(
             gufo::json::parse(R"({"return_progress":1})"), &chat)
             .has_value(),
         "Responses rejects non-boolean progress settings");
}

// Issue #383: the model repeats the closing framing of a call it just made, and
// a client that stores assistant content replays that markup as history on
// every later turn. Issue #266: the same framing folded into an argument value
// or an unfinished call silently dropped. Both are parse-path defects, so they
// are covered here for buffered and streamed transports.
TEST_CASE("TestToolClosingFraming") {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      "<tool_call><function=f><parameter=text>\n42\n</parameter></function></"
      "tool_call>";
  const std::string inline_call =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string envelope =
      "<invoke name=\"f\"><parameter name=\"text\">x</parameter></invoke>";
  const std::string raw_xml =
      "<invoke name=\"documentation\"><parameter "
      "name=\"text\">x</parameter></invoke>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
    std::string content;
  };
  const std::vector<Case> qwen_cases{
      {"I'll update `config.py\n" + call, 1, R"({"text":"42"})",
       "I'll update `config.py\n"},
      {"Let`s write it.\n" + call, 1, R"({"text":"42"})", "Let`s write it.\n"},
      {"looks like `" + call + "` and no call.", 0, "",
       "looks like `" + call + "` and no call."},
      {"looks like ``" + call + "`` and no call.", 0, "",
       "looks like ``" + call + "`` and no call."},
      {"looks like `" + call, 1, R"({"text":"42"})", "looks like `"},
      {"looks like ``" + call, 1, R"({"text":"42"})", "looks like ``"},
      {"`example\n\n" + call, 1, R"({"text":"42"})", "`example\n\n"},
      {"looks like `literal <think>\n" + call + "`", 0, "",
       "looks like `literal <think>\n" + call + "`"},
      {call + "\n</invoke>\n</parameter>\n</function>\n", 1, R"({"text":"42"})",
       ""},
      {call + "\n</function>\n" + call, 2, R"({"text":"42"})", ""},
      {call + "\n" + envelope, 1, R"({"text":"42"})", ""},
      {call + "\n</invoke>\n<|im_end|>", 1, R"({"text":"42"})",
       std::string(kImEnd)},
      {"</invoke>\n" + call, 1, R"({"text":"42"})", "</invoke>\n"},
      // #786: these are parser fixtures, independent of whether a model obeys
      // a request to copy a literal closer. Qwen27 Q4 omits it before a call;
      // Q8 can emit a call when asked for the closer alone.
      {call, 1, R"({"text":"42"})", ""},
      {"</invoke>\n\n" + call, 1, R"({"text":"42"})", "</invoke>\n\n"},
      {"</invoke>", 0, "", "</invoke>"},
      // The prose shapes of tool_reasoning.py ENVELOPE_CASES, which Qwen27 Q4
      // answers with a terminal call instead of writing them.
      {"</invoke>\nIt closes an invoke element.", 0, "",
       "</invoke>\nIt closes an invoke element."},
      {"<｜DSML｜ invoke name=\"f\">", 0, "", "<｜DSML｜ invoke name=\"f\">"},
      {"The call opens with `<invoke name=\"f\">` and that is only the opener.",
       0, "",
       "The call opens with `<invoke name=\"f\">` and that is only the "
       "opener."},
      {"Text </parameter>", 0, "", "Text </parameter>"},
      {"The token is <|im_end|>", 0, "", "The token is <|im_end|>"},
      {"<parameter>x</parameter>", 0, "", "<parameter>x</parameter>"},
      {raw_xml, 0, "", raw_xml},
      {"Raw XML: " + raw_xml, 0, "", "Raw XML: " + raw_xml},
      {envelope, 0, "", ""},
      {"Planning.\n" + envelope, 0, "", "Planning."},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "", ""},
      {"Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>",
       0, "",
       "Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>"},
      {"<function=f><parameter=text>x</parameter></function>", 0, "",
       "<function=f><parameter=text>x</parameter></function>"},
      {"```xml\n" + envelope + "\n```", 0, "", "```xml\n" + envelope + "\n```"},
      {"`" + envelope + "` and prose", 0, "", "`" + envelope + "` and prose"},
      {"```python\nprint(1)\n" + call, 1, R"({"text":"42"})",
       "```python\nprint(1)\n"},
      {"```xml\n" + call + "\n```", 0, "", "```xml\n" + call + "\n```"},
      {"```xml\n" + call + "\n```\n" + call, 1, R"({"text":"42"})",
       "```xml\n" + call + "\n```\n"},
      {"`" + inline_call + "`", 0, "", "`" + inline_call + "`"},
      {"``" + inline_call + "``", 0, "", "``" + inline_call + "``"},
      {"```xml\n<tool_call><function=unknown></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=unknown></function></tool_call>"},
      {"```xml\n<tool_call><function=f></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=f></function></tool_call>"},
      {"```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>",
       0, "",
       "```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>"},
      {"<tool_call><function=f><parameter=text>\nEOS = "
       "\"<|im_end|>\"\n</parameter></function></tool_call>",
       1, R"({"text":"EOS = \"<|im_end|>\""})", ""},
      {"<tool_call><function=f><parameter=text>\n<|im_start|><|endoftext|>"
       "<|not_a_vocab_entry|>\n</parameter></function></tool_call>",
       1, R"({"text":"<|im_start|><|endoftext|><|not_a_vocab_entry|>"})", ""},
      {"<tool_call><function=f><parameter=text>\n</invoke>\n</parameter></"
       "function></tool_call>",
       1, R"({"text":"</invoke>"})", ""},
  };
  // As in llama.cpp, DeepSeek output is content outside its native block,
  // which ends the output: client envelopes and closers are never removed.
  const std::string dsml =
      "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">42"
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  const std::vector<Case> deepseek_cases{
      {envelope, 0, "", envelope},
      {"Planning.\n" + envelope, 0, "", "Planning.\n" + envelope},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "",
       "<invoke name=\"f\"><parameter name=\"text\">x"},
      {"</invoke>\n</parameter>", 0, "", "</invoke>\n</parameter>"},
      {call, 0, "", call},
      {"</invoke>" + dsml, 1, R"({"text":"42"})", "</invoke>"},
      {"Planning.\n" + envelope + dsml, 1, R"({"text":"42"})",
       "Planning.\n" + envelope},
  };
  using Format = Dialect;
  for (const auto& [format, cases] :
       {std::pair{Format::kQwen, &qwen_cases},
        std::pair{Format::kDeepSeek, &deepseek_cases}})
    for (const auto& item : *cases) {
      for (bool stream : {false, true}) {
        for (bool bytewise : {false, true}) {
          auto body = schema;
          body["stream"] = stream;
          body["tool_choice"] = "auto";
          FakeBackend backend;
          backend.Use(format);
          if (bytewise)
            for (const char byte : item.text)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces.push_back(item.text);
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200, "framing request succeeds");
          std::vector<Value> calls;
          std::string content;
          std::string finish;
          if (!stream) {
            const auto output = gufo::json::parse(response.body);
            const auto& choice = output.find("choices")->items()[0];
            const auto& message = *choice.find("message");
            content = message.member_str("content");
            finish = choice.member_str("finish_reason");
            if (const auto* found = message.find("tool_calls"))
              calls.assign(found->items().begin(), found->items().end());
          } else {
            response.streaming_body([&](std::string_view part) {
              if (part == "data: [DONE]\n\n")
                return true;
              const auto event = gufo::json::parse(part.substr(6));
              if (event.contains("error"))
                std::cerr << "Framing input: " << item.text
                          << "\nStream error: " << event.dump() << '\n';
              Expect(!event.contains("error"),
                     "quoted examples do not start tentative tool calls");
              for (const auto& choice : event.find("choices")->items()) {
                finish += choice.member_str("finish_reason");
                if (const auto* delta = choice.find("delta")) {
                  content += delta->member_str("content");
                  if (const auto* found = delta->find("tool_calls"))
                    AppendToolDeltas(calls, *found, stream);
                }
              }
              return true;
            });
          }
          if (calls.size() != item.calls || content != item.content) {
            std::cerr << "Framing input: " << item.text << "\nstream=" << stream
                      << " bytewise=" << bytewise
                      << "\nExpected content: " << item.content
                      << "\nActual content: " << content
                      << "\nExpected calls: " << item.calls
                      << ", actual: " << calls.size() << '\n';
          }
          Expect(calls.size() == item.calls,
                 "only complete declared calls are emitted");
          Expect(content == item.content,
                 "literal content and framing are distinguished using request "
                 "context");
          Expect(finish == (item.calls ? "tool_calls" : "stop"),
                 "finish reason agrees with parsed calls");
          if (!calls.empty())
            Expect(calls.back().find("function")->member_str("arguments") ==
                       item.argument,
                   "literal arguments survive exactly");
        }
      }
    }
}

TEST_CASE("TestUnconstrainedQuoteFallbackChecksSchema") {
  const std::string prefix = "```python\nprint(1)\n";
  const std::string valid =
      "<tool_call>\n<function=f>\n<parameter=text>42</parameter>\n</"
      "function>\n</tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix},
           {prefix + wrong, false, prefix + wrong},
           {prefix + missing, false, prefix + missing},
           {"looks like `" + valid + "`", false, "looks like `" + valid + "`"},
           {"looks like ``" + valid + "``", false,
            "looks like ``" + valid + "``"},
           {"looks like `" + valid, true, "looks like `"},
           {"I'll update `config.py\n" + valid, true,
            "I'll update `config.py\n"},
           {"Let`s write it.\n" + valid, true, "Let`s write it.\n"},
           {"looks like ``" + valid, true, "looks like ``"},
           {"looks like `" + wrong, false, "looks like `" + wrong},
           {"looks like `" + missing, false, "looks like `" + missing},
           {"looks like `" + wrong + "\n\n", false,
            "looks like `" + wrong + "\n\n"},
       }) {
    for (const bool constrained : {false, true}) {
      for (const bool stream : {false, true}) {
        for (const bool bytewise : {false, true}) {
          gufo::server::ChatRequest chat;
          chat.reasoning.enabled = false;
          Expect(
              !gufo::server::ParseOpenAiResponseControls(
                  gufo::json::parse(
                      R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                  &chat),
              "fallback fixture has valid tool controls");
          chat.constrained_tools = constrained;
          FakeBackend backend;
          backend.tool_format =
              gufo::sampling::JsonConstraint::ToolFormat::kQwen;
          if (bytewise)
            for (const char byte : item.text)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces.push_back(item.text);
          const auto response = gufo::server::CreateOpenAiResponse(
              Request("{}"), backend, chat, 512, {}, stream);
          gufo::json::Value output;
          std::string streamed;
          if (!stream)
            output = gufo::json::parse(response.body);
          else
            response.streaming_body([&](std::string_view chunk) {
              const auto offset = chunk.find("data: ");
              const auto event = gufo::json::parse(chunk.substr(offset + 6));
              if (event.member_str("type") == "response.output_text.delta")
                streamed += event.member_str("delta");
              if (event.member_str("type") == "response.completed")
                output = *event.find("response");
              return true;
            });
          std::string content;
          std::size_t calls = 0;
          for (const auto& part : output.find("output")->items()) {
            if (part.member_str("type") == "function_call") {
              ++calls;
              Expect(part.member_str("name") == "f" &&
                         part.member_str("arguments") == R"({"text":"42"})",
                     "fallback emits exactly the declared schema-valid call");
            }
            if (part.member_str("type") == "message") {
              for (const auto& text : part.find("content")->items())
                content += text.member_str("text");
            }
          }
          Expect(calls == (item.call ? 1u : 0u),
                 "both parser paths apply unfinished-quote schema checks and "
                 "protect "
                 "inline quotations");
          Expect(content == item.content,
                 "quoted documentation and invalid fence examples stay "
                 "byte-exact");
          if (stream)
            Expect(streamed == content,
                   "streamed documentation agrees with the final response");
        }
      }
    }
  }
}

TEST_CASE("TestUnfinishedInlineReasoningFallback") {
  const std::string prefix = "Check `foo then\n";
  const std::string valid =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string reasoning;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix, ""},
           {prefix + valid + "</think>", true, prefix, ""},
           {prefix + wrong, false, prefix + wrong, ""},
           {prefix + missing, false, prefix + missing, ""},
           {prefix + wrong + "</think>Answer", false, prefix + wrong, "Answer"},
           {prefix + valid + "`</think>Answer", false, prefix + valid + "`",
            "Answer"},
           {prefix + valid + "`</think>" + valid, true, prefix + valid + "`",
            ""},
       }) {
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true}) {
        gufo::server::ChatRequest chat;
        chat.reasoning.enabled = true;
        Expect(
            !gufo::server::ParseOpenAiResponseControls(
                gufo::json::parse(
                    R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                &chat),
            "reasoning fallback fixture has valid controls");
        // Exercise the legacy implicit transition before </think>. Constrained
        // reasoning deliberately requires the explicit phase delimiter.
        chat.constrained_tools = false;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto& raw = item.text;
        if (bytewise)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response = gufo::server::CreateOpenAiResponse(
            Request("{}"), backend, chat, 512, {}, stream);
        gufo::json::Value output;
        std::string streamed_content, streamed_reasoning;
        if (!stream)
          output = gufo::json::parse(response.body);
        else
          response.streaming_body([&](std::string_view chunk) {
            const auto event =
                gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
            if (event.member_str("type") == "response.output_text.delta")
              streamed_content += event.member_str("delta");
            if (event.member_str("type") ==
                "response.reasoning_summary_text.delta")
              streamed_reasoning += event.member_str("delta");
            if (event.member_str("type") == "response.completed")
              output = *event.find("response");
            return true;
          });
        std::string content, reasoning;
        std::size_t calls = 0;
        for (const auto& part : output.find("output")->items()) {
          if (part.member_str("type") == "function_call") {
            ++calls;
            Expect(part.member_str("name") == "f" &&
                       part.member_str("arguments") == R"({"text":"42"})",
                   "recovered reasoning call satisfies its complete schema");
          }
          for (const auto* field : {"content", "summary"})
            if (const auto* parts = part.find(field)) {
              for (const auto& text : parts->items())
                (std::string_view(field) == "summary" ? reasoning : content) +=
                    text.member_str("text");
            }
        }
        if (calls != (item.call ? 1u : 0u) || content != item.content ||
            Trimmed(reasoning) != Trimmed(item.reasoning)) {
          std::cerr << "Reasoning fallback: " << raw << "\nstream=" << stream
                    << " bytewise=" << bytewise << "\ncontent=" << content
                    << "\nreasoning=" << reasoning << "\ncalls=" << calls
                    << '\n';
        }
        Expect(calls == (item.call ? 1u : 0u),
               "an unfinished reasoning quote recovers only a declared "
               "schema-valid call");
        Expect(content == item.content &&
                   Trimmed(reasoning) == Trimmed(item.reasoning),
               "quoted or rejected examples remain in their original phase");
        if (stream)
          Expect(streamed_content == content &&
                     Trimmed(streamed_reasoning) == Trimmed(reasoning),
                 "held reasoning and content agree with final output");
      }
  }
}

// Issue #383 follow-up: a model answering *about* the dialect names its tags,
// and that prose must survive as content. Captured from the live session whose
// reply was truncated at the first inline mention (assistant row 103597) while
// a phantom `terminal` call carrying "..." reached the client and ran.
TEST_CASE("TestProseAboutTheDialectIsNotACall") {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"why was it a bug"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"]}}}]
  })");
  const std::string message =
      "Got it — no comment posted. Here's the explanation, just for you.\n"
      "\n"
      "## Why it was a bug\n"
      "\n"
      "**The setup.** The Qwen chat model was trained to signal tool calls "
      "with special markup: `<tool_call>`. The server's job is to act as a "
      "**translator**: it watches the raw token stream, converts that markup "
      "into the structured tool_calls field of the OpenAI API, and makes sure "
      "the *rest* of the markup never appears as text.\n"
      "\n"
      "1. **Closing tags escaped into content.** When the call parsed, gufo "
      "removed the opening envelope but let the tail — `</parameter>`, "
      "`</invoke>`, `</function>` — escape into content.\n"
      "\n"
      "The client repeats `<invoke name=\"terminal\">` in history, so the "
      "model mimics that dialect. Quoted, the shape is:\n"
      "\n"
      "```\n"
      "<invoke name=\"f\">\n"
      "<parameter name=\"text\">x</parameter>\n"
      "</invoke>\n"
      "```\n"
      "\n"
      "The same holds for `<|tool_call|>` and for `<function=f>`. Nothing "
      "above is a call being made, and none of it may be cut.";
  for (bool stream : {false, true}) {
    for (bool bytewise : {false, true}) {
      auto body = schema;
      body["stream"] = stream;
      body["tool_choice"] = "auto";
      FakeBackend backend;
      if (bytewise) {
        for (char byte : message)
          backend.pieces.emplace_back(1, byte);
      } else {
        backend.pieces.push_back(message);
      }
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "an answer about the dialect is served");
      std::vector<Value> calls;
      std::string content;
      if (!stream) {
        const auto output = gufo::json::parse(response.body);
        const auto& choice =
            *output.find("choices")->items()[0].find("message");
        if (const auto* text = choice.find("content");
            text && text->is_string())
          content = text->get_str();
        if (const auto* found = choice.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
        std::string output;
        response.streaming_body([&](std::string_view part) {
          output += part;
          return true;
        });
        std::size_t cursor = 0;
        while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
          const auto begin = cursor + 6;
          cursor = output.find('\n', begin);
          const auto payload = output.substr(begin, cursor - begin);
          if (payload == "[DONE]")
            break;
          const auto event = gufo::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto* delta = choices->items()[0].find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, stream);
        }
      }
      if (calls.empty() && Trimmed(content) != Trimmed(message))
        std::cerr << "Prose about the dialect, stream=" << stream
                  << " bytewise=" << bytewise
                  << "\nExpected content: " << message
                  << "\nActual content: " << content << '\n';
      Expect(calls.empty(), "prose that names the dialect is not a call");
      Expect(Trimmed(content) == Trimmed(message),
             "an answer about the dialect survives in full");
    }
  }
}
