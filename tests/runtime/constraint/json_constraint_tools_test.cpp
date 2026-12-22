#include "tests/runtime/constraint/json_constraint_test_support.hpp"
#include "tests/support/doctest.hpp"

TEST_CASE("TestReasoningConstraint") {
  const auto plain = JsonConstraint::Object();
  const auto grammar = JsonConstraint::WithReasoning(plain);
  assert(grammar == JsonConstraint::WithReasoning(plain));
  assert(Accepts(*grammar,
                 "Think freely <tool_call> and <think>.</think>{\"x\":1}"));
  assert(Accepts(*grammar, "</think>{\"x\":\"</think>\"}"));
  assert(!Accepts(*grammar, "thinking only"));
  assert(!Accepts(*grammar, "</think>not JSON"));
  const std::vector<std::string> pieces{
      "thinking", "</thi", "nk>{\"x\":", "true}", "nk>INVALID", ""};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = grammar;
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 5};
      });
  SamplerState sampler({.constraint = binding});
  sampler.Accept(0);
  sampler.Accept(1);
  auto tentative = sampler;
  tentative.Accept(2);
  tentative.Accept(3);
  const auto mask = binding->Allowed(grammar->Start());
  assert(!(*mask)[5]);
  std::vector<float> logits(pieces.size(), -INFINITY);
  logits[4] = 100;
  logits[2] = 0;
  assert(sampler.Sample(logits) == 2);
  logits[5] = 101;
  assert(tentative.Sample(logits) == 5);
  const auto tool = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"value":{"type":"integer","minimum":1,"maximum":5}},
    "required":["value"],"additionalProperties":false})"),
                                            true);
  const auto mixed = JsonConstraint::WithTools(
      plain, {{"score", tool}, {"rating", tool}, {"metadata", plain}}, false);
  assert(Accepts(*mixed, "{\"final\":true}"));
  assert(Accepts(
      *mixed,
      R"(<tool_call>{"name":"score","arguments":{"value":3}}</tool_call>)"));
  assert(!Accepts(
      *mixed,
      R"(<tool_call>{"name":"score","arguments":{"value":6}}</tool_call>)"));
  assert(!Accepts(
      *mixed,
      R"(<tool_call>{"name":"unknown","arguments":{"value":3}}</tool_call>)"));
  assert(Accepts(
      *mixed,
      R"(<tool_call>{"name":"rating","arguments":{"value":4}}</tool_call>)"));
  assert(!Accepts(
      *mixed,
      R"(<tool_call>{"name":"rating","arguments":{"value":0}}</tool_call>)"));
  assert(Accepts(
      *mixed,
      R"(<tool_call>{"name":"metadata","arguments":{"extra":true}}</tool_call>)"));
  const auto required =
      JsonConstraint::WithTools(plain, {{"score", tool}}, true);
  assert(!Accepts(*required, "{\"final\":true}"));
  assert(Accepts(
      *JsonConstraint::WithReasoning(required),
      R"(Use the scoring tool.</think><tool_call>{"name":"score","arguments":{"value":3}}</tool_call>)"));
  const auto automatic =
      JsonConstraint::WithTools(nullptr, {{"score", tool}}, false, true);
  const std::string call =
      R"(<tool_call>{"name":"score","arguments":{"value":3}}</tool_call>)";
  assert(Accepts(*automatic, "Ordinary prose."));
  assert(Accepts(*automatic, "First: " + call + "\n" + call));
  assert(!Accepts(
      *automatic,
      R"(First: <tool_call>{"name":"score","arguments":{"value":6}}</tool_call>)"));
  assert(!Accepts(*automatic,
                  R"(<tool_call>{"name":"other","arguments":{}}</tool_call>)"));
  const auto single =
      JsonConstraint::WithTools(nullptr, {{"score", tool}}, true, false);
  assert(Accepts(*single, call));
  assert(!Accepts(*single, "Ordinary prose."));
  assert(!Accepts(*single, call + call));
  for (const auto format : {Dialect::kQwen, Dialect::kTypedTagged}) {
    const bool qwen = format == Dialect::kQwen;
    const auto arguments = ToolParameters(parse(R"({
      "type":"object","properties":{"value":{"type":"string","const":"42"}},
      "required":["value"],"additionalProperties":false})"),
                                          true, format);
    const std::string native =
        qwen ? "<tool_call>\n<function=record>\n<parameter=value>\n42\n"
               "</parameter>\n</function>\n</tool_call>"
             : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
               "<｜DSML｜parameter name=\"value\" string=\"true\">42"
               "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    for (const bool required : {false, true}) {
      const auto native_grammar = JsonConstraint::WithReasoning(
          WithTools(nullptr, {{"record", arguments}}, required, false, format));
      assert(Accepts(*native_grammar, "Read the file.\n\n" + native));
      assert(Accepts(*native_grammar,
                     "A literal <tool_call> is data.</think>" + native));
      assert(Accepts(*native_grammar, "Example:\n```xml\n" + native +
                                          "\n```\nNow call it.</think>" +
                                          native));
      assert(Accepts(*native_grammar,
                     "Example: ``" + native + "``.</think>" + native));
      // A call glued to a closing fence is a call, constrained like any.
      assert(Accepts(*native_grammar, "Example:\n```xml\nx\n```" + native));
      auto invalid_glued = native;
      invalid_glued.replace(invalid_glued.find("42"), 2, "43");
      assert(!Accepts(*native_grammar,
                      "Example:\n```xml\nx\n```" + invalid_glued));
      auto invalid = native;
      invalid.replace(invalid.find("42"), 2, "43");
      assert(!Accepts(*native_grammar, "Read the file.\n\n" + invalid));
      // Compare the fast reasoning mask against scalar grammar evaluation,
      // including partial/overlapping markers, quoted headers, and tokens that
      // cross from reasoning into invalid tool output.
      const std::vector<ConstraintVocabulary::Piece> pieces{
          {"word"},
          {"\n"},
          {"`"},
          {"~~~\n"},
          {"<"},
          {"</think>"},
          {"think>"},
          {"tool_call>\n<function=record>"},
          {native},
          {invalid},
          {"</think>" + native},
          {"</think>" + invalid},
          {"``" + native + "``"},
          {"<tool_call>\n<tool_call>\n<function="},
          {""},
          {"", true}};
      const ConstraintVocabulary vocabulary(
          pieces.size(), [&](auto id) { return pieces[id]; });
      for (const auto& prefix : std::vector<std::string>{
               "", "Read the file.\n\n", "Example: `literal ", "```xml\n", "<",
               "</", "<tool_call>\n<", "~~~\n", "``" + native, "</think>",
               "Read the file.\n\n" + native}) {
        auto checked = native_grammar->Start();
        for (const unsigned char byte : prefix)
          checked = native_grammar->Advance(checked, byte);
        assert(!checked.empty());
        const auto mask = vocabulary.Allowed(*native_grammar, checked);
        for (std::uint32_t id = 0; id < pieces.size(); ++id)
          assert(bool(mask[id]) ==
                 vocabulary.Allows(*native_grammar, checked, id));
      }
      assert(Accepts(*native_grammar, "Reasoning only.") == !required);
      auto state = native_grammar->Start();
      for (const auto byte : std::string("Read the file.\n\n"))
        state = native_grammar->Advance(state, byte);
      const auto checkpoint = state;
      for (const auto byte : native)
        state = native_grammar->Advance(state, byte);
      assert(native_grammar->Complete(state));
      state = checkpoint;
      for (const auto byte : "</think>" + native)
        state = native_grammar->Advance(state, byte);
      assert(native_grammar->Complete(state));
    }
  }
  const std::vector<std::string> tool_pieces{
      "Hello ",
      "<tool_",
      "call>{\"name\":\"score\",\"arguments\":{\"value\":",
      "3}}</tool_call>",
      "6}}</tool_call>",
      ""};
  auto tool_vocabulary = std::make_shared<ConstraintVocabulary>(
      tool_pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{tool_pieces[i], i == 5};
      });
  auto state = automatic->Start();
  auto allowed = tool_vocabulary->Allowed(*automatic, state);
  assert(allowed[0] && allowed[1] && allowed[5]);
  for (const auto token : {0, 1, 2})
    state = tool_vocabulary->Accept(*automatic, state, token);
  allowed = tool_vocabulary->Allowed(*automatic, state);
  assert(allowed[3] && !allowed[4] && !allowed[5]);
  const auto abandoned = state;
  state = tool_vocabulary->Accept(*automatic, state, 3);
  assert(tool_vocabulary->Allowed(*automatic, state)[5]);
  assert(tool_vocabulary->Allowed(*automatic, abandoned) == allowed);

  std::barrier ready(8);
  std::array<std::shared_ptr<const JsonConstraint>, 8> concurrent;
  {
    std::vector<std::jthread> workers;
    for (std::size_t i = 0; i < concurrent.size(); ++i)
      workers.emplace_back([&, i] {
        ready.arrive_and_wait();
        concurrent[i] = JsonConstraint::WithReasoning(
            JsonConstraint::WithTools(plain, {{"concurrent", tool}}, true));
      });
  }
  for (const auto& grammar : concurrent) {
    assert(grammar == concurrent.front());
    assert(Accepts(
        *grammar,
        R"(Think.</think><tool_call>{"name":"concurrent","arguments":{"value":3}}</tool_call>)"));
  }
}

TEST_CASE("TestAutomaticTools") {
  using Format = Dialect;
  const auto schema = parse(R"({"type":"object","properties":{
    "text":{"type":"string"},"optional":{"type":"integer"}},
    "required":["text"],"additionalProperties":false})");
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const std::string opener =
        format == Format::kQwen ? "<tool_call>" : "<｜DSML｜tool_calls>";
    const std::string call =
        format == Format::kQwen
            ? "\n<function=f>\n<parameter=text>\nalpha\n</parameter>\n"
              "</function>\n</tool_call>"
            : "\n<｜DSML｜invoke name=\"f\">\n"
              "<｜DSML｜parameter name=\"text\" string=\"true\">alpha"
              "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
              "</｜DSML｜tool_calls>";
    const auto automatic =
        WithTools(nullptr, {{"f", ToolParameters(schema, false, format)}},
                  false, true, format);
    for (const bool thinking : {false, true}) {
      const auto grammar =
          thinking ? JsonConstraint::WithReasoning(automatic) : automatic;
      auto binding = std::make_shared<TokenConstraint>();
      binding->grammar = grammar;
      binding->vocabulary =
          std::make_shared<ConstraintVocabulary>(259, [&](std::uint32_t i) {
            return ConstraintVocabulary::Piece{
                i < 256    ? std::string(1, static_cast<char>(i))
                : i == 258 ? opener
                           : "",
                i == 256};
          });
      for (const float temperature : {0.0F, 0.7F, 1.4F}) {
        gufo::sampling::SamplingConfig config{.temperature = temperature,
                                              .top_k = 20,
                                              .top_p = .8F,
                                              .min_p = .05F,
                                              .seed = 41,
                                              .frequency_penalty = .2F,
                                              .presence_penalty = .3F,
                                              .constraint = binding};
        SamplerState sampler(config);
        auto plain = sampler.WithoutConstraint();
        assert(!sampler.NeedsConstraintMask());
        assert(!sampler.CanSelectArgmax('a'));
        assert(sampler.CanSelectArgmax('a', /*penalties_applied=*/true) ==
               (temperature == 0.0F));
        std::vector<float> logits(259, -INFINITY);
        logits['a'] = 1;
        logits['b'] = .8F;
        for (int i = 0; i < 8; ++i) {
          const auto expected = plain.Sample(logits);
          const auto actual = sampler.Sample(logits);
          assert(actual == expected &&
                 sampler.rng_state() == plain.rng_state());
          sampler.Accept(actual);
          plain.Accept(expected);
          assert(!sampler.NeedsConstraintMask());
        }
        auto accept = [&](std::string_view text) {
          for (const unsigned char byte : text)
            sampler.Accept(byte);
        };
        if (thinking) {
          accept("</thi");
          auto saved = sampler;
          accept("nk>");
          assert(!sampler.NeedsConstraintMask());
          sampler = saved;
          accept("nk>");
        }
        auto before_call = sampler;
        sampler.Accept(258);
        assert(sampler.NeedsConstraintMask());
        assert(!sampler.CanSelectArgmax('!', /*penalties_applied=*/true));
        assert(!sampler.CanSelectArgmax(256, /*penalties_applied=*/true));
        accept(call);
        // As in llama.cpp, calls end the output: no text may follow them.
        // Parallel Qwen calls may follow each other; DeepSeek's share a block.
        assert(sampler.NeedsConstraintMask());
        assert(!sampler.CanSelectArgmax('a', /*penalties_applied=*/true));
        if (format == Format::kTypedTagged)
          assert(!sampler.CanSelectArgmax(258, /*penalties_applied=*/true));
        std::vector<float> after_call(259, -INFINITY);
        after_call['a'] = 1;
        after_call[256] = 0;
        auto snapshot = sampler;
        assert(snapshot.Sample(after_call) == 256);
        sampler.Accept(257);  // Empty pieces preserve the ordinary path.
        sampler.Accept(256);  // Natural EOS is allowed without another call.
        sampler = before_call;
        assert(!sampler.NeedsConstraintMask());
        sampler.ResetHistory({});
        assert(!sampler.NeedsConstraintMask());
      }
    }
    // A token can span the trigger and an invalid name. Such a vocabulary
    // must never take the unrestricted sampling fast path.
    auto crossing = std::make_shared<TokenConstraint>();
    crossing->grammar = automatic;
    crossing->vocabulary =
        std::make_shared<ConstraintVocabulary>(2, [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{
              i == 0 ? "text" : opener + "\n<unknown>", false};
        });
    SamplerState sampler({.constraint = crossing});
    assert(sampler.NeedsConstraintMask());
    const std::vector<float> logits{0, 100};
    assert(sampler.Sample(logits) == 0);
  }
}

TEST_CASE("TestNativeTools") {
  using Format = Dialect;
  const auto schema = parse(R"({
    "type":"object","properties":{
      "text":{"type":"string","minLength":1,"maxLength":256},
      "n":{"type":"integer","minimum":1,"maximum":5}},
    "required":["text","n"],"additionalProperties":false})");
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameters = ToolParameters(schema, true, format);
    assert(parameters);
    const auto wrap = [&](std::string_view text, int n, bool reverse = false) {
      const bool qwen = format == Format::kQwen;
      auto argument = [&](std::string name, std::string value, bool string) {
        return qwen ? "<parameter=" + name + ">\n" + value + "\n</parameter>\n"
                    : "<｜DSML｜parameter name=\"" + name + "\" string=\"" +
                          (string ? "true" : "false") + "\">" + value +
                          "</｜DSML｜parameter>\n";
      };
      const auto a = argument("text", std::string(text), true);
      const auto b = argument("n", std::to_string(n), false);
      return (qwen ? "<tool_call>\n<function=f>\n"
                   : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n") +
             (reverse ? b + a : a + b) +
             (qwen ? "</function>\n</tool_call>"
                   : "</｜DSML｜invoke>\n</｜DSML｜tool_calls>");
    };
    const auto grammar =
        WithTools(nullptr, {{"f", parameters}}, true, false, format);
    const auto call = wrap(" <think>literal</think> \"42\" \\\nπ🦉\n ", 3);
    assert(Accepts(*grammar, call));
    assert(Accepts(*grammar, wrap("</tool_call><tool_call>", 3, true)));
    assert(!Accepts(*grammar, wrap("", 3)));
    assert(!Accepts(*grammar, wrap("value", 6)));
    assert(!Accepts(*grammar, "ordinary text"));
    assert(!Accepts(*grammar, call + call));
    const auto parallel =
        WithTools(nullptr, {{"f", parameters}}, true, true, format);
    if (format == Format::kQwen) {
      // A raw value must not absorb a delimiter prefix and let the actual
      // closer complete it across the boundary. Pi's read call otherwise
      // generated two closers, which the native parser correctly rejects.
      assert(!Accepts(*grammar, wrap("archive.txt\n</parameter>", 3)));
      assert(!Accepts(*grammar, wrap("archive.txt\n</parameter>\n", 3)));
      assert(Accepts(*grammar, wrap("archive.txt\n</parameter> literal", 3)));
      assert(Accepts(*grammar, wrap("archive.txt\n", 3)));
      assert(Accepts(*parallel, call + call));
      for (const auto gap : {"", " ", "\n", "\n\n", "\n\t \t", "\n\n   "}) {
        assert(Accepts(*parallel, call + gap));
        assert(Accepts(*parallel, call + gap + call));
      }
      assert(Accepts(*parallel, call + "\n" + std::string(20, '\t')));
      for (const auto gap : {"  ", "\t", "\r\n", "\n\n\n"})
        assert(!Accepts(*parallel, call + gap));
      assert(!Accepts(*parallel, call + "\n" + std::string(21, ' ')));
    } else {
      // As in llama.cpp, parallel DeepSeek calls share one block, which ends
      // the output.
      constexpr std::string_view kOpen = "<｜DSML｜tool_calls>";
      constexpr std::string_view kClose = "\n</｜DSML｜tool_calls>";
      assert(Accepts(*parallel, call.substr(0, call.size() - kClose.size()) +
                                    call.substr(kOpen.size())));
      assert(!Accepts(*parallel, call + call));
    }
    assert(Accepts(*JsonConstraint::WithReasoning(grammar),
                   "Thinking.</think>" + call));
    // Vocabulary masks and speculative copies must agree with byte matching,
    // including at UTF-8, literal-markup and raw-string escape boundaries.
    std::vector<std::string> pieces{"\"42\"", "<think>",      "🦉", "\n",
                                    "\\",     "</parameter>", "",   "abc"};
    for (unsigned byte = 0; byte < 256; ++byte)
      pieces.emplace_back(1, static_cast<char>(byte));
    for (unsigned byte = 0; byte < 256; ++byte)
      pieces.push_back("shared-prefix" +
                       std::string(1, static_cast<char>(byte)));
    const gufo::sampling::ConstraintVocabulary vocabulary(
        pieces.size(), [&](std::uint32_t i) {
          return gufo::sampling::ConstraintVocabulary::Piece{pieces[i], i == 6};
        });
    auto binding = std::make_shared<gufo::sampling::TokenConstraint>();
    binding->grammar = grammar;
    binding->vocabulary =
        std::make_shared<gufo::sampling::ConstraintVocabulary>(vocabulary);
    auto state = grammar->Start();
    for (const unsigned char byte : call) {
      const auto mask = vocabulary.Allowed(*grammar, state);
      assert(*binding->Allowed(state) == mask);
      for (std::uint32_t token = 0; token < pieces.size(); ++token)
        assert(vocabulary.Allows(*grammar, state, token) == bool(mask[token]));
      state = grammar->Advance(state, byte);
    }
    assert(grammar->Complete(state));
  }
  const auto finite = parse(R"({"type":"object",
    "properties":{"text":{"type":"string","enum":["<think>literal</think>"]}},
    "required":["text"],"additionalProperties":false})");
  assert(ToolParameters(finite, true, Format::kQwen));
  const auto ambiguous = parse(R"({"type":"object",
    "properties":{"text":{"type":["string","null"]}},
    "required":["text"],"additionalProperties":false})");
  // As llama.cpp, a strict union admitting strings keeps native raw text
  // instead of moving every tool to a JSON envelope.
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameters = ToolParameters(ambiguous, true, format);
    assert(parameters);
    const auto grammar =
        WithTools(nullptr, {{"f", parameters}}, true, false, format);
    assert(
        Accepts(*grammar, format == Format::kQwen
                              ? "<tool_call>\n<function=f>\n<parameter=text>"
                                "\nnull\n</parameter>\n</function>\n"
                                "</tool_call>"
                              : "<｜DSML｜tool_calls>\n<｜DSML｜invoke "
                                "name=\"f\">\n<｜DSML｜parameter name=\"text\" "
                                "string=\"false\">null</｜DSML｜parameter>\n"
                                "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"));
  }
  const auto delimiter_pattern = parse(R"({"type":"object",
    "properties":{"text":{"type":"string","pattern":"^\\n</parameter>$"}},
    "required":["text"],"additionalProperties":false})");
  assert(Accepts(*JsonConstraint::Compile(delimiter_pattern, true),
                 R"({"text":"\n</parameter>"})"));
  // The pattern needs the native delimiter, so it cannot be enforced; as in
  // llama.cpp the parameter stays raw native text.
  const auto delimited = WithTools(
      nullptr, {{"f", ToolParameters(delimiter_pattern, true, Format::kQwen)}},
      true, false, Format::kQwen);
  assert(Accepts(*delimited,
                 "<tool_call>\n<function=f>\n<parameter=text>\nanything\n"
                 "</parameter>\n</function>\n</tool_call>"));
  for (const std::string name : {" text", "text ", "\ttext", "text\f"}) {
    auto unusual = gufo::json::Value::object();
    unusual["type"] = "object";
    unusual["properties"][name]["type"] = "string";
    unusual["required"] = gufo::json::Value::array();
    unusual["required"].push_back(name);
    unusual["additionalProperties"] = false;
    auto value = gufo::json::Value::object();
    value[name] = "literal";
    assert(Accepts(*JsonConstraint::Compile(unusual, true), value.dump()));
    // As llama.cpp, the name is written literally in native syntax (the
    // parser matches declared names exactly) rather than a JSON envelope.
    const auto qwen = WithTools(
        nullptr, {{"f", ToolParameters(unusual, true, Format::kQwen)}}, true,
        false, Format::kQwen);
    assert(Accepts(*qwen, "<tool_call>\n<function=f>\n<parameter=" + name +
                              ">\nliteral\n</parameter>\n</function>\n"
                              "</tool_call>"));
    assert(!Accepts(*qwen,
                    "<tool_call>\n<function=f>\n</function>\n</tool_call>"));
    assert(ToolParameters(unusual, true, Format::kTypedTagged));
  }
}

TEST_CASE("TestOpenNativeTools") {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameters = OpenToolParameters(format);
    assert(parameters == OpenToolParameters(format));
    const bool qwen = format == Format::kQwen;
    const std::string begin = qwen ? "<tool_call>\n<function=f>\n"
                                   : "<｜DSML｜tool_calls>\n"
                                     "<｜DSML｜invoke name=\"f\">\n";
    const std::string end = qwen ? "</function>\n</tool_call>"
                                 : "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    const auto parameter = [&](std::string_view name, std::string_view value) {
      return qwen ? "<parameter=" + std::string(name) + ">\n" +
                        std::string(value) + "\n</parameter>\n"
                  : "<｜DSML｜parameter name=\"" + std::string(name) +
                        "\" string=\"true\">" + std::string(value) +
                        "</｜DSML｜parameter>\n";
    };
    const auto grammar =
        WithTools(nullptr, {{"f", parameters}}, false, true, format);
    assert(Accepts(*grammar, "No tool is necessary."));
    assert(Accepts(*grammar, begin + end));
    const auto call = begin + parameter("value", "42") +
                      parameter("city name", " é🦉\n\\path\n</tool_call> ") +
                      end;
    assert(Accepts(*grammar, call));
    // DeepSeek parallel calls share one block. As in llama.cpp, calls end
    // the output in both formats.
    assert(Accepts(*grammar, call + "\n" + call) == qwen);
    assert(!Accepts(*grammar, call + " Done."));
    if (!qwen)
      assert(Accepts(*grammar, begin + parameter("value", "42") +
                                   "</｜DSML｜invoke>" +
                                   begin.substr(begin.find('\n')) + end));
    assert(!Accepts(*grammar, begin + parameter(" value", "x") + end));
    assert(!Accepts(*grammar, begin + parameter("value ", "x") + end));
    assert(!Accepts(*grammar, begin + parameter("", "x") + end));
    assert(!Accepts(*grammar, begin + parameter("v>evil", "x") + end));
    assert(!Accepts(*grammar, begin + parameter("value", "\xff") + end));
    if (!qwen) {
      const std::string typed =
          "<｜DSML｜parameter name=\"value\" string=\"false\">";
      assert(Accepts(*grammar, begin + typed +
                                   "{\"count\":7,\"ok\":true,\"values\":[null]}"
                                   "</｜DSML｜parameter>\n" +
                                   end));
      assert(!Accepts(*grammar, begin + typed +
                                    "not JSON"
                                    "</｜DSML｜parameter>\n" +
                                    end));
    }
    auto state = grammar->Start();
    const auto prefix = begin + parameter("value", "alpha");
    for (const unsigned char byte : prefix)
      state = grammar->Advance(state, byte);
    auto replay = state;
    for (const unsigned char byte : end) {
      state = grammar->Advance(state, byte);
      replay = grammar->Advance(replay, byte);
    }
    assert(state == replay && grammar->Complete(state));
  }
}

TEST_CASE("TestNonStrictAgentTools") {
  // Pi's ordinary edit schema omits nested additionalProperties. This must not
  // switch the entire tool set to JSON or alter the model's native chat
  // template.
  const auto schema = parse(R"({"type":"object","properties":{
    "path":{"type":"string"},
    "edits":{"type":"array","items":{"type":"object","properties":{
      "oldText":{"type":"string"},"newText":{"type":"string"}},
      "required":["oldText","newText"]}}},
    "required":["path","edits"],"additionalProperties":false})");
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameters = ToolParameters(schema, false, format);
    assert(parameters);
    const std::string edits =
        R"([{"oldText":"return a - b","newText":"return a + b"}])";
    const std::string call =
        format == Format::kQwen
            ? "<tool_call>\n<function=edit>\n<parameter=path>\ncalc.py\n"
              "</parameter>\n<parameter=edits>\n" +
                  edits + "\n</parameter>\n</function>\n</tool_call>"
            : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"edit\">\n"
              "<｜DSML｜parameter name=\"path\" string=\"true\">calc.py"
              "</｜DSML｜parameter>\n"
              "<｜DSML｜parameter name=\"edits\" string=\"false\">" +
                  edits +
                  "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                  "</｜DSML｜tool_calls>";
    for (const bool required : {false, true}) {
      const auto grammar =
          WithTools(nullptr, {{"edit", parameters}}, required, false, format);
      assert(Accepts(*grammar, call));
      assert(!Accepts(*grammar, call.substr(0, call.size() - 1)));
      assert(Accepts(*grammar, "No edit is needed.") == !required);
      const std::string empty =
          format == Format::kQwen
              ? "<tool_call>\n<function=edit>\n</function>\n</tool_call>"
              : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"edit\">\n"
                "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
      assert(!Accepts(*grammar, empty));
      auto wrong_type = call;
      wrong_type.replace(wrong_type.find(edits), edits.size(), "false");
      assert(!Accepts(*grammar, wrong_type));
      for (const char* invalid :
           {R"([{}])", R"([{"oldText":"a"}])",
            R"([{"oldText":"a","newText":42}])",
            R"([{"oldText":"a","newText":"b","oldText":42}])",
            R"([{"oldText":"a","newText":"b","\u006fldText":42}])"}) {
        auto nested = call;
        nested.replace(nested.find(edits), edits.size(), invalid);
        assert(!Accepts(*grammar, nested));
      }
      // #304: preserve multiline edits through JSON escapes. Raw controls in
      // an array's string must be excluded during generation, before parsing.
      auto multiline = call;
      multiline.replace(
          multiline.find(edits), edits.size(),
          R"([{"oldText":"a,\n  b","newText":"a,\n\tJSX,\n  b"}])");
      assert(Accepts(*grammar, multiline));
      auto raw_controls = call;
      raw_controls.replace(
          raw_controls.find(edits), edits.size(),
          "[{\"oldText\":\"a,\n  b\",\"newText\":\"a,\n\tJSX,\n  b\"}]");
      assert(!Accepts(*grammar, raw_controls));
      auto extra = call;
      extra.replace(extra.find(edits), edits.size(),
                    R"([{"oldText":"a","newText":"b","note":{"line":3}}])");
      assert(!Accepts(*grammar, extra));
      auto missing = call;
      const auto edits_begin = missing.find(
          format == Format::kQwen ? "<parameter=edits>"
                                  : "<｜DSML｜parameter name=\"edits\"");
      const std::string close =
          format == Format::kQwen ? "</parameter>\n" : "</｜DSML｜parameter>\n";
      missing.erase(edits_begin, missing.find(close, edits_begin) +
                                     close.size() - edits_begin);
      assert(!Accepts(*grammar, missing));
      auto unknown = call;
      unknown.replace(unknown.find("edit"), 4, "undeclared");
      assert(!Accepts(*grammar, unknown));
    }
    bool rejected = false;
    try {
      (void)ToolParameters(schema, true, format);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
    // A literal holding the native closing delimiter cannot be written in
    // native tags. As llama.cpp, the call stays native and the string raw,
    // while the neighbor keeps its nested requirements.
    auto ambiguous = schema;
    ambiguous["properties"]["path"]["const"] = format == Format::kQwen
                                                   ? "a\n</parameter>\nb"
                                                   : "a</｜DSML｜parameter>b";
    const auto delimited =
        WithTools(nullptr, {{"edit", ToolParameters(ambiguous, false, format)}},
                  true, false, format);
    assert(Accepts(*delimited, call));
    auto delimited_nested = call;
    delimited_nested.replace(delimited_nested.find(edits), edits.size(),
                             R"([{"oldText":"a"}])");
    assert(!Accepts(*delimited, delimited_nested));
    // Unsupported root annotations do not relax supported nested requirements.
    auto annotated = schema;
    annotated["unevaluatedProperties"] = true;
    annotated["properties"]["edits"]["x-client-extension"] = true;
    annotated["properties"]["edits"]["items"]["unevaluatedProperties"] = true;
    const auto annotated_parameters = ToolParameters(annotated, false, format);
    // Root wildcards cannot preserve arbitrary JSON types in Qwen's tags. As
    // llama.cpp, Qwen then generates only the declared parameters.
    assert(annotated_parameters);
    const auto annotated_call = WithTools(
        nullptr, {{"edit", annotated_parameters}}, true, false, format);
    assert(Accepts(*annotated_call, call));
    if (format == Format::kQwen) {
      auto wildcard = call;
      wildcard.insert(wildcard.find("</function>"),
                      "<parameter=extra>\n1\n</parameter>\n");
      assert(!Accepts(*annotated_call, wildcard));
    }
    const auto annotated_json = ToolParameters(annotated, false, Format::kJson);
    assert(Accepts(*annotated_json,
                   R"({"path":"a","edits":[{"oldText":"a","newText":"b"}]})"));
    auto referenced = parse(R"({"$ref":"#/$defs/edit","$defs":{}})");
    referenced["$defs"]["edit"] = schema;
    const auto referenced_parameters =
        ToolParameters(referenced, false, format);
    assert(referenced_parameters);
    const auto referenced_call = WithTools(
        nullptr, {{"edit", referenced_parameters}}, true, false, format);
    assert(Accepts(*referenced_call, call));
    for (const char* invalid : {R"([{}])", R"([{"oldText":"a"}])",
                                R"([{"oldText":"a","newText":42}])"}) {
      auto nested = call;
      nested.replace(nested.find(edits), edits.size(), invalid);
      assert(!Accepts(*annotated_call, nested));
      assert(!Accepts(*annotated_json,
                      std::string(R"({"path":"a","edits":)") + invalid + "}"));
      assert(!Accepts(*referenced_call, nested));
    }
  }
  // Best-effort reference handling must remain bounded too.
  const auto cyclic = parse(R"({"$ref":"#","type":"object"})");
  assert(ToolParameters(cyclic, false, Format::kQwen));
  assert(ToolParameters(cyclic, false, Format::kJson));

  // Open-object support belongs to non-strict tools, never strict response
  // schemas. Both native and JSON fallback arguments retain nested schemas.
  const auto json = ToolParameters(schema, false, Format::kJson);
  assert(Accepts(*json,
                 R"({"path":"a","edits":[{"oldText":"a","newText":"b"}]})"));
  assert(!Accepts(*json, R"({"path":"a","edits":[{}]})"));
  bool rejected = false;
  try {
    (void)JsonConstraint::Compile(schema, false);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  // Additional-property schemas and escaped/metacharacter keys must not
  // weaken the declared property rules. The key matcher sees decoded Unicode.
  const auto extras = parse(R"({
    "type":"object","properties":{"value":{"type":"object",
      "properties":{"a.b":{"type":"integer"},"😀":{"type":"string"}},
      "required":["a.b","😀"],"additionalProperties":{"type":"boolean"}}},
    "required":["value"],"additionalProperties":false})");
  const auto extra_json = ToolParameters(extras, false, Format::kJson);
  assert(Accepts(*extra_json, R"({"value":{"a.b":3,"😀":"x","other":true}})"));
  assert(Accepts(*extra_json, R"({"value":{"a.b":3,"😀":"x","aXb":false}})"));
  for (const char* invalid :
       {R"({"value":{"a.b":3,"😀":"x","other":1}})",
        R"({"value":{"a.b":3,"😀":"x","a.b":false}})",
        R"({"value":{"a.b":3,"😀":"x","a\u002eb":false}})",
        R"({"value":{"a.b":3,"😀":"x","\ud83d\ude00":false}})"})
    assert(!Accepts(*extra_json, invalid));
  auto finite = extras;
  finite["properties"]["value"]["enum"] = parse(
      R"([{"a.b":3,"😀":"x","other":true},{"a.b":3,"😀":"x","other":42}])");
  const auto finite_json = ToolParameters(finite, false, Format::kJson);
  assert(Accepts(*finite_json, R"({"value":{"a.b":3,"😀":"x","other":true}})"));
  assert(!Accepts(*finite_json, R"({"value":{"a.b":3,"😀":"x","other":42}})"));
}

TEST_CASE("TestUntypedNonStrictTools") {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const bool qwen = format == Format::kQwen;
    const std::string begin =
        qwen ? "<tool_call>\n<function=record>\n"
             : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n";
    const std::string end = qwen ? "</function>\n</tool_call>"
                                 : "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    const std::string value =
        qwen ? "<parameter=value>\nalpha\n</parameter>\n"
             : "<｜DSML｜parameter name=\"value\" string=\"true\">alpha"
               "</｜DSML｜parameter>\n";
    for (
        const auto text :
        {R"({"type":"object","additionalProperties":true})",
         R"({"type":"object","unevaluatedProperties":true})",
         R"({"type":"object","additionalProperties":true,"dependentRequired":{"a":["b"]}})",
         R"({"type":"object","properties":{},"additionalProperties":true})",
         R"({"type":"object","properties":{},"additionalProperties":false,"unevaluatedProperties":true})"}) {
      const auto parameters = ToolParameters(parse(text), false, format);
      assert(parameters);
      const auto grammar =
          WithTools(nullptr, {{"record", parameters}}, false, false, format);
      assert(Accepts(*grammar, begin + value + end));
      assert(Accepts(*grammar, begin + end));
      const auto final_answer = JsonConstraint::Compile(
          parse(
              R"({"type":"object","properties":{"done":{"type":"boolean","const":true}},
                    "required":["done"],"additionalProperties":false})"),
          false);
      const auto combined = WithTools(final_answer, {{"record", parameters}},
                                      false, false, format);
      assert(Accepts(*combined, R"({"done":true})"));
      assert(!Accepts(*combined, R"({"done":false})"));
      assert(!Accepts(*combined, R"({"other":true})"));
      assert(Accepts(*combined, begin + value + end));
    }
    // A genuinely closed empty schema still describes a zero-argument tool.
    for (const auto text :
         {R"({"type":"object","properties":{},"additionalProperties":false})",
          R"({"type":"object","unevaluatedProperties":false})", R"({})"}) {
      const auto parameters = ToolParameters(parse(text), false, format);
      assert(parameters);
      const auto grammar =
          WithTools(nullptr, {{"record", parameters}}, true, false, format);
      assert(Accepts(*grammar, begin + end));
      assert(!Accepts(*grammar, begin + value + end));
      const auto json = ToolParameters(parse(text), false, Format::kJson);
      assert(Accepts(*json, "{}"));
      assert(!Accepts(*json, R"({"value":"alpha"})"));
    }
    // Open properties do not erase exact finite values or typed extras.
    for (
        const auto text :
        {R"({"type":"object","additionalProperties":true,"const":{"value":"alpha"}})",
         R"({"type":"object","const":{"value":"alpha"}})",
         R"({"type":"object","enum":[{"value":"alpha"}],"unevaluatedProperties":true})",
         R"({"type":"object","additionalProperties":true,"const":{"value":"alpha"},"unevaluatedProperties":true})",
         R"({"type":"object","additionalProperties":true,"enum":[{"value":"alpha"}]})",
         R"({"type":"object","additionalProperties":{"type":"string"}})"}) {
      const auto schema = parse(text);
      // No declared properties: as in llama.cpp the call stays native and
      // takes no arguments.
      const auto native = WithTools(
          nullptr, {{"record", ToolParameters(schema, false, format)}}, true,
          false, format);
      assert(Accepts(*native, begin + end));
      assert(!Accepts(*native, begin + value + end));
      const auto json = ToolParameters(schema, false, Format::kJson);
      assert(Accepts(*json, R"({"value":"alpha"})"));
      assert(!Accepts(*json, R"({"value":42})"));
    }
  }
  // Best effort reads an array without items as any values, so the rest of
  // the tool's schema still holds instead of falling back to any object.
  const auto untyped_array = parse(R"({"type":"object","properties":{
    "text":{"type":"string","const":"alpha"},"values":{"type":"array"}},
    "required":["text","values"],"additionalProperties":false})");
  const auto json = ToolParameters(untyped_array, false, Format::kJson);
  assert(Accepts(*json, R"({"text":"alpha","values":[1,"x",null,{"k":[]}]})"));
  assert(!Accepts(*json, R"({"text":"beta","values":[]})"));
  assert(!Accepts(*json, R"({"values":[]})"));
  assert(!Accepts(*json, R"({"text":"alpha","values":[],"other":1})"));
  bool rejected = false;
  try {
    (void)ToolParameters(untyped_array, true, Format::kJson);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

TEST_CASE("TestMixedBestEffortToolRoutes") {
  using Format = Dialect;
  const auto call = [](Format format, std::string_view name,
                       std::string_view value, bool string = true) {
    return format == Format::kQwen
               ? "<tool_call>\n<function=record>\n<parameter=" +
                     std::string(name) + ">\n" + std::string(value) +
                     "\n</parameter>\n</function>\n</tool_call>"
               : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
                 "<｜DSML｜parameter name=\"" +
                     std::string(name) + "\" string=\"" +
                     (string ? "true" : "false") + "\">" + std::string(value) +
                     "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                     "</｜DSML｜tool_calls>";
  };
  for (
      const auto text :
      {R"({"type":"object","unevaluatedProperties":true})",
       R"({"type":"object","oneOf":[{"properties":{"a":{"type":"string"}},"required":["a"]}]})",
       R"({"type":"object","allOf":[{"properties":{"a":{"type":"string"}},"required":["a"]}]})"}) {
    const auto json = ToolParameters(parse(text), false, Format::kJson);
    assert(json && Accepts(*json, R"({"a":"x"})"));
  }
  for (
      const auto text :
      {R"({"$schema":"http://json-schema.org/draft-07/schema#","$id":"urn:record","$comment":"annotation",
            "$ref":"#/definitions/A","definitions":{"A":{"type":"object",
            "properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}}})",
       R"({"type":"object","$ref":"#/$defs/A","$defs":{"A":{"type":"object",
            "properties":{"a":{"type":"string"}},"required":["a"]}}})",
       R"({"$ref":"#/$defs/A","default":{"a":"x"},"examples":[{"a":"x"}],
            "$defs":{"A":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}})",
       R"({"type":"object","properties":{"a":{"type":"string","format":"uri","minLength":1}},
            "required":["a"],"additionalProperties":false})"}) {
    for (const auto format :
         {Format::kQwen, Format::kTypedTagged, Format::kJson}) {
      const auto parameters = ToolParameters(parse(text), false, format);
      assert(parameters);
      if (format == Format::kJson) {
        assert(Accepts(*parameters, R"({"a":"x"})"));
        assert(!Accepts(*parameters, "{}"));
      } else {
        const auto grammar =
            WithTools(nullptr, {{"record", parameters}}, true, false, format);
        assert(Accepts(*grammar, call(format, "a", "x")));
        assert(!Accepts(*grammar, call(format, "other", "x")));
      }
    }
  }
  const auto nested =
      parse(R"({"type":"object","properties":{"m":{"type":"object",
    "patternProperties":{"^k":{"type":"integer"}},"additionalProperties":false}},
    "required":["m"]})");
  for (const auto format :
       {Format::kQwen, Format::kTypedTagged, Format::kJson}) {
    const auto parameters = ToolParameters(nested, false, format);
    assert(parameters);
    if (format == Format::kJson) {
      assert(Accepts(*parameters, R"({"m":{"k1":1}})"));
      assert(!Accepts(*parameters, "{}"));
    } else {
      const auto grammar =
          WithTools(nullptr, {{"record", parameters}}, true, false, format);
      assert(Accepts(*grammar, call(format, "m", R"({"k1":1})", false)));
    }
  }
  auto finite = nested;
  finite["const"] = parse(R"({"m":{"k1":1}})");
  const auto finite_json = ToolParameters(finite, false, Format::kJson);
  assert(Accepts(*finite_json, R"({"m":{"k1":1}})"));
  assert(!Accepts(*finite_json, R"({"m":{}})"));
  for (
      const auto text :
      {R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],
            "patternProperties":{"^x_":{"type":"string"}}})",
       R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],
            "dependentSchemas":{"a":{"properties":{"x_b":{"type":"string"}}}}})",
       R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],
            "additionalProperties":true})"}) {
    for (const auto format :
         {Format::kQwen, Format::kTypedTagged, Format::kJson}) {
      const auto parameters = ToolParameters(parse(text), false, format);
      assert(parameters);
      if (format == Format::kQwen) {
        // Qwen tags cannot type wildcard values. As llama.cpp, only declared
        // parameters are generated and the call stays native.
        const auto grammar =
            WithTools(nullptr, {{"record", parameters}}, true, false, format);
        auto with_extra = call(format, "a", "1");
        with_extra.insert(with_extra.find("</function>"),
                          "<parameter=x_b>\n2\n</parameter>\n");
        assert(Accepts(*grammar, call(format, "a", "1")));
        assert(!Accepts(*grammar, with_extra));
        assert(!Accepts(*grammar, call(format, "x_b", "2")));
        continue;
      }
      if (format == Format::kJson) {
        assert(Accepts(*parameters, R"({"a":"1","x_b":"2"})"));
        assert(!Accepts(*parameters, R"({"a":1,"x_b":"2"})"));
        assert(!Accepts(*parameters, R"({"x_b":"2"})"));
        assert(!Accepts(*parameters, R"({"a":"1","a":2})"));
      } else {
        const auto grammar =
            WithTools(nullptr, {{"record", parameters}}, true, false, format);
        auto both = call(format, "a", "1");
        const auto extra =
            format == Format::kQwen
                ? "<parameter=x_b>\n2\n</parameter>\n"
                : "<｜DSML｜parameter name=\"x_b\" string=\"true\">2"
                  "</｜DSML｜parameter>\n";
        const auto offset = both.find(
            format == Format::kQwen ? "</function>" : "</｜DSML｜invoke>");
        both.insert(offset, extra);
        assert(Accepts(*grammar, both));
        assert(!Accepts(*grammar, call(format, "x_b", "2")));
        auto duplicate = both;
        duplicate.replace(duplicate.find("x_b"), 3, "a");
        assert(!Accepts(*grammar, duplicate));
      }
    }
  }
  // Non-strict unions keep native framing, as in llama.cpp. A JSON envelope
  // would contradict the template and the native calls in history (#383).
  // Qwen admits raw text for a union with strings; DeepSeek's string flag
  // selects raw text or the typed JSON alternatives.
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto nullable = parse(R"({"type":"object","properties":{"a":{
      "anyOf":[{"type":"string"},{"type":"null"}]}},"required":["a"]})");
    const auto parameters = ToolParameters(nullable, false, format);
    assert(parameters);
    const auto grammar =
        WithTools(nullptr, {{"record", parameters}}, true, false, format);
    assert(Accepts(*grammar, call(format, "a", "null", false)));
    assert(Accepts(*grammar, call(format, "a", "#include \"a.h\"\nx")));
    assert(!Accepts(*grammar, call(format, "b", "x")));
    if (format == Format::kTypedTagged)
      assert(!Accepts(*grammar, call(format, "a", "x", false)));
    // Strict unions keep native framing too; llama.cpp has no strict mode
    // and the parser types the value against the schema.
    auto closed = nullable;
    closed["additionalProperties"] = false;
    const auto strict_grammar =
        WithTools(nullptr, {{"record", ToolParameters(closed, true, format)}},
                  true, false, format);
    assert(Accepts(*strict_grammar, call(format, "a", "null", false)));
    assert(Accepts(*strict_grammar, call(format, "a", "text")));
    assert(!Accepts(*strict_grammar, call(format, "b", "x")));
    const auto json = ToolParameters(nullable, false, Format::kJson);
    assert(Accepts(*json, R"({"a":null})"));
    assert(Accepts(*json, R"({"a":"null"})"));
    // Finite string alternatives and untyped values are text; a union
    // without strings keeps its JSON value constraint inside the tag.
    const auto agent = parse(R"({"type":"object","properties":{
      "query":{"type":"string"},
      "provider":{"anyOf":[{"type":"string","const":"brave"},
                           {"type":"string","const":"exa"}]},
      "args":{"anyOf":[{"type":"string"},
                       {"type":"object","additionalProperties":true}]},
      "extra":{"description":"anything"},
      "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}}})");
    const auto tools = ToolParameters(agent, false, format);
    assert(tools);
    const auto agent_grammar =
        WithTools(nullptr, {{"record", tools}}, true, false, format);
    assert(Accepts(*agent_grammar, call(format, "query", "a \"quoted\" b")));
    assert(Accepts(*agent_grammar, call(format, "provider", "exa")));
    assert(Accepts(*agent_grammar, call(format, "extra", "x")));
    assert(Accepts(*agent_grammar, call(format, "limit", "3", false)));
    assert(Accepts(*agent_grammar, call(format, "limit", "null", false)));
    assert(!Accepts(*agent_grammar, call(format, "limit", "x", false)));
  }
  // Ignoring a numeric format annotation must retain supported bounds.
  const auto integer = parse(R"({"type":"object","properties":{"a":{
    "type":"integer","format":"int32","minimum":5,"maximum":10}},
    "required":["a"]})");
  for (const auto format :
       {Format::kQwen, Format::kTypedTagged, Format::kJson}) {
    const auto parameters = ToolParameters(integer, false, format);
    assert(parameters);
    if (format == Format::kJson) {
      assert(Accepts(*parameters, R"({"a":5})"));
      assert(!Accepts(*parameters, R"({"a":4})"));
    } else {
      const auto grammar =
          WithTools(nullptr, {{"record", parameters}}, true, false, format);
      assert(Accepts(*grammar, call(format, "a", "5", false)));
      assert(!Accepts(*grammar, call(format, "a", "4", false)));
    }
  }
}

TEST_CASE("TestToolSchemaSafety") {
  using Format = Dialect;
  const auto ordinary = parse(R"({"type":"object","properties":{
    "value":{"type":"string","const":"alpha"}},"required":["value"],
    "additionalProperties":false})");
  const auto uri = parse(R"({"type":"object","properties":{
    "url":{"type":"string","format":"uri"}},"required":["url"]})");
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    // As in llama.cpp, a required call uses the same native arguments as an
    // automatic one, whatever annotations the schema carries.
    assert(ToolParameters(ordinary, false, format));
    assert(ToolParameters(uri, false, format));
    const auto required =
        WithTools(nullptr, {{"record", ToolParameters(uri, false, format)}},
                  true, false, format);
    assert(Accepts(*required,
                   format == Format::kQwen
                       ? "<tool_call>\n<function=record>\n<parameter=url>\n"
                         "https://a.b\n</parameter>\n</function>\n</tool_call>"
                       : "<｜DSML｜tool_calls>\n<｜DSML｜invoke "
                         "name=\"record\">\n<｜DSML｜parameter name=\"url\" "
                         "string=\"true\">https://a.b</｜DSML｜parameter>\n"
                         "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"));
  }
  for (
      const auto text :
      {R"({"type":"object","properties":{"x":{"type":"integer","minimum":5,"maximum":2}},"required":["x"]})",
       R"({"type":"object","properties":{"x":{"$ref":"#"}},"required":["x"]})",
       R"({"$ref":"#"})"}) {
    const auto schema = parse(text);
    // Unsatisfiable or recursive guidance cannot be enforced; the value stays
    // a generic native argument instead of switching to a JSON envelope. A
    // cyclic root declares no properties, so as llama.cpp it takes none.
    const bool declared = schema.contains("properties");
    for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
      const auto grammar = WithTools(
          nullptr, {{"record", ToolParameters(schema, false, format)}}, true,
          false, format);
      assert(Accepts(*grammar, format == Format::kQwen
                                   ? "<tool_call>\n<function=record>\n</"
                                     "function>\n</tool_call>"
                                   : "<｜DSML｜tool_calls>\n<｜DSML｜invoke "
                                     "name=\"record\">\n</｜DSML｜invoke>\n</"
                                     "｜DSML｜tool_calls>") == !declared);
      assert(Accepts(*grammar,
                     format == Format::kQwen
                         ? "<tool_call>\n<function=record>\n<parameter=x>\n5\n"
                           "</parameter>\n</function>\n</tool_call>"
                         : "<｜DSML｜tool_calls>\n<｜DSML｜invoke "
                           "name=\"record\">\n<｜DSML｜parameter name=\"x\" "
                           "string=\"false\">5</｜DSML｜parameter>\n"
                           "</｜DSML｜invoke>\n</｜DSML｜tool_calls>") ==
             declared);
    }
    const auto json = ToolParameters(schema, false, Format::kJson);
    assert(json && Accepts(*json, R"({"x":5})"));
  }

  // Optional impossible branches are pruned rather than admitting dead
  // prefixes. The remaining native call must still have a finite completion.
  const auto optional = parse(R"({"type":"object","properties":{
    "x":{"type":"integer","minimum":5,"maximum":2},
    "y":{"type":"string","const":"ok"}},"required":["y"],
    "additionalProperties":false})");
  const auto parameters = ToolParameters(optional, false, Format::kQwen);
  assert(parameters);
  const auto native =
      WithTools(nullptr, {{"record", parameters}}, true, false, Format::kQwen);
  assert(Accepts(
      *native,
      "<tool_call>\n<function=record>\n<parameter=y>\nok\n</parameter>\n"
      "</function>\n</tool_call>"));
  auto state = native->Start();
  for (unsigned char byte :
       std::string("<tool_call>\n<function=record>\n<parameter=x>\n"))
    state = native->Advance(state, byte);
  assert(state.empty());

  for (
      const auto extension :
      {R"({"patternProperties":{"^payload$":{"type":"integer"}}})",
       R"({"if":{"properties":{"kind":{"const":"x"}}},"then":{"properties":{"payload":{"type":"integer"}},"required":["payload"]}})",
       R"({"if":{"properties":{"kind":{"const":"y"}}},"else":{"properties":{"payload":{"type":"integer"}},"required":["payload"]}})",
       R"({"dependencies":{"kind":{"properties":{"payload":{"type":"integer"}},"required":["payload"]}}})"}) {
    auto schema = parse(extension);
    schema["type"] = "object";
    schema["properties"] = parse(R"({"kind":{"type":"string"}})");
    schema["required"] = parse(R"(["kind"])");
    // Qwen stays native and, as llama.cpp, generates only the root object's
    // declared names; branch keywords declare none.
    const auto qwen = WithTools(
        nullptr, {{"record", ToolParameters(schema, false, Format::kQwen)}},
        true, false, Format::kQwen);
    assert(Accepts(*qwen,
                   "<tool_call>\n<function=record>\n<parameter=kind>\nx\n"
                   "</parameter>\n</function>\n</tool_call>"));
    assert(!Accepts(*qwen,
                    "<tool_call>\n<function=record>\n<parameter=kind>\nx\n"
                    "</parameter>\n<parameter=payload>\n1\n</parameter>\n"
                    "</function>\n</tool_call>"));
    const auto json = ToolParameters(schema, false, Format::kJson);
    for (const auto value : {"1", "true", "null", "[1]", R"({"x":1})"}) {
      // Unsupported branches remain guidance. Types that the model chooses
      // must reach the HTTP parser intact, rather than becoming raw strings.
      assert(Accepts(*json,
                     std::string(R"({"kind":"x","payload":)") + value + "}"));
    }
    assert(!Accepts(*json, R"({"kind":1,"payload":1})"));
    assert(!Accepts(*json, R"({"payload":1})"));
    const auto ds = ToolParameters(schema, false, Format::kTypedTagged);
    assert(ds);
  }
  const auto metadata = parse(R"({"type":"object","properties":{
    "edits":{"type":"array","items":{"type":"object","properties":{
      "oldText":{"type":"string"},"newText":{"type":"string"},"metadata":{}},
      "required":["oldText","newText"]}}},"required":["edits"]})");
  const auto json = ToolParameters(metadata, false, Format::kJson);
  assert(Accepts(
      *json,
      R"({"edits":[{"oldText":"a","newText":"b","metadata":{"x":1}}]})"));
  assert(!Accepts(*json, R"({"edits":[{}]})"));
  assert(!Accepts(*json, R"({"edits":[{"oldText":1,"newText":"b"}]})"));
  for (const auto format : {Format::kQwen, Format::kTypedTagged})
    assert(ToolParameters(metadata, false, format));
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto required = WithTools(
        nullptr, {{"record", ToolParameters(metadata, false, format)}}, true,
        false, format);
    const std::string edits =
        R"([{"oldText":"a","newText":"b","metadata":{"x":1}}])";
    const auto call =
        format == Format::kQwen
            ? "<tool_call>\n<function=record>\n<parameter=edits>\n" + edits +
                  "\n</parameter>\n</function>\n</tool_call>"
            : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
              "<｜DSML｜parameter name=\"edits\" string=\"false\">" +
                  edits +
                  "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                  "</｜DSML｜tool_calls>";
    assert(Accepts(*required, call));
    auto missing = call;
    missing.replace(missing.find(edits), edits.size(), R"([{}])");
    assert(!Accepts(*required, missing));
  }
}

// llama.cpp common/parsers/qwen3-coder.cpp and deepseek.cpp keep native call
// syntax for every schema: strings are raw text and other values follow their
// schema as far as it is supported. No schema, tool choice or strict flag may
// move a native model to a JSON envelope (#383, #438).
TEST_CASE("TestNativeToolSchemaMatrix") {
  using Format = Dialect;
  struct Property {
    const char* schema;
    const char* value;
    bool string;
    const char* rejected;  // A value the native grammar must still refuse.
  };
  const std::vector<Property> properties{
      {R"({"type":"string"})", "plain \"text\"\n<b>", true, nullptr},
      {R"({"type":"string","pattern":"^[0-9]{4}$"})", "not a year", true,
       nullptr},
      {R"({"type":"string","format":"uri"})", "https://example.com", true,
       nullptr},
      {R"({"type":"string","default":"x","examples":["y"],"deprecated":true,"nullable":true,"title":"T"})",
       "x", true, nullptr},
      {R"({"type":"string","enum":["red","blue"]})", "red", true, nullptr},
      {R"({"type":"string","minLength":2})", "ab", true, nullptr},
      {R"({"type":"integer","exclusiveMinimum":0,"maximum":9007199254740991})",
       "240000", false, "x"},
      {R"({"type":"integer","minimum":5,"maximum":2})", "5", false, nullptr},
      {R"({"type":"boolean"})", "true", false, "yes"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "free text", true,
       nullptr},
      {R"({"anyOf":[{"type":"integer"},{"type":"null"}]})", "3", false, "x"},
      {R"({"allOf":[{"type":"string"},{"minLength":1}]})", "text", true,
       nullptr},
      {R"({"allOf":[{"type":"integer"},{"minimum":1}]})", "2", false, "x"},
      {R"({"not":{"type":"null"}})", "anything", true, nullptr},
      {R"({"type":["string","null"]})", "text", true, nullptr},
      {R"({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]})",
       R"({"x": 1})", false, "x"},
      {R"({"type":"array","items":{"type":"object","properties":{"k":{"type":"string"}},"required":["k"]}})",
       R"([{"k": "v"}])", false, "[{}]"},
      {R"({"$ref":"#/$defs/S"})", "referenced", true, nullptr},
      {R"({})", "untyped", true, nullptr},
      {R"({"if":{"type":"string"},"then":{"minLength":1}})", "conditional",
       true, nullptr},
  };
  // Roots marked open admit extra names, which only DeepSeek's typed string
  // flag can carry; Qwen generates declared names only, as llama.cpp.
  const std::vector<std::pair<const char*, bool>> roots{
      {R"({"type":"object"})", false},
      {R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","additionalProperties":false})",
       false},
      {R"({"type":"object","additionalProperties":true})", true},
      {R"({"type":"object","patternProperties":{"^x_":{"type":"integer"}}})",
       true},
      {R"({"type":"object","if":{"required":["v"]},"then":{"required":["v"]}})",
       true},
      {R"({"type":"object","unevaluatedProperties":true,"title":"Args","description":"d"})",
       true},
  };
  std::size_t checked = 0;
  for (const auto& [root_text, open] : roots) {
    for (const auto& property : properties) {
      auto schema = parse(root_text);
      schema["properties"] = gufo::json::Value::object();
      schema["properties"]["v"] = parse(property.schema);
      schema["properties"]["other"] = parse(R"({"type":"string"})");
      schema["required"] = parse(R"(["v"])");
      schema["$defs"] = parse(R"({"S":{"type":"string"}})");
      for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
        const bool qwen = format == Format::kQwen;
        const auto argument = [&](std::string_view name, std::string_view value,
                                  bool string) {
          return qwen ? "<parameter=" + std::string(name) + ">\n" +
                            std::string(value) + "\n</parameter>\n"
                      : "<｜DSML｜parameter name=\"" + std::string(name) +
                            "\" string=\"" + (string ? "true" : "false") +
                            "\">" + std::string(value) +
                            "</｜DSML｜parameter>\n";
        };
        const auto call = [&](const std::string& arguments) {
          return (qwen
                      ? "<tool_call>\n<function=t>\n"
                      : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"t\">\n") +
                 arguments +
                 (qwen ? "</function>\n</tool_call>"
                       : "</｜DSML｜invoke>\n</｜DSML｜tool_calls>");
        };
        for (const bool strict : {false, true}) {
          for (const bool required : {false, true}) {
            std::shared_ptr<const JsonConstraint> parameters;
            try {
              parameters = ToolParameters(schema, strict, format);
            } catch (const std::invalid_argument&) {
              // Only an impossible or unsupported strict schema is rejected.
              assert(strict);
              continue;
            }
            assert(parameters && "a native model never uses a JSON envelope");
            const auto grammar = WithTools(nullptr, {{"t", parameters}},
                                           required, false, format);
            const auto value = argument("v", property.value, property.string);
            if (!Accepts(*grammar, call(value)))
              std::cerr << "value refused: root=" << root_text
                        << " v=" << property.schema << " qwen=" << qwen
                        << " strict=" << strict << "\n";
            assert(Accepts(*grammar, call(value)));
            assert(
                Accepts(*grammar, call(argument("other", "o", true) + value)));
            if (Accepts(*grammar, call(argument("other", "o", true))))
              std::cerr << "missing required accepted: root=" << root_text
                        << " v=" << property.schema << " qwen=" << qwen
                        << " strict=" << strict << " required=" << required
                        << "\n";
            assert(!Accepts(*grammar, call(argument("other", "o", true))));
            // Undeclared names are never generated for Qwen, strict tools or
            // closed roots; DeepSeek's typed string flag may carry them for an
            // open root, as its native ToolParameters already admits.
            if (qwen || strict || !open) {
              if (Accepts(*grammar, call(value + argument("zz", "1", true))))
                std::cerr << "undeclared accepted: root=" << root_text
                          << " v=" << property.schema << " qwen=" << qwen
                          << " strict=" << strict << "\n";
              assert(
                  !Accepts(*grammar, call(value + argument("zz", "1", true))));
            }
            if (property.rejected &&
                Accepts(*grammar, call(argument("v", property.rejected,
                                                property.string))))
              std::cerr << "rejected value accepted: root=" << root_text
                        << " v=" << property.schema << " qwen=" << qwen
                        << " strict=" << strict << "\n";
            if (property.rejected)
              assert(!Accepts(*grammar, call(argument("v", property.rejected,
                                                      property.string))));
            ++checked;
          }
        }
      }
    }
  }
  assert(checked >= roots.size() * properties.size() * 2 * 2);
}

// Verdicts of llama.cpp's own Qwen3-Coder and DeepSeek tool grammars (GBNF
// engine, tool_choice required) for 86 schemas x 4 outputs. Every difference
// is recorded with its reason. tools/llama_parity regenerates the fixture.
TEST_CASE("TestLlamaCppToolGrammarGoldens") {
  using Format = JsonConstraint::ToolFormat;
  std::ifstream in(GUFO_LLAMA_TOOL_GRAMMAR_GOLDENS);
  assert(in && "llama.cpp tool grammar goldens are present");
  const auto fixture =
      parse(std::string(std::istreambuf_iterator<char>(in), {}));
  std::size_t rows = 0, differences = 0;
  for (const auto& row : fixture.find("rows")->items()) {
    assert(row.member_str("format") == "qwen");
    const auto format = Format::kQwen;
    const auto grammar = JsonConstraint::WithTools(
        nullptr,
        {{"record", JsonConstraint::ToolParameters(*row.find("parameters"),
                                                   false, format)}},
        true, false, format);
    const bool accepted = Accepts(*grammar, row.member_str("output"));
    const bool llama = row.find("llama_cpp")->as_bool();
    const bool expected = row.find("gufo")->as_bool();
    if (accepted != expected)
      std::cerr << "llama.cpp golden mismatch: " << row.member_str("format")
                << " " << row.member_str("case") << " "
                << row.member_str("class") << " gufo=" << accepted
                << " recorded=" << expected << "\n";
    assert(accepted == expected);
    const bool explained = row.contains("difference");
    assert(explained == (accepted != llama));
    // gufo is never stricter on a valid output, except a const it enforces.
    if (llama && row.member_str("class") == "valid" && !accepted)
      assert(row.member_str("difference").find("const") != std::string::npos);
    ++rows;
    differences += explained;
  }
  assert(rows == 396 && differences < rows / 5);
}
