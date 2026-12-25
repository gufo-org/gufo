#include "tests/runtime/constraint/json_constraint_test_support.hpp"
#include "tests/support/doctest.hpp"

// Mistral's calls have no close literal: [TOOL_CALLS]NAME[ARGS]{...} ends with
// its JSON object. A syntax may omit close only when JSON arguments follow a
// name suffix; tagged and keyword arguments have no such end.
TEST_CASE("TestToolSyntaxWithoutClose") {
  JsonConstraint::ToolSyntax syntax{.open = "<[TOOL_CALLS]>",
                                    .name_suffix = "<[ARGS]>",
                                    .name_delimiters = "<"};
  const auto schema = parse(R"({"type":"object","properties":{
    "part":{"type":"string"}},"required":["part"],"additionalProperties":false})");
  const auto tools = [&] {
    std::vector<JsonConstraint::Tool> list;
    list.emplace_back("lookup_bin",
                      JsonConstraint::ToolParameters(schema, false, syntax));
    return list;
  };
  const std::string call =
      R"(<[TOOL_CALLS]>lookup_bin<[ARGS]>{"part": "XK-71"})";
  const auto required =
      JsonConstraint::WithTools(nullptr, tools(), true, false, syntax);
  assert(Accepts(*required, call));
  assert(!Accepts(*required,
                  R"(<[TOOL_CALLS]>lookup_bin<[ARGS]>{"part": "XK-71")"));
  assert(!Accepts(*required, R"(<[TOOL_CALLS]>lookup_bin<[ARGS]>{})"));
  assert(!Accepts(*required,
                  R"(<[TOOL_CALLS]>find_bin<[ARGS]>{"part": "XK-71"})"));
  const auto parallel =
      JsonConstraint::WithTools(nullptr, tools(), true, true, syntax);
  assert(Accepts(*parallel, call + call));
  const auto automatic =
      JsonConstraint::WithTools(nullptr, tools(), false, false, syntax);
  assert(Accepts(*automatic, "The bin is A3."));
  assert(Accepts(*automatic, call));
  // Without a name suffix, or with keyword arguments, nothing ends the call.
  const auto refused = [&](JsonConstraint::ToolSyntax broken) {
    try {
      (void)JsonConstraint::WithTools(nullptr, tools(), true, false, broken);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  auto unnamed = syntax;
  unnamed.name_suffix.clear();
  assert(refused(unnamed));
  auto keywords = syntax;
  keywords.values.keyword_root = true;
  assert(refused(keywords));
}

// A required tagged call may follow a short gap, not unbounded whitespace.
TEST_CASE("TestRequiredTaggedCallLeadingSpace") {
  using Format = JsonConstraint::ToolFormat;
  const auto syntax = JsonConstraint::Syntax(Format::kQwen);
  const auto schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  std::vector<JsonConstraint::Tool> tools;
  tools.emplace_back("get_weather",
                     JsonConstraint::ToolParameters(schema, false, syntax));
  const auto required =
      JsonConstraint::WithTools(nullptr, std::move(tools), true, false, syntax);
  const std::string call =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
      "</parameter>\n</function>\n</tool_call>";
  for (const auto gap : {"", " ", "\n", "\n\n", "\n  "})
    assert(Accepts(*required, gap + call));
  assert(!Accepts(*required, "\n\n\n" + call));
  assert(!Accepts(*required, std::string(200, '\n') + call));
}

TEST_CASE("TestNativeToolRequiredAlternatives") {
  using Format = Dialect;
  const auto schema = parse(R"({"type":"object","properties":{
    "path":{"type":"string"},"content":{"type":"string"},
    "markdown":{"type":"string"},"base64":{"type":"string"},
    "name":{"type":"string"},"mime":{"type":"string"}},
    "anyOf":[{"required":["path"]},{"required":["content"]},
             {"required":["markdown"]},{"required":["base64"]}]})");
  auto named = schema;
  named["required"] = parse(R"(["name"])");
  auto paired = named;
  paired["anyOf"] =
      parse(R"([{"required":["path","mime"]},{"required":["markdown"]}])");

  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameter = [&](std::string_view name, std::string_view value) {
      return format == Format::kQwen
                 ? "<parameter=" + std::string(name) + ">\n" +
                       std::string(value) + "\n</parameter>\n"
                 : "<｜DSML｜parameter name=\"" + std::string(name) +
                       "\" string=\"true\">" + std::string(value) +
                       "</｜DSML｜parameter>\n";
    };
    const auto path = parameter("path", "/workspace/notes.md");
    const auto content = parameter("content", "Notes");
    const auto markdown = parameter("markdown", "# Notes");
    const auto base64 = parameter("base64", "YWJj");
    const auto name = parameter("name", "notes.md");
    const auto mime = parameter("mime", "text/markdown");
    const auto grammar = ToolParameters(schema, false, format);
    for (const auto& source : {path, content, markdown, base64})
      assert(Accepts(*grammar, source));
    assert(Accepts(*grammar, path + markdown));
    assert(Accepts(*grammar, markdown + path));
    assert(Accepts(*grammar, name + path + mime));
    assert(!Accepts(*grammar, ""));
    assert(!Accepts(*grammar, name + mime));
    assert(!Accepts(*grammar, path + path));

    const auto common = ToolParameters(named, false, format);
    assert(Accepts(*common, path + name));
    assert(Accepts(*common, name + content));
    assert(!Accepts(*common, path));
    assert(!Accepts(*common, name));

    const auto multi = ToolParameters(paired, false, format);
    assert(Accepts(*multi, mime + name + path));
    assert(Accepts(*multi, name + markdown));
    assert(!Accepts(*multi, path + name));
    assert(!Accepts(*multi, mime + name));

    auto wide = paired;
    for (unsigned i = 0; i < 5; ++i)
      wide["properties"]["extra" + std::to_string(i)] =
          parse(R"({"type":"string"})");
    const auto wide_grammar = ToolParameters(wide, false, format);
    assert(Accepts(*wide_grammar, path + mime + name));
    assert(Accepts(*wide_grammar, name + markdown));
    assert(!Accepts(*wide_grammar, name + path));
    assert(!Accepts(*wide_grammar, markdown));
  }
}

// tool_choice "none" with tools declared: text, never the call marker, also
// across tokens; reasoning may still mention it.
TEST_CASE("TestToolChoiceNoneForbidsCalls") {
  using Format = Dialect;
  for (const auto format :
       {Format::kJson, Format::kQwen, Format::kTypedTagged}) {
    const auto grammar = WithoutTools(format);
    const std::string marker =
        format == Format::kTypedTagged ? "<｜DSML｜tool_calls>" : "<tool_call>";
    assert(grammar == WithoutTools(format));
    assert(Accepts(*grammar, ""));
    assert(Accepts(*grammar, "It is sunny in Prague."));
    assert(Accepts(*grammar, "<tool_resp> and <tool_cal are text."));
    assert(Accepts(*grammar, marker.substr(0, marker.size() - 1)));
    assert(!Accepts(*grammar, marker));
    assert(!Accepts(*grammar, "Calling it:\n" + marker + "\n<function=f>"));
    assert(!Accepts(*grammar, "<<" + marker));
    const auto thinking = JsonConstraint::WithReasoning(grammar);
    assert(Accepts(*thinking, "I would use " + marker + " here.</think>No."));
    assert(!Accepts(*thinking, "Plan.</think>" + marker));
  }
  const auto syntax = Syntax(Format::kQwen);
  assert(JsonConstraint::WithoutTools(syntax) ==
         JsonConstraint::WithoutTools(syntax));
  assert(!Accepts(*JsonConstraint::WithoutTools(syntax), "x<tool_call>"));
  // A strict close: once its first `strict` bytes are written, the rest must
  // follow (Inkling's text block framing after <|end_message|>).
  const auto strict = JsonConstraint::WithReasoning(
      JsonConstraint::WithoutTools(syntax), "</t><b>", {}, 4);
  assert(Accepts(*strict, "a </b> <</t><b>Answer."));
  assert(Accepts(*strict, "plan</t><b>"));
  assert(!Accepts(*strict, "plan</t>x"));
  assert(!Accepts(*strict, "plan</t><c>"));
  assert(!Accepts(*strict, "plan</t><b><tool_call>"));
  assert(Accepts(*JsonConstraint::WithReasoning(
                     JsonConstraint::WithoutTools(syntax), "</t><b>"),
                 "plan</t>x</t><b>Answer."));
  // An end literal: the text stops there, and the marker stays banned across
  // the shared "<" prefix of both.
  const auto ended = JsonConstraint::WithoutTools(syntax, "<end>");
  assert(ended == JsonConstraint::WithoutTools(syntax, "<end>"));
  assert(ended != JsonConstraint::WithoutTools(syntax));
  assert(Accepts(*ended, "Answer <en <tool_cal text.<end>"));
  assert(Accepts(*ended, "Answer without an end."));
  assert(!Accepts(*ended, "Answer.<end>More"));
  assert(!Accepts(*ended, "Answer.<end><tool_call>"));
  assert(!Accepts(*ended, "<<tool_call>"));
  assert(!Accepts(*ended, "<e<tool_call>"));
  // A required opener: no direct answer.
  const auto opened = JsonConstraint::WithReasoning(
      JsonConstraint::WithoutTools(syntax), "</t><b>", "<t>", 4, true);
  assert(Accepts(*opened, "<t>plan</t><b>Answer."));
  assert(!Accepts(*opened, "Answer."));
  assert(!Accepts(*opened, "<t>plan</t>name<tool_call>"));

  // 256 bytes, a stop token, the marker as one special token and an empty
  // special token.
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = WithoutTools(Format::kQwen);
  binding->vocabulary =
      std::make_shared<ConstraintVocabulary>(259, [](std::uint32_t i) {
        return ConstraintVocabulary::Piece{
            i < 256    ? std::string(1, static_cast<char>(i))
            : i == 257 ? std::string("<tool_call>")
                       : std::string(),
            i == 256};
      });
  auto state = binding->grammar->Start();
  auto mask = binding->Allowed(state);
  assert((*mask)['a'] && (*mask)['<'] && (*mask)[256] && (*mask)[258]);
  assert(!(*mask)[257]);
  for (const unsigned char byte : std::string_view("<tool_call"))
    state = binding->vocabulary->Accept(*binding->grammar, state, byte);
  mask = binding->Allowed(state);
  assert(!(*mask)['>'] && (*mask)['s'] && (*mask)[256]);
}

TEST_CASE("TestWideNativeArgumentOrder") {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kTypedTagged}) {
    const auto parameter = [&](unsigned i, std::string_view value = "1") {
      const auto name = "p" + std::to_string(i);
      return format == Format::kQwen
                 ? "<parameter=" + name + ">\n" + std::string(value) +
                       "\n</parameter>\n"
                 : "<｜DSML｜parameter name=\"" + name +
                       "\" string=\"false\">" + std::string(value) +
                       "</｜DSML｜parameter>\n";
    };
    // Cross the old ten-property cutoff and the per-request bitset word
    // boundary. Declaration order must never make a later argument unreachable.
    for (const unsigned count : {10, 11, 12, 16, 24, 65}) {
      auto schema = parse(R"({"type":"object","properties":{},
        "required":["p0"],"additionalProperties":false})");
      for (unsigned i = 0; i < count; ++i)
        schema["properties"]["p" + std::to_string(i)] =
            parse(R"({"type":"integer","minimum":1,"maximum":9})");
      {
        const auto grammar = ToolParameters(schema, false, format);
        assert(Accepts(*grammar,
                       parameter(0) + parameter(count - 1) + parameter(4)));
        assert(Accepts(*grammar, parameter(count - 1) + parameter(0)));
        assert(!Accepts(*grammar, parameter(count - 1)));
        assert(!Accepts(*grammar, parameter(0) + parameter(0)));
        assert(!Accepts(*grammar, parameter(0) + parameter(count)));
        assert(!Accepts(*grammar, parameter(0) + parameter(4, "10")));
        assert(!Accepts(*grammar, parameter(0) + parameter(4, "\"1\"")));
      }
      auto optional_schema = schema;
      optional_schema["required"] = gufo::json::Value::array();
      const auto optional = ToolParameters(optional_schema, false, format);
      assert(Accepts(*optional, ""));
      assert(Accepts(*optional, parameter(count - 1) + parameter(4)));
      assert(!Accepts(*optional, parameter(4) + parameter(4)));
      // Many required fields also remain unordered, without enumerating 2^N
      // grammar rules. Reject a call missing even the final required member.
      schema["required"] = gufo::json::Value::array();
      std::string reverse;
      for (unsigned i = count; i-- > 0;) {
        schema["required"].push_back("p" + std::to_string(i));
        reverse += parameter(i);
      }
      const auto required = ToolParameters(schema, true, format);
      assert(Accepts(*required, reverse));
      assert(!Accepts(*required,
                      reverse.substr(0, reverse.size() - parameter(0).size())));
      if (count != 12)
        continue;
      // A pattern selects the loose native route. Its other typed fields and
      // required names must keep the same unordered contract.
      schema["required"] = parse(R"(["p0"])");
      schema["properties"]["p1"] =
          parse(R"({"type":"string","pattern":"^[a-z]+$"})");
      const auto loose = ToolParameters(schema, false, format);
      const auto body = parameter(0) + parameter(11) + parameter(4);
      assert(Accepts(*loose, body));
      assert(!Accepts(*loose, parameter(11) + parameter(4)));
      assert(!Accepts(*loose, parameter(0) + parameter(4, "10")));

      schema["properties"]["p0"]["minimum"] = 2;
      for (unsigned i = count; i < 65; ++i)
        schema["properties"]["p" + std::to_string(i)] =
            parse(R"({"type":"integer"})");
      const auto other = ToolParameters(schema, false, format);
      const auto opening = [&](std::string_view name) {
        return format == Format::kQwen
                   ? "<tool_call>\n<function=" + std::string(name) + ">\n"
                   : "<｜DSML｜invoke name=\"" + std::string(name) + "\">\n";
      };
      const std::string closing = format == Format::kQwen
                                      ? "</function>\n</tool_call>"
                                      : "</｜DSML｜invoke>\n";
      const auto wrap = [&](std::string text) {
        return format == Format::kQwen
                   ? text
                   : "<｜DSML｜tool_calls>\n" + text + "</｜DSML｜tool_calls>";
      };
      const auto combined =
          WithTools(nullptr, {{"a", loose}, {"b", other}, {"alias", loose}},
                    true, true, format);
      // Import distinct argument sets and reuse one imported set. Each call
      // starts fresh; required/used bits cannot leak between calls or tools.
      const auto calls = wrap(opening("a") + body + closing + opening("b") +
                              parameter(64) + parameter(0, "2") + parameter(4) +
                              closing + opening("alias") + body + closing);
      assert(Accepts(*combined, calls));
      assert(Accepts(*JsonConstraint::WithReasoning(combined),
                     "Choose the fields.</think>" + calls));
      assert(!Accepts(*combined, wrap(opening("b") + body + closing)));
      assert(!Accepts(*combined, wrap(opening("a") + body + closing +
                                      opening("b") + parameter(4) + closing)));

      // Vocabulary masks and speculative sampler copies must include the
      // chosen subset, including tokens crossing complete parameter blocks.
      auto binding = std::make_shared<TokenConstraint>();
      binding->grammar = combined;
      const std::vector<std::string> pieces{
          (format == Format::kQwen ? "" : "<｜DSML｜tool_calls>\n") +
              opening("a"),
          parameter(0),
          parameter(11),
          parameter(4),
          parameter(4) + parameter(11),
          ""};
      binding->vocabulary = std::make_shared<ConstraintVocabulary>(
          pieces.size(), [&](std::uint32_t id) {
            return ConstraintVocabulary::Piece{pieces[id], id == 5};
          });
      SamplerState sampler({.constraint = binding});
      sampler.Accept(0);
      sampler.Accept(1);
      auto saved = sampler;
      sampler.Accept(2);
      std::vector<float> logits(pieces.size(), -INFINITY);
      logits[2] = 100;  // a repeated name is unavailable in this copy
      logits[3] = 10;
      assert(sampler.Sample(logits) == 3);
      assert(saved.Sample(logits) == 2);
      sampler = saved;
      sampler.Accept(4);  // both complete parameter blocks fit one token
      bool duplicate_rejected = false;
      try {
        sampler.Accept(2);
      } catch (const std::runtime_error&) {
        duplicate_rejected = true;
      }
      assert(duplicate_rejected);
    }
  }
}

TEST_CASE("TestJsonLanguage") {
  const auto grammar = JsonConstraint::Object();
  for (const char* valid :
       {"{}", R"({"a":[null,true,false,0,-2,1.25,2e-3]})",
        R"({"x":"\"\\\/\b\f\n\r\t\u00e9\uD83D\uDE00"})",
        "{\"utf8\":\"é 中 😀\"}", " \n { \"nested\" : {\"a\":1} } \t"})
    assert(Accepts(*grammar, valid));
  for (const char* invalid :
       {"[]", "null", "{", "{}{}", R"({"a":01})", R"({"a":1.})", R"({"a":+1})",
        R"({"a":NaN})", R"({"a":[1,]})", R"({"a":"\uDE00"})",
        R"({"a":"\uD83Dx"})", R"({"a":"\uD83D\u0000"})", "{\"x\":\"\n\"}",
        "{\"x\":\"\xc0\x80\"}", "{\"x\":\"\xed\xa0\x80\"}"})
    assert(!Accepts(*grammar, invalid));
  assert(Accepts(*grammar, std::string(32, '\n') + "{}"));
  assert(!Accepts(*grammar, std::string(33, '\n') + "{}"));
  assert(Accepts(*grammar, "{\"text\":\"" + std::string(100, ' ') + "\"}"));
}

TEST_CASE("TestSchemaLanguage") {
  const auto schema = parse(R"({
    "type":"object","properties":{
      "name":{"type":"string","enum":["red","blue"]},
      "values":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2},
      "optional":{"anyOf":[{"type":"boolean"},{"type":"null"}]}
    },"required":["name","values","optional"],"additionalProperties":false
  })");
  const auto grammar = JsonConstraint::Compile(schema, true);
  assert(grammar == JsonConstraint::Compile(schema, true));
  for (const char* valid :
       {R"({"name":"red","values":[1],"optional":null})",
        R"({"name":"blue","values":[-1,2],"optional":true})"})
    assert(Accepts(*grammar, valid));
  for (const char* invalid :
       {R"({"name":"green","values":[1],"optional":null})",
        R"({"name":"red","values":[],"optional":null})",
        R"({"name":"red","values":[1,2,3],"optional":null})",
        R"({"name":"red","values":[1.2],"optional":null})",
        R"({"name":"red","values":[1]})",
        R"({"name":"red","values":[1],"optional":null,"extra":1})"})
    assert(!Accepts(*grammar, invalid));
  const auto optional = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
    "additionalProperties":false})"),
                                                false);
  for (const char* text :
       {"{}", "{\"a\":1}", "{\"b\":true}", "{\"a\":1,\"b\":true}"})
    assert(Accepts(*optional, text));
  assert(!Accepts(*optional, "{\"b\":true,}"));
  const auto unbounded = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"type":"array","items":{"type":"null"},"minItems":2}},
    "required":["x"],"additionalProperties":false})"),
                                                 true);
  assert(!Accepts(*unbounded, "{\"x\":[null]}"));
  std::string many = "{\"x\":[null";
  for (int i = 1; i < 300; ++i)
    many += ",null";
  many += "]}";
  assert(Accepts(*unbounded, many));
  const auto referenced = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"$ref":"#/$defs/Label"}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"Label":{"type":["string","null"],"enum":["a",null]}}
  })"),
                                                  true);
  assert(Accepts(*referenced, "{\"x\":null}"));
  assert(Accepts(*referenced, "{\"x\":\"a\"}"));
  assert(!Accepts(*referenced, "{\"x\":\"b\"}"));
}

// Grist's strict query_document schema (#1051), also used inside native tags.
TEST_CASE("TestTypeUnions") {
  using Format = Dialect;
  const auto schema = parse(R"({"type":"object","properties":{
    "query":{"type":"string"},
    "args":{"type":["array","null"],"items":{
      "type":["string","number","boolean","null"]}}},
    "required":["query","args"],"additionalProperties":false})");
  const auto response = JsonConstraint::Compile(schema, true);
  assert(Accepts(*response,
                 R"({"query":"SELECT ?","args":["a",1,2.5,true,false,null]})"));
  for (const bool strict : {false, true}) {
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged}) {
      const auto grammar = ToolParameters(schema, strict, format);
      const auto arguments = [&](std::string_view value) {
        if (format == Format::kJson)
          return std::string(R"({"query":"SELECT ?","args":)") +
                 std::string(value) + "}";
        if (format == Format::kQwen)
          return std::string(
                     "<parameter=query>\nSELECT ?\n</parameter>\n"
                     "<parameter=args>\n") +
                 std::string(value) + "\n</parameter>\n";
        return std::string(
                   "<｜DSML｜parameter name=\"query\" string=\"true\">"
                   "SELECT ?</｜DSML｜parameter>\n"
                   "<｜DSML｜parameter name=\"args\" string=\"false\">") +
               std::string(value) + "</｜DSML｜parameter>\n";
      };
      for (const auto valid : {R"(["a",1,2.5,true,false,null])", "[]", "null"})
        assert(Accepts(*grammar, arguments(valid)));
      for (const auto invalid : {"[{}]", "[[]]", "1", R"("text")", "[1,]"})
        assert(!Accepts(*grammar, arguments(invalid)));
      assert(!Accepts(*grammar, "{}"));
    }
  }
  const auto compile = [](std::string_view member) {
    auto root = parse(R"({"type":"object","properties":{},"required":["x"],
                          "additionalProperties":false})");
    root["properties"]["x"] = parse(member);
    return JsonConstraint::Compile(root, true);
  };
  // Constraints apply to their own type; adding alternatives must not drop
  // them.
  const auto bounded = compile(R"({"type":["string","integer","boolean","null"],
    "minLength":2,"maxLength":3,"minimum":2,"maximum":4})");
  for (const auto valid : {R"("ab")", "2", "4", "true", "null"})
    assert(Accepts(*bounded, std::string("{\"x\":") + valid + "}"));
  for (const auto invalid :
       {R"("a")", R"("abcd")", "1", "5", "2.5", "[]", "{}"})
    assert(!Accepts(*bounded, std::string("{\"x\":") + invalid + "}"));
  const auto finite = compile(R"({"type":["string","number","boolean","null"],
    "enum":["a",2,true,null]})");
  for (const auto valid : {R"("a")", "2", "true", "null"})
    assert(Accepts(*finite, std::string("{\"x\":") + valid + "}"));
  for (const auto invalid : {R"("b")", "3", "false"})
    assert(!Accepts(*finite, std::string("{\"x\":") + invalid + "}"));
  for (const auto invalid :
       {R"({"type":[]})", R"({"type":["string",1]})",
        R"({"type":["string","bogus"]})", R"({"type":["string","string"]})"}) {
    bool rejected = false;
    try {
      compile(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

TEST_CASE("TestRejectedSchemas") {
  for (
      const char* input :
      {R"({"type":"array","items":{"type":"integer"}})",
       R"({"type":"object","properties":{},"additionalProperties":true})",
       R"({"type":"object","properties":{},"additionalProperties":false,"oneOf":[]})",
       R"({"type":"object","properties":{"x":{"type":"string","pattern":"["}},"additionalProperties":false,"required":["x"]})",
       R"({"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":false})",
       R"({"type":"object","properties":{"x":{"type":"string","anyOf":[true,{"type":"string"}]}},"required":["x"],"additionalProperties":false})",
       R"({"type":"object","properties":{"x":{"type":"string","anyOf":[{"anyOf":"invalid"},{"type":"string"}]}},"required":["x"],"additionalProperties":false})",
       R"({"type":"object","properties":{"x":{"type":"array","items":{"type":"null"},"minItems":2,"maxItems":1}},"required":["x"],"additionalProperties":false})",
       R"({"type":"object","properties":{"x":{"$ref":"https://example.invalid/schema"}},"required":["x"],"additionalProperties":false})",
       R"({"type":"object","properties":{},"additionalProperties":false,"$defs":{"x":{"$ref":"#/$defs/x"}}})",
       R"({"type":"object","properties":{},"additionalProperties":false,"$defs":{"x":{"type":"string","bad":1}}})"}) {
    bool rejected = false;
    try {
      (void)JsonConstraint::Compile(parse(input), true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

// A root anyOf of objects, one per tool as agent frameworks send it, up to 32
// branches with each branch's arguments enforced; other roots stay refused.
TEST_CASE("TestRootAnyOfObjects") {
  // As response_format compiles them: open objects unless strict.
  for (const bool strict : {true, false}) {
    std::string branches;
    for (int i = 0; i < 32; ++i) {
      branches += (i ? "," : "");
      branches += R"({"type":"object","properties":{"tool":{"const":"t)" +
                  std::to_string(i) +
                  R"("},"arg":{"type":"string"}},"required":["tool","arg"])" +
                  (strict ? R"(,"additionalProperties":false})" : "}");
    }
    const auto grammar = JsonConstraint::Compile(
        parse(R"({"anyOf":[)" + branches + "]}"), strict, !strict);
    assert(Accepts(*grammar, R"({"tool":"t3","arg":"hello"})"));
    assert(Accepts(*grammar, R"( {"tool": "t31", "arg": ""} )"));
    assert(!Accepts(*grammar, R"({"tool":"t3"})"));
    assert(!Accepts(*grammar, R"({"tool":"t32","arg":"x"})"));
    assert(!Accepts(*grammar, R"({"tool":"t3","arg":1})"));
    assert(!Accepts(*grammar, R"(["t3"])"));
  }
  // A const or enum without a type takes the types of its values.
  const auto mixed = JsonConstraint::Compile(
      parse(R"({"type":"object","properties":{"x":{"enum":["a",1,null]}},
                "required":["x"],"additionalProperties":false})"),
      true);
  for (const char* text : {R"({"x":"a"})", R"({"x":1})", R"({"x":null})"})
    assert(Accepts(*mixed, text));
  for (const char* text : {R"({"x":"b"})", R"({"x":2})", R"({"x":true})"})
    assert(!Accepts(*mixed, text));
  // Typeless branches inherit the root's object type; references resolve.
  const auto inherited = JsonConstraint::Compile(parse(R"({
    "type":"object","anyOf":[
      {"properties":{"a":{"type":"integer"}},"required":["a"],
       "additionalProperties":false},
      {"$ref":"#/$defs/B"}],
    "$defs":{"B":{"type":"object","properties":{"b":{"type":"string"}},
                  "required":["b"],"additionalProperties":false}}})"),
                                                 true);
  assert(Accepts(*inherited, R"({"a":1})"));
  assert(Accepts(*inherited, R"({"b":"x"})"));
  assert(!Accepts(*inherited, R"({"a":"x"})"));
  assert(!Accepts(*inherited, R"({"c":1})"));
  for (const char* input :
       {R"({"anyOf":[{"type":"object","properties":{}},{"type":"string"}]})",
        R"({"anyOf":[{"type":"object","properties":{}},{"properties":{}}]})",
        R"({"anyOf":[]})", R"({"anyOf":{"type":"object"}})",
        R"({"type":"string","anyOf":[{"type":"object"}]})",
        R"({"anyOf":[{"$ref":"#/$defs/S"}],"$defs":{"S":{"type":"string"}}})",
        // A oneOf whose branches share a tag value is not exclusive.
        R"({"oneOf":[
         {"type":"object","properties":{"k":{"const":"a"}},"required":["k"],
          "additionalProperties":false},
         {"type":"object","properties":{"k":{"enum":["a","b"]}},
          "required":["k"],"additionalProperties":false}]})",
        // Nor is one whose tag is optional.
        R"({"oneOf":[
         {"type":"object","properties":{"k":{"const":"a"}},
          "additionalProperties":false},
         {"type":"object","properties":{"k":{"const":"b"}},
          "additionalProperties":false}]})"}) {
    bool rejected = false;
    try {
      (void)JsonConstraint::Compile(parse(input), true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  // References make a schema a DAG: a short $defs chain of 15 levels, each an
  // anyOf of four references to the next, must not walk its 4^15 paths. The
  // last root branch is a string, so the root is refused.
  std::string defs;
  for (int level = 0; level < 15; ++level) {
    defs += (level ? R"(,"L)" : R"("L)") + std::to_string(level) +
            R"(":{"anyOf":[)";
    for (int branch = 0; branch < 4; ++branch)
      defs +=
          (branch ? "," : "") +
          (level == 0 && branch == 3
               ? std::string(R"({"type":"string"})")
               : R"({"$ref":"#/$defs/L)" + std::to_string(level + 1) + R"("})");
    defs += "]}";
  }
  defs += R"(,"L15":{"type":"object"})";
  bool refused = false;
  try {
    (void)JsonConstraint::Compile(
        parse(R"({"$defs":{)" + defs + R"(},"$ref":"#/$defs/L0"})"), false,
        true);
  } catch (const std::invalid_argument& error) {
    refused = std::string_view(error.what()).find("anyOf of objects") !=
              std::string_view::npos;
  }
  assert(refused);
  // A root "type": ["object"] is an object.
  const auto listed = JsonConstraint::Compile(
      parse(R"({"type":["object"],"properties":{"a":{"type":"integer"}},
                "required":["a"]})"),
      false, true);
  assert(Accepts(*listed, R"({"a":1})"));
  assert(!Accepts(*listed, "1"));
  // A discriminated oneOf, as Pydantic writes it, is its anyOf; strict too.
  const auto pydantic = JsonConstraint::Compile(parse(R"({
    "oneOf":[{"$ref":"#/$defs/Cat"},{"$ref":"#/$defs/Dog"}],
    "discriminator":{"propertyName":"pet",
                     "mapping":{"cat":"#/$defs/Cat","dog":"#/$defs/Dog"}},
    "$defs":{
      "Cat":{"type":"object","title":"Cat","properties":{
        "pet":{"const":"cat","title":"Pet"},"lives":{"type":"integer"}},
        "required":["pet","lives"],"additionalProperties":false},
      "Dog":{"type":"object","title":"Dog","properties":{
        "pet":{"const":"dog","title":"Pet"},"bark":{"type":"string"}},
        "required":["pet","bark"],"additionalProperties":false}}})"),
                                                true);
  assert(Accepts(*pydantic, R"({"pet":"cat","lives":9})"));
  assert(Accepts(*pydantic, R"({"pet":"dog","bark":"woof"})"));
  assert(!Accepts(*pydantic, R"({"pet":"cat","bark":"woof"})"));
  assert(!Accepts(*pydantic, R"({"pet":"cow","lives":1})"));
  // A typeless const ignores the keywords of other types, as JSON Schema
  // does: minLength does not apply to the number 5.
  const auto number = JsonConstraint::Compile(
      parse(R"({"type":"object","properties":{"x":{"const":5,"minLength":2}},
                "required":["x"],"additionalProperties":false})"),
      true);
  assert(Accepts(*number, R"({"x":5})"));
  assert(!Accepts(*number, R"({"x":6})"));
  // The root's shared properties come before each branch's, as declared.
  const auto shared = JsonConstraint::Compile(
      parse(R"({"type":"object","properties":{"id":{"type":"integer"}},
                "required":["id"],"anyOf":[
                  {"properties":{"a":{"type":"string"}},"required":["a"]},
                  {"properties":{"b":{"type":"string"}},"required":["b"]}]})"),
      false, true);
  assert(Accepts(*shared, R"({"id":1,"a":"x"})"));
  assert(Accepts(*shared, R"({"id":1,"b":"x"})"));
  assert(!Accepts(*shared, R"({"id":1})"));
  // Native tags enforce a typeless string enum as they do a typed one.
  using Format = Dialect;
  const auto modes = parse(R"({"type":"object","properties":{
    "mode":{"enum":["eco","boost"]}},"required":["mode"],
    "additionalProperties":false})");
  for (const auto format : {Format::kQwen, Format::kTypedTagged})
    for (const bool strict : {true, false}) {
      const auto call = [&](std::string_view mode) {
        return format == Format::kQwen
                   ? "<tool_call>\n<function=f>\n<parameter=mode>\n" +
                         std::string(mode) +
                         "\n</parameter>\n</function>\n</tool_call>"
                   : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n"
                     "<｜DSML｜parameter name=\"mode\" string=\"true\">" +
                         std::string(mode) +
                         "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                         "</｜DSML｜tool_calls>";
      };
      const auto tools =
          WithTools(nullptr, {{"f", ToolParameters(modes, strict, format)}},
                    true, false, format);
      assert(Accepts(*tools, call("boost")));
      assert(!Accepts(*tools, call("turbo")));
    }
}

TEST_CASE("TestSchemaSizeLimit") {
  constexpr std::size_t limit = 2 * 1024 * 1024;
  auto schema = parse(
      R"({"type":"object","additionalProperties":false,"description":""})");
  const auto overhead = schema.dump().size();
  schema["description"] = std::string(limit - overhead, 'a');
  assert(schema.dump().size() == limit);
  assert(Accepts(*JsonConstraint::Compile(schema, true, true), "{}"));
  schema["description"] = std::string(limit + 1 - overhead, 'a');
  try {
    (void)JsonConstraint::Compile(schema, true, true);
    assert(false && "oversized schema accepted");
  } catch (const std::invalid_argument& error) {
    assert(std::string_view(error.what()).find("maximum schema size") !=
           std::string_view::npos);
  }
}

// Annotations describe a schema without constraining values, so even strict
// schemas accept them and compile to the same language as without them
// (#1057: the Vercel AI SDK always sends "$schema").
TEST_CASE("TestSchemaAnnotations") {
  const auto annotated = parse(R"({
    "$schema":"https://json-schema.org/draft/2020-12/schema",
    "$comment":"generated","type":"object","title":"Out",
    "properties":{
      "greeting":{"type":"string","default":"hi","examples":["hello"]},
      "sentiment":{"$ref":"#/$defs/S","deprecated":false,"readOnly":true},
      "score":{"anyOf":[{"type":"integer"},{"type":"null"}],"writeOnly":false,
               "$comment":"nullable"}},
    "required":["greeting","sentiment","score"],"additionalProperties":false,
    "$defs":{"S":{"type":"string","enum":["positive","negative","neutral"],
                  "description":"label"}}})");
  const auto plain = parse(R"({
    "type":"object",
    "properties":{
      "greeting":{"type":"string"},
      "sentiment":{"$ref":"#/$defs/S"},
      "score":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
    "required":["greeting","sentiment","score"],"additionalProperties":false,
    "$defs":{"S":{"type":"string","enum":["positive","negative","neutral"]}}})");
  for (const bool open : {false, true}) {
    const auto expected = JsonConstraint::Compile(plain, true, open);
    const auto actual = JsonConstraint::Compile(annotated, true, open);
    for (const char* text :
         {R"({"greeting":"hi","sentiment":"neutral","score":null})",
          R"({"greeting":"hi","sentiment":"positive","score":3})",
          R"({"greeting":"hi","sentiment":"happy","score":3})",
          R"({"greeting":"hi","sentiment":"neutral"})",
          R"({"greeting":"hi","sentiment":"neutral","score":"x"})",
          R"({"greeting":"hi","sentiment":"neutral","score":1,"x":0})"})
      assert(Accepts(*actual, text) == Accepts(*expected, text));
    assert(Accepts(*actual,
                   R"({"greeting":"hi","sentiment":"neutral","score":null})"));
  }
  for (
      const char* invalid :
      {R"({"$schema":1,"type":"object","properties":{},"additionalProperties":false})",
       R"({"$comment":[],"type":"object","properties":{},"additionalProperties":false})"}) {
    bool rejected = false;
    try {
      (void)JsonConstraint::Compile(parse(invalid), true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

TEST_CASE("TestSchemaIntersections") {
  const auto grammar = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{
      "tag":{"$ref":"#/$defs/tag","pattern":"b","minLength":2,"maxLength":3},
      "n":{"$ref":"#/$defs/n","maximum":7},
      "record":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
        "required":["a","b"],"additionalProperties":false,
        "enum":[{"b":true,"a":1},{"a":2,"b":false}]},
      "list":{"type":"array","items":{"type":"integer","minimum":0},
        "enum":[[1,2],[-1],[2]],"minItems":2}
    },"required":["tag","n","record","list"],"additionalProperties":false,
    "$defs":{"tag":{"type":"string","pattern":"^a","maxLength":8},
             "n":{"type":"integer","minimum":2,"maximum":10}}
  })"),
                                               true);
  assert(
      Accepts(*grammar,
              R"({"tag":"ab","n":7,"record":{"a":1,"b":true},"list":[1, 2]})"));
  for (const char* text :
       {R"({"tag":"ac","n":7,"record":{"a":1,"b":true},"list":[1,2]})",
        R"({"tag":"ab","n":8,"record":{"a":1,"b":true},"list":[1,2]})",
        R"({"tag":"ab","n":7,"record":{"a":1,"b":false},"list":[1,2]})",
        R"({"tag":"ab","n":7,"record":{"a":1,"b":true},"list":[2]})"})
    assert(!Accepts(*grammar, text));
  const auto boundaries = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"type":"string","pattern":"\\bcat\\b"},
    "y":{"type":"string","pattern":"^\\u{1f600}\\cJ\\0$"}},
    "required":["x","y"],"additionalProperties":false})"),
                                                  true);
  assert(Accepts(*boundaries, R"({"x":"cat!","y":"😀\n\u0000"})"));
  assert(!Accepts(*boundaries, R"({"x":"cats","y":"😀\n\u0000"})"));
  const auto any = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"integer","minimum":1},{"type":"integer","minimum":4}],
      "maximum":5}},"required":["x"],"additionalProperties":false})"),
                                           true);
  assert(Accepts(*any, "{\"x\":5}"));
  assert(!Accepts(*any, "{\"x\":6}"));
  const auto partial = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"integer","minimum":6},{"type":"integer","minimum":1}],
      "maximum":5}},"required":["x"],"additionalProperties":false})"),
                                               true);
  assert(Accepts(*partial, "{\"x\":2}"));
  assert(!Accepts(*partial, "{\"x\":6}"));
  const auto dead = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"string","pattern":"^a$","minLength":2},
      {"type":"string","const":"b"}]}},
    "required":["x"],"additionalProperties":false})"),
                                            true);
  auto state = dead->Start();
  for (unsigned char byte : std::string_view("{\"x\":\"a"))
    state = dead->Advance(state, byte);
  assert(state.empty());
  assert(Accepts(*dead, "{\"x\":\"b\"}"));
  const auto multiples = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"$ref":"#/$defs/N","multipleOf":0.3}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"N":{"type":"number","multipleOf":0.2}}})"),
                                                 true);
  assert(Accepts(*multiples, R"({"x":0.6})"));
  assert(Accepts(*multiples, R"({"x":-1.20})"));
  assert(!Accepts(*multiples, R"({"x":0.3})"));
  assert(!Accepts(*multiples, R"({"x":0.4})"));
  const auto formats = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"x":{"$ref":"#/$defs/S","format":"hostname",
      "pattern":"^127"}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"S":{"type":"string","format":"ipv4"}}})"),
                                               true);
  assert(Accepts(*formats, R"({"x":"127.0.0.1"})"));
  assert(!Accepts(*formats, R"({"x":"192.168.1.1"})"));
  assert(!Accepts(*formats, R"({"x":"127.example"})"));
}

TEST_CASE("TestMixedEnumValues") {
  // An untyped member can hold a string in one enum value and a number in
  // another; each must stay reachable whatever the enum order.
  for (const char* values :
       {R"([{"x":"a"},{"x":1}])", R"([{"x":1},{"x":"a"}])"}) {
    auto schema = parse(R"({"type":"object","properties":{"x":{"anyOf":[
      {"type":"string"},{"type":"integer"}]}},"required":["x"],
      "additionalProperties":false})");
    schema["enum"] = parse(values);
    const auto grammar = JsonConstraint::Compile(schema, true);
    assert(Accepts(*grammar, R"({"x":"a"})"));
    assert(Accepts(*grammar, R"({"x":1})"));
    assert(!Accepts(*grammar, R"({"x":2})"));
  }
  // Enum literals spell integers as decimals, so the model is never forced
  // into 1e+05.
  auto large = parse(R"({"type":"object","properties":{"x":{
    "type":"integer"}},"required":["x"],"additionalProperties":false})");
  large["enum"] = parse(R"([{"x":100000}])");
  assert(Accepts(*JsonConstraint::Compile(large, true), R"({"x":100000})"));
  const auto list = JsonConstraint::Compile(
      parse(R"({"type":"object","properties":{"l":{"type":"array","items":{
        "anyOf":[{"type":"string"},{"type":"number"}]},"enum":[["a",1]]}},
        "required":["l"],"additionalProperties":false})"),
      true);
  assert(Accepts(*list, R"({"l":["a",1]})"));
}

TEST_CASE("TestPrimitiveConstraints") {
  auto compile = [](std::string_view property) {
    return JsonConstraint::Compile(
        parse(R"({"type":"object","properties":{"x":)" + std::string(property) +
              R"(},"required":["x"],"additionalProperties":false})"),
        true);
  };
  // The opening quote and 62 ASCII bytes put the first byte of this
  // UTF-8 character at the end of a 64-byte literal chunk.
  const auto prefix = std::string(62, 'a') + "🦉";
  const auto literal =
      compile(R"({"type":"string","const":")" + prefix + R"(x"})");
  assert(Accepts(*literal, R"({"x":")" + prefix + R"(x"})"));
  assert(!Accepts(*literal, R"({"x":")" + prefix + R"(y"})"));

  const auto pattern = compile(
      R"({"type":"string","pattern":"^@[a-zA-Z0-9_]+$","maxLength":6})");
  const auto positive = compile(R"({"type":"number","exclusiveMinimum":0})");
  // The 16th decimal is the last one: it must complete the number.
  auto number_state = positive->Start();
  for (unsigned char byte : std::string("{\"x\":0.") + std::string(15, '0'))
    number_state = positive->Advance(number_state, byte);
  assert(!number_state.empty());
  assert(positive->Advance(number_state, '0').empty());
  const auto last_digit = positive->Advance(number_state, '1');
  assert(positive->Complete(positive->Advance(last_digit, '}')));
  for (const char* value : {R"("@abc")", R"("\u0040abc")", R"("@x_42")"})
    assert(Accepts(*pattern, std::string("{\"x\":") + value + "}"));
  for (const char* value :
       {R"("abc")", R"("@")", R"("@abcde!")", R"("@abcdef")", R"("@a-b")"})
    assert(!Accepts(*pattern, std::string("{\"x\":") + value + "}"));
  const auto unicode = compile(
      R"({"type":"string","pattern":"^é😀$","minLength":2,"maxLength":2})");
  assert(Accepts(*unicode, R"({"x":"é😀"})"));
  assert(Accepts(*unicode, R"({"x":"e\u0301😀"})") == false);
  assert(Accepts(*unicode, R"({"x":"\u00e9\uD83D\uDE00"})"));
  auto prefix_allowed = [](const JsonConstraint& grammar,
                           std::string_view text) {
    auto state = grammar.Start();
    for (unsigned char byte : text)
      state = grammar.Advance(state, byte);
    return !state.empty();
  };
  for (const auto prefix : {R"({"x":"\u)", R"({"x":"\u00e)",
                            R"({"x":"é\uD83D\uDE0)", "{\"x\":\"é\xf0\x9f"})
    assert(prefix_allowed(*unicode, prefix));
  for (const auto prefix : {R"({"x":"\uD800)", R"({"x":"é\uD800)",
                            R"({"x":"é\uD83D\uDF)", "{\"x\":\"é\xf0\x90"})
    assert(!prefix_allowed(*unicode, prefix));
  assert(!prefix_allowed(*pattern, R"({"x":"@\uD800)"));
  const auto unanchored = compile(R"({"type":"string","pattern":"cat"})");
  assert(Accepts(*unanchored, R"({"x":"\uD83D\uDE00 cat"})"));
  const auto alternatives = compile(R"({"type":"string","pattern":"^a|😀$"})");
  assert(Accepts(*alternatives, R"({"x":"\uD83D\uDE00"})"));
  const auto word = compile(R"({"type":"string","pattern":"^[\\w]+$"})");
  assert(Accepts(*word, R"({"x":"a_Z09"})"));
  assert(!Accepts(*word, R"({"x":"é"})"));
  assert(!Accepts(*word, R"({"x":"\u00e9"})"));
  const auto digit = compile(R"({"type":"string","pattern":"^\\d+$"})");
  assert(Accepts(*digit, R"({"x":"123"})"));
  assert(!Accepts(*digit, R"({"x":"\u0661"})"));
  const auto whitespace = compile(R"({"type":"string","pattern":"^\\s+$"})");
  assert(Accepts(*whitespace, R"({"x":"\ufeff\u2028\t"})"));
  assert(!Accepts(*whitespace, R"({"x":"\u0085"})"));
  const auto dot = compile(R"({"type":"string","pattern":"^.$"})");
  assert(Accepts(*dot, R"({"x":"\u000b"})"));
  assert(Accepts(*dot, R"({"x":"\u0085"})"));
  assert(!Accepts(*dot, R"({"x":"a\n"})"));
  assert(!Accepts(*dot, R"({"x":"\u2028"})"));
  const auto any = compile(R"({"type":"string","pattern":"^[^]$"})");
  assert(Accepts(*any, R"({"x":"\n"})"));
  const auto empty = compile(R"({"type":"string","pattern":"^[]*$"})");
  assert(Accepts(*empty, R"({"x":""})"));
  assert(!Accepts(*empty, R"({"x":"a"})"));
  const auto spaces = compile(R"({"type":"string","pattern":"^[a b]+$"})");
  assert(Accepts(*spaces, R"({"x":"a b"})"));
  assert(Accepts(*spaces, R"({"x":"a\u0020b"})"));
  const auto lengths =
      compile(R"({"type":"string","minLength":2,"maxLength":2})");
  for (auto text : {R"({"x":"ab"})", R"({"x":"é😀"})",
                    R"({"x":"\u00e9\uD83D\uDE00"})", R"({"x":"\\\""})"})
    assert(Accepts(*lengths, text));
  for (auto text : {R"({"x":""})", R"({"x":"a"})", R"({"x":"abc"})",
                    R"({"x":"\uD83D\uDE00"})", R"({"x":"e\u0301😀"})"})
    assert(!Accepts(*lengths, text));
  for (auto text : {R"({"x":"\uDC00a"})", R"({"x":"\uD800\u0000a"})",
                    "{\"x\":\"\xe0\x80\x80"
                    "a\"}",
                    "{\"x\":\"\xed\xa0\x80"
                    "a\"}",
                    "{\"x\":\"\xf4\x90\x80\x80"
                    "a\"}"})
    assert(!Accepts(*lengths, text));
  assert(Accepts(*lengths, R"({"x":"\uD800\uDFFFa"})"));
  const auto bounded_alternatives = compile(
      R"({"type":"string","pattern":"^(?:(?:ab){2}|c)$","maxLength":3})");
  assert(Accepts(*bounded_alternatives, R"({"x":"c"})"));
  assert(!prefix_allowed(*bounded_alternatives, R"({"x":"a)"));
  assert(!prefix_allowed(*bounded_alternatives, R"({"x":"\u0061)"));
  const auto lookahead = compile(
      R"({"type":"string","pattern":"^(?=a|c)(?:(?:ab){2}|c)$","maxLength":3})");
  assert(Accepts(*lookahead, R"({"x":"c"})"));
  assert(!prefix_allowed(*lookahead, R"({"x":"a)"));
  assert(!prefix_allowed(*lookahead, R"({"x":"\u0061)"));
  const auto intersection = compile(
      R"({"type":"string","pattern":"^(?:999|127)\\.0\\.0\\.1$","format":"ipv4"})");
  assert(Accepts(*intersection, R"({"x":"127.0.0.1"})"));
  assert(!prefix_allowed(*intersection, R"({"x":"9)"));
  assert(!prefix_allowed(*intersection, R"({"x":"\u0039)"));
  const auto negative =
      compile(R"({"type":"string","pattern":"^(?!.*bb)[ab]{1,4}$"})");
  assert(Accepts(*negative, R"({"x":"aba"})"));
  assert(!prefix_allowed(*negative, R"({"x":"abb)"));
  const auto letters =
      compile(R"({"type":"string","pattern":"^\\p{L}+$","maxLength":3})");
  assert(Accepts(*letters, R"({"x":"é中a"})"));
  assert(Accepts(*letters, R"({"x":"\u00e9\u4e2da"})"));
  assert(!Accepts(*letters, R"({"x":"123"})"));
  const auto large_repeat = compile(
      R"({"type":"string","pattern":"^(?:a{500}|b{1,500})$","maxLength":3})");
  assert(Accepts(*large_repeat, R"({"x":"bbb"})"));
  assert(!prefix_allowed(*large_repeat, R"({"x":"a)"));
  const auto bounded_repeat = compile(
      R"({"type":"string","pattern":"^(?:ab)+$","minLength":3,"maxLength":4})");
  assert(Accepts(*bounded_repeat, R"({"x":"abab"})"));
  assert(!prefix_allowed(*bounded_repeat, R"({"x":"abab\u0061)"));
  const auto bounded_class = compile(
      R"({"type":"string","pattern":"^(?:[^a-c]{4}|x)$","maxLength":3})");
  assert(Accepts(*bounded_class, R"({"x":"x"})"));
  assert(!prefix_allowed(*bounded_class, R"({"x":"y)"));
  const auto repeated_unicode = compile(
      R"({"type":"string","pattern":"^(?:é😀)+$","minLength":3,"maxLength":4})");
  assert(Accepts(*repeated_unicode, R"({"x":"\u00e9\uD83D\uDE00é😀"})"));
  const auto number = compile(
      R"({"type":"number","minimum":-0.4,"exclusiveMaximum":0.5,"multipleOf":0.1})");
  for (const auto value : {"-0.4", "-0.3", "0", "0.3", "0.40"})
    assert(Accepts(*number, std::string("{\"x\":") + value + "}"));
  for (const auto value : {"-0.5", "0.31", "0.5", "0.40000000000000001"})
    assert(!Accepts(*number, std::string("{\"x\":") + value + "}"));
  const auto integer = compile(
      R"({"type":"integer","multipleOf":1.5,"minimum":-12,"maximum":12})");
  for (int value = -14; value <= 14; ++value)
    assert(Accepts(*integer, "{\"x\":" + std::to_string(value) + "}") ==
           (value >= -12 && value <= 12 && value % 3 == 0));
  const std::array formats{
      std::array{"date", "2024-02-29", "2023-02-29"},
      std::array{"date-time", "2026-09-26T23:30:00+02:00",
                 "2026-09-31T23:30:00Z"},
      std::array{"time", "23:59:01.25Z", "24:00:00Z"},
      std::array{"uuid", "12345678-1234-1234-1234-123456789abc", "1234"},
      std::array{"ipv4", "192.168.1.89", "256.168.1.89"},
      std::array{"ipv6", "2001:db8::1", "1:::2"},
      std::array{"hostname", "example.com", "-example.com"},
      std::array{"email", "name@example.com", "name@bad domain"},
      std::array{"duration", "P1DT2H30M", "PT"}};
  for (const auto& [format, valid, invalid] : formats) {
    const auto grammar =
        compile(std::string(R"({"type":"string","format":")") + format + "\"}");
    assert(Accepts(*grammar, std::string("{\"x\":\"") + valid + "\"}"));
    assert(!Accepts(*grammar, std::string("{\"x\":\"") + invalid + "\"}"));
  }
}

bool Rejects(const gufo::json::Value& schema, bool strict,
             bool open_objects = false) {
  try {
    (void)JsonConstraint::Compile(schema, strict, open_objects);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// A reference adds no schema depth, so chains of them have their own limit,
// counted over the whole path: also across the objects between two chains.
TEST_CASE("TestNestedReferenceLimit") {
  const auto chain = [](int links, std::string_view last) {
    std::string defs;
    for (int i = 0; i < links; ++i)
      defs += R"("d)" + std::to_string(i) + R"(":{"$ref":"#/$defs/d)" +
              std::to_string(i + 1) + R"("},)";
    return parse(R"({"type":"object","properties":{"a":{"$ref":"#/$defs/d0"}},
      "required":["a"],"additionalProperties":false,"$defs":{)" +
                 defs + R"("d)" + std::to_string(links) + R"(":)" +
                 std::string(last) + "}}");
  };
  for (const bool strict : {false, true}) {
    assert(!Rejects(chain(200, R"({"type":"string"})"), strict));
    for (const int links : {300, 50000})
      assert(Rejects(chain(links, R"({"type":"string"})"), strict));
  }
  // Two chains of 200 with an array between them make a path of 400.
  std::string second;
  for (int i = 0; i < 200; ++i)
    second += R"(,"e)" + std::to_string(i) + R"(":{"$ref":"#/$defs/e)" +
              std::to_string(i + 1) + R"("})";
  assert(
      Rejects(chain(200, R"({"type":"array","items":{"$ref":"#/$defs/e0"}})" +
                             second + R"(,"e200":{"type":"string"})"),
              false));
}

// Response formats follow llama.cpp (#580): objects that declare properties
// stay closed unless additionalProperties is true or a schema, and objects
// without properties admit any keys. Tool schemas keep the closed contract.
TEST_CASE("TestOpenResponseObjects") {
  const auto person = parse(R"({
    "type":"object","properties":{
      "name":{"type":"string"},
      "born":{"type":"integer","description":"birth year"}
    },"required":["name","born"]})");
  // Compiling the open form first must not leak into the closed cache entry.
  const auto implicit = JsonConstraint::Compile(person, true, true);
  assert(implicit == JsonConstraint::Compile(person, true, true));
  assert(Rejects(person, true));
  assert(Rejects(person, false));
  assert(Accepts(*implicit, R"({"name":"Nostradamus","born":1503})"));
  for (const char* invalid :
       {R"({"name":"a","born":1,"occupation":"seer"})", R"({"name":"a"})"})
    assert(!Accepts(*implicit, invalid));

  auto extensible = person;
  extensible["additionalProperties"] = true;
  const auto open = JsonConstraint::Compile(extensible, true, true);
  for (const char* valid :
       {R"({"name":"Nostradamus","born":1503})",
        R"({"name":"a","born":1,"occupation":"seer"})",
        R"({ "name" : "a" , "born" : 1 , "x" : [1,{"y":null}], "z" : true })"})
    assert(Accepts(*open, valid));
  for (const char* invalid :
       {R"({"name":"a"})", R"({"name":"a","born":"1503"})",
        R"({"name":"a","born":1,"name":"b"})",
        R"({"name":"a","born":1,"born":2})", R"({"name":"a","born":1,})",
        R"({"name":"a","born":1,"x":})"})
    assert(!Accepts(*open, invalid));

  const auto nested = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{
      "items":{"type":"array","minItems":1,"items":{
        "type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}},
      "closed":{"type":"object","properties":{"a":{"type":"boolean"}},
        "required":["a"],"additionalProperties":false},
      "typed":{"type":"object","properties":{},"additionalProperties":{"type":"integer"}},
      "explicit":{"type":"object","properties":{},"additionalProperties":true},
      "any":{"type":"object"}
    },"required":["items","closed","typed","explicit","any"]})"),
                                              true, true);
  assert(Accepts(
      *nested,
      R"({"items":[{"id":1}],"closed":{"a":true},"typed":{"n":2},"explicit":{"k":[]},"any":{"m":{}}})"));
  for (
      const char* invalid :
      {R"({"items":[{"id":1,"note":"x"}],"closed":{"a":true},"typed":{},"explicit":{},"any":{}})",
       R"({"items":[{"id":1}],"closed":{"a":true,"b":1},"typed":{},"explicit":{},"any":{}})",
       R"({"items":[{"id":1}],"closed":{"a":true},"typed":{"n":"2"},"explicit":{},"any":{}})",
       R"({"items":[{"note":"x"}],"closed":{"a":true},"typed":{},"explicit":{},"any":{}})",
       R"({"items":[{"id":1}],"closed":{"a":true},"typed":{},"explicit":{},"any":{},"more":1})"})
    assert(!Accepts(*nested, invalid));

  // Closed schemas compile to the same language with or without the flag.
  const auto closed = parse(R"({
    "type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
    "required":["a"],"additionalProperties":false})");
  for (const char* text : {R"({"a":1})", R"({"a":1,"b":false})",
                           R"({"a":1,"c":0})", R"({"b":true})"})
    assert(Accepts(*JsonConstraint::Compile(closed, false), text) ==
           Accepts(*JsonConstraint::Compile(closed, false, true), text));

  // Only undeclared keys open up: strict requirements, untyped leaves,
  // unsupported keywords and a non-object root remain errors.
  for (
      const auto& [input, strict] :
      std::initializer_list<std::pair<const char*, bool>>{
          {R"({"type":"object","properties":{"a":{"type":"integer"}}})", true},
          {R"({"type":"object","properties":{"a":{}},"required":["a"]})",
           false},
          {R"({"type":"object","properties":{},"patternProperties":{"x":{"type":"integer"}}})",
           false},
          {R"({"type":"array","items":{"type":"integer"}})", false}})
    assert(Rejects(parse(input), strict, true));
}

TEST_CASE("TestIntegerBoundsAndRecursion") {
  auto scalar = [](std::string_view constraints) {
    return JsonConstraint::Compile(
        parse(R"({"type":"object","properties":{"x":{"type":"integer",)" +
              std::string(constraints) +
              R"(}},"required":["x"],"additionalProperties":false})"),
        true);
  };
  for (int low = -12; low <= 12; ++low) {
    for (int high = low; high <= 12; ++high) {
      const auto grammar = scalar("\"minimum\":" + std::to_string(low) +
                                  ",\"maximum\":" + std::to_string(high));
      for (int number = -15; number <= 15; ++number)
        assert(Accepts(*grammar, "{\"x\":" + std::to_string(number) + "}") ==
               (low <= number && number <= high));
    }
  }
  const auto exclusive =
      scalar(R"("exclusiveMinimum":-2,"exclusiveMaximum":3)");
  for (int number = -4; number <= 4; ++number)
    assert(Accepts(*exclusive, "{\"x\":" + std::to_string(number) + "}") ==
           (-2 < number && number < 3));
  const auto fractional = scalar(R"("minimum":-1.2,"maximum":2.8)");
  assert(Accepts(*fractional, "{\"x\":-1}"));
  assert(Accepts(*fractional, "{\"x\":2}"));
  assert(!Accepts(*fractional, "{\"x\":-2}"));
  assert(!Accepts(*fractional, "{\"x\":3}"));
  const auto large = scalar(R"("exclusiveMinimum":9007199254740992)");
  assert(!Accepts(*large, "{\"x\":9007199254740992}"));
  assert(Accepts(*large, "{\"x\":9007199254740993}"));
  // An open upper end stops at llama.cpp's 16 digits.
  assert(Accepts(*large, "{\"x\":9999999999999999}"));
  assert(!Accepts(*large, "{\"x\":10000000000000000}"));
  const auto huge = scalar(R"("minimum":1e20)");
  assert(Accepts(*huge, "{\"x\":100000000000000000000}"));
  assert(!Accepts(*huge, "{\"x\":99999999999999999999}"));
  assert(!Accepts(*huge, "{\"x\":1000000000000000000000}"));
  const auto negative = scalar(R"("exclusiveMaximum":-9007199254740992)");
  assert(!Accepts(*negative, "{\"x\":-9007199254740992}"));
  assert(Accepts(*negative, "{\"x\":-9007199254740993}"));
  const auto tree = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{
      "value":{"type":"integer","minimum":1,"maximum":5},
      "children":{"type":"array","items":{"$ref":"#"}}
    },"required":["value","children"],"additionalProperties":false
  })"),
                                            true);
  assert(
      Accepts(*tree, R"({"value":1,"children":[{"value":5,"children":[]}]})"));
  assert(
      !Accepts(*tree, R"({"value":1,"children":[{"value":6,"children":[]}]})"));
  const auto list = JsonConstraint::Compile(parse(R"({
    "type":"object","properties":{"head":{"$ref":"#/$defs/node"}},
    "required":["head"],"additionalProperties":false,"$defs":{
      "node":{"anyOf":[{"type":"null"},{"type":"object",
        "properties":{"next":{"$ref":"#/$defs/node"}},
        "required":["next"],"additionalProperties":false}]}
    }
  })"),
                                            true);
  assert(Accepts(*list, R"({"head":{"next":{"next":null}}})"));
}

TEST_CASE("TestTokensAndSampling") {
  bool invalid_config = false;
  try {
    SamplerState invalid({.constraint = std::make_shared<TokenConstraint>()});
  } catch (const std::invalid_argument&) {
    invalid_config = true;
  }
  assert(invalid_config);
  const std::vector<std::string> pieces{
      "{\"x\":",   "true",     "false", "}",   "INVALID",   "",
      "{\"x\":\"", "\xe2\x94", "\x8c",  "\"}", "false}BAD", "false}",
      "<think>",   "{\"x\":[", ",",     "]}"};
  auto vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 5};
      });
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = JsonConstraint::Object();
  constraint->vocabulary = vocabulary;
  auto state = constraint->grammar->Start();
  auto mask = constraint->Allowed(state);
  assert((*mask)[0] && (*mask)[6] && !(*mask)[4] && !(*mask)[5] &&
         !(*mask)[12]);
  state = vocabulary->Accept(*constraint->grammar, state, 6);
  assert((*constraint->Allowed(state))[12]);
  assert((*constraint->Allowed(state))[7]);
  state = vocabulary->Accept(*constraint->grammar, state, 7);
  assert((*constraint->Allowed(state))[8]);
  assert(!(*constraint->Allowed(state))[9]);
  state = vocabulary->Accept(*constraint->grammar, state, 8);
  state = vocabulary->Accept(*constraint->grammar, state, 9);
  mask = constraint->Allowed(state);
  for (std::size_t i = 0; i < mask->size(); ++i)
    assert((*mask)[i] == (i == 5));

  SamplerState sampler(
      {.temperature = .5F, .top_p = .8F, .seed = 42, .constraint = constraint});
  sampler.Accept(0);
  std::vector<float> logits(pieces.size(),
                            -std::numeric_limits<float>::infinity());
  logits[1] = 0;
  logits[2] = -1;
  logits[4] = 100;   // Invalid high-logit token must not affect top-p support.
  logits[10] = 101;  // Valid prefix but invalid suffix in the same token.
  const auto distribution = sampler.Distribution(logits);
  assert(distribution.entries().size() == 1);
  assert(distribution.probability(1) == 1);
  assert(distribution.probability(4) == 0);
  const auto before = sampler;
  auto tentative = sampler;
  tentative.Accept(1);
  tentative.Accept(3);
  logits[5] = 0;
  assert(tentative.Sample(logits) == 5);
  assert(before.Distribution(logits).probability(1) == 1);
  const std::array<TokenId, 1> proposal{4};
  const std::array<float, 1> probabilities{1};
  assert(sampler.SampleResidual(logits, proposal, probabilities) == 1);
  assert(!sampler.config().can_use_unmodified_argmax());
  SamplerState greedy({.constraint = constraint});
  greedy.Accept(0);
  assert(greedy.Sample(logits) == 1);
  assert(!greedy.config().can_use_unmodified_argmax());
  assert(greedy.WithoutConstraint().config().can_use_unmodified_argmax());
  // Independent pre-masked control for the allocation-free constrained argmax.
  // Include negative logits, ties, excluded nonfinite values and every penalty.
  for (const auto penalties : {false, true}) {
    SamplingConfig config{.repeat_penalty = penalties ? 1.2F : 1.0F,
                          .frequency_penalty = penalties ? .3F : 0.0F,
                          .presence_penalty = penalties ? .5F : 0.0F,
                          .constraint = constraint};
    SamplerState constrained(config, std::array<TokenId, 2>{1, 1});
    const std::array<TokenId, 3> generated{13, 1, 14};
    constrained.Accept(generated);
    config.constraint.reset();
    SamplerState control(config, std::array<TokenId, 2>{1, 1});
    control.Accept(generated);
    auto generated_state = constraint->grammar->Start();
    for (auto token : generated)
      generated_state =
          vocabulary->Accept(*constraint->grammar, generated_state, token);
    const auto allowed = constraint->Allowed(generated_state);
    for (const auto score : {-3.0F, 0.0F, 1.0F}) {
      std::fill(logits.begin(), logits.end(), INFINITY);
      logits[1] = logits[2] = score;
      logits[4] = NAN;
      auto masked = logits;
      for (std::size_t i = 0; i < masked.size(); ++i)
        if (!(*allowed)[i])
          masked[i] = -INFINITY;
      const auto expected = control.Sample(masked);
      assert(constrained.Sample(logits) == expected);
      assert(constrained.Distribution(logits).probability(expected) == 1);
    }
  }
  std::fill(logits.begin(), logits.end(),
            -std::numeric_limits<float>::infinity());
  bool rejected = false;
  try {
    (void)sampler.Sample(logits);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    (void)greedy.Sample(logits);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
}

TEST_CASE("TestStringMaskCache") {
  const std::vector<std::string> pieces{
      "{\"x\":\"",      "a",    "abcdef", "\"}",  "\\u0061",
      "\\uD83D\\uDE00", "\xc2", "\x80",   "a\"}", ""};
  auto vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == pieces.size() - 1};
      });
  for (bool pattern : {false, true}) {
    auto schema = parse(R"({
      "type":"object","properties":{"x":{
        "type":"string","minLength":1,"maxLength":48}},
      "required":["x"],"additionalProperties":false})");
    if (pattern)
      schema["properties"]["x"]["pattern"] = "^[a-z]+$";
    TokenConstraint constraint;
    constraint.grammar = JsonConstraint::Compile(schema, true);
    constraint.vocabulary = vocabulary;
    auto at = [&](std::size_t count) {
      auto state = vocabulary->Accept(*constraint.grammar,
                                      constraint.grammar->Start(), 0);
      for (std::size_t i = 0; i < count; ++i)
        state = vocabulary->Accept(*constraint.grammar, state, 1);
      return state;
    };
    const auto one = at(1), five = at(5);
    assert(one != five);
    assert(constraint.Allowed(one) == constraint.Allowed(five));
    const auto near = at(47);
    const auto mask = constraint.Allowed(near);
    assert((*mask)[1] && !(*mask)[2] && (*mask)[3] && (*mask)[4]);
    assert((*mask)[5] == !pattern);
    assert(!(*mask)[9]);
    auto last = vocabulary->Accept(*constraint.grammar, near, 4);
    const auto full = constraint.Allowed(last);
    assert(!(*full)[1] && !(*full)[2] && (*full)[3] && !(*full)[4]);
    if (!pattern) {
      auto partial = vocabulary->Accept(*constraint.grammar, near, 6);
      assert((*constraint.Allowed(partial))[7]);
      assert(!(*constraint.Allowed(partial))[3]);
      partial = vocabulary->Accept(*constraint.grammar, partial, 7);
      assert(*constraint.Allowed(partial) == *full);
    }
  }
  {
    const auto schema = parse(R"({
      "type":"object","properties":{"x":{"type":"string","minLength":48,
      "maxLength":96}},"required":["x"],"additionalProperties":false})");
    TokenConstraint constraint;
    constraint.grammar = JsonConstraint::Compile(schema, true);
    constraint.vocabulary = vocabulary;
    auto state =
        vocabulary->Accept(*constraint.grammar, constraint.grammar->Start(), 0);
    const auto empty = constraint.Allowed(state);
    for (int i = 0; i < 16; ++i)
      state = vocabulary->Accept(*constraint.grammar, state, 1);
    assert(constraint.Allowed(state) == empty);
    assert(!(*empty)[3] && !(*empty)[8]);
    for (int i = 16; i < 47; ++i)
      state = vocabulary->Accept(*constraint.grammar, state, 1);
    const auto near = constraint.Allowed(state);
    assert(near != empty && !(*near)[3] && (*near)[8]);
    state = vocabulary->Accept(*constraint.grammar, state, 1);
    assert((*constraint.Allowed(state))[3]);
  }
  // Character limits count Unicode scalars, not escaped bytes, and do not
  // impose the old 64 KiB serialized-prefix ceiling.
  auto schema = parse(R"({
    "type":"object","properties":{"x":{"type":"string","minLength":70000,
    "maxLength":70000}},"required":["x"],"additionalProperties":false})");
  auto grammar = JsonConstraint::Compile(schema, true);
  const auto content = std::string(69999, 'a') + "\\uD83D\\uDE00";
  assert(Accepts(*grammar, "{\"x\":\"" + content + "\"}"));
  assert(!Accepts(*grammar, "{\"x\":\"" + content + "a\"}"));
  // Large minLength must not require one allocated DFA frontier per character.
  schema["properties"]["x"]["pattern"] = "^(?:ab)+$";
  schema["properties"]["x"]["minLength"] = 1048575;
  schema["properties"]["x"]["maxLength"] = 1048576;
  grammar = JsonConstraint::Compile(schema, true);
  assert(!grammar->Start().empty());
}

TEST_CASE("TestRepeatedStringPredicates") {
  const auto grammar = JsonConstraint::Compile(parse(R"({
    "type": "object",
    "properties": {
      "a": {"type": "string", "pattern": "^a+$", "maxLength": 2},
      "b": {"type": "string", "pattern": "^a+$", "minLength": 2, "maxLength": 2},
      "c": {"type": "string", "pattern": "^a+$", "maxLength": 3},
      "d": {"type": "string", "pattern": "^b+$", "maxLength": 3}
    },
    "required": ["a", "b", "c", "d"],
    "additionalProperties": false
  })"),
                                               true);
  assert(Accepts(*grammar, R"({"a":"a","b":"aa","c":"aaa","d":"bbb"})"));
  assert(!Accepts(*grammar, R"({"a":"a","b":"a","c":"aaa","d":"bbb"})"));
  assert(!Accepts(*grammar, R"({"a":"a","b":"aaa","c":"aaa","d":"bbb"})"));
  assert(!Accepts(*grammar, R"({"a":"a","b":"aa","c":"aaaa","d":"bbb"})"));
  assert(!Accepts(*grammar, R"({"a":"a","b":"aa","c":"aaa","d":"aaa"})"));
}

TEST_CASE("TestUnsupportedPatterns") {
  for (const auto pattern :
       {R"((a)\1)", "(?<=a)b", "(?i)a", "(?:(?=a)a)*", R"(\_)", R"(\01)"}) {
    auto schema = parse(R"({
      "type":"object","properties":{"x":{"type":"string"}},
      "required":["x"],"additionalProperties":false})");
    schema["properties"]["x"]["pattern"] = pattern;
    bool rejected = false;
    try {
      (void)JsonConstraint::Compile(schema, true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

TEST_CASE("TestNativeRequestMaskReuse") {
  const auto arguments =
      JsonConstraint::ToolParameters(parse(R"({
    "type":"object","properties":{"value":{"type":"string"}},
    "required":["value"],"additionalProperties":false})"),
                                     false, JsonConstraint::ToolFormat::kQwen);
  TokenConstraint binding;
  binding.grammar =
      JsonConstraint::WithTools(nullptr, {{"record", arguments}}, false, true,
                                JsonConstraint::ToolFormat::kQwen);
  binding.vocabulary =
      std::make_shared<ConstraintVocabulary>(129, [](std::uint32_t id) {
        return ConstraintVocabulary::Piece{
            id == 128 ? "" : std::string(1, static_cast<char>(id)), id == 128};
      });
  const auto initial = binding.grammar->Start();
  const auto first = binding.Allowed(initial);
  auto state = initial;
  for (const unsigned char byte : std::string_view(
           "<tool_call>\n<function=record>\n<parameter=value>\nalpha\n"
           "</parameter>\n</function>\n</tool_call>")) {
    state = binding.grammar->Advance(state, byte);
    assert(!state.empty());
    (void)binding.Allowed(state);
  }
  assert(binding.grammar->Complete(state));
  // Every new request starts here. Argument masks must not evict this mask
  // and force another full-vocabulary traversal on a warm cache hit.
  assert(binding.Allowed(initial) == first);
}
