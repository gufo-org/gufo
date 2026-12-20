#include "src/runtime/constraint/json_constraint.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "src/runtime/constraint/json_constraint_describe.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/runtime/constraint/typed_tagged_syntax.hpp"

using gufo::json::parse;
using namespace gufo::sampling;
using namespace gufo::sampling::test;

bool Accepts(const JsonConstraint& grammar, std::string_view text) {
  auto state = grammar.Start();
  for (unsigned char byte : text) {
    state = grammar.Advance(state, byte);
    if (state.empty())
      return false;
  }
  return grammar.Complete(state);
}

// Mistral's calls have no close literal: [TOOL_CALLS]NAME[ARGS]{...} ends with
// its JSON object. A syntax may omit close only when JSON arguments follow a
// name suffix; tagged and keyword arguments have no such end.
void TestToolSyntaxWithoutClose() {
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
void TestRequiredTaggedCallLeadingSpace() {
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

void TestNativeToolRequiredAlternatives() {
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
void TestToolChoiceNoneForbidsCalls() {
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

void TestWideNativeArgumentOrder() {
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

void TestJsonLanguage() {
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

void TestSchemaLanguage() {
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
void TestTypeUnions() {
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

void TestRejectedSchemas() {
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
void TestRootAnyOfObjects() {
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

void TestSchemaSizeLimit() {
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
void TestSchemaAnnotations() {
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

void TestSchemaIntersections() {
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

void TestMixedEnumValues() {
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

void TestPrimitiveConstraints() {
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

// Response formats follow llama.cpp (#580): objects that declare properties
// stay closed unless additionalProperties is true or a schema, and objects
// without properties admit any keys. Tool schemas keep the closed contract.
void TestOpenResponseObjects() {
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

void TestIntegerBoundsAndRecursion() {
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

void TestTokensAndSampling() {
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

void TestStringMaskCache() {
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

void TestRepeatedStringPredicates() {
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

void TestUnsupportedPatterns() {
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

void TestNativeRequestMaskReuse() {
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

void TestReasoningConstraint() {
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

void TestAutomaticTools() {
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

void TestNativeTools() {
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

void TestOpenNativeTools() {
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

void TestNonStrictAgentTools() {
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

void TestUntypedNonStrictTools() {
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

void TestMixedBestEffortToolRoutes() {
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

void TestToolSchemaSafety() {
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
void TestNativeToolSchemaMatrix() {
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
void TestLlamaCppToolGrammarGoldens() {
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

// An invented native syntax, absent from ToolFormat, with non-JSON value
// framing: `<<invoke:NAME>>{key:«text»,n:1}<</invoke>>`, guillemet strings,
// bare keys, no whitespace and sorted members.
JsonConstraint::ToolSyntax LedgerSyntax() {
  return {
      .open = "<<invoke:",
      .name_prefix = "",
      .name_suffix = ">>",
      .close = "<</invoke>>",
      .name_delimiters = ">",
      .values = {.string_open = "«",
                 .string_close = "»",
                 .bare_keys = true,
                 .whitespace = false,
                 .sorted_keys = true},
      .reasoning_header = true,
  };
}

// any_order_root: a closed root object's members in any order, each once,
// with its required members; nested objects keep schema order. Narrow (subset
// rules) and wide (argument sets, more than 10 members) objects.
void TestAnyOrderRootArguments() {
  JsonConstraint::ToolSyntax syntax{
      .open = "[TOOL_CALLS]", .name_suffix = "[ARGS]", .name_delimiters = "<"};
  syntax.values.any_order_root = true;
  const auto narrow = parse(R"({"type":"object","properties":{
    "action":{"type":"string","enum":["update"]},
    "status":{"type":"string","enum":["pending","completed"]},
    "id":{"type":"integer"},
    "meta":{"type":"object","properties":{"a":{"type":"integer"},
      "b":{"type":"integer"}},"additionalProperties":false}},
    "required":["action","id"],"additionalProperties":false})");
  const auto p = JsonConstraint::ToolParameters(narrow, false, syntax);
  assert(Accepts(*p, R"({"action": "update", "id": 1})"));
  assert(Accepts(*p, R"({"id": 1, "action": "update"})"));
  assert(
      Accepts(*p, R"({"action": "update", "id": 1, "status": "completed"})"));
  assert(Accepts(*p, R"({"status": "pending", "id": 2, "action": "update"})"));
  assert(Accepts(*p,
                 R"({"meta": {"a": 1, "b": 2}, "id": 1, "action": "update"})"));
  assert(!Accepts(
      *p, R"({"meta": {"b": 2, "a": 1}, "id": 1, "action": "update"})"));
  assert(!Accepts(*p, R"({"action": "update"})"));
  assert(!Accepts(*p, R"({"action": "update", "id": 1, "id": 2})"));
  assert(!Accepts(*p, R"({"action": "update", "id": 1,})"));
  assert(!Accepts(*p, R"({, "action": "update", "id": 1})"));
  assert(!Accepts(*p, R"({"action": "update", "id": 1, "x": 0})"));
  // 12 members (as #641's todo tool): argument sets.
  auto wide = parse(R"({"type":"object","properties":{},
    "required":["action"],"additionalProperties":false})");
  for (const char* name :
       {"action", "subject", "description", "activeForm", "status", "blockedBy",
        "addBlockedBy", "removeBlockedBy", "owner", "metadata", "id",
        "includeDeleted"})
    wide["properties"][name] = parse(R"({"type":"integer"})");
  const auto w = JsonConstraint::ToolParameters(wide, false, syntax);
  assert(Accepts(*w, R"({"action": 1, "id": 1, "status": 2})"));
  assert(Accepts(*w, R"({"status": 2, "action": 1})"));
  assert(Accepts(*w, R"({"includeDeleted": 0, "subject": 3, "action": 1})"));
  assert(!Accepts(*w, R"({"id": 1, "status": 2})"));
  assert(!Accepts(*w, R"({"action": 1, "id": 1, "id": 1})"));
  assert(!Accepts(*w, R"({})"));
  // Without the flag, optional members in schema order, as before: id
  // (declared after status) cannot precede it.
  JsonConstraint::ToolSyntax ordered = syntax;
  ordered.values.any_order_root = false;
  const auto o = JsonConstraint::ToolParameters(wide, false, ordered);
  assert(Accepts(*o, R"({"action": 1, "status": 2, "id": 1})"));
  assert(!Accepts(*o, R"({"action": 1, "id": 1, "status": 2})"));
}

void TestProviderToolSyntax() {
  const auto syntax = LedgerSyntax();
  const auto schema = parse(R"({"type":"object","properties":{
    "units":{"type":"string","enum":["metric","imperial"]},
    "city":{"type":"string","minLength":1},
    "days":{"type":"integer","minimum":1,"maximum":7},
    "a:b":{"type":"boolean"},
    "options":{"type":"object","properties":{"zone":{"type":"string"},
      "alerts":{"type":"array","items":{"type":"integer"}}},
      "required":["zone"],"additionalProperties":false}},
    "required":["city","days"],"additionalProperties":false})");
  const auto parameters = JsonConstraint::ToolParameters(schema, false, syntax);
  assert(parameters == JsonConstraint::ToolParameters(schema, false, syntax));
  // Sorted members, bare keys, guillemet strings and compact JSON scalars.
  assert(Accepts(*parameters, "{city:«Paris»,days:3}"));
  assert(Accepts(*parameters,
                 "{«a:b»:true,city:«Paris»,days:3,"
                 "options:{alerts:[1,2],zone:«CET»},units:«metric»}"));
  // Undelimited keys need quoting, string text may contain JSON quotes and
  // other dialects' markers, and the predicates still apply.
  assert(Accepts(*parameters, "{city:«\"<tool_call>\"»,days:7}"));
  assert(!Accepts(*parameters, "{city:«»,days:3}"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:8}"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:«3»}"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:3,units:«kelvin»}"));
  assert(!Accepts(*parameters, "{days:3}"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:}"));
  assert(!Accepts(*parameters, "{city:«Pa»ris»,days:3}"));
  assert(!Accepts(*parameters, "{days:3,city:«Paris»}"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:3,extra:1}"));
  assert(!Accepts(*parameters, "{a:b:true,city:«Paris»,days:3}"));
  assert(!Accepts(*parameters, "{city: «Paris»,days:3}"));
  assert(!Accepts(*parameters, R"({"city":"Paris","days":3})"));
  assert(!Accepts(*parameters, "{city:«Paris»,days:3,options:{}}"));

  // Strict schemas keep their contract; unsupported ones are errors.
  const auto strict = parse(R"({"type":"object","properties":{
    "path":{"type":"string"},"lines":{"type":["integer","null"]}},
    "required":["path","lines"],"additionalProperties":false})");
  const auto exact = JsonConstraint::ToolParameters(strict, true, syntax);
  assert(Accepts(*exact, "{lines:null,path:«/tmp/a»}"));
  assert(Accepts(*exact, "{lines:4,path:«/tmp/a»}"));
  assert(!Accepts(*exact, "{path:«/tmp/a»}"));
  bool rejected = false;
  try {
    (void)JsonConstraint::ToolParameters(
        parse(R"({"type":"object","properties":{"x":{"not":{}}},
          "required":["x"],"additionalProperties":false})"),
        true, syntax);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  // A string the delimiters cannot carry is no exact grammar either.
  rejected = false;
  try {
    (void)JsonConstraint::ToolParameters(
        parse(R"({"type":"object","properties":{"x":{"const":"a»b"}},
          "required":["x"],"additionalProperties":false})"),
        true, syntax);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  // Best effort: an untyped or unsupported schema keeps the envelope with any
  // object in the provider's value syntax.
  // An open schema keeps the envelope with any object in the value syntax.
  const auto open = JsonConstraint::ToolParameters(
      parse(R"({"type":"object","additionalProperties":true})"), false, syntax);
  assert(open == JsonConstraint::OpenToolParameters(syntax));
  assert(Accepts(*open, "{}"));
  assert(Accepts(*open, "{x:1,y:«s»,z:[true,null,{w:«v»}]}"));
  assert(!Accepts(*open, R"({x:"s"})"));
  assert(!Accepts(*open, "{x:1 }"));
  assert(!Accepts(*open, "{«x:1}"));
  // An empty schema declares no arguments, as on the built-in routes.
  const auto none = JsonConstraint::ToolParameters(parse("{}"), false, syntax);
  assert(Accepts(*none, "{}"));
  assert(!Accepts(*none, "{x:1}"));
  // Where the JSON route falls back to any object, so does the native one.
  const auto guided = JsonConstraint::ToolParameters(
      parse(R"({"type":"object","properties":{"x":{"not":{}}}})"), false,
      syntax);
  assert(guided == open);
  assert(JsonConstraint::OpenToolParameters(syntax) ==
         JsonConstraint::OpenToolParameters(syntax));

  const std::string call = "<<invoke:weather>>{city:«Paris»,days:3}<</invoke>>";
  const std::string other = "<<invoke:clock>>{}<</invoke>>";
  const auto empty =
      JsonConstraint::ToolParameters(parse(R"({"type":"object","properties":{},
        "additionalProperties":false})"),
                                     false, syntax);
  const std::vector<JsonConstraint::Tool> tools{{"weather", parameters},
                                                {"clock", empty}};
  // tool_choice=required: only whitespace may precede the native marker.
  const auto required =
      JsonConstraint::WithTools(nullptr, tools, true, false, syntax);
  assert(required ==
         JsonConstraint::WithTools(nullptr, tools, true, false, syntax));
  assert(Accepts(*required, call));
  assert(Accepts(*required, "\n" + other));
  assert(!Accepts(*required, "I will call it. " + call));
  assert(!Accepts(*required, "plain answer"));
  assert(!Accepts(*required, call + other));
  assert(!Accepts(*required,
                  "<<invoke:unknown>>{city:«Paris»,days:3}<</invoke>>"));
  assert(!Accepts(*required, "<<invoke:weather>>{city:«Paris»}<</invoke>>"));
  assert(
      !Accepts(*required,
               R"(<tool_call>{"name":"weather","arguments":{}}</tool_call>)"));
  const auto parallel =
      JsonConstraint::WithTools(nullptr, tools, true, true, syntax);
  assert(Accepts(*parallel, call + other));
  assert(Accepts(*parallel, call + "\n" + other));
  // tool_choice=auto: prose, including another dialect's markers, is text.
  const auto automatic =
      JsonConstraint::WithTools(nullptr, tools, false, true, syntax);
  assert(Accepts(*automatic, "plain answer"));
  assert(Accepts(*automatic,
                 R"(<tool_call>{"name":"weather"}</tool_call> <|tool_call>)"));
  assert(Accepts(*automatic, "Checking. " + call + " Then " + other));
  assert(!Accepts(*automatic, "Checking. <<invoke:weather>>{days:3}"));
  // A response format closes the output after the calls.
  const auto answer = JsonConstraint::Object();
  const auto formatted =
      JsonConstraint::WithTools(answer, tools, false, false, syntax);
  assert(Accepts(*formatted, R"({"final":true})"));
  assert(Accepts(*formatted, call));
  assert(!Accepts(*formatted, call + " trailing"));
  // The reasoning phase ends at the native call header.
  const auto thinking = JsonConstraint::WithReasoning(required);
  assert(Accepts(*thinking, "Need the weather." + call));
  assert(Accepts(*thinking, "Need the weather.</think>" + call));
  assert(
      Accepts(*thinking, "Quoted `<<invoke:` stays thought.</think>" + call));
  assert(!Accepts(*thinking, "Need the weather.</think>no call"));
  // Tool names the parser could not delimit cannot be constrained.
  rejected = false;
  try {
    (void)JsonConstraint::WithTools(nullptr, {{"a>b", empty}}, true, false,
                                    syntax);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

// Reasoning framed by provider delimiters: a multi-token opener with a newline,
// a close whose prefix overlaps itself, and both the prompt-opened phase and
// the phase the model opens itself.
void TestProviderReasoningMarkup() {
  constexpr std::string_view open = "[[ponder>>\n", close = "<<ponder]]";
  // The default markup is the classic grammar, for every answer shape.
  const auto object = JsonConstraint::Object();
  const auto qwen_tools = JsonConstraint::WithTools(
      nullptr,
      {{"a",
        JsonConstraint::OpenToolParameters(JsonConstraint::ToolFormat::kQwen)}},
      false, true, JsonConstraint::ToolFormat::kQwen);
  const auto dsml_tools = JsonConstraint::WithTools(
      object,
      {{"a", JsonConstraint::OpenToolParameters(TypedTaggedBlockSyntax())}},
      true, false, TypedTaggedBlockSyntax());
  for (const auto& answer : {object, qwen_tools, dsml_tools}) {
    assert(JsonConstraint::WithReasoning(answer) ==
           JsonConstraint::WithReasoning(answer, "</think>"));
    assert(JsonConstraint::WithReasoning(answer) ==
           JsonConstraint::WithReasoning(answer, "</think>", ""));
    assert(JsonConstraint::WithReasoning(answer, close) !=
           JsonConstraint::WithReasoning(answer));
  }
  bool rejected = false;
  try {
    (void)JsonConstraint::WithReasoning(object, "");
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  const auto syntax = LedgerSyntax();
  const auto schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"}},"required":["city"],
    "additionalProperties":false})");
  const std::vector<JsonConstraint::Tool> tools{
      {"weather", JsonConstraint::ToolParameters(schema, true, syntax)}};
  const std::string call = "<<invoke:weather>>{city:«Paris»}<</invoke>>";
  const auto required =
      JsonConstraint::WithTools(nullptr, tools, true, false, syntax);
  // Prompt-opened reasoning, then a call.
  const auto opened = JsonConstraint::WithReasoning(required, close);
  assert(Accepts(*opened, "Need the weather.<<ponder]]" + call));
  assert(Accepts(*opened, "Need the weather.<<ponder]]\n" + call));
  assert(Accepts(*opened, "Need the weather." + call));
  assert(Accepts(*opened, "Overlap <<<ponder]]" + call));
  assert(Accepts(*opened, "Quoted `<<invoke:` stays.<<ponder]]" + call));
  assert(!Accepts(*opened, "Need the weather.<<ponder]]no call"));
  assert(!Accepts(*opened, "Need the weather.</think>no call"));
  // Reasoning the model opens itself.
  const auto automatic = JsonConstraint::WithReasoning(required, close, open);
  assert(Accepts(*automatic, "[[ponder>>\nNeed the weather.<<ponder]]" + call));
  assert(Accepts(*automatic, "[[ponder>>\nNeed the weather." + call));
  assert(Accepts(*automatic, call));
  assert(!Accepts(*automatic, "<think>\nNeed the weather.</think>" + call));
  assert(!Accepts(*automatic, "[[ponder>>Need the weather.<<ponder]]" + call));
  assert(!Accepts(*automatic, "Need the weather.<<ponder]]" + call));
  // Automatic tool choice keeps reasoning-only and plain answers.
  const auto optional = JsonConstraint::WithReasoning(
      JsonConstraint::WithTools(nullptr, tools, false, false, syntax), close,
      open);
  assert(Accepts(*optional, "[[ponder>>\nThinking only"));
  assert(Accepts(*optional, "[[ponder>>\nPlan.<<ponder]]Plain answer."));
  assert(Accepts(*optional, "Plain answer."));
  // A response format without tools: the provider's close alone ends the
  // phase, including after an overlapping prefix.
  const auto formatted = JsonConstraint::WithReasoning(object, close);
  assert(Accepts(*formatted, "Plan.<<ponder]]{\"x\":1}"));
  assert(Accepts(*formatted, "Plan <<<ponder]]{\"x\":1}"));
  assert(Accepts(*formatted, "Plan.</think> is text.<<ponder]]{}"));
  assert(!Accepts(*formatted, "Plan.</think>{\"x\":1}"));
  const auto framed = JsonConstraint::WithReasoning(object, close, open);
  assert(Accepts(*framed, "[[ponder>>\nPlan.<<ponder]]{}"));
  assert(Accepts(*framed, "{}"));
  assert(!Accepts(*framed, "<think>\nPlan.</think>{}"));
  assert(!Accepts(*framed, "[[ponder>>\nPlan.</think>{}"));
}

// V4 DSML tag text in the V4.1 spelling: a space after ｜DSML｜ and the call
// block named `calls`.
std::string DsmlVariant(std::string text) {
  static constexpr std::pair<std::string_view, std::string_view> kTags[] = {
      {"｜DSML｜tool_calls", "｜DSML｜ calls"},
      {"｜DSML｜invoke", "｜DSML｜ invoke"},
      {"｜DSML｜parameter", "｜DSML｜ parameter"},
  };
  for (const auto& [from, to] : kTags)
    for (auto at = text.find(from); at != std::string::npos;
         at = text.find(from, at + to.size()))
      text.replace(at, from.size(), to);
  return text;
}

// A tagged dialect variant needs only provider data: the typed-tagged block
// descriptor with other tag text (DeepSeek V4.1's spelling) accepts exactly
// the translated outputs.
void TestProviderTaggedSyntax() {
  using Format = Dialect;
  auto variant = Syntax(Format::kTypedTagged);
  for (auto* text : {&variant.open, &variant.name_prefix, &variant.close,
                     &variant.block_close, &variant.tagged->parameter_open,
                     &variant.tagged->value_close})
    *text = DsmlVariant(*text);
  assert(variant.open == "<｜DSML｜ calls>");
  assert(variant.tagged->parameter_open == "<｜DSML｜ parameter name=\"");
  bool rejected = false;
  try {
    (void)JsonConstraint::Syntax(JsonConstraint::ToolFormat::kJson);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  // Former llama.cpp deepseek.cpp parity rows (one per schema route and
  // verdict class), with the verdicts gufo recorded for them: the parameter
  // tags of one `record` call and whether that call is accepted.
  struct Row {
    std::string_view parameters;
    std::string_view arguments;
    bool accepted;
  };
  constexpr std::string_view kString =
      R"({"type":"object","properties":{"v":{"type":"string"}},)"
      R"("required":["v"]})";
  constexpr std::string_view kBounds =
      R"({"type":"object","properties":{"v":{"type":"integer",)"
      R"("exclusiveMinimum":0,"maximum":9007199254740991}},"required":["v"]})";
  constexpr std::string_view kObject =
      R"({"type":"object","properties":{"v":{"type":"object","properties":)"
      R"({"x":{"type":"integer"}},"required":["x"]}},"required":["v"]})";
  constexpr std::string_view kClosed =
      R"({"type":"object","properties":{"v":{"type":"string"}},)"
      R"("required":["v"],"additionalProperties":false})";
  const Row rows[] = {
      {kString,
       "<｜DSML｜parameter name=\"v\" string=\"true\">plain text"
       "</｜DSML｜parameter>\n",
       true},
      {kString, "", false},
      {kString,
       "<｜DSML｜parameter name=\"v\" string=\"true\">plain text"
       "</｜DSML｜parameter>\n<｜DSML｜parameter name=\"zz\" "
       "string=\"false\">1</｜DSML｜parameter>\n",
       false},
      {R"({"type":"object","properties":{"v":{"type":"string",)"
       R"("pattern":"^[0-9]{4}$"}},"required":["v"]})",
       "<｜DSML｜parameter name=\"v\" string=\"false\">2026"
       "</｜DSML｜parameter>\n",
       false},
      {kBounds,
       "<｜DSML｜parameter name=\"v\" string=\"false\">240000"
       "</｜DSML｜parameter>\n",
       true},
      {kBounds,
       "<｜DSML｜parameter name=\"v\" string=\"true\">x</｜DSML｜parameter>\n",
       false},
      {R"({"type":"object","properties":{"v":{"anyOf":[{"type":"integer"},)"
       R"({"type":"null"}]}},"required":["v"]})",
       "<｜DSML｜parameter name=\"v\" string=\"false\">null"
       "</｜DSML｜parameter>\n",
       true},
      {kObject,
       "<｜DSML｜parameter name=\"v\" string=\"false\">{\"x\": 1}"
       "</｜DSML｜parameter>\n",
       true},
      {kObject,
       "<｜DSML｜parameter name=\"v\" string=\"false\">{\"x\": \"a\"}"
       "</｜DSML｜parameter>\n",
       false},
      {R"({"type":"object","properties":{"v":{"type":"integer"}},)"
       R"("required":["v"]})",
       "<｜DSML｜parameter name=\"v\" string=\"false\">10000000000000000"
       "</｜DSML｜parameter>\n",
       false},
      {kClosed,
       "<｜DSML｜parameter name=\"v\" string=\"true\">archive.txt\n"
       "</｜DSML｜parameter>\n",
       true},
      {kClosed,
       "<｜DSML｜parameter name=\"v\" string=\"true\">archive.txt"
       "</｜DSML｜parameter></｜DSML｜parameter>\n",
       false},
  };
  for (const auto& row : rows) {
    const auto parameters = parse(std::string(row.parameters));
    const std::string output =
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n" +
        std::string(row.arguments) + "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    for (const bool parallel : {false, true}) {
      const auto v4 = WithTools(
          nullptr,
          {{"record", ToolParameters(parameters, false, Format::kTypedTagged)}},
          true, parallel, Format::kTypedTagged);
      const auto v41 = JsonConstraint::WithTools(
          nullptr,
          {{"record",
            JsonConstraint::ToolParameters(parameters, false, variant)}},
          true, parallel, variant);
      assert(Accepts(*v4, output) == row.accepted);
      assert(Accepts(*v4, output) == Accepts(*v41, DsmlVariant(output)));
      assert(!Accepts(*v41, output) || DsmlVariant(output) == output);
    }
  }
  // Untyped key/value tags in another layout, where only the schema types
  // values: strings raw, other values JSON.
  const JsonConstraint::ToolSyntax pairs{
      .open = "<tool_call>",
      .name_prefix = "",
      .name_suffix = "\n",
      .close = "</tool_call>",
      .name_delimiters = "\n<",
      .tagged =
          JsonConstraint::TaggedArguments{
              .parameter_open = "<arg_key>",
              .raw_value_open = "</arg_key>\n<arg_value>",
              .typed_value_open = "</arg_key>\n<arg_value>",
              .value_close = "</arg_value>",
              .parameter_separator = "\n",
          },
  };
  const auto weather = parse(R"({"type":"object","properties":{
    "city":{"type":"string"},"days":{"type":"integer"}},
    "required":["city"],"additionalProperties":false})");
  const auto paired = JsonConstraint::WithTools(
      nullptr, {{"get", JsonConstraint::ToolParameters(weather, false, pairs)}},
      true, true, pairs);
  const std::string city =
      "<arg_key>city</arg_key>\n<arg_value>Paris 75</arg_value>\n";
  assert(Accepts(*paired, "<tool_call>get\n" + city + "</tool_call>"));
  assert(Accepts(*paired,
                 "<tool_call>get\n<arg_key>days</arg_key>\n<arg_value>3"
                 "</arg_value>\n" +
                     city + "</tool_call>\n<tool_call>get\n" + city +
                     "</tool_call>"));
  assert(!Accepts(*paired,
                  "<tool_call>get\n<arg_key>days</arg_key>\n"
                  "<arg_value>x</arg_value>\n" +
                      city + "</tool_call>"));
  assert(!Accepts(*paired, "<tool_call>get\n</tool_call>"));
  assert(!Accepts(*paired, "<tool_call>get\n" + city + "</tool_call> more"));
  // Each dialect's routes are its descriptor's (for kQwen, the ToolFormat
  // overload is the built-in descriptor).
  const auto schema = parse(R"({"type":"object","properties":{
    "text":{"type":"string"}},"required":["text"],"additionalProperties":false})");
  for (const auto format : {Format::kQwen, Format::kTypedTagged})
    assert(ToolParameters(schema, false, format) ==
           JsonConstraint::ToolParameters(schema, false, Syntax(format)));
}

// #1999: MiniMax-M3.1's tags, where each value's closer repeats its key and
// every tag carries a namespace token.
void TestProviderKeyedCloserSyntax() {
  const std::string ns = "]<]minimax[>[";
  const JsonConstraint::ToolSyntax minimax{
      .open = ns + "<tool_call>",
      .name_prefix = "\n" + ns + "<invoke name=\"",
      .name_suffix = "\">",
      .close = ns + "</invoke>",
      .block_close = "\n" + ns + "</tool_call>",
      .tagged =
          JsonConstraint::TaggedArguments{
              .parameter_open = ns + "<",
              .raw_value_open = ">",
              .typed_value_open = ">",
              .value_close_prefix = ns + "</",
              .value_close_suffix = ">",
          },
  };
  assert(minimax.tagged->Close("city") == ns + "</city>");
  assert(Syntax(Dialect::kQwen).tagged->Close("city") == "\n</parameter>\n");
  const auto weather = parse(R"({"type":"object","properties":{
    "city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]},
    "days":{"type":"integer"}},
    "required":["city","unit"],"additionalProperties":false})");
  const auto grammar = JsonConstraint::WithTools(
      nullptr,
      {{"get_weather",
        JsonConstraint::ToolParameters(weather, false, minimax)}},
      true, false, minimax);
  const auto call = [&](const std::string& arguments) {
    return ns + "<tool_call>\n" + ns + "<invoke name=\"get_weather\">" +
           arguments + ns + "</invoke>\n" + ns + "</tool_call>";
  };
  const auto tag = [&](const std::string& key, const std::string& value,
                       const std::string& closer) {
    return ns + "<" + key + ">" + value + ns + "</" + closer + ">";
  };
  assert(Accepts(*grammar, call(tag("city", "Recife", "city") +
                                tag("unit", "c", "unit"))));
  assert(Accepts(*grammar,
                 call(tag("unit", "f", "unit") + tag("days", "3", "days") +
                      tag("city", "São Paulo </b>", "city"))));
  // A closer naming another key is refused.
  assert(!Accepts(*grammar, call(tag("city", "Recife", "unit") +
                                 tag("unit", "c", "unit"))));
  assert(!Accepts(*grammar, call(tag("city", "Recife", "city") +
                                 tag("unit", "c", "city"))));
  assert(!Accepts(*grammar, call(tag("city", "Recife", "city") +
                                 tag("unit", "x", "unit"))));
  assert(!Accepts(
      *grammar, call(tag("city", "Recife", "city") + tag("unit", "c", "unit") +
                     tag("days", "x", "days"))));
  assert(!Accepts(*grammar, call(tag("city", "Recife", "city"))));
  // The loose route (a pattern it cannot enforce in raw text) and open
  // parameters keep the keyed closers.
  const auto patterned = parse(R"({"type":"object","properties":{
    "v":{"type":"string","pattern":"^[0-9]{4}$"}},"required":["v"]})");
  const auto loose = JsonConstraint::WithTools(
      nullptr,
      {{"get_weather",
        JsonConstraint::ToolParameters(patterned, false, minimax)}},
      true, false, minimax);
  assert(Accepts(*loose, call(tag("v", "2026", "v"))));
  assert(!Accepts(*loose, call(tag("v", "2026", "w"))));
  const auto open = JsonConstraint::WithTools(
      nullptr, {{"get_weather", JsonConstraint::OpenToolParameters(minimax)}},
      true, false, minimax);
  assert(Accepts(*open, call(tag("any", "text", "any") + tag("n", "1", "n"))));
  assert(Accepts(*open, call("")));
  assert(!Accepts(*open, call(tag("any", "text " + ns + "</x", "any"))));
  // Either value_close or both keyed parts, never a mix.
  for (const auto& [close, prefix, suffix] :
       {std::tuple<std::string, std::string, std::string>{"</v>", ns, ">"},
        {"", ns, ""},
        {"", "", ">"},
        {"", "", ""}}) {
    auto invalid = minimax;
    invalid.tagged->value_close = close;
    invalid.tagged->value_close_prefix = prefix;
    invalid.tagged->value_close_suffix = suffix;
    bool rejected = false;
    try {
      (void)JsonConstraint::OpenToolParameters(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

// #2178: with xml_item, nested values are spelled as MiniMax-M3.1's to_xml
// writes them, as llama.cpp's MiniMax-M3 grammar admits them
// (common/parsers/minimax-m3.cpp at 1579b025).
void TestProviderXmlNestedValues() {
  const std::string ns = "]<]minimax[>[";
  const JsonConstraint::ToolSyntax minimax{
      .open = ns + "<tool_call>",
      .name_prefix = "\n" + ns + "<invoke name=\"",
      .name_suffix = "\">",
      .close = ns + "</invoke>",
      .block_close = "\n" + ns + "</tool_call>",
      .tagged =
          JsonConstraint::TaggedArguments{
              .parameter_open = ns + "<",
              .raw_value_open = ">",
              .typed_value_open = ">",
              .value_close_prefix = ns + "</",
              .value_close_suffix = ">",
              .xml_item = "item",
          },
  };
  const auto event = parse(R"({"type":"object","properties":{
    "title":{"type":"string"},
    "attendees":{"type":"array","items":{"type":"object","properties":{
      "name":{"type":"string"},"email":{"type":"string"},
      "note":{"type":"string"}},"required":["name","email"]}},
    "options":{"type":"object","properties":{
      "duration_minutes":{"type":"integer"},
      "reminders":{"type":"array","items":{"type":"integer"}},
      "online":{"type":"boolean"}},
      "required":["duration_minutes","reminders","online"]},
    "label":{"type":["object","string"]},
    "room":{"type":["object","null"],"properties":{"floor":{"type":"integer"}}},
    "extra":{}},
    "required":["title","attendees","options"]})");
  const auto grammar = JsonConstraint::WithTools(
      nullptr,
      {{"create_event", JsonConstraint::ToolParameters(event, false, minimax)}},
      true, false, minimax);
  const auto tag = [&](const std::string& key, const std::string& value) {
    return ns + "<" + key + ">" + value + ns + "</" + key + ">";
  };
  const auto call = [&](const std::string& attendees,
                        const std::string& options,
                        const std::string& rest = "") {
    return ns + "<tool_call>\n" + ns + "<invoke name=\"create_event\">" +
           tag("title", "Design review") + tag("attendees", attendees) +
           tag("options", options) + rest + ns + "</invoke>\n" + ns +
           "</tool_call>";
  };
  const auto ana =
      tag("item", tag("name", "Ana") + tag("email", "ana@example.com"));
  const auto bruno =
      tag("item", tag("name", "Bruno") + tag("email", "bruno@example.com"));
  const auto options = tag("duration_minutes", "45") +
                       tag("reminders", tag("item", "10") + tag("item", "5")) +
                       tag("online", "true");
  assert(Accepts(*grammar, call(ana + bruno, options)));
  // SPACE_RULE separates elements and may end a container.
  assert(
      Accepts(*grammar, call("\n  " + ana + "\n  " + bruno + "\n", options)));
  assert(!Accepts(*grammar, call("\n\n\n" + ana, options)));
  // Optional members follow the required ones, in any order.
  assert(Accepts(*grammar,
                 call(tag("item", tag("name", "Ana") + tag("email", "a@x") +
                                      tag("note", "chair")),
                      options)));
  assert(!Accepts(
      *grammar,
      call(tag("item", tag("email", "a@x") + tag("name", "Ana")), options)));
  // An item that misses a required key is refused, as is the JSON spelling
  // the model fell back to.
  assert(!Accepts(*grammar, call(tag("item", tag("name", "Ana")), options)));
  assert(!Accepts(*grammar, call("[]", options)));
  assert(!Accepts(*grammar,
                  call(ana, R"({"duration_minutes": 45, "reminders": [10, 5], )"
                            R"("online": true})")));
  assert(Accepts(*grammar, call("", options)));
  // Scalars inside are JSON of their schema.
  assert(!Accepts(*grammar,
                  call(ana, tag("duration_minutes", "soon") +
                                tag("reminders", "") + tag("online", "true"))));
  // A union admitting a string is text; one that does not is one of its
  // alternatives; an unconstrained value is JSON.
  assert(Accepts(*grammar, call(ana, options, tag("label", "{\"a\": 1}"))));
  assert(Accepts(*grammar, call(ana, options, tag("room", tag("floor", "2")))));
  assert(Accepts(*grammar, call(ana, options, tag("room", "null"))));
  assert(!Accepts(*grammar, call(ana, options, tag("room", "lobby"))));
  assert(!Accepts(*grammar, call(ana, options, tag("room", "{\"floor\": 2}"))));
  assert(Accepts(*grammar, call(ana, options, tag("extra", "[1, 2]"))));
  assert(!Accepts(*grammar, call(ana, options, tag("extra", "plain"))));
  // Nested elements need per-key closers and untyped openers.
  for (const bool keyed : {false, true}) {
    auto invalid = minimax;
    if (keyed) {
      invalid.tagged->typed_value_open = "> ";
    } else {
      invalid.tagged->value_close = ns + "</v>";
      invalid.tagged->value_close_prefix.clear();
      invalid.tagged->value_close_suffix.clear();
    }
    bool rejected = false;
    try {
      (void)JsonConstraint::OpenToolParameters(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
}

// #1096: after a canonical header the frame newline does not also begin the
// closer, as in llama.cpp's grammar. "<parameter=v>\n</parameter>\n" therefore
// starts a value, and the single-call grammar ends at the value's real closer,
// so the parser must read the same bytes as one call.
void TestQwenFrameNewlineIsNotACloser() {
  using Format = JsonConstraint::ToolFormat;
  for (const auto* name : {"v", " value "}) {
    auto schema = parse(R"({"type":"object","properties":{},
      "additionalProperties":false})");
    schema["properties"][name] = parse(R"({"type":"string"})");
    schema["required"] = gufo::json::Value::array();
    schema["required"].push_back(name);
    const auto grammar = JsonConstraint::WithTools(
        nullptr,
        {{"record",
          JsonConstraint::ToolParameters(schema, true, Format::kQwen)}},
        true, false, Format::kQwen);
    const std::string open =
        std::string("<tool_call>\n<function=record>\n<parameter=") + name +
        ">\n";
    const std::string close = "\n</parameter>\n</function>\n</tool_call>";
    const std::string compact = open + close.substr(1);
    assert(!Accepts(*grammar, compact));
    assert(Accepts(*grammar, open + close));
    assert(Accepts(*grammar, open + "\n" + close));
    assert(!Accepts(*grammar, open + "\n" + close + "</think>"));
    assert(Accepts(*grammar, compact +
                                 "</think><tool_call>\n<function=record>"
                                 "\n<parameter=value>\nalpha" +
                                 close));
  }
}

// #1126: an escaped quote in a hallucinated extra key let repeated }]
// remain viable string contents until max_tokens. Match llama.cpp's default
// for objects with declared properties, including inside native parameters.
void TestNestedToolObjectDefaults() {
  const auto schema = parse(R"({"type":"object","properties":{
    "revision":{"type":"string"},
    "files":{"type":"array","items":{"type":"object","properties":{
      "end_line":{"type":"integer"},"path":{"type":"string"},
      "start_line":{"type":"integer"}},"required":["path"]}}},
    "required":["revision","files"]})");
  using Format = Dialect;
  for (const auto format :
       {Format::kJson, Format::kQwen, Format::kTypedTagged}) {
    for (const bool extras : {false, true}) {
      auto parameters = schema;
      if (extras)
        parameters["properties"]["files"]["items"]["additionalProperties"] =
            true;
      const auto grammar = ToolParameters(parameters, false, format);
      const auto argument = [&](std::string_view files) {
        if (format == Format::kQwen)
          return "<parameter=revision>\nabc\n</"
                 "parameter>\n<parameter=files>\n" +
                 std::string(files) + "\n</parameter>\n";
        if (format == Format::kTypedTagged)
          return "<｜DSML｜parameter name=\"revision\" string=\"true\">abc"
                 "</｜DSML｜parameter>\n<｜DSML｜parameter name=\"files\" "
                 "string=\"false\">" +
                 std::string(files) + "</｜DSML｜parameter>\n";
        return "{\"revision\":\"abc\",\"files\":" + std::string(files) + "}";
      };
      assert(Accepts(*grammar, argument(R"([{"path":"a"}])")));
      assert(
          Accepts(*grammar,
                  argument(R"([{"end_line":100,"path":"a","start_line":1}])")));
      assert(Accepts(*grammar, argument(R"([{"path":"a","note":1}])")) ==
             extras);
      // Schema order and llama.cpp's order (required first, then optional
      // properties in schema order) are both accepted; other orders are not.
      assert(
          Accepts(*grammar,
                  argument(R"([{"path":"a","end_line":100,"start_line":1}])")));
      assert(!Accepts(
          *grammar,
          argument(R"([{"path":"a","start_line":1,"end_line":100}])")));
      assert(!Accepts(*grammar, argument(R"([{"start_line":1,"path":"a"}])")));
      auto state = grammar->Start();
      // The actual failing key follows path/start_line, after the optional
      // end_line slot. It must be rejected before an unbounded string begins.
      const std::string broken =
          R"([{"path":"a","start_line":1,"end_line\":100}]}]}])";
      auto malformed = argument(broken);
      malformed.resize(malformed.find(broken) + broken.size());
      for (const unsigned char byte : malformed)
        state = grammar->Advance(state, byte);
      assert(state.empty() == !extras);
    }
  }
}

// Issue #1166: Flash-Next wrote "start_line": 114000... until the token
// limit. llama.cpp's integral-part and decimal-part allow at most 16 digits.
void TestNumberDigitLimits() {
  const auto field = [](std::string_view schema) {
    return JsonConstraint::Compile(
        parse(R"({"type":"object","properties":{"x":)" + std::string(schema) +
              R"(},"required":["x"],"additionalProperties":false})"),
        true);
  };
  const auto accepts = [](const JsonConstraint& grammar, std::string value) {
    return Accepts(grammar, "{\"x\":" + value + "}");
  };
  const auto digits = [](std::size_t count) {
    return "1" + std::string(count - 1, '0');
  };
  const auto fraction = [](std::size_t count) {
    return "0." + std::string(count, '1');
  };
  for (const std::string_view schema :
       {R"({"type":"integer"})", R"({"type":"number"})",
        R"({"type":"integer","minimum":1})", R"({"type":"number","minimum":0})",
        R"({"type":"integer","maximum":0})",
        R"({"type":"integer","multipleOf":1})"}) {
    const auto grammar = field(schema);
    const std::string sign =
        schema.find("maximum") != std::string_view::npos ? "-" : "";
    assert(accepts(*grammar, sign + digits(16)));
    assert(!accepts(*grammar, sign + digits(17)));
    if (schema.find("integer") != std::string_view::npos)
      continue;
    assert(accepts(*grammar, fraction(16)));
    assert(!accepts(*grammar, fraction(17)));
  }
  // Untyped tool values use the same number rule.
  const auto untyped = JsonConstraint::ToolParameters(
      parse(R"({"type":"object","properties":{"x":{}},"required":["x"]})"),
      false, JsonConstraint::ToolFormat::kJson);
  assert(accepts(*untyped, digits(16)));
  assert(!accepts(*untyped, digits(17)));
  assert(accepts(*untyped, fraction(16)));
  assert(!accepts(*untyped, fraction(17)));
  const auto number = field(R"({"type":"number"})");
  assert(accepts(*number, "1e0"));
  assert(accepts(*number, "1E-" + std::string(16, '9')));
  assert(!accepts(*number, "1e" + std::string(17, '9')));
  assert(!accepts(*number, "1e05"));
  // Bounds and multipleOf that need longer values widen the lexeme's caps by
  // one digit past the bound, which leaves room for exclusive bounds.
  const auto tiny =
      field(R"({"type":"number","exclusiveMinimum":0,"maximum":1e-20})");
  assert(accepts(*tiny, "0.00000000000000000001"));
  assert(accepts(*tiny, "0.000000000000000000005"));
  assert(!accepts(*tiny, "0.0000000000000000000005"));
  const auto big = field(R"({"type":"number","minimum":1e20})");
  assert(accepts(*big, digits(21)));
  assert(accepts(*big, digits(22)));
  assert(!accepts(*big, digits(23)));

  const auto parameters = parse(R"({"type":"object","properties":{
    "files":{"type":"array","items":{"type":"object","properties":{
      "end_line":{"type":"integer"},"path":{"type":"string"},
      "start_line":{"type":"integer"}},"required":["path"]}},
    "revision":{"type":"string"}},"required":["revision","files"]})");
  const auto tool = JsonConstraint::ToolParameters(
      parameters, false, JsonConstraint::ToolFormat::kQwen);
  const std::string prefix =
      "<parameter=revision>\n866b7e81f59cc7f2597d29295bc9c487f3e3a9b9\n"
      "</parameter>\n<parameter=files>\n"
      R"([{"path": "static/index.html", "start_line": )";
  auto state = tool->Start();
  for (const unsigned char byte : prefix + digits(16))
    state = tool->Advance(state, byte);
  assert(!state.empty());
  assert(tool->Advance(state, '0').empty());
  assert(Accepts(*tool, prefix + "1140}]\n</parameter>\n"));
}

// Nested objects accept schema order and llama.cpp's order (required members
// first, then optional ones in schema order), and no other order.
void TestObjectMemberOrders() {
  const auto in_order = [](const std::vector<int>& keys,
                           const std::vector<int>& order,
                           const std::vector<bool>& required) {
    std::size_t i = 0;
    for (const int key : keys) {
      for (; i < order.size() && order[i] != key; ++i)
        if (required[order[i]])
          return false;
      if (i++ == order.size())
        return false;
    }
    for (; i < order.size(); ++i)
      if (required[order[i]])
        return false;
    return true;
  };
  using Format = Dialect;
  constexpr int n = 4;
  for (unsigned pattern = 0; pattern < (1u << n); ++pattern) {
    std::vector<bool> required(n);
    auto item = gufo::json::Value::object();
    item["type"] = "object";
    item["properties"] = gufo::json::Value::object();
    item["required"] = gufo::json::Value::array();
    std::vector<int> schema_order, llama_order;
    for (int i = 0; i < n; ++i) {
      const auto name = "k" + std::to_string(i);
      item["properties"][name] = parse(R"({"type":"integer"})");
      required[i] = pattern >> i & 1;
      if (required[i]) {
        item["required"].push_back(name);
        llama_order.push_back(i);
      }
      schema_order.push_back(i);
    }
    for (int i = 0; i < n; ++i)
      if (!required[i])
        llama_order.push_back(i);
    auto schema = parse(R"({"type":"object","required":["o"]})");
    schema["properties"] = gufo::json::Value::object();
    schema["properties"]["o"] = item;
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged}) {
      const auto grammar = ToolParameters(schema, false, format);
      for (unsigned subset = 0; subset < (1u << n); ++subset) {
        std::vector<int> keys;
        for (int i = 0; i < n; ++i)
          if (subset >> i & 1)
            keys.push_back(i);
        do {
          std::string object = "{";
          for (const int key : keys)
            object += (object.size() > 1 ? ",\"k" : "\"k") +
                      std::to_string(key) + "\":1";
          object += "}";
          const auto text =
              format == Format::kQwen
                  ? "<parameter=o>\n" + object + "\n</parameter>\n"
              : format == Format::kTypedTagged
                  ? "<｜DSML｜parameter name=\"o\" string=\"false\">" + object +
                        "</｜DSML｜parameter>\n"
                  : "{\"o\":" + object + "}";
          assert(Accepts(*grammar, text) ==
                 (in_order(keys, schema_order, required) ||
                  in_order(keys, llama_order, required)));
        } while (std::ranges::next_permutation(keys).found);
      }
    }
  }
}

// Call lists with keyword arguments, and calls that repeat their name.
void TestProviderCallListAndKeywordSyntax() {
  const JsonConstraint::ToolSyntax python{
      .open = "<|call|>[",
      .name_suffix = "(",
      .close = ")",
      .call_separator = ", ",
      .block_close = "]<|end|>",
      .name_delimiters = "( ",
      .values = {.string_open = "'", .string_close = "'", .keyword_root = true},
  };
  const auto schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"},"units":{"type":"string","enum":["c","f"]},
    "days":{"type":"integer"},"on":{"type":"boolean"},"nothing":{"type":"null"},
    "tags":{"type":"array","items":{"type":"string"}}},
    "required":["city"],"additionalProperties":false})");
  const auto empty = parse(
      R"({"type":"object","properties":{},"additionalProperties":false})");
  const auto build = [&](bool parallel) {
    std::vector<JsonConstraint::Tool> tools;
    tools.emplace_back("weather",
                       JsonConstraint::ToolParameters(schema, false, python));
    tools.emplace_back("clock",
                       JsonConstraint::ToolParameters(empty, false, python));
    return JsonConstraint::WithTools(nullptr, std::move(tools), true, parallel,
                                     python);
  };
  const auto many = build(true);
  const auto one = build(false);
  assert(Accepts(*many, "<|call|>[weather(city='Paris')]<|end|>"));
  assert(Accepts(*many,
                 "<|call|>[weather(city=\"Paris\", days=3, on=True, "
                 "nothing=None, tags=[\"a\", \"b\"])]<|end|>"));
  assert(Accepts(*many, "<|call|>[weather(city='Paris', units='c')]<|end|>"));
  assert(Accepts(
      *many, "<|call|>[weather(city='Paris', on=false, nothing=null)]<|end|>"));
  assert(
      Accepts(*many, "<|call|>[clock(), weather(city='A'), clock()]<|end|>"));
  assert(Accepts(*one, "<|call|>[clock()]<|end|>"));
  assert(!Accepts(*one, "<|call|>[clock(), clock()]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris')"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris') clock()]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather()]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris', units='k')]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city=1)]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris', days=True)]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris', tags=['a'])]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris', city='X')]<|end|>"));
  assert(!Accepts(*many, "<|call|>[weather(city='Paris')]<|end|>x"));
  // A property that is no identifier cannot be a keyword argument.
  bool rejected = false;
  try {
    (void)JsonConstraint::ToolParameters(
        parse(R"({"type":"object","properties":{"a-b":{"type":"string"}},
          "required":["a-b"],"additionalProperties":false})"),
        true, python);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  // Without a schema, any keyword arguments.
  std::vector<JsonConstraint::Tool> loose;
  loose.emplace_back("f", JsonConstraint::OpenToolParameters(python));
  const auto any =
      JsonConstraint::WithTools(nullptr, std::move(loose), true, false, python);
  assert(Accepts(*any, "<|call|>[f()]<|end|>"));
  assert(
      Accepts(*any, "<|call|>[f(x=1, y='z', z={\"k\": [1]}, w=None)]<|end|>"));
  assert(!Accepts(*any, "<|call|>[f(1)]<|end|>"));
  assert(!Accepts(*any, "<|call|>[f(x 1)]<|end|>"));

  // The function's name twice and one message per call.
  const JsonConstraint::ToolSyntax channels{
      .open = " to=",
      .name_suffix = "<|msg|>",
      .repeat_prefix = "<call name=\"",
      .repeat_suffix = "\">",
      .close = "</call>",
      .call_separator = "<|next|>",
      .name_delimiters = "<\" ",
      .tagged = JsonConstraint::TaggedArguments{.parameter_open = "<p ",
                                                .raw_value_open = ">",
                                                .typed_value_open = ">",
                                                .value_close = "</p>"},
  };
  const auto cschema = parse(
      R"({"type":"object","properties":{"a":{"type":"string"}},
    "required":["a"],"additionalProperties":false})");
  std::vector<JsonConstraint::Tool> ctools;
  ctools.emplace_back("f",
                      JsonConstraint::ToolParameters(cschema, false, channels));
  ctools.emplace_back("g",
                      JsonConstraint::ToolParameters(cschema, false, channels));
  const auto calls = JsonConstraint::WithTools(nullptr, std::move(ctools), true,
                                               true, channels);
  assert(Accepts(*calls, " to=f<|msg|><call name=\"f\"><p a>x</p></call>"));
  assert(Accepts(*calls,
                 " to=f<|msg|><call name=\"f\"><p a>x</p></call><|next|> "
                 "to=g<|msg|><call name=\"g\"><p a>y</p></call>"));
  assert(!Accepts(*calls, " to=f<|msg|><call name=\"g\"><p a>x</p></call>"));
  assert(!Accepts(*calls,
                  " to=f<|msg|><call name=\"f\"><p a>x</p></call> "
                  "to=g<|msg|><call name=\"g\"><p a>y</p></call>"));
  assert(!Accepts(*calls, " to=h<|msg|><call name=\"h\"><p a>x</p></call>"));
}

// Every way a schema becomes a grammar: response formats (strict or not,
// closed or open objects) and tool parameters in each built-in syntax.
std::vector<std::string> GrammarDigests(const gufo::json::Value& schema) {
  using Format = Dialect;
  const auto digest = [](const std::string& text) {
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char byte : text)
      hash = (hash ^ byte) * 1099511628211ull;
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, hash >>= 4)
      out[static_cast<std::size_t>(i)] = kHex[hash & 15];
    return out;
  };
  const auto describe = [&](const auto& build) {
    try {
      return digest(DescribeJsonConstraint(*build()));
    } catch (const std::exception& error) {
      return digest(std::string("error ") + error.what());
    }
  };
  std::vector<std::string> digests;
  for (const bool strict : {false, true})
    for (const bool open : {false, true})
      digests.push_back(describe(
          [&] { return JsonConstraint::Compile(schema, strict, open); }));
  for (const bool strict : {false, true})
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged})
      digests.push_back(
          describe([&] { return ToolParameters(schema, strict, format); }));
  return digests;
}

// Compiled grammars stay byte-identical across compiler changes that must
// not alter them. The fixture holds the schemas of these tests, of
// openai_chat_test, of the llama.cpp goldens and seeded generated unions,
// intersections and references, each with the digest of every grammar built
// from it. --write-grammar-digests records them again after an intended
// grammar change.
void TestGrammarDigests(bool write) {
  std::ifstream in(GUFO_JSON_CONSTRAINT_GRAMMARS);
  assert(in && "grammar digests are present");
  const auto fixture =
      parse(std::string(std::istreambuf_iterator<char>(in), {}));
  in.close();
  std::size_t index = 0, grammars = 0, differences = 0;
  std::vector<gufo::json::Value> rows;
  for (const auto& row : fixture.find("schemas")->items()) {
    const auto digests = GrammarDigests(*row.find("schema"));
    if (write) {
      auto list = gufo::json::Value::array();
      for (const auto& digest : digests)
        list.push_back(digest);
      rows.push_back(row);
      rows.back()["digests"] = std::move(list);
    } else {
      const auto& expected = row.find("digests")->items();
      assert(expected.size() == digests.size());
      for (std::size_t mode = 0; mode < digests.size(); ++mode, ++grammars)
        if (expected[mode].str() != digests[mode]) {
          std::cerr << "grammar digest mismatch: schema " << index << " mode "
                    << mode << " " << row.find("schema")->dump() << "\n";
          ++differences;
        }
    }
    ++index;
  }
  if (write) {
    std::ofstream out(GUFO_JSON_CONSTRAINT_GRAMMARS);
    out << "{\"note\":" << fixture.find("note")->dump() << ",\"schemas\":[\n";
    for (std::size_t i = 0; i < rows.size(); ++i)
      out << (i ? ",\n" : "") << rows[i].dump();
    out << "\n]}\n";
    return;
  }
  assert(differences == 0);
  assert(grammars >= 6000);
}

// Live heap bytes and their peak, from the replaceable allocation functions
// below, so tests can bound a compile's memory on every platform.
static std::atomic<std::size_t> heap_bytes{0}, heap_peak{0};

void* operator new(std::size_t size) {
  constexpr std::size_t kHeader = alignof(std::max_align_t);
  auto* block = static_cast<unsigned char*>(std::malloc(size + kHeader));
  if (!block)
    throw std::bad_alloc();
  *reinterpret_cast<std::size_t*>(block) = size;
  const auto live = heap_bytes.fetch_add(size) + size;
  for (auto peak = heap_peak.load();
       live > peak && !heap_peak.compare_exchange_weak(peak, live);) {
  }
  return block + kHeader;
}
void* operator new[](std::size_t size) {
  return operator new(size);
}
void operator delete(void* pointer) noexcept {
  if (!pointer)
    return;
  constexpr std::size_t kHeader = alignof(std::max_align_t);
  auto* block = static_cast<unsigned char*>(pointer) - kHeader;
  heap_bytes.fetch_sub(*reinterpret_cast<std::size_t*>(block));
  std::free(block);
}
void operator delete[](void* pointer) noexcept {
  operator delete(pointer);
}
void operator delete(void* pointer, std::size_t) noexcept {
  operator delete(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  operator delete(pointer);
}

// A definition whose union or intersection names itself several times once
// cost branches^8 visits to classify each parameter's value kinds, before
// any grammar was built: 32 branches would take about 10^12 visits. A chain
// of definitions that each name the next several times, reached through a
// `$ref` or `anyOf` with sibling constraints, once expanded into
// branches^length intersections: 21 s and 6.4 GB per compile for a 2.6 KB
// schema. The chains now stop at the intersection budget, which strict
// compilation reports; non-strict native arguments fall back as other
// over-budget schemas do. Work is bounded by those outcomes and the heap
// peak; the generous time limit only guards against a hang.
void TestRecursiveCombinatorsCompileQuickly() {
  using Format = Dialect;
  constexpr auto kHang = std::chrono::seconds(30);
  const auto bounded = [&](const gufo::json::Value& schema) {
    const auto start = std::chrono::steady_clock::now();
    const auto base = heap_bytes.load();
    heap_peak = base;
    for (const auto format :
         {Format::kJson, Format::kQwen, Format::kTypedTagged})
      for (const bool strict : {false, true})
        try {
          (void)ToolParameters(schema, strict, format);
        } catch (const std::invalid_argument&) {
          assert(strict);
        }
    for (const bool strict : {false, true})
      try {
        (void)JsonConstraint::Compile(schema, strict);
      } catch (const std::invalid_argument&) {
      }
    assert(std::chrono::steady_clock::now() - start < kHang);
    assert(heap_peak.load() - base < 64u << 20);
  };
  const auto references = [](const std::string& target, int count) {
    std::string parts;
    for (int i = 0; i < count; ++i)
      parts +=
          std::string(i ? "," : "") + R"({"$ref":"#/$defs/)" + target + R"("})";
    return parts;
  };
  for (const std::string kind : {"allOf", "anyOf", "oneOf"})
    for (const int branches : {2, 12, 32})
      bounded(parse(R"({"type":"object","$defs":{"a":{")" + kind + R"(":[)" +
                    references("a", branches) +
                    R"(]}},"properties":{"x":{"$ref":"#/$defs/a"}}})"));
  constexpr int branches = 16, length = 6;
  for (const bool through_any_of : {false, true}) {
    std::string defs;
    for (int i = 0; i < length; ++i)
      defs += "\"d" + std::to_string(i) + R"(":{"anyOf":[)" +
              references("d" + std::to_string(i + 1), branches) + "]},";
    defs += "\"d" + std::to_string(length) + R"(":{"type":"string"})";
    const std::string value =
        through_any_of ? R"({"anyOf":[)" + references("d0", branches) +
                             R"(],"minLength":1})"
                       : R"({"$ref":"#/$defs/d0","minLength":1})";
    const auto schema = parse(
        R"({"type":"object","$defs":{)" + defs + R"(},"properties":{"x":)" +
        value + R"(},"required":["x"],"additionalProperties":false})");
    const auto start = std::chrono::steady_clock::now();
    const auto base = heap_bytes.load();
    heap_peak = base;
    if (!through_any_of)
      (void)ToolParameters(schema, false, Format::kQwen);
    try {
      (void)JsonConstraint::Compile(schema, true);
      assert(false);
    } catch (const std::invalid_argument& error) {
      assert(std::string_view(error.what()) ==
             "JSON Schema: schema intersection exceeds its resource budget");
    }
    assert(std::chrono::steady_clock::now() - start < kHang);
    assert(heap_peak.load() - base < 256u << 20);
  }
}

void TestForcedPrefixAndTrieTokenization() {
  const auto schema = parse(R"({
    "type": "object",
    "properties": {
      "act": {"type": "string", "enum": ["schedule", "decline"]},
      "urgent": {"type": "boolean"},
      "note": {"type": "string"}
    },
    "required": ["act", "urgent", "note"],
    "additionalProperties": false
  })");
  const auto grammar = JsonConstraint::Compile(schema, true);
  const auto advance_all = [&](std::string_view text) {
    auto state = grammar->Start();
    for (unsigned char byte : text) {
      state = grammar->Advance(state, byte);
      assert(!state.empty());
    }
    return state;
  };

  // Strict mode (no whitespace bridging) stops at optional whitespace,
  // while still extracting forced literal key/enum/boolean spans.
  assert(grammar->ForcedPrefix(advance_all("{\"")) == "act\"");
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"s")) == "chedule\"");
  assert(grammar->ForcedPrefix(
             advance_all("{\"act\":\"schedule\",\"urgent\":t")) == "rue");
  // Choice states return empty.
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"")).empty());
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"schedule\",\"urgent\":"))
             .empty());
  // Complete states return empty.
  assert(grammar
             ->ForcedPrefix(advance_all(
                 "{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\"}"))
             .empty());

  // Compact whitespace style bridges across ':' and ',' into subsequent keys.
  JsonConstraint::WhitespaceStyle compact;
  compact.has_open = true;
  compact.has_colon = true;
  compact.has_comma = true;
  compact.has_close = true;
  assert(grammar->ForcedPrefix(advance_all("{\"act\":\"s"), 128, &compact,
                               's') == "chedule\",\"urgent\":");
  assert(
      grammar->ForcedPrefix(advance_all("{\"act\":\"schedule\",\"urgent\":t"),
                            128, &compact, 't') == "rue,\"note\":\"");
  assert(
      grammar->ForcedPrefix(
          advance_all("{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\""),
          128, &compact, '"') == "}");

  // Pretty-printed style bridges with observed indentation and colon space.
  JsonConstraint::WhitespaceStyle pretty;
  pretty.after_open = "\n  ";
  pretty.after_colon = " ";
  pretty.after_comma = "\n  ";
  pretty.before_close = "\n";
  pretty.has_open = true;
  pretty.has_colon = true;
  pretty.has_comma = true;
  pretty.has_close = true;
  assert(grammar->ForcedPrefix(advance_all("{\n  \"act\": \"s"), 128, &pretty,
                               's') == "chedule\",\n  \"urgent\": ");
  assert(grammar->ForcedPrefix(
             advance_all("{\n  \"act\": \"schedule\",\n  \"urgent\": true,\n"
                         "  \"note\": \"ok\""),
             128, &pretty, '"') == "\n}");

  // Reasoning phase returns empty until reasoning closes.
  const auto with_reasoning =
      JsonConstraint::WithReasoning(grammar, "</think>");
  assert(with_reasoning->ForcedPrefix(with_reasoning->Start(), 128, &compact)
             .empty());

  // Native Qwen tool tags have strictly forced bytes (no optional JSON ws).
  const auto qwen_syntax =
      JsonConstraint::Syntax(JsonConstraint::ToolFormat::kQwen);
  const auto tool_schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  std::vector<JsonConstraint::Tool> tools;
  tools.emplace_back("book_visit", JsonConstraint::ToolParameters(
                                       tool_schema, true, qwen_syntax));
  const auto tool_grammar = JsonConstraint::WithTools(nullptr, std::move(tools),
                                                      true, false, qwen_syntax);
  auto tstate = tool_grammar->Start();
  tstate = tool_grammar->Advance(tstate, '<');
  const std::string forced_tag = tool_grammar->ForcedPrefix(tstate);
  assert(forced_tag.starts_with("tool_call>\n<function=book_visit>\n"));

  // Greedy trie tokenization picks longest valid BPE tokens.
  const std::vector<ConstraintVocabulary::Piece> pieces = {
      {"", true},          // 0: stop
      {"c", false},        // 1
      {"chedule", false},  // 2
      {"\"", false},       // 3
      {",", false},        // 4
      {"\",\"", false},    // 5
      {"urgent", false},   // 6
      {":", false},        // 7
      {"\":", false},      // 8
  };
  ConstraintVocabulary vocab(static_cast<std::uint32_t>(pieces.size()),
                             [&](std::uint32_t id) { return pieces[id]; });
  const auto state = advance_all("{\"act\":\"s");
  const std::string literal = grammar->ForcedPrefix(state, 128, &compact, 's');
  const auto toks = vocab.TokenizeForcedPrefix(*grammar, state, literal, 8);
  assert((toks == std::vector<std::uint32_t>{2, 5, 6, 8}));
  // Respects max_tokens cap.
  const auto capped = vocab.TokenizeForcedPrefix(*grammar, state, literal, 2);
  assert((capped == std::vector<std::uint32_t>{2, 5}));

  // Viterbi BPE rank prefers lower token IDs among equal-count splits
  // (`customer` + `_record` over late-merged `customer_r` + `ecord`) and
  // refuses to cross a JSON quote/letter boundary (`"customer`).
  const auto bpe_schema = parse(R"({"type":"object","properties":{
    "customer_record":{"type":"boolean"}},
    "required":["customer_record"],"additionalProperties":false})");
  const auto bpe_grammar = JsonConstraint::Compile(bpe_schema, true);
  const std::vector<ConstraintVocabulary::Piece> bpe_pieces = {
      {"", true},             // 0: stop
      {"customer", false},    // 1: low-rank canonical merge
      {"_record", false},     // 2: low-rank canonical merge
      {"\":", false},         // 3
      {"\"", false},          // 4
      {"ecord", false},       // 5
      {"customer_r", false},  // 6: high-rank greedy trap
      {"\"customer", false},  // 7: crosses quote->letter boundary
  };
  ConstraintVocabulary bpe_vocab(
      static_cast<std::uint32_t>(bpe_pieces.size()),
      [&](std::uint32_t id) { return bpe_pieces[id]; });
  auto bpe_state = bpe_grammar->Start();
  bpe_state = bpe_grammar->Advance(bpe_state, '{');
  JsonConstraint::WhitespaceStyle bpe_compact;
  bpe_compact.has_open = true;
  bpe_compact.has_colon = true;
  const std::string bpe_lit =
      bpe_grammar->ForcedPrefix(bpe_state, 128, &bpe_compact, '{');
  assert(bpe_lit == "\"customer_record\":");
  const auto bpe_toks =
      bpe_vocab.TokenizeForcedPrefix(*bpe_grammar, bpe_state, bpe_lit, 8);
  assert((bpe_toks == std::vector<std::uint32_t>{4, 1, 2, 3}));
}

void TestSchemaCacheReuse() {
  const auto exercise = [](const auto& compile) {
    const auto get = [&](unsigned id, bool strict = false) {
      const auto name = "field" + std::to_string(1000 + id);
      return compile(parse(R"({"type":"object","properties":{")" + name +
                           R"(":{"type":"string"}},"required":[")" + name +
                           R"("],"additionalProperties":false})"),
                     strict);
    };
    // Holding the previous object prevents address reuse from hiding misses.
    // A tool list one entry over capacity must not miss on every request.
    std::array<std::shared_ptr<const JsonConstraint>, 17> previous;
    for (unsigned round = 0; round < 3; ++round) {
      unsigned hits = 0;
      for (unsigned i = 0; i < previous.size(); ++i) {
        // Adjacent tools share a schema, but have different strictness.
        auto current = get(100 + i / 2, i % 2 != 0);
        assert(current);
        hits += current == previous[i];
        previous[i] = std::move(current);
      }
      if (round)
        assert(hits >= 15);
    }

    // A frequently repeated schema can arrive after the cache fills. Even
    // when it sorts first, one-off schemas must not displace it indefinitely.
    get(0);
    get(200);
    const auto hot = get(0);
    assert(hot);
    for (unsigned i = 1; i <= 32; ++i) {
      get(200 + i);
      assert(get(0) == hot);
    }
  };
  exercise([](const auto& schema, bool strict) {
    return JsonConstraint::Compile(schema, strict, true);
  });
  for (const auto format :
       {JsonConstraint::ToolFormat::kJson, JsonConstraint::ToolFormat::kQwen})
    exercise([&](const auto& schema, bool strict) {
      return JsonConstraint::ToolParameters(schema, strict, format);
    });
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--write-grammar-digests") {
    TestGrammarDigests(true);
    return 0;
  }
  // Batch probes for the independent Python JSON Schema validator. This
  // exercises the production byte matcher without requiring model weights.
  if (argc == 2 && std::string_view(argv[1]) == "--probe") {
    std::string line;
    while (std::getline(std::cin, line)) {
      auto output = gufo::json::Value::object();
      try {
        const auto input = parse(line);
        const auto* strict = input.find("strict");
        const auto* open = input.find("open");
        const auto grammar = JsonConstraint::Compile(
            *input.find("schema"), !strict || strict->as_bool(),
            open && open->as_bool());
        output["accepted"] = gufo::json::Value::array();
        for (const auto& text : input.find("texts")->items())
          output["accepted"].push_back(Accepts(*grammar, text.str()));
        if (const auto* prefixes = input.find("prefixes")) {
          output["viable"] = gufo::json::Value::array();
          for (const auto& text : prefixes->items()) {
            auto state = grammar->Start();
            for (unsigned char byte : text.str())
              state = grammar->Advance(state, byte);
            output["viable"].push_back(!state.empty());
          }
        }
      } catch (const std::exception& error) {
        output["error"] = error.what();
      }
      std::cout << output.dump() << '\n';
    }
    return 0;
  }
  // Exercise the initially empty process-wide caches before other tests.
  TestSchemaCacheReuse();
  TestGrammarDigests(false);
  TestRecursiveCombinatorsCompileQuickly();
  TestNestedToolObjectDefaults();
  TestNumberDigitLimits();
  TestObjectMemberOrders();
  TestJsonLanguage();
  TestSchemaLanguage();
  TestSchemaIntersections();
  TestMixedEnumValues();
  TestTypeUnions();
  TestRejectedSchemas();
  TestSchemaSizeLimit();
  TestSchemaAnnotations();
  TestOpenResponseObjects();
  TestIntegerBoundsAndRecursion();
  TestPrimitiveConstraints();
  TestTokensAndSampling();
  TestStringMaskCache();
  TestRepeatedStringPredicates();
  TestUnsupportedPatterns();
  TestNativeRequestMaskReuse();
  TestReasoningConstraint();
  TestAutomaticTools();
  TestToolSyntaxWithoutClose();
  TestRequiredTaggedCallLeadingSpace();
  TestNativeToolRequiredAlternatives();
  TestRootAnyOfObjects();
  TestToolChoiceNoneForbidsCalls();
  TestWideNativeArgumentOrder();
  TestNativeTools();
  TestOpenNativeTools();
  TestNonStrictAgentTools();
  TestUntypedNonStrictTools();
  TestMixedBestEffortToolRoutes();
  TestToolSchemaSafety();
  TestNativeToolSchemaMatrix();
  TestLlamaCppToolGrammarGoldens();
  TestQwenFrameNewlineIsNotACloser();
  TestProviderToolSyntax();
  TestAnyOrderRootArguments();
  TestProviderReasoningMarkup();
  TestProviderTaggedSyntax();
  TestProviderKeyedCloserSyntax();
  TestProviderXmlNestedValues();
  TestProviderCallListAndKeywordSyntax();
  TestForcedPrefixAndTrieTokenization();
  std::cout << "JSON constraints: language, schema, Unicode and sampler checks "
               "passed\n";
}
