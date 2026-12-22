#include "tests/runtime/constraint/json_constraint_test_support.hpp"
#include "tests/support/doctest.hpp"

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
TEST_CASE("TestAnyOrderRootArguments") {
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

TEST_CASE("TestProviderToolSyntax") {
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
TEST_CASE("TestProviderReasoningMarkup") {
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
TEST_CASE("TestProviderTaggedSyntax") {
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
TEST_CASE("TestProviderKeyedCloserSyntax") {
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
TEST_CASE("TestProviderXmlNestedValues") {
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
TEST_CASE("TestQwenFrameNewlineIsNotACloser") {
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
TEST_CASE("TestNestedToolObjectDefaults") {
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
TEST_CASE("TestNumberDigitLimits") {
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
TEST_CASE("TestObjectMemberOrders") {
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
TEST_CASE("TestProviderCallListAndKeywordSyntax") {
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
