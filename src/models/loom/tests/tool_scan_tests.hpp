// Loom's tool-call scanners on plain text, without a model. Part of
// runner_logits_test.cpp, which includes it after CHECK and the runner.
#pragma once

namespace {

// The calls ScanCalls reads from `text` with the Gemma 4 syntax.
std::vector<ext::ScannedToolCall> ScanScanned(
    std::size_t index, std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  const auto& syntax = ScannedSyntax(index);
  const std::string_view markers[] = {syntax.open};
  std::vector<ext::ScannedToolCall> calls;
  ScanCalls(syntax, text, markers, &calls, spans, partial);
  return calls;
}

std::vector<ext::ScannedToolCall> ScanGemma4(
    std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  return ScanScanned(0, text, partial, spans);
}

std::vector<ext::ScannedToolCall> ScanInkling2(
    std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  return ScanScanned(1, text, partial, spans);
}

void TestScannedGemma4() {
  std::cerr << "gemma4: native calls stream through the registered dialect\n";
  CHECK(kScannedFormats[0].call_format == "gemma4");
  const std::string text =
      "<|tool_call>call:get_weather{city:<|\"|>Paris, \"FR\"<|\"|>,days:3,"
      "opts:{units:<|\"|>c<|\"|>,hours:[1,2]},ok:true}<tool_call|>"
      " and <|tool_call>call:noop{}<tool_call|>";
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const auto calls = ScanGemma4(text, false, &spans);
  CHECK(calls.size() == 2 && spans.size() == 2, "two calls");
  if (calls.size() == 2) {
    const auto& first = calls[0];
    CHECK(first.name == "get_weather" && first.complete && first.valid);
    CHECK(first.arguments.size() == 4, std::to_string(first.arguments.size()));
    if (first.arguments.size() == 4) {
      CHECK(first.arguments[0].name == "city" &&
            first.arguments[0].value == "Paris, \"FR\"" &&
            first.arguments[0].is_string);
      CHECK(first.arguments[1].name == "days" &&
            first.arguments[1].value == "3" && !first.arguments[1].is_string);
      CHECK(first.arguments[2].value == R"({"units":"c","hours":[1,2]})",
            first.arguments[2].value);
      CHECK(first.arguments[3].value == "true");
    }
    CHECK(calls[1].name == "noop" && calls[1].arguments.empty());
    CHECK(text.substr(spans[0].second, spans[1].first - spans[0].second) ==
              " and ",
          "the text between calls is content");
  }

  // Every prefix: at most the one unfinished call, its arguments and its
  // open string only growing, and nothing of the closing delimiter.
  std::size_t last_arguments = 0;
  std::string last_open;
  bool saw_open = false;
  const auto first_call_end = text.find("<tool_call|>") + 12;
  for (std::size_t n = 1; n < first_call_end; ++n) {
    const auto partial = ScanGemma4(std::string_view(text).substr(0, n), true);
    CHECK(partial.size() <= 1, "prefix " + std::to_string(n));
    if (partial.empty())
      continue;
    const auto& call = partial[0];
    CHECK(call.name == "get_weather", "prefix name " + call.name);
    CHECK(call.arguments.size() >= last_arguments, "arguments only grow");
    if (call.arguments.size() > last_arguments)
      last_open.clear();
    last_arguments = call.arguments.size();
    if (call.unfinished) {
      saw_open = true;
      CHECK(call.unfinished->value.starts_with(last_open) &&
                call.unfinished->value.find("<|") == std::string::npos,
            "open string grows: '" + call.unfinished->value + "'");
      last_open = call.unfinished->value;
    }
  }
  CHECK(saw_open, "an open string streams");

  // Malformed calls are content; a lone marker in prose too.
  CHECK(ScanGemma4("<|tool_call>call:x{a:}<tool_call|>", false).empty());
  CHECK(ScanGemma4("<|tool_call> is a marker", false).empty());
  CHECK(ScanGemma4("<|tool_call>call:x{a:1", true).size() == 1,
        "an unfinished call may still complete");

  // The package reader's calls, spelled back natively, scan to the same.
  const auto markup = WriteCalls(
      ScannedSyntax(0),
      R"([{"function":{"name":"get_weather","arguments":)"
      R"("{\"days\":3,\"city\":\"Paris\",\"opts\":{\"b\":[true,null]}}"}},)"
      R"({"function":{"name":"bad","arguments":"{\"q\":\"x<|\\\"|>y\"}"}}])");
  CHECK(markup ==
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,"
            "opts:{b:[true,null]}}<tool_call|>",
        markup);
  const auto back = ScanGemma4(markup, false);
  CHECK(back.size() == 1 && back[0].arguments.size() == 3);
}

// Numbers arrive in the model's own digits, in a finished call, in one that is
// still being written and in one spelled back from the package's reader.
void TestScannedNumbers() {
  std::cerr << "scanned calls: numbers keep their digits\n";
  const std::string numbers =
      R"("a":1.50,"b":1234567890123456789012345,"c":-0,"d":1E5,)"
      R"("e":[2.0,{"f":1.10}])";
  const std::string gemma =
      "<|tool_call>call:f{a:1.50,b:1234567890123456789012345,c:-0,d:1E5,"
      "e:[2.0,{f:1.10}],g:1e400}<tool_call|>";
  const std::string inkling =
      R"(<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{)" +
      numbers + R"(,"g":1e400}}<|end_message|>)";
  const std::string mistral =
      "<[TOOL_CALLS]>f<[ARGS]>{" + numbers + R"(,"g":1e400})";
  const auto tag = [](std::string_view key, std::string_view value) {
    return "<arg_key>" + std::string(key) + "</arg_key>\n<arg_value>" +
           std::string(value) + "</arg_value>\n";
  };
  const std::string glm =
      "<tool_call>f\n" + tag("a", "1.50") +
      tag("b", "1234567890123456789012345") + tag("c", "-0") + tag("d", "1E5") +
      tag("e", R"([2.0,{"f":1.10}])") + tag("g", "1e400") + "</tool_call>";
  const std::array<std::string, 4> texts{gemma, inkling, mistral, glm};
  for (std::size_t index = 0; index < texts.size(); ++index) {
    const auto& text = texts[index];
    for (const bool partial : {false, true}) {
      // A partial call lacks some of its closing text; Mistral's has one brace.
      const std::size_t cut = !partial ? 0 : index == 2 ? 0 : 5;
      const auto calls = ScanScanned(
          index, std::string_view(text).substr(0, text.size() - cut), partial);
      CHECK(calls.size() == 1 && calls[0].arguments.size() == 6,
            "every argument is read");
      if (calls.size() != 1 || calls[0].arguments.size() != 6)
        continue;
      std::string read;
      for (std::size_t i = 0; i < 5; ++i)
        read += (i == 0 ? "\"" : ",\"") + calls[0].arguments[i].name +
                "\":" + calls[0].arguments[i].value;
      CHECK(read == numbers, read);
      // Outside json::parse's range: text rather than a lost call.
      CHECK(calls[0].arguments[5].value == "1e400" &&
                calls[0].arguments[5].is_string,
            calls[0].arguments[5].value);
    }
    json::Value function = json::Value::object();
    function["name"] = "f";
    function["arguments"] = "{" + numbers + "}";
    json::Value call = json::Value::object();
    call["function"] = std::move(function);
    json::Value list = json::Value::array();
    list.push_back(std::move(call));
    const auto markup = WriteCalls(ScannedSyntax(index), list.dump());
    CHECK(markup.find("1.50") != std::string::npos &&
              markup.find("1234567890123456789012345") != std::string::npos &&
              markup.find("-0") != std::string::npos &&
              markup.find("1E5") != std::string::npos,
          markup);
  }
  // Every number outside the range stays text.
  for (const std::string& word :
       {std::string("-1.5E+400"), std::string(400, '9'),
        std::string(400, '9') + ".5e1"}) {
    const auto calls =
        ScanGemma4("<|tool_call>call:f{a:" + word + "}<tool_call|>", false);
    CHECK(calls.size() == 1 && calls[0].arguments.size() == 1 &&
              calls[0].arguments[0].is_string &&
              calls[0].arguments[0].value == word,
          word);
  }
  // Other text is still malformed.
  for (const auto* word :
       {"1.2.3", "1e", "e400", "1e4x", "01e400", "-", "1.e400", "+1e400"})
    CHECK(ScanGemma4(
              "<|tool_call>call:f{a:" + std::string(word) + "}<tool_call|>",
              false)
              .empty(),
          word);
}

// GLM's tagged arguments carry no types.
void TestScannedGlm() {
  std::cerr << "glm: tagged arguments stream as the model writes them\n";
  CHECK(kScannedFormats[3].call_format == "glm");
  const auto scan_glm = [](std::string_view text, bool partial) {
    const std::array markers{std::string_view("<tool_call>")};
    std::vector<ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanCalls(ScannedSyntax(3), text, markers, &calls, &spans, partial);
    return calls;
  };
  const std::string text =
      "<tool_call>write\n<arg_key>path</arg_key>\n<arg_value>a <b> \"c\""
      "</arg_value>\n<arg_key>mode</arg_key><arg_value>420</arg_value>"
      "<arg_key>opts</arg_key><arg_value>{\"x\":[1,2]}</arg_value>"
      "<arg_key>text</arg_key><arg_value>3 apples</arg_value></tool_call>"
      "<tool_call>noop</tool_call>";
  const auto calls = scan_glm(text, false);
  CHECK(calls.size() == 2, std::to_string(calls.size()));
  if (calls.size() == 2 && calls[0].arguments.size() == 4) {
    const auto& arguments = calls[0].arguments;
    CHECK(calls[0].name == "write" && calls[0].complete && calls[0].valid);
    CHECK(arguments[0].name == "path" && arguments[0].value == "a <b> \"c\"" &&
          arguments[0].is_string);
    CHECK(arguments[1].value == "420" && !arguments[1].is_string);
    CHECK(arguments[2].value == R"({"x":[1,2]})" && !arguments[2].is_string);
    CHECK(arguments[3].value == "3 apples" && arguments[3].is_string);
    CHECK(calls[1].name == "noop" && calls[1].arguments.empty());
  } else {
    CHECK(false, "four arguments");
  }

  // Every prefix: what was reported only grows and keeps its type.
  std::size_t closed = 0;
  std::string open;
  bool streamed = false;
  const auto end = text.find("</tool_call>") + 12;
  for (std::size_t n = 1; n < end; ++n) {
    const auto partial = scan_glm(std::string_view(text).substr(0, n), true);
    CHECK(partial.size() <= 1, "prefix " + std::to_string(n));
    if (partial.empty())
      continue;
    const auto& call = partial[0];
    CHECK(call.name == "write", "prefix name " + call.name);
    CHECK(call.arguments.size() >= closed, "arguments only grow");
    if (call.arguments.size() > closed) {
      CHECK(open.empty() || (call.arguments[closed].is_string &&
                             call.arguments[closed].value.starts_with(open)),
            "a streamed string stays one");
      open.clear();
    }
    closed = call.arguments.size();
    if (call.unfinished) {
      streamed = true;
      CHECK(call.unfinished->value.starts_with(open) &&
                call.unfinished->value.find("</") == std::string::npos,
            "open string grows: '" + call.unfinished->value + "'");
      open = call.unfinished->value;
    }
  }
  CHECK(streamed, "an open string streams");

  // Values that only look like JSON are text under their own name, and JSON
  // keeps the model's spelling: the schema may declare a string.
  for (const auto& [value, is_string] :
       std::initializer_list<std::pair<std::string, bool>>{
           {"", true},
           {"007", true},
           {"2026-12-23", true},
           {"1.2.3", true},
           {"[package]\nname = \"demo\"", true},
           {"{oops", true},
           {"\"quoted\"", true},
           {"1.50", false},
           {"12345678901234567890", false},
           {"{\n  \"a\": [1, 2]\n}\n", false},
           {" 42\n", false}}) {
    const auto call = scan_glm(
        "<tool_call>write<arg_key>text</arg_key>"
        "<arg_value>" +
            value + "</arg_value></tool_call>",
        false);
    CHECK(call.size() == 1 && call[0].arguments.size() == 1, value);
    if (call.size() == 1 && call[0].arguments.size() == 1) {
      const auto& argument = call[0].arguments[0];
      CHECK(argument.name == "text", "name of '" + value + "'");
      CHECK(argument.value == value, argument.value);
      CHECK(argument.is_string == is_string, "type of '" + value + "'");
    }
  }

  // Loom's reader drops white space around the name, on both sides.
  const auto spaced = scan_glm(
      "<tool_call>\nwrite\n<arg_key>a</arg_key><arg_value>b</arg_value>\n"
      "</tool_call>",
      false);
  CHECK(spaced.size() == 1 && spaced[0].name == "write", "spaced name");
  CHECK(scan_glm("<tool_call> is a marker", false).empty());
  CHECK(scan_glm("<tool_call>x<b>1</b></tool_call>", false).empty());

  // The package reader's calls, spelled back natively, scan to the same.
  const auto markup = WriteCalls(
      ScannedSyntax(3),
      R"([{"function":{"name":"get_weather","arguments":)"
      R"("{\"city\":\"Paris\",\"days\":3}"}},)"
      R"({"function":{"name":"bad","arguments":"{\"q\":\"</arg_value>\"}"}}])");
  CHECK(markup ==
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris"
            "</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>"
            "</tool_call>",
        markup);
}

}  // namespace
