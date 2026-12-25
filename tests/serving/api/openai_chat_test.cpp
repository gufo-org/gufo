#include "src/serving/text/generation_metrics.hpp"
#include "tests/support/chat_decode_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

TEST_CASE("TestStreamingIsLive") {
  FakeBackend backend;
  backend.pieces = {"Hel<tool_call>", "lo"};
  backend.finish_reason =
      gufo::server::TextGenerationBackend::FinishReason::kLength;
  backend.block_after_first_piece = true;

  auto response = gufo::test::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":2,
        "stream":true,
        "stream_options":{"include_usage":true}
      })"),
                                               backend);
  Expect(response.status == 200, "Streaming request is accepted");
  Expect(static_cast<bool>(response.streaming_body),
         "Streaming request returns a streaming body");

  std::mutex output_mutex;
  std::condition_variable output_condition;
  std::string output;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      {
        const std::lock_guard<std::mutex> lock(output_mutex);
        output.append(chunk);
      }
      output_condition.notify_all();
      return true;
    });
  });

  Expect(backend.WaitForFirstPiece(), "Backend emits the first token");
  {
    std::unique_lock<std::mutex> lock(output_mutex);
    Expect(output_condition.wait_for(
               lock, 2s,
               [&] {
                 return output.find(R"("content":"Hel<tool_call>")") !=
                        std::string::npos;
               }),
           "First content delta is written promptly");
    Expect(!backend.completed.load(),
           "First content delta arrives before generation completes");
  }

  backend.Release();
  writer.join();

  Expect(output.find(R"("finish_reason":"length")") != std::string::npos,
         "Token limit is reported as finish_reason length");
  Expect(output.find(R"("prompt_tokens":7)") != std::string::npos,
         "Usage is emitted when requested");
  Expect(output.find(R"("cached_tokens":5)") != std::string::npos,
         "Usage reports transparently reused prompt tokens");
  Expect(output.find(R"("prefill_tokens":2)") != std::string::npos,
         "Usage reports actual prefill work");
  Expect(output.find(R"("prompt_n":2)") != std::string::npos,
         "Timings exclude cached tokens");
  Expect(output.find(R"("prompt_tokens_per_second":800)") != std::string::npos,
         "Usage throughput counts only tokens actually prefilled");
  Expect(output.find(R"("prefill_ms":2.5)") != std::string::npos,
         "Usage reports server prefill time");
  Expect(output.find(R"("decode_ms":4)") != std::string::npos,
         "Usage reports server decode time");
  Expect(
      output.find(R"("requested_logical_concurrency":4)") != std::string::npos,
      "Usage reports configured logical concurrency");
  Expect(
      output.find(R"("execution_plan":"serial-fallback")") != std::string::npos,
      "Usage reports the executed serving plan");
  Expect(output.ends_with("data: [DONE]\n\n"),
         "Stream terminates with the OpenAI DONE sentinel");
  Expect(response.stream_log &&
             response.stream_log->details.find("cached_tokens=5") !=
                 std::string::npos &&
             response.stream_log->details.find("finish=length") !=
                 std::string::npos,
         "Streaming completion retains request diagnostics");
}

TEST_CASE("TestLessThanProseStreamsBeforeCompletion") {
  FakeBackend backend;
  backend.pieces = {"3 < 5 and x < y", " are comparisons."};
  backend.block_after_first_piece = true;
  auto response = gufo::test::HandleOpenAiChat(Request(R"({
    "model":"test-model","messages":[{"role":"user","content":"explain"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
    "stream":true,"reasoning_effort":"none"
  })"),
                                               backend);
  std::mutex mutex;
  std::condition_variable ready;
  std::string content;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view part) {
      if (part == "data: [DONE]\n\n")
        return true;
      const auto event = gufo::json::parse(part.substr(6));
      {
        const std::lock_guard lock(mutex);
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        }
      }
      ready.notify_all();
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece(), "backend reaches the comparison prose");
  bool arrived;
  {
    std::unique_lock lock(mutex);
    arrived =
        ready.wait_for(lock, 2s, [&] { return content == backend.pieces[0]; });
  }
  const auto completed = backend.completed.load();
  backend.Release();
  writer.join();
  Expect(arrived && !completed,
         "all comparison prose streams while generation is still blocked");
  Expect(content == "3 < 5 and x < y are comparisons.",
         "comparison content stays exact");
}

TEST_CASE("TestCachePromptOption") {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::test::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_prompt":)" + value +
              "}"),
          backend);
      // As in llama-server, null keeps the default.
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_prompt accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_prompt ==
                   (std::string_view(value) != "false"),
               "cache_prompt reaches both buffered and streaming backends");
      }
    }
  }
}

TEST_CASE("TestCachePersistOption") {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::test::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_persist":)" + value +
              "}"),
          backend);
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_persist accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_persist ==
                   (std::string_view(value) != "false"),
               "cache_persist reaches both buffered and streaming backends");
        Expect(backend.last_request.cache_prompt,
               "cache_persist leaves prompt reuse enabled");
      } else {
        Expect(response.body.find("invalid_cache_persist") != std::string::npos,
               "a non-boolean cache_persist names its error code");
      }
    }
  }
}

TEST_CASE("TestCacheCaptureOption") {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::test::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_capture":)" + value +
              "}"),
          backend);
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_capture accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_capture ==
                   (std::string_view(value) != "false"),
               "cache_capture reaches both buffered and streaming backends");
        Expect(backend.last_request.cache_prompt,
               "cache_capture leaves prompt reuse enabled");
        Expect(backend.last_request.cache_persist,
               "cache_capture leaves cache_persist unchanged");
      } else {
        Expect(response.body.find("invalid_cache_capture") != std::string::npos,
               "a non-boolean cache_capture names its error code");
      }
    }
  }
}

TEST_CASE("TestStreamingWithoutUsage") {
  for (const auto* options :
       {"", R"(,"stream_options":{"include_usage":false})"}) {
    FakeBackend backend;
    backend.pieces = {"ok"};
    auto response = gufo::test::HandleOpenAiChat(
        Request(
            std::string(
                R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":true)") +
            options + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "Stream without usage is accepted");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output += chunk;
      return true;
    });
    Expect(output.find(R"("usage":)") == std::string::npos &&
               output.ends_with("data: [DONE]\n\n"),
           "Usage chunk is opt-in");
    Expect(
        output.find(R"("prompt_per_second":800)") != std::string::npos &&
            output.find(R"("cache_n":5)") != std::string::npos,
        "Terminal timings survive omitted or disabled usage on cached turns");
    Expect(response.stream_log &&
               response.stream_log->details.find("generated_tokens=1") !=
                   std::string::npos,
           "Request diagnostics do not depend on client usage preference");
  }
}

TEST_CASE("TestUtf8Output") {
  const auto check = [](std::vector<std::string> pieces,
                        const std::string& expected, bool reasoning) {
    FakeBackend backend;
    backend.pieces = std::move(pieces);
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"hello"}]
    })");
    body["chat_template_kwargs"]["enable_thinking"] = reasoning;
    const auto field = reasoning ? "reasoning_content" : "content";
    const auto complete =
        gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(complete.status == 200, "Unicode completion succeeds");
    const auto parsed = gufo::json::parse(complete.body);
    Expect(
        parsed.find("choices")->items().front().find("message")->member_str(
            field) == expected,
        "Non-streaming UTF-8 preserves scalars and replaces malformed bytes");
    body["stream"] = true;
    const auto stream =
        gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(stream.status == 200 && stream.streaming_body,
           "Unicode stream succeeds");
    std::string text;
    stream.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      Expect(chunk.starts_with("data: ") && chunk.ends_with("\n\n"),
             "SSE has a data prefix and terminator");
      const auto event = gufo::json::parse(chunk.substr(6));
      // The stream writer serializes frames by hand; they must be the exact
      // bytes the JSON library would have written for the same value.
      Expect(event.dump() == chunk.substr(6, chunk.size() - 8),
             "Streamed frames match canonical JSON serialization");
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          text += delta->member_str(field);
      }
      Expect(expected.starts_with(text) &&
                 (text.size() == expected.size() ||
                  (static_cast<unsigned char>(expected[text.size()]) & 0xC0) !=
                      0x80),
             "Every SSE event ends at a complete Unicode scalar");
      return true;
    });
    Expect(text == expected, "Streaming and non-streaming UTF-8 agree");
  };
  const std::string valid = "Aé中┌😀Z";
  const std::string replacement = "\xEF\xBF\xBD";
  for (const bool reasoning : {false, true}) {
    for (std::size_t split = 1; split < valid.size(); ++split)
      check({valid.substr(0, split), valid.substr(split)}, valid, reasoning);
    std::vector<std::string> bytes;
    for (char byte : valid)
      bytes.emplace_back(1, byte);
    check(bytes, valid, reasoning);
    check({"\xE2\x82", "X"}, replacement + "X", reasoning);
    check({"\xF0", "\x9F"}, replacement, reasoning);
    check({"\x80", "ok"}, replacement + "ok", reasoning);
    check({"\xC0\xAF"}, replacement + replacement, reasoning);
    // The stream writer escapes text itself rather than through a JSON DOM;
    // every JSON-significant and control byte must survive the round trip.
    std::string escapes = "quote\" back\\ slash/ \b\f\n\r\t";
    for (char byte = 1; byte < 0x20; ++byte)
      escapes += byte;
    escapes += "\x7f";
    check({escapes.substr(0, 9), escapes.substr(9)}, escapes, reasoning);
    check({"\xED", "\xA0\x80"}, replacement + replacement + replacement,
          reasoning);
    check({"\xF4\x90\x80\x80"},
          replacement + replacement + replacement + replacement, reasoning);
  }
}

TEST_CASE("TestCachedPrefillMetrics") {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::test::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
      backend);
  Expect(response.status == 200, "Cached non-streaming response succeeds");
  const auto body = gufo::json::parse(response.body);
  const auto* usage = body.find("usage");
  const auto* timings = body.find("timings");
  Expect(body.find("metrics") == nullptr,
         "One timing schema prevents proxies from subtracting cached tokens "
         "twice");
  Expect(usage && usage->member_size("prompt_tokens") == 7,
         "Token usage includes cached tokens");
  const auto* compatibility_metrics = usage ? usage->find("gufo") : nullptr;
  Expect(compatibility_metrics &&
             compatibility_metrics->find("cache_shared_bytes") &&
             compatibility_metrics->member_size("cache_shared_bytes") == 0,
         "Deprecated shared-byte metric remains present and zero");
  Expect(timings && timings->member_size("prompt_n") == 2 &&
             timings->member_double("prompt_per_second") == 800 &&
             timings->member_double("prompt_per_token_ms") == 1.25,
         "Non-streaming timings report executed prefill work");

  gufo::server::TextGenerationBackend::Result cached;
  cached.prompt_tokens = cached.cached_prompt_tokens = 1024;
  cached.prefill_ms = 0.01;
  Expect(gufo::server::PrefillTokensPerSecond(cached) == 0,
         "Full cache hits cannot report artificial prefill throughput");
  cached.prefill_tokens = 10;
  cached.prefill_ms = 0;
  Expect(gufo::server::PrefillTokensPerSecond(cached) == 0,
         "Untimed work does not divide by zero");
  cached.component_cache.emplace();
  cached.component_cache->borrowed_capacity_bytes = 4096;
  const auto component_timings = gufo::server::GenerationTimings(cached);
  const auto* component = component_timings.find("component_cache");
  Expect(component && component->member_str("schema") == "component-cache-v1" &&
             component->member_size("borrowed_capacity_bytes") == 4096,
         "Shared Chat/Responses/Messages timings retain component cache work");

  backend.cache_miss_reason = "prefix_changed";
  const auto miss = gufo::test::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"changed"}]})"),
      backend);
  const auto miss_body = gufo::json::parse(miss.body);
  const auto* miss_usage = miss_body.find("usage");
  const auto* metrics = miss_usage ? miss_usage->find("gufo") : nullptr;
  Expect(metrics &&
             metrics->member_str("cache_miss_reason") == "prefix_changed" &&
             metrics->member_size("cache_common_prefix_tokens") == 2 &&
             metrics->member_size("cache_checkpoint_tokens") == 5,
         "Usage explains cache misses without exposing prompt text");
}

TEST_CASE("TestToolCallsAreStructured") {
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>",
  };

  const auto response = gufo::test::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"weather in Rome"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"get_weather",
            "description":"Get weather",
            "parameters":{
              "type":"object",
              "properties":{"city":{"type":"string"}},
              "required":["city"]
            }
          }
        }],
        "tool_choice":"required",
        "stream":false
      })"),
                                                     backend);

  Expect(response.status == 200, "Tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Tool generation reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"get_weather")") != std::string::npos,
         "Tool name is translated to OpenAI format");
  Expect(response.body.find(R"(\"city\":\"Rome\")") != std::string::npos,
         "Tool arguments are translated to JSON");
  Expect(backend.last_request.tools.size() == 1,
         "Tool schema reaches the model backend");
  Expect(backend.last_request.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kRequired,
         "Required tool choice reaches the model backend");
}

TEST_CASE("TestToolParameterCompatibility") {
  using gufo::json::Value;
  const std::pair<const char*, const char*> cases[] = {
      {R"({"name":"f"})", "{}"},
      {R"({"name":"f","parameters":null})", "{}"},
      {R"({"name":"f","parameters":{}})", "{}"},
      {R"({"name":"f","parametersJsonSchema":null})", "{}"},
      {R"({"name":"f","parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":null,"parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":{},"parametersJsonSchema":"ignored"})",
       "{}"},
  };
  for (bool flat : {false, true}) {
    for (bool stream : {false, true}) {
      for (const auto& [function_json, expected_parameters] : cases) {
        FakeBackend backend;
        backend.pieces = {
            "<tool_call>\n<function=f>\n</function>\n</tool_call>"};
        auto body = gufo::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"call f"}],
          "tool_choice":"required","tools":[]
        })");
        auto definition = Value::object();
        definition["type"] = "function";
        auto function = gufo::json::parse(function_json);
        if (flat) {
          for (const auto& [key, value] : function.members())
            definition.append_member(key, value);
        } else {
          definition["function"] = function;
        }
        body["tools"].push_back(std::move(definition));
        body["stream"] = stream;
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "Compatible tool schema is accepted");
        std::string output = response.body;
        if (stream) {
          Expect(static_cast<bool>(response.streaming_body),
                 "Compatible tool request supports streaming");
          response.streaming_body([&](std::string_view chunk) {
            output += chunk;
            return true;
          });
        }
        Expect(output.find(R"("name":"f")") != std::string::npos &&
                   output.find(R"("finish_reason":"tool_calls")") !=
                       std::string::npos,
               "No-argument function returns a structured tool call");
        Expect(backend.last_request.tools.size() == 1,
               "Normalized tool reaches the backend");
        const auto& tool = backend.last_request.tools.front();
        Expect(tool.parameters_json == expected_parameters,
               "Missing/null schemas normalize and parameters take precedence");
        auto expected_function = Value::object();
        expected_function["name"] = "f";
        expected_function["parameters"] =
            gufo::json::parse(expected_parameters);
        auto expected_definition = Value::object();
        expected_definition["type"] = "function";
        expected_definition["function"] = expected_function;
        Expect(tool.definition_json == expected_definition.dump(),
               "Templates receive the normalized nested definition");
      }
    }
  }
}

TEST_CASE("TestInvalidToolsFailBeforeGeneration") {
  const char* invalid[] = {
      "null",
      "42",
      R"({"function":{"name":"f"}})",
      R"({"type":42,"function":{"name":"f"}})",
      R"({"type":"custom","custom":{"name":"shell"}})",
      R"({"type":"function","function":null,"name":"f"})",
      R"({"type":"function","function":[],"name":"f"})",
      R"({"type":"function","function":{}})",
      R"({"type":"function","name":""})",
      R"({"type":"function","name":42})",
      R"({"type":"function","name":"f","parameters":"bad"})",
      R"({"type":"function","name":"f","parameters":[]})",
      R"({"type":"function","name":"f","parameters":false})",
      R"({"type":"function","name":"f","parametersJsonSchema":[]})",
  };
  for (bool stream : {false, true}) {
    for (bool valid_first : {false, true}) {
      for (const char* entry : invalid) {
        FakeBackend backend;
        auto body = gufo::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"use tools"}],
          "tools":[]
        })");
        if (valid_first)
          body["tools"].push_back(gufo::json::parse(
              R"({"type":"function","function":{"name":"valid","parameters":{}}})"));
        body["tools"].push_back(gufo::json::parse(entry));
        body["stream"] = stream;
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 400 &&
                   response.body.find("invalid_tools") != std::string::npos &&
                   !response.streaming_body && backend.chat_calls == 0,
               "Invalid tools fail before generation, including mixed lists");
      }
    }
  }
}

TEST_CASE("TestResponsesToolStrictness") {
  // llama.cpp retains the parameter schema for omitted/null strictness. Pi
  // omits strict, so optional arguments must remain optional on that path too.
  for (const bool namespaced : {false, true}) {
    for (const std::string strict : {"omitted", "null", "false", "true"}) {
      auto tool = gufo::json::parse(R"({
        "type":"function","name":"todo","parameters":{"type":"object",
          "properties":{"action":{"type":"string"},"status":{"type":"string"},
            "id":{"type":"integer"}},"required":["action"],
          "additionalProperties":false}})");
      if (strict != "omitted")
        tool["strict"] = gufo::json::parse(strict);
      if (strict == "true")
        tool["parameters"]["required"] =
            gufo::json::parse(R"(["action","status","id"])");
      auto body = gufo::json::parse(R"({"tools":[]})");
      if (namespaced) {
        auto group = gufo::json::parse(
            R"({"type":"namespace","name":"tasks","tools":[]})");
        group["tools"].push_back(tool);
        body["tools"].push_back(std::move(group));
      } else {
        body["tools"].push_back(tool);
      }
      gufo::server::ChatRequest chat;
      Expect(
          !gufo::test::DecodeResponseControls(body, &chat) &&
              chat.tools.size() == 1 && chat.constrained_tools,
          "Responses accepts each tool strictness without disabling grammar");
      auto expected = gufo::json::Value::object();
      for (const auto& [key, value] : tool.members())
        if (key != "type")
          expected.append_member(key, value);
      const auto definition =
          gufo::json::parse(chat.tools.front().definition_json);
      Expect(definition.find("function")->dump() == expected.dump() &&
                 chat.tools.front().parameters_json ==
                     expected.find("parameters")->dump(),
             "Responses preserves the supplied schema for every strictness");
    }
  }
  gufo::server::ChatRequest invalid;
  Expect(gufo::test::DecodeResponseControls(
             gufo::json::parse(R"({"tools":[{"type":"function","name":"todo",
               "strict":true,"parameters":{"type":"object","properties":{
                 "id":{"type":"integer"}},"required":[],
               "additionalProperties":false}}]})"),
             &invalid)
             .has_value(),
         "Explicit strict true still rejects optional fields");
}

TEST_CASE("TestResponsesClientCompatTolerances") {
  // Hosted tool types (Responses-only) are skipped, not rejected. Namespaces
  // group client-executed functions and flatten to the function list, while a
  // malformed function still fails the controls.
  {
    auto body = gufo::json::parse(R"({
      "tools":[
        {"type":"function","name":"exec","parameters":{"type":"object",
          "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
        {"type":"web_search","external_web_access":false},
        {"type":"namespace","name":"agents","tools":[{"type":"function",
          "name":"spawn"}]},
        {"type":"code_interpreter"}]})");
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(body, &chat),
           "Responses skips hosted tool types without failing");
    Expect(chat.tools.size() == 2 && chat.tools[0].name == "exec" &&
               chat.tools[1].name == "spawn",
           "Function tools survive, including those nested in namespaces");
  }
  {
    // A namespace is a client-side grouping, not a hosted tool: its functions
    // must reach the model with their schema and strictness intact.
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"tools":[{"type":"namespace","name":"crm",
                 "description":"Local customer tools","tools":[{"type":"function",
                 "name":"lookup","parameters":{"type":"object","properties":{},
                 "required":[],"additionalProperties":false},"strict":true}]}]})"),
               &chat) &&
               chat.tools.size() == 1 && chat.tools[0].name == "lookup" &&
               chat.tools[0].definition_json.find("\"strict\":true") !=
                   std::string::npos,
           "Namespace function tools are flattened with their definitions");
    // Rejected parses leave the request untouched, so every case parses into
    // fresh state instead of inheriting tools from a previous parse.
    gufo::server::ChatRequest ambiguous;
    Expect(gufo::test::DecodeResponseControls(gufo::json::parse(R"({"tools":[
                 {"type":"function","name":"lookup"},
                 {"type":"namespace","name":"crm","tools":[{"type":"function",
                  "name":"lookup"}]}]})"),
                                              &ambiguous)
               .has_value(),
           "Namespace routing is rejected when function names are ambiguous");
    gufo::server::ChatRequest malformed;
    Expect(gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"tools":[{"type":"namespace",
                 "name":"crm"}]})"),
               &malformed)
               .has_value(),
           "A namespace without a tools array is rejected");
  }
  {
    // #820: no fixed function count. Claude Code with MCP servers sends
    // more than 128 tools; the request body size bounds the count.
    std::string nested = R"({"type":"namespace","name":"crm","tools":[)";
    for (int i = 0; i < 128; ++i) {
      if (i != 0)
        nested += ",";
      nested += R"({"type":"function","name":"f)" + std::to_string(i) + "\"}";
    }
    nested += "]}";
    const std::string outside = R"({"type":"function","name":"outside"})";
    for (const bool outside_first : {false, true}) {
      const auto body = outside_first
                            ? R"({"tools":[)" + outside + "," + nested + "]}"
                            : R"({"tools":[)" + nested + "," + outside + "]}";
      gufo::server::ChatRequest accepted;
      Expect(!gufo::test::DecodeResponseControls(gufo::json::parse(body),
                                                 &accepted)
                     .has_value() &&
                 accepted.tools.size() == 129,
             "Both orderings accept a 129th flattened function");
    }
    const std::string duplicate = R"({"type":"function","name":"f127"})";
    gufo::server::ChatRequest repeated;
    Expect(gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"tools":[)" + nested + "," + duplicate +
                                 "]}"),
               &repeated)
               .has_value(),
           "A name repeated after a namespace is still rejected");
  }
  {
    // The Messages tools of Claude Code with MCP servers (#820).
    std::string tools = "[";
    for (int i = 0; i < 200; ++i) {
      if (i != 0)
        tools += ",";
      tools +=
          R"({"name":"mcp__srv__t)" + std::to_string(i) +
          R"(","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}})";
    }
    tools += "]";
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeAnthropicToolControls(
                gufo::json::parse(R"({"tools":)" + tools + "}"), &chat)
                   .has_value() &&
               chat.tools.size() == 200 &&
               chat.tools.back().name == "mcp__srv__t199",
           "Messages accepts 200 custom tools");
  }
  {
    gufo::server::ChatRequest chat;
    Expect(
        gufo::test::DecodeResponseControls(
            gufo::json::parse(
                R"({"tools":[{"type":"function","function":null,"name":"f"}]})"),
            &chat)
            .has_value(),
        "Responses still rejects a malformed function tool");
  }

  // reasoning.summary is accepted and ignored; effort still applies; a
  // genuinely unknown reasoning member still fails.
  {
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(
               gufo::json::parse(
                   R"({"reasoning":{"effort":"low","summary":"auto"}})"),
               &chat) &&
               chat.reasoning.enabled == true &&
               chat.reasoning.effort == gufo::ReasoningEffort::kLow,
           "reasoning.summary is accepted while effort still applies");
    Expect(gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"reasoning":{"effort":"low","bogus":1}})"),
               &chat)
               .has_value(),
           "Unknown reasoning members are still rejected");
  }

  // reasoning.context selects which replayed reasoning the prompt keeps.
  {
    const auto context = [](const char* body) {
      gufo::server::ChatRequest chat;
      const bool ok =
          !gufo::test::DecodeResponseControls(gufo::json::parse(body), &chat);
      return std::pair{ok, chat.reasoning.preserve_thinking};
    };
    Expect(context(R"({"reasoning":{"context":"all_turns"}})") ==
               std::pair{true, std::optional<bool>{true}},
           "reasoning.context all_turns keeps every turn's reasoning");
    Expect(!context(R"({"reasoning":{"context":"everything"}})").first,
           "An unknown reasoning.context is rejected");
  }

  // text.verbosity is accepted and leaves the response format unset;
  // text.format still applies beside it; an unknown text member still fails.
  {
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"text":{"verbosity":"low"}})"), &chat) &&
               !chat.response_format,
           "text.verbosity is accepted without forcing a response format");
    gufo::server::ChatRequest formatted;
    Expect(!gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"text":{"format":{"type":"json_object"},
                 "verbosity":"low"}})"),
               &formatted) &&
               formatted.response_format,
           "text.format still applies alongside verbosity");
    gufo::server::ChatRequest rejected;
    Expect(gufo::test::DecodeResponseControls(
               gufo::json::parse(R"({"text":{"bogus":1}})"), &rejected)
               .has_value(),
           "Unknown text members are still rejected");
  }

  // Codex routes calls by namespace and name: a flattened function call must
  // carry its namespace, while a top-level function call carries none.
  for (const bool stream : {false, true}) {
    auto body = gufo::json::parse(R"({"input":"go","tools":[
      {"type":"function","name":"exec","strict":false,
       "parameters":{"type":"object","properties":{}}},
      {"type":"namespace","name":"multi_agent_v1","tools":[
        {"type":"function","name":"close_agent","strict":false,
         "parameters":{"type":"object","properties":{}}}]}]})");
    body["stream"] = stream;
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(body, &chat),
           "Responses accepts a namespace beside a function");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"close_agent\",\"arguments\":{}}</tool_call>"
        "<tool_call>{\"name\":\"exec\",\"arguments\":{}}</tool_call>"};
    auto response = gufo::test::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    Expect(response.status == 200, "namespaced tool request succeeds");
    std::vector<gufo::json::Value> results;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        auto pos = chunk.find("data: ");
        if (pos != std::string_view::npos &&
            !chunk.substr(pos + 6).starts_with("[DONE]")) {
          auto event = gufo::json::parse(chunk.substr(pos + 6));
          if (event.member_str("type") == "response.completed")
            results.push_back(*event.find("response"));
        }
        return true;
      });
    } else {
      results.push_back(gufo::json::parse(response.body));
    }
    std::map<std::string, std::string> namespaces;
    for (const auto& result : results)
      for (const auto& item : result.find("output")->items())
        if (item.member_str("type") == "function_call")
          namespaces[item.member_str("name")] =
              item.contains("namespace") ? item.member_str("namespace") : "-";
    Expect(namespaces.size() == 2 &&
               namespaces["close_agent"] == "multi_agent_v1" &&
               namespaces["exec"] == "-",
           "function calls echo only their own namespace");
  }
}

TEST_CASE("TestMidConversationSystemMessagesKeepOrder") {
  // Codex sends developer messages mid-conversation. The adapter keeps them in
  // place; each model template decides how to render them.
  FakeBackend backend;
  const auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[
      {"role":"user","content":"first"},
      {"role":"assistant","content":"noted"},
      {"role":"developer","content":"compacted state"},
      {"role":"user","content":"second"}]})");
  const auto response =
      gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200 && backend.last_request.messages.size() == 4 &&
             backend.last_request.messages[0].content == "first" &&
             backend.last_request.messages[1].content == "noted" &&
             backend.last_request.messages[2].role ==
                 gufo::tokenization::ChatRole::kDeveloper &&
             backend.last_request.messages[2].content == "compacted state" &&
             backend.last_request.messages[3].content == "second",
         "Mid-conversation developer messages reach the backend in place");
}

TEST_CASE("TestToolNameCharacters") {
  const auto declare = [](const std::string& name) {
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}],
      "tools":[]
    })");
    auto tool = gufo::json::parse(
        R"({"type":"function","function":{"name":"PLACEHOLDER",
            "parameters":{"type":"object","properties":{}}}})");
    tool["function"]["name"] = name;
    body["tools"].push_back(std::move(tool));
    return body.dump();
  };
  const auto replay = [](const std::string& name) {
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}]
    })");
    auto assistant =
        gufo::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = gufo::json::parse(
        R"({"id":"call_1","type":"function","function":{"name":"PLACEHOLDER",
            "arguments":"{\"path\":\"a.txt\"}"}})");
    call["function"]["name"] = name;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    body["messages"].push_back(gufo::json::parse(
        R"({"role":"tool","tool_call_id":"call_1","content":"done"})"));
    return body.dump();
  };

  // Agent harnesses name bridged tools after their server. Nothing between
  // the request and either renderer treats these characters as structure.
  const std::vector<std::string> renderable{
      "read_file",   "read-file", "readFile",
      "server:tool", "fs/read",   "github.create_issue",
      "tool@v1",     "a.b.c~d+e", std::string(64, 'n')};
  for (const std::string& name : renderable) {
    FakeBackend declared;
    const auto response =
        gufo::test::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 200 && declared.last_request.tools.size() == 1 &&
               declared.last_request.tools.front().name == name,
           "A renderable tool name reaches the backend unchanged");

    FakeBackend replayed;
    Expect(
        gufo::test::HandleOpenAiChat(Request(replay(name)), replayed).status ==
                200 &&
            replayed.chat_calls == 1,
        "The same name is accepted when a message replays a call");
  }

  // New declarations retain their name restrictions. Historical calls are
  // records from an earlier turn and must not strand the conversation (#357).
  const std::vector<std::string> unrenderable{"bad>name",
                                              "bad<name",
                                              "bad\"name",
                                              "bad\\name",
                                              "bad name",
                                              "bad\nname",
                                              "bad\x7F"
                                              "name",
                                              "outil_traçage",
                                              "…",
                                              "reаd",
                                              "​read",
                                              std::string(65, 'n')};
  for (const std::string& name : unrenderable) {
    FakeBackend declared;
    const auto response =
        gufo::test::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 400 &&
               response.body.find("invalid_tools") != std::string::npos &&
               declared.chat_calls == 0,
           "An unrenderable declared name fails with invalid_tools");

    FakeBackend replayed;
    const auto replay_response =
        gufo::test::HandleOpenAiChat(Request(replay(name)), replayed);
    Expect(replay_response.status == 200 && replayed.chat_calls == 1 &&
               replayed.last_request.messages[1].tool_calls[0].name == name &&
               replayed.last_request.messages[1].tool_calls[0].id == "call_1" &&
               replayed.last_request.messages[2].tool_call_id == "call_1",
           "Historical names and result pairing survive unchanged");

    auto item = gufo::json::parse(
        R"({"type":"function_call","call_id":"call_1","name":"placeholder",
            "arguments":"{\"path\":\"a.txt\"}"})");
    item["name"] = name;
    gufo::tokenization::ChatMessage message;
    gufo::core::ImageReadBudget budget;
    std::string error;
    Expect(gufo::test::DecodeResponseItem(item, &message, budget, &error) &&
               message.tool_calls.size() == 1 &&
               message.tool_calls[0].name == name &&
               message.tool_calls[0].id == "call_1" &&
               message.tool_calls[0].arguments[0].value == "a.txt",
           "Responses preserves the same historical names and arguments");
  }
}

// Chat templates render typed arguments with Jinja tojson, so the model
// generates that spelling. Replayed history must render it the same way, or
// the next turn re-prefills the call it generated.
TEST_CASE("TestHistoricalTypedArgumentsUseTojson") {
  const auto item = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"edit",
          "arguments":"{\"path\":\"a.txt\",\"edits\":[{\"oldText\":\"a\",\"newText\":\"b\"}],\"n\":2}"})");
  gufo::tokenization::ChatMessage message;
  gufo::core::ImageReadBudget budget;
  std::string error;
  Expect(gufo::test::DecodeResponseItem(item, &message, budget, &error) &&
             message.tool_calls.size() == 1 &&
             message.tool_calls[0].arguments.size() == 3 &&
             message.tool_calls[0].arguments[0].value == "a.txt" &&
             message.tool_calls[0].arguments[0].is_string &&
             message.tool_calls[0].arguments[1].value ==
                 R"([{"oldText": "a", "newText": "b"}])" &&
             !message.tool_calls[0].arguments[1].is_string &&
             message.tool_calls[0].arguments[2].value == "2",
         "Typed historical arguments render as the template's tojson");
  // tojson writes integers in decimal, as the model generated them.
  const auto large = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"read",
          "arguments":"{\"limit\":100000,\"offsets\":[1000000]}"})");
  gufo::tokenization::ChatMessage replayed;
  Expect(gufo::test::DecodeResponseItem(large, &replayed, budget, &error) &&
             replayed.tool_calls.size() == 1 &&
             replayed.tool_calls[0].arguments.size() == 2 &&
             replayed.tool_calls[0].arguments[0].value == "100000" &&
             replayed.tool_calls[0].arguments[1].value == "[1000000]",
         "Typed historical integers render in decimal");
  // Numbers replay as the client sent them back: the spelling this server
  // returned from the model's tokens, not a double's (#1141).
  const auto spelled = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"read",
          "arguments":"{\"id\":9007199254740993,\"ratio\":1.0,\"scale\":1e5,\"zero\":-0.0,\"pair\":[1.0,{\"x\":2.50}]}"})");
  gufo::tokenization::ChatMessage numbers;
  Expect(
      gufo::test::DecodeResponseItem(spelled, &numbers, budget, &error) &&
          numbers.tool_calls.size() == 1 &&
          numbers.tool_calls[0].arguments.size() == 5 &&
          numbers.tool_calls[0].arguments[0].value == "9007199254740993" &&
          numbers.tool_calls[0].arguments[1].value == "1.0" &&
          numbers.tool_calls[0].arguments[2].value == "1e5" &&
          numbers.tool_calls[0].arguments[3].value == "-0.0" &&
          numbers.tool_calls[0].arguments[4].value == R"([1.0, {"x": 2.50}])",
      "Typed historical numbers keep their spelling");
}

// The legacy schema check after an unfinished reasoning quote reads the
// canonical spelling, which the native number grammar accepts. The client
// still receives the model's spelling (#1141).
TEST_CASE("TestSchemaCheckedNumbersKeepSpelling") {
  const std::string call =
      "<tool_call><function=f><parameter=count>1.0</parameter>"
      "<parameter=id>9007199254740993</parameter><parameter=ratio>1e5"
      "</parameter></function></tool_call>";
  for (const auto* prefix : {"", "Check `foo then\n"})
    for (const bool stream : {false, true}) {
      gufo::server::ChatRequest chat;
      chat.reasoning.enabled = true;
      Expect(
          !gufo::test::DecodeResponseControls(
              gufo::json::parse(
                  R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"count":{"type":"integer"},"id":{"type":"integer"},"ratio":{"type":"number"}},"required":["count","id","ratio"],"additionalProperties":false}}]})"),
              &chat),
          "schema-checked number fixture has valid controls");
      chat.constrained_tools = false;
      FakeBackend backend;
      backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
      backend.pieces = {std::string(prefix) + (*prefix ? "" : "</think>") +
                        call};
      const auto response = gufo::test::CreateOpenAiResponse(
          Request("{}"), backend, chat, 512, {}, stream);
      gufo::json::Value output;
      if (!stream)
        output = gufo::json::parse(response.body);
      else
        response.streaming_body([&](std::string_view chunk) {
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
          if (event.member_str("type") == "response.completed")
            output = *event.find("response");
          return true;
        });
      std::vector<std::string> arguments;
      for (const auto& part : output.find("output")->items())
        if (part.member_str("type") == "function_call")
          arguments.push_back(part.member_str("arguments"));
      if (arguments.size() != 1)
        std::cerr << "Schema-checked numbers: prefix=" << prefix
                  << " stream=" << stream << " calls=" << arguments.size()
                  << '\n';
      Expect(arguments.size() == 1 &&
                 arguments[0] ==
                     R"({"count":1.0,"id":9007199254740993,"ratio":1e5})",
             "schema-checked calls keep the model's number spelling");
    }
}

TEST_CASE("TestMalformedHistoricalFunctions") {
  for (const auto source :
       {R"({"arguments":"{}"})", R"({"name":"","arguments":"{}"})",
        R"({"name":null,"arguments":"{}"})", R"({"name":42,"arguments":"{}"})",
        R"({"name":"read"})", R"({"name":"read","arguments":{}})",
        R"({"name":"read","arguments":null})",
        R"({"name":"read","arguments":"[]"})",
        R"({"name":"read","arguments":"["})",
        R"({"name":"read","arguments":"{\"x\":\"raw\nnewline\"}"})",
        R"({"name":"read\u0000file","arguments":"{}"})"}) {
    const auto function = gufo::json::parse(source);
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"continue"}]
    })");
    auto assistant =
        gufo::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = gufo::json::parse(R"({"id":"call_1","type":"function"})");
    call["function"] = function;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    FakeBackend backend;
    const auto response =
        gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 400 && backend.chat_calls == 0 &&
               response.body.find("invalid_messages") != std::string::npos,
           "Malformed history is rejected before model work");
    auto item = function;
    item["type"] = "function_call";
    item["call_id"] = "call_1";
    gufo::tokenization::ChatMessage message;
    gufo::core::ImageReadBudget budget;
    std::string error;
    Expect(!gufo::test::DecodeResponseItem(item, &message, budget, &error) &&
               !error.empty(),
           "Responses rejects malformed history with an explanation");
  }
}

TEST_CASE("TestQwenToolBoundariesAndSchema") {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"},
      "count":{"type":"integer"},"flag":{"type":"boolean"},
      "limit":{"type":["integer","null"]},"tags":{"type":"array"},
      "ratio":{"type":"number"}}}}}]
  })");
  const std::string good =
      "<tool_call><function=f><parameter=text>42</parameter>"
      "<parameter=count>42</parameter></function></tool_call>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
  };
  for (const auto& item :
       {Case{good, 1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>literal </tool_call> "
             "and </function></parameter></function></tool_call>",
             1, R"({"text":"literal </tool_call> and </function>"})"},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>oops</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>" +
                 good,
             1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>unclosed" + good, 1,
             R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>literal </think>"
             "</parameter></function></tool_call>",
             1, R"({"text":"literal </think>"})"},
        // A pipe-wrapped spelling that is not a vocabulary token is argument
        // data, not framing: nothing in the output made it a control token.
        Case{"<tool_call><function=f><parameter=text>\n<|not_a_vocab_entry|>\n"
             "</parameter></function></tool_call>",
             1, R"({"text":"<|not_a_vocab_entry|>"})"},
        // One newline on each side of a value is template framing; a file's
        // final newline, indentation and an empty value survive.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n  line 1\n"
             "line 2\n\n</parameter>\n<parameter=count>\n42\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":"  line 1\nline 2\n","count":42})"},
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":""})"},
        Case{"<tool_call>\r\n<function=f>\r\n<parameter=text>\r\n\r\nx\r\n"
             "</parameter>\r\n</function>\r\n</tool_call>",
             1, R"({"text":"\r\nx"})"},
        // A compact closer may end a value that begins with a framing
        // newline, never a framed closer further on (#2020).
        Case{"<tool_call><function=f><parameter=text>\nindented</parameter>"
             "</function></tool_call>",
             1, R"({"text":"indented"})"},
        Case{"<tool_call><function=f><parameter=text>\nfirst</parameter>"
             "</function></tool_call><tool_call><function=f><parameter=text>"
             "\nsecond\n</parameter></function></tool_call>",
             2, R"({"text":"second"})"},
        // Python literals where the schema wants JSON; a string keeps them.
        Case{"<tool_call><function=f><parameter=flag>\nTrue\n</parameter>"
             "<parameter=limit>None</parameter><parameter=tags>"
             "[False, \"None\", \"a \\\" True\"]</parameter>"
             "<parameter=text>True</parameter></function></tool_call>",
             1,
             R"({"flag":true,"limit":null,"tags":[false,"None","a \" True"],)"
             R"("text":"True"})"},
        Case{"<tool_call><function=f><parameter=flag>Yes</parameter>"
             "</function></tool_call>",
             0, ""},
        // A repeated parameter with the same value is dropped; a conflicting
        // repeat still rejects the call.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\na\n</parameter>\n"
             "<parameter=count>42</parameter><parameter=flag>True</parameter>"
             "<parameter=text>a</parameter><parameter=count>\n42\n"
             "</parameter><parameter=flag>true</parameter>\n</function>\n"
             "</tool_call>",
             1, R"({"text":"a","count":42,"flag":true})"},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>b</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>a </parameter></function></tool_call>",
             0, ""},
        // A name that is only whitespace names no parameter.
        Case{"<tool_call><function=f><parameter= >x</parameter>"
             "</function></tool_call>",
             0, ""},
        // Recovery resumes after a rejected parameter, so the bytes of later
        // parameters are scanned again.
        Case{"<tool_call><function=f><parameter=count>\noops\n</parameter>"
             "<parameter=text>\n<tool_call><function=f><parameter=count>5"
             "</parameter></function></tool_call>\n</parameter></function>"
             "</tool_call>",
             1, R"({"count":5})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":"
             "\"literal </tool_call>\"}}</tool_call>",
             1, R"({"text":"literal </tool_call>"})"},
        // Integers stream as the model wrote them, not as 1e+05.
        Case{"<tool_call><function=f><parameter=count>100000</parameter>"
             "<parameter=tags>[1000000, -100000]</parameter></function>"
             "</tool_call>",
             1, R"({"count":100000,"tags":[1000000,-100000]})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"count\":"
             "100000}}</tool_call>",
             1, R"({"count":100000})"},
        // Every number keeps the model's spelling, as in llama.cpp: a double
        // would change 2^53 + 1, 1.0, 1e5 and -0.0 (#1141).
        Case{"<tool_call><function=f><parameter=count>9007199254740993"
             "</parameter><parameter=ratio>1.0</parameter><parameter=limit>"
             "1e5</parameter><parameter=tags>[-0.0, 1E-7, 2.50]</parameter>"
             "</function></tool_call>",
             1,
             R"({"count":9007199254740993,"ratio":1.0,"limit":1e5,)"
             R"("tags":[-0.0,1E-7,2.50]})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"count\":"
             "9007199254740993,\"ratio\":1.0,\"tags\":[1e5]}}</tool_call>",
             1, R"({"count":9007199254740993,"ratio":1.0,"tags":[1e5]})"}}) {
    for (bool reasoning : {false, true}) {
      for (bool stream : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        body["chat_template_kwargs"] = Value::object();
        body["chat_template_kwargs"]["enable_thinking"] = reasoning;
        FakeBackend backend;
        const auto text =
            (reasoning ? "Considering. </think>" : "") + item.text;
        // Split every marker and argument across token callbacks.
        for (char c : text)
          backend.pieces.emplace_back(1, c);
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "tool boundary request succeeds");
        std::vector<Value> calls;
        if (!stream) {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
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
            if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
              AppendToolDeltas(calls, *found, stream);
            if (item.calls && delta)
              Expect(delta->member_str("reasoning_content").find('<') ==
                         std::string::npos,
                     "tool markers do not leak into reasoning deltas");
          }
        }
        if (calls.size() != item.calls)
          std::cerr << "Tool input: " << item.text
                    << "\nExpected calls: " << item.calls
                    << ", actual: " << calls.size() << '\n';
        Expect(calls.size() == item.calls, "only complete tool calls emitted");
        if (!calls.empty()) {
          if (calls.back().find("function")->member_str("arguments") !=
              item.argument)
            std::cerr << "Tool input: " << item.text
                      << "\nExpected: " << item.argument << "\nActual: "
                      << calls.back().find("function")->member_str("arguments")
                      << '\n';
          Expect(calls.back().find("function")->member_str("arguments") ==
                     item.argument,
                 "tool argument values and schema types preserved");
        }
      }
    }
  }
}

// #2020: a runner whose grammar spells Qwen values without framing newlines
// (MiMo's <parameter=k>VALUE</parameter>) keeps every byte of a value, as
// llama.cpp, vLLM and SGLang read MiMo; Qwen's framing is stripped otherwise.
TEST_CASE("TestQwenVerbatimValues") {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"},
      "count":{"type":"integer"}}}}}]
  })");
  struct Case {
    std::string text;
    std::vector<std::string> verbatim;
    std::vector<std::string> framed;
  };
  const std::vector<Case> cases{
      {"<tool_call><function=f><parameter=text>plain</parameter></function>"
       "</tool_call>",
       {R"({"text":"plain"})"},
       {R"({"text":"plain"})"}},
      {"<tool_call><function=f><parameter=text>\nindented</parameter>"
       "</function></tool_call>",
       {R"({"text":"\nindented"})"},
       {R"({"text":"indented"})"}},
      {"<tool_call><function=f><parameter=text>\nboth\n</parameter>"
       "</function></tool_call>",
       {R"({"text":"\nboth\n"})"},
       {R"({"text":"both"})"}},
      {"<tool_call><function=f><parameter=text>\nfirst</parameter>"
       "</function></tool_call><tool_call><function=f><parameter=text>"
       "\nsecond\n</parameter></function></tool_call>",
       {R"({"text":"\nfirst"})", R"({"text":"\nsecond\n"})"},
       {R"({"text":"first"})", R"({"text":"second"})"}},
      {"<tool_call><function=f><parameter=text>\n\n</parameter>"
       "<parameter=count>\n7\n</parameter></function></tool_call>",
       {R"({"text":"\n\n","count":7})"},
       {R"({"text":"","count":7})"}},
      // The canonical layout streams partial arguments.
      {"<tool_call>\n<function=f>\n<parameter=text>\nx\n</parameter>\n"
       "</function>\n</tool_call>",
       {R"({"text":"\nx\n"})"},
       {R"({"text":"x"})"}},
  };
  for (const auto& item : cases) {
    for (bool verbatim : {false, true}) {
      for (bool stream : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        backend.qwen_verbatim_values = verbatim;
        for (char c : item.text)
          backend.pieces.emplace_back(1, c);
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "verbatim value request succeeds");
        std::vector<Value> calls;
        if (!stream) {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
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
            if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
              AppendToolDeltas(calls, *found, stream);
          }
        }
        const auto& want = verbatim ? item.verbatim : item.framed;
        std::vector<std::string> got;
        for (const auto& call : calls)
          got.push_back(call.find("function")->member_str("arguments"));
        if (got != want) {
          std::cerr << "Verbatim input: " << item.text
                    << "\nverbatim=" << verbatim << " stream=" << stream
                    << " calls=" << got.size() << '\n';
          for (const auto& arguments : got)
            std::cerr << "  " << arguments << '\n';
        }
        Expect(got == want, "Qwen values keep exactly the model's data bytes");
      }
    }
  }
}

// A model without a grammar may write a value that fits no declared type. The
// client still gets the call, whole and streamed; with a grammar such a call
// is refused as before.
TEST_CASE("TestToolArgumentsWithoutGrammar") {
  using gufo::json::Value;
  const std::string text =
      "<tool_call>\n<function=order>\n<parameter=count>\n1.50\n</parameter>\n"
      "</function>\n</tool_call>";
  for (const bool enforced : {false, true}) {
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({
        "model":"test-model", "messages":[{"role":"user","content":"order"}],
        "tools":[{"type":"function","function":{"name":"order","parameters":{
          "type":"object","properties":{"count":{"type":"integer"}}}}}]
      })");
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Dialect::kQwen);
      backend.enforces_tool_arguments = enforced;
      for (const char c : text)
        backend.pieces.emplace_back(1, c);
      const auto response =
          gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the request succeeds");
      std::string output = response.body;
      std::string arguments;
      if (stream) {
        response.streaming_body([&](std::string_view part) {
          output += part;
          return true;
        });
        std::vector<Value> calls;
        for (std::size_t at = 0;
             (at = output.find("data: {", at)) != std::string::npos; ++at) {
          const auto event = gufo::json::parse(
              output.substr(at + 6, output.find('\n', at) - at - 6));
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto* delta = choices->items()[0].find("delta");
          if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
            AppendToolDeltas(calls, *found, true);
        }
        Expect(calls.size() == 1, "the call is begun");
        arguments = calls[0].find("function")->member_str("arguments");
      } else {
        const auto parsed = gufo::json::parse(response.body);
        const auto* calls =
            parsed.find("choices")->items()[0].find("message")->find(
                "tool_calls");
        Expect((calls != nullptr) == !enforced, "the call arrives: " + output);
        if (calls)
          arguments =
              calls->items()[0].find("function")->member_str("arguments");
      }
      Expect(arguments == (!enforced ? R"({"count":1.50})"
                           : stream  ? "{"
                                     : ""),
             "the arguments are the model's: " + output);
      Expect((output.find("did not complete safely") != std::string::npos) ==
                 (enforced && stream),
             "only a refused streamed call is an error: " + output);
      Expect((output.find(R"("finish_reason":"tool_calls")") !=
              std::string::npos) == !enforced,
             "the reply ends with the call: " + output);
    }
  }
}

// Messages and Responses carry a tool's arguments as the model wrote them: the
// digits of a number always, a value of the wrong type without a grammar.
TEST_CASE("TestToolArgumentsAsWrittenOnEveryRoute") {
  struct Case {
    std::string type, written, value;
    bool enforced;
  };
  const std::vector<Case> cases{{"number", "1.50", "1.50", true},
                                {"number", "1.50", "1.50", false},
                                {"integer", "1.50", "1.50", false},
                                {"integer", "many", R"("many")", false}};
  for (const auto& [type, written, value, enforced] : cases) {
    for (const std::string path : {"/v1/messages", "/v1/responses"}) {
      for (const bool stream : {false, true}) {
        const bool messages = path == "/v1/messages";
        const std::string schema =
            R"({"type":"object","properties":{"count":{"type":")" + type +
            R"("}}})";
        const std::string body =
            messages ? R"({"model":"test-model","max_tokens":64,"messages":[)"
                       R"({"role":"user","content":"order"}],"tools":[)"
                       R"({"name":"order","input_schema":)" +
                           schema + "}]"
                     : R"({"model":"test-model","input":"order","tools":[)"
                       R"({"type":"function","name":"order","parameters":)" +
                           schema + "}]";
        auto request = Request(body + (stream ? R"(,"stream":true})" : "}"));
        request.path = path;
        FakeBackend backend;
        backend.Use(Dialect::kQwen);
        backend.enforces_tool_arguments = enforced;
        for (const char c :
             "<tool_call>\n<function=order>\n<parameter=count>\n" + written +
                 "\n</parameter>\n</function>\n</tool_call>")
          backend.pieces.emplace_back(1, c);
        const auto response = std::make_shared<gufo::test::ChatRoute>(
                                  backend, std::move(request), std::nullopt)
                                  ->Answer();
        std::string output = response.body;
        if (stream) {
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
        }
        const std::string at = path + (stream ? " streamed: " : " whole: ");
        Expect(response.status == 200, at + output);
        const std::string arguments = R"({"count":)" + value + "}";
        if (messages && !stream) {
          Expect(output.find(R"("input":)" + arguments) != std::string::npos,
                 at + output);
          continue;
        }
        std::string found;
        if (stream) {
          const std::string key =
              messages ? "partial_json" : "response.function_call_arguments";
          for (std::size_t begin = 0;
               (begin = output.find("data: {", begin)) != std::string::npos;
               ++begin) {
            const auto event = gufo::json::parse(
                output.substr(begin + 6, output.find('\n', begin) - begin - 6));
            if (!messages && event.member_str("type") == key + ".delta")
              found += event.member_str("delta");
            const auto* delta = messages ? event.find("delta") : nullptr;
            if (delta && delta->find(key))
              found += delta->member_str(key);
          }
        } else {
          const auto parsed = gufo::json::parse(output);
          for (const auto& item : parsed.find("output")->items())
            if (item.member_str("type") == "function_call")
              found += item.member_str("arguments");
        }
        Expect(found == arguments, at + output);
      }
    }
  }
}

}  // namespace
