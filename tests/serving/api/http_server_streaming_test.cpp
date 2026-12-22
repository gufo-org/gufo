#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestCompatibilityStopSequences") {
  RunningServer server;
  server.backend->forced_stop_sequence = "END";
  for (
      const auto& [path, body] : {
          std::pair{"/v1/completions", R"({"prompt":"hello","stop":"END"})"},
          std::pair{"/completion", R"({"prompt":"hello","stop":["END"]})"},
          std::pair{
              "/v1/messages",
              R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":["END"]})"},
      }) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    assert(server.backend->LastCall().stop_sequences ==
           std::vector<std::string>{"END"});
    const auto output =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    if (std::string_view(path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "stop_sequence");
      assert(output.member_str("stop_sequence") == "END");
    } else if (std::string_view(path) == "/completion") {
      assert(output.find("stopped_word")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
      assert(output.member_str("stopping_word") == "END");
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "stop");
    }
  }
  const auto before = server.backend->calls.load();
  for (const auto* stop : {"null", "\"END\"", "[null]", "[\"\"]", "true"}) {
    auto body = gufo::json::parse(
        R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})");
    body["stop_sequences"] = gufo::json::parse(stop);
    ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  }
  ExpectStatus(server.Post("/v1/responses", R"({"input":"hi","stop":"END"})"),
               400);
  assert(server.backend->calls == before);
  auto body = gufo::json::parse(
      R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":[]})");
  for (int i = 0; i < 65; ++i)
    body["stop_sequences"].push_back(std::to_string(i));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  body["stop_sequences"] = gufo::json::Value::array();
  for (int i = 0; i < 5; ++i)
    body["stop_sequences"].push_back(std::string(4096, 'x'));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  server.backend->forced_stop_sequence.clear();
  for (const int limit : {1, 32}) {
    body["stop_sequences"] = gufo::json::Value::array();
    body["max_tokens"] = limit;
    const auto response = server.Post("/v1/messages", body.dump());
    ExpectStatus(response, 200);
    const auto output =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(output.member_str("stop_reason") ==
           (limit == 1 ? "max_tokens" : "end_turn"));
    assert(output.find("stop_sequence")->is_null());
  }
}

TEST_CASE("TestCompatibilityThinkingDefaults") {
  RunningServer server;
  for (const bool enabled : {false, true}) {
    server.backend->reasoning = {
        .enabled = enabled,
        .effort = gufo::ReasoningEffort::kHigh,
        .preserve_thinking = true,
    };
    for (
        const auto& [path, body] : {
            std::pair{"/v1/responses", R"({"input":"hello"})"},
            std::pair{
                "/v1/messages",
                R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})"},
        }) {
      ExpectStatus(server.Post(path, body), 200);
      const auto reasoning = server.backend->LastCall().chat.reasoning;
      assert(reasoning.enabled == enabled);
      assert(reasoning.effort == gufo::ReasoningEffort::kHigh);
      assert(reasoning.preserve_thinking == true);
    }
  }
}

TEST_CASE("TestResponseSamplingDefaults") {
  RunningServer server;
  using gufo::sampling::TextModelPreset;
  // A provider whose defaults do not depend on thinking, beside Qwen's.
  gufo::sampling::TextSamplingValues same;
  same.temperature = 1.0F;
  same.top_p = 0.95F;
  for (const bool qwen : {true, false}) {
    server.backend->defaults.provider =
        qwen ? gufo::sampling::PresetDefaults(TextModelPreset::kQwen38)
             : gufo::sampling::TextSamplingDefaults{same, same, same};
    for (const bool server_thinking : {false, true}) {
      server.backend->reasoning.enabled = server_thinking;
      for (const char* effort :
           {"null", "\"none\"", "\"minimal\"", "\"low\"", "\"medium\"",
            "\"high\"", "\"xhigh\"", "\"max\""}) {
        auto body = gufo::json::parse(
            R"({"input":"hello","max_output_tokens":1,"temperature":null,"top_p":null,"presence_penalty":null,"reasoning":{},"text":{"format":{"type":"json_object"}}})");
        body["reasoning"]["effort"] = gufo::json::parse(effort);
        const bool thinking = std::string_view(effort) == "null"
                                  ? server_thinking
                                  : std::string_view(effort) != "\"none\"";
        const bool qwen_off = qwen && !thinking;
        server.backend->defaults.supplied = {};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        auto call = server.backend->LastCall();
        assert(call.chat.reasoning.enabled == thinking);
        assert(call.chat.response_format);
        assert(call.sampling.temperature == (qwen_off ? 0.7F : 1.0F));
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        assert(call.sampling.presence_penalty == (qwen_off ? 1.5F : 0.0F));
        assert(call.sampling.top_k == (qwen ? 20 : 0));
        // Explicit CLI values survive reasoning changes and SDK nulls.
        server.backend->defaults.sampling.temperature = 0.25F;
        server.backend->defaults.sampling.top_k = 0;
        server.backend->defaults.supplied = {.temperature = true,
                                             .top_k = true};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0.25F && call.sampling.top_k == 0);
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        // Per-request zero overrides both CLI and model values, also streamed.
        body["temperature"] = 0;
        body["presence_penalty"] = 0;
        body["top_k"] = 3;
        body["stream"] = true;
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0 && call.sampling.top_k == 3);
        assert(call.sampling.presence_penalty == 0);
      }
    }
  }
  // Responses must preserve the same request-owned cache control as Chat.
  auto body = gufo::json::parse(R"({"input":"hello","max_output_tokens":1})");
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    for (const bool cache : {false, true}) {
      body["cache_prompt"] = cache;
      ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
      assert(server.backend->LastCall().chat.cache_prompt == cache);
    }
  }
  // As in llama-server, null keeps the default.
  body["cache_prompt"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_prompt"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_prompt"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 400);
    assert(server.backend->calls == calls);
  }
  body["cache_prompt"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_persist);
  for (const bool persist : {false, true}) {
    body["cache_persist"] = persist;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
    assert(server.backend->LastCall().chat.cache_persist == persist);
    assert(server.backend->LastCall().chat.cache_prompt);
  }
  body["cache_persist"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_persist"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_persist);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_persist"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    const auto rejected = server.Post("/v1/responses", body.dump());
    ExpectStatus(rejected, 400);
    assert(rejected.find("'cache_persist' must be a boolean") !=
           std::string::npos);
    assert(server.backend->calls == calls);
  }
  body["cache_persist"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_capture);
  for (const bool capture : {false, true}) {
    body["cache_capture"] = capture;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
    assert(server.backend->LastCall().chat.cache_capture == capture);
    assert(server.backend->LastCall().chat.cache_prompt);
  }
  body["cache_capture"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_capture"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_capture);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_capture"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    const auto rejected = server.Post("/v1/responses", body.dump());
    ExpectStatus(rejected, 400);
    assert(rejected.find("'cache_capture' must be a boolean") !=
           std::string::npos);
    assert(rejected.find("invalid_cache_capture") != std::string::npos);
    assert(server.backend->calls == calls);
  }
}

TEST_CASE("TestStreamingFraming") {
  RunningServer server;
  const std::string chunks = std::string("3\r\na\0b\r\n", 8) + "3\r\nend\r\n";
  for (const std::string body : {"", "fail", "reported"}) {
    const auto response = server.Post("/stream", body);
    ExpectStatus(response, 200);
    assert(response.find("Transfer-Encoding: chunked\r\n") !=
           std::string::npos);
    assert(response.substr(response.find("\r\n\r\n") + 4) ==
           chunks + (body == "fail" ? "" : "0\r\n\r\n"));
  }
  const auto thrown = server.Post("/stream-error", "");
  const auto thrown_body = thrown.substr(thrown.find("\r\n\r\n") + 4);
  assert(thrown_body == "b\r\nfirst chunk\r\n" ||
         thrown_body == "B\r\nfirst chunk\r\n");
  // Existing HTTP/1.0 clients retain close-delimited framing.
  const auto legacy = server.Send("POST /stream HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.substr(legacy.find("\r\n\r\n") + 4) ==
         std::string("a\0bend", 6));
}

TEST_CASE("TestSseHeartbeat") {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(20)});
  const auto response = server.Post("/sse-idle", "");
  ExpectStatus(response, 200);
  const auto first = response.find("data: first\n\n");
  const auto ping = response.find(": ping\n\n", first);
  const auto second_ping = response.find(": ping\n\n", ping + 1);
  const auto last = response.find("data: last\n\n", second_ping);
  assert(first != std::string::npos);
  assert(ping != std::string::npos);
  assert(second_ping != std::string::npos);
  assert(last != std::string::npos);
  assert(response.find("data: [DONE]\n\n", last) != std::string::npos);
  assert(response.ends_with("0\r\n\r\n"));

  const auto legacy = server.Send("POST /sse-idle HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.find(": ping\n\n") != std::string::npos);
  assert(legacy.ends_with("data: [DONE]\n\n"));

  RunningServer disabled({.sse_heartbeat_interval = {}});
  assert(disabled.Post("/sse-idle", "").find(": ping") == std::string::npos);
}

TEST_CASE("TestDeferredStreamHeaders") {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.server.add("POST", "/early-failure", [](const auto&, auto&) {
    return gufo::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body =
            [](const auto&) {
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              throw std::runtime_error("early generation failure");
            },
        .defer_stream_headers = true};
  });
  const auto failed = server.Post("/early-failure", "");
  ExpectStatus(failed, 500);
  assert(failed.find(": ping") == std::string::npos);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    server.backend->failure =
        8;  // Successful termination without a token callback.
    server.backend->SetOutput("");
    const auto empty = server.Post(path, body);
    ExpectStatus(empty, 200);
    assert(empty.ends_with("0\r\n\r\n"));
  }
  // Opt-in progress deliberately starts the stream before tokens exist.
  server.backend->progress = {{.total = 100, .processed = 10}};
  server.backend->failure = 4;
  const auto progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(progress, 200);
  assert(progress.find("prompt_progress") != std::string::npos);
  assert(progress.find("\"code\":\"generation_failed\"") != std::string::npos);
  server.backend->progress.clear();
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions",
                 R"({"prompt":"hello","stream":true,"return_progress":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true,"return_progress":true})"},
       std::pair{
           "/v1/responses",
           R"({"input":"hello","stream":true,"return_progress":true})"}}) {
    const auto failure = server.Post(path, body);
    ExpectStatus(failure, 200);
    assert(failure.find(std::string_view(path) == "/v1/responses"
                            ? "\"code\":\"server_error\""
                            : "\"code\":\"generation_failed\"") !=
           std::string::npos);
    assert(failure.ends_with("0\r\n\r\n"));
  }
}

TEST_CASE("TestAdmittedStreamHeaders") {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.backend->admit = true;
  const std::pair<const char*, const char*> requests[] = {
      {"/v1/completions", R"({"prompt":"hello","stream":true})"},
      {"/v1/chat/completions",
       R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
      {"/v1/responses", R"({"input":"hello","stream":true})"}};
  // Admission commits headers, so keepalives cover prefill before a token.
  server.backend->token_delay = std::chrono::milliseconds(40);
  for (const auto& [path, body] : requests) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    const auto ping = response.find(": ping\n\n");
    assert(ping != std::string::npos);
    const auto token = response.find(R"("ok")");
    assert(token != std::string::npos);
    assert(ping < token);
    assert(response.ends_with("0\r\n\r\n"));
  }
  // After admission, failures before any token are terminal SSE errors.
  for (const auto& [path, body] : requests) {
    RunningServer lost;
    lost.backend->admit = true;
    lost.backend->failure = 3;
    const auto failed = lost.Post(path, body);
    ExpectStatus(failed, 200);
    assert(failed.find(gufo::server::kDeviceLostMessage) != std::string::npos);
    assert(failed.find("data: ") != std::string::npos);
    assert(failed.ends_with("0\r\n\r\n"));
  }
}

TEST_CASE("TestSseHeartbeatShutdown") {
  // Quick completion and exceptions can request stop while the heartbeat
  // thread is entering its wait. Cleanup must not wait for this deadline:
  // Send() has a three-second socket timeout.
  RunningServer server({.sse_heartbeat_interval = std::chrono::seconds(30)});
  std::vector<std::jthread> clients;
  for (int client = 0; client < 8; ++client) {
    clients.emplace_back([&] {
      for (int request = 0; request < 16; ++request) {
        const bool fail = request % 2 != 0;
        const auto response = server.Post("/sse-finish", fail ? "fail" : "");
        ExpectStatus(response, 200);
        assert(response.find("data: first\n\n") != std::string::npos);
        assert(response.find(": ping") == std::string::npos);
        assert(response.ends_with("0\r\n\r\n") == !fail);
        assert((response.find("data: [DONE]\n\n") != std::string::npos) ==
               !fail);
      }
    });
  }
}
}  // namespace

TEST_CASE("TestRawCompletionCachePrompt") {
  RunningServer server;
  for (const auto* path : {"/v1/completions", "/completion"}) {
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    assert(!server.backend->last_cache_prompt);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_prompt);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":true})"),
                 200);
    assert(server.backend->last_cache_prompt);
    // As in llama-server, null keeps the default.
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":null})"),
                 200);
    assert(server.backend->last_cache_prompt);
    const auto before = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_prompt":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_prompt' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before);
  }
}

TEST_CASE("TestResponsesLogprobsOptions") {
  RunningServer server;
  for (const bool stream : {false, true}) {
    for (const auto* count : {"null", "0", "3", "20"}) {
      const auto response = server.Post(
          "/v1/responses",
          std::string(
              R"({"input":"hello","include":["message.output_text.logprobs"],"top_logprobs":)") +
              count + R"(,"stream":)" + (stream ? "true}" : "false}"));
      ExpectStatus(response, 200);
      const auto requested =
          std::string_view(count) == "null" ? 0 : std::stoi(count);
      assert(server.backend->LastCall().sampling.logprobs == requested);
      assert(response.find(R"("token":"ok")") != std::string::npos);
      assert(response.find(R"("logprob":-3)") != std::string::npos);
      assert(response.find(R"("bytes":[111,107])") != std::string::npos);
    }
  }
  for (const auto* options :
       {R"("top_logprobs":-1)", R"("top_logprobs":21)", R"("top_logprobs":1.5)",
        R"("top_logprobs":true)", R"("top_logprobs":"3")", R"("include":[1])",
        R"("include":"message.output_text.logprobs")", R"("logprobs":true)"}) {
    const auto before = server.backend->calls.load();
    ExpectStatus(
        server.Post("/v1/responses",
                    std::string(R"({"input":"hello",)") + options + "}"),
        400);
    assert(server.backend->calls == before);
  }
  for (const auto* options :
       {R"("include":null)", R"("include":[])", R"("top_logprobs":3)",
        R"("include":["reasoning.encrypted_content"] )"}) {
    ExpectStatus(
        server.Post("/v1/responses",
                    std::string(R"({"input":"hello",)") + options + "}"),
        200);
    assert(!server.backend->LastCall().sampling.logprobs);
  }
}

TEST_CASE("TestRawCompletionLogprobs") {
  RunningServer server;
  for (const bool stream : {false, true}) {
    for (const int count : {0, 1, 20}) {
      const auto response = server.Post(
          "/v1/completions", std::string(R"({"prompt":"hello","logprobs":)") +
                                 std::to_string(count) + R"(,"stream":)" +
                                 (stream ? "true}" : "false}"));
      ExpectStatus(response, 200);
      assert(response.find(R"("tokens":["ok"])") != std::string::npos);
      assert(response.find(R"("token_logprobs":[-3])") != std::string::npos);
      assert(response.find(R"("text_offset":[0])") != std::string::npos);
      assert(response.find(
                 count ? R"("top_logprobs":[{"ok":-3,"alternative":-0.5}])"
                       : R"("top_logprobs":[{"ok":-3}])") != std::string::npos);
    }
  }
  for (const auto* value : {"true", "false", "-1", "21", "1.5", "\"1\""}) {
    const auto before = server.backend->calls.load();
    ExpectStatus(server.Post("/v1/completions",
                             std::string(R"({"prompt":"hello","logprobs":)") +
                                 value + "}"),
                 400);
    assert(server.backend->calls == before);
  }
  ExpectStatus(
      server.Post("/v1/completions", R"({"prompt":"hello","logprobs":null})"),
      200);
}

// The applied cache_persist is echoed at the top level of every final
// response object, and of the finishing and usage stream chunks, never of a
// content delta.
TEST_CASE("TestCachePersistEcho") {
  RunningServer server;
  const auto payload = [](const std::string& response) {
    return response.find("Transfer-Encoding: chunked") != std::string::npos
               ? ChunkedBody(response)
               : response.substr(response.find("\r\n\r\n") + 4);
  };
  // The JSON of each `data:` line except [DONE], in order.
  const auto events = [&](const std::string& response) {
    std::vector<gufo::json::Value> result;
    const auto body = payload(response);
    for (std::size_t at = body.find("data: "); at != std::string::npos;
         at = body.find("data: ", at + 6)) {
      const auto end = body.find('\n', at);
      const auto data = body.substr(at + 6, end - at - 6);
      if (data != "[DONE]")
        result.push_back(gufo::json::parse(data));
    }
    return result;
  };
  const auto echoed = [](const gufo::json::Value& value) {
    const auto* field = value.find("cache_persist");
    return field != nullptr && field->is_bool()
               ? std::optional<bool>(field->as_bool())
               : std::nullopt;
  };
  const std::string chat =
      R"("model":"test","messages":[{"role":"user","content":"hello"}])";
  for (const std::optional<bool> persist :
       {std::optional<bool>(), std::optional<bool>(false),
        std::optional<bool>(true)}) {
    const bool expected = persist.value_or(true);
    const std::string field = persist ? std::string(R"(,"cache_persist":)") +
                                            (*persist ? "true" : "false")
                                      : std::string();
    const auto plain =
        server.Post("/v1/chat/completions", "{" + chat + field + "}");
    ExpectStatus(plain, 200);
    assert(echoed(gufo::json::parse(payload(plain))) == expected);

    const auto streamed = events(server.Post(
        "/v1/chat/completions",
        "{" + chat + field +
            R"(,"stream":true,"stream_options":{"include_usage":true}})"));
    assert(streamed.size() >= 3);
    for (std::size_t i = 0; i + 2 < streamed.size(); ++i)
      assert(!echoed(streamed[i]).has_value());
    assert(echoed(streamed[streamed.size() - 2]) == expected);
    assert(echoed(streamed.back()) == expected);
    assert(streamed.back().find("usage") != nullptr);

    const auto response =
        server.Post("/v1/responses", R"({"input":"hello")" + field + "}");
    ExpectStatus(response, 200);
    assert(echoed(gufo::json::parse(payload(response))) == expected);
    const auto lifecycle = events(server.Post(
        "/v1/responses", R"({"input":"hello","stream":true)" + field + "}"));
    assert(!lifecycle.empty() &&
           lifecycle.back().member_str("type") == "response.completed");
    assert(echoed(*lifecycle.back().find("response")) == expected);
    assert(!echoed(*lifecycle.front().find("response")).has_value());

    for (const auto* path : {"/v1/completions", "/completion"}) {
      const auto completion =
          server.Post(path, R"({"prompt":"hello")" + field + "}");
      ExpectStatus(completion, 200);
      assert(echoed(gufo::json::parse(payload(completion))) == expected);
    }
    const auto chunks = events(server.Post(
        "/v1/completions",
        R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":true})" +
            field + "}"));
    assert(chunks.size() >= 3);
    for (std::size_t i = 0; i + 2 < chunks.size(); ++i)
      assert(!echoed(chunks[i]).has_value());
    assert(echoed(chunks[chunks.size() - 2]) == expected);
    assert(echoed(chunks.back()) == expected);
  }
}

TEST_CASE("TestRawCompletionCachePersist") {
  RunningServer server;
  for (const auto* path : {"/v1/completions", "/completion"}) {
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":false})"), 200);
    assert(!server.backend->last_cache_persist);
    assert(server.backend->last_cache_prompt);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_persist);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":false})"), 200);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":null})"), 200);
    assert(server.backend->last_cache_persist);
    const auto before = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_persist":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_persist' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":false})"), 200);
    assert(!server.backend->last_cache_capture);
    assert(server.backend->last_cache_prompt);
    assert(server.backend->last_cache_persist);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_capture);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":false})"), 200);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":null})"), 200);
    assert(server.backend->last_cache_capture);
    const auto before_capture = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_capture":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_capture' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before_capture);
  }
}

TEST_CASE("TestRawCompletionPromptProgress") {
  RunningServer server;
  server.backend->progress = {
      {.total = 4, .cache = 1, .processed = 4, .time_ms = 2}};
  const auto response =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(response, 200);
  const auto progress = response.find(
      R"("choices":[{"text":"","index":0,"logprobs":null,"finish_reason":null}],)"
      R"("prompt_progress":{"total":4,"cache":1,"processed":4,"time_ms":2}})");
  assert(progress != std::string::npos);
  assert(progress < response.find(R"("text":"ok")"));

  const auto plain =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(plain, 200);
  assert(plain.find("prompt_progress") == std::string::npos);
  const auto null_progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":null})");
  ExpectStatus(null_progress, 200);
  assert(null_progress.find("prompt_progress") == std::string::npos);
  const auto buffered = server.Post(
      "/v1/completions", R"({"prompt":"hello","return_progress":true})");
  ExpectStatus(buffered, 200);
  assert(buffered.find("prompt_progress") == std::string::npos);
  ExpectStatus(server.Post("/v1/completions",
                           R"({"prompt":"hello","return_progress":1})"),
               400);
}
