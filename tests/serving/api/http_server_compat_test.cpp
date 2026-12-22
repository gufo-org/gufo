#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestCompatibilityRequests") {
  RunningServer server;
  server.backend->image_support = true;
  using gufo::json::parse;
  const auto response_body = [](const std::string& response) {
    ExpectStatus(response, 200);
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  struct Endpoint {
    const char *path, *body, *limit;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/completions", R"({"prompt":"hi"})", "max_tokens"},
           Endpoint{"/v1/responses", R"({"input":"hi"})", "max_output_tokens"},
           Endpoint{"/v1/messages",
                    R"({"messages":[{"role":"user","content":"hi"}]})",
                    "max_tokens"},
           Endpoint{"/completion", R"({"prompt":"hi"})", "n_predict"},
       }) {
    auto body = parse(endpoint.body);
    response_body(server.Post(endpoint.path, body.dump()));
    assert(server.backend->LastCall().max_tokens == 0);
    auto unset = body;
    for (const auto* field : {"stream", "echo", "store", "background"})
      unset[field] = nullptr;
    response_body(server.Post(endpoint.path, unset.dump()));
    assert(server.backend->LastCall().max_tokens == 0);
    server.backend->defaults.provider = gufo::sampling::PresetDefaults(
        gufo::sampling::TextModelPreset::kQwen38);
    server.backend->defaults.supplied = {};
    server.backend->reasoning.enabled = false;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto preset = server.backend->LastCall().sampling;
    assert(preset.temperature == 0.7F && preset.top_p == 0.8F &&
           preset.top_k == 20 && preset.presence_penalty == 1.5F);
    server.backend->defaults.sampling.top_k = 0;
    server.backend->defaults.supplied.top_k = true;
    body["temperature"] = 0;
    body["presence_penalty"] = 0;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto overridden = server.backend->LastCall().sampling;
    assert(overridden.temperature == 0 && overridden.top_k == 0 &&
           overridden.top_p == 0.8F && overridden.presence_penalty == 0);
    server.backend->defaults = {};
    server.backend->reasoning = {};
    body["model"] = "test";
    body[endpoint.limit] = 1;
    body["temperature"] = 0.6;
    body["top_k"] = 40;
    body["top_p"] = 0.9;
    body["seed"] = 123;
    body["repeat_penalty"] = 1.1;
    const auto output = response_body(server.Post(endpoint.path, body.dump()));
    const auto last = server.backend->LastCall();
    for (int failure : {1, 2}) {
      server.backend->failure = failure;
      const auto rejected = server.Post(endpoint.path, body.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find(failure == 1
                               ? "context_length_exceeded"
                               : "invalid_prompt") != std::string::npos);
    }
    // Messages names the sizes in Anthropic's wording, which Claude Code
    // answers by compacting; the other endpoints keep the server's message.
    server.backend->failure = 9;
    const bool messages = std::string_view(endpoint.path) == "/v1/messages";
    const auto too_long = server.Post(endpoint.path, body.dump());
    ExpectStatus(too_long, 400);
    assert(too_long.find("context_length_exceeded") != std::string::npos);
    assert(
        (too_long.find("prompt is too long: 300000 tokens > 262143 maximum") !=
         std::string::npos) == messages);
    assert((too_long.find("prompt exceeds the context") != std::string::npos) !=
           messages);
    server.backend->failure = 0;
    assert(last.client_id == "127.0.0.1");
    assert(last.max_tokens == 1 && last.sampling.temperature == 0.6F &&
           last.sampling.top_k == 40 && last.sampling.top_p == 0.9F &&
           last.sampling.seed == 123 && last.sampling.repeat_penalty == 1.1F);
    if (std::string_view(endpoint.path) == "/v1/responses") {
      assert(output.member_str("status") == "incomplete");
      assert(output.find("incomplete_details")->member_str("reason") ==
             "max_output_tokens");
      assert(output.find("usage")->contains("input_tokens_details"));
    } else if (std::string_view(endpoint.path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "max_tokens");
      // input_tokens excludes cache reads; together they cover the prompt.
      assert(output.find("usage")->member_size("input_tokens") == 2 &&
             output.find("usage")->member_size("cache_read_input_tokens") == 8);
    } else if (std::string_view(endpoint.path) == "/completion") {
      assert(output.find("stopped_length")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "length");
    }
    const int calls = server.backend->calls;
    for (const auto& [field, value] :
         {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
          std::pair{"frequency_penalty", -2.01}}) {
      auto invalid = body;
      invalid[field] = value;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto value : {"0", "-1", "1.5", "1e100", "\"1\"", "null"}) {
      auto invalid = body;
      invalid[endpoint.limit] = parse(value);
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto field :
         {"stream", "echo", "store", "background", "tools", "stop", "reasoning",
          "output_config", "logit_bias", "ignore_eos"}) {
      const std::string_view path(endpoint.path);
      const std::string_view name(field);
      if ((path == "/v1/responses" || path == "/v1/completions" ||
           path == "/v1/messages") &&
          name == "stream")
        continue;
      if (path == "/v1/completions" && name == "ignore_eos")
        continue;
      auto invalid = body;
      invalid[field] = true;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    const bool streams = std::string_view(endpoint.path) != "/completion";
    if (streams) {
      auto invalid = body;
      invalid["stream"] = "true";
      const auto rejected = server.Post(endpoint.path, invalid.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find("'stream' must be a boolean") != std::string::npos);
    }
    auto invalid = body;
    invalid["n"] = 1.4;
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    invalid = body;
    invalid["model"] = "wrong";
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 404);
    ExpectStatus(server.Post(endpoint.path, "[]"), 400);
    ExpectStatus(server.Post(endpoint.path, "{"), 400);
    assert(server.backend->calls == calls);
    if (streams) {
      // A null stream is unset, as on Chat Completions.
      auto unset = body;
      unset["stream"] = gufo::json::Value();
      const auto buffered = server.Post(endpoint.path, unset.dump());
      assert(buffered.find("text/event-stream") == std::string::npos);
      response_body(buffered);
    }
  }
  const int calls = server.backend->calls;
  ExpectStatus(server.Post("/v1/completions", R"({"prompt":["one","two"]})"),
               400);
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"assistant","content":[
                           {"type":"input_text","text":"describe"},
                           {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages",
                           R"({"messages":[{"role":"tool","content":"hi"}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages", R"({"messages":[]})"), 400);
  ExpectStatus(
      server.Post("/infill", R"({"input_prefix":"one","input_suffix":"two"})"),
      501);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"messages":[{"role":"user","content":"hi"}]})"),
               501);
  assert(server.backend->calls == calls);

  // With a backend that can count, count_tokens reports the prompt size of
  // the same parsed request Messages would generate from, without generating.
  server.backend->chat_token_count = 1234;
  const auto counted = response_body(
      server.Post("/v1/messages/count_tokens", R"({"system":"Be brief.",
      "messages":[{"role":"user","content":[
        {"type":"text","text":"what is it?"}]}],
      "tools":[{"name":"look","input_schema":{"type":"object"}}]})"));
  assert(counted.find("input_tokens") != nullptr &&
         counted.find("input_tokens")->as_double() == 1234.0);
  assert(server.backend->counted_messages == 2 &&
         server.backend->counted_tools == 1);
  assert(server.backend->calls == calls);
  for (const auto* invalid :
       {R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})",
        R"({"messages":[]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})"})
    ExpectStatus(server.Post("/v1/messages/count_tokens", invalid), 400);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"model":"other","messages":[
                             {"role":"user","content":"hi"}]})"),
               404);
  server.backend->chat_token_count.reset();

  for (const auto& [url, expected] :
       {std::pair{"data:image/gif;base64,AA==", "image/gif"},
        std::pair{"data:image/png,AA==", "base64"},
        std::pair{"data:image/png;base64,A===", "base64"}}) {
    const auto input = parse(
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":)" +
        gufo::json::Value(url).dump() +
        R"(},{"type":"input_text","text":"describe"}]}]})");
    const auto rejected = server.Post("/v1/responses", input.dump());
    ExpectStatus(rejected, 400);
    const auto parsed = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    const auto& error = *parsed.find("error");
    assert(error.member_str("code") == "invalid_request");
    assert(error.member_str("message").find(expected) != std::string::npos);
  }
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"user","content":[
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"ultra"}]}]})"),
               400);
  assert(server.backend->calls == calls);

  // Codex's view_image sends detail "high"; it is served as automatic detail.
  response_body(server.Post("/v1/responses",
                            R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"high"}]}]})"));
  assert(server.backend->LastCall().chat.messages.back().images.size() == 1);

  const auto structured =
      response_body(server.Post("/v1/responses",
                                R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}],
        "reasoning":{"effort":"none"},
        "text":{"format":{"type":"json_schema","name":"answer","strict":true,
          "schema":{"type":"object","properties":{"score":{"type":"integer","minimum":1,"maximum":5}},
          "required":["score"],"additionalProperties":false}}}})"));
  const auto request = server.backend->LastCall().chat;
  assert(request.response_format && request.reasoning.enabled == false &&
         request.messages.back().images.size() == 1 &&
         request.messages.back().images[0].offset == 8);

  // Only detail "low" reaches the backend as a resolution bound.
  response_body(server.Post("/v1/responses",
                            R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"low"}]}]})"));
  assert(server.backend->LastCall().chat.messages.back().images[0].detail ==
         gufo::tokenization::ChatMessage::ImageDetail::kLow);

  const auto response = response_body(server.Post(
      "/v1/responses",
      R"({"instructions":"Be concise.","input":[{"role":"user","content":[
          {"type":"input_text","text":"hi"}]}],"max_output_tokens":2,"store":false})"));
  assert(response.member_str("status") == "completed");
  const auto messages = server.backend->LastCall().chat.messages;
  assert(messages.size() == 2);
  assert(messages[0].role == gufo::tokenization::ChatRole::kSystem &&
         messages[0].content == "Be concise." && messages[1].content == "hi");
  for (const auto limit : {1, 2}) {
    const auto streaming = server.Post(
        "/v1/responses",
        std::string(R"({"input":"hi","stream":true,"max_output_tokens":)") +
            std::to_string(limit) + "}");
    ExpectStatus(streaming, 200);
    assert(streaming.find("text/event-stream") != std::string::npos);
    assert(streaming.find("event: response.created") != std::string::npos);
    assert(streaming.find("event: response.output_text.delta") !=
           std::string::npos);
    assert(streaming.find(limit == 1 ? "event: response.incomplete"
                                     : "event: response.completed") !=
           std::string::npos);
  }
  server.backend->failure = 6;
  const auto failed_stream =
      server.Post("/v1/responses", R"({"input":"hi","stream":true})");
  ExpectStatus(failed_stream, 200);  // Fake backend fails after headers.
  assert(failed_stream.find("event: response.failed") != std::string::npos);
  assert(failed_stream.find("event: response.completed") == std::string::npos);
  const auto failed_data = failed_stream.find(
      "data: ", failed_stream.find("event: response.failed"));
  assert(failed_data != std::string::npos);
  const auto failed_event = gufo::json::parse(
      std::string_view(failed_stream)
          .substr(failed_data + 6,
                  failed_stream.find("\n\n", failed_data) - failed_data - 6));
  assert(failed_event.find("response")->find("error")->member_str("code") ==
         "server_error");
  assert(failed_stream.ends_with("0\r\n\r\n"));
  server.backend->failure = 0;
  const auto continued = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}]},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]},
        {"role":"user","content":"Next question"}]})"));
  assert(continued.member_str("status") == "completed");
  const auto replay_messages = server.backend->LastCall().chat.messages;
  assert(replay_messages.size() == 3 &&
         replay_messages[1].thought == "Thoughts" &&
         replay_messages[1].content == "Answer");

  // Codex replays reasoning items with the null content and encrypted_content
  // fields it serialized from the response; only non-null payload is rejected.
  const auto null_replay = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}],
         "content":null,"encrypted_content":null},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]}]})"));
  assert(null_replay.member_str("status") == "completed");
  const auto null_replay_messages = server.backend->LastCall().chat.messages;
  assert(null_replay_messages.size() == 2 &&
         null_replay_messages[1].thought == "Thoughts" &&
         null_replay_messages[1].content == "Answer");
  const auto opaque_replay =
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"question"},
        {"type":"reasoning","id":"rs_1",
         "summary":[],"encrypted_content":"gAAAA"}]})");
  ExpectStatus(opaque_replay, 400);

  // Codex re-sends developer items mid-conversation. They stay in place, so
  // the prompt before them is unchanged and reusable.
  const auto in_place =
      response_body(server.Post("/v1/responses",
                                R"({"instructions":"Base rules.","input":[
        {"role":"user","content":"first"},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"noted","annotations":[]}]},
        {"type":"message","role":"developer","content":[
          {"type":"input_text","text":"Compacted state"}]},
        {"role":"user","content":"second"}]})"));
  assert(in_place.member_str("status") == "completed");
  const auto in_place_messages = server.backend->LastCall().chat.messages;
  assert(in_place_messages.size() == 5 &&
         in_place_messages[0].role == gufo::tokenization::ChatRole::kSystem &&
         in_place_messages[0].content == "Base rules." &&
         in_place_messages[1].content == "first" &&
         in_place_messages[2].content == "noted" &&
         in_place_messages[3].role ==
             gufo::tokenization::ChatRole::kDeveloper &&
         in_place_messages[3].content == "Compacted state" &&
         in_place_messages[4].content == "second");

  // A developer item inside a replayed reasoning/function_call group waits
  // for the group to end instead of splitting the assistant turn.
  const auto replay_items = gufo::json::parse(R"([
      {"role":"user","content":"Check state."},
      {"type":"reasoning","summary":[
        {"type":"summary_text","text":"I will inspect."}]},
      {"type":"function_call","call_id":"call_1","name":"lookup",
       "arguments":"{\"key\":\"state\"}"},
      {"type":"function_call_output","call_id":"call_1","output":"OK"}])");
  const auto developer =
      gufo::json::parse(R"({"role":"developer","content":"Follow policy."})");
  for (const std::size_t position : {2U, 3U}) {
    auto input = gufo::json::Value::array();
    for (std::size_t i = 0; i < replay_items.size(); ++i) {
      if (i == position)
        input.push_back(developer);
      input.push_back(replay_items.items()[i]);
    }
    auto body = gufo::json::Value::object();
    body["input"] = std::move(input);
    const auto replay =
        response_body(server.Post("/v1/responses", body.dump()));
    assert(replay.member_str("status") == "completed");
    const auto grouped = server.backend->LastCall().chat.messages;
    assert(grouped.size() == 4);
    assert(grouped[0].role == gufo::tokenization::ChatRole::kUser &&
           grouped[1].role == gufo::tokenization::ChatRole::kAssistant &&
           grouped[1].content.empty() &&
           grouped[1].thought == "I will inspect." &&
           grouped[1].tool_calls.size() == 1 &&
           grouped[1].tool_calls[0].id == "call_1" &&
           grouped[2].role == gufo::tokenization::ChatRole::kDeveloper &&
           grouped[2].content == "Follow policy." &&
           grouped[3].role == gufo::tokenization::ChatRole::kTool &&
           grouped[3].tool_call_id == "call_1" && grouped[3].content == "OK");
  }

  // The Responses API carries request-only fields with no native effect here
  // (hosted tool types, include, reasoning.summary, text.verbosity). Accept
  // them and keep every executable function tool, flattening the client-side
  // namespace grouping. Codex is one such client.
  const auto hosted = response_body(server.Post(
      "/v1/responses",
      R"({"model":"test","instructions":"You are a coding agent.","input":[
          {"type":"message","role":"developer","content":[
            {"type":"input_text","text":"AGENTS instructions"}]},
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"say hi"}]}],
        "reasoning":{"effort":"medium","summary":"auto"},
        "text":{"verbosity":"low"},
        "tool_choice":"auto","parallel_tool_calls":true,
        "store":false,"stream":false,
        "include":["reasoning.encrypted_content"],
        "prompt_cache_key":"cache-1","client_metadata":{"thread_id":"t-1"},
        "tools":[
          {"type":"function","name":"exec_command","strict":false,
           "parameters":{"type":"object",
             "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
          {"type":"namespace","name":"multi_agent_v1","tools":[
            {"type":"function","name":"close_agent","strict":false,
             "parameters":{"type":"object","properties":{}}}]},
          {"type":"web_search","external_web_access":false}]})"));
  assert(hosted.member_str("status") == "completed");
  const auto hosted_call = server.backend->LastCall();
  assert(hosted_call.chat.tools.size() == 2 &&
         hosted_call.chat.tools[0].name == "exec_command" &&
         hosted_call.chat.tools[1].name == "close_agent");
  assert(hosted_call.chat.reasoning.enabled == true &&
         hosted_call.chat.reasoning.effort == gufo::ReasoningEffort::kMedium);
  assert(hosted_call.chat.messages.size() == 3 &&
         hosted_call.chat.messages[0].role ==
             gufo::tokenization::ChatRole::kSystem &&
         hosted_call.chat.messages[0].content == "You are a coding agent." &&
         hosted_call.chat.messages[2].content == "say hi");

  // Responses replays function calls and their outputs between turns under the
  // same call_id; the adapter folds them back into the prompt.
  const auto tool_replay = response_body(server.Post("/v1/responses",
                                                     R"({"input":[
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"list files"}]},
          {"type":"function_call","id":"fc_1","call_id":"call_1",
           "name":"exec_command","arguments":"{\"cmd\":\"ls\"}",
           "status":"completed"},
          {"type":"function_call_output","call_id":"call_1","output":"file.txt"},
          {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"Here are the files.",
             "annotations":[]}]}]})"));
  assert(tool_replay.member_str("status") == "completed");
  const auto tool_messages = server.backend->LastCall().chat.messages;
  assert(tool_messages.size() == 4);
  assert(tool_messages[1].role == gufo::tokenization::ChatRole::kAssistant &&
         tool_messages[1].tool_calls.size() == 1 &&
         tool_messages[1].tool_calls[0].id == "call_1" &&
         tool_messages[1].tool_calls[0].name == "exec_command");
  assert(tool_messages[2].content == "file.txt" &&
         tool_messages[3].content == "Here are the files.");

  // The include leniency is Responses-only: endpoints that run the shared
  // compatibility validator (Messages) still reject it.
  ExpectStatus(
      server.Post(
          "/v1/messages",
          R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2,
                      "include":["x"]})"),
      400);

  const auto anthropic = response_body(
      server.Post("/v1/messages",
                  R"({"system":[{"type":"text","text":"Be concise."}],
          "messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],
          "max_tokens":2})"));
  assert(anthropic.member_str("stop_reason") == "end_turn");
  assert(server.backend->LastCall().chat.messages[0].content == "Be concise.");

  // Messages reports reasoning in its own block and restores replayed blocks
  // as the assistant thought.
  server.backend->SetOutput("<think>plan</think>answer");
  const auto thinking = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","budget_tokens":1024}})"));
  const auto blocks = thinking.find("content")->items();
  assert(blocks.size() == 2 && blocks[0].member_str("type") == "thinking" &&
         blocks[0].member_str("thinking") == "plan" &&
         blocks[0].contains("signature") &&
         blocks[1].member_str("type") == "text" &&
         blocks[1].member_str("text") == "answer");
  assert(server.backend->LastCall().chat.reasoning.enabled == true);
  // budget_tokens caps the reasoning that the sampler allows (#266).
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{1024});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"},
      {"role":"assistant","content":[
        {"type":"thinking","thinking":"plan","signature":""},
        {"type":"text","text":"answer"}]},
      {"role":"user","content":"next"}],
    "thinking":{"type":"disabled"}})"));
  const auto replayed = server.backend->LastCall().chat;
  assert(replayed.reasoning.enabled == false &&
         !replayed.reasoning.budget_tokens);

  // --reasoning-budget is a server default for Chat, Responses and Messages;
  // Messages budget_tokens overrides it per request.
  server.backend->reasoning.budget_tokens = 50;
  response_body(server.Post("/v1/responses", R"({"input":"hi"})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}]})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"enabled","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{8});
  // As in llama.cpp, adaptive thinking takes no budget_tokens.
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"adaptive","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  // llama.cpp's thinking_budget_tokens sets it on Chat and Responses; -1
  // keeps the server default and 0 ends reasoning at once.
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":0})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{0});
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":-1})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/responses",
                            R"({"input":"hi","thinking_budget_tokens":12})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{12});
  for (const auto* invalid : {"-2", "1.5", "\"8\""}) {
    const auto rejected = server.Post(
        "/v1/chat/completions", std::string(R"({"model":"test","messages":[
        {"role":"user","content":"hi"}],"thinking_budget_tokens":)") +
                                    invalid + "}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking_budget_tokens") != std::string::npos);
  }
  for (const auto* path : {"/v1/chat/completions", "/v1/responses"}) {
    const auto input = gufo::json::parse(
        std::string_view(path) == "/v1/responses"
            ? R"({"input":"hi"})"
            : R"({"model":"test","messages":[{"role":"user","content":"hi"}]})");
    for (const auto* field :
         {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
      for (const auto* value : {"-1", "0", "16", "2147483647"}) {
        auto body = input;
        body[field] = gufo::json::parse(value);
        response_body(server.Post(path, body.dump()));
        const auto expected =
            std::string_view(value) == "-1"
                ? std::size_t{50}
                : static_cast<std::size_t>(body[field].as_double());
        assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
               expected);
      }
      for (const auto* invalid : {"-2", "1.5", "\"8\"", "2147483648", "1e30"}) {
        auto body = input;
        body[field] = gufo::json::parse(invalid);
        const auto rejected = server.Post(path, body.dump());
        ExpectStatus(rejected, 400);
        assert(rejected.find(field) != std::string::npos);
      }
    }
    auto body = input;
    body["reasoning_budget_tokens"] = 4;
    body["thinking_budget_tokens"] = 16;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{4});
    body["reasoning_budget_tokens"] = -1;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{50});
    body["reasoning_budget_tokens"] = gufo::json::Value{};
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{16});
  }
  for (const auto* invalid : {"2147483648", "18446744073709551616", "1e30"}) {
    const auto rejected =
        server.Post("/v1/messages",
                    std::string(R"({"messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"enabled","budget_tokens":)") +
                        invalid + "}}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking.budget_tokens") != std::string::npos);
  }
  server.backend->reasoning.budget_tokens.reset();
  assert(replayed.messages.size() == 3 &&
         replayed.messages[1].thought == "plan" &&
         replayed.messages[1].content == "answer");

  // An explicit content phase preserves requested literal reasoning tags.
  // The default automatic phase above still recognizes reasoning blocks.
  server.backend->initial_output_state_override =
      FakeBackend::InitialOutputState::kContent;
  const std::string literal_thinking = "<think>literal example</think>";
  server.backend->SetOutput(literal_thinking);
  const auto literal = response_body(
      server.Post("/v1/messages", R"({"messages":[{"role":"user","content":
        "Copy this XML exactly: <think>literal example</think>"}],
        "thinking":{"type":"disabled"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  const auto literal_blocks = literal.find("content")->items();
  assert(literal_blocks.size() == 1 &&
         literal_blocks[0].member_str("type") == "text" &&
         literal_blocks[0].member_str("text") == literal_thinking &&
         "disabled thinking preserves literal tags as one text block");
  server.backend->initial_output_state_override.reset();

  server.backend->SetOutput("answer");
  const auto plain = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(plain.find("content")->items().size() == 1 &&
         plain.find("content")->items()[0].member_str("text") == "answer");
  for (const auto* invalid :
       {R"({"messages":[{"role":"user","content":[
           {"type":"thinking","thinking":"plan"}]}]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"enabled","budget_tokens":0}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"adaptive","display":"full"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"adaptive"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"minimal"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":"high"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"format":{"type":"json_schema"}}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "reasoning_effort":"high"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "chat_template_kwargs":{"enable_thinking":true}})"})
    ExpectStatus(server.Post("/v1/messages", invalid), 400);

  // The reasoning fields Claude Code sends on every request. Adaptive keeps
  // the server's thinking default and the reasoning is still returned.
  server.backend->SetOutput("<think>plan</think>answer");
  for (const bool server_thinking : {false, true}) {
    server.backend->reasoning.enabled = server_thinking;
    server.backend->reasoning.effort = gufo::ReasoningEffort::kLow;
    const auto adaptive = response_body(
        server.Post("/v1/messages", R"({"max_tokens":256,"stream":false,
            "thinking":{"type":"adaptive","display":"omitted"},
            "output_config":{"effort":"xhigh"},
            "messages":[{"role":"user","content":"hi"}]})"));
    if (server_thinking)
      assert(adaptive.find("content")->items()[0].member_str("thinking") ==
             "plan");
    const auto reasoning = server.backend->LastCall().chat.reasoning;
    assert(reasoning.enabled == server_thinking);
    assert(reasoning.effort == gufo::ReasoningEffort::kXHigh);
  }
  server.backend->reasoning = {};
  const auto updates = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","display":"updates"}})"));
  assert(updates.find("content")->items()[0].member_str("thinking") == "plan");
  // Effort never enables thinking.
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"disabled"},"output_config":{"effort":"low"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  assert(server.backend->LastCall().chat.reasoning.effort ==
         gufo::ReasoningEffort::kLow);

  // Messages tools map onto the Chat tool path: declarations, tool_choice,
  // tool_use output and replayed tool_use/tool_result history.
  const std::string weather_tool = R"([{"name":"get_weather",
      "description":"Get weather","input_schema":{"type":"object",
      "properties":{"city":{"type":"string"}},"required":["city"]}}])";
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto called = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":64,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(called.member_str("stop_reason") == "tool_use");
  const auto call_blocks = called.find("content")->items();
  assert(call_blocks.size() == 1 &&
         call_blocks[0].member_str("type") == "tool_use" &&
         !call_blocks[0].member_str("id").empty() &&
         call_blocks[0].member_str("name") == "get_weather" &&
         call_blocks[0].find("input")->member_str("city") == "Rome");
  const auto declared = server.backend->LastCall().chat;
  assert(declared.tools.size() == 1 &&
         declared.tools[0].name == "get_weather" &&
         declared.tools[0].description == "Get weather" &&
         declared.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kRequired &&
         declared.constrained_tools);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"tool","name":"get_weather"},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.forced_tool_name == "get_weather" &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kAuto &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"none"},"tools":)" +
                                weather_tool + "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kNone &&
         !server.backend->LastCall().chat.constrained_tools);

  server.backend->SetOutput("It is sunny.");
  const auto answered = response_body(server.Post("/v1/messages", R"({
      "tools":)" + weather_tool + R"(,"messages":[
        {"role":"user","content":"weather in Rome?"},
        {"role":"assistant","content":[
          {"type":"thinking","thinking":"look it up","signature":""},
          {"type":"text","text":"Checking."},
          {"type":"tool_use","id":"toolu_1","name":"get_weather",
           "input":{"city":"Rome"}}]},
        {"role":"user","content":[
          {"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"},
          {"type":"tool_result","tool_use_id":"toolu_2","is_error":true,
           "content":[{"type":"text","text":"timeout"}]},
          {"type":"text","text":"thanks"}]}]})"));
  assert(answered.member_str("stop_reason") == "end_turn" &&
         answered.find("content")->items()[0].member_str("text") ==
             "It is sunny.");
  const auto history = server.backend->LastCall().chat.messages;
  assert(history.size() == 5);
  assert(history[1].role == gufo::tokenization::ChatRole::kAssistant &&
         history[1].thought == "look it up" &&
         history[1].content == "Checking." &&
         history[1].tool_calls.size() == 1 &&
         history[1].tool_calls[0].id == "toolu_1" &&
         history[1].tool_calls[0].name == "get_weather" &&
         history[1].tool_calls[0].arguments.size() == 1 &&
         history[1].tool_calls[0].arguments[0].name == "city" &&
         history[1].tool_calls[0].arguments[0].value == "Rome");
  assert(history[2].role == gufo::tokenization::ChatRole::kTool &&
         history[2].tool_call_id == "toolu_1" && history[2].content == "sunny");
  assert(history[3].role == gufo::tokenization::ChatRole::kTool &&
         history[3].tool_call_id == "toolu_2" &&
         history[3].content == "timeout");
  assert(history[4].role == gufo::tokenization::ChatRole::kUser &&
         history[4].content == "thanks");

  const auto calls_before = server.backend->calls.load();
  for (const auto& invalid : std::vector<std::string>{
           R"({"messages":[{"role":"user","content":"hi"}],"tools":{}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"type":"web_search_20250305","name":"web_search"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"name":"f"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"any"}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":"auto","tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"auto","disable_parallel_tool_use":1},
               "tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "id":"toolu_1","name":"f","input":"{}"}]}]})",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "name":"f","input":{}}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "content":"x"}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "tool_use_id":"toolu_1","content":[{"type":"image"}]}]}]})",
       })
    ExpectStatus(server.Post("/v1/messages", invalid), 400);
  assert(server.backend->calls == calls_before);
  // Image blocks in a user turn and in a tool result reach the backend as
  // images at their place in the text, from a base64 source.
  server.backend->SetOutput("seen");
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":[
        {"type":"text","text":"look: "},
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.role == gufo::tokenization::ChatRole::kUser &&
           sent.content == "look: what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 6 &&
           *sent.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}));
  }
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":"read it"},
      {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1",
        "name":"read","input":{}}]},
      {"role":"user","content":[
        {"type":"tool_result","tool_use_id":"toolu_1","content":[
          {"type":"text","text":"swatch.png"},
          {"type":"image","source":{"type":"base64","media_type":"image/jpeg",
            "data":"BAUG"}}]},
        {"type":"text","text":"which color?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages;
    assert(sent.size() == 4 &&
           sent[2].role == gufo::tokenization::ChatRole::kTool &&
           sent[2].tool_call_id == "toolu_1" &&
           sent[2].content == "swatch.png" && sent[2].images.size() == 1 &&
           sent[2].images[0].offset == 10 &&
           *sent[2].images[0].bytes == std::vector<std::uint8_t>({4, 5, 6}) &&
           sent[3].role == gufo::tokenization::ChatRole::kUser &&
           sent[3].images.empty() && sent[3].content == "which color?");
  }
  // The streamed path takes the same parsed turn.
  const auto streamed_image = server.Post("/v1/messages", R"({"stream":true,
      "max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})");
  ExpectStatus(streamed_image, 200);
  assert(streamed_image.find("event: message_start\n") != std::string::npos);
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.content == "what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 0);
  }
  // Unsupported spellings stay errors that name the problem.
  const auto calls_before_images = server.backend->calls.load();
  for (const auto& [body, expected] :
       {std::pair<std::string, std::string>{
            R"({"messages":[{"role":"user","content":[{"type":"image",
                 "source":{"type":"base64","media_type":"image/gif",
                 "data":"AA=="}}]}]})",
            "image/gif"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"url","url":"file:///tmp/x.png"}}]}]})",
         "HTTPS"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"file","file_id":"f"}}]}]})",
         "base64 or url source"},
        {R"({"messages":[{"role":"assistant","content":[{"type":"image",
              "source":{"type":"base64","media_type":"image/png",
              "data":"AQID"}}]}]})",
         "'messages' must contain"}}) {
    const auto rejected = server.Post("/v1/messages", body);
    ExpectStatus(rejected, 400);
    const auto error = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    assert(error.find("error")->member_str("message").find(expected) !=
           std::string::npos);
  }
  assert(server.backend->calls == calls_before_images);
  // A turn cut by max_tokens reports the cut, as Chat finish_reason does,
  // even when a complete call precedes it.
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto truncated = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":1,"tool_choice":{"type":"auto"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(truncated.member_str("stop_reason") == "max_tokens");
  // Without declared tools, call markup stays visible text as before.
  server.backend->SetOutput("<tool_call>leak");
  const auto undeclared = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(undeclared.member_str("stop_reason") == "end_turn" &&
         undeclared.find("content")->items().size() == 1 &&
         undeclared.find("content")->items()[0].member_str("text") ==
             "<tool_call>leak");

  // Streamed Messages use Anthropic SSE events over the same filters.
  const auto sse_events = [](const std::string& wire) {
    std::vector<gufo::json::Value> events;
    for (auto data = wire.find("data: "); data != std::string::npos;
         data = wire.find("data: ", data + 6)) {
      const auto end = wire.find("\n\n", data);
      events.push_back(gufo::json::parse(
          std::string_view(wire).substr(data + 6, end - data - 6)));
    }
    return events;
  };
  server.backend->SetOutput("<think>plan</think>answer");
  const auto streamed_text =
      server.Post("/v1/messages", R"({"stream":true,"max_tokens":64,
          "thinking":{"type":"enabled","budget_tokens":1024},
          "messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(streamed_text, 200);
  assert(streamed_text.find("text/event-stream") != std::string::npos &&
         streamed_text.find("event: message_start\n") != std::string::npos);
  std::vector<std::string> types;
  std::string thought, answer;
  const auto text_events = sse_events(streamed_text);
  for (const auto& event : text_events) {
    types.push_back(event.member_str("type"));
    if (const auto* delta = event.find("delta");
        delta && delta->member_str("type") == "thinking_delta")
      thought += delta->member_str("thinking");
    else if (delta && delta->member_str("type") == "text_delta")
      answer += delta->member_str("text");
  }
  assert(thought == "plan" && answer == "answer");
  // Thinking blocks keep the trimmed reasoning Messages reported before
  // streaming, buffered and streamed alike.
  server.backend->SetOutput("<think>\nplan\n\nmore\n</think>\n\nanswer");
  for (const bool stream : {false, true}) {
    const auto framed =
        server.Post("/v1/messages",
                    std::string(R"({"max_tokens":64,"stream":)") +
                        (stream ? "true" : "false") +
                        R"(,"thinking":{"type":"enabled","budget_tokens":1024},
            "messages":[{"role":"user","content":"hi"}]})");
    ExpectStatus(framed, 200);
    std::string framed_thought;
    if (stream) {
      for (const auto& event : sse_events(framed))
        if (const auto* delta = event.find("delta");
            delta && delta->member_str("type") == "thinking_delta")
          framed_thought += delta->member_str("thinking");
    } else {
      framed_thought =
          response_body(framed).find("content")->items()[0].member_str(
              "thinking");
    }
    assert(framed_thought == "plan\n\nmore");
  }
  assert(types.front() == "message_start" && types.back() == "message_stop");
  assert(text_events[1].find("content_block")->member_str("type") ==
             "thinking" &&
         text_events[1].member_size("index") == 0);
  const auto& text_done = text_events[text_events.size() - 2];
  assert(text_done.member_str("type") == "message_delta" &&
         text_done.find("delta")->member_str("stop_reason") == "end_turn" &&
         text_done.find("usage")->member_size("input_tokens") == 2 &&
         text_done.find("usage")->member_size("cache_read_input_tokens") == 8);
  assert(std::ranges::count(types, "content_block_start") == 2 &&
         std::ranges::count(types, "content_block_stop") == 2);

  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto streamed_tool = server.Post(
      "/v1/messages", R"({"stream":true,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}");
  ExpectStatus(streamed_tool, 200);
  assert(streamed_tool.find("<tool_call>") == std::string::npos);
  bool tool_started = false;
  std::string partial_json, stop_reason;
  for (const auto& event : sse_events(streamed_tool)) {
    if (const auto* block = event.find("content_block"))
      tool_started |= block->member_str("type") == "tool_use" &&
                      block->member_str("name") == "get_weather";
    if (const auto* delta = event.find("delta")) {
      if (delta->member_str("type") == "input_json_delta")
        partial_json += delta->member_str("partial_json");
      if (event.member_str("type") == "message_delta")
        stop_reason = delta->member_str("stop_reason");
    }
  }
  assert(tool_started && stop_reason == "tool_use" &&
         gufo::json::parse(partial_json).member_str("city") == "Rome");

  server.backend->failure = 6;
  const auto failed_messages = server.Post(
      "/v1/messages",
      R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(failed_messages, 200);  // Fake backend fails after headers.
  const auto failed_events = sse_events(failed_messages);
  assert(failed_events.back().member_str("type") == "error" &&
         failed_events.back().find("error")->member_str("type") ==
             "api_error" &&
         failed_messages.find("event: message_stop") == std::string::npos);
  server.backend->failure = 0;
  server.backend->SetOutput("ok");
}

TEST_CASE("TestModelInputModalities") {
  RunningServer server;
  // Keep the same model ID: capability follows the loaded backend, not its
  // name.
  for (const bool images : {false, true, false}) {
    server.backend->image_support = images;
    const auto response = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    const auto listing =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(listing.member_str("object") == "list");
    const auto& models = listing.find("data")->items();
    assert(models.size() == 1);
    const auto& model = models[0];
    assert(model.member_str("id") == "test");
    assert(model.member_str("owned_by") == "gufo");
    assert(model.member_size("context_length") == 65536);
    const auto* architecture = model.find("architecture");
    assert(architecture != nullptr);
    const auto* modalities = architecture->find("input_modalities");
    assert(modalities != nullptr);
    assert(modalities->dump() ==
           (images ? R"(["text","image"])" : R"(["text"])"));
  }
}

TEST_CASE("TestServedModelNames") {
  RunningServer server;
  using gufo::json::parse;
  const auto body_of = [](const std::string& response) {
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  const auto listed = [&] {
    std::vector<std::string> ids;
    const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(models, 200);
    const auto listing = body_of(models);
    for (const auto& model : listing.find("data")->items()) {
      assert(model.member_size("context_length") == 65536);
      ids.push_back(model.member_str("id"));
    }
    return ids;
  };
  struct Endpoint {
    const char *path, *fields;
    bool echoes = true;
  };
  const Endpoint endpoints[] = {
      {"/v1/chat/completions",
       R"("messages":[{"role":"user","content":"hi"}])"},
      {"/v1/completions", R"("prompt":"hi")"},
      {"/v1/responses", R"("input":"hi")"},
      {"/v1/messages", R"("messages":[{"role":"user","content":"hi"}])"},
      {"/v1/messages/count_tokens",
       R"("messages":[{"role":"user","content":"hi"}])", false},
      {"/apply-template", R"("messages":[{"role":"user","content":"hi"}])",
       false},
      {"/completion", R"("prompt":"hi")", false},
  };
  server.backend->chat_token_count = 1;
  server.backend->rendered_prompt = "p";
  const auto post = [&](const Endpoint& endpoint, const std::string& model) {
    return server.Post(endpoint.path, R"({"model":")" + model + R"(",)" +
                                          endpoint.fields + "}");
  };
  // One name serves as before: it alone is listed and accepted.
  assert(listed() == std::vector<std::string>{"test"});
  for (const auto& endpoint : endpoints) {
    const auto response = post(endpoint, "test");
    ExpectStatus(response, 200);
    assert(!endpoint.echoes || body_of(response).member_str("model") == "test");
    const auto unknown = post(endpoint, "additional");
    ExpectStatus(unknown, 404);
    assert(unknown.find("model_not_found") != std::string::npos);
  }

  server.backend->names = {"test", "additional", "books"};
  assert(listed() == server.backend->names);
  for (const auto& endpoint : endpoints) {
    for (const auto& model : server.backend->names) {
      const auto response = post(endpoint, model);
      ExpectStatus(response, 200);
      assert(!endpoint.echoes ||
             body_of(response).member_str("model") == model);
    }
    const auto unknown = post(endpoint, "other");
    ExpectStatus(unknown, 404);
    assert(unknown.find("model_not_found") != std::string::npos);
    // A missing or empty name selects the primary name, as in llama-server.
    for (const auto& response :
         {post(endpoint, ""),
          server.Post(endpoint.path,
                      "{" + std::string(endpoint.fields) + "}")}) {
      ExpectStatus(response, 200);
      assert(!endpoint.echoes ||
             body_of(response).member_str("model") == "test");
    }
  }
  // Streamed events carry the additional name the request selected.
  const auto streamed = server.Post(
      "/v1/responses", R"({"model":"books","input":"hi","stream":true})");
  ExpectStatus(streamed, 200);
  assert(streamed.find("text/event-stream") != std::string::npos &&
         streamed.find(R"("model":"books")") != std::string::npos &&
         streamed.find(R"("model":"test")") == std::string::npos);
  // Without a model field the primary name answers.
  assert(body_of(server.Post("/v1/responses", R"({"input":"hi"})"))
             .member_str("model") == "test");
  server.backend->names = {"test"};
  server.backend->chat_token_count.reset();
  server.backend->rendered_prompt.reset();
}

TEST_CASE("TestRawCompletionStreaming") {
  RunningServer server;
  using gufo::json::parse;
  const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
  ExpectStatus(models, 200);
  const auto listing = parse(models.substr(models.find("\r\n\r\n") + 4));
  assert(listing.find("data")->items()[0].member_size("context_length") ==
         65536);

  const auto response = server.Post(
      "/v1/completions",
      R"({"prompt":"hello","max_tokens":256,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true})");
  ExpectStatus(response, 200);
  assert(response.find("text/event-stream") != std::string::npos);
  std::vector<gufo::json::Value> events;
  std::size_t offset = 0;
  while ((offset = response.find("data: ", offset)) != std::string::npos) {
    const auto begin = offset + 6;
    const auto end = response.find("\n\n", begin);
    assert(end != std::string::npos);
    const auto data = std::string_view(response).substr(begin, end - begin);
    if (data != "[DONE]")
      events.push_back(parse(data));
    offset = end + 2;
  }
  assert(events.size() == 3);
  const auto& content = events[0];
  assert(content.member_str("object") == "text_completion");
  assert(content.find("choices")->items().size() == 1);
  assert(content.find("choices")->items()[0].member_str("text") == "ok");
  assert(content.find("choices")->items()[0].find("finish_reason")->is_null());
  assert(content.find("usage") == nullptr);
  const auto& terminal = events[1];
  assert(terminal.find("choices")->items().size() == 1);
  assert(terminal.find("choices")->items()[0].member_str("text").empty());
  assert(terminal.find("choices")->items()[0].member_str("finish_reason") ==
         "stop");
  assert(terminal.find("usage") == nullptr);
  const auto* timings = terminal.find("timings");
  assert(timings != nullptr);
  assert(timings->member_size("prompt_n") == 2);
  assert(timings->member_double("prompt_ms") == 4);
  assert(timings->member_size("predicted_n") == 1);
  assert(timings->member_size("cache_n") == 8);
  const auto& usage = events[2];
  assert(usage.find("choices")->items().empty());
  assert(usage.find("usage")->member_size("completion_tokens") == 1);
  assert(usage.find("usage")->member_size("cached_tokens") == 8);
  assert(response.find("data: [DONE]\n\n") != std::string::npos);
  assert(server.backend->last_ignore_eos);
  assert(server.backend->LastCall().max_tokens == 256);

  const auto without_usage =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(without_usage, 200);
  assert(without_usage.find("\"timings\":") != std::string::npos);
  assert(without_usage.find("\"usage\":") == std::string::npos);

  for (const int failure : {1, 5, 6}) {
    server.backend->failure = failure;
    const std::string message =
        failure == 5 ? "generation failed" : "context exceeded";
    for (
        const auto& [path, body] : {
            std::pair{
                "/v1/completions",
                R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":true}})"},
            std::pair{
                "/v1/chat/completions",
                R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
            std::pair{"/v1/responses", R"({"input":"hello","stream":true})"},
        }) {
      const auto failed = server.Post(path, body);
      ExpectStatus(failed, failure == 6 ? 200 : 500);
      assert(failed.find("\"message\":\"" + message + "\"") !=
             std::string::npos);
      if (failure != 6) {
        assert(failed.find("Content-Type: application/json") !=
               std::string::npos);
        assert(failed.find("data: ") == std::string::npos);
        assert(failed.find("\"code\":\"server_exception\"") !=
               std::string::npos);
        continue;
      }
      const bool responses = std::string_view(path) == "/v1/responses";
      assert(failed.find(responses ? "\"code\":\"server_error\""
                                   : "\"code\":\"generation_failed\"") !=
             std::string::npos);
      assert(failed.find(responses ? "event: response.failed"
                                   : "data: [DONE]\n\n") != std::string::npos);
      assert(failed.find("event: response.completed") == std::string::npos);
      assert(failed.ends_with("0\r\n\r\n"));
    }
  }
  server.backend->failure = 0;

  for (
      const auto* body : {
          R"({"prompt":"hello","stream_options":{"include_usage":true}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":"true"}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"other":true}})",
          R"({"prompt":"hello","ignore_eos":1})",
          R"({"prompt":"hello","stream":true,"text":{"format":{"type":"json_object"}}})",
          R"({"prompt":"hello","stream":true,"reasoning":{"effort":"none"}})",
      })
    ExpectStatus(server.Post("/v1/completions", body), 400);

  // Raw Completions owns the fixed-length contract; every other text endpoint
  // rejects the field instead of silently generating a shorter run.
  ExpectStatus(
      server.Post(
          "/v1/chat/completions",
          R"({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"ignore_eos":true})"),
      400);
}

// A generic failure keeps its cause in the server log, not only in the
// client's response, whether it happens before or after streaming starts.
TEST_CASE("TestGenerationFailureLogsCause") {
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    RunningServer server;
    for (const int failure : {1, 6}) {
      server.backend->failure = failure;
      for (const auto* path :
           {"/v1/completions", "/v1/chat/completions", "/v1/responses"}) {
        const std::string body =
            std::string_view(path) == "/v1/chat/completions"
                ? R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"
            : std::string_view(path) == "/v1/responses"
                ? R"({"input":"hello","stream":true})"
                : R"({"prompt":"hello","stream":true})";
        ExpectStatus(server.Post(path, body), failure == 6 ? 200 : 500);
      }
    }
  }
  std::clog.rdbuf(previous_sink);
  const std::string log = output.str();
  const auto count = [&log](std::string_view needle) {
    std::size_t found = 0;
    for (auto at = log.find(needle); at != std::string::npos;
         at = log.find(needle, at + 1))
      ++found;
    return found;
  };
  // Before streaming, the HTTP handler logs the cause with the request ID.
  assert(count("event=server_exception reason=context exceeded") == 3);
  // After streaming starts, each endpoint logs it once beside its stable code.
  assert(count("[ERROR] [chat] context exceeded") == 3);
}

TEST_CASE("TestPromptMemoryRefusalDetails") {
  RunningServer server;
  server.backend->reject_memory = true;
  for (const bool stream : {false, true}) {
    for (const auto* path : {"/v1/completions", "/v1/chat/completions",
                             "/v1/responses", "/v1/messages"}) {
      auto request = gufo::json::parse(R"({"model":"test"})");
      const std::string_view endpoint(path);
      if (endpoint == "/v1/completions") {
        request["prompt"] = "hello";
        request["max_tokens"] = 8;
      } else if (endpoint == "/v1/responses") {
        request["input"] = "hello";
        request["max_output_tokens"] = 8;
      } else {
        request["messages"] =
            gufo::json::parse(R"([{"role":"user","content":"hi"}])");
        request[endpoint == "/v1/messages" ? "max_tokens"
                                           : "max_completion_tokens"] = 8;
      }
      request["stream"] = stream;
      const auto response = server.Post(path, request.dump());
      ExpectStatus(response, 503);
      assert(response.find("Retry-After: 1") != std::string::npos);
      const auto body =
          gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
      const auto* error = body.find("error");
      assert(error && error->member_str("code") == "insufficient_memory" &&
             error->member_size("required_bytes") == 4096 &&
             error->member_size("remaining_bytes") == 512);
      const auto* usage = body.find("usage");
      const auto* details = usage ? usage->find("gufo") : nullptr;
      assert(details && details->member_size("required_bytes") == 4096 &&
             details->member_size("remaining_bytes") == 512);
    }
  }
}

TEST_CASE("TestDeviceLoss") {
  std::atomic<int> hook_calls{0};
  RunningServer server({.on_device_lost = [&] { ++hook_calls; }});
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";

  // A failure while the device still accepts work keeps the existing contract.
  server.backend->failure = 4;
  const auto failed = server.Post("/v1/completions", R"({"prompt":"hello"})");
  ExpectStatus(failed, 500);
  assert(failed.find("\"code\":\"server_exception\"") != std::string::npos);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /ready HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 0);

  // A stream has committed its status; the terminal event names the loss.
  server.backend->failure = 7;
  const auto stream =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(stream, 200);
  assert(stream.find("\"code\":\"device_lost\"") != std::string::npos);
  assert(stream.find(gufo::server::kDeviceLostMessage) != std::string::npos);
  assert(hook_calls == 1);

  server.backend->failure = 0;
  for (const std::string path : {"/", "/health", "/v1/health", "/healthz",
                                 "/ready", "/v1/ready", "/readyz"}) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 503);
    assert(response.find("\"status\":\"device_lost\"") != std::string::npos);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
  }
  const int calls = server.backend->calls;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/chat/completions", chat},
        {"/v1/completions", R"({"prompt":"hello","stream":true})"},
        {"/v1/embeddings", R"({"input":"hello"})"}}) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(server.backend->calls == calls);
  // Routes that never reach the device keep answering.
  ExpectStatus(server.Send("GET /v1/models HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /metrics HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 1);

  // Before a response starts, the failing request itself gets the 503.
  std::atomic<int> first_hook_calls{0};
  RunningServer first({.on_device_lost = [&] { ++first_hook_calls; }});
  first.backend->failure = 3;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/completions",
                                            R"({"prompt":"hello"})"},
        {"/v1/chat/completions", chat}}) {
    const auto response = first.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find(gufo::server::kDeviceLostMessage) !=
           std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(first.backend->calls == 1);
  assert(first_hook_calls == 1);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    RunningServer early;
    early.backend->failure = 3;
    const auto response = early.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("data: ") == std::string::npos);
  }
}

TEST_CASE("TestDeviceLossWhileWriterBlocked") {
  std::atomic<int> hook_calls{0};
  std::binary_semaphore hook_called{0};
  std::binary_semaphore writing{0};
  std::atomic<bool> write_finished{false};
  RunningServer server({.sse_heartbeat_interval = std::chrono::milliseconds(0),
                        .on_device_lost = [&] {
                          ++hook_calls;
                          hook_called.release();
                        }});
  server.server.add("POST", "/blocked", [&](const auto&, auto&) {
    return gufo::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body = [&](const auto& write) {
          const std::string chunk(8 * 1024 * 1024, 'x');
          writing.release();
          (void)write(chunk);
          write_finished = true;
        }};
  });
  const net::Socket fd = server.Connect();
  const int receive_buffer = 1024;
  assert(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF,
                      reinterpret_cast<const char*>(&receive_buffer),
                      sizeof(receive_buffer)) == 0);
  const std::string request = "POST /blocked HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  assert(writing.try_acquire_for(std::chrono::seconds(2)));
  // The peer never drains the response. No health request or completed write
  // is available to trigger shutdown; the listener must observe the loss.
  server.backend->lost = true;
  assert(hook_called.try_acquire_for(std::chrono::seconds(2)));
  assert(hook_calls == 1 && !write_finished);
  net::ShutdownSocket(fd, net::ShutdownHow::kReadWrite);
  net::CloseSocket(fd);
}

TEST_CASE("TestInvalidBindSettings") {
  for (const int port : {-1, 65536}) {
    HttpServer server("127.0.0.1", port, nullptr);
    std::string error;
    assert(!server.start(&error));
    assert(!error.empty());
  }
  HttpServer invalid("bad.address", 0, nullptr);
  std::string error;
  assert(!invalid.start(&error));
  assert(!error.empty());
}

TEST_CASE("TestListenAddresses") {
  using gufo::server::IsListenAddress;
  for (const char* host : {"127.0.0.1", "0.0.0.0", "::", "::1", "fe80::1%lo"})
    assert(IsListenAddress(host));
  for (const char* host : {"", "localhost", "127.1", "[::1]", "bad.address"})
    assert(!IsListenAddress(host));
  if (!HasIpv6Loopback()) {
    std::cout << "IPv6 loopback unavailable; skipping IPv6 listener checks.\n";
    return;
  }
  const auto peer = [](RunningServer& server, const std::string& address) {
    const auto response =
        server.Send("GET /peer HTTP/1.1\r\n\r\n", false, address);
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  {
    RunningServer loopback({}, false, "::1");
    assert(peer(loopback, "::1") == "::1");
  }
  // `::` is dual-stack, and an IPv4 peer keeps its IPv4 client ID.
  RunningServer dual({}, false, "::");
  assert(peer(dual, "::1") == "::1");
  assert(peer(dual, "127.0.0.1") == "127.0.0.1");
}

// A loopback peer is a local reverse proxy: the client is the rightmost
// address in X-Forwarded-For that is not loopback. The decoder's unit tests
// in src/protocol/http_server cover remote peers and malformed entries.
TEST_CASE("TestForwardedClient") {
  RunningServer server;
  const auto peer = [&](const std::string& headers) {
    const auto response =
        server.Send("GET /peer HTTP/1.1\r\n" + headers + "\r\n");
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  assert(peer("") == "127.0.0.1");
  assert(peer("X-Forwarded-For: 198.51.100.1\r\n") == "198.51.100.1");
  assert(peer("X-Forwarded-For: 1.2.3.4, 198.51.100.1, 127.0.0.1\r\n") ==
         "198.51.100.1");
  assert(peer("X-Forwarded-For: 198.51.100.1\r\n"
              "X-Forwarded-For: ::1\r\n") == "198.51.100.1");
  assert(peer("X-Forwarded-For: 198.51.100.1, unknown\r\n") == "127.0.0.1");

  // The scheduler's client is the forwarded one.
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";
  ExpectStatus(server.Send("POST /v1/chat/completions HTTP/1.1\r\n"
                           "Content-Type: application/json\r\n"
                           "X-Forwarded-For: 198.51.100.1\r\n"
                           "Content-Length: " +
                           std::to_string(chat.size()) + "\r\n\r\n" + chat),
               200);
  assert(server.backend->LastCall().client_id == "198.51.100.1");

  if (HasIpv6Loopback()) {
    RunningServer ipv6({}, false, "::1");
    const auto response =
        ipv6.Send("GET /peer HTTP/1.1\r\nX-Forwarded-For: 2001:db8::1\r\n\r\n",
                  false, "::1");
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == "2001:db8::1");
  }
}

}  // namespace
