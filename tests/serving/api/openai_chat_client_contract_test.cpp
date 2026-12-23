// The Chat Completions wire contract strict OpenAI-compatible clients rely on:
// the response members they require, the request members they send, the
// rerank probe and the structured-output schema subset. The shapes follow
// what AFFiNE's llm_adapter 0.4.2 sends and parses.
#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

using gufo::json::Value;

std::vector<Value> Frames(const gufo::server::HttpResponse& response,
                          std::string* wire) {
  std::vector<Value> frames;
  response.streaming_body([&](std::string_view chunk) {
    wire->append(chunk);
    if (chunk != "data: [DONE]\n\n")
      frames.push_back(gufo::json::parse(chunk.substr(6)));
    return true;
  });
  return frames;
}

TEST_CASE("TestResponseCarriesTheMembersStrictClientsRequire") {
  FakeBackend backend;
  backend.pieces = {"hel", "lo"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "stream":false,
        "max_completion_tokens":16
      })"),
                                                       backend);
  Expect(response.status == 200, "request is accepted");
  Expect(backend.last_max_tokens == 16,
         "max_completion_tokens reaches the backend as the token limit");
  const auto body = gufo::json::parse(response.body);
  Expect(body.find("id") && body.find("id")->is_string() &&
             body.member_str("id").starts_with("chatcmpl-"),
         "a string id");
  Expect(body.member_str("model") == "test-model", "the served model name");
  Expect(body.member_str("object") == "chat.completion", "the object type");
  const auto* choices = body.find("choices");
  Expect(choices && choices->is_array() && choices->items().size() == 1,
         "exactly one choice");
  const auto& choice = choices->items()[0];
  const auto* message = choice.find("message");
  Expect(message && message->member_str("role") == "assistant" &&
             message->member_str("content") == "hello",
         "choices[0].message holds the assistant text");
  Expect(choice.member_str("finish_reason") == "stop", "the finish reason");
  const auto* usage = body.find("usage");
  Expect(usage && usage->find("prompt_tokens")->as_double() == 7 &&
             usage->find("completion_tokens")->as_double() == 2 &&
             usage->find("total_tokens")->as_double() == 9,
         "usage counts prompt, completion and total tokens");
}

TEST_CASE("TestStreamEndsWithUsageChunkThenDone") {
  FakeBackend backend;
  backend.pieces = {"hel", "lo"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "stream":true,
        "stream_options":{"include_usage":true},
        "max_completion_tokens":16
      })"),
                                                       backend);
  Expect(response.status == 200 && response.streaming_body,
         "a stream is returned");
  std::string wire;
  const auto frames = Frames(response, &wire);
  Expect(wire.ends_with("data: [DONE]\n\n"), "the stream ends with [DONE]");
  Expect(frames.size() >= 3, "content, finish and usage frames");
  std::string content;
  for (const auto& frame : frames) {
    Expect(frame.member_str("object") == "chat.completion.chunk",
           "every frame is a chat.completion.chunk");
    Expect(frame.member_str("id") == frames[0].member_str("id") &&
               frame.member_str("id").starts_with("chatcmpl-"),
           "every frame carries the same id");
    Expect(frame.member_str("model") == "test-model",
           "every frame names the model");
    for (const auto& choice : frame.find("choices")->items())
      if (const auto* delta = choice.find("delta"))
        content += delta->member_str("content");
  }
  Expect(content == "hello", "deltas concatenate to the answer");
  const auto& usage_frame = frames.back();
  Expect(usage_frame.find("choices")->is_array() &&
             usage_frame.find("choices")->items().empty() &&
             usage_frame.find("usage") &&
             usage_frame.find("usage")->find("total_tokens")->as_double() == 9,
         "the last frame has empty choices and the usage");
  const auto& finish_frame = frames[frames.size() - 2];
  Expect(finish_frame.find("choices")->items()[0].member_str(
             "finish_reason") == "stop" &&
             !finish_frame.contains("usage"),
         "the frame before it carries the finish reason and no usage");
}

TEST_CASE("TestRequestMembersTheAdapterSendsAreAccepted") {
  // The members encode_openai_request and messages_from_core write for
  // chat completions: a null tool description, an assistant call with the
  // extra "thought" member, tool results with "is_error", "include", a
  // "reasoning" object, and a strict response_format named structured_output.
  FakeBackend backend;
  backend.pieces = {"{\"result\":\"ok\"}"};
  const auto base = gufo::json::parse(R"({
    "model":"test-model",
    "messages":[
      {"role":"system","content":"You are helpful."},
      {"role":"user","content":[{"type":"text","text":"read it"}]},
      {"role":"assistant","tool_calls":[{"id":"call_1","type":"function",
        "function":{"name":"doc_read","arguments":"{\"docId\":\"a1\"}"},
        "thought":"need context"}]},
      {"role":"tool","tool_call_id":"call_1","content":"{\"title\":\"A\"}",
        "is_error":false}
    ],
    "stream":false,
    "max_completion_tokens":256,
    "temperature":0.3,
    "tools":[{"type":"function","function":{"name":"doc_read",
      "description":null,
      "parameters":{"type":"object","properties":{"docId":{"type":"string"}}}}}],
    "tool_choice":"auto",
    "include":["reasoning"],
    "response_format":{"type":"json_schema","json_schema":{
      "name":"structured_output","strict":true,"schema":{"type":"object",
      "properties":{"result":{"type":"string"}},"required":["result"],
      "additionalProperties":false}}}
  })");
  for (const auto* reasoning :
       {R"({})", R"({"reasoning_effort":"low"})",
        R"({"reasoning":{"effort":"medium"}})"}) {
    auto body = base;
    for (const auto& [key, value] : gufo::json::parse(reasoning).members())
      body[key] = value;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "the adapter's request is accepted");
    Expect(backend.last_max_tokens == 256 &&
               backend.last_temperature == 0.3F &&
               backend.last_request.messages.size() == 4 &&
               backend.last_request.tools.size() == 1 &&
               backend.last_request.response_format,
           "limits, messages, tools and the schema reach the backend");
  }
}

TEST_CASE("TestRerankProbeReturnsTopLogprobsOfTheFirstToken") {
  FakeBackend backend;
  backend.pieces = {"Yes"};
  gufo::server::DecodedLogprobs first;
  first.entries = {{0, "Yes", -0.1}, {1, "No", -2.3}};
  backend.logprob_pieces.push_back(first);
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"system","content":"yes or no"},
                    {"role":"user","content":"<Query>: q"}],
        "stream":false,
        "temperature":0.0,
        "logprobs":true,
        "top_logprobs":5,
        "max_tokens":16
      })"),
                                                       backend);
  Expect(response.status == 200, "the rerank probe is accepted");
  Expect(backend.last_sampling.logprobs == 5U &&
             backend.last_max_tokens == 16 && backend.last_temperature == 0.0F,
         "logprobs, top_logprobs, temperature 0 and limit reach the backend");
  const auto body = gufo::json::parse(response.body);
  Expect(body.member_str("model") == "test-model", "the model is named");
  const auto* logprobs = body.find("choices")->items()[0].find("logprobs");
  Expect(logprobs && logprobs->find("content")->items().size() == 1,
         "one content entry per generated token");
  const auto& top = logprobs->find("content")
                        ->items()[0]
                        .find("top_logprobs")
                        ->items();
  Expect(top.size() == 2 && top[0].member_str("token") == "Yes" &&
             top[0].find("logprob")->as_double() == -0.1 &&
             top[1].member_str("token") == "No",
         "content[0].top_logprobs lists token and logprob");
}

TEST_CASE("TestStructuredOutputSchemaSubsetForStrictObjectSchemas") {
  FakeBackend backend;
  backend.pieces = {"{}"};
  const auto request = [&](const char* schema) {
    return gufo::server::HandleOpenAiChat(
        Request(std::string(R"({"model":"test-model","messages":[{"role":"user","content":"go"}],
          "response_format":{"type":"json_schema","json_schema":{
          "name":"structured_output","strict":true,"schema":)") +
                schema + "}}}"),
        backend);
  };
  // A single string result, as AFFiNE's mind map and slides outline use.
  auto response = request(
      R"({"type":"object","properties":{"result":{"type":"string","minLength":1}},
          "required":["result"],"additionalProperties":false})");
  Expect(response.status == 200 && backend.last_request.response_format &&
             Accepts(*backend.last_request.response_format,
                     R"({"result":"x"})"),
         "a strict single-string object schema is accepted");
  // Nullable members as zod-to-json-schema writes them, with descriptions.
  response = request(
      R"({"type":"object","properties":{
            "title":{"type":"string","description":"meeting title"},
            "durationMinutes":{"type":"number"},
            "attendees":{"type":"array","items":{"type":"string"}},
            "actionItems":{"type":"array","items":{"type":"object","properties":{
              "description":{"type":"string"},
              "owner":{"type":["string","null"]},
              "deadline":{"type":["string","null"]}},
              "required":["description","owner","deadline"],
              "additionalProperties":false}}},
          "required":["title","durationMinutes","attendees","actionItems"],
          "additionalProperties":false})");
  Expect(response.status == 200 && backend.last_request.response_format &&
             Accepts(*backend.last_request.response_format,
                     R"({"title":"t","durationMinutes":1.5,"attendees":["a"],)"
                     R"("actionItems":[{"description":"d","owner":null,)"
                     R"("deadline":"2026-01-01"}]})"),
         "nullable members and nested objects are accepted");
  // The same schema written with the dialect declaration and no extras is
  // covered by TestStructuredResponseFormat (#1057).
  const auto calls = backend.chat_calls.load();
  for (const auto* rejected :
       {// The root must be an object: an array of segments is refused.
        R"({"type":"array","items":{"type":"object","properties":{"t":{"type":"string"}},
            "required":["t"],"additionalProperties":false}})",
        // Strict schemas list every property as required.
        R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},
            "required":["a"],"additionalProperties":false})"}) {
    response = request(rejected);
    Expect(response.status == 400 &&
               response.body.find("invalid_response_format") !=
                   std::string::npos &&
               backend.chat_calls == calls,
           "schemas outside the documented subset fail before generation");
  }
}

}  // namespace
