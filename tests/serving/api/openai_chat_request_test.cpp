#include "tests/serving/api/openai_chat_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestWrongModelIsRejected") {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"wrong-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                       backend);

  Expect(response.status == 404, "Unknown model is rejected");
  Expect(response.body.find("model_not_found") != std::string::npos,
         "Unknown model returns a stable error code");
  Expect(backend.chat_calls.load() == 0,
         "Rejected request never reaches the backend");
}

TEST_CASE("TestServedModelNamesAreEchoed") {
  FakeBackend backend;
  backend.names = {"test-model", "additional"};
  backend.pieces = {"ok"};
  for (const std::string model : {"test-model", "additional"}) {
    for (const bool stream : {false, true}) {
      auto response = gufo::server::HandleOpenAiChat(
          Request(
              R"({"model":")" + model +
              R"(","messages":[{"role":"user","content":"hello"}],"stream":)" +
              (stream ? "true}" : "false}")),
          backend);
      Expect(response.status == 200, "Every served model name is accepted");
      std::string body = response.body;
      if (stream)
        response.streaming_body([&](std::string_view chunk) {
          body.append(chunk);
          return true;
        });
      Expect(body.find(R"("model":")" + model + R"(")") != std::string::npos,
             "The response names the model the request selected");
    }
  }
  backend.names = {"test-model"};
  const auto response = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"additional","messages":[{"role":"user","content":"hi"}]})"),
      backend);
  Expect(response.status == 404 &&
             response.body.find("model_not_found") != std::string::npos,
         "A single served name accepts nothing else");
}

TEST_CASE("TestClientIdentityReachesBackend") {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* header : {"pi-agent-2", "contains spaces", "rotated"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})",
        {{"X-Client-ID", header}});
    request.client_id = "192.0.2.7";
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 200 &&
               backend.last_request.client_id == request.client_id,
           "untrusted headers cannot change the transport identity");
  }
}

TEST_CASE("TestStreamingOverloadIsRejectedBeforeHeaders") {
  FakeBackend backend;
  backend.reject_on_start = gufo::server::TextGenerationErrorCode::kQueueFull;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "stream":true
      })"),
                                                       backend);

  Expect(response.status == 429,
         "streaming overload is rejected synchronously");
  Expect(!response.streaming_body,
         "overloaded stream does not commit successful SSE headers");
  Expect(response.body.find("queue_full") != std::string::npos,
         "overload response carries a stable retry code");
  bool retry_after = false;
  for (const auto& [name, value] : response.headers) {
    retry_after = retry_after || (name == "Retry-After" && value == "1");
  }
  Expect(retry_after, "retryable overload advertises Retry-After");
}

TEST_CASE("TestInsufficientMemoryExplainsThePromptBudget") {
  FakeBackend backend;
  backend.reject_on_start =
      gufo::server::TextGenerationErrorCode::kInsufficientMemory;
  backend.reject_required_bytes = 4096;
  backend.reject_remaining_bytes = 512;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                       backend);

  Expect(response.status == 503, "an unaffordable prompt is refused with 503");
  const auto body = gufo::json::parse(response.body);
  const auto* error = body.find("error");
  Expect(error != nullptr &&
             error->member_str("code") == "insufficient_memory" &&
             error->member_size("required_bytes") == 4096 &&
             error->member_size("remaining_bytes") == 512,
         "the error body names the budget shortfall");
  const auto* usage = body.find("usage");
  const auto* gufo = usage != nullptr ? usage->find("gufo") : nullptr;
  Expect(gufo != nullptr && gufo->member_str("code") == "insufficient_memory" &&
             gufo->member_size("required_bytes") == 4096 &&
             gufo->member_size("remaining_bytes") == 512,
         "usage.gufo repeats the machine-readable reason");
}

TEST_CASE("TestImagePartsRetainOrderAndIdentity") {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "stop":["END"],
    "messages":[{"role":"user","content":[
      {"type":"text","text":"left"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"auto"}},
      {"type":"text","text":"right"},
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BAUG"}}
    ]}]
  })"),
                                                       backend);
  Expect(response.status == 200, "image content parts reach the backend");
  Expect(backend.last_request.stop_sequences == std::vector<std::string>{"END"},
         "image requests preserve explicit stop sequences");
  const auto& message = backend.last_request.messages.front();
  Expect(message.content == "leftright" && message.images.size() == 2,
         "images do not become text placeholders before model preparation");
  Expect(message.images[0].offset == 4 && message.images[1].offset == 9,
         "image placement relative to text is preserved");
  Expect(*message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}) &&
             *message.images[1].bytes == std::vector<std::uint8_t>({4, 5, 6}),
         "each image retains its own decoded transport bytes");
  for (
      const auto* body :
      {R"({"messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"ultra"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":1}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///tmp/image.png"}}]}]})"}) {
    Expect(gufo::server::HandleOpenAiChat(Request(body), backend).status == 400,
           "unsupported image role, policy and URL are rejected");
  }
  // Codex sends "high" from view_image. Only low changes the resolution.
  using Detail = gufo::tokenization::ChatMessage::ImageDetail;
  for (const std::string detail : {"auto", "low", "high", "original"}) {
    const auto accepted = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":")" +
            detail + R"("}}]}]})"),
        backend);
    const auto& images = backend.last_request.messages.front().images;
    Expect(accepted.status == 200 && images.size() == 1 &&
               images[0].detail ==
                   (detail == "low" ? Detail::kLow : Detail::kAuto),
           "standard image detail values are accepted, and only low bounds "
           "the resolution");
  }
}

TEST_CASE("TestTextOnlyBackendRefusesImagesBeforeReading") {
  FakeBackend backend;
  backend.image_support = false;
  // An unresolvable HTTPS host would fail differently if it were fetched, and
  // a data URL would fail differently if it were decoded.
  for (const auto* url : {"https://image-fetch-must-not-happen.invalid/x.png",
                          "data:image/png;base64,!!!not-base64!!!"}) {
    const auto body =
        std::string(R"({"model":"test-model","messages":[{"role":"user",)"
                    R"("content":[{"type":"image_url","image_url":{"url":")") +
        url + R"("}}]}]})";
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 400 &&
               response.body.find("does not support image input") !=
                   std::string::npos,
           "a text-only model refuses images before reading them");
  }
}

TEST_CASE("TestImageCountAndByteBudget") {
  const auto message = gufo::json::parse(R"({"role":"user","content":[
    {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]})");
  for (const unsigned count : {17u, 257u}) {
    for (const bool split : {false, true}) {
      FakeBackend backend;
      auto body = gufo::json::Value::object();
      body["model"] = "test-model";
      body["messages"] = gufo::json::Value::array();
      if (split) {
        for (unsigned i = 0; i < count; ++i)
          body["messages"].push_back(message);
      } else {
        auto combined = message;
        for (unsigned i = 1; i < count; ++i)
          combined["content"].push_back(message.find("content")->items()[0]);
        body["messages"].push_back(std::move(combined));
      }
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::size_t observed = 0;
      for (const auto& parsed : backend.last_request.messages)
        observed += parsed.images.size();
      Expect(response.status == 200 && observed == count,
             "all image parts reach the model within the byte budget");
    }
  }
  const auto response_message = gufo::json::parse(R"({
    "role":"user","content":[{"type":"input_image",
    "image_url":"data:image/png;base64,AQID"}]})");
  gufo::core::ImageReadBudget budget;
  budget.remaining_bytes = 17 * 3;
  std::string error;
  for (unsigned i = 0; i < 17; ++i) {
    gufo::tokenization::ChatMessage parsed;
    Expect(gufo::server::ParseOpenAiResponseMessage(response_message, &parsed,
                                                    budget, &error) &&
               parsed.images.size() == 1,
           "Responses accepts more than sixteen images across messages");
  }
  gufo::tokenization::ChatMessage parsed;
  Expect(!gufo::server::ParseOpenAiResponseMessage(response_message, &parsed,
                                                   budget, &error) &&
             error.find("byte") != std::string::npos,
         "aggregate byte protection still covers every message");
}

TEST_CASE("TestRequestImageBudget") {
  Expect(gufo::server::RequestImageBudgetBytes(std::size_t{8} << 20) ==
                 gufo::core::kMaxEncodedImageBytes &&
             gufo::server::RequestImageBudgetBytes(std::size_t{128} << 20) ==
                 std::size_t{96} << 20,
         "requests read 3/4 of the body limit as images, at least 20 MiB");
  const std::string body =
      R"({"model":"test-model","messages":[{"role":"user","content":[)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,BAUG"}}]}]})";
  for (const std::size_t budget : {5U, 6U}) {
    FakeBackend backend;
    auto request = Request(body);
    request.image_budget_bytes = budget;
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(budget == 6 ? response.status == 200
                       : response.status == 400 &&
                             response.body.find("image byte budget") !=
                                 std::string::npos,
           "a request's images share its image byte budget");
  }
}

TEST_CASE("TestToolImagesRetainOrderAndIdentity") {
  using gufo::json::parse;
  using gufo::tokenization::ChatRole;
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"tool","tool_call_id":"call_picture","content":[
      {"type":"text","text":"left "},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},
      {"type":"text","text":" right"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,BAUG"}}
    ]}]
  })"),
                                                       backend);
  Expect(response.status == 200, "Chat tool images reach the backend");
  const auto& chat = backend.last_request.messages.front();
  Expect(chat.role == ChatRole::kTool && chat.tool_call_id == "call_picture" &&
             chat.content == "left  right" && chat.images.size() == 2 &&
             chat.images[0].offset == 5 && chat.images[1].offset == 11,
         "Chat images stay attached to the tool result at their text offsets");
  {
    using Detail = gufo::tokenization::ChatMessage::ImageDetail;
    const auto detailed = gufo::server::HandleOpenAiChat(Request(R"({
      "model":"test-model",
      "messages":[{"role":"tool","tool_call_id":"call_picture","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"low"}}
      ]}]
    })"),
                                                         backend);
    Expect(detailed.status == 200 &&
               backend.last_request.messages.front().images.size() == 1 &&
               backend.last_request.messages.front().images[0].detail ==
                   Detail::kLow,
           "tool images carry their requested detail");
    auto item =
        parse(R"({"type":"function_call_output","call_id":"call_picture",
      "output":[{"type":"input_image","detail":"low",
                 "image_url":"data:image/png;base64,AQID"}]})");
    gufo::core::ImageReadBudget budget;
    gufo::tokenization::ChatMessage message;
    std::string error;
    Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                    &error) &&
               message.images.size() == 1 &&
               message.images[0].detail == Detail::kLow,
           "Responses input_image.detail reaches the image part: " + error);
  }

  for (const auto* kind : {"function_call_output", "custom_tool_call_output"}) {
    for (const bool text : {false, true}) {
      auto item = parse(R"({"call_id":"call_picture","output":[
        {"type":"input_image","image_url":"data:image/png;base64,AQID"}
      ]})");
      item["type"] = kind;
      if (text)
        item["output"] = parse(R"([
          {"type":"input_text","text":"left "},
          {"type":"input_image","image_url":"data:image/png;base64,AQID"},
          {"type":"input_text","text":" right"}
        ])");
      gufo::core::ImageReadBudget budget;
      budget.remaining_bytes = 3;
      gufo::tokenization::ChatMessage message;
      std::string error;
      Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                      &error),
             "Responses accepts image-bearing tool outputs: " + error);
      Expect(
          message.role == ChatRole::kTool &&
              message.tool_call_id == "call_picture" &&
              message.content == (text ? "left  right" : "") &&
              message.images.size() == 1 &&
              message.images[0].offset == (text ? 5 : 0) &&
              *message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}),
          "Responses retains call association, image bytes and order");
      gufo::tokenization::ChatMessage overflow;
      Expect(!gufo::server::ParseOpenAiResponseMessage(item, &overflow, budget,
                                                       &error),
             "tool output images consume the shared request byte budget");
    }
    auto literal = parse(R"({"call_id":"literal",
      "output":"data:image/png;base64,AQID"})");
    literal["type"] = kind;
    gufo::core::ImageReadBudget budget;
    budget.remaining_bytes = 0;
    gufo::tokenization::ChatMessage message;
    std::string error;
    Expect(gufo::server::ParseOpenAiResponseMessage(literal, &message, budget,
                                                    &error) &&
               message.images.empty() &&
               message.content == "data:image/png;base64,AQID",
           "string tool output stays literal text even when it spells an image "
           "URL");
  }
  for (const auto* role : {"assistant", "system", "developer"}) {
    auto message = parse(R"({"content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}
    ]})");
    message["role"] = role;
    auto body = gufo::json::Value::object();
    body["model"] = "test-model";
    body["messages"] = gufo::json::Value::array();
    body["messages"].push_back(std::move(message));
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
            400,
        "images remain rejected on non-observation roles");
  }
  for (const auto* image :
       {R"({"url":17})",
        R"({"url":"data:image/png;base64,AQID","detail":"ultra"})",
        R"({"url":"file:///tmp/image.png"})",
        R"({"url":"data:image/png;base64,A==="})"}) {
    auto part = parse(R"({"type":"image_url"})");
    part["image_url"] = parse(image);
    auto message = parse(R"({"role":"tool","content":[]})");
    message["content"].push_back(std::move(part));
    auto body = parse(R"({"messages":[]})");
    body["model"] = "test-model";
    body["messages"].push_back(std::move(message));
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
            400,
        "tool images preserve URL, encoding and resolution validation");
  }
}

TEST_CASE("TestStopSequencesAndDefaultFields") {
  using gufo::json::Value;
  const auto base = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
  for (const auto& [field, value, message] :
       {std::tuple{"model", "5", "'model' must be a string"},
        std::tuple{"reasoning_effort", "\"bogus\"",
                   "reasoning_effort must be none, minimal"}}) {
    auto invalid = base;
    invalid[field] = gufo::json::parse(value);
    FakeBackend backend;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(response.status == 400 &&
               response.body.find(message) != std::string::npos,
           "validation errors describe the accepted values");
  }
  for (const auto* stop : {"null", "[]", "\"END\"", "[\"END\",\"終\"]"}) {
    auto body = base;
    body["stop"] = gufo::json::parse(stop);
    FakeBackend backend;
    backend.pieces = {"hello"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "supported stop forms are accepted");
    const auto& expected = body["stop"];
    const std::size_t count = expected.is_null()     ? 0
                              : expected.is_string() ? 1
                                                     : expected.items().size();
    Expect(backend.last_request.stop_sequences.size() == count,
           "stop sequences reach the backend");
    if (count)
      Expect(backend.last_request.stop_sequences.front() == "END",
             "stop string bytes are preserved");
  }
  for (const bool stream : {false, true}) {
    for (const auto* stop :
         {"true", "123", "{}", "\"\"", "[\"\"]", "[\"END\",null]",
          "[\"1\",\"2\",\"3\",\"4\",\"5\"]"}) {
      auto body = base;
      body["stream"] = stream;
      body["stop"] = gufo::json::parse(stop);
      FakeBackend backend;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 400 && backend.chat_calls == 0 &&
                 !response.streaming_body,
             "invalid stops fail before generation or streaming headers");
    }
  }
  auto body = base;
  body["stop"] = std::string(4097, 's');
  FakeBackend backend;
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             400,
         "oversized stop sequences are bounded");
  backend.defaults.max_tokens = 37;
  backend.defaults.sampling.temperature = 0.7F;
  backend.defaults.sampling.top_p = 0.9F;
  backend.defaults.sampling.seed = 123;
  backend.defaults.sampling.frequency_penalty = 0.5F;
  backend.defaults.sampling.presence_penalty = 0.3F;
  body = base;
  for (const auto* field :
       {"tools", "tool_choice", "stream", "stream_options", "n", "max_tokens",
        "max_completion_tokens", "logprobs", "top_logprobs", "response_format",
        "modalities", "audio", "temperature", "top_p", "seed", "logit_bias",
        "frequency_penalty", "presence_penalty", "reasoning_effort"})
    body[field] = Value();
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "nullable API defaults do not enable unsupported features");
  Expect(backend.last_max_tokens == backend.defaults.max_tokens,
         "null token limits retain the configured default");
  Expect(backend.last_sampling.temperature ==
                 backend.defaults.sampling.temperature &&
             backend.last_sampling.top_p == backend.defaults.sampling.top_p &&
             backend.last_sampling.seed == backend.defaults.sampling.seed &&
             backend.last_sampling.frequency_penalty ==
                 backend.defaults.sampling.frequency_penalty &&
             backend.last_sampling.presence_penalty ==
                 backend.defaults.sampling.presence_penalty,
         "null sampling fields retain server defaults");
  for (const std::string field : {"max_tokens", "max_completion_tokens"}) {
    auto invalid = base;
    invalid[field] = 0;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(
        response.status == 400 &&
            response.body.find("'" + field + "' must be a positive integer") !=
                std::string::npos,
        "an invalid token limit names the field that carried it");
  }
  body["logprobs"] = false;
  body["logit_bias"] = Value::object();
  body["response_format"] = gufo::json::parse(R"({"type":"text"})");
  body["modalities"] = gufo::json::parse(R"(["text"])");
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "explicit text-only and disabled logprobs defaults work");
  for (const auto* request :
       {R"({"logprobs":1})", R"({"top_logprobs":3})",
        R"({"modalities":["text","audio"]})", R"({"audio":{}})",
        R"({"response_format":{"type":"text","unexpected":true}})"}) {
    auto invalid = base;
    const auto fields = gufo::json::parse(request);
    for (const auto& [key, value] : fields.members())
      invalid[key] = value;
    const auto before = backend.chat_calls.load();
    Expect(gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == before,
           "actual unsupported feature requests remain explicit errors");
  }
}

TEST_CASE("TestStructuredResponseFormat") {
  FakeBackend backend;
  backend.reasoning_defaults_value.enabled = true;
  auto body = gufo::json::parse(
      R"({"model":"test-model", "messages":[{"role":"user","content":"Return a value"}]})");
  for (
      const char* format :
      {R"({"type":"json_object"})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})",
       // The Vercel AI SDK always declares the dialect (#1057).
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"ok":{"type":"boolean","default":false}},"required":["ok"],"additionalProperties":false}}})"}) {
    body["response_format"] = gufo::json::parse(format);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.response_format,
           "compiled format reaches backend");
    Expect(backend.last_request.reasoning.enabled == true,
           "structured output retains the model reasoning default");
    for (
        const char* incompatible :
        {R"({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]})"}) {
      auto request = body;
      const auto fields = gufo::json::parse(incompatible);
      for (const auto& [key, value] : fields.members())
        request[key] = value;
      const auto accepted =
          gufo::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(accepted.status == 200 && backend.last_request.tools.size() == 1,
             "structured requests keep their active tools");
    }
  }
  body["response_format"]["json_schema"]["description"] =
      "Use the requested labels.";
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
                 200 &&
             backend.last_request.response_format_description ==
                 "Use the requested labels.",
         "format description reaches the model request");
  const std::string literal =
      R"({"text":"<think>literal</think> <tool_call>literal</tool_call> ┌"})";
  backend.pieces = {literal.substr(0, literal.size() - 4),
                    literal.substr(literal.size() - 4, 1),
                    literal.substr(literal.size() - 3)};
  body["response_format"] = gufo::json::parse(R"({"type":"json_object"})");
  body["reasoning_effort"] = "none";
  const auto buffered =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(gufo::json::parse(buffered.body)
                 .find("choices")
                 ->items()[0]
                 .find("message")
                 ->member_str("content") == literal,
         "JSON strings do not activate output protocol markers");
  body["stream"] = true;
  const auto streamed =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  std::string content;
  streamed.streaming_body([&](std::string_view chunk) {
    if (chunk == "data: [DONE]\n\n")
      return true;
    const auto event = gufo::json::parse(chunk.substr(6));
    for (const auto& choice : event.find("choices")->items()) {
      const auto* delta = choice.find("delta");
      if (delta) {
        Expect(!delta->contains("reasoning_content") &&
                   !delta->contains("tool_calls"),
               "JSON literals remain ordinary content in SSE");
        content += delta->member_str("content");
      }
    }
    return true;
  });
  Expect(content == literal,
         "streaming retains JSON bytes and UTF-8 boundaries");
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    body["reasoning_effort"] = "high";
    backend.pieces = {"Consider <tool_call> as text.", "</thi", "nk>", literal};
    const auto reply =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(reply.status == 200, "thinking and structured output coexist");
    std::string answer, reasoning;
    if (stream) {
      reply.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta")) {
            answer += delta->member_str("content");
            reasoning += delta->member_str("reasoning_content");
          }
        }
        return true;
      });
    } else {
      const auto response = gufo::json::parse(reply.body);
      const auto* message =
          response.find("choices")->items()[0].find("message");
      answer = message->member_str("content");
      reasoning = message->member_str("reasoning_content");
    }
    Expect(answer == literal && reasoning == "Consider <tool_call> as text.",
           "only the reasoning delimiter changes structured-output phase");
  }
  // #580: as in llama.cpp, response schemas that omit additionalProperties
  // are admitted and keep declared objects closed; additionalProperties true
  // or a schema admits extra keys. Strict tool parameters keep requiring
  // explicitly closed objects.
  {
    auto open = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"Who?"}],
            "response_format":{"type":"json_schema","json_schema":{
              "name":"person","strict":true,"schema":{"type":"object",
              "properties":{"name":{"type":"string"},
                "born":{"type":"integer","description":"birth year"}},
              "required":["name","born"]}}}})");
    for (const bool stream : {false, true}) {
      open["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(open.dump()), backend);
      Expect(response.status == 200 && backend.last_request.response_format,
             "response schemas without additionalProperties are admitted");
      Expect(
          Accepts(*backend.last_request.response_format,
                  R"({"name":"Nostradamus","born":1503})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus","born":1503,"note":"seer"})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus"})"),
          "omitted additionalProperties keeps declared objects closed");
    }
    open["stream"] = false;
    open["tools"] = gufo::json::parse(
        R"([{"type":"function","function":{"name":"f","strict":true,
            "parameters":{"type":"object","properties":{"x":{"type":"string"}},
            "required":["x"]}}}])");
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        gufo::server::HandleOpenAiChat(Request(open.dump()), backend);
    Expect(rejected.status == 400 && backend.chat_calls == calls &&
               rejected.body.find("invalid_tools") != std::string::npos,
           "strict tools still require closed parameter objects");
    gufo::server::ChatRequest responses;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"text":{"format":{"type":"json_schema",
                 "name":"person","strict":true,"schema":{"type":"object",
                 "properties":{"name":{"type":"string"}},"required":["name"],
                 "additionalProperties":{"type":"integer"}}}}})"),
               &responses) &&
               responses.response_format &&
               Accepts(*responses.response_format, R"({"name":"a","b":1})") &&
               !Accepts(*responses.response_format, R"({"name":"a","b":"1"})"),
           "Responses text.format admits typed additional properties");
  }
  body["stop"] = "END";
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "structured requests accept explicit stops");
  body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"value"}]})");
  for (
      const char* invalid :
      {R"({"type":"unknown"})",
       R"({"type":"json_schema","json_schema":{"name":"bad name","schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":1,"schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","schema":{"type":"object","properties":{},"additionalProperties":false,"not":{}}}})"}) {
    body["response_format"] = gufo::json::parse(invalid);
    body["stream"] = true;
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(
        rejected.status == 400 && !rejected.streaming_body &&
            backend.chat_calls == calls &&
            rejected.body.find("invalid_response_format") != std::string::npos,
        "invalid schema fails before stream headers or admission");
  }
}

TEST_CASE("TestExplicitStopOutputFraming") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool stream : {false, true}) {
    for (const bool thinking : {false, true}) {
      FakeBackend backend;
      // The scheduler already removed the stop marker. Test protocol framing
      // independently, including a required tool interrupted before its call.
      backend.pieces = {"safe"};
      backend.finish_reason = Finish::kStopSequence;
      backend.stop_sequence = "END";
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
              "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
              "tool_choice":"required","stop":"END"})");
      body["stream"] = stream;
      body["chat_template_kwargs"] = gufo::json::Value::object();
      body["chat_template_kwargs"]["enable_thinking"] = thinking;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "explicit stop completes successfully");
      std::string output = response.body;
      if (response.streaming_body)
        response.streaming_body([&](std::string_view piece) {
          output += piece;
          return true;
        });
      Expect(output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                 output.find("tool_choice_unsatisfied") == std::string::npos &&
                 output.find("END") == std::string::npos,
             "explicit stop wins over required tools and hides its marker");
      Expect(
          output.find(thinking ? "\"reasoning_content\":\"safe\""
                               : "\"content\":\"safe\"") != std::string::npos,
          "stopped text retains reasoning/content framing");
    }
  }
}

TEST_CASE("TestStructuredToolTruncation") {
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)";
  for (const bool stream : {false, true}) {
    for (std::size_t length = 0; length <= call.size(); ++length) {
      FakeBackend backend;
      backend.pieces = {call.substr(0, length)};
      backend.finish_reason =
          gufo::server::TextGenerationBackend::FinishReason::kLength;
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "response_format":{"type":"json_object"},"reasoning_effort":"none",
        "tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]
      })");
      body["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200,
             "truncated constrained tool is a length result");
      if (stream) {
        std::string output;
        response.streaming_body([&](std::string_view chunk) {
          output += chunk;
          return true;
        });
        Expect(
            output.find("\"finish_reason\":\"length\"") != std::string::npos &&
                output.find("\"error\"") == std::string::npos &&
                output.find("<tool") == std::string::npos,
            "partial tool delimiters are not exposed as structured content");
      } else {
        const auto output = gufo::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        Expect(choice.member_str("finish_reason") == "length" &&
                   choice.find("message")->member_str("content").empty() &&
                   choice.find("message")->contains("tool_calls") ==
                       (length == call.size()),
               "buffered truncated tools retain the length contract");
      }
    }
  }
}

TEST_CASE("TestStrictToolSchema") {
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "reasoning_effort":"none","parallel_tool_calls":false,
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{"text":"<think>x</think></tool_call>"}}</tool_call>)";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.pieces = {"Calling f. "};
    for (char byte : call)
      backend.pieces.emplace_back(1, byte);
    backend.pieces.emplace_back(" After f.");
    body["stream"] = stream;
    body["tool_choice"] =
        gufo::json::parse(R"({"type":"function","function":{"name":"f"}})");
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string output = response.body;
    std::string content;
    const auto collect = [&](const gufo::json::Value& event) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        if (message)
          content += message->member_str("content");
      }
    };
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        output += chunk;
        if (chunk != "data: [DONE]\n\n")
          collect(gufo::json::parse(chunk.substr(6)));
        return true;
      });
    else
      collect(gufo::json::parse(response.body));
    Expect(response.status == 200 && backend.last_request.constrained_tools &&
               !backend.last_request.response_format &&
               !backend.last_request.parallel_tool_calls &&
               backend.last_request.tool_choice ==
                   gufo::server::ChatRequest::ToolChoice::kRequired,
           "strict tool schemas and forced choice reach the runner "
           "independently of response_format");
    Expect(
        output.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
            content == "Calling f.  After f." &&
            output.find("<think>x</think></tool_call>") != std::string::npos &&
            output.find("reasoning_content") == std::string::npos,
        "strict tool payload markers remain argument data in buffered and "
        "streaming responses");
  }
  body["tool_choice"] = "auto";
  body["parallel_tool_calls"] = true;
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    const auto raw = " Before " + call + " between " + call + " after <";
    for (char byte : raw)
      backend.pieces.emplace_back(1, byte);
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    } else {
      content = gufo::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    }
    Expect(content == " Before  between  after <",
           "parallel strict calls preserve surrounding prose and whitespace");
  }
  body["parallel_tool_calls"] = false;
  for (
      const char* invalid :
      {R"({"tool_choice":{"type":"function","function":{"name":"absent"}}})",
       R"({"parallel_tool_calls":"false"})",
       R"({"tools":[{"type":"function","function":{"name":"bad<name","parameters":{}}}]})",
       R"({"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]})",
       R"({"tools":[{"type":"function","function":{"name":"bad","strict":true,"parameters":{"type":"object"}}}]})"}) {
    FakeBackend backend;
    auto request = body;
    const auto fields = gufo::json::parse(invalid);
    for (const auto& [key, value] : fields.members())
      request[key] = value;
    Expect(gufo::server::HandleOpenAiChat(Request(request.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == 0,
           "invalid tool constraints fail before generation");
  }
  body["tool_choice"] = "auto";
  for (const bool stream : {false, true}) {
    FakeBackend prose;
    prose.pieces = {"A literal ", "<"};
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), prose);
    std::string content;
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    else
      content = gufo::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    Expect(
        response.status == 200 && content == "A literal <",
        "automatic strict tools preserve ordinary text ending with a partial "
        "marker");
  }
  for (std::size_t length = 1; length < call.size(); ++length) {
    FakeBackend backend;
    backend.pieces = {"Calling f. ", call.substr(0, length)};
    backend.finish_reason =
        gufo::server::TextGenerationBackend::FinishReason::kLength;
    body["stream"] = false;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 &&
               response.body.find("\"finish_reason\":\"length\"") !=
                   std::string::npos &&
               response.body.find("\"tool_calls\"") == std::string::npos,
           "incomplete strict calls never become API tool calls");
  }
  FakeBackend no_arguments;
  no_arguments.pieces = {
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)"};
  body["tools"] = gufo::json::parse(
      R"([{"type":"function","function":{"name":"f","strict":true}}])");
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), no_arguments);
  Expect(response.status == 200 && no_arguments.last_request.constrained_tools,
         "omitted parameters define a strict function without arguments");
  body["tools"] = gufo::json::parse(
      R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"},"strict":false}}])");
  body["parallel_tool_calls"] = false;
  FakeBackend non_strict;
  non_strict.pieces = no_arguments.pieces;
  Expect(
      gufo::server::HandleOpenAiChat(Request(body.dump()), non_strict).status ==
              200 &&
          non_strict.last_request.constrained_tools,
      "parallel_tool_calls false also constrains non-strict tools");
}

}  // namespace
