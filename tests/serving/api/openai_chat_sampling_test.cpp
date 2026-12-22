#include "tests/serving/api/openai_chat_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestAllSamplingControlsReachBackend") {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "temperature":0.8,
        "top_k":40,
        "top_p":0.9,
        "min_p":0.05,
        "min_keep":3,
        "seed":123,
        "repeat_penalty":1.1,
        "repeat_last_n":32,
        "frequency_penalty":0.25,
        "presence_penalty":0.5
      })"),
                                                       backend);

  Expect(response.status == 200, "Complete sampling request is accepted");
  const auto& sampling = backend.last_sampling;
  Expect(sampling.temperature > 0.79F && sampling.temperature < 0.81F,
         "temperature reaches backend");
  Expect(sampling.top_k == 40, "top-k reaches backend");
  Expect(sampling.top_p > 0.89F && sampling.top_p < 0.91F,
         "top-p reaches backend");
  Expect(sampling.min_p > 0.04F && sampling.min_p < 0.06F,
         "min-p reaches backend");
  Expect(sampling.min_keep == 3, "min-keep reaches backend");
  Expect(sampling.seed == 123, "seed reaches backend");
  Expect(sampling.repeat_penalty > 1.09F && sampling.repeat_penalty < 1.11F,
         "repeat penalty reaches backend");
  Expect(sampling.repeat_last_n == 32, "repeat window reaches backend");
  Expect(
      sampling.frequency_penalty > 0.24F && sampling.frequency_penalty < 0.26F,
      "frequency penalty reaches backend");
  Expect(sampling.presence_penalty > 0.49F && sampling.presence_penalty < 0.51F,
         "presence penalty reaches backend");
}

TEST_CASE("TestUnsupportedSamplingControlsAreRejected") {
  FakeBackend backend;
  for (const auto& [field, value] :
       {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
        std::pair{"frequency_penalty", -2.01}}) {
    for (const bool stream : {false, true}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = gufo::json::parse(request.body);
      body[field] = value;
      body["stream"] = stream;
      request.body = body.dump();
      const auto response = gufo::server::HandleOpenAiChat(request, backend);
      Expect(response.status == 400 &&
                 response.body.find(std::string("invalid_") + field) !=
                     std::string::npos,
             "out-of-range OpenAI sampling fails before streaming");
    }
  }
  for (const double choices : {0.0, 1.4, 2.0, 1e100}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = gufo::json::parse(request.body);
    body["n"] = choices;
    request.body = body.dump();
    Expect(gufo::server::HandleOpenAiChat(request, backend).status == 400,
           "n must be exactly one, without truncation or overflow");
  }
  for (const auto* field :
       {"draft_temperature", "temperature_draft", "draft_top_k", "draft_top_p",
        "draft_min_p", "draft_seed", "draft_policy", "samplers", "typical_p",
        "mirostat", "dynatemp_range", "xtc_probability", "dry_multiplier",
        "top_n_sigma", "logit_bias", "xtc_unknown", "dry_unknown"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = gufo::json::parse(request.body);
    body[field] = 0.8;
    request.body = body.dump();
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           "unsupported sampling must not be silently ignored");
  }
}

// llama.cpp sampler fields gufo does not implement are accepted when absent,
// null or neutral (the llama.cpp chain is unchanged) and rejected when they
// would activate the sampler (#720).
TEST_CASE("TestNeutralLlamaSamplerFields") {
  FakeBackend baseline;
  const auto plain = Request(
      R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
  Expect(gufo::server::HandleOpenAiChat(plain, baseline).status == 200,
         "plain sampling request is accepted");
  const auto run = [&](std::string_view fields) {
    FakeBackend backend;
    auto request = plain;
    auto body = gufo::json::parse(request.body);
    const auto extra = gufo::json::parse(std::string(fields));
    for (const auto& [field, value] : extra.members()) {
      body[field] = value;
    }
    request.body = body.dump();
    auto response = gufo::server::HandleOpenAiChat(request, backend);
    if (response.status == 200) {
      Expect(backend.last_sampling.temperature ==
                     baseline.last_sampling.temperature &&
                 backend.last_sampling.top_k == baseline.last_sampling.top_k &&
                 backend.last_sampling.top_p == baseline.last_sampling.top_p,
             std::string("neutral fields changed sampling: ") +
                 std::string(fields));
    }
    return response;
  };
  for (const auto* fields : {
           // Open WebUI 0.12 payloads.
           R"({"mirostat":0,"mirostat_eta":0.1,"mirostat_tau":5.0})",
           R"({"mirostat":0,"mirostat_eta":0,"mirostat_tau":0})",
           R"({"mirostat":-1})",
           R"({"mirostat_tau":5.0})",
           R"({"typical_p":1.0})",
           R"({"typical_p":1.5})",
           R"({"tfs_z":0.5})",
           R"({"dynatemp_range":0,"dynatemp_exponent":2})",
           R"({"dynatemp_range":-1})",
           R"({"top_n_sigma":0})",
           R"({"top_n_sigma":-1})",
           R"({"xtc_probability":0,"xtc_threshold":0.1})",
           R"({"xtc_probability":0.5,"xtc_threshold":0.51})",
           R"({"xtc_probability":-0.5})",
           R"({"xtc_threshold":0.3})",
           R"({"dry_multiplier":0,"dry_base":1.75,"dry_allowed_length":2,)"
           R"("dry_penalty_last_n":64,"dry_sequence_breakers":["\n"]})",
           R"({"dry_multiplier":0.8,"dry_penalty_last_n":0})",
           R"({"dry_base":0.5})",
           R"({"mirostat":null,"mirostat_tau":null,"mirostat_eta":null,)"
           R"("typical_p":null,"tfs_z":null,"dynatemp_range":null,)"
           R"("dynatemp_exponent":null,"top_n_sigma":null,)"
           R"("xtc_probability":null,"xtc_threshold":null,)"
           R"("dry_multiplier":null,"dry_base":null,)"
           R"("dry_allowed_length":null,"dry_penalty_last_n":null,)"
           R"("dry_sequence_breakers":null})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 200,
           std::string("neutral llama.cpp sampler fields are accepted: ") +
               fields);
  }
  for (const auto* fields : {
           R"({"mirostat":1})",
           R"({"mirostat":2,"mirostat_tau":5.0})",
           R"({"typical_p":0.99})",
           R"({"dynatemp_range":0.5})",
           R"({"top_n_sigma":1})",
           R"({"xtc_probability":0.5})",
           R"({"xtc_probability":0.5,"xtc_threshold":0.5})",
           R"({"xtc_probability":2,"xtc_threshold":-1})",
           R"({"dry_multiplier":0.8})",
           R"({"dry_multiplier":0.8,"dry_penalty_last_n":1})",
           R"({"dry_multiplier":-0.8,"dry_base":0.5})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           std::string("active llama.cpp samplers are rejected: ") + fields);
  }
  for (const auto* fields : {
           R"({"mirostat":"0"})",
           R"({"tfs_z":true})",
           R"({"mirostat_eta":[0.1]})",
           R"({"dry_allowed_length":-1})",
           R"({"dry_penalty_last_n":2147483648})",
           R"({"dry_penalty_last_n":1.5})",
           R"({"dry_sequence_breakers":[]})",
           R"({"dry_sequence_breakers":[1]})",
           R"({"dry_sequence_breakers":"\n"})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 400 &&
               response.body.find("invalid_sampling") != std::string::npos,
           std::string("malformed llama.cpp sampler fields are rejected: ") +
               fields);
  }
}

TEST_CASE("TestSamplingRanges") {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* field : {"temperature", "top_p", "min_p",
                            "frequency_penalty", "presence_penalty"}) {
    const bool penalty = std::string_view(field).ends_with("penalty");
    const double minimum = penalty ? -2 : 0;
    const double maximum =
        penalty || std::string_view(field) == "temperature" ? 2 : 1;
    for (const auto value :
         {minimum - 1e-8, minimum, maximum, maximum + 1e-8}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = gufo::json::parse(request.body);
      body[field] = value;
      request.body = body.dump();
      const auto response = gufo::server::HandleOpenAiChat(request, backend);
      Expect(
          response.status == (value < minimum || value > maximum ? 400 : 200),
          "sampling range is inclusive and checked before float rounding");
    }
  }
}

TEST_CASE("TestAssistantReasoningContentReachesBackend") {
  FakeBackend backend;
  backend.pieces = {"Blue"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[
          {"role":"user","content":"Name one color."},
          {
            "role":"assistant",
            "reasoning_content":"I should answer concisely.",
            "content":"Red"
          },
          {"role":"user","content":"Name another."}
        ],
        "max_tokens":1
      })"),
                                                       backend);

  Expect(response.status == 200, "Assistant reasoning history is accepted");
  Expect(backend.last_request.messages.size() == 3,
         "Complete reasoning history reaches the backend");
  Expect(
      backend.last_request.messages[1].thought == "I should answer concisely.",
      "Assistant reasoning_content reaches the model template");
  Expect(backend.last_request.messages[1].content == "Red",
         "Assistant visible content remains separate from reasoning");
}

TEST_CASE("TestPiReasoningControlsAndOutputFraming") {
  FakeBackend backend;
  backend.pieces = {"I should verify this.", "</think>\n\n", "Forty-two."};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"What is six times seven?"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{
          "enable_thinking":true,
          "reasoning_effort":"high",
          "preserve_thinking":false
        }
      })"),
                                                       backend);

  Expect(response.status == 200, "Pi reasoning request is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi enable_thinking reaches the backend");
  Expect(backend.last_request.reasoning.effort == gufo::ReasoningEffort::kHigh,
         "Pi reasoning effort reaches the backend");
  Expect(backend.last_request.reasoning.preserve_thinking == false,
         "Pi preservation control reaches the backend");
  Expect(response.body.find(R"("reasoning_content":"I should verify this.")") !=
             std::string::npos,
         "Prompt-opened reasoning is returned separately");
  Expect(response.body.find(R"("content":"Forty-two.")") != std::string::npos,
         "Visible answer excludes reasoning");

  for (const auto effort : {"low", "medium", "xhigh"}) {
    const auto native = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}],\"chat_template_kwargs\":{"
                "\"reasoning_effort\":\"" +
                std::string(effort) + "\"}}"),
        backend);
    Expect(
        native.status == 200 && backend.last_request.reasoning.enabled == true,
        "Native effort alone enables thinking");
  }
  backend.pieces = {"Done."};
  const auto disabled = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}})"),
      backend);
  Expect(
      disabled.status == 200 && backend.last_request.reasoning.enabled == false,
      "Template enable_thinking=false suppresses the configured effort");
  Expect(disabled.body.find(R"("content":"Done.")") != std::string::npos,
         "Explicit thinking-off produces visible content");
  const auto vision_ids = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":true}})"),
      backend);
  Expect(vision_ids.status == 200 && backend.last_request.add_vision_id,
         "Official add_vision_id option reaches the model formatter");
  const auto invalid_ids = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":"true"}})"),
      backend);
  Expect(invalid_ids.status == 400, "add_vision_id requires a boolean");
}

TEST_CASE("TestPiNativeDeepSeekThinkingObject") {
  FakeBackend backend;
  backend.pieces = {"Check.", "</think>", "Done."};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check this."}],
        "thinking":{"type":"enabled"},
        "reasoning_effort":"high"
      })"),
                                                       backend);
  Expect(response.status == 200,
         "Pi native DeepSeek thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi DeepSeek thinking.type enables reasoning");
  Expect(backend.last_request.reasoning.effort == gufo::ReasoningEffort::kHigh,
         "Pi DeepSeek reasoning effort reaches the backend");

  const auto disabled = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Answer directly."}],
        "thinking":{"type":"disabled"}
      })"),
                                                       backend);
  Expect(disabled.status == 200,
         "Pi native DeepSeek disabled thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == false,
         "Pi DeepSeek thinking.type disables reasoning");
}

/// An external provider whose reasoning framing shares nothing with Qwen or
/// DeepSeek. The opener spans several tokens and carries a newline, as native
/// channel framing does.
struct ExternalDialect {
  static constexpr std::string_view kOpen = "[[ponder>>\n";
  static constexpr std::string_view kClose = "<<ponder]]";
};

struct DialectResult {
  std::string content;
  std::string reasoning;
  std::string tools;
};

DialectResult RunExternalDialect(const std::vector<std::string>& pieces,
                                 FakeBackend::InitialOutputState initial,
                                 bool stream, bool responses,
                                 std::string_view tool_json = {}) {
  using gufo::json::Value;
  FakeBackend backend;
  backend.pieces = pieces;
  backend.initial_output_state_override = initial;
  backend.reasoning = {std::string(ExternalDialect::kOpen),
                       std::string(ExternalDialect::kClose)};
  auto body = gufo::json::parse(R"({"model":"test-model","messages":[
    {"role":"user","content":"Reason about it."}]})");
  body["stream"] = stream;
  if (!tool_json.empty()) {
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    body["tools"] = gufo::json::parse(tool_json);
    if (responses) {
      auto flat = *body["tools"].items()[0].find("function");
      flat["type"] = "function";
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(flat));
    }
  }
  DialectResult out;
  if (responses) {
    gufo::server::ChatRequest chat;
    chat.reasoning.enabled = true;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "external dialect fixture has valid Responses controls");
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 512, {}, stream);
    Expect(response.status == 200, "external dialect Responses request works");
    Value result;
    if (!stream)
      result = gufo::json::parse(response.body);
    else
      response.streaming_body([&](std::string_view piece) {
        if (piece == "data: [DONE]\n\n")
          return true;
        const auto event =
            gufo::json::parse(piece.substr(piece.find("data: ") + 6));
        if (event.member_str("type") == "response.reasoning_summary_text.delta")
          out.reasoning += event.member_str("delta");
        if (event.member_str("type") == "response.output_text.delta")
          out.content += event.member_str("delta");
        if (event.member_str("type") == "response.completed")
          result = *event.find("response");
        return true;
      });
    for (const auto& item : result.find("output")->items()) {
      if (item.member_str("type") == "function_call")
        out.tools += item.member_str("name") + ";";
      if (stream)
        continue;
      for (const auto* field : {"summary", "content"})
        if (const auto* parts = item.find(field))
          for (const auto& part : parts->items())
            (std::string_view(field) == "summary" ? out.reasoning
                                                  : out.content) +=
                part.member_str("text");
    }
    return out;
  }
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "external dialect chat request works");
  const auto collect = [&](const Value& message) {
    out.content += message.member_str("content");
    out.reasoning += message.member_str("reasoning_content");
    if (const auto* calls = message.find("tool_calls"))
      for (const auto& call : calls->items())
        if (const auto* function = call.find("function"))
          if (!function->member_str("name").empty())
            out.tools += function->member_str("name") + ";";
  };
  if (stream) {
    response.streaming_body([&](std::string_view chunk) {
      const auto payload = chunk.substr(chunk.find("data: ") + 6);
      if (!payload.starts_with("[DONE]")) {
        const auto event = gufo::json::parse(payload);
        for (const auto& choice : event.find("choices")->items())
          collect(*choice.find("delta"));
      }
      return true;
    });
  } else {
    const auto output = gufo::json::parse(response.body);
    collect(*output.find("choices")->items()[0].find("message"));
  }
  return out;
}

/// Every two-way and every single-byte split of `text`.
std::vector<std::vector<std::string>> Splits(const std::string& text) {
  std::vector<std::vector<std::string>> all;
  all.push_back({text});
  for (std::size_t cut = 1; cut < text.size(); ++cut)
    all.push_back({text.substr(0, cut), text.substr(cut)});
  std::vector<std::string> bytes;
  for (const char byte : text)
    bytes.emplace_back(1, byte);
  all.push_back(std::move(bytes));
  return all;
}

TEST_CASE("TestExternalReasoningDialect") {
  using Initial = FakeBackend::InitialOutputState;
  const std::string open(ExternalDialect::kOpen);
  const std::string close(ExternalDialect::kClose);
  const auto check = [&](const std::string& text, Initial initial,
                         const std::string& reasoning,
                         const std::string& content, const char* what) {
    for (const auto& pieces : Splits(text))
      for (const bool stream : {false, true})
        for (const bool responses : {false, true}) {
          const auto got =
              RunExternalDialect(pieces, initial, stream, responses);
          Expect(got.reasoning == reasoning && got.content == content, what);
        }
  };
  // Prompt-opened reasoning, with and without a repeated opener.
  check("Plan the steps." + close + "\n\nAnswer.", Initial::kReasoning,
        "Plan the steps.", "Answer.", "open-at-start reasoning splits");
  check(open + "Plan the steps." + close + "\n\nAnswer.", Initial::kReasoning,
        "Plan the steps.", "Answer.", "a repeated opener is framing");
  // Initially open reasoning that never closes is reasoning, not content.
  check("Still thinking", Initial::kReasoning, "Still thinking", "",
        "unfinished reasoning never reaches content");
  check(open + "Still thinking", Initial::kReasoning, "Still thinking", "",
        "unfinished reasoning after an opener never reaches content");
  // Automatic detection needs the declared opener.
  check(open + "Weigh it." + close + "Done.", Initial::kAuto, "Weigh it.",
        "Done.", "an auto-detected opener starts reasoning");
  check("Done.", Initial::kAuto, "", "Done.", "no opener means content");
  // Think tags of other dialects, and this dialect's markers in content, are
  // literal text.
  check("<think>a</think>b", Initial::kAuto, "", "<think>a</think>b",
        "foreign reasoning tags stay content");
  check("<think>a</think>b", Initial::kReasoning, "<think>a</think>b", "",
        "foreign tags do not close dialect reasoning");
  check("see " + open + "x" + close + " here", Initial::kContent, "",
        "see " + open + "x" + close + " here",
        "markers in content-phase output are data");
  // Incomplete closers are held and then released as the text they are.
  check("Mind <<ponder] only", Initial::kReasoning, "Mind <<ponder] only", "",
        "an incomplete closer remains reasoning text");
  check("Mind " + close.substr(0, close.size() - 1), Initial::kReasoning,
        "Mind " + close.substr(0, close.size() - 1), "",
        "an unfinished closer at the end is reasoning");

  // Reasoning that ends in a tool call keeps the call, with and without a
  // closer, through chat and Responses, buffered and streamed.
  const char* tools = R"([{"type":"function","function":{"name":"read",
    "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])";
  const std::string call =
      "<tool_call>\n<function=read>\n<parameter=path>\nf.txt\n</parameter>\n"
      "</function>\n</tool_call>";
  for (const bool closed : {false, true})
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const auto& pieces :
             Splits("Read it." + (closed ? close : std::string()) + call)) {
          const auto got = RunExternalDialect(pieces, Initial::kReasoning,
                                              stream, responses, tools);
          Expect(got.reasoning == "Read it." && got.content.empty() &&
                     got.tools == "read;",
                 "reasoning to tool transition keeps reasoning and call");
        }

  // After reasoning the prompt closed, this dialect's separator is line
  // breaks, before an answer as before a call.
  check("\r\n\r\nAnswer.", Initial::kContentAfterReasoning, "", "Answer.",
        "the separator after prompt-closed reasoning is not content");
  check(" Answer.", Initial::kContentAfterReasoning, "", " Answer.",
        "other whitespace after prompt-closed reasoning is content");
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const auto& pieces : Splits("\n" + call)) {
        const auto got = RunExternalDialect(
            pieces, Initial::kContentAfterReasoning, stream, responses, tools);
        Expect(got.reasoning.empty() && got.content.empty() &&
                   got.tools == "read;",
               "a call after prompt-closed reasoning keeps no separator");
      }
}

TEST_CASE("TestStreamingPromptOpenedReasoning") {
  FakeBackend backend;
  backend.pieces = {"Check", " carefully", "</thi", "nk>\n\n", "Done"};
  auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check it."}],
        "reasoning_effort":"xhigh",
        "stream":true
      })"),
                                                 backend);
  Expect(response.status == 200, "Streaming reasoning request is accepted");
  std::string output;
  response.streaming_body([&](std::string_view chunk) {
    output.append(chunk);
    return true;
  });
  Expect(output.find(R"("reasoning_content":"Check")") != std::string::npos,
         "Streaming reasoning uses reasoning_content deltas");
  Expect(output.find(R"("content":"Done")") != std::string::npos,
         "Streaming answer switches to content after think end");
  Expect(output.find(R"("content":"Check")") == std::string::npos,
         "Reasoning is never exposed as visible content");
}

TEST_CASE("TestInitialOutputPhases") {
  using gufo::json::Value;
  struct Case {
    std::string text;
    bool automatic{false};
  };
  for (const auto& item :
       {Case{"<think>literal example</think>"},
        Case{" \n<think>literal example</think>\nanswer"},
        Case{"<think>unfinished example"},
        Case{"<think>Check carefully.</think>\nAnswer.", true}}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      // Disabled thinking starts in the content phase. Tags requested as
      // literal output remain data. Automatic detection still recognizes an
      // initial reasoning block, including across token boundaries.
      if (item.automatic)
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kAuto;
      for (const char byte : item.text)
        backend.pieces.emplace_back(1, byte);
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[]
      })");
      if (!item.automatic)
        body["reasoning_effort"] = "none";
      auto message = Value::object();
      message["role"] = "user";
      message["content"] =
          item.automatic
              ? "Answer carefully."
              : "Copy this XML exactly, without code fences: " + item.text;
      body["messages"].push_back(std::move(message));
      body["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "output-phase request succeeds");
      std::string content, reasoning;
      const auto collect = [&](const Value& message) {
        content += message.member_str("content");
        reasoning += message.member_str("reasoning_content");
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]")) {
            const auto event = gufo::json::parse(payload);
            for (const auto& choice : event.find("choices")->items())
              collect(*choice.find("delta"));
          }
          return true;
        });
      } else {
        const auto output = gufo::json::parse(response.body);
        collect(*output.find("choices")->items()[0].find("message"));
      }
      Expect(content == (item.automatic ? "Answer." : item.text) &&
                 reasoning == (item.automatic ? "Check carefully." : ""),
             "initial output phase controls reasoning tag interpretation");
    }
  }
}

TEST_CASE("TestReasoningAnswerSeparator") {
  using gufo::json::Value;
  using Initial = FakeBackend::InitialOutputState;
  // No reasoning, reasoning the model closed, and reasoning the prompt closed.
  for (const auto initial : {Initial::kContent, Initial::kReasoning,
                             Initial::kContentAfterReasoning})
    for (const bool stream : {false, true})
      for (const bool split : {false, true})
        for (const int mode : {0, 1, 2})
          for (const std::string separator :
               {"", "\n\n", "\r\n\r\n", " \t\n\n\f\v"})
            for (const bool truncated : {false, true}) {
              const std::string answer =
                  truncated   ? ""
                  : mode == 2 ? R"({"answer":9,"text":"\n\nliteral"})"
                              : "9\n\nNext paragraph.\n    Indented line.";
              const bool thinking = initial == Initial::kReasoning;
              const std::string raw =
                  (thinking ? "Check</think>" : "") + separator + answer;
              FakeBackend backend;
              backend.initial_output_state_override = initial;
              if (truncated)
                backend.finish_reason = FakeBackend::FinishReason::kLength;
              backend.tool_format =
                  gufo::sampling::JsonConstraint::ToolFormat::kQwen;
              if (split) {
                for (const char byte : raw)
                  backend.pieces.emplace_back(1, byte);
              } else {
                backend.pieces = {raw};
              }
              auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"4+5?"}],
            "temperature":0})");
              body["stream"] = stream;
              body["reasoning_effort"] = thinking ? "low" : "none";
              if (mode == 1) {
                body["tools"] =
                    gufo::json::parse(R"([{"type":"function","function":{
              "name":"unused","parameters":{"type":"object","properties":{},
              "additionalProperties":false}}}])");
                body["tool_choice"] = "auto";
              } else if (mode == 2) {
                body["response_format"] = gufo::json::parse(R"({
              "type":"json_schema","json_schema":{"name":"answer","strict":true,
              "schema":{"type":"object","properties":{"answer":{"type":"integer"},
              "text":{"type":"string"}},
              "required":["answer","text"],"additionalProperties":false}}})");
              }
              const auto response =
                  gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
              Expect(response.status == 200,
                     "reasoning separator request succeeds");
              std::string content;
              if (stream) {
                response.streaming_body([&](std::string_view piece) {
                  const auto payload = piece.substr(piece.find("data: ") + 6);
                  if (!payload.starts_with("[DONE]")) {
                    const auto event = gufo::json::parse(payload);
                    for (const auto& choice : event.find("choices")->items())
                      if (const auto* delta = choice.find("delta"))
                        content += delta->member_str("content");
                  }
                  return true;
                });
              } else {
                const auto parsed = gufo::json::parse(response.body);
                content = parsed.find("choices")
                              ->items()[0]
                              .find("message")
                              ->member_str("content");
              }
              const auto expected =
                  initial == Initial::kContent ? separator + answer : answer;
              if (content != expected)
                std::cerr << "separator initial=" << static_cast<int>(initial)
                          << " stream=" << stream << " split=" << split
                          << " mode=" << mode << " truncated=" << truncated
                          << " content=" << Value(content).dump() << "\n";
              Expect(content == expected,
                     "only the reasoning separator is removed; answer "
                     "whitespace survives");
            }
}

// A template that ends in "<think></think>" leaves the separator to the model.
// It is framing before a call as before an answer; returned as content, the
// replayed turn would no longer render as the generated tokens.
TEST_CASE("TestToolCallAfterPromptClosedReasoning") {
  using gufo::json::Value;
  const std::string call =
      "<tool_call>\n<function=read>\n<parameter=path>\n"
      "fixture.xml\n</parameter>\n</function>\n"
      "</tool_call>";
  for (const std::string separator : {"\n", "\n\n"})
    for (const bool stream : {false, true})
      for (const bool split : {false, true}) {
        auto body = gufo::json::parse(R"({
        "model":"test-model","reasoning_effort":"none",
        "messages":[{"role":"user","content":"Read fixture.xml."}],
        "tool_choice":"auto","tools":[{"type":"function","function":{
          "name":"read","parameters":{"type":"object",
          "properties":{"path":{"type":"string"}},"required":["path"]}}}]})");
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kContentAfterReasoning;
        const auto raw = separator + call;
        if (split) {
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        } else {
          backend.pieces = {raw};
        }
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        std::string content;
        std::string arguments;
        std::size_t calls = 0;
        bool content_delta = false;
        const auto collect = [&](const Value& event) {
          for (const auto& choice : event.find("choices")->items()) {
            const auto* message = choice.find(stream ? "delta" : "message");
            const auto* text = message->find("content");
            if (text != nullptr && text->is_string()) {
              content += text->str();
              content_delta = content_delta || !text->str().empty();
            }
            if (const auto* found = message->find("tool_calls"))
              for (const auto& item : found->items()) {
                calls += !stream || !item.member_str("id").empty();
                if (const auto* function = item.find("function"))
                  arguments += function->member_str("arguments");
              }
          }
        };
        if (stream) {
          response.streaming_body([&](std::string_view chunk) {
            const auto payload = chunk.substr(chunk.find("data: ") + 6);
            if (!payload.starts_with("[DONE]"))
              collect(gufo::json::parse(payload));
            return true;
          });
        } else {
          collect(gufo::json::parse(response.body));
        }
        Expect(response.status == 200 && calls == 1 && content.empty() &&
                   !content_delta &&
                   gufo::json::parse(arguments).member_str("path") ==
                       "fixture.xml",
               "the separator before a call after prompt-closed reasoning "
               "is not content");
      }
}

TEST_CASE("TestConflictingReasoningControlsAreRejected") {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{"enable_thinking":false}
      })"),
                                                       backend);
  Expect(response.status == 400, "Conflicting reasoning controls are rejected");
  Expect(response.body.find("invalid_reasoning") != std::string::npos,
         "Reasoning conflict has a stable error code");
  Expect(backend.chat_calls.load() == 0,
         "Invalid reasoning request never reaches generation");
}

}  // namespace
