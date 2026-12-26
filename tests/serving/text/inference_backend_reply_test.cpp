// The reply itself: its text, why it ended, and the options that shape it.

#include <filesystem>
#include <fstream>
#include <map>

#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/trace.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

const auto& kChat = kTextRoutes[0];
const auto& kCompletions = kTextRoutes[1];
const auto& kResponses = kTextRoutes[2];
const auto& kMessages = kTextRoutes[3];

TEST_CASE("EveryRouteReturnsTheExactTextAndWhyItEnded") {
  Serve serve;
  serve.control->output_pieces = {"<think>", "a",    "b",  "</think>",
                                  "Hello",   " wor", "ld."};
  serve.runner->initial = Phase::kAuto;
  serve.Start();
  struct Ends {
    const TextRoute& route;
    std::string_view natural, limit, stop;
  };
  const std::array<Ends, 4> routes{{
      {kChat, "stop", "length", "stop"},
      {kCompletions, "stop", "length", "stop"},
      {kResponses, "completed", "incomplete:max_output_tokens", ""},
      {kMessages, "end_turn", "max_tokens", "stop_sequence:o w"},
  }};
  for (const auto& [route, natural, limit, stop] : routes) {
    // Completions returns what the model wrote, reasoning included.
    const bool raw = route.path == kCompletions.path;
    const auto expected = [&](std::string_view text, std::string_view finish) {
      return raw ? Answer{"<think>ab</think>" + std::string(text), "",
                          std::string(finish)}
                 : Answer{std::string(text), "ab", std::string(finish)};
    };
    for (const bool stream : {false, true}) {
      CAPTURE(route.path);
      CAPTURE(stream);
      const auto ask = [&](std::size_t max_tokens, std::string_view extra) {
        const auto reply = serve.Post(
            route.path, TextBody(route, "7", max_tokens, stream, extra));
        REQUIRE(reply.status == 200);
        return ReadAnswer(route, reply, stream);
      };
      CHECK(ask(20, "") == expected("Hello world.", natural));
      CHECK(ask(6, "") == expected("Hello wor", limit));
      // The stop sequence spans two pieces.
      if (!stop.empty())
        CHECK(ask(20, StopAt(route, "o w")) == expected("Hell", stop));
    }
  }
  CHECK(serve
            .Post(kResponses.path,
                  TextBody(kResponses, "7", 20, false, StopAt(kResponses, "o")))
            .status == 400);
}

/// The text and logprob of each token in a `logprobs` array.
std::string Scores(const gufo::json::Value& logprobs) {
  std::ostringstream scores;
  for (const auto& entry : logprobs.items())
    scores << '[' << entry.member_str("token") << ' '
           << entry.member_double("logprob") << ']';
  return scores.str();
}

TEST_CASE("ResponsesPlacesLogprobsOnTheTextTheyBelongTo") {
  Serve serve;
  // The last piece may begin a tag, so it is held back until the reply ends.
  serve.control->output_pieces = {"<think>", "a",    "b",   "</think>",
                                  "Hello",   " wor", "ld.", "<th"};
  serve.runner->initial = Phase::kAuto;
  serve.Start();
  const auto ask = [&](bool stream) {
    return serve.Post(
        kResponses.path,
        TextBody(kResponses, "7", 20, stream,
                 R"(,"include":["message.output_text.logprobs"])"));
  };
  const Answer expected{"Hello world.<th", "ab", "completed"};
  // The message's part, which a whole reply and a stream's last event share.
  const auto message = [](const gufo::json::Value& response) {
    std::string scores;
    for (const auto& item : response.find("output")->items())
      if (item.member_str("type") == "message")
        for (const auto& part : item.find("content")->items())
          scores += Scores(*part.find("logprobs"));
    return scores;
  };
  const auto whole = ask(false);
  REQUIRE(whole.status == 200);
  CHECK(ReadAnswer(kResponses, whole, false) == expected);
  // The text is tokens 704 to 707; those before them are the reasoning's, which
  // has no logprobs.
  const std::string scores = "[704 -0.25][705 -0.25][706 -0.25][707 -0.25]";
  CHECK(message(whole.json()) == scores);

  const auto streamed = ask(true);
  REQUIRE(streamed.status == 200);
  CHECK(ReadAnswer(kResponses, streamed, true) == expected);
  std::string deltas;
  for (const auto& event : streamed.events()) {
    const auto type = event.member_str("type");
    if (type == "response.output_text.delta")
      deltas += Scores(*event.find("logprobs"));
    else if (type == "response.output_text.done")
      CHECK(Scores(*event.find("logprobs")) == scores);
    else if (type == "response.completed")
      CHECK(message(*event.find("response")) == scores);
  }
  CHECK(deltas == scores);
}

TEST_CASE("CompletionsMayIgnoreTheModelsEnd") {
  Serve serve;
  serve.control->eos_after = 2;
  serve.Start();
  for (const bool stream : {false, true}) {
    CAPTURE(stream);
    const auto ask = [&](std::string_view extra) {
      return ReadAnswer(
          kCompletions,
          serve.Post(kCompletions.path,
                     TextBody(kCompletions, "1", 4, stream, extra)),
          stream);
    };
    CHECK(ask("") == Answer{"100101", "", "stop"});
    CHECK(ask(R"(,"ignore_eos":true)") == Answer{"100101102103", "", "length"});
  }
  for (const auto* route : {&kChat, &kResponses, &kMessages}) {
    CAPTURE(route->path);
    CHECK(serve
              .Post(route->path,
                    TextBody(*route, "1", 4, false, R"(,"ignore_eos":true)"))
              .status == 400);
  }
}

TEST_CASE("StreamsReportPromptProgressWhenAsked") {
  Serve serve;
  serve.control->prefill_capacity = 2;
  serve.Start();
  for (const auto* route : {&kChat, &kCompletions, &kResponses}) {
    CAPTURE(route->path);
    const auto progress = [&](std::string_view extra) {
      std::vector<gufo::json::Value> reports;
      const auto reply = serve.Post(
          route->path, TextBody(*route, "1 2 3 4 5", 2, true, extra));
      for (const auto& event : reply.events())
        if (const auto* report = event.find("prompt_progress"))
          reports.push_back(*report);
      return reports;
    };
    CHECK(progress("").empty());
    // A reader that is behind gets only the latest, so their number varies.
    const auto reports = progress(R"(,"return_progress":true)");
    REQUIRE(!reports.empty());
    for (const auto& report : reports) {
      CHECK(report.find("total")->as_double() == 5);
      CHECK(report.find("cache")->as_double() == 0);
    }
    CHECK(reports.back().find("processed")->as_double() == 5);
  }
  // Messages accepts the option but reports nothing.
  const auto reply = serve.Post(
      kMessages.path,
      TextBody(kMessages, "1 2 3 4 5", 2, true, R"(,"return_progress":true)"));
  CHECK(reply.status == 200);
  CHECK(reply.body.find("message_stop") != std::string::npos);
  CHECK(reply.body.find("progress") == std::string::npos);
}

// The scripted model does not follow the constraint, so one that is lost
// shows as a reply that is not refused.
TEST_CASE("AResponseFormatConstrainsTheReply") {
  const std::string schema =
      R"("name":"n","strict":true,"schema":{"type":"object","properties":{},"additionalProperties":false})";
  const std::array<std::pair<const TextRoute*, std::string>, 2> formats{{
      {&kChat, R"(,"response_format":{"type":"json_schema","json_schema":{)" +
                   schema + "}}"},
      {&kResponses,
       R"(,"text":{"format":{"type":"json_schema",)" + schema + "}}"},
  }};
  for (const bool valid : {true, false}) {
    Serve serve;
    serve.control->structured_output = true;
    serve.control->output_pieces = {"{", valid ? "}" : "x"};
    // The tokens the model writes after the prompt "1".
    serve.control->constraint_pieces = {{100, serve.control->output_pieces[0]},
                                        {101, serve.control->output_pieces[1]}};
    serve.Start();
    for (const auto& [route, format] : formats) {
      for (const bool stream : {false, true}) {
        CAPTURE(valid);
        CAPTURE(route->path);
        CAPTURE(stream);
        const auto ask = [&](std::string_view extra) {
          return serve.Post(route->path,
                            TextBody(*route, "1", 5, stream, extra));
        };
        const auto finish = route == &kChat ? "stop" : "completed";
        CHECK(ReadAnswer(*route, ask(""), stream) ==
              Answer{valid ? "{}" : "{x", "", finish});
        const auto reply = ask(format);
        const std::string_view refusal =
            "invalid token accepted by JSON constraint";
        if (valid) {
          CHECK(ReadAnswer(*route, reply, stream) == Answer{"{}", "", finish});
        } else {
          CHECK(reply.status == (stream ? 200 : 500));
          CHECK(reply.body.find(refusal) != std::string::npos);
        }
      }
    }
  }
}

/// The sampling the scheduler got for one request: the scripted model does not
/// sample, but the trace records it. Ends the server.
gufo::json::Value TracedSampling(Serve& serve, const TextRoute& route,
                                 std::string_view body) {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  const auto path = fs::temp_directory_path() /
                    ("gufo-backend-sampling-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  REQUIRE(!Trace::Open(path.string()).has_value());
  const auto reply = serve.Post(route.path, body);
  serve.http.reset();
  Trace::Close();
  CHECK(reply.status == 200);
  std::vector<gufo::json::Value> found;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      const auto record = gufo::json::parse(line);
      if (record.member_str("event") == "generation")
        found.push_back(*record.find("sampling"));
    }
  }
  fs::remove(path);
  REQUIRE(found.size() == 1);
  return found.front();
}

void CheckSampling(const gufo::json::Value& sampling,
                   const std::map<std::string, double>& expected) {
  for (const auto& [name, value] : expected) {
    CAPTURE(name);
    CHECK(sampling.find(name)->as_double() == doctest::Approx(value));
  }
}

TEST_CASE("CompletionsPassTheirSamplingOn") {
  Serve serve;
  serve.Start();
  const std::map<std::string, double> sent{{"temperature", 0.5},
                                           {"top_k", 4},
                                           {"top_p", 0.75},
                                           {"min_p", 0.125},
                                           {"seed", 9},
                                           {"frequency_penalty", 0.25},
                                           {"presence_penalty", 0.75},
                                           {"repeat_penalty", 1.5},
                                           {"repeat_last_n", 32}};
  std::string extra;
  for (const auto& [name, value] : sent) {
    std::ostringstream member;
    member << ",\"" << name << "\":" << value;
    extra += member.str();
  }
  CheckSampling(TracedSampling(serve, kCompletions,
                               TextBody(kCompletions, "1", 2, false, extra)),
                sent);
}

TEST_CASE("TheServersSamplingWinsOverTheModels") {
  for (const auto* route : {&kChat, &kCompletions}) {
    CAPTURE(route->path);
    Serve serve;
    gufo::sampling::TextSamplingValues model;
    model.temperature = 0.75F;
    model.top_k = 20;
    model.top_p = 0.5F;
    serve.control->sampling_defaults = {model, model, model};
    serve.Start();
    // The server sets the first two; an explicit zero counts as well.
    gufo::sampling::SamplingConfig config;
    config.temperature = 0.25F;
    config.top_k = 0;
    serve.backend->set_sampling_defaults(3, config,
                                         {.temperature = true, .top_k = true});
    const std::map<std::string, double> expected{
        {"temperature", 0.25}, {"top_k", 0}, {"top_p", 0.5}};
    CheckSampling(*serve.Get("/props")
                       .json()
                       .find("default_generation_settings")
                       ->find("params"),
                  expected);
    CheckSampling(TracedSampling(serve, *route, TextBody(*route, "1", 2)),
                  expected);
  }
}

TEST_CASE("ChatReturnsTheModelsToolCall") {
  Serve serve;
  serve.runner->tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
  serve.control->structured_output = true;
  serve.control->output_pieces = {"<tool_call>\n<function=weather>\n",
                                  "<parameter=city>\nRome\n</parameter>\n",
                                  "</function>\n</tool_call>"};
  for (std::uint32_t i = 0; i < 3; ++i)
    serve.control->constraint_pieces[100 + i] = serve.control->output_pieces[i];
  serve.Start();
  const std::string_view tools =
      R"(,"tools":[{"type":"function","function":{"name":"weather","parameters":)"
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])";
  for (const bool stream : {false, true}) {
    CAPTURE(stream);
    const auto reply =
        serve.Post(kChat.path, TextBody(kChat, "1", 6, stream, tools));
    REQUIRE(reply.status == 200);
    CHECK(ReadAnswer(kChat, reply, stream) == Answer{"", "", "tool_calls"});
    std::string name;
    std::string arguments;
    for (const auto& event :
         stream ? reply.events() : std::vector{reply.json()}) {
      const auto& choice = event.find("choices")->items().front();
      const auto* calls =
          choice.find(stream ? "delta" : "message")->find("tool_calls");
      if (calls == nullptr)
        continue;
      REQUIRE(calls->size() == 1);
      const auto* function = calls->items().front().find("function");
      Append(name, *function, "name");
      Append(arguments, *function, "arguments");
    }
    CHECK(name == "weather");
    CHECK(gufo::json::parse(arguments).dump() == R"({"city":"Rome"})");
  }
}

TEST_CASE("ClientsReadTheServersSizes") {
  Serve serve;
  serve.control->max_context = 96;
  serve.Start({.sessions = 2});
  const auto props = serve.Get("/props").json();
  CHECK(props.find("total_slots")->as_double() == 2);
  CHECK(props.find("default_generation_settings")->find("n_ctx")->as_double() ==
        96);
  const auto slots = serve.Get("/slots").json();
  REQUIRE(slots.size() == 2);
  for (const auto& slot : slots.items())
    CHECK(slot.find("n_ctx")->as_double() == 96);
  const auto counted =
      serve.Post("/v1/messages/count_tokens",
                 R"({"model":"scripted","messages":)"
                 R"([{"role":"user","content":"1 2 3 4 5"}]})");
  CHECK(counted.status == 200);
  CHECK(counted.body == R"({"input_tokens":5})");
  CHECK(serve.Post("/tokenize", R"({"content":"1 2 3"})").body ==
        R"({"tokens":[1,2,3]})");
}

TEST_CASE("WaitingClientsTakeTurns") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start();
  const std::string_view first = "X-Forwarded-For: 10.0.0.1\r\n";
  const std::string_view second = "X-Forwarded-For: 10.0.0.2\r\n";
  std::vector<std::future<Reply>> replies;
  const auto send = [&](std::string_view prompt, std::string_view client) {
    replies.push_back(std::async(std::launch::async, [&serve, prompt, client] {
      return serve.Post(kCompletions.path, TextBody(kCompletions, prompt, 1),
                        client);
    }));
  };
  send("1", first);
  serve.control->WaitForAdvance(1);
  const std::array<std::pair<std::string_view, std::string_view>, 5> waiting{
      {{"2", first}, {"3", first}, {"4", first}, {"5", second}, {"6", second}}};
  for (std::size_t i = 0; i < waiting.size(); ++i) {
    send(waiting[i].first, waiting[i].second);
    REQUIRE(Eventually([&] {
      return gufo::server::testing::RequestsDeferred() ==
             static_cast<std::int64_t>(i + 1);
    }));
  }
  serve.control->ReleaseAdvance();
  for (auto& reply : replies)
    CHECK(reply.get().status == 200);
  std::vector<TextRunnerToken> order;
  for (const auto& event : serve.control->Events())
    if (event.kind == EventKind::kPrefill)
      order.push_back(event.label);
  CHECK(order == std::vector<TextRunnerToken>{1, 2, 5, 3, 6, 4});
}

}  // namespace
