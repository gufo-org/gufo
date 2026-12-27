// What the server says about its requests: the log line of a whole request,
// and /slots and /props while requests wait, run and end.

#include <map>
#include <regex>

#include "tests/serving/text/inference_backend_golden_support.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

/// Reports n-gram rows that grow with every read.
class NgramRunner final : public ScriptedRunner {
public:
  using ScriptedRunner::ScriptedRunner;
  [[nodiscard]] gufo::ext::TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override {
    const auto rows = RequireFakeState(state).position;
    return {.rows = 100 * rows,
            .dedup_rows = 10 * rows,
            .cache_hits = 7 * rows,
            .disk_reads = 3 * rows};
  }
};

/// The completed lines of `log` in the order the requests came, without what
/// differs from run to run. A line may follow the next request's reply.
std::string Completed(const std::string& log) {
  static const std::regex kTimes(R"((_ms|_tps|_mib|ledger_bytes)=[0-9.]+)");
  static const std::regex kId("request=r([0-9]+)");
  std::map<int, std::string> lines;
  std::istringstream in(log);
  for (std::string line; std::getline(in, line);) {
    if (line.find(" event=completed ") == std::string::npos)
      continue;
    std::smatch id;
    REQUIRE(std::regex_search(line, id, kId));
    const int number = std::stoi(id[1]);
    line = std::regex_replace(line.substr(line.find('[')), kTimes, "$1=#");
    lines[number] = "  " + std::regex_replace(line, kId, "request=#") + '\n';
  }
  std::string text;
  for (const auto& [number, line] : lines)
    text += line;
  return text;
}

/// The log lines of what `during` asks of a server that `setup` configures.
std::string Logged(const std::function<void(Serve&)>& setup,
                   const std::function<void(Serve&)>& during,
                   const ServeOptions& options = {}) {
  const CapturedLog log;
  {
    Serve serve;
    setup(serve);
    serve.Start(options);
    during(serve);
  }
  return Completed(log.text());
}

TEST_CASE("TheLogLineOfAWholeRequest") {
  std::ostringstream actual;
  const auto nothing = [](Serve&) {};
  const auto record = [&](std::string_view what, const auto& setup,
                          const auto& during) {
    actual << "=== " << what << '\n' << Logged(setup, during);
  };
  const auto every = [](std::string_view prompt, std::size_t max_tokens,
                        int status = 200) {
    return [=](Serve& serve) {
      for (const auto& route : kTextRoutes)
        for (const bool stream : {false, true})
          CHECK(
              serve
                  .Post(route.path, TextBody(route, prompt, max_tokens, stream))
                  .status == status);
    };
  };
  record("the token limit", nothing, every("7 1 2", 3));
  record("/completion", nothing, [](Serve& serve) {
    CHECK(serve.Post("/completion", R"({"prompt":"7 1 2","n_predict":3})")
              .status == 200);
  });
  record(
      "the model's end", [](Serve& serve) { serve.control->stop_after = 2; },
      every("7 1 2", 9));
  record(
      "drafts and copies",
      [](Serve& serve) {
        serve.control->multi_token_decode = true;
        serve.control->output_pieces = {"a", "b", "c", "d", "e"};
      },
      every("7 1 2", 10));
  record(
      "n-gram rows",
      [](Serve& serve) {
        serve.runner = std::make_shared<NgramRunner>(serve.control);
      },
      every("7 1 2", 3));
  record(
      "a stop sequence",
      [](Serve& serve) {
        serve.control->output_pieces = {"one", "two", "three"};
      },
      [](Serve& serve) {
        for (const auto& route : kTextRoutes)
          if (route.path != "/v1/responses")
            CHECK(serve
                      .Post(route.path, TextBody(route, "7", 9, false,
                                                 StopAt(route, "two")))
                      .status == 200);
      });
  record(
      "a prompt sent twice",
      [](Serve& serve) { serve.control->snapshots = true; },
      [](Serve& serve) {
        for (int i = 0; i < 2; ++i)
          CHECK(serve
                    .Post(kTextRoutes[1].path,
                          TextBody(kTextRoutes[1], "7 1 2", 1))
                    .status == 200);
      });
  record(
      "a refused prompt", [](Serve& serve) { serve.control->max_context = 3; },
      every("7 1 2", 1, 400));
  record(
      "a failure while preparing",
      [](Serve& serve) {
        serve.runner->prepare = [] { throw std::runtime_error("broke"); };
      },
      every("7", 1, 500));
  record(
      "a failure in decode",
      [](Serve& serve) {
        serve.runner->before_advance = [](TextRunnerToken, const auto&) {
          throw std::runtime_error("broke");
        };
      },
      [](Serve& serve) {
        for (const auto& route : kTextRoutes) {
          CHECK(serve.Post(route.path, TextBody(route, "7", 3)).status == 500);
          CHECK(serve.Post(route.path, TextBody(route, "7", 3, true)).status ==
                200);
        }
      });
  CheckGolden("inference_backend_log.golden", actual.str());
}

/// One slot a line, then the properties; times and task numbers are masked.
std::string State(Serve& serve) {
  static const std::regex kTimes(
      R"re("(prompt_ms|predicted_ms)":[0-9.e+-]+)re");
  static const std::regex kTask(R"re("(id_task|task_id)":[0-9]+)re");
  std::ostringstream state;
  const auto slots = serve.Get("/slots").json();
  for (const auto& slot : slots.items()) {
    const auto line = std::regex_replace(slot.dump(), kTimes, R"("$1":"#")");
    state << "  " << std::regex_replace(line, kTask, R"("$1":"#")") << '\n';
  }
  state << "  " << serve.Get("/props").body << '\n';
  return state.str();
}

TEST_CASE("SlotsAndPropsFollowTheRequests") {
  using gufo::server::testing::RequestsDeferred;
  using gufo::server::testing::RequestsProcessing;
  std::ostringstream actual;
  const auto& route = kTextRoutes[1];
  for (const bool shared : {false, true}) {
    Serve serve;
    if (shared)
      serve.control->shared_full_sessions = 1;
    serve.control->max_context = 2048;
    serve.control->multi_token_decode = true;
    serve.control->block_prefill_label = 1;
    serve.control->block_advance_label = 1;
    // In its second round of three tokens.
    serve.control->block_advance_at = 4;
    serve.Start({.sessions = 2});
    const auto say = [&](std::string_view when) {
      actual << "=== " << when << (shared ? ", shared state" : "") << '\n'
             << State(serve);
    };
    say("idle");
    auto running = std::async(std::launch::async, [&] {
      return serve.Post(route.path, TextBody(route, "1 2 3", 8));
    });
    serve.control->WaitForPrefill(1);
    say("in prefill");
    // It takes the other session once the prefill lets the scheduler go on.
    auto waiting = std::async(std::launch::async, [&] {
      return serve.Post(route.path, TextBody(route, "4 5", 8));
    });
    CHECK(Eventually([] { return RequestsDeferred() == 1; }));
    say("in prefill, one waits");
    serve.control->ReleasePrefill();
    serve.control->WaitForAdvance(1);
    say("in decode beside another");
    serve.control->ReleaseAdvance();
    CHECK(running.get().status == 200);
    CHECK(waiting.get().status == 200);
    CHECK(Eventually(
        [] { return RequestsProcessing() == 0 && RequestsDeferred() == 0; }));
    say("ended");
  }
  CheckGolden("inference_backend_slots.golden", actual.str());
}

}  // namespace
