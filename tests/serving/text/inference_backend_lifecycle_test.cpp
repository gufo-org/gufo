// Clients that leave, and settings that change, while requests run.

#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

namespace net = gufo::net;

/// A client that sends its request and leaves when `Leave` is called.
class LeavingClient {
public:
  LeavingClient(Serve& serve, const TextRoute& route, std::string_view prompt,
                std::size_t max_tokens, bool stream)
      : socket_(serve.http->Connect()) {
    const auto request =
        Serve::Request(route.path, TextBody(route, prompt, max_tokens, stream));
    const auto sent =
        net::SendNoSignal(socket_, request.data(), request.size());
    REQUIRE(sent == static_cast<std::ptrdiff_t>(request.size()));
  }
  ~LeavingClient() { Leave(); }
  LeavingClient(const LeavingClient&) = delete;
  LeavingClient& operator=(const LeavingClient&) = delete;

  void Leave() {
    if (std::exchange(connected_, false))
      net::CloseSocket(socket_);
  }

private:
  net::Socket socket_;
  bool connected_{true};
};

/// The scheduler holds no request, running or queued.
bool Idle() {
  return gufo::server::testing::RequestsProcessing() == 0 &&
         gufo::server::testing::RequestsDeferred() == 0;
}

/// The next request gets the session and its own output.
void CheckServes(Serve& serve, const TextRoute& route) {
  const auto reply = serve.Post(route.path, TextBody(route, "5", 2));
  CHECK(reply.status == 200);
  CHECK(reply.body.find("500501") != std::string::npos);
}

TEST_CASE("AClientThatLeavesTheQueueNeverRuns") {
  using gufo::server::testing::RequestsDeferred;
  using gufo::server::testing::RequestsProcessing;
  for (const auto& route : kTextRoutes) {
    for (const bool stream : {false, true}) {
      CAPTURE(route.path);
      CAPTURE(stream);
      Serve serve;
      // The running request decodes until its client leaves too.
      serve.control->max_context = 1U << 20U;
      serve.control->advance_delay_us = 100;
      serve.Start();
      LeavingClient running(serve, route, "1", 1U << 19U, stream);
      CHECK(Eventually([&] { return Prefilled(*serve.control, 1); }));
      LeavingClient queued(serve, route, "2", 2, stream);
      CHECK(Eventually([] { return RequestsDeferred() == 1; }));
      queued.Leave();
      CHECK(Eventually([] { return RequestsDeferred() == 0; }));
      CHECK(RequestsProcessing() == 1);
      running.Leave();
      CHECK(Eventually(Idle));
      CheckServes(serve, route);
      CHECK(!Prefilled(*serve.control, 2));
    }
  }
}

TEST_CASE("AClientThatLeavesStopsItsPrefill") {
  for (const auto& route : kTextRoutes) {
    for (const bool stream : {false, true}) {
      CAPTURE(route.path);
      CAPTURE(stream);
      Serve serve;
      std::binary_semaphore entered{0};
      std::atomic<bool> stopped{false};
      serve.control->prefill_capacity = 1;
      serve.control->poll_during_prefill =
          [&](const TextRunnerState::CancellationCheck& cancelled) {
            if (stopped)
              return;
            entered.release();
            stopped = cancelled && Eventually(cancelled);
          };
      serve.Start();
      LeavingClient client(serve, route, "2 1 1 1", 2, stream);
      REQUIRE(entered.try_acquire_for(kTestTimeout));
      client.Leave();
      CHECK(Eventually(Idle));
      CHECK(stopped);
      const auto events = serve.control->Events();
      CHECK(std::ranges::count(events, EventKind::kPrefill, &Event::kind) == 1);
      CheckServes(serve, route);
    }
  }
}

TEST_CASE("AClientThatLeavesStopsItsDecode") {
  for (const auto& route : kTextRoutes) {
    for (const bool stream : {false, true}) {
      CAPTURE(route.path);
      CAPTURE(stream);
      Serve serve;
      std::binary_semaphore entered{0};
      std::atomic<bool> stopped{false};
      serve.runner->before_advance = [&](TextRunnerToken label,
                                         const auto& cancelled) {
        if (label != 2)
          return;
        entered.release();
        stopped = cancelled && Eventually(cancelled);
      };
      serve.Start();
      const auto generated = gufo::server::testing::TotalGenTokens();
      LeavingClient client(serve, route, "2", 100, stream);
      REQUIRE(entered.try_acquire_for(kTestTimeout));
      client.Leave();
      CHECK(Eventually(Idle));
      CHECK(stopped);
      CHECK(gufo::server::testing::TotalGenTokens() == generated + 1);
      CheckServes(serve, route);
    }
  }
}

// The routes submit first and wait later; a request may end in between. No
// client can time this, so it uses the C++ interface: rewrite it when the
// request path moves.
TEST_CASE("ARequestMayEndBeforeItsFirstRead") {
  Serve serve;
  serve.control->block_prefill_label = 2;
  serve.Start({.policy = {.max_pending_requests_per_client = 16}});
  const auto submit = [&](std::string_view prompt, bool chat, bool stream) {
    if (!chat)
      return serve.backend->start_complete(prompt, 100, {}, {}, stream);
    ChatRequest request;
    request.messages.emplace_back(gufo::ext::ChatRole::kUser,
                                  std::string(prompt));
    return serve.backend->start_chat(request, 100, {}, {}, stream);
  };
  // Holds the session, so the requests below end while queued.
  auto running = submit("2", false, false);
  serve.control->WaitForPrefill(2);
  std::vector<std::shared_ptr<InferenceBackend::GenerationRequest>> cancelled;
  for (const bool chat : {false, true}) {
    for (const bool stream : {false, true}) {
      // Dropped without a read.
      submit("3", chat, stream).reset();
      cancelled.push_back(submit("4", chat, stream));
      cancelled.back()->Cancel();
    }
  }
  running->Cancel();
  serve.control->ReleasePrefill();
  CHECK(running->Wait().cancelled);
  for (const auto& request : cancelled) {
    const auto result = request->Wait();
    CHECK(result.cancelled);
    CHECK(result.tokens.empty());
  }
  CHECK(Eventually(Idle));
  CHECK(!Prefilled(*serve.control, 3));
  CHECK(!Prefilled(*serve.control, 4));
  CheckServes(serve, kTextRoutes[0]);
}

// Also on the C++ interface, to be rewritten with it.
TEST_CASE("AFinishedRequestKeepsItsResultForALateRead") {
  Serve serve;
  serve.Start();
  auto late = serve.backend->start_complete("2", 3, {});
  auto stream = serve.backend->start_complete("3", 3, {}, {}, true);
  CHECK(serve.backend->start_complete("4", 1, {})->Wait().tokens ==
        ExpectedTokens(4, 1));
  CHECK(late->Wait().text == "200201202");
  std::string pieces;
  (void)stream->Wait([&](const gufo::server::TokenPiece& piece) {
    pieces += piece.text;
    return true;
  });
  CHECK(pieces == "300301302");
}

TEST_CASE("SettingsChangeOnlyLaterRequests") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start();
  gufo::sampling::SamplingConfig sampling;
  serve.backend->set_model_ids({"first"});
  serve.backend->set_sampling_defaults(2, sampling);
  serve.backend->set_served_artifact("/models/first.gguf", "build-1");
  const auto unlimited = [&](std::string_view model, std::string_view prompt) {
    return serve.Post("/v1/chat/completions",
                      R"({"model":")" + std::string(model) +
                          R"(","messages":[{"role":"user","content":")" +
                          std::string(prompt) + "\"}]}");
  };
  auto running =
      std::async(std::launch::async, [&] { return unlimited("first", "1"); });
  serve.control->WaitForAdvance(1);
  auto queued =
      std::async(std::launch::async, [&] { return unlimited("first", "2"); });
  CHECK(Eventually(
      [] { return gufo::server::testing::RequestsDeferred() == 1; }));

  serve.backend->set_model_ids({"second", "alias"});
  serve.backend->set_sampling_defaults(3, sampling);
  serve.backend->set_served_artifact("/models/second.gguf", "build-2");
  gufo::ReasoningOptions reasoning;
  reasoning.enabled = false;
  serve.backend->set_reasoning_defaults(reasoning);

  CHECK(serve.backend->model_id() == "second");
  CHECK(serve.backend->model_ids() ==
        std::vector<std::string>{"second", "alias"});
  CHECK(serve.backend->model_path() == "/models/second.gguf");
  CHECK(serve.backend->build_info() == "build-2");
  CHECK(serve.backend->reasoning_defaults().enabled == false);
  CHECK(serve.backend->sampling_defaults().max_tokens == 3);
  const auto models = serve.Get("/v1/models").body;
  CHECK(models.find("second") != std::string::npos);
  CHECK(models.find("first") == std::string::npos);

  serve.control->ReleaseAdvance();
  const auto tokens = [](const Reply& reply) {
    REQUIRE(reply.status == 200);
    return reply.json().find("usage")->member_size("completion_tokens");
  };
  CHECK(tokens(running.get()) == 2);
  CHECK(tokens(queued.get()) == 2);
  CHECK(tokens(unlimited("alias", "3")) == 3);
  CHECK(unlimited("first", "3").status == 404);
}

TEST_CASE("AReloadServesNewRequestsAndFinishesOldOnes") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start();
  auto running = std::async(std::launch::async, [&] {
    return serve.Post(kTextRoutes[0].path, TextBody(kTextRoutes[0], "1", 3));
  });
  serve.control->WaitForAdvance(1);

  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto runner = std::make_shared<ScriptedRunner>(control);
  runner->name = "reloaded";
  std::string error;
  REQUIRE_MESSAGE(serve.backend->load(runner, &error), error);
  CHECK(serve.backend->model_id() == "reloaded");
  const auto reply = serve.Post(
      "/v1/completions", R"({"model":"reloaded","prompt":"2","max_tokens":2})");
  CHECK(reply.status == 200);
  CHECK(Prefilled(*control, 2));
  CHECK(!Prefilled(*serve.control, 2));

  // A load that fails leaves the loaded model serving.
  CHECK(!serve.backend->load(std::shared_ptr<gufo::ext::TextModelRunner>(),
                             &error));
  CHECK(serve.backend->model_id() == "reloaded");

  serve.control->ReleaseAdvance();
  const auto old = running.get();
  CHECK(old.status == 200);
  CHECK(old.body.find("100101102") != std::string::npos);
}

TEST_CASE("AdaptersChangeOnlyLaterRequests") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start({.lora = {{{"a", 1}, {"b", 1}}, false}});
  // At scale 1, "a" adds 20 to every token and "b" 40.
  const auto ask = [&](const TextRoute& route, std::string_view prompt,
                       std::string_view extra = {}) {
    return serve.Post(route.path, TextBody(route, prompt, 2, false, extra));
  };
  const auto replace = [&](std::string_view body) {
    CHECK(serve.Post("/lora-adapters", body).status == 200);
  };
  replace(R"([{"id":0,"scale":1}])");
  auto running =
      std::async(std::launch::async, [&] { return ask(kTextRoutes[0], "1"); });
  serve.control->WaitForAdvance(1);
  std::vector<std::future<Reply>> queued;
  for (const auto& route : kTextRoutes) {
    const auto count = static_cast<std::int64_t>(queued.size()) + 1;
    queued.push_back(std::async(std::launch::async,
                                [&ask, &route] { return ask(route, "2"); }));
    CHECK(Eventually(
        [&] { return gufo::server::testing::RequestsDeferred() == count; }));
  }
  replace(R"([{"id":1,"scale":1}])");
  serve.control->ReleaseAdvance();
  const auto wrote = [](const Reply& reply, std::string_view text) {
    CAPTURE(reply.body);
    CHECK(reply.status == 200);
    CHECK(reply.body.find(text) != std::string::npos);
  };
  wrote(running.get(), "120121");
  for (auto& reply : queued)
    wrote(reply.get(), "220221");
  for (const auto& route : kTextRoutes)
    wrote(ask(route, "2"), "240241");
  wrote(ask(kTextRoutes[1], "2", R"(,"lora":[{"id":0,"scale":3}])"), "260261");
  replace("[]");
  wrote(ask(kTextRoutes[0], "2"), "200201");
}

// For the thread sanitizer: every setter against requests on every route.
// The record that the routes read follows each setting on its own.
TEST_CASE("EachSettingReachesTheRoutes") {
  Serve serve;
  serve.control->sampling_defaults =
      gufo::sampling::TextSamplingDefaults{.thinking_unspecified = {.top_k = 1},
                                           .thinking_enabled = {.top_k = 2},
                                           .thinking_disabled = {.top_k = 3}};
  serve.Start();
  serve.backend->set_sampling_defaults(5, {}, {});
  const auto props = [&serve](std::string_view text) {
    const auto body = serve.Get("/props").body;
    CAPTURE(body);
    CAPTURE(text);
    CHECK(body.find(text) != std::string::npos);
  };
  props(R"("top_k":1,)");
  props(R"("max_tokens":5,)");
  props(R"("vision":false)");
  serve.backend->set_reasoning_defaults({.enabled = true});
  props(R"("top_k":2,)");
  serve.backend->set_reasoning_defaults({.enabled = false});
  props(R"("top_k":3,)");
  serve.backend->set_served_artifact("/models/a.gguf", "build-a");
  props(R"("model_path":"/models/a.gguf","build_info":"build-a")");
  serve.backend->set_model_ids({"named", "alias"});
  props(R"("model":"named")");
  CHECK(serve.Get("/v1/models").body.find("\"alias\"") != std::string::npos);
}

TEST_CASE("SettingsMayChangeAtAnyTime") {
  Serve serve;
  serve.Start({.sessions = 2, .lora = {{{"a", 1}}, false}});
  const auto change = [&serve](bool odd) {
    serve.backend->set_model_ids(
        odd ? std::vector<std::string>{"scripted", "odd", "odd-alias"}
            : std::vector<std::string>{"scripted", "even", "even-alias"});
    serve.backend->set_sampling_defaults(odd ? 1 : 2, {});
    serve.backend->set_served_artifact(odd ? "/odd" : "/even", "build");
    serve.backend->set_reasoning_defaults({.enabled = odd});
    const gufo::ext::TextLoraScale scale{0, odd ? 1.0F : 0.0F};
    serve.backend->replace_lora(std::span(&scale, 1));
  };
  // The clients may ask before the thread runs.
  change(false);
  std::atomic<bool> done{false};
  std::thread settings([&] {
    for (bool odd = true; !done; odd = !odd)
      change(odd);
  });
  std::vector<std::future<void>> clients;
  for (const auto& route : kTextRoutes) {
    clients.push_back(std::async(std::launch::async, [&serve, &route] {
      for (std::size_t round = 0; round < 10; ++round) {
        const auto reply = serve.Post(route.path, TextBody(route, "7", 2));
        CHECK(reply.status == 200);
        const bool stock = reply.body.find("700701") != std::string::npos;
        const bool adapted = reply.body.find("720721") != std::string::npos;
        CHECK(stock != adapted);
      }
    }));
  }
  // Each reply shows one version of a setting, never parts of two.
  clients.push_back(std::async(std::launch::async, [&serve] {
    const auto chat = [&serve](std::string_view model) {
      return serve.Post("/v1/chat/completions",
                        R"({"model":")" + std::string(model) +
                            R"(","messages":[{"role":"user","content":"7"}]})");
    };
    for (std::size_t round = 0; round < 30; ++round) {
      const auto models = serve.Get("/v1/models").body;
      const auto lists = [&models](std::string_view name) {
        return models.find("\"" + std::string(name) + "\"") !=
               std::string::npos;
      };
      CHECK(lists("scripted"));
      CHECK(lists("odd") == lists("odd-alias"));
      CHECK(lists("even") == lists("even-alias"));
      CHECK(lists("odd") != lists("even"));
      const auto reply = chat("scripted");
      REQUIRE(reply.status == 200);
      const auto tokens =
          reply.json().find("usage")->member_size("completion_tokens");
      CHECK((tokens == 1 || tokens == 2));
      const auto named = chat("odd-alias").status;
      CHECK((named == 200 || named == 404));
    }
  }));
  for (auto& client : clients)
    client.get();
  done = true;
  settings.join();
}

}  // namespace
