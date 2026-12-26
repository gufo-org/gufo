// Requests to rank 0 of a TP=2 pair of InferenceBackends. A request is opened
// on rank 0's runner, registered for rank 1's verdict, sent to rank 1 and only
// then scheduled; each case below ends one at another of these steps.
//
// Clients cannot cause every one of them. The cases marked "C++ interface" call
// the backend directly: rewrite them when the request path moves.

#include "src/serving/text/tp_serve.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/text_reply_test_support.hpp"
#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/text/inference_backend.hpp"

namespace {

using gufo::server::InferenceBackend;
using gufo::server::TpServePair;
using Request = std::shared_ptr<InferenceBackend::GenerationRequest>;

constexpr auto kTestTimeout = std::chrono::seconds{5};

bool Eventually(const std::function<bool()>& done) {
  const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
  while (!done()) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::yield();
  }
  return true;
}

ToyOptions Bytes() {
  ToyOptions options;
  options.byte_tokens = true;
  return options;
}

/// The reply to three tokens after the prompt "after".
const Answer kAfter{" t25; t17; t15;", "", "length"};

/// Two loaded backends, paired over loopback, with rank 1 executing.
class ServedPair {
public:
  /// At most `kOpen` requests may be open: one session and four waiting.
  static constexpr std::size_t kOpen = 5;

  explicit ServedPair(ToyOptions rank0 = Bytes(), ToyOptions rank1 = Bytes(),
                      std::size_t pending = kOpen - 1,
                      std::size_t pending_per_client = kOpen - 1)
      : runner0(std::make_shared<ToyRunner>(std::move(rank0))),
        runner1(std::make_shared<ToyRunner>(std::move(rank1))) {
    std::array<std::shared_ptr<TpServePair>, 2> pairs;
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      pairs[rank] = std::make_shared<TpServePair>();
      pairs[rank]->rank = rank;
      pairs[rank]->link = LinkOptions();
    }
    auto options = LinkOptions();
    std::array<std::string, 2> errors;
    const auto listener = gufo::server::TpBind(options, &errors[0]);
    REQUIRE_MESSAGE(listener != gufo::net::kInvalidSocket, errors[0]);
    options.port = gufo::net::LocalPort(listener);
    auto connected = std::async(std::launch::async, [&] {
      return TpControlChannel::Connect(options, &errors[1]);
    });
    pairs[0]->control = TpControlChannel::Accept(listener, options, &errors[0]);
    pairs[1]->control = connected.get();
    REQUIRE_MESSAGE((pairs[0]->control && pairs[1]->control),
                    (errors[0] + errors[1]));
    REQUIRE_MESSAGE(
        TpBulkSocket::Pair(&pairs[0]->bulk, &pairs[1]->bulk, &errors[0]),
        errors[0]);

    const gufo::server::TextSchedulerPolicy policy{
        .max_pending_requests = pending,
        .max_pending_requests_per_client = pending_per_client};
    backend0->set_tp_pair(pairs[0]);
    backend1_->set_tp_pair(pairs[1]);
    auto loaded = std::async(std::launch::async, [&] {
      return backend1_->load(runner1, &errors[1], 1, policy);
    });
    const bool served = backend0->load(runner0, &errors[0], 1, policy);
    REQUIRE_MESSAGE((loaded.get() && served), (errors[0] + errors[1]));
    worker_ = std::thread([this] {
      std::string error;
      goodbye_ = backend1_->run_tp_worker(&error);
    });
    // The name TextBody asks for.
    backend0->set_model_ids({"scripted"});
    http = std::make_unique<RunningServer>(gufo::server::HttpServerOptions{},
                                           false, "127.0.0.1", backend0);
  }
  ~ServedPair() {
    if (worker_.joinable())
      (void)Stop();
  }
  ServedPair(const ServedPair&) = delete;
  ServedPair& operator=(const ServedPair&) = delete;

  /// Ends the pair from rank 0; whether rank 1 stopped cleanly.
  bool Stop() {
    backend0->end_tp_pair();
    worker_.join();
    return goodbye_;
  }
  /// Rank 1 goes away, and rank 0 has seen it.
  void LoseRank1() {
    backend1_->stop_tp_worker();
    worker_.join();
    CHECK(!goodbye_);
    REQUIRE(Eventually([&] { return !Ready(); }));
  }

  [[nodiscard]] bool Ready() {
    return ParseReply(http->Send("GET /ready HTTP/1.1\r\n\r\n")).status == 200;
  }
  Reply Complete(std::string_view prompt, std::size_t max_tokens,
                 bool stream = false) {
    return ParseReply(
        http->Post("/v1/completions",
                   TextBody(kTextRoutes[1], prompt, max_tokens, stream)));
  }
  /// The C++ interface, for what no client can cause.
  Request Start(std::string_view prompt, std::size_t max_tokens,
                std::string_view client = "client",
                const std::vector<std::string>& stops = {}) {
    return backend0->start_complete(prompt, max_tokens, {}, {}, false, false,
                                    client, stops);
  }
  /// A request is served, by both ranks alike.
  void CheckServes(const std::string& what) {
    const auto before = runner0->Log().size();
    const auto reply = Complete("after", 3);
    REQUIRE(reply.status == 200);
    CHECK(ReadAnswer(kTextRoutes[1], reply, false) == kAfter);
    CHECK(runner0->Log().size() > before);
    CheckSameCalls(what);
  }
  void CheckSameCalls(const std::string& what) {
    CAPTURE(what);
    CHECK(runner0->Log() == runner1->Log());
    CHECK(Ready());
  }

  std::shared_ptr<InferenceBackend> backend0 =
      std::make_shared<InferenceBackend>();
  std::shared_ptr<ToyRunner> runner0;
  std::shared_ptr<ToyRunner> runner1;
  std::unique_ptr<RunningServer> http;

private:
  std::shared_ptr<InferenceBackend> backend1_ =
      std::make_shared<InferenceBackend>();
  std::thread worker_;
  bool goodbye_{false};
};

/// What `start` throws, or "none".
std::string Refusal(const std::function<void()>& start) {
  try {
    start();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "none";
}

void CheckRefused(const Reply& reply, int status, std::string_view code) {
  CHECK(reply.status == status);
  CHECK(reply.json().find("error")->member_str("code") == code);
}

/// Holds rank 0's prefills until `Open`.
class Gate {
public:
  std::function<void()> Hook() {
    return [this] {
      entered_.release();
      std::unique_lock lock(mutex_);
      CHECK(opened_.wait_for(lock, kTestTimeout, [&] { return open_; }));
    };
  }
  void WaitForEntry() { REQUIRE(entered_.try_acquire_for(kTestTimeout)); }
  void Open() {
    {
      const std::lock_guard lock(mutex_);
      open_ = true;
    }
    opened_.notify_all();
  }

private:
  std::counting_semaphore<> entered_{0};
  std::mutex mutex_;
  std::condition_variable opened_;
  bool open_{false};
};

TEST_CASE("PairServesConcurrentRequestsOnBothRanks") {
  ServedPair pair;
  std::vector<std::future<Reply>> replies;
  for (const bool stream : {false, true, false})
    replies.push_back(std::async(std::launch::async, [&pair, stream] {
      return pair.Complete("hello", 4, stream);
    }));
  for (auto& reply : replies)
    CHECK(reply.get().status == 200);
  CHECK(Count(pair.runner1->Log(), "prefill") >= 3);
  pair.CheckSameCalls("concurrent requests");
  CHECK(pair.Stop());
  CHECK(!pair.Ready());
}

TEST_CASE("PairRepliesCarryTheExactTextFinishAndUsage") {
  ServedPair pair;
  // The toy model ends a sequence of 40 tokens.
  const std::string prompt(36, 'a');
  struct Ends {
    std::string_view natural, limit, stop;
  };
  const std::array<Ends, 4> ends{{
      {"stop", "length", "stop"},
      {"stop", "length", "stop"},
      {"completed", "incomplete:max_output_tokens", ""},
      {"end_turn", "max_tokens", "stop_sequence:; t1"},
  }};
  for (std::size_t i = 0; i < kTextRoutes.size(); ++i) {
    const auto& route = kTextRoutes[i];
    for (const bool stream : {false, true}) {
      CAPTURE(route.path);
      CAPTURE(stream);
      const auto check = [&](std::size_t max_tokens, std::string extra,
                             std::string_view text, std::string_view finish,
                             double tokens) {
        if (stream && route.path.ends_with("completions"))
          extra += R"(,"stream_options":{"include_usage":true})";
        const auto reply = ParseReply(pair.http->Post(
            route.path, TextBody(route, prompt, max_tokens, stream, extra)));
        REQUIRE(reply.status == 200);
        CHECK(ReadAnswer(route, reply, stream) ==
              Answer{std::string(text), "", std::string(finish)});
        const auto usage = ReadReport(route, reply, stream).usage;
        const bool openai = route.path.ends_with("completions");
        CHECK(usage.find(openai ? "prompt_tokens" : "input_tokens")
                  ->as_double() == 36);
        CHECK(usage.find(openai ? "completion_tokens" : "output_tokens")
                  ->as_double() == tokens);
      };
      check(20, "", " t20; t8; t5; t12;", ends[i].natural, 4);
      check(3, "", " t20; t8; t5;", ends[i].limit, 3);
      // The stop sequence spans two pieces, the second of which is generated.
      if (!ends[i].stop.empty())
        check(20, StopAt(route, "; t1"), " t20; t8; t5", ends[i].stop, 4);
    }
  }
  pair.CheckSameCalls("exact replies");
}

// Rank 1 samples too, so sampling it did not get shows as a disagreement
// between the ranks.
TEST_CASE("BothRanksSampleAlike") {
  ServedPair pair;
  const auto& route = kTextRoutes[1];
  const auto reply = ParseReply(pair.http->Post(
      route.path,
      TextBody(route, "sampled", 12, false, R"(,"temperature":2,"seed":7)")));
  CHECK(reply.status == 200);
  pair.CheckSameCalls("a sampled request");
}

TEST_CASE("AChatsReasoningEndsAtItsBudget") {
  auto options = Bytes();
  options.reasons = true;
  const auto backend = std::make_shared<InferenceBackend>();
  std::string error;
  REQUIRE_MESSAGE(
      backend->load(std::make_shared<ToyRunner>(options), &error, 1, {}),
      error);
  backend->set_model_ids({"scripted"});
  RunningServer host({}, false, "127.0.0.1", backend);
  ServedPair pair(options, options);
  const auto& chat = kTextRoutes[0];
  for (auto* server : {&host, pair.http.get()}) {
    for (const bool stream : {false, true}) {
      CAPTURE(server == &host);
      CAPTURE(stream);
      const auto ask = [&](std::string_view extra) {
        const auto reply = ParseReply(
            server->Post(chat.path, TextBody(chat, "hello", 5, stream, extra)));
        CAPTURE(reply.body);
        CHECK(reply.status == 200);
        return ReadAnswer(chat, reply, stream);
      };
      // Buffered replies trim the reasoning; streams send it as written.
      const std::string space = stream ? " " : "";
      CHECK(ask("") == Answer{"", space + "t8; t5; t12; t6; t20;", "length"});
      CHECK(ask(R"(,"thinking_budget_tokens":2)") ==
            Answer{" t15; t30;", space + "t8; t5;", "length"});
    }
  }
  pair.CheckSameCalls("a reasoning budget");
}

TEST_CASE("Rank1HearsNothingOfRequestsRank0Refuses") {
  ServedPair pair;
  const std::string longest(255, 'a');
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CheckRefused(pair.Complete(longest + "a", 1), 400,
                 "context_length_exceeded");
  CHECK(pair.runner1->Log().empty());
  pair.CheckServes("prompts past the context");
  // The longest prompt leaves room for one token, whatever was asked.
  CHECK(pair.Complete(longest, 9).status == 200);
  pair.CheckSameCalls("the longest prompt");
}

TEST_CASE("RequestsPastTheOpenLimitAreRefusedBeforeRank1") {
  Gate gate;
  auto options = Bytes();
  options.prefill_hook = gate.Hook();
  ServedPair pair(options, Bytes(), 0, 0);
  auto held =
      std::async(std::launch::async, [&] { return pair.Complete("after", 3); });
  gate.WaitForEntry();
  for (int i = 0; i < 3; ++i)
    CheckRefused(pair.Complete("other", 1), 429, "queue_full");
  gate.Open();
  CHECK(ReadAnswer(kTextRoutes[1], held.get(), false) == kAfter);
  pair.CheckServes("a full pair");
}

// More failures than requests may be open: one that kept its place, its
// registration or its opening on rank 0's runner would refuse the next.
TEST_CASE("RequestsThatFailToRegisterLeaveNothingOpen") {
  ServedPair pair;
  pair.CheckServes("before the loss");
  pair.LoseRank1();
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto reply = pair.Complete("lost", 1);
    CAPTURE(reply.body);
    CHECK(reply.status == 500);
    CHECK(reply.body.find("TP response registration failed: ") !=
          std::string::npos);
  }
  CHECK(Count(pair.runner0->Log(), "prefill") == 2);
}

// C++ interface: a client's name over HTTP is its address.
TEST_CASE("RequestsThatFailToSendLeaveNothingOpen") {
  ServedPair pair;
  // The control protocol carries client names of up to 4,096 bytes.
  const std::string client(4097, 'c');
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CHECK(Refusal([&] { (void)pair.Start("unsent", 1, client); }) ==
          "TP worker command failed: TP control request is invalid");
  CHECK(pair.runner0->Log().empty());
  pair.CheckServes("unsent commands");
  CHECK(pair.Stop());
}

// C++ interface: over HTTP an empty stop sequence is refused before the
// backend. A client's full queue, below, takes the same way back.
TEST_CASE("RequestsTheSchedulerRefusesEndOnRank1") {
  ServedPair pair;
  // Rank 1 knows the request by the time rank 0's scheduler reads the stops.
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CHECK(Refusal([&] { (void)pair.Start("refused", 1, "client", {""}); }) !=
          "none");
  CHECK(pair.runner1->Log().empty());
  pair.CheckServes("refused by the scheduler");
  CHECK(pair.Stop());
}

TEST_CASE("AClientsFullQueueAnswers429AndKeepsThePair") {
  ServedPair pair(Bytes(), Bytes(), ServedPair::kOpen - 1, 0);
  // The scheduler asks between two model calls, so this holds the session
  // while rank 0 can still end other requests on rank 1. Only this request
  // uses the C++ interface.
  Gate gate;
  const auto hold = gate.Hook();
  const auto held =
      pair.backend0->start_complete("held", 2, {}, [&, once = false]() mutable {
        if (!pair.runner0->Log().empty() && !std::exchange(once, true))
          hold();
        return false;
      });
  gate.WaitForEntry();
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CheckRefused(pair.Complete("hello", 2), 429, "client_queue_full");
  gate.Open();
  CHECK(held->Wait().tokens.size() == 2);
  pair.CheckServes("a client's full queue");
}

TEST_CASE("ClientsThatLeaveEndOnBothRanks") {
  ServedPair pair;
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto body = TextBody(kTextRoutes[1], "leaving", 30, i % 2 == 0);
    const auto request = "POST /v1/completions HTTP/1.1\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\n\r\n" + body;
    const auto socket = pair.http->Connect();
    CHECK(gufo::net::SendNoSignal(socket, request.data(), request.size()) ==
          static_cast<std::ptrdiff_t>(request.size()));
    gufo::net::CloseSocket(socket);
  }
  CHECK(Eventually([] {
    return gufo::server::testing::RequestsProcessing() == 0 &&
           gufo::server::testing::RequestsDeferred() == 0;
  }));
  pair.CheckServes("clients that left");
  CHECK(pair.Stop());
}

// C++ interface: the routes read every request they start.
TEST_CASE("RequestsNobodyReadsEndOnBothRanks") {
  ServedPair pair;
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    pair.Start("dropped", 30).reset();
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto request = pair.Start("cancelled", 200);
    request->Cancel();
    CHECK(request->Wait().tokens.size() < 200);
  }
  pair.CheckServes("dropped requests");
  CHECK(pair.Stop());
}

TEST_CASE("AModelFailureOnRank0EndsThePair") {
  std::atomic<bool> fail{true};
  auto options = Bytes();
  options.advance_hook = [&] {
    if (fail)
      throw std::runtime_error("rank 0 broke");
  };
  ServedPair pair(options);
  const auto reply = pair.Complete("hello", 3);
  CHECK(reply.status == 500);
  CHECK(reply.body.find("rank 0 broke") != std::string::npos);
  // The ranks may no longer hold the same state, so the pair serves nothing
  // more.
  fail = false;
  CHECK(!pair.Ready());
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CHECK(pair.Complete("later", 1).status == 500);
}

TEST_CASE("RequestsTheRanksDisagreeOnFailAlone") {
  auto diverging = Bytes();
  // After the five tokens of the prompt and two of the output.
  diverging.diverge_at = 7;
  ServedPair pair(Bytes(), diverging);
  const auto reply = pair.Complete("hello", 5);
  CHECK(reply.status == 500);
  CHECK(reply.body.find("TP worker failed: ") != std::string::npos);
  CHECK(pair.Ready());
  CHECK(pair.Complete("hello", 5).status == 200);
  CHECK(pair.Stop());
}

}  // namespace
