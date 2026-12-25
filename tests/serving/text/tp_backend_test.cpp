// Requests to rank 0 of a TP=2 pair of InferenceBackends. A request is opened
// on rank 0's runner, registered for rank 1's verdict, sent to rank 1 and only
// then scheduled; each case below ends one at another of these steps.

#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/tp_serve.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

using gufo::server::InferenceBackend;
using gufo::server::TextGenerationError;
using gufo::server::TextGenerationErrorCode;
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
    REQUIRE(Eventually([&] { return !backend0->tp_failure().empty(); }));
  }

  Request Start(std::string_view prompt, std::size_t max_tokens,
                std::string_view client = "client",
                const std::vector<std::string>& stops = {}) {
    return backend0->start_complete(prompt, max_tokens, {}, {}, false, false,
                                    client, stops);
  }
  /// A request is served, by both ranks alike.
  void CheckServes(const std::string& what) {
    const auto before = runner0->Log().size();
    CHECK(Start("after", 3)->Wait().tokens.size() == 3);
    CHECK(runner0->Log().size() > before);
    CheckSameCalls(what);
  }
  void CheckSameCalls(const std::string& what) {
    CAPTURE(what);
    CHECK(runner0->Log() == runner1->Log());
    CHECK(backend0->tp_failure().empty());
    CHECK(backend0->ready());
  }

  std::shared_ptr<InferenceBackend> backend0 =
      std::make_shared<InferenceBackend>();
  std::shared_ptr<ToyRunner> runner0;
  std::shared_ptr<ToyRunner> runner1;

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

std::string Completion(std::string_view prompt, std::size_t max_tokens,
                       bool stream = false) {
  return R"({"prompt":")" + std::string(prompt) +
         "\",\"max_tokens\":" + std::to_string(max_tokens) +
         (stream ? R"(,"stream":true})" : "}");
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

TEST_CASE("PairServesHttpRequestsOnBothRanks") {
  ServedPair pair;
  RunningServer http({}, false, "127.0.0.1", pair.backend0);
  std::vector<std::future<std::string>> replies;
  for (const bool stream : {false, true, false})
    replies.push_back(std::async(std::launch::async, [&http, stream] {
      return http.Post("/v1/completions", Completion("hello", 4, stream));
    }));
  for (auto& reply : replies)
    ExpectStatus(reply.get(), 200);
  CHECK(Count(pair.runner1->Log(), "prefill") >= 3);
  pair.CheckSameCalls("concurrent requests");
  CHECK(pair.Stop());
  CHECK(!pair.backend0->ready());
}

TEST_CASE("Rank1HearsNothingOfRequestsRank0Refuses") {
  ServedPair pair;
  const std::string longest(255, 'a');
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CHECK_THROWS_AS((void)pair.Start(longest + "a", 1),
                    gufo::core::PromptTooLong);
  CHECK(pair.runner1->Log().empty());
  pair.CheckServes("prompts past the context");
  // The longest prompt leaves room for one token, whatever was asked.
  CHECK(pair.Start(longest, 9)->Wait().tokens.size() <= 1);
  pair.CheckSameCalls("the longest prompt");
}

TEST_CASE("RequestsPastTheOpenLimitAreRefusedBeforeRank1") {
  Gate gate;
  auto options = Bytes();
  options.prefill_hook = gate.Hook();
  ServedPair pair(options, Bytes(), 0, 0);
  const auto held = pair.Start("held", 2);
  gate.WaitForEntry();
  for (int i = 0; i < 3; ++i) {
    try {
      (void)pair.Start("other", 1);
      FAIL("accepted a second request");
    } catch (const TextGenerationError& error) {
      CHECK(error.code() == TextGenerationErrorCode::kQueueFull);
    }
  }
  gate.Open();
  CHECK(held->Wait().tokens.size() == 2);
  pair.CheckServes("a full pair");
}

// More failures than requests may be open: one that kept its place, its
// registration or its opening on rank 0's runner would refuse the next.
TEST_CASE("RequestsThatFailToRegisterLeaveNothingOpen") {
  ServedPair pair;
  pair.CheckServes("before the loss");
  pair.LoseRank1();
  CHECK(!pair.backend0->ready());
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto refusal = Refusal([&] { (void)pair.Start("lost", 1); });
    CAPTURE(refusal);
    CHECK(refusal.starts_with("TP response registration failed: "));
  }
  CHECK(Count(pair.runner0->Log(), "prefill") == 2);
  RunningServer http({}, false, "127.0.0.1", pair.backend0);
  ExpectStatus(http.Post("/v1/completions", Completion("lost", 1)), 500);
  ExpectStatus(http.Send("GET /ready HTTP/1.1\r\n\r\n"), 503);
}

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
  RunningServer http({}, false, "127.0.0.1", pair.backend0);
  // The scheduler asks between two model calls, so this holds the session
  // while rank 0 can still end other requests on rank 1.
  Gate gate;
  const auto hold = gate.Hook();
  const auto held =
      pair.backend0->start_complete("held", 2, {}, [&, once = false]() mutable {
        if (!pair.runner0->Log().empty() && !std::exchange(once, true))
          hold();
        return false;
      });
  gate.WaitForEntry();
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto reply = http.Post("/v1/completions", Completion("hello", 2));
    ExpectStatus(reply, 429);
    CHECK(reply.find("client_queue_full") != std::string::npos);
  }
  gate.Open();
  CHECK(held->Wait().tokens.size() == 2);
  pair.CheckServes("a client's full queue");
}

TEST_CASE("RequestsNobodyReadsEndOnBothRanks") {
  ServedPair pair;
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    pair.Start("dropped", 30).reset();
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i) {
    const auto request = pair.Start("cancelled", 200);
    request->Cancel();
    const auto result = request->Wait();
    CHECK(result.tokens.size() < 200);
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
  RunningServer http({}, false, "127.0.0.1", pair.backend0);
  const auto reply = http.Post("/v1/completions", Completion("hello", 3));
  ExpectStatus(reply, 500);
  CHECK(reply.find("rank 0 broke") != std::string::npos);
  // The ranks may no longer hold the same state, so the pair serves nothing
  // more.
  fail = false;
  CHECK(pair.backend0->tp_failure().find("rank 0 broke") != std::string::npos);
  CHECK(!pair.backend0->ready());
  for (std::size_t i = 0; i < 2 * ServedPair::kOpen; ++i)
    CHECK(Refusal([&] { (void)pair.Start("later", 1)->Wait(); }) != "none");
}

TEST_CASE("RequestsTheRanksDisagreeOnFailAlone") {
  auto diverging = Bytes();
  // After the five tokens of the prompt and two of the output.
  diverging.diverge_at = 7;
  ServedPair pair(Bytes(), diverging);
  RunningServer http({}, false, "127.0.0.1", pair.backend0);
  const auto reply = http.Post("/v1/completions", Completion("hello", 5));
  ExpectStatus(reply, 500);
  CHECK(reply.find("TP worker failed: ") != std::string::npos);
  CHECK(pair.backend0->ready());
  ExpectStatus(http.Post("/v1/completions", Completion("hello", 5)), 200);
  CHECK(pair.Stop());
}

}  // namespace
